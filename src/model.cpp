// model.cpp — llama decode on GGUF weights.
#include "model.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>

#include "blocked_attn.h"
#include "hlq_tmac.h"
#include "lut_gemm.h"
#include "ngram_spec.h"
#include "norm_rope.h"
#include "quant.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ours {

namespace {
// Adds elapsed wall time into one StageProfile field. When disabled it costs
// two predicated branches per call and never reads the clock.
struct StageLap {
  bool on;
  std::chrono::steady_clock::time_point t;
  explicit StageLap(bool enabled) : on(enabled) {
    if (on) t = std::chrono::steady_clock::now();
  }
  void lap(double* slot) {
    if (!on) return;
    const auto n = std::chrono::steady_clock::now();
    *slot += std::chrono::duration<double>(n - t).count();
    t = n;
  }
};
}  // namespace

static int32_t get_i32(const gguf::ModelInfo& mi, const std::string& arch, const std::string& key, int32_t dflt) {
  auto it = mi.i32_meta.find(arch + "." + key);
  if (it != mi.i32_meta.end()) return it->second;
  auto u = mi.u32_meta.find(arch + "." + key);
  if (u != mi.u32_meta.end()) return (int32_t)u->second;
  return dflt;
}
static float get_f32(const gguf::ModelInfo& mi, const std::string& arch, const std::string& key, float dflt) {
  auto it = mi.f32_meta.find(arch + "." + key);
  if (it != mi.f32_meta.end()) return it->second;
  return dflt;
}

bool LlamaModel::load(const std::string& gguf_path, int threads, bool pin, std::string& err,
                      bool use_tiled, bool use_hlq, bool kv_history, bool llama_kernel,
                      bool kv_exact, bool q4_head, bool use_lut2) {
  use_tiled_ = use_tiled;
  use_hlq_ = use_hlq;
  kv_exact_ = kv_exact;
  kv_history_ = kv_history || kv_exact;
  use_llama_kernel_ = llama_kernel;
  q4_head_ = q4_head;
  use_lut2_ = use_lut2;
  gguf_path_ = gguf_path;
  if (!gguf::open(gguf_path, mi_, err)) return false;
  std::string arch = mi_.arch.empty() ? "llama" : mi_.arch;
  dims_.n_layer = get_i32(mi_, arch, "block_count", 0);
  dims_.n_embd = get_i32(mi_, arch, "embedding_length", 0);
  dims_.n_head = get_i32(mi_, arch, "attention.head_count", 0);
  dims_.n_kv = get_i32(mi_, arch, "attention.head_count_kv", dims_.n_head);
  dims_.n_ff = get_i32(mi_, arch, "feed_forward_length", 0);
  dims_.vocab = (int32_t)mi_.tokens.size();
  if (dims_.vocab == 0) dims_.vocab = get_i32(mi_, arch, "vocab_size", 32000);
  dims_.norm_eps = get_f32(mi_, arch, "attention.layer_norm_rms_epsilon", 1e-5f);
  if (dims_.norm_eps <= 0) dims_.norm_eps = 1e-5f;
  dims_.rope_theta = get_f32(mi_, arch, "rope.freq_base", 10000.0f);
  dims_.rope_scale = get_f32(mi_, arch, "rope.scaling.factor", 1.0f);
  if (dims_.rope_scale <= 0) dims_.rope_scale = 1.0f;
  dims_.rope_orig_ctx = get_i32(mi_, arch, "rope.scaling.original_context_length", 0);
  dims_.rope_beta_fast = get_f32(mi_, arch, "rope.scaling.beta_fast", 32.0f);
  dims_.rope_beta_slow = get_f32(mi_, arch, "rope.scaling.beta_slow", 1.0f);
  if (dims_.n_head > 0 && dims_.n_embd > 0)
    dims_.head_dim = dims_.n_embd / dims_.n_head;
  else
    dims_.head_dim = get_i32(mi_, arch, "rope.dimension_count", 128);
  if (dims_.n_layer <= 0 || dims_.n_embd <= 0 || dims_.n_head <= 0 || dims_.head_dim <= 0) {
    err = "bad arch dims (missing " + arch + ".* KV)";
    return false;
  }
  // Tokenizer from GGUF arrays (pieces + scores + types + BPE merges).
  tok_.pieces = mi_.tokens;
  tok_.scores = mi_.scores;
  tok_.types = mi_.toktypes;
  tok_.merges = mi_.merges;
  auto f = [&](const std::string& k, int32_t d) {
    auto it = mi_.u32_meta.find(std::string("tokenizer.ggml.") + k);
    if (it != mi_.u32_meta.end()) return (int32_t)it->second;
    auto j = mi_.i32_meta.find(std::string("tokenizer.ggml.") + k);
    if (j != mi_.i32_meta.end()) return j->second;
    return d;
  };
  tok_.bos = f("bos_token_id", 1);
  tok_.eos = f("eos_token_id", 2);
  tok_.unk = f("unknown_token_id", 0);
  tok_.pad = f("padding_token_id", -1);
  {
    auto ab = mi_.bool_meta.find("tokenizer.ggml.add_bos_token");
    tok_.add_bos = (ab == mi_.bool_meta.end()) ? true : ab->second;
  }
  // Index + load all weight payloads needed for decode.
  index_.clear();
  weights_.clear();
  for (size_t i = 0; i < mi_.tensors.size(); ++i) index_[mi_.tensors[i].name] = i;
  auto need = [&](const std::string& name, bool optional) -> bool {
    auto it = index_.find(name);
    if (it == index_.end()) return optional;
    const auto& ti = mi_.tensors[it->second];
    WeightBlob wb;
    wb.qtype = ti.type;
    wb.dims = ti.dims;
    if (!gguf::read_tensor_bytes(gguf_path_, mi_, it->second, wb.raw, err)) return false;
    weights_[name] = std::move(wb);
    return true;
  };
  if (!need("token_embd.weight", false)) { if (err.empty()) err = "missing token_embd.weight"; return false; }
  if (!need("output_norm.weight", true)) { /* some archs use blk output norm only */ }
  if (!need("output.weight", true)) {
    if (!need("output.weight", false)) { if (err.empty()) err = "missing output.weight"; return false; }
  }
  for (int l = 0; l < dims_.n_layer; ++l) {
    std::string b = "blk." + std::to_string(l) + ".";
    const char* names[] = {"attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                           "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight",
                           "ffn_up.weight", "ffn_down.weight"};
    for (auto n : names) {
      if (!need(b + n, false)) { if (err.empty()) err = std::string("missing ") + b + n; return false; }
    }
  }
  // H4: repack Q4_0 decode tensors into tiled-32 blocks + per-block scales.
  // token_embd stays row-dequantized (it is read by get_row, not by matvec).
  if (q4_head_) {
    auto it = weights_.find("output.weight");
    if (it != weights_.end()) {
      WeightBlob& wb = it->second;
      const size_t cols = wb.dims.size() == 2 ? (size_t)wb.dims[0] : 0;
      const size_t rows = wb.dims.size() == 2 ? (size_t)wb.dims[1] : 0;
      if (wb.qtype == gguf::Q8_0 && cols % 32 == 0 && rows > 0 &&
          wb.raw.size() >= rows * (cols / 32) * 34) {
        std::vector<uint8_t> conv(rows * (cols / 32) * 18);
        const float rel = quant::q8_0_to_q4_0(wb.raw.data(), cols * rows, conv.data());
        wb.raw.swap(conv);
        wb.qtype = gguf::Q4_0;
        std::printf("MODEL: output.weight requantized Q8_0 -> Q4_0 "
                    "(max rel err %.4f vs block max)\n", rel);
      }
    }
  }
  if (use_tiled_) {
    for (auto& kvw : weights_) {
      WeightBlob& wb = kvw.second;
      if (wb.qtype != gguf::Q4_0 || wb.dims.size() != 2) continue;
      if (kvw.first == "token_embd.weight") continue;
      const size_t cols = (size_t)wb.dims[0], rows = (size_t)wb.dims[1];
      if (cols == 0 || cols % 32 != 0) continue;
      const size_t row_bytes = (cols / 32) * 18;
      const size_t nb = cols / 32;
      if (wb.raw.size() < rows * row_bytes) continue;
      std::vector<std::vector<uint8_t>> trows;
      trows.reserve(rows);
      std::vector<float> scales(rows * nb, 0.0f);
      bool ok = true;
      for (size_t r = 0; r < rows && ok; ++r) {
        std::vector<uint8_t> nib;
        std::vector<float> sc;
        if (!gguf::q4_0_to_prod(wb.raw.data() + r * row_bytes, row_bytes, nib, sc) ||
            sc.size() != nb) {
          ok = false;
          break;
        }
        for (size_t b = 0; b < nb; ++b) scales[r * nb + b] = sc[b];
        trows.push_back(std::move(nib));
      }
      if (!ok) continue;
      std::vector<const uint8_t*> ptrs(rows);
      for (size_t r = 0; r < rows; ++r) ptrs[r] = trows[r].data();
      const size_t bytes = q4_tiled_bytes(rows, cols);
      uint8_t* arena = q4_tiled_alloc(bytes);
      if (!arena) continue;
      pack_q4_tiled_mat(rows, cols, ptrs.data(), arena);
      wb.tiled.assign(arena, arena + bytes);
      q4_tiled_free(arena);
      wb.tiled_scales = std::move(scales);
      wb.tiled_cols = cols;
      wb.tiled_rows = rows;
      wb.tiled_ok = true;
    }
  }
  // Optional 2-bit LUT path: requantize every 2-D decode tensor to 2 bits and
  // pack it for the table-lookup kernel. 3 bits/weight on the wire (2-bit code
  // + fp16 block scale + fp16 block zero point), so ~2.4x fewer bytes than the
  // 4-bit tiled layout at the cost of quantisation error.
  if (use_lut2_) {
    double bytes = 0.0, nmse_sum = 0.0;
    int nt = 0;
    for (auto& kvw : weights_) {
      WeightBlob& wb = kvw.second;
      if (wb.dims.size() != 2) continue;
      if (kvw.first == "token_embd.weight") continue;
      const std::size_t cols = (std::size_t)wb.dims[0], rows = (std::size_t)wb.dims[1];
      if (cols % 32 != 0 || rows % 16 != 0) continue;
      std::vector<float> f;
      std::string e;
      if (!quant::dequant_to_f32(wb.qtype, wb.raw.data(), wb.raw.size(), cols * rows, f, e))
        continue;
      if (!lut2::pack_from_f32(f.data(), rows, cols, wb.lut2)) continue;
      bytes += (double)wb.lut2.idx.size() + 2.0 * (double)wb.lut2.scale.size() +
               2.0 * (double)wb.lut2.zero.size();
      nmse_sum += wb.lut2.nmse;
      ++nt;
    }
    std::printf("MODEL: lut2 packed %d tensors, per-token weights %.2f MB, mean nmse %.4f\n",
                nt, bytes / (1024.0 * 1024.0), nt ? nmse_sum / nt : 0.0);
  }
  // Optional HLQ path: requantize each Q4_0 row to 2-bit bit-serial planes.
  if (use_hlq_) {
    for (auto& kvw : weights_) {
      WeightBlob& wb = kvw.second;
      if (wb.qtype != gguf::Q4_0 || wb.dims.size() != 2) continue;
      if (kvw.first == "token_embd.weight") continue;
      const size_t cols = (size_t)wb.dims[0], rows = (size_t)wb.dims[1];
      hlq::HlqRowQ2 probe;
      const size_t ngroups = (cols + 3) / 4;
      const size_t nblocks = (cols + hlq::HlqRowQ2::kScaleBlock - 1) /
                             hlq::HlqRowQ2::kScaleBlock;
      wb.hlq_masks.assign(rows * ngroups, 0);
      wb.hlq_s.assign(rows * nblocks, 1.0f);
      wb.hlq_mn.assign(rows * nblocks, 0.0f);
      bool ok = true;
      std::vector<float> rowv;
      for (size_t r = 0; r < rows && ok; ++r) {
        std::string e;
        if (!quant::dequant_row_to_f32(wb.qtype, wb.raw.data(), wb.raw.size(), cols,
                                       rows, r, rowv, e)) {
          ok = false;
          break;
        }
        hlq::hlq_requant_row_q2(rowv.data(), (int)cols, probe);
        if (probe.ngroups != (int)ngroups || probe.nblocks != (int)nblocks) {
          ok = false;
          break;
        }
        std::memcpy(wb.hlq_masks.data() + r * ngroups, probe.masks.data(), ngroups);
        std::memcpy(wb.hlq_s.data() + r * nblocks, probe.s.data(), nblocks * sizeof(float));
        std::memcpy(wb.hlq_mn.data() + r * nblocks, probe.mn.data(), nblocks * sizeof(float));
      }
      if (!ok) continue;
      wb.hlq_cols = cols;
      wb.hlq_rows = rows;
      wb.hlq_ngroups = ngroups;
      wb.hlq_nblocks = nblocks;
      wb.hlq_ok = true;
    }
  }
  kv_.clear();
  kv_.reserve((size_t)dims_.n_layer);
  for (int l = 0; l < dims_.n_layer; ++l)
    kv_.emplace_back(dims_.n_kv, dims_.head_dim, kv_history_);
  size_t N = (size_t)dims_.n_embd;
  size_t FF = (size_t)(dims_.n_ff > 0 ? dims_.n_ff : 0);
  size_t HD = (size_t)dims_.head_dim;
  size_t NH = (size_t)dims_.n_head;
  xb_.assign(N, 0); xb2_.assign(N, 0);
  hb_.assign(FF, 0); hb2_.assign(FF, 0);
  q_.assign(NH * HD, 0); k_.assign((size_t)dims_.n_kv * HD, 0); v_.assign((size_t)dims_.n_kv * HD, 0);
  att_.assign(NH * HD, 0);
  w_.assign(N, 0);
  attn_out_.assign(N, 0);
  ffn_out_.assign(N, 0);
  logits_f_.assign((size_t)(dims_.vocab > 0 ? dims_.vocab : 0), 0);
  // Scratch sized for the first decode; grown on demand in decode_step
  // (needs seq_len + 2*head_dim floats; init covers typical short prompts).
  constexpr size_t kInitSeq = 4096, kHeadDimMax = 256;
  tmp_attn_.assign(kInitSeq + 2 * kHeadDimMax, 0);  // grown on demand in decode_step
  q8buf_.assign(N > FF ? N : FF, 0);
  pool_.reset(threads, pin);  // in-place restart: move-assign would dangle worker this-pointers
  loaded_ = true;
  return true;
}

void LlamaModel::reset_kv() {
  kv_.clear();
  for (int l = 0; l < dims_.n_layer; ++l)
    kv_.emplace_back(dims_.n_kv, dims_.head_dim, kv_history_);
}

bool LlamaModel::get_row(const std::string& name, size_t row, std::vector<float>& out, std::string& err) {
  auto it = weights_.find(name);
  if (it == weights_.end()) { err = "weight not loaded: " + name; return false; }
  const WeightBlob& wb = it->second;
  if (wb.dims.size() == 1) {
    if (row != 0) { err = "row out of range (1-D): " + name; return false; }
    return quant::dequant_to_f32(wb.qtype, wb.raw.data(), wb.raw.size(), (size_t)wb.dims[0], out, err);
  }
  if (wb.dims.size() != 2) { err = "weight not 1-D/2-D: " + name; return false; }
  size_t n_cols = (size_t)wb.dims[0], n_rows = (size_t)wb.dims[1];
  return quant::dequant_row_to_f32(wb.qtype, wb.raw.data(), wb.raw.size(), n_cols, n_rows, row, out, err);
}

bool LlamaModel::matvec_weight_q8fast(const WeightBlob& wb, const std::vector<int8_t>& q8buf,
                                      float dx, float* y, std::string& err) {
  // Fast path only for Q4_0 2-D with per-block scales.
  if (wb.qtype != gguf::Q4_0 || wb.dims.size() != 2) return false;
  size_t n_cols = (size_t)wb.dims[0], n_rows = (size_t)wb.dims[1];
  size_t row_blk = (n_cols / 32) * 18;
  if (wb.raw.size() < n_rows * row_blk) { err = "Q4_0 payload truncated"; return false; }
  if (q8buf.size() < n_cols) { err = "q8buf smaller than n_cols (caller must quantize x first)"; return false; }
  // Caller quantizes x once; this consumes q8buf+dx with per-block scales.
  auto rowdot = [&](size_t r) {
    const uint8_t* rp = wb.raw.data() + r * row_blk;
    // Per-block scales extracted on the fly (18B blocks, no temp alloc).
    // Inner 32-dot is integer (qq-8)*q8 (AVX2 maddubs on x86).
    double acc = 0.0;    size_t nb = n_cols / 32;
    for (size_t b = 0; b < nb; ++b) {
      uint16_t h; std::memcpy(&h, rp + b * 18, 2);
      float d = quant::fp16_to_fp32(h);
      const uint8_t* qs = rp + b * 18 + 2;
      const int8_t* xb = q8buf.data() + b * 32;
      // RAW GGML Q4_0 block (split-halves): elements 0..15 = low nibbles of
      // qs[0..15], elements 16..31 = high nibbles (dequantize_row_q4_0).
      uint8_t wraw[16];
      for (int i = 0; i < 16; ++i) wraw[i] = (uint8_t)(qs[i] & 0x0F);
      uint8_t wraw2[16];
      for (int i = 0; i < 16; ++i) wraw2[i] = (uint8_t)((qs[i] >> 4) & 0x0F);
      long long sum_wx = 0, sum_x = 0;
#if defined(__AVX2__)
      {
        __m128i w0 = _mm_loadu_si128((const __m128i*)wraw);
        __m128i x0 = _mm_loadu_si128((const __m128i*)xb);
        __m128i w1 = _mm_loadu_si128((const __m128i*)wraw2);
        __m128i x1 = _mm_loadu_si128((const __m128i*)(xb + 16));
        const __m128i ones = _mm_set1_epi16(1);
        __m128i p0 = _mm_maddubs_epi16(w0, x0);
        __m128i p1 = _mm_maddubs_epi16(w1, x1);
        __m128i s0 = _mm_madd_epi16(p0, ones);
        __m128i s1 = _mm_madd_epi16(p1, ones);
        __m128i s = _mm_add_epi32(s0, s1);
        __m128i sh = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        __m128i sl = _mm_add_epi32(sh, _mm_shuffle_epi32(sh, 0xB1));
        sum_wx += _mm_cvtsi128_si32(sl);
      }
#else
      // Scalar fallback (ARM): same split-halves mapping as above.
      for (int i = 0; i < 16; ++i) {
        sum_wx += (long long)(int)(qs[i] & 0x0F) * (long long)xb[i];
        sum_wx += (long long)(int)((qs[i] >> 4) & 0x0F) * (long long)xb[16 + i];
      }
#endif
      for (int i = 0; i < 32; ++i) sum_x += (long long)xb[i];
      acc += (double)(sum_wx - 8LL * sum_x) * (double)d;
    }
    y[r] = (float)(acc * (double)dx);
  };
  if (n_rows < 64) {
    for (size_t r = 0; r < n_rows; ++r) rowdot(r);
  } else {
    pool_.parallel_for(n_rows, rowdot);
  }
  return true;
}

bool LlamaModel::matvec_weight_q8_0(const WeightBlob& wb, const std::vector<int8_t>& q8buf,
                                    float dx, float* y, std::string& err) {
  // Q8_0 weights x Q8 activations: per-32 block integer dot, one FP scale
  // per weight block (d_w) times the activation scale d_x.
  if (wb.qtype != gguf::Q8_0 || wb.dims.size() != 2) return false;
  const size_t n_cols = (size_t)wb.dims[0], n_rows = (size_t)wb.dims[1];
  if (n_cols % 32 != 0) return false;
  const size_t nb = n_cols / 32;
  const size_t row_bytes = nb * 34;
  if (wb.raw.size() < n_rows * row_bytes) { err = "Q8_0 payload truncated"; return false; }
  if (q8buf.size() < n_cols) { err = "q8buf smaller than n_cols"; return false; }
  auto rowdot = [&](size_t r) {
    const uint8_t* rp = wb.raw.data() + r * row_bytes;
    double acc = 0.0;
    for (size_t b = 0; b < nb; ++b) {
      uint16_t h;
      std::memcpy(&h, rp + b * 34, 2);
      const float d = quant::fp16_to_fp32(h);
      const int8_t* w = (const int8_t*)(rp + b * 34 + 2);
      const int8_t* x = q8buf.data() + b * 32;
      long long dot = 0;
#if defined(__AVX2__)
      {
        __m256i wv = _mm256_loadu_si256((const __m256i*)w);
        __m256i xv = _mm256_loadu_si256((const __m256i*)x);
        __m256i ax = _mm256_sign_epi8(xv, wv);       // x * sign(w)
        __m256i aw = _mm256_abs_epi8(wv);            // |w|
        __m256i p = _mm256_maddubs_epi16(aw, ax);    // 16 x i16, = w*x
        __m256i s = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
        __m128i lo = _mm256_castsi256_si128(s);
        __m128i hi = _mm256_extracti128_si256(s, 1);
        __m128i v = _mm_add_epi32(lo, hi);
        v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
        v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
        dot = _mm_cvtsi128_si32(v);
      }
#else
      for (int i = 0; i < 32; ++i) dot += (long long)w[i] * (long long)x[i];
#endif
      acc += (double)dot * (double)d;
    }
    y[r] = (float)(acc * (double)dx);
  };
  if (n_rows < 64) {
    for (size_t r = 0; r < n_rows; ++r) rowdot(r);
  } else {
    // Four rows per task: one activation load per block is shared by four row
    // streams, which keeps the memory pipeline full (the single-row version
    // measured 34 GB/s, below what the same box reaches with four streams).
    const size_t ngroups = (n_rows + 3) / 4;
    pool_.parallel_ranges(ngroups, [&](size_t g0, size_t g1) {
      for (size_t g = g0; g < g1; ++g) {
        const size_t r0 = g * 4;
        const size_t cnt = (r0 + 4 <= n_rows) ? 4 : (n_rows - r0);
        if (cnt == 4) {
          const uint8_t* rows[4] = {
              wb.raw.data() + (r0 + 0) * row_bytes, wb.raw.data() + (r0 + 1) * row_bytes,
              wb.raw.data() + (r0 + 2) * row_bytes, wb.raw.data() + (r0 + 3) * row_bytes};
          quant::q8_0_dot4(n_cols, rows, q8buf.data(), dx, y + r0);
        } else {
          for (size_t i = 0; i < cnt; ++i) rowdot(r0 + i);
        }
      }
    });
  }
  return true;
}

// Kernel body lives in lut_gemm.cpp (q4_q8_dot_ggml_raw) so the isolation
// bench and the decode path call exactly the same function.
bool LlamaModel::matvec_weight_q4_llama(const WeightBlob& wb, const std::vector<int8_t>& q8buf,
                                        float dx, float* y, std::string& err) {
  if (wb.qtype != gguf::Q4_0 || wb.dims.size() != 2) return false;
  const size_t n_cols = (size_t)wb.dims[0], n_rows = (size_t)wb.dims[1];
  if (n_cols % 32 != 0) return false;
  const size_t row_bytes = (n_cols / 32) * 18;
  if (wb.raw.size() < n_rows * row_bytes) { err = "Q4_0 payload truncated"; return false; }
  if (q8buf.size() < n_cols) { err = "q8buf smaller than n_cols"; return false; }
  auto rowdot = [&](size_t r) {
    y[r] = q4_q8_dot_ggml_raw(n_cols, wb.raw.data() + r * row_bytes, q8buf.data(), dx);
  };
  if (n_rows < 64) {
    for (size_t r = 0; r < n_rows; ++r) rowdot(r);
  } else {
    pool_.parallel_for(n_rows, rowdot);
  }
  return true;
}

bool LlamaModel::matvec_weight(const std::string& name, const float* x, size_t n_in, size_t n_out,
                               float* y, std::string& err) {
  auto it = weights_.find(name);
  if (it == weights_.end()) { err = "weight not loaded: " + name; return false; }
  const WeightBlob& wb = it->second;
  // 2-bit LUT path: a 4-bit-indexed vpshufb table replaces four multiply-adds
  // per group. This is the only shape that pays on AVX2 (see lut2.h).
  if (use_lut2_ && wb.lut2.ok) {
    if (wb.lut2.cols != n_in || wb.lut2.rows != n_out) {
      err = "lut2 dimension mismatch for " + name;
      return false;
    }
    float dx = 0.0f;
    if (q8buf_.size() < n_in) q8buf_.assign(n_in, 0);
    quant::quant_f32_to_q8(x, n_in, q8buf_.data(), dx);
    lut2::build_tables(q8buf_.data(), n_in, lut2_tab_);
    lut2::gemv(wb.lut2, lut2_tab_, q8buf_.data(), dx, y, pool_);
    return true;
  }
  // Isolation path: ggml/llama.cpp Q4_0 x Q8_0 kernel on the same raw blocks.
  if (use_llama_kernel_ && wb.qtype == gguf::Q4_0 && wb.dims.size() == 2) {
    float dx = 0;
    if (q8buf_.size() < n_in) q8buf_.assign(n_in, 0);
    quant::quant_f32_to_q8(x, n_in, q8buf_.data(), dx);
    if (matvec_weight_q4_llama(wb, q8buf_, dx, y, err)) return true;
    if (!err.empty()) return false;
  }
  // Optional HLQ 2-bit bit-serial LUT path (f32 activations, no FP dequant
  // of the weight inside the dot).
  if (use_hlq_ && wb.hlq_ok && wb.hlq_cols == n_in && wb.hlq_rows == n_out) {
    auto rowdot = [&](size_t r) {
      y[r] = hlq::hlq_dot_row_q2_view(
          wb.hlq_masks.data() + r * wb.hlq_ngroups,
          wb.hlq_s.data() + r * wb.hlq_nblocks,
          wb.hlq_mn.data() + r * wb.hlq_nblocks, (int)n_in, x);
    };
    if (n_out < 64) {
      for (size_t r = 0; r < n_out; ++r) rowdot(r);
    } else {
      pool_.parallel_for(n_out, rowdot);
    }
    return true;
  }
  // Q8_0 weights: integer dot per 32-block (used by output.weight in Q4_0 files).
  if (wb.qtype == gguf::Q8_0 && wb.dims.size() == 2) {
    float dx = 0;
    if (q8buf_.size() < n_in) q8buf_.assign(n_in, 0);
    quant::quant_f32_to_q8(x, n_in, q8buf_.data(), dx);
    if (matvec_weight_q8_0(wb, q8buf_, dx, y, err)) return true;
    if (!err.empty()) return false;
  }
  // Try Q4 fast path.
  if (wb.qtype == gguf::Q4_0 && wb.dims.size() == 2) {
    float dx = 0;
    if (q8buf_.size() < n_in) q8buf_.assign(n_in, 0);
    quant::quant_f32_to_q8(x, n_in, q8buf_.data(), dx);
    // H4: tiled-32 + persistent pinned pool (same integer-dot math).
    if (use_tiled_ && wb.tiled_ok && wb.tiled_cols == n_in && wb.tiled_rows == n_out) {
      if (n_out < 64) {
        q4_blockscales_gemv_tiled_serial(wb.tiled_rows, wb.tiled_cols, wb.tiled.data(),
                                         wb.tiled_scales.data(), q8buf_.data(), dx, y);
      } else {
        q4_blockscales_gemv_tiled_pool(wb.tiled_rows, wb.tiled_cols, wb.tiled.data(),
                                       wb.tiled_scales.data(), q8buf_.data(), dx, y, pool_);
      }
      return true;
    }
    if (matvec_weight_q8fast(wb, q8buf_, dx, y, err)) return true;
    if (!err.empty()) return false;
  }
  // Generic: dequant rows then float dot, parallel over rows.
  // Error propagation via atomic flag (failures inside pool are not swallowed).
  std::atomic<bool> fail{false};
  std::string derr;
  std::mutex derr_mu;
  pool_.parallel_for(n_out, [&](size_t r) {
    if (fail.load(std::memory_order_relaxed)) return;
    std::vector<float> row;
    std::string e;
    if (!quant::dequant_row_to_f32(wb.qtype, wb.raw.data(), wb.raw.size(), n_in, n_out, r, row, e)) {
      bool expected = false;
      if (!fail.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lk(derr_mu);
        if (derr.empty()) derr = name + ": " + e;
      }
      fail.store(true, std::memory_order_relaxed);
      return;
    }
    double acc = 0.0;
    for (size_t c = 0; c < n_in; ++c) acc += (double)row[c] * (double)x[c];
    y[r] = (float)acc;
  });
  if (fail.load()) { err = derr.empty() ? (name + ": row dequant failed") : derr; return false; }
  return true;
}

bool LlamaModel::decode_step(int32_t token, int pos, std::vector<float>& logits, std::string& err) {
  if (!loaded_) { err = "model not loaded"; return false; }
  size_t N = (size_t)dims_.n_embd;
  size_t NH = (size_t)dims_.n_head, NKV = (size_t)dims_.n_kv, HD = (size_t)dims_.head_dim;
  size_t FF = (size_t)dims_.n_ff;
  if (xb_.size() < N) xb_.assign(N, 0);
  if (xb2_.size() < N) xb2_.assign(N, 0);
  if (w_.size() < N) w_.assign(N, 0);
  if (attn_out_.size() < N) attn_out_.assign(N, 0);
  if (ffn_out_.size() < N) ffn_out_.assign(N, 0);
  if (q_.size() < NH * HD) q_.assign(NH * HD, 0);
  if (k_.size() < NKV * HD) k_.assign(NKV * HD, 0);
  if (v_.size() < NKV * HD) v_.assign(NKV * HD, 0);
  if (att_.size() < NH * HD) att_.assign(NH * HD, 0);
  if (hb_.size() < FF) hb_.assign(FF, 0);
  if (hb2_.size() < FF) hb2_.assign(FF, 0);
  // 1) token embedding row (dequantized straight into the scratch vector).
  StageLap lap(prof_on_);
  if (!get_row("token_embd.weight", (size_t)(token >= 0 ? token : 0), xb_, err)) return false;
  lap.lap(&prof_acc_.embed);
  float* x = xb_.data();
  float* xn = xb2_.data();
  float* q = q_.data();
  float* k = k_.data();
  float* v = v_.data();
  float* att = att_.data();
  float* hb = hb_.data();
  float* hb2 = hb2_.data();
  float* w = w_.data();
  // Per-layer.
  for (int l = 0; l < dims_.n_layer; ++l) {
    std::string b = "blk." + std::to_string(l) + ".";
    err.clear();
    if (!get_row(b + "attn_norm.weight", 0, w_, err)) {
      // attn_norm is [N] vector stored as 1-D tensor; read directly.
      auto it = weights_.find(b + "attn_norm.weight");
      if (it == weights_.end()) { err = "missing " + b + "attn_norm.weight"; return false; }
      if (!quant::dequant_to_f32(it->second.qtype, it->second.raw.data(), it->second.raw.size(),
                                 N, w_, err)) return false;
    }
    rmsnorm(x, w, N, dims_.norm_eps, xn);
    lap.lap(&prof_acc_.attn_norm);
    // Q/K/V projections.
    if (!matvec_weight(b + "attn_q.weight", xn, N, NH * HD, q, err)) return false;
    if (!matvec_weight(b + "attn_k.weight", xn, N, NKV * HD, k, err)) return false;
    if (!matvec_weight(b + "attn_v.weight", xn, N, NKV * HD, v, err)) return false;
    lap.lap(&prof_acc_.matvec_qkv);
    // RoPE on Q (all heads) and K (kv heads), YaRN-aware for long context.
    rope_inplace_scaled(q, HD, (size_t)pos, dims_.rope_theta, NH,
                        dims_.rope_scale, dims_.rope_orig_ctx,
                        dims_.rope_beta_fast, dims_.rope_beta_slow);
    rope_inplace_scaled(k, HD, (size_t)pos, dims_.rope_theta, NKV,
                        dims_.rope_scale, dims_.rope_orig_ctx,
                        dims_.rope_beta_fast, dims_.rope_beta_slow);
    lap.lap(&prof_acc_.rope);
    // Append K/V to this layer's Q8 cache (separate K/V buffers).
    kv_[(size_t)l].append(k, v);
    lap.lap(&prof_acc_.kv_append);
    // Attention per query head with GQA repeat. Heads are independent, so they
    // run in parallel; each head keeps its own scores/K/V scratch slice and the
    // same double-precision accumulation, which keeps token IDs bit-identical.
    size_t L = (size_t)kv_[(size_t)l].seq_len();
    const size_t scratch = L + 2 * HD;
    if (tmp_attn_.size() < NH * scratch) tmp_attn_.assign(NH * scratch, 0);
    size_t g = NH / (NKV ? NKV : 1);
    if (g == 0) g = 1;
    KvCacheQ8& kvl = kv_[(size_t)l];
    pool_.parallel_for(NH, [&](size_t h) {
      size_t kh = h / g;
      if (kh >= NKV) kh = NKV - 1;
      attn_decode_step(kvl, (int)kh, q + h * HD, tmp_attn_.data() + h * scratch,
                       att + h * HD, kv_exact_);
    });
    lap.lap(&prof_acc_.attn);
    // Output proj.
    if (!matvec_weight(b + "attn_output.weight", att, N, N, attn_out_.data(), err)) return false;
    for (size_t i = 0; i < N; ++i) x[i] += attn_out_[i];
    lap.lap(&prof_acc_.matvec_attn_out);
    // FFN SwiGLU.
    err.clear();
    if (!get_row(b + "ffn_norm.weight", 0, w_, err)) {
      auto it = weights_.find(b + "ffn_norm.weight");
      if (it == weights_.end()) { err = "missing " + b + "ffn_norm.weight"; return false; }
      if (!quant::dequant_to_f32(it->second.qtype, it->second.raw.data(), it->second.raw.size(),
                                 N, w_, err)) return false;
    }
    rmsnorm(x, w, N, dims_.norm_eps, xn);
    lap.lap(&prof_acc_.ffn_norm);
    if (!matvec_weight(b + "ffn_gate.weight", xn, N, FF, hb, err)) return false;
    if (!matvec_weight(b + "ffn_up.weight", xn, N, FF, hb2, err)) return false;
    for (size_t i = 0; i < FF; ++i) hb[i] = (hb[i] / (1.0f + std::exp(-hb[i]))) * hb2[i];
    if (!matvec_weight(b + "ffn_down.weight", hb, FF, N, ffn_out_.data(), err)) return false;
    for (size_t i = 0; i < N; ++i) x[i] += ffn_out_[i];
    lap.lap(&prof_acc_.matvec_ffn);
  }
  // Final norm + lm_head.
  {
    auto it = weights_.find("output_norm.weight");
    if (it != weights_.end()) {
      if (!quant::dequant_to_f32(it->second.qtype, it->second.raw.data(), it->second.raw.size(),
                                 N, w_, err)) return false;
      rmsnorm(x, w, N, dims_.norm_eps, xn);
    } else {
      std::memcpy(xn, x, N * sizeof(float));
    }
  }
  lap.lap(&prof_acc_.head_norm);
  size_t V = (size_t)(dims_.vocab > 0 ? dims_.vocab : 0);
  if (V == 0) { err = "empty vocab"; return false; }
  logits.resize(V);
  if (!matvec_weight("output.weight", xn, N, V, logits.data(), err)) {
    // Tied embeddings fallback.
    if (!matvec_weight("token_embd.weight", xn, N, V, logits.data(), err)) return false;
  }
  lap.lap(&prof_acc_.matvec_head);
  if (prof_on_) ++prof_acc_.steps;
  return true;
}

bool LlamaModel::generate(const std::vector<int32_t>& prompt, int max_new, const SamplerConfig& scfg,
                          std::vector<int32_t>& out_ids, std::string& err) {
  return generate_timed(prompt, max_new, scfg, out_ids, err, nullptr, nullptr);
}

bool LlamaModel::generate_timed(const std::vector<int32_t>& prompt, int max_new,
                                const SamplerConfig& scfg, std::vector<int32_t>& out_ids,
                                std::string& err, double* prefill_s, double* decode_s) {
  out_ids.clear();
  if (!loaded_) { err = "model not loaded"; return false; }
  if (prompt.empty()) { err = "empty prompt"; return false; }
  reset_kv();
  uint64_t rng = scfg.seed ? scfg.seed : 0x9E3779B97F4A7C15ULL;
  std::vector<float> logits;
  auto now = []() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
  };
  // Prefill: feed all prompt tokens (KV grows); only last logits used.
  if (prof_on_) { prof_acc_ = StageProfile{}; prof_prefill_ = StageProfile{}; prof_decode_ = StageProfile{}; }
  const double t_start = now();
  for (size_t i = 0; i < prompt.size(); ++i) {
    if (!decode_step(prompt[i], (int)i, logits, err)) return false;
  }
  const double t_prefill = now();
  if (prof_on_) { prof_prefill_ = prof_acc_; prof_acc_ = StageProfile{}; }
  const double t_sample0 = now();
  int32_t cur = sample_logits(logits.data(), logits.size(), scfg, rng);
  if (prof_on_) prof_acc_.sampler += now() - t_sample0;
  out_ids.push_back(cur);
  for (int t = 1; t < max_new; ++t) {
    if (cur == tok_.eos) break;
    if (!decode_step(cur, (int)(prompt.size() + (size_t)t - 1), logits, err)) return false;
    const double ts = now();
    cur = sample_logits(logits.data(), logits.size(), scfg, rng);
    if (prof_on_) prof_acc_.sampler += now() - ts;
    out_ids.push_back(cur);
  }
  const double t_end = now();
  if (prefill_s) *prefill_s = t_prefill - t_start;
  if (decode_s) *decode_s = t_end - t_prefill;
  if (prof_on_) {
    prof_decode_ = prof_acc_;
    prof_decode_.gap = (t_end - t_prefill) - prof_decode_.total() - prof_decode_.sampler;
    prof_acc_ = StageProfile{};
  }
  return true;
}

void LlamaModel::truncate_kv(int n) {
  for (auto& c : kv_) c.truncate(n);
}

bool LlamaModel::generate_spec(const std::vector<int32_t>& prompt, int max_new,
                               const SamplerConfig& scfg, int spec_k,
                               std::vector<int32_t>& out_ids, long long* drafted,
                               long long* accepted, std::string& err,
                               double* prefill_s, double* decode_s) {
  out_ids.clear();
  if (drafted) *drafted = 0;
  if (accepted) *accepted = 0;
  if (!loaded_) { err = "model not loaded"; return false; }
  if (prompt.empty()) { err = "empty prompt"; return false; }
  // The H3 verify loop below is exact only for greedy targets.
  if (scfg.temp != 0.0f) return generate(prompt, max_new, scfg, out_ids, err);
  reset_kv();
  uint64_t rng = scfg.seed ? scfg.seed : 0x9E3779B97F4A7C15ULL;
  std::vector<float> logits;
  std::vector<int32_t> ctx = prompt;
  auto now = []() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
  };
  const double t_start = now();
  for (size_t i = 0; i < prompt.size(); ++i)
    if (!decode_step(prompt[i], (int)i, logits, err)) return false;
  const double t_prefill = now();
  int kv_len = (int)prompt.size();
  int32_t cur = sample_logits(logits.data(), logits.size(), scfg, rng);
  out_ids.push_back(cur);
  ctx.push_back(cur);
  bool pending = true;  // cur is emitted but not yet in the KV cache
  NgramDraft ng;
  ng.observe(prompt.data(), prompt.size());
  int K = spec_k < 1 ? 1 : (spec_k > NgramDraft::kMaxK ? NgramDraft::kMaxK : spec_k);
  int32_t draft[NgramDraft::kMaxK];
  while ((int)out_ids.size() < max_new) {
    if (pending) {
      if (!decode_step(ctx.back(), kv_len, logits, err)) return false;
      ++kv_len;
      pending = false;
    }
    int m = ng.draft(ctx.data(), ctx.size(), K, draft);
    if (m <= 0) {
      int32_t nxt = sample_logits(logits.data(), logits.size(), scfg, rng);
      out_ids.push_back(nxt);
      ctx.push_back(nxt);
      pending = true;
      continue;
    }
    int acc = 0;
    int32_t corr = -1;
    for (int i = 0; i < m; ++i) {
      int32_t nxt = sample_logits(logits.data(), logits.size(), scfg, rng);
      if (nxt != draft[i]) { corr = nxt; break; }  // mismatch -> correction token
      ++acc;
      if (!decode_step(draft[i], kv_len, logits, err)) return false;
      ++kv_len;
    }
    if (corr < 0) corr = sample_logits(logits.data(), logits.size(), scfg, rng);
    for (int i = 0; i < acc && (int)out_ids.size() < max_new; ++i) {
      out_ids.push_back(draft[i]);
      ctx.push_back(draft[i]);
    }
    if ((int)out_ids.size() < max_new) {
      out_ids.push_back(corr);
      ctx.push_back(corr);
      pending = true;
    }
    if (drafted) *drafted += m;
    if (accepted) *accepted += acc;
    ng.observe(ctx.data(), ctx.size());
  }
  const double t_end = now();
  if (prefill_s) *prefill_s = t_prefill - t_start;
  if (decode_s) *decode_s = t_end - t_prefill;
  return true;
}

}  // namespace ours
