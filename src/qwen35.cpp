// qwen35.cpp - Qwen3.5 hybrid decode.
//
// Two layer kinds in one stack:
//   il % interval == interval-1 : full attention (joint QG, QK norm, gate)
//   otherwise                   : gated delta net (conv1d + 128x128 state)
//
// The recurrent update follows ggml gated_delta_net exactly: the state is
// stored transposed (row j of the matrix is value channel j), decay is one
// scalar per head, and the output is scaled by 1/sqrt(head_dim).
#include "qwen35.h"
#include "q4p.h"
#include "quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ours {
namespace {

inline float f16_to_f32(uint16_t h) {
#if defined(__F16C__)
  return _cvtsh_ss(h);
#else
  const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t man = h & 0x3FF;
  uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((man & 0x400) == 0) {
        man <<= 1;
        --exp;
      }
      man &= 0x3FF;
      bits = sign | (exp << 23) | (man << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (man << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
#endif
}

inline float silu(float v) { return v / (1.0f + std::exp(-v)); }

inline float softplus(float v) {
  // ggml softplus: log(1+exp(x)), linear above 20 to avoid overflow.
  return v > 20.0f ? v : std::log1p(std::exp(v));
}

inline float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

#if defined(__AVX2__)
// exp for 8 lanes, Cephes polynomial (|error| < 1e-7 over the clamped range).
// silu/sigmoid run on ~150k values per token (conv 6k x 18 layers, gates 2k),
// where scalar libm exp dominated the non-matvec time.
inline __m256 exp_ps(__m256 x) {
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-88.0f)), _mm256_set1_ps(88.0f));
  const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), x);
  r = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), r);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
  p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
  const __m256i ki = _mm256_cvtps_epi32(k);
  const __m256i emm = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(emm));
}

inline __m256 sigmoid_ps(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  return _mm256_div_ps(one, _mm256_add_ps(one, exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}

inline __m256 silu_ps(__m256 x) { return _mm256_mul_ps(x, sigmoid_ps(x)); }

inline float dot_ps(const float* a, const float* b, int n) {
  int i = 0;
  __m256 acc = _mm256_setzero_ps();
  for (; i + 8 <= n; i += 8)
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
  __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  s4 = _mm_hadd_ps(s4, s4);
  s4 = _mm_hadd_ps(s4, s4);
  float s = _mm_cvtss_f32(s4);
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}
#endif

struct Lap {
  bool on;
  std::chrono::steady_clock::time_point t;
  explicit Lap(bool enabled) : on(enabled) {
    if (on) t = std::chrono::steady_clock::now();
  }
  void add(double* slot) {
    if (!on) return;
    const auto n = std::chrono::steady_clock::now();
    *slot += std::chrono::duration<double>(n - t).count();
    t = n;
  }
};

float dot_q4_0(const uint8_t* row, const float* x, size_t nblk) {
  float sum = 0.0f;
  for (size_t b = 0; b < nblk; ++b) {
    const uint8_t* p = row + b * 18;
    const float d = f16_to_f32(*(const uint16_t*)p);
    const uint8_t* qs = p + 2;
    const float* xb = x + b * 32;
    float s = 0.0f;
    for (int i = 0; i < 16; ++i) {
      s += (float)((int)(qs[i] & 0x0F) - 8) * xb[i];
      s += (float)((int)(qs[i] >> 4) - 8) * xb[i + 16];
    }
    sum += d * s;
  }
  return sum;
}

float dot_q8_0(const uint8_t* row, const float* x, size_t nblk) {
  float sum = 0.0f;
  for (size_t b = 0; b < nblk; ++b) {
    const uint8_t* p = row + b * 34;
    const float d = f16_to_f32(*(const uint16_t*)p);
    const int8_t* qs = (const int8_t*)(p + 2);
    const float* xb = x + b * 32;
    int32_t s = 0;
    for (int i = 0; i < 32; ++i) s += (int32_t)qs[i] * (int32_t)xb[i];
    sum += d * (float)s;
  }
  return sum;
}

float dot_f32(const float* row, const float* x, size_t n) {
  float s = 0.0f;
  for (size_t i = 0; i < n; ++i) s += row[i] * x[i];
  return s;
}

float dot_q4_0_q8(const uint8_t* row, const int8_t* xq, const float* xd, size_t nblk) {
  float sum = 0.0f;
  for (size_t b = 0; b < nblk; ++b) {
    const uint8_t* p = row + b * 18;
    const float dw = f16_to_f32(*(const uint16_t*)p);
    const uint8_t* qs = p + 2;
    const int8_t* xb = xq + b * 32;
    int32_t s = 0;
    for (int i = 0; i < 16; ++i) {
      s += ((int)(qs[i] & 0x0F) - 8) * (int32_t)xb[i];
      s += ((int)(qs[i] >> 4) - 8) * (int32_t)xb[i + 16];
    }
    sum += dw * xd[b] * (float)s;
  }
  return sum;
}

float dot_q8_0_q8(const uint8_t* row, const int8_t* xq, const float* xd, size_t nblk) {
  float sum = 0.0f;
  for (size_t b = 0; b < nblk; ++b) {
    const uint8_t* p = row + b * 34;
    const float dw = f16_to_f32(*(const uint16_t*)p);
    const int8_t* qs = (const int8_t*)(p + 2);
    const int8_t* xb = xq + b * 32;
    int32_t s = 0;
    for (int i = 0; i < 32; ++i) s += (int32_t)qs[i] * (int32_t)xb[i];
    sum += dw * xd[b] * (float)s;
  }
  return sum;
}

// Per-32 symmetric int8 activation quantization (ggml block format).
void quant_x_q8_ptr(const float* x, size_t n, int8_t* q, float* d);

void quant_x_q8(const float* x, size_t n, std::vector<int8_t>& q, std::vector<float>& d) {
  q.resize(n);
  d.resize(n / 32);
  quant_x_q8_ptr(x, n, q.data(), d.data());
}

void quant_x_q8_ptr(const float* x, size_t n, int8_t* q, float* d) {
  const size_t nb = n / 32;
  for (size_t b = 0; b < nb; ++b) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float v = std::fabs(x[b * 32 + i]);
      if (v > amax) amax = v;
    }
    const float scale = amax / 127.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    // Kept as float: rounding the scale through fp16 (as ggml stores it) moved
    // the reference agreement from 0.03 to 0.05 nats mean, so this matches the
    // effective arithmetic llama.cpp uses on this machine more closely.
    d[b] = scale;
    for (int i = 0; i < 32; ++i) {
      int v = (int)std::round(x[b * 32 + i] * inv);
      if (v > 127) v = 127;
      if (v < -127) v = -127;
      q[b * 32 + i] = (int8_t)v;
    }
  }
}

#if defined(__AVX2__)
inline float hsum_ps(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

// Four rows per pass, Q4_0 18-byte blocks. Nibbles are widened to int8 with
// the -8 zero point, then maddubs takes |w| as the unsigned side and the sign
// is folded into the activation. The per-block scale pair is applied with an
// FMA into a 256-bit float accumulator, so no horizontal reduction per block.
// One Q4_0 block for one row: widen nibbles to int8 (minus the 8 zero point),
// take |w| as the unsigned maddubs side, fold the sign into the activation,
// then apply the block scale pair into the running vector accumulator.
inline __m256 q4_block_acc(const uint8_t* p, __m256i xv, __m256i ones, __m256i m4,
                           __m256i m8, float dx, __m256 acc) {
  const __m128i qb = _mm_loadu_si128((const __m128i*)(p + 2));
  const __m128i lo4 = _mm_and_si128(qb, _mm256_castsi256_si128(m4));
  const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(qb, 4), _mm256_castsi256_si128(m4));
  const __m256i w8 = _mm256_sub_epi8(_mm256_set_m128i(hi4, lo4), m8);
  const __m256i wa = _mm256_sign_epi8(w8, w8);
  const __m256i xs = _mm256_sign_epi8(xv, w8);
  const __m256i t = _mm256_maddubs_epi16(wa, xs);
  const __m256i s = _mm256_madd_epi16(t, ones);
  const float dw = f16_to_f32(*(const uint16_t*)p);
  return _mm256_fmadd_ps(_mm256_set1_ps(dw * dx), _mm256_cvtepi32_ps(s), acc);
}

inline __m256 q8_block_acc(const uint8_t* p, __m256i xv, __m256i ones, float dx, __m256 acc) {
  const __m256i w = _mm256_loadu_si256((const __m256i*)(p + 2));
  const __m256i wa = _mm256_sign_epi8(w, w);
  const __m256i xs = _mm256_sign_epi8(xv, w);
  const __m256i t = _mm256_maddubs_epi16(wa, xs);
  const __m256i s = _mm256_madd_epi16(t, ones);
  const float dw = f16_to_f32(*(const uint16_t*)p);
  return _mm256_fmadd_ps(_mm256_set1_ps(dw * dx), _mm256_cvtepi32_ps(s), acc);
}

void gemv_q4_rows(const uint8_t* base, size_t row_bytes, size_t lo, size_t hi,
                  const int8_t* xq, const float* xd, size_t nblk, float* y) {
  const __m256i m4 = _mm256_set1_epi8(0x0F);
  const __m256i m8 = _mm256_set1_epi8(8);
  const __m256i ones = _mm256_set1_epi16(1);
  size_t r = lo;
  for (; r + 8 <= hi; r += 8) {
    const uint8_t* p0 = base + r * row_bytes;
    const uint8_t* p1 = p0 + row_bytes;
    const uint8_t* p2 = p1 + row_bytes;
    const uint8_t* p3 = p2 + row_bytes;
    const uint8_t* p4 = p3 + row_bytes;
    const uint8_t* p5 = p4 + row_bytes;
    const uint8_t* p6 = p5 + row_bytes;
    const uint8_t* p7 = p6 + row_bytes;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    __m256 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (size_t b = 0; b < nblk; ++b) {
      const __m256i xv = _mm256_loadu_si256((const __m256i*)(xq + b * 32));
      const float dx = xd[b];
      a0 = q4_block_acc(p0 + b * 18, xv, ones, m4, m8, dx, a0);
      a1 = q4_block_acc(p1 + b * 18, xv, ones, m4, m8, dx, a1);
      a2 = q4_block_acc(p2 + b * 18, xv, ones, m4, m8, dx, a2);
      a3 = q4_block_acc(p3 + b * 18, xv, ones, m4, m8, dx, a3);
      a4 = q4_block_acc(p4 + b * 18, xv, ones, m4, m8, dx, a4);
      a5 = q4_block_acc(p5 + b * 18, xv, ones, m4, m8, dx, a5);
      a6 = q4_block_acc(p6 + b * 18, xv, ones, m4, m8, dx, a6);
      a7 = q4_block_acc(p7 + b * 18, xv, ones, m4, m8, dx, a7);
    }
    y[r + 0] = hsum_ps(a0);
    y[r + 1] = hsum_ps(a1);
    y[r + 2] = hsum_ps(a2);
    y[r + 3] = hsum_ps(a3);
    y[r + 4] = hsum_ps(a4);
    y[r + 5] = hsum_ps(a5);
    y[r + 6] = hsum_ps(a6);
    y[r + 7] = hsum_ps(a7);
  }
  for (; r < hi; ++r) {
    y[r] = dot_q4_0_q8(base + r * row_bytes, xq, xd, nblk);
  }
}

void gemv_q8_rows(const uint8_t* base, size_t row_bytes, size_t lo, size_t hi,
                  const int8_t* xq, const float* xd, size_t nblk, float* y) {
  const __m256i ones = _mm256_set1_epi16(1);
  size_t r = lo;
  for (; r + 8 <= hi; r += 8) {
    const uint8_t* p0 = base + r * row_bytes;
    const uint8_t* p1 = p0 + row_bytes;
    const uint8_t* p2 = p1 + row_bytes;
    const uint8_t* p3 = p2 + row_bytes;
    const uint8_t* p4 = p3 + row_bytes;
    const uint8_t* p5 = p4 + row_bytes;
    const uint8_t* p6 = p5 + row_bytes;
    const uint8_t* p7 = p6 + row_bytes;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    __m256 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (size_t b = 0; b < nblk; ++b) {
      const __m256i xv = _mm256_loadu_si256((const __m256i*)(xq + b * 32));
      const float dx = xd[b];
      a0 = q8_block_acc(p0 + b * 34, xv, ones, dx, a0);
      a1 = q8_block_acc(p1 + b * 34, xv, ones, dx, a1);
      a2 = q8_block_acc(p2 + b * 34, xv, ones, dx, a2);
      a3 = q8_block_acc(p3 + b * 34, xv, ones, dx, a3);
      a4 = q8_block_acc(p4 + b * 34, xv, ones, dx, a4);
      a5 = q8_block_acc(p5 + b * 34, xv, ones, dx, a5);
      a6 = q8_block_acc(p6 + b * 34, xv, ones, dx, a6);
      a7 = q8_block_acc(p7 + b * 34, xv, ones, dx, a7);
    }
    y[r + 0] = hsum_ps(a0);
    y[r + 1] = hsum_ps(a1);
    y[r + 2] = hsum_ps(a2);
    y[r + 3] = hsum_ps(a3);
    y[r + 4] = hsum_ps(a4);
    y[r + 5] = hsum_ps(a5);
    y[r + 6] = hsum_ps(a6);
    y[r + 7] = hsum_ps(a7);
  }
  for (; r < hi; ++r) {
    y[r] = dot_q8_0_q8(base + r * row_bytes, xq, xd, nblk);
  }
}
#endif

}  // namespace

// Defined below load(); load() needs it to dequantize short 1-D weights.
void dequant_row_flat(uint32_t qtype, const uint8_t* src, size_t n, float* out);

size_t Qwen35Model::weight_bytes() const {
  // Count whichever copy is live: the packed layout replaces raw once q4p is on.
  auto wb = [](const QW& w) { return w.raw.size() + w.q4p.size() + w.q8p_qs.size() + w.q8p_ds.size(); };
  size_t n = wb(tok_embd_);
  for (const auto& L : layers_) {
    n += wb(L.ffn_gate) + wb(L.ffn_up) + wb(L.ffn_down);
    n += wb(L.attn_q) + wb(L.attn_k) + wb(L.attn_v) + wb(L.attn_out);
    n += wb(L.qkv) + wb(L.gate) + wb(L.alpha) + wb(L.beta);
    n += wb(L.ssm_out);
  }
  return n;
}

bool Qwen35Model::load(const std::string& path, int threads, int n_ctx, std::string& err,
                       bool use_lut2, bool lut2_head, bool head_q4, bool use_q4p) {
  use_lut2_ = use_lut2;
  lut2_head_ = lut2_head;
  pool_.reset(threads, true);
  n_ctx_ = n_ctx > 0 ? n_ctx : 2048;
  if (!gguf::open(path, mi_, err)) return false;
  if (mi_.arch != "qwen35") {
    err = "arch is '" + mi_.arch + "', qwen35 loader expects 'qwen35'";
    return false;
  }
  auto gi = [&](const char* k, int dflt) {
    const std::string key = std::string("qwen35.") + k;
    auto it = mi_.i32_meta.find(key);
    if (it != mi_.i32_meta.end()) return it->second;
    auto u = mi_.u32_meta.find(key);
    if (u != mi_.u32_meta.end()) return (int)u->second;
    return dflt;
  };
  auto gf = [&](const char* k, float dflt) {
    auto it = mi_.f32_meta.find(std::string("qwen35.") + k);
    if (it != mi_.f32_meta.end()) return it->second;
    return dflt;
  };
  d_.n_layer = gi("block_count", 0);
  d_.n_embd = gi("embedding_length", 0);
  d_.n_head = gi("attention.head_count", 0);
  d_.n_kv = gi("attention.head_count_kv", d_.n_head);
  d_.head_dim = gi("attention.key_length", 0);
  d_.n_ff = gi("feed_forward_length", 0);
  d_.interval = gi("full_attention_interval", 4);
  d_.n_state = gi("ssm.state_size", 0);
  d_.n_k_heads = gi("ssm.group_count", 0);
  d_.n_v_heads = gi("ssm.time_step_rank", 0);
  d_.d_inner = gi("ssm.inner_size", 0);
  d_.conv_k = gi("ssm.conv_kernel", 4);
  d_.n_rot = gi("rope.dimension_count", 0);
  d_.eps = gf("attention.layer_norm_rms_epsilon", 1e-6f);
  d_.rope_theta = gf("rope.freq_base", 1e7f);
  d_.vocab = (int32_t)mi_.tokens.size();
  if (d_.n_v_heads > 0 && d_.d_inner > 0) d_.head_v = d_.d_inner / d_.n_v_heads;
  if (d_.n_layer <= 0 || d_.n_embd <= 0 || d_.n_head <= 0 || d_.head_dim <= 0 ||
      d_.n_state <= 0 || d_.n_v_heads <= 0 || d_.head_v <= 0) {
    err = "bad qwen35 dims";
    return false;
  }
  if (d_.n_rot <= 0) d_.n_rot = d_.head_dim;
  if (d_.n_rot % 2 != 0) d_.n_rot -= 1;

  tok_.pieces = mi_.tokens;
  tok_.scores = mi_.scores;
  tok_.types = mi_.toktypes;
  tok_.merges = mi_.merges;
  auto gi_tok = [&](const char* k, int32_t dflt) {
    auto it = mi_.i32_meta.find(std::string("tokenizer.ggml.") + k);
    if (it != mi_.i32_meta.end()) return it->second;
    auto u = mi_.u32_meta.find(std::string("tokenizer.ggml.") + k);
    if (u != mi_.u32_meta.end()) return (int32_t)u->second;
    return dflt;
  };
  tok_.bos = gi_tok("bos_token_id", 1);
  tok_.eos = gi_tok("eos_token_id", 2);
  tok_.unk = gi_tok("unknown_token_id", 0);
  tok_.pad = gi_tok("padding_token_id", -1);
  {
    auto ab = mi_.bool_meta.find("tokenizer.ggml.add_bos_token");
    tok_.add_bos = (ab == mi_.bool_meta.end()) ? false : ab->second;
  }

  index_.clear();
  for (size_t i = 0; i < mi_.tensors.size(); ++i) index_[mi_.tensors[i].name] = i;

  auto load_qw = [&](const std::string& name, QW& w) -> bool {
    size_t idx = 0;
    if (!gguf::find_tensor(mi_, name, idx)) {
      err = "missing " + name;
      return false;
    }
    const auto& ti = mi_.tensors[idx];
    if (ti.dims.size() != 2) {
      err = "expected 2-D " + name;
      return false;
    }
    w.cols = (size_t)ti.dims[0];
    w.rows = (size_t)ti.dims[1];
    w.qtype = ti.type;
    if (ti.type != gguf::Q4_0 && ti.type != gguf::Q8_0 && ti.type != gguf::F32) {
      err = "unsupported quant type on " + name;
      return false;
    }
    if (!gguf::read_tensor_bytes(path, mi_, idx, w.raw, err)) return false;
    return true;
  };
  auto load_vec = [&](const std::string& name, std::vector<float>& v, size_t want,
                      bool need) -> bool {
    size_t idx = 0;
    if (!gguf::find_tensor(mi_, name, idx)) {
      if (!need) return true;
      err = "missing " + name;
      return false;
    }
    const auto& ti = mi_.tensors[idx];
    std::vector<uint8_t> raw;
    if (!gguf::read_tensor_bytes(path, mi_, idx, raw, err)) return false;
    if (ti.type == gguf::F32) {
      v.resize(raw.size() / 4);
      std::memcpy(v.data(), raw.data(), v.size() * 4);
    } else if (ti.type == gguf::F16) {
      v.resize(raw.size() / 2);
      for (size_t i = 0; i < v.size(); ++i) v[i] = f16_to_f32(((const uint16_t*)raw.data())[i]);
    } else if (ti.type == gguf::Q8_0 || ti.type == gguf::Q4_0) {
      const size_t n = (size_t)ti.n_elems;
      v.resize(n);
      dequant_row_flat(ti.type, raw.data(), n, v.data());
    } else {
      err = "unsupported type on " + name;
      return false;
    }
    if (want > 0 && v.size() != want) {
      char b[128];
      std::snprintf(b, sizeof(b), " %s has %zu values, expected %zu", name.c_str(), v.size(), want);
      err = b;
      return false;
    }
    return true;
  };

  if (!load_qw("token_embd.weight", tok_embd_)) return false;
  if (tok_embd_.cols != (size_t)d_.n_embd) {
    err = "token_embd cols mismatch";
    return false;
  }
  if (!load_vec("output_norm.weight", out_norm_, (size_t)d_.n_embd, true)) return false;

  const size_t E = (size_t)d_.n_embd;
  const size_t qdim = (size_t)d_.n_head * d_.head_dim * 2;
  const size_t kdim = (size_t)d_.n_kv * d_.head_dim;
  const size_t C = (size_t)d_.d_inner * 3;
  layers_.resize(d_.n_layer);
  for (int il = 0; il < d_.n_layer; ++il) {
    Layer& L = layers_[il];
    L.is_attn = d_.is_attn(il);
    const std::string b = "blk." + std::to_string(il) + ".";
    if (!load_vec(b + "attn_norm.weight", L.attn_norm, E, true)) return false;
    if (!load_vec(b + "post_attention_norm.weight", L.post_norm, E, true)) return false;
    if (!load_qw(b + "ffn_gate.weight", L.ffn_gate)) return false;
    if (!load_qw(b + "ffn_up.weight", L.ffn_up)) return false;
    if (!load_qw(b + "ffn_down.weight", L.ffn_down)) return false;
    if (L.is_attn) {
      if (!load_qw(b + "attn_q.weight", L.attn_q)) return false;
      if (!load_qw(b + "attn_k.weight", L.attn_k)) return false;
      if (!load_qw(b + "attn_v.weight", L.attn_v)) return false;
      if (!load_qw(b + "attn_output.weight", L.attn_out)) return false;
      if (!load_vec(b + "attn_q_norm.weight", L.q_norm, (size_t)d_.head_dim, true)) return false;
      if (!load_vec(b + "attn_k_norm.weight", L.k_norm, (size_t)d_.head_dim, true)) return false;
      if (L.attn_q.rows != qdim || L.attn_k.rows != kdim || L.attn_v.rows != kdim ||
          L.attn_out.cols != (size_t)d_.n_head * d_.head_dim) {
        err = "attention tensor shape mismatch in " + b;
        return false;
      }
      L.kcache.assign((size_t)n_ctx_ * kdim, 0.0f);
      L.vcache.assign((size_t)n_ctx_ * kdim, 0.0f);
    } else {
      if (!load_qw(b + "attn_qkv.weight", L.qkv)) return false;
      if (!load_qw(b + "attn_gate.weight", L.gate)) return false;
      if (!load_qw(b + "ssm_alpha.weight", L.alpha)) return false;
      if (!load_qw(b + "ssm_beta.weight", L.beta)) return false;
      if (!load_qw(b + "ssm_out.weight", L.ssm_out)) return false;
      {
        std::vector<float> cw;
        if (!load_vec(b + "ssm_conv1d.weight", cw, (size_t)d_.conv_k * C, true)) return false;
        // Transpose to tap-major so the per-token conv reads contiguous memory
        // per tap (the GGUF layout is channel-major: w[c*4 + k]).
        L.conv_w.assign((size_t)d_.conv_k * C, 0.0f);
        for (size_t c = 0; c < C; ++c)
          for (int k = 0; k < d_.conv_k; ++k)
            L.conv_w[(size_t)k * C + c] = cw[c * (size_t)d_.conv_k + (size_t)k];
      }
      if (!load_vec(b + "ssm_a", L.ssm_a, (size_t)d_.n_v_heads, true)) return false;
      if (!load_vec(b + "ssm_dt.bias", L.dt_bias, (size_t)d_.n_v_heads, true)) return false;
      if (!load_vec(b + "ssm_norm.weight", L.ssm_norm, (size_t)d_.head_v, true)) return false;
      if (L.qkv.rows != C || L.gate.rows != (size_t)d_.d_inner || L.ssm_out.cols != (size_t)d_.d_inner) {
        err = "delta net tensor shape mismatch in " + b;
        return false;
      }
      L.conv_hist.assign((size_t)(d_.conv_k - 1) * C, 0.0f);
      L.mat.assign((size_t)d_.n_v_heads * d_.head_v * d_.head_v, 0.0f);
    }
  }

  // Scratch. logits_ is the largest allocation (vocab floats).
  x_.assign(E, 0.0f);
  xn_.assign(E, 0.0f);
  ox_.assign(E, 0.0f);
  fg_.assign((size_t)d_.n_ff, 0.0f);
  fu_.assign((size_t)d_.n_ff, 0.0f);
  qg_.assign(qdim, 0.0f);
  kk_.assign(kdim, 0.0f);
  vv_.assign(kdim, 0.0f);
  qbuf_.assign((size_t)d_.n_head * d_.head_dim, 0.0f);
  ak_.assign((size_t)d_.n_head * d_.head_dim, 0.0f);
  qkv_.assign(C, 0.0f);
  conv_.assign(C, 0.0f);
  z_.assign((size_t)d_.d_inner, 0.0f);
  ab_.assign((size_t)d_.n_v_heads * 2, 0.0f);
  y_.assign((size_t)d_.d_inner, 0.0f);
  if (head_q4 && tok_embd_.qtype == gguf::Q8_0 && tok_embd_.cols % 32 == 0) {
    // lm_head is 270 MB of the 526 MB read per token. Q4_0 halves it. The
    // embedding table itself stays Q8_0, so input embeddings are unchanged.
    const size_t nb = tok_embd_.cols / 32;
    head_.cols = tok_embd_.cols;
    head_.rows = tok_embd_.rows;
    head_.qtype = gguf::Q4_0;
    head_.raw.assign(tok_embd_.rows * nb * 18, 0);
    head_req_err_ = quant::q8_0_to_q4_0(tok_embd_.raw.data(), tok_embd_.cols * tok_embd_.rows,
                                        head_.raw.data());
    std::printf("MODEL: lm_head requantized Q8_0 -> Q4_0 (max rel err %.4f), %.1f MB -> %.1f MB\n",
                (double)head_req_err_, (double)tok_embd_.raw.size() / 1048576.0,
                (double)head_.raw.size() / 1048576.0);
  }
  logits_.assign((size_t)d_.vocab, 0.0f);
  if (use_lut2_) {
    // Requantize every 2-D decode tensor to the 2-bit LUT form. The 4-bit
    // Q4_0 bytes are kept so the int8 path can still be run for comparison.
    double wsum = 0.0, wnmse = 0.0;
    auto pack_one = [&](QW& w) -> bool {
      if (!pack_qw(w)) return false;
      wsum += (double)w.cols * (double)w.rows;
      wnmse += (double)w.cols * (double)w.rows * (double)w.lut.nmse;
      return true;
    };
    if (lut2_head_ && !pack_one(head_q4 && head_.rows ? head_ : tok_embd_)) {
      err = "lut2 pack failed on token_embd";
      return false;
    }
    for (int il = 0; il < d_.n_layer; ++il) {
      Layer& L = layers_[il];
      if (L.is_attn) {
        if (!pack_one(L.attn_q) || !pack_one(L.attn_k) || !pack_one(L.attn_v) ||
            !pack_one(L.attn_out)) {
          err = "lut2 pack failed on attention layer";
          return false;
        }
      } else {
        if (!pack_one(L.qkv) || !pack_one(L.gate) || !pack_one(L.alpha) ||
            !pack_one(L.beta) || !pack_one(L.ssm_out)) {
          err = "lut2 pack failed on delta layer";
          return false;
        }
      }
      if (!pack_one(L.ffn_gate) || !pack_one(L.ffn_up) || !pack_one(L.ffn_down)) {
        err = "lut2 pack failed on ffn";
        return false;
      }
    }
    lut_nmse_ = wsum > 0.0 ? (float)(wnmse / wsum) : 0.0f;
    std::printf("MODEL: 2-bit LUT packed, bytes-weighted nmse=%.4f\n", (double)lut_nmse_);
  }
  {
    // Same weights, reordered 8 rows per block so one 256-bit maddubs covers
    // two rows. No bytes added and no value changed, so this cannot move PPL.
    q4p_use_ = use_q4p;
    size_t packed = 0, raw_q4 = 0;
    auto pack_one = [&](QW& w) {
      if (w.qtype != gguf::Q4_0 || w.rows % q4p::kGroup != 0 || w.cols % 32 != 0) return;
      q4p::pack(w.raw.data(), w.rows, w.cols, w.q4p);
      w.q4p_ok = true;
      packed += w.q4p.size();
      raw_q4 += w.raw.size();
      // The Q4_0 bytes stay only for the fallback path. Holding both doubles the
      // live footprint and the page count the decoder walks every token.
      if (q4p_use_) {
        std::vector<uint8_t>().swap(w.raw);
      }
    };
    pack_one(tok_embd_);
    if (tok_embd_.qtype == gguf::Q8_0 && tok_embd_.rows % q4p::kGroup == 0 &&
        tok_embd_.cols % 32 == 0 && !(head_.rows)) {
      q4p::pack_q8(tok_embd_.raw.data(), tok_embd_.rows, tok_embd_.cols, tok_embd_.q8p_qs,
                   tok_embd_.q8p_ds);
      tok_embd_.q8p_ok = true;
    }
    if (head_.rows) pack_one(head_);
    for (int il = 0; il < d_.n_layer; ++il) {
      Layer& L = layers_[il];
      if (L.is_attn) {
        pack_one(L.attn_q);
        pack_one(L.attn_k);
        pack_one(L.attn_v);
        pack_one(L.attn_out);
      } else {
        pack_one(L.qkv);
        pack_one(L.gate);
        pack_one(L.alpha);
        pack_one(L.beta);
        pack_one(L.ssm_out);
      }
      pack_one(L.ffn_gate);
      pack_one(L.ffn_up);
      pack_one(L.ffn_down);
    }
    std::printf("MODEL: Q4_0 repacked 8-row, %.1f MB (raw %.1f MB), use=%d\n",
                (double)packed / 1048576.0, (double)raw_q4 / 1048576.0, (int)q4p_use_);
  }
  return true;
}

bool Qwen35Model::pack_qw(QW& w) {
  if (w.cols % 32 != 0 || w.rows % 16 != 0) return false;
  const size_t nblocks = w.cols / 32;
  const size_t ctiles = w.rows / 16;
  const size_t rb = w.qtype == gguf::Q4_0 ? nblocks * 18
                    : w.qtype == gguf::Q8_0 ? nblocks * 34
                                            : w.cols * 4;
  lut2::Pack& P = w.lut;
  P.idx.assign(ctiles * nblocks * 4 * 32, 0);
  P.scale.assign(nblocks * w.rows, 0);
  P.zero.assign(nblocks * w.rows, 0);
  P.rows = w.rows;
  P.cols = w.cols;
  P.nblocks = nblocks;
  std::vector<float> buf((size_t)16 * w.cols);
  lut2::Pack tile;
  double err = 0.0;
  for (size_t t = 0; t < ctiles; ++t) {
    for (int r = 0; r < 16; ++r) {
      const size_t row = t * 16 + (size_t)r;
      dequant_row_flat(w.qtype, w.raw.data() + row * rb, w.cols,
                       buf.data() + (size_t)r * w.cols);
    }
    if (!lut2::pack_from_f32(buf.data(), 16, w.cols, tile)) return false;
    std::memcpy(P.idx.data() + t * nblocks * 128, tile.idx.data(), nblocks * 128);
    for (size_t b = 0; b < nblocks; ++b) {
      std::memcpy(&P.scale[b * w.rows + t * 16], &tile.scale[b * 16], 16 * sizeof(uint16_t));
      std::memcpy(&P.zero[b * w.rows + t * 16], &tile.zero[b * 16], 16 * sizeof(uint16_t));
    }
    err += (double)tile.nmse * (double)(16 * w.cols);
  }
  P.nmse = (float)(err / ((double)w.cols * (double)w.rows));
  P.ok = true;
  w.lut_ok = true;
  return true;
}

void Qwen35Model::reset_state() {
  for (auto& L : layers_) {
    if (L.is_attn) {
      std::fill(L.kcache.begin(), L.kcache.end(), 0.0f);
      std::fill(L.vcache.begin(), L.vcache.end(), 0.0f);
    } else {
      std::fill(L.conv_hist.begin(), L.conv_hist.end(), 0.0f);
      std::fill(L.mat.begin(), L.mat.end(), 0.0f);
    }
  }
}

// Dequant a packed row where the elements are stored with dim0 contiguous.
// (Declared as a free helper in the anonymous namespace above would need the
// QW type, so it lives here as a static that takes the raw block layout.)
void dequant_row_flat(uint32_t qtype, const uint8_t* src, size_t n, float* out) {
  if (qtype == gguf::F32) {
    std::memcpy(out, src, n * 4);
    return;
  }
  if (qtype == gguf::Q8_0) {
    const size_t nblk = n / 32;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* p = src + b * 34;
      const float d = f16_to_f32(*(const uint16_t*)p);
      const int8_t* qs = (const int8_t*)(p + 2);
      for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * (float)qs[i];
    }
    return;
  }
  if (qtype == gguf::Q4_0) {
    const size_t nblk = n / 32;
    for (size_t b = 0; b < nblk; ++b) {
      const uint8_t* p = src + b * 18;
      const float d = f16_to_f32(*(const uint16_t*)p);
      const uint8_t* qs = p + 2;
      for (int i = 0; i < 16; ++i) {
        out[b * 32 + i] = d * (float)((int)(qs[i] & 0x0F) - 8);
        out[b * 32 + i + 16] = d * (float)((int)(qs[i] >> 4) - 8);
      }
    }
    return;
  }
}

void Qwen35Model::dequant_row(const QW& w, size_t row, float* out) {
  size_t row_bytes = 0;
  if (w.qtype == gguf::Q4_0) row_bytes = (w.cols / 32) * 18;
  else if (w.qtype == gguf::Q8_0) row_bytes = (w.cols / 32) * 34;
  else row_bytes = w.cols * 4;
  dequant_row_flat(w.qtype, w.raw.data() + row * row_bytes, w.cols, out);
}

bool Qwen35Model::gemv(const QW& w, const float* x, float* y, bool reuse_tables) {
  if (use_lut2_ && w.lut_ok) {
    xq_valid_ = false;  // the LUT path rewrites xq_ with its own quantization
    // Several projections share one activation vector (qkv/gate/alpha/beta and
    // the two ffn input projections). The table depends only on that vector,
    // so reuse it instead of rebuilding per matvec.
    if (!reuse_tables || !tab_valid_ || tab_cols_ != w.cols) {
      if (xq_.size() < w.cols) xq_.resize(w.cols);
      float d_x = 0.0f;
      quant::quant_f32_to_q8(x, w.cols, xq_.data(), d_x);
      lut2::build_tables(xq_.data(), w.cols, tab_);
      tab_dx_ = d_x;
      tab_cols_ = w.cols;
      tab_valid_ = true;
    }
    lut2::gemv(w.lut, tab_, xq_.data(), tab_dx_, y, pool_);
    return true;
  }
  const size_t nblk = w.cols / 32;
  const size_t row_bytes = w.qtype == gguf::Q4_0 ? nblk * 18
                          : w.qtype == gguf::Q8_0 ? nblk * 34
                                                 : w.cols * 4;
  const bool int8_act = (w.qtype == gguf::Q4_0 || w.qtype == gguf::Q8_0);
  if (int8_act) {
    if (!(reuse_tables && xq_valid_ && xq_cols_ == w.cols)) {
      quant_x_q8(x, w.cols, xq_, xd_);
      if (q4p_use_ && nblk > 0) {
        if (q4p_sx_.size() < nblk) q4p_sx_.resize(nblk);
        for (size_t b = 0; b < nblk; ++b) {
          int32_t s = 0;
          for (int i = 0; i < 32; ++i) s += (int32_t)xq_[b * 32 + i];
          q4p_sx_[b] = 8.0f * (float)s;
        }
      }
      xq_valid_ = true;
      xq_cols_ = w.cols;
    }
  } else {
    xq_valid_ = false;
  }
  if (w.q8p_ok && q4p_use_ && nblk > 0) {
    const size_t groups = w.rows / q4p::kGroup;
    const auto t0 = std::chrono::steady_clock::now();
    auto rg = [&](size_t lo, size_t hi) {
      q4p::gemv_q8(w.q8p_qs.data(), w.q8p_ds.data(), nblk, lo, hi, xq_.data(), xd_.data(),
                   y);
    };
    if (groups >= 4 && pool_.size() > 1) pool_.parallel_ranges(groups, rg);
    else rg(0, groups);
    const size_t done = groups * q4p::kGroup;
    for (size_t r = done; r < w.rows; ++r)
      y[r] = dot_q8_0_q8(w.raw.data() + r * nblk * 34, xq_.data(), xd_.data(), nblk);
    {
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
      auto& st = gemv_stats[{w.rows, w.cols}];
      st.first += ms;
      st.second += 1;
    }
    return true;
  }
  if (w.q4p_ok && q4p_use_ && nblk > 0) {
    const size_t groups = w.rows / q4p::kGroup;
    auto rg = [&](size_t lo, size_t hi) {
      q4p::gemv(w.q4p.data(), nblk, lo, hi, xq_.data(), xd_.data(), q4p_sx_.data(), y);
    };
    const auto t0 = std::chrono::steady_clock::now();
    if (groups >= 4 && pool_.size() > 1) pool_.parallel_ranges(groups, rg);
    else rg(0, groups);
    {
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
      auto& st = gemv_stats[{w.rows, w.cols}];
      st.first += ms;
      st.second += 1;
    }
    const size_t done = groups * q4p::kGroup;
    if (done < w.rows) {
      const size_t rb = nblk * 18;
      for (size_t r = done; r < w.rows; ++r)
        y[r] = dot_q4_0_q8(w.raw.data() + r * rb, xq_.data(), xd_.data(), nblk);
    }
    return true;
  }
  auto rows = [&](size_t lo, size_t hi) {
#if defined(__AVX2__)
    if (int8_act && nblk > 0 && w.cols % 32 == 0) {
      if (w.qtype == gguf::Q4_0)
        gemv_q4_rows(w.raw.data(), row_bytes, lo, hi, xq_.data(), xd_.data(), nblk, y);
      else
        gemv_q8_rows(w.raw.data(), row_bytes, lo, hi, xq_.data(), xd_.data(), nblk, y);
      return;
    }
#endif
    for (size_t r = lo; r < hi; ++r) {
      const uint8_t* p = w.raw.data() + r * row_bytes;
      float v;
      if (w.qtype == gguf::Q4_0)
        v = int8_act ? dot_q4_0_q8(p, xq_.data(), xd_.data(), nblk) : dot_q4_0(p, x, nblk);
      else if (w.qtype == gguf::Q8_0)
        v = int8_act ? dot_q8_0_q8(p, xq_.data(), xd_.data(), nblk) : dot_q8_0(p, x, nblk);
      else
        v = dot_f32((const float*)p, x, w.cols);
      y[r] = v;
    }
  };
  if (w.rows < 64 || pool_.size() == 1) {
    rows(0, w.rows);
  } else {
    // Split on whole 8-row groups so no thread inherits a short tail that the
    // kernel would finish with the ~10x slower scalar path. With rows/6 chunk
    // sizes like 598 or 171, that tail was 1-2% of the rows but a much larger
    // share of the time.
    const size_t kG = 8;
    const size_t groups = w.rows / kG;
    pool_.parallel_ranges(groups, [&](size_t lo, size_t hi) { rows(lo * kG, hi * kG); });
    if (groups * kG < w.rows) rows(groups * kG, w.rows);
  }
  return true;
}

double Qwen35Model::rms_sq(const float* x, int n) const {
  double ss = 0.0;
  int i = 0;
#if defined(__AVX2__)
  {
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
      const __m256 v = _mm256_loadu_ps(x + i);
      acc = _mm256_fmadd_ps(v, v, acc);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    ss = (double)_mm_cvtss_f32(s);
  }
#endif
  for (; i < n; ++i) ss += (double)x[i] * (double)x[i];
  return ss;
}

float Qwen35Model::inv_rms(const float* x, int n) const {
  return 1.0f / std::sqrt((float)(rms_sq(x, n) / (double)n) + d_.eps);
}

void Qwen35Model::rmsnorm(const float* x, const float* w, float* y, int n) {
  const float scale = inv_rms(x, n);
  int i = 0;
#if defined(__AVX2__)
  const __m256 vs = _mm256_set1_ps(scale);
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), vs);
    _mm256_storeu_ps(y + i, _mm256_mul_ps(v, _mm256_loadu_ps(w + i)));
  }
#endif
  for (; i < n; ++i) y[i] = x[i] * scale * w[i];
}

void Qwen35Model::rope(float* a, int pos) {
  const int half = d_.n_rot / 2;
  for (int i = 0; i < half; ++i) {
    const float freq = std::pow(d_.rope_theta, -2.0f * (float)i / (float)d_.n_rot);
    const float ang = (float)pos * freq;
    const float c = std::cos(ang);
    const float s = std::sin(ang);
    const float x0 = a[i];
    const float x1 = a[i + half];
    a[i] = x0 * c - x1 * s;
    a[i + half] = x0 * s + x1 * c;
  }
}

void Qwen35Model::ffn_layer(int il, const std::vector<float>& norm_w) {
  Layer& L = layers_[il];
  Lap lap(prof_on_);
  rmsnorm(x_.data(), norm_w.data(), xn_.data(), d_.n_embd);
  lap.add(&prof_.norms);
  gemv(L.ffn_gate, xn_.data(), fg_.data());
  gemv(L.ffn_up, xn_.data(), fu_.data(), true);
  lap.add(&prof_.matvec);
  for (int i = 0; i < d_.n_ff; ++i) fg_[i] = silu(fg_[i]) * fu_[i];
  gemv(L.ffn_down, fg_.data(), ox_.data());
  lap.add(&prof_.matvec);
  for (int i = 0; i < d_.n_embd; ++i) x_[i] += ox_[i];
}

void Qwen35Model::attn_layer(int il, int pos) {
  Layer& L = layers_[il];
  Lap lap(prof_on_);
  rmsnorm(x_.data(), L.attn_norm.data(), xn_.data(), d_.n_embd);
  lap.add(&prof_.norms);
  gemv(L.attn_q, xn_.data(), qg_.data());
  gemv(L.attn_k, xn_.data(), kk_.data(), true);
  gemv(L.attn_v, xn_.data(), vv_.data(), true);
  lap.add(&prof_.matvec);
  attn_core_body(il, pos);
  gemv(L.attn_out, ak_.data(), ox_.data());
  lap.add(&prof_.matvec);
  for (int i = 0; i < d_.n_embd; ++i) x_[i] += ox_[i];
  ffn_layer(il, L.post_norm);
}

void Qwen35Model::attn_core_body(int il, int pos) {
  Layer& L = layers_[il];
  const int hd = d_.head_dim;
  const int nq = d_.n_head * hd;
  Lap lap(prof_on_);

  // Joint QG layout: per head [Q (hd) | gate (hd)].
  for (int h = 0; h < d_.n_head; ++h) {
    const float* src = &qg_[(size_t)h * 2 * hd];
    float* dst = &qbuf_[(size_t)h * hd];
    const float scale = inv_rms(src, hd);
    for (int i = 0; i < hd; ++i) dst[i] = src[i] * scale * L.q_norm[i];
    rope(dst, pos);
  }
  const size_t kvstride = (size_t)d_.n_kv * hd;
  for (int h = 0; h < d_.n_kv; ++h) {
    const float* src = &kk_[(size_t)h * hd];
    float* kd = &L.kcache[(size_t)pos * kvstride + (size_t)h * hd];
    const float scale = inv_rms(src, hd);
    for (int i = 0; i < hd; ++i) kd[i] = src[i] * scale * L.k_norm[i];
    rope(kd, pos);
    std::memcpy(&L.vcache[(size_t)pos * kvstride + (size_t)h * hd], &vv_[(size_t)h * hd],
                (size_t)hd * sizeof(float));
  }

  const float qscale = 1.0f / std::sqrt((float)hd);
  const int group = d_.n_head / d_.n_kv;
  std::vector<float> scores((size_t)pos + 1);
  for (int h = 0; h < d_.n_head; ++h) {
    const int kvh = h / group;
    const float* qh = &qbuf_[(size_t)h * hd];
    float mx = -1e30f;
    for (int t = 0; t <= pos; ++t) {
      const float* kt = &L.kcache[(size_t)t * kvstride + (size_t)kvh * hd];
      const float s = dot_ps(qh, kt, hd) * qscale;
      scores[t] = s;
      if (s > mx) mx = s;
    }
    float sum = 0.0f;
    for (int t = 0; t <= pos; ++t) {
      scores[t] = std::exp(scores[t] - mx);
      sum += scores[t];
    }
    const float inv = 1.0f / sum;
    float* out = &ak_[(size_t)h * hd];
    for (int i = 0; i < hd; ++i) out[i] = 0.0f;
    for (int t = 0; t <= pos; ++t) {
      const float p = scores[t] * inv;
      const float* vt = &L.vcache[(size_t)t * kvstride + (size_t)kvh * hd];
      int i = 0;
#if defined(__AVX2__)
      const __m256 pv = _mm256_set1_ps(p);
      for (; i + 8 <= hd; i += 8)
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(pv, _mm256_loadu_ps(vt + i),
                                                  _mm256_loadu_ps(out + i)));
#endif
      for (; i < hd; ++i) out[i] += p * vt[i];
    }
    const float* gate = &qg_[(size_t)h * 2 * hd + hd];
    int gi = 0;
#if defined(__AVX2__)
    for (; gi + 8 <= hd; gi += 8)
      _mm256_storeu_ps(out + gi, _mm256_mul_ps(_mm256_loadu_ps(out + gi),
                                               sigmoid_ps(_mm256_loadu_ps(gate + gi))));
#endif
    for (; gi < hd; ++gi) out[gi] *= sigmoid(gate[gi]);
  }
  (void)nq;
  lap.add(&prof_.attn_core);
}

void Qwen35Model::delta_layer(int il, int pos) {
  (void)pos;
  Layer& L = layers_[il];
  Lap lap(prof_on_);
  rmsnorm(x_.data(), L.attn_norm.data(), xn_.data(), d_.n_embd);
  lap.add(&prof_.norms);
  gemv(L.qkv, xn_.data(), qkv_.data());
  gemv(L.gate, xn_.data(), z_.data(), true);
  gemv(L.alpha, xn_.data(), ab_.data(), true);
  gemv(L.beta, xn_.data(), ab_.data() + d_.n_v_heads, true);
  lap.add(&prof_.matvec);
  delta_state_body(il);
  gemv(L.ssm_out, y_.data(), ox_.data());
  lap.add(&prof_.matvec);
  for (int i = 0; i < d_.n_embd; ++i) x_[i] += ox_[i];
  ffn_layer(il, L.post_norm);
}

void Qwen35Model::delta_state_body(int il) {
  Layer& L = layers_[il];
  const int S = d_.head_v;
  const int H = d_.n_v_heads;
  const int nhist = d_.conv_k - 1;
  const size_t C = (size_t)d_.d_inner * 3;
  Lap lap(prof_on_);

  for (int h = 0; h < H; ++h) {
    const float a = ab_[h] + L.dt_bias[h];
    ab_[h] = softplus(a) * L.ssm_a[h];
    ab_[H + h] = sigmoid(ab_[H + h]);
  }

  // Causal depthwise conv, tap-major weights (contiguous per tap). Split over
  // channels so the six threads share it; the arithmetic stays scalar and in
  // the same order as before, so the values are unchanged.
  pool_.parallel_ranges(C, [&](size_t clo, size_t chi) {
    size_t c = clo;
#if defined(__AVX2__)
    for (; c + 8 <= chi; c += 8) {
      __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(&qkv_[c]),
                                 _mm256_loadu_ps(&L.conv_w[(size_t)nhist * C + c]));
      for (int k = 0; k < nhist; ++k)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(&L.conv_hist[(size_t)k * C + c]),
                              _mm256_loadu_ps(&L.conv_w[(size_t)k * C + c]), acc);
      _mm256_storeu_ps(&conv_[c], silu_ps(acc));
    }
#endif
    for (; c < chi; ++c) {
      float acc = qkv_[c] * L.conv_w[(size_t)nhist * C + c];
      for (int k = 0; k < nhist; ++k)
        acc += L.conv_hist[(size_t)k * C + c] * L.conv_w[(size_t)k * C + c];
      conv_[c] = silu(acc);
    }
  });
  for (int k = 0; k + 1 < nhist; ++k)
    std::memcpy(&L.conv_hist[(size_t)k * C], &L.conv_hist[(size_t)(k + 1) * C],
                C * sizeof(float));
  std::memcpy(&L.conv_hist[(size_t)(nhist - 1) * C], qkv_.data(), C * sizeof(float));
  lap.add(&prof_.conv);

  // L2 norm per head on q and k (ggml: rms_norm with eps/n, scaled 1/sqrt(n)).
  for (int pass = 0; pass < 2; ++pass) {
    float* base = pass == 0 ? conv_.data() : &conv_[(size_t)d_.d_inner];
    for (int h = 0; h < H; ++h) {
      float* v = base + (size_t)h * S;
      const float inv = 1.0f / std::sqrt((float)(rms_sq(v, S) / (double)S) + d_.eps / (float)S);
      const float sc = inv / std::sqrt((float)S);
      for (int i = 0; i < S; ++i) v[i] *= sc;
    }
  }

  lap.add(&prof_.norms);
  const float scale = 1.0f / std::sqrt((float)S);
  // One pass per state row: decay, dot with k, rank-1 update with delta, dot
  // with q. The naive form walked the 128x128 matrix four times per token; the
  // state is 19 MB across layers, so those walks were pure memory traffic.
  pool_.parallel_ranges((size_t)H, [&](size_t lo, size_t hi) {
    for (size_t h = lo; h < hi; ++h) {
      float* M = &L.mat[h * (size_t)S * (size_t)S];
      const float* k = &conv_[(size_t)d_.d_inner + h * (size_t)S];
      const float* qh = &conv_[h * (size_t)S];
      const float* vh = &conv_[(size_t)2 * d_.d_inner + h * (size_t)S];
      const float dec = std::exp(ab_[h]);
      const float bt = ab_[H + h];
      float* out = &y_[h * (size_t)S];
      for (int j = 0; j < S; ++j) {
        float* row = M + (size_t)j * S;
        float s = 0.0f;
        int i = 0;
#if defined(__AVX2__)
        {
          const __m256 dv = _mm256_set1_ps(dec);
          __m256 acc = _mm256_setzero_ps();
          for (; i + 8 <= S; i += 8) {
            const __m256 t = _mm256_mul_ps(_mm256_loadu_ps(row + i), dv);
            _mm256_storeu_ps(row + i, t);
            acc = _mm256_fmadd_ps(t, _mm256_loadu_ps(k + i), acc);
          }
          s = hsum_ps(acc);
        }
#endif
        for (; i < S; ++i) {
          row[i] *= dec;
          s += row[i] * k[i];
        }
        const float dj = (vh[j] - s) * bt;
        float o = 0.0f;
        i = 0;
#if defined(__AVX2__)
        {
          const __m256 djv = _mm256_set1_ps(dj);
          __m256 acc = _mm256_setzero_ps();
          for (; i + 8 <= S; i += 8) {
            const __m256 r = _mm256_fmadd_ps(_mm256_loadu_ps(k + i), djv,
                                             _mm256_loadu_ps(row + i));
            _mm256_storeu_ps(row + i, r);
            acc = _mm256_fmadd_ps(r, _mm256_loadu_ps(qh + i), acc);
          }
          o = hsum_ps(acc);
        }
#endif
        for (; i < S; ++i) {
          row[i] += dj * k[i];
          o += row[i] * qh[i];
        }
        out[j] = o * scale;
      }
    }
  });

  lap.add(&prof_.delta_state);
  // Gated RMS norm: rmsnorm(out, ssm_norm) * silu(z).
  for (int h = 0; h < H; ++h) {
    float* o = &y_[(size_t)h * S];
    const float* zh = &z_[(size_t)h * S];
    const float sc = inv_rms(o, S);
    int oi = 0;
#if defined(__AVX2__)
    {
      const __m256 vsc = _mm256_set1_ps(sc);
      for (; oi + 8 <= S; oi += 8) {
        __m256 v = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(o + oi), vsc),
                                 _mm256_loadu_ps(&L.ssm_norm[oi]));
        v = _mm256_mul_ps(v, silu_ps(_mm256_loadu_ps(zh + oi)));
        _mm256_storeu_ps(o + oi, v);
      }
    }
#endif
    for (; oi < S; ++oi) o[oi] = o[oi] * sc * L.ssm_norm[oi] * silu(zh[oi]);
  }

  lap.add(&prof_.norms);
}

void Qwen35Model::batch_reserve(int k) {
  if (k <= batch_cap_) return;
  batch_cap_ = k;
  const size_t E = (size_t)d_.n_embd;
  const size_t DI = (size_t)d_.d_inner;
  const size_t QK = DI * 3;
  const size_t QG = (size_t)d_.n_head * 2 * (size_t)d_.head_dim;
  const size_t KV = (size_t)d_.n_kv * (size_t)d_.head_dim;
  const size_t FF = (size_t)d_.n_ff;
  const size_t AH = (size_t)d_.n_head * (size_t)d_.head_dim;
  const size_t maxcols = std::max(E, std::max(QK, std::max(FF, DI)));
  bx_.resize((size_t)k * E);
  bxn_.resize((size_t)k * E);
  bqkv_.resize((size_t)k * QK);
  bz_.resize((size_t)k * DI);
  bab_.resize((size_t)k * 2 * (size_t)d_.n_v_heads);
  by_.resize((size_t)k * DI);
  bqg_.resize((size_t)k * QG);
  bkk_.resize((size_t)k * KV);
  bvv_.resize((size_t)k * KV);
  bak_.resize((size_t)k * AH);
  box_.resize((size_t)k * E);
  bfg_.resize((size_t)k * FF);
  bfu_.resize((size_t)k * FF);
  bxq_.resize((size_t)k * maxcols);
  bxd_.resize((size_t)k * (maxcols / 32));
}

void Qwen35Model::gemm_batch(const QW& w, int k, const float* X, float* Y) {
  const size_t cols = w.cols, rows = w.rows, nblk = cols / 32;
  if (k <= 0) return;
  if (!(w.q4p_ok && q4p_use_ && !use_lut2_ && nblk > 0 && rows % q4p::kGroup == 0 &&
        cols % 32 == 0)) {
    for (int t = 0; t < k; ++t) gemv(w, X + (size_t)t * cols, Y + (size_t)t * rows);
    return;
  }
  if (bxq_.size() < (size_t)k * cols) bxq_.resize((size_t)k * cols);
  if (bxd_.size() < (size_t)k * nblk) bxd_.resize((size_t)k * nblk);
  for (int t = 0; t < k; ++t)
    quant_x_q8_ptr(X + (size_t)t * cols, cols, bxq_.data() + (size_t)t * cols,
                   bxd_.data() + (size_t)t * nblk);
  const size_t groups = rows / q4p::kGroup;
  auto rg = [&](size_t lo, size_t hi) {
    q4p::gemm(w.q4p.data(), nblk, lo, hi, k, bxq_.data(), bxd_.data(), Y, rows);
  };
  if (groups >= 4 && pool_.size() > 1) pool_.parallel_ranges(groups, rg);
  else rg(0, groups);
}

void Qwen35Model::ffn_layer_batch(int il, int k, const std::vector<float>& norm_w) {
  Layer& L = layers_[il];
  const size_t E = (size_t)d_.n_embd, FF = (size_t)d_.n_ff;
  for (int t = 0; t < k; ++t)
    rmsnorm(bx_.data() + (size_t)t * E, norm_w.data(), bxn_.data() + (size_t)t * E,
            d_.n_embd);
  gemm_batch(L.ffn_gate, k, bxn_.data(), bfg_.data());
  gemm_batch(L.ffn_up, k, bxn_.data(), bfu_.data());
  for (int t = 0; t < k; ++t) {
    float* g = bfg_.data() + (size_t)t * FF;
    const float* u = bfu_.data() + (size_t)t * FF;
    for (size_t i = 0; i < FF; ++i) g[i] = silu(g[i]) * u[i];
  }
  gemm_batch(L.ffn_down, k, bfg_.data(), box_.data());
  for (int t = 0; t < k; ++t)
    for (size_t i = 0; i < E; ++i) bx_[(size_t)t * E + i] += box_[(size_t)t * E + i];
}

void Qwen35Model::delta_layer_batch(int il, int k) {
  Layer& L = layers_[il];
  const size_t E = (size_t)d_.n_embd, DI = (size_t)d_.d_inner;
  const size_t H = (size_t)d_.n_v_heads;
  for (int t = 0; t < k; ++t)
    rmsnorm(bx_.data() + (size_t)t * E, L.attn_norm.data(), bxn_.data() + (size_t)t * E,
            d_.n_embd);
  gemm_batch(L.qkv, k, bxn_.data(), bqkv_.data());
  gemm_batch(L.gate, k, bxn_.data(), bz_.data());
  for (int t = 0; t < k; ++t) {
    const float* xn = bxn_.data() + (size_t)t * E;
    std::memcpy(qkv_.data(), bqkv_.data() + (size_t)t * DI * 3, DI * 3 * sizeof(float));
    std::memcpy(z_.data(), bz_.data() + (size_t)t * DI, DI * sizeof(float));
    // alpha/beta are 16 rows; batching them buys nothing over a direct call.
    gemv(L.alpha, xn, ab_.data());
    gemv(L.beta, xn, ab_.data() + H);
    delta_state_body(il);
    std::memcpy(by_.data() + (size_t)t * DI, y_.data(), DI * sizeof(float));
  }
  gemm_batch(L.ssm_out, k, by_.data(), box_.data());
  for (int t = 0; t < k; ++t)
    for (size_t i = 0; i < E; ++i) bx_[(size_t)t * E + i] += box_[(size_t)t * E + i];
  ffn_layer_batch(il, k, L.post_norm);
}

void Qwen35Model::attn_layer_batch(int il, int k, int pos0) {
  Layer& L = layers_[il];
  const size_t E = (size_t)d_.n_embd;
  const size_t QG = (size_t)d_.n_head * 2 * (size_t)d_.head_dim;
  const size_t KV = (size_t)d_.n_kv * (size_t)d_.head_dim;
  const size_t AH = (size_t)d_.n_head * (size_t)d_.head_dim;
  for (int t = 0; t < k; ++t)
    rmsnorm(bx_.data() + (size_t)t * E, L.attn_norm.data(), bxn_.data() + (size_t)t * E,
            d_.n_embd);
  gemm_batch(L.attn_q, k, bxn_.data(), bqg_.data());
  gemm_batch(L.attn_k, k, bxn_.data(), bkk_.data());
  gemm_batch(L.attn_v, k, bxn_.data(), bvv_.data());
  for (int t = 0; t < k; ++t) {
    std::memcpy(qg_.data(), bqg_.data() + (size_t)t * QG, QG * sizeof(float));
    std::memcpy(kk_.data(), bkk_.data() + (size_t)t * KV, KV * sizeof(float));
    std::memcpy(vv_.data(), bvv_.data() + (size_t)t * KV, KV * sizeof(float));
    attn_core_body(il, pos0 + t);
    std::memcpy(bak_.data() + (size_t)t * AH, ak_.data(), AH * sizeof(float));
  }
  gemm_batch(L.attn_out, k, bak_.data(), box_.data());
  for (int t = 0; t < k; ++t)
    for (size_t i = 0; i < E; ++i) bx_[(size_t)t * E + i] += box_[(size_t)t * E + i];
  ffn_layer_batch(il, k, L.post_norm);
}

bool Qwen35Model::prefill_chunk(const std::vector<int32_t>& toks, int pos0,
                                bool want_logits, std::string& err) {
  const int k = (int)toks.size();
  if (k <= 0) {
    err = "empty chunk";
    return false;
  }
  for (int t = 0; t < k; ++t) {
    if (toks[t] < 0 || toks[t] >= d_.vocab) {
      err = "token id out of range";
      return false;
    }
    if (pos0 + t < 0 || pos0 + t >= n_ctx_) {
      err = "position beyond n_ctx";
      return false;
    }
  }
  const size_t E = (size_t)d_.n_embd;
  batch_reserve(k);
  for (int t = 0; t < k; ++t)
    dequant_row(tok_embd_, (size_t)toks[t], bx_.data() + (size_t)t * E);
  for (int il = 0; il < d_.n_layer; ++il) {
    if (layers_[il].is_attn) attn_layer_batch(il, k, pos0);
    else delta_layer_batch(il, k);
  }
  std::memcpy(x_.data(), bx_.data() + (size_t)(k - 1) * E, E * sizeof(float));
  prof_.steps += (uint64_t)k;
  if (want_logits) {
    rmsnorm(x_.data(), out_norm_.data(), xn_.data(), d_.n_embd);
    Lap head_lap(prof_on_);
    gemv(head_.rows ? head_ : tok_embd_, xn_.data(), logits_.data());
    head_lap.add(&prof_.head);
  }
  return true;
}

bool Qwen35Model::decode_step_internal(int32_t token, int pos, std::string& err,
                                       bool want_logits) {
  if (token < 0 || token >= d_.vocab) {
    err = "token id out of range";
    return false;
  }
  if (pos < 0 || pos >= n_ctx_) {
    err = "position beyond n_ctx";
    return false;
  }
  dequant_row(tok_embd_, (size_t)token, x_.data());
  for (int il = 0; il < d_.n_layer; ++il) {
    if (layers_[il].is_attn) attn_layer(il, pos);
    else delta_layer(il, pos);
  }
  if (!want_logits) return true;
  rmsnorm(x_.data(), out_norm_.data(), xn_.data(), d_.n_embd);
  Lap head_lap(prof_on_);
  gemv(head_.rows ? head_ : tok_embd_, xn_.data(), logits_.data());
  head_lap.add(&prof_.head);
  ++prof_.steps;
  return true;
}

bool Qwen35Model::decode_step(int32_t token, int pos, std::vector<float>& logits,
                              std::string& err) {
  if (!decode_step_internal(token, pos, err)) return false;
  logits = logits_;
  return true;
}

bool Qwen35Model::generate_timed(const std::vector<int32_t>& prompt, int max_new,
                                 const SamplerConfig& scfg, std::vector<int32_t>& out,
                                 std::string& err, double* prefill_s, double* decode_s) {
  using clock = std::chrono::steady_clock;
  out.clear();
  if (prompt.empty()) {
    err = "empty prompt";
    return false;
  }
  const auto t0 = clock::now();
  if (batch_prefill_ && prompt.size() > 1) {
    const int kChunk = 64;
    for (size_t i = 0; i < prompt.size(); i += (size_t)kChunk) {
      const size_t n = std::min<size_t>((size_t)kChunk, prompt.size() - i);
      std::vector<int32_t> chunk(prompt.begin() + i, prompt.begin() + i + n);
      const bool last = (i + n == prompt.size());
      if (!prefill_chunk(chunk, (int)i, last, err)) return false;
    }
  } else {
    for (size_t i = 0; i < prompt.size(); ++i) {
      // Only the last prompt token needs the lm_head (258 MB of the 526 MB read).
      if (!decode_step_internal(prompt[i], (int)i, err, i + 1 == prompt.size()))
        return false;
    }
  }
  const auto t1 = clock::now();
  uint64_t rng = scfg.seed ? scfg.seed : 0x9E3779B97F4A7C15ull;
  for (int i = 0; i < max_new; ++i) {
    const int32_t next = sample_logits(logits_.data(), (size_t)d_.vocab, scfg, rng);
    out.push_back(next);
    if (i + 1 < max_new) {
      if (!decode_step_internal(next, (int)(prompt.size() + i), err)) return false;
    }
  }
  const auto t2 = clock::now();
  if (prefill_s) *prefill_s = std::chrono::duration<double>(t1 - t0).count();
  if (decode_s) *decode_s = std::chrono::duration<double>(t2 - t1).count();
  return true;
}

}  // namespace ours
