// main.cpp: CLI (info|gemm|kv|h4|spec|run|roofline).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

#include "bench.h"
#include "engine.h"
#include "gguf.h"
#include "kv_q8.h"
#include "lut_gemm.h"
#include "model.h"
#include "qwen35.h"
#include "models.h"
#include "ngram_spec.h"
#include "quant.h"

namespace ours {

static std::string default_model() {
#ifdef OURS_DEFAULT_MODEL
  return OURS_DEFAULT_MODEL;
#else
  return std::string();
#endif
}

static double now_s() {
  using clock = std::chrono::steady_clock;
  return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
             clock::now().time_since_epoch())
             .count() *
         1e-9;
}

int run_roofline(double bw_gbs, double gguf_bytes, double tg_meas) {
  // bw_gbs is decimal GB/s (1e9 B/s), ceiling = bytes_per_s / bytes_per_token.
  // 40-60% of STREAM is healthy, <30% means a config problem (threads, swap,
  // offload, KV).
  constexpr double kHealthyLo = 0.40, kHealthyHi = 0.60, kMisconfig = 0.30;
  constexpr double kBytesPerGBDecimal = 1e9;
  if (bw_gbs <= 0 || gguf_bytes <= 0 || tg_meas <= 0) {
    std::printf("ROOFLINE: invalid args (need --bw GB/s --bytes GGUF --tg meas).\n");
    return 2;
  }
  double plafon = bw_gbs * kBytesPerGBDecimal / gguf_bytes;
  double rasio = tg_meas / plafon;
  std::printf("ROOFLINE: bw=%.2fGB/s(decimal) bytes=%.0f plafon=%.2f tok/s meas=%.2f ratio=%.2f\n",
              bw_gbs, gguf_bytes, plafon, tg_meas, rasio);
  if (rasio >= kHealthyLo && rasio <= kHealthyHi) {
    std::printf("VERDICT: HEALTHY (40-60%%). Engine near roofline; blame model size.\n");
    return 0;
  }
  if (rasio < kMisconfig) {
    std::printf("VERDICT: MISCONFIGURED (<30%%). Fix threads/swap/-b first; NOT a reason to switch engines.\n");
    return 1;
  }
  std::printf("VERDICT: GRAY. Further triage (partial offload? KV?).\n");
  return 1;
}

int run_info_real(const std::string& model_path) {
  gguf::ModelInfo mi;
  std::string err;
  if (!gguf::open(model_path, mi, err)) {
    std::printf("INFO: %s\n", err.c_str());
    return 2;
  }
  std::printf("INFO: file=%s arch=%s version=%u tensors=%zu data_start=%llu file_size=%llu\n",
              model_path.c_str(), mi.arch.empty() ? "?" : mi.arch.c_str(), mi.version,
              mi.tensors.size(), (unsigned long long)mi.data_start,
              (unsigned long long)mi.file_size);
  std::map<uint32_t, int> counts;
  for (auto& t : mi.tensors) counts[t.type]++;
  for (auto& kv : counts)
    std::printf("INFO: type %s x%d\n", gguf::type_name(kv.first).c_str(), kv.second);
  std::string arch = mi.arch.empty() ? "llama" : mi.arch;
  auto gi = [&](const std::string& k) -> long long {
    auto it = mi.u32_meta.find(arch + "." + k);
    if (it != mi.u32_meta.end()) return it->second;
    auto j = mi.i32_meta.find(arch + "." + k);
    if (j != mi.i32_meta.end()) return j->second;
    return -1;
  };
  std::printf("INFO: arch %s block=%lld embd=%lld heads=%lld kv=%lld ff=%lld vocab_tok=%zu\n",
              arch.c_str(), gi("block_count"), gi("embedding_length"),
              gi("attention.head_count"), gi("attention.head_count_kv"),
              gi("feed_forward_length"), mi.tokens.size());
  for (size_t i = 0; i < mi.tensors.size() && i < 40; ++i) {
    const auto& t = mi.tensors[i];
    std::printf("INFO: [%zu] %s type=%s ndim=%zu n=%llu bytes=%llu\n", i, t.name.c_str(),
                gguf::type_name(t.type).c_str(), t.dims.size(),
                (unsigned long long)t.n_elems,
                (unsigned long long)gguf::tensor_nbytes(t));
  }
  return 0;
}

// Real activation for H1/H4: first token_embd row (real model vector), Q8-quantized.
static bool real_act_from_model(const std::string& model_path, std::vector<int8_t>& q8, float& dx,
                                size_t n_cols, std::string& err) {
  gguf::ModelInfo mi;
  if (!gguf::open(model_path, mi, err)) return false;
  size_t idx = mi.tensors.size();
  if (!gguf::find_tensor(mi, "token_embd.weight", idx)) { err = "missing token_embd.weight"; return false; }
  std::vector<uint8_t> raw;
  if (!gguf::read_tensor_bytes(model_path, mi, idx, raw, err)) return false;
  const auto& ti = mi.tensors[idx];
  if (ti.dims.size() != 2) { err = "token_embd not 2-D"; return false; }
  std::vector<float> row;
  if (!quant::dequant_row_to_f32(ti.type, raw.data(), raw.size(), (size_t)ti.dims[0],
                                 (size_t)ti.dims[1], 0, row, err)) return false;
  if (row.size() < n_cols) { err = "embd narrower than GEMM cols"; return false; }
  q8.assign(n_cols, 0);
  quant::quant_f32_to_q8(row.data(), n_cols, q8.data(), dx);
  return true;
}

int run_gemm_real(const std::string& model_path, int threads, int repeats) {
  gguf::ModelInfo mi;
  std::string err;
  if (!gguf::open(model_path, mi, err)) {
    std::printf("GEMM: gguf open failed: %s\n", err.c_str());
    return 2;
  }
  size_t ti = mi.tensors.size();
  for (size_t i = 0; i < mi.tensors.size(); ++i) {
    const auto& t = mi.tensors[i];
    if (t.type == gguf::Q4_0 && t.dims.size() == 2) { ti = i; break; }
  }
  if (ti >= mi.tensors.size()) {
    std::printf("GEMM: no Q4_0 2-D tensor; full-model path covers K-quants via ours run.\n");
    std::printf("GEMM: use 'ours run --model' for Q4_K_M models.\n");
    return 2;
  }
  Engine eng;
  if (!eng.open_gguf(model_path, err)) {
    std::printf("GEMM: reopen failed: %s\n", err.c_str());
    return 2;
  }
  eng.pool().reset(threads, true);
  const auto& t = mi.tensors[ti];
  size_t cols = (size_t)t.dims[0];
  size_t rows = (size_t)t.dims[1];
  size_t use_rows = rows < 32 ? rows : 32;
  std::vector<std::vector<uint8_t>> trows;
  std::vector<std::vector<float>> srows;
  std::vector<uint8_t> raw_all;
  if (!gguf::read_tensor_bytes(model_path, mi, ti, raw_all, err)) {
    std::printf("GEMM: read tensor failed: %s\n", err.c_str());
    return 2;
  }
  size_t row_bytes = (cols / 32) * 18;
  for (size_t r = 0; r < use_rows; ++r) {
    std::vector<uint8_t> nib;
    std::vector<float> sc;
    if (!gguf::q4_0_to_prod(raw_all.data() + r * row_bytes, row_bytes, nib, sc)) {
      std::printf("GEMM: row conversion failed at row %zu\n", r);
      return 2;
    }
    trows.push_back(std::move(nib));
    srows.push_back(std::move(sc));
  }
  std::vector<int8_t> q8;
  float dx = 0.03f;
  if (!real_act_from_model(model_path, q8, dx, cols, err)) {
    std::printf("GEMM: real act failed: %s\n", err.c_str());
    return 2;
  }
  for (size_t r = 0; r < use_rows; ++r) {
    float ref = quant::q4_blockscales_dot(cols, trows[r].data(), srows[r].data(), srows[r].size(), q8.data(), dx);
    float got = 0;
    {
      std::vector<std::vector<uint8_t>> one{trows[r]};
      std::vector<std::vector<float>> one_s{srows[r]};
      std::vector<float> o;
      eng.gemv_rows(one, one_s, q8.data(), dx, o);
      got = o[0];
    }
    double diff = std::fabs((double)ref - (double)got);
    if (diff > 1e-3 * (1.0 + std::fabs((double)ref))) {
      std::printf("GEMM row %zu CHECKSUM-FAIL ref=%.6f got=%.6f diff=%.6g\n", r, ref, got, diff);
      return 1;
    }
  }
  volatile float sink = 0;
  double t0 = now_s();
  for (int k = 0; k < repeats; ++k)
    for (size_t r = 0; r < use_rows; ++r)
      sink += quant::q4_blockscales_dot(cols, trows[r].data(), srows[r].data(), srows[r].size(), q8.data(), dx);
  double t1 = now_s();
  for (int k = 0; k < repeats; ++k) {
    std::vector<float> o;
    eng.gemv_rows(trows, srows, q8.data(), dx, o);
    for (auto v : o) sink += v;
  }
  double t2 = now_s();
  (void)sink;
  double single = (t1 - t0) / (repeats > 0 ? repeats : 1) / (use_rows ? use_rows : 1);
  double pooled = (t2 - t1) / (repeats > 0 ? repeats : 1) / (use_rows ? use_rows : 1);
  std::printf("GEMM-REAL tensor=%s rows=%zu cols=%zu threads=%d\n", t.name.c_str(), use_rows, cols, threads);
  std::printf("GEMM-REAL single=%.3fus pooled=%.3fus speedup=%.2f CHECKSUM-OK\n",
              single * 1e6, pooled * 1e6, single / (pooled > 0 ? pooled : 1e-9));
  std::printf("NOTE: act = token_embd row 0 slice (real model vector, Q8).\n");
  return 0;
}

static int parse_depths(const std::string& s, std::vector<int>& out) {
  out.clear();
  std::string cur;
  for (size_t i = 0; i <= s.size(); ++i) {
    char c = i < s.size() ? s[i] : ',';
    if (c == ',' || c == ' ' || c == '\0') {
      if (!cur.empty()) {
        int mult = 1, v = 0;
        std::string num = cur;
        if (num.size() > 1 && (num.back() == 'K' || num.back() == 'k')) {
          mult = 1024;
          num.pop_back();
        }
        v = std::atoi(num.c_str());
        if (v > 0) out.push_back(v * mult);
        cur.clear();
      }
    } else cur.push_back(c);
  }
  if (out.empty()) out = {2048, 8192, 16384, 32768};
  return 0;
}

int run_kv_real(const std::string& model_path, const std::string& depths) {
  gguf::ModelInfo mi;
  std::string err;
  if (!gguf::open(model_path, mi, err)) {
    std::printf("KV: gguf open failed: %s\n", err.c_str());
    return 2;
  }
  std::string arch = mi.arch.empty() ? "llama" : mi.arch;
  auto getu = [&](const std::string& k) -> int {
    auto f = mi.u32_meta.find(k);
    if (f != mi.u32_meta.end()) return (int)f->second;
    auto g = mi.i32_meta.find(k);
    if (g != mi.i32_meta.end()) return (int)g->second;
    return -1;
  };
  int n_head = 8, head_dim = 128;
  int hk = getu(arch + ".attention.head_count_kv");
  int emb = getu(arch + ".embedding_length");
  int hq = getu(arch + ".attention.head_count");
  if (hk > 0) n_head = hk;
  if (hq > 0 && emb > 0 && (emb % hq) == 0) head_dim = emb / hq;
  std::vector<int> Ls;
  parse_depths(depths, Ls);
  // K/V vectors cycle rows of the model's own attn_k/attn_v weights
  // (dequantized to f32). Reports wire vs resident bytes plus the
  // quantize-dequantize roundtrip error (max-abs + MSE vs f32).
  size_t ik = mi.tensors.size(), iv = mi.tensors.size();
  bool has_k = gguf::find_tensor(mi, "blk.0.attn_k.weight", ik);
  bool has_v = gguf::find_tensor(mi, "blk.0.attn_v.weight", iv);
  if (!has_k || !has_v) {
    std::printf("KV: REFUSED (needs blk.0.attn_k/v.weight).\n");
    return 2;
  }
  std::vector<uint8_t> rawk, rawv;
  if (!gguf::read_tensor_bytes(model_path, mi, ik, rawk, err) ||
      !gguf::read_tensor_bytes(model_path, mi, iv, rawv, err)) {
    std::printf("KV: read attn_k/v failed: %s\n", err.c_str());
    return 2;
  }
  const auto& tk = mi.tensors[ik];
  const auto& tv = mi.tensors[iv];
  if (tk.dims.size() != 2 || tv.dims.size() != 2) {
    std::printf("KV: REFUSED (attn_k/v not 2-D in this arch).\n");
    return 2;
  }
  size_t kc = (size_t)tk.dims[0], kr = (size_t)tk.dims[1];
  size_t vc = (size_t)tv.dims[0], vr = (size_t)tv.dims[1];
  size_t need = (size_t)n_head * (size_t)head_dim;
  std::printf("KV-REAL arch=%s heads_kv=%d head_dim=%d (K/V from blk.0 weights)\n",
              arch.c_str(), n_head, head_dim);
  for (int L : Ls) {
    KvCacheQ8 kv(n_head, head_dim);
    std::vector<float> krow(need), vrow(need);
    double max_abs = 0.0, se_sum = 0.0;
    long long se_n = 0;
    for (int pp = 0; pp < L; ++pp) {
      // Cycle weight rows deterministically, then slice/pad to [n_head*head_dim].
      std::vector<float> wk, wv;
      std::string e2;
      size_t rk = (size_t)pp % (kr ? kr : 1), rv = (size_t)pp % (vr ? vr : 1);
      if (!quant::dequant_row_to_f32(tk.type, rawk.data(), rawk.size(), kc, kr, rk, wk, e2) ||
          !quant::dequant_row_to_f32(tv.type, rawv.data(), rawv.size(), vc, vr, rv, wv, e2)) {
        std::printf("KV: dequant row failed at p=%d: %s\n", pp, e2.c_str());
        return 1;
      }
      for (size_t i = 0; i < need; ++i) {
        krow[i] = wk[i % wk.size()];
        vrow[i] = wv[i % wv.size()];
      }
      kv.append(krow.data(), vrow.data());
      // Roundtrip error on this token: reload and compare to source.
      const auto& b = kv.blocks.back();
      int blen = b.len;
      std::vector<float> rkq((size_t)head_dim), rvq((size_t)head_dim);
      for (int h = 0; h < n_head; ++h) {
        b.load_k_row(h, blen - 1, rkq.data());
        b.load_v_row(h, blen - 1, rvq.data());
        for (int d = 0; d < head_dim; ++d) {
          size_t j = (size_t)h * (size_t)head_dim + (size_t)d;
          double ek = (double)rkq[d] - (double)krow[j];
          double ev = (double)rvq[d] - (double)vrow[j];
          double a = ek < 0 ? -ek : ek, c = ev < 0 ? -ev : ev;
          if (a > max_abs) max_abs = a;
          if (c > max_abs) max_abs = c;
          se_sum += ek * ek + ev * ev;
          se_n += 2;
        }
      }
    }
    std::size_t wire = kv.bytes_wire_total();
    std::size_t res = kv.bytes_total();
    std::size_t fp16 = kv.bytes_fp16_same_len();
    // H2 resident contract when float history is disabled (decode mode):
    // K+V int8 (1 byte/value) + one float32 scale per 32-value group, no history.
    const std::size_t nd = (std::size_t)n_head * (std::size_t)head_dim;
    const std::size_t ngrp = kv.blocks.empty() ? 0 : (std::size_t)kv.blocks[0].ngroup;
    std::size_t res_nohist = (std::size_t)L * nd * 2 + (std::size_t)L * ngrp * 4 * 2;
    double mse = se_n ? se_sum / (double)se_n : 0.0;
    std::printf("KV-REAL L=%d wire=%zu resident=%zu resident_nohist=%zu fp16=%zu "
                "wire_ratio=%.2f resident_ratio=%.2f resident_nohist_ratio=%.2f maxabs=%.4f mse=%.6f\n",
                L, wire, res, res_nohist, fp16,
                (double)fp16 / (double)(wire ? wire : 1),
                (double)fp16 / (double)(res ? res : 1),
                (double)fp16 / (double)(res_nohist ? res_nohist : 1), max_abs, mse);
  }
  std::printf("NOTE: H2 needs wire_ratio~=2 with small maxabs/MSE at <=8K plus\n"
              "      same-box decode timing. Bytes alone are not a pass.\n");
  return 0;
}

// Dispatch-cost microbench: separates pool synchronisation from arithmetic on
// the exact shape the decode path uses (288 rows x 288 inputs).
//   dispatch_empty : parallel_for with an empty body  -> pure sync cost
//   dispatch_mac   : same, body = one 288-element dot -> sync + real work
//   serial_mac     : the same dots on the calling thread, no pool
int run_pool_bench(int threads, int iters) {
  const size_t n = 288, k = 288;
  std::vector<float> a(k), b(n * k);
  for (size_t i = 0; i < k; ++i) a[i] = (float)((int)(i % 17) - 8) * 0.01f;
  for (size_t i = 0; i < b.size(); ++i) b[i] = (float)((int)(i % 13) - 6) * 0.01f;
  float sink = 0.0f;
  ThreadPool pool(threads, true);
  auto now = []() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(C::now().time_since_epoch()).count();
  };
  for (int i = 0; i < 300; ++i) pool.parallel_for(n, [](size_t) {});
  double t0 = now();
  for (int i = 0; i < iters; ++i) pool.parallel_for(n, [](size_t) {});
  const double empty_us = (now() - t0) / iters;

  auto body = [&](size_t r) {
    const float* bp = b.data() + r * k;
    float acc = 0.0f;
    for (size_t j = 0; j < k; ++j) acc += bp[j] * a[j];
    sink += acc;
  };
  const int mac_iters = iters / 10 > 0 ? iters / 10 : 1;
  for (int i = 0; i < 20; ++i) pool.parallel_for(n, body);
  t0 = now();
  for (int i = 0; i < mac_iters; ++i) pool.parallel_for(n, body);
  const double pool_us = (now() - t0) / mac_iters;

  for (int i = 0; i < 20; ++i)
    for (size_t r = 0; r < n; ++r) body(r);
  t0 = now();
  for (int i = 0; i < mac_iters; ++i)
    for (size_t r = 0; r < n; ++r) body(r);
  const double serial_us = (now() - t0) / mac_iters;

  std::printf("POOL threads=%d pool_size=%d rows=%zu n_in=%zu iters=%d\n", threads, pool.size(),
              n, k, iters);
  std::printf("POOL dispatch_empty %.2f us/call\n", empty_us);
  std::printf("POOL dispatch_mac   %.2f us/call (%.1f K-MAC)\n", pool_us, n * k / 1000.0);
  std::printf("POOL serial_mac     %.2f us/call (%.1f K-MAC)\n", serial_us, n * k / 1000.0);
  std::printf("POOL verdict dispatch %s arithmetic at %d thread(s); serial/mac+dispatch speedup %.2fx\n",
              pool_us < serial_us ? "pays off" : "costs more than the work it parallelises",
              threads, serial_us / pool_us);
  if (sink == 12345.678f) std::printf("POOL sink %.3f\n", sink);
  return 0;
}

int run_h4_real(const std::string& model_path, int threads) {
  // H4: tiled-32 + persistent pool vs serial naive, same integer-dot on the
  // same Q4_0 rows + token_embd activation.
  gguf::ModelInfo mi;
  std::string err;
  if (!gguf::open(model_path, mi, err)) {
    std::printf("H4: gguf open failed: %s\n", err.c_str());
    return 2;
  }
  size_t ti = mi.tensors.size();
  for (size_t i = 0; i < mi.tensors.size(); ++i) {
    const auto& t = mi.tensors[i];
    if (t.type == gguf::Q4_0 && t.dims.size() == 2) { ti = i; break; }
  }
  if (ti >= mi.tensors.size()) {
    std::printf("H4: no Q4_0 2-D tensor in %s\n", model_path.c_str());
    return 2;
  }
  Engine eng;
  if (!eng.open_gguf(model_path, err)) {
    std::printf("H4: reopen failed: %s\n", err.c_str());
    return 2;
  }
  eng.pool().reset(threads, true);
  const auto& t = mi.tensors[ti];
  size_t cols = (size_t)t.dims[0];
  size_t rows = (size_t)t.dims[1];
  if (cols % 32 != 0) {
    std::printf("H4: Q4_0 cols not multiple of 32\n");
    return 2;
  }
  size_t m = rows < 128 ? rows : 128;
  std::vector<uint8_t> raw_all;
  if (!gguf::read_tensor_bytes(model_path, mi, ti, raw_all, err)) {
    std::printf("H4: read failed: %s\n", err.c_str());
    return 2;
  }
  size_t row_bytes = (cols / 32) * 18;
  std::size_t nb = (cols + 31) / 32;
  std::vector<std::vector<uint8_t>> trows;
  std::vector<std::vector<float>> srows;
  for (size_t r = 0; r < m; ++r) {
    std::vector<uint8_t> nib;
    std::vector<float> sc;
    if (!gguf::q4_0_to_prod(raw_all.data() + r * row_bytes, row_bytes, nib, sc)) return 2;
    trows.push_back(std::move(nib));
    srows.push_back(std::move(sc));
  }
  std::vector<int8_t> q8;
  float dx = 0.03f;
  if (!real_act_from_model(model_path, q8, dx, cols, err)) {
    std::printf("H4: real act failed: %s\n", err.c_str());
    return 2;
  }
  // Tiled arena: 64B-aligned, best-effort huge-page advice (logged, not required).
  std::vector<const uint8_t*> rowptrs(m);
  for (size_t r = 0; r < m; ++r) rowptrs[r] = trows[r].data();
  std::size_t arena_bytes = q4_tiled_bytes(m, cols);
  uint8_t* arena = q4_tiled_alloc(arena_bytes);
  if (!arena) {
    std::printf("H4: arena alloc failed (%zu bytes)\n", arena_bytes);
    return 2;
  }
  pack_q4_tiled_mat(m, cols, rowptrs.data(), arena);
  std::vector<float> scales_tiled(m * nb);
  for (size_t r = 0; r < m; ++r)
    for (std::size_t b = 0; b < nb; ++b) scales_tiled[r * nb + b] = srows[r][b];
  bool hp = advise_hugepages(arena, arena_bytes);
  std::vector<float> ref(m);
  for (size_t r = 0; r < m; ++r)
    ref[r] = quant::q4_blockscales_dot(cols, trows[r].data(), srows[r].data(), srows[r].size(), q8.data(), dx);
  const int REPS = 10;
  volatile float sink = 0;
  double t0 = now_s();
  for (int k = 0; k < REPS; ++k) {
    for (size_t r = 0; r < m; ++r)
      sink += quant::q4_blockscales_dot(cols, trows[r].data(), srows[r].data(), srows[r].size(), q8.data(), dx);
  }
  double t1 = now_s();
  for (int k = 0; k < REPS; ++k) {
    std::vector<float> tmp(m);
    q4_blockscales_gemv_tiled_pool(m, cols, arena, scales_tiled.data(), q8.data(), dx, tmp.data(), eng.pool());
    for (auto v : tmp) sink += v;
  }
  double t2 = now_s();
  (void)sink;
  std::vector<float> chk(m);
  q4_blockscales_gemv_tiled_pool(m, cols, arena, scales_tiled.data(), q8.data(), dx, chk.data(), eng.pool());
  for (size_t r = 0; r < m; ++r) {
    double tol = 1e-3 * (1.0 + std::fabs((double)ref[r]));
    if (std::fabs((double)chk[r] - (double)ref[r]) > tol) {
      std::printf("H4-REAL CHECKSUM-FAIL row %zu\n", r);
      q4_tiled_free(arena);
      return 1;
    }
  }
  double s_us = (t1 - t0) / REPS * 1e6, p_us = (t2 - t1) / REPS * 1e6;
  std::printf("H4-REAL tensor=%s m=%zu n=%zu threads=%d arena=%zuB hugepages=%s single=%.1fus tiled_pool=%.1fus speedup=%.2f CHECKSUM-OK\n",
              t.name.c_str(), m, cols, threads, arena_bytes, hp ? "advised" : "unsupported/failed",
              s_us, p_us, s_us / (p_us > 0 ? p_us : 1e-9));
  q4_tiled_free(arena);
  return 0;
}

int run_spec_real(const std::string& model_path, const std::string& prompts_path, int K) {
  // H3 on tokenizer ids: loads the GGUF tokenizer via LlamaModel and encodes
  // each prompt line.
  if (model_path.empty()) {
    std::printf("SPEC: REFUSED (needs --model for the GGUF tokenizer).\n");
    return 2;
  }
  LlamaModel lm;
  std::string err;
  if (!lm.load(model_path, 1, false, err)) {
    std::printf("SPEC: model load failed: %s\n", err.c_str());
    return 2;
  }
  FILE* f = std::fopen(prompts_path.c_str(), "r");
  if (!f) {
    std::printf("SPEC: cannot open prompts file %s\n", prompts_path.c_str());
    return 2;
  }
  char buf[8192];
  std::vector<std::string> lines;
  while (std::fgets(buf, sizeof(buf), f)) lines.emplace_back(buf);
  std::fclose(f);
  std::unordered_set<std::string> seen;
  size_t dup = 0;
  for (auto& ln : lines) {
    if (!seen.insert(ln).second) ++dup;
  }
  double ratio = lines.empty() ? 0.0 : (double)dup / (double)lines.size();
  std::printf("SPEC-REAL: model=%s prompts=%s lines=%zu dup_ratio=%.2f\n",
              model_path.c_str(), prompts_path.c_str(), lines.size(), ratio);
  if (ratio > 0.20) {
    std::printf("VERDICT: REJECTED (duplicate>20%%).\n");
    return 1;
  }
  std::vector<std::vector<int32_t>> toks;
  for (auto& ln : lines) {
    // Strip trailing newline only, keeping all other whitespace (tokenizer-real).
    std::string t = ln;
    while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
    if (t.empty()) continue;
    std::vector<int32_t> v;
    lm.tok().encode(t, v, false);
    if (!v.empty()) toks.push_back(std::move(v));
  }
  if (toks.empty()) {
    std::printf("SPEC: REFUSED (no encodable prompts; check tokenizer pieces).\n");
    return 2;
  }
  NgramDraft ng;
  // Causal H3 proxy: the table only ever contains text seen BEFORE the
  // position being predicted (previous lines + current prefix). Speedup still
  // needs a bound target model (measured by `ours run --spec`).
  long long drafted = 0, accepted = 0, hits = 0, positions = 0;
  std::vector<int32_t> db(NgramDraft::kMaxK);
  const int Kk = K < 1 ? 1 : (K > NgramDraft::kMaxK ? NgramDraft::kMaxK : K);
  for (auto& ln : toks) {
    NgramDraft local = ng;  // past lines only
    for (std::size_t t = (std::size_t)NgramDraft::kOrder; t < ln.size(); ++t) {
      ++positions;
      int m = local.draft(ln.data(), t, Kk, db.data());
      if (m > 0) {
        ++hits;
        drafted += m;
        int acc = 0;
        for (int i = 0; i < m; ++i) {
          if (t + (std::size_t)i < ln.size() && db[i] == ln[t + i]) ++acc;
          else break;
        }
        accepted += acc;
      }
      // Now reveal this position's 4-gram -> next-token pair to the local table.
      local.observe(ln.data() + (t - (std::size_t)NgramDraft::kOrder),
                    (std::size_t)NgramDraft::kOrder + 1);
    }
    ng.observe(ln.data(), ln.size());
  }
  double alpha = drafted ? (double)accepted / (double)drafted : 0.0;
  double cover = positions ? (double)hits / (double)positions : 0.0;
  std::printf("SPEC-REAL: lines=%zu positions=%lld cover_frac=%.3f drafted=%lld accepted=%lld "
              "alpha=%.3f\n", toks.size(), positions, cover, drafted, accepted, alpha);
  std::printf("SPEC-REAL: gate accept>=0.60 -> %s (teacher-forced proxy; speedup needs a bound target)\n",
              alpha >= 0.6 ? "PASS" : "FAIL");
  return 0;
}

// One row per stage so the output stays machine-parseable:
//   STAGE <phase> <stage> <ms_per_step> <pct_of_stage_total>
static void print_stage_profile(const char* phase, const ours::StageProfile& p) {
  if (p.steps <= 0) return;
  const double n = (double)p.steps;
  const double tot = p.total();
  if (tot <= 0.0) return;
  std::printf("RUN: profile %s steps=%lld total=%.3fms/tok matvec=%.3fms/tok (%.1f%%)\n", phase,
              p.steps, tot * 1000.0 / n, p.matvec_total() * 1000.0 / n,
              100.0 * p.matvec_total() / tot);
  struct Row { const char* name; double v; };
  const Row rows[] = {
      {"embed", p.embed},
      {"attn_norm", p.attn_norm},
      {"matvec_qkv", p.matvec_qkv},
      {"rope", p.rope},
      {"kv_append", p.kv_append},
      {"attn", p.attn},
      {"matvec_attn_out", p.matvec_attn_out},
      {"ffn_norm", p.ffn_norm},
      {"matvec_ffn", p.matvec_ffn},
      {"head_norm", p.head_norm},
      {"matvec_head", p.matvec_head},
  };
  for (const auto& r : rows)
    std::printf("STAGE %s %s %.4f %.2f\n", phase, r.name, r.v * 1000.0 / n, 100.0 * r.v / tot);
  std::printf("STAGE %s sampler %.4f %.2f\n", phase, p.sampler * 1000.0 / n,
              100.0 * p.sampler / tot);
  std::printf("STAGE %s gap %.4f %.2f\n", phase, p.gap * 1000.0 / n, 100.0 * p.gap / tot);
  std::printf("STAGE %s matvec_total %.4f %.2f\n", phase, p.matvec_total() * 1000.0 / n,
              100.0 * p.matvec_total() / tot);
}

int run_generate_qwen35(const std::string& model_path, const std::string& prompt,
                        const std::string& prompt_ids, int max_new, float temp, int threads,
                        bool print_ids, bool profile, bool lut2, bool lut2_no_head, bool head_q4,
                        bool q4p, bool batch_prefill) {
  Qwen35Model m;
  std::string err;
  if (!m.load(model_path, threads, 4096, err, lut2, !lut2_no_head, head_q4, q4p)) {
    std::printf("RUN: load failed: %s\n", err.c_str());
    return 2;
  }
  m.set_batch_prefill(batch_prefill);
  std::vector<int32_t> pin;
  if (!prompt_ids.empty()) {
    size_t i = 0;
    while (i < prompt_ids.size()) {
      while (i < prompt_ids.size() && (prompt_ids[i] == ' ' || prompt_ids[i] == ',')) ++i;
      if (i >= prompt_ids.size()) break;
      pin.push_back((int32_t)std::strtol(prompt_ids.c_str() + i, nullptr, 10));
      while (i < prompt_ids.size() && prompt_ids[i] != ' ' && prompt_ids[i] != ',') ++i;
    }
  } else {
    m.tok().encode(prompt, pin, m.tok().add_bos);
  }
  const auto& d = m.dims();
  std::printf("RUN: arch=qwen35 prompt_tokens=%zu vocab=%d layers=%d embd=%d heads=%d kv=%d "
              "interval=%d delta_heads=%d head_v=%d state=%d weights=%.1fMB\n",
              pin.size(), d.vocab, d.n_layer, d.n_embd, d.n_head, d.n_kv, d.interval,
              d.n_v_heads, d.head_v, d.n_state,
              (double)m.weight_bytes() / (1024.0 * 1024.0));
  m.set_profile(profile);
  SamplerConfig sc;
  sc.temp = temp;
  std::vector<int32_t> out;
  double prefill_s = 0.0, decode_s = 0.0;
  const double t0 = now_s();
  if (!m.generate_timed(pin, max_new, sc, out, err, &prefill_s, &decode_s)) {
    std::printf("RUN: generate failed: %s\n", err.c_str());
    return 1;
  }
  const double t1 = now_s();
  if (profile) {
    const Q35Profile& p = m.profile();
    const double n = p.steps > 0 ? (double)p.steps : 1.0;
    std::printf("STAGE qwen35 matvec=%.3f delta_state=%.3f conv=%.3f attn_core=%.3f "
                "norms=%.3f head=%.3f (ms/tok, sum=%.3f)\n",
                p.matvec * 1000.0 / n, p.delta_state * 1000.0 / n, p.conv * 1000.0 / n,
                p.attn_core * 1000.0 / n, p.norms * 1000.0 / n, p.head * 1000.0 / n,
                (p.matvec + p.delta_state + p.conv + p.attn_core + p.norms + p.head) * 1000.0 / n);
  }
  std::string text = m.tok().decode(out);
  std::printf("RUN: new_tokens=%zu time=%.2fs tok/s=%.2f\n", out.size(), t1 - t0,
              (double)out.size() / (t1 - t0 > 0 ? t1 - t0 : 1e-9));
  const double dec_n = out.size() > 1 ? (double)out.size() - 1.0 : 1.0;
  std::printf("RUN: prefill=%.3fs (%.2f tok/s) decode=%.3fs (%.2f tok/s)\n", prefill_s,
              (double)pin.size() / (prefill_s > 0 ? prefill_s : 1e-9), decode_s,
              dec_n / (decode_s > 0 ? decode_s : 1e-9));
  std::printf("RUN-OUT-BEGIN\n%s\nRUN-OUT-END\n", text.c_str());
  if (print_ids) {
    std::printf("PROMPT-IDS");
    for (auto id : pin) std::printf(" %d", id);
    std::printf("\nOUT-IDS");
    for (auto id : out) std::printf(" %d", id);
    std::printf("\n");
  }
  return 0;
}

int run_generate_real(const std::string& model_path, const std::string& prompt,
                      int max_new, float temp, int threads, bool use_tiled,
                      bool use_hlq, int spec_k, bool kv_history, bool llama_kernel,
                      bool kv_exact, bool print_ids, bool profile, bool q4_head, bool lut2) {
  LlamaModel m;
  std::string err;
  if (!m.load(model_path, threads, true, err, use_tiled, use_hlq, kv_history,
              llama_kernel, kv_exact, q4_head, lut2)) {
    std::printf("RUN: load failed: %s\n", err.c_str());
    return 2;
  }
  m.set_profile(profile);
  std::vector<int32_t> pin;
  m.tok().encode(prompt, pin, m.tok().add_bos);
  std::printf("RUN: prompt_tokens=%zu vocab=%d layers=%d embd=%d heads=%d kv=%d tiled=%d hlq=%d spec_k=%d kv_hist=%d llama_kernel=%d kv_exact=%d\n",
              pin.size(), m.dims().vocab, m.dims().n_layer, m.dims().n_embd,
              m.dims().n_head, m.dims().n_kv, use_tiled ? 1 : 0, use_hlq ? 1 : 0,
              spec_k, kv_history ? 1 : 0, llama_kernel ? 1 : 0, kv_exact ? 1 : 0);
  SamplerConfig sc;
  sc.temp = temp;
  std::vector<int32_t> out;
  long long drafted = 0, accepted = 0;
  double prefill_s = 0.0, decode_s = 0.0;
  double t0 = now_s();
  bool ok = spec_k > 0
                ? m.generate_spec(pin, max_new, sc, spec_k, out, &drafted, &accepted, err,
                                  &prefill_s, &decode_s)
                : m.generate_timed(pin, max_new, sc, out, err, &prefill_s, &decode_s);
  if (!ok) {
    std::printf("RUN: generate failed: %s\n", err.c_str());
    return 1;
  }
  double t1 = now_s();
  std::string text = m.tok().decode(out);
  double dt = t1 - t0;
  std::printf("RUN: new_tokens=%zu time=%.2fs tok/s=%.2f\n", out.size(), dt,
              (double)out.size() / (dt > 0 ? dt : 1e-9));
  {
    const double dec_n = out.size() > 1 ? (double)out.size() - 1.0 : 1.0;
    std::printf("RUN: prefill=%.3fs (%.2f tok/s) decode=%.3fs (%.2f tok/s)\n",
                prefill_s, (double)pin.size() / (prefill_s > 0 ? prefill_s : 1e-9),
                decode_s, dec_n / (decode_s > 0 ? decode_s : 1e-9));
  }
  if (spec_k > 0) {
    double a = drafted ? (double)accepted / (double)drafted : 0.0;
    std::printf("SPEC: drafted=%lld accepted=%lld accept_rate=%.3f\n", drafted, accepted, a);
    std::printf("SPEC: gate accept>=0.60 -> %s (speedup must be measured against the same run without --spec)\n",
                a >= 0.6 ? "PASS" : "FAIL");
  }
  if (profile) {
    print_stage_profile("prefill", m.profile_prefill());
    print_stage_profile("decode", m.profile_decode());
    const double dec_n = out.size() > 1 ? (double)out.size() - 1.0 : 1.0;
    std::printf("RUN: profilewall decode=%.3fms/tok stage_sum+gap=%.3fms/tok\n",
                decode_s * 1000.0 / (dec_n > 0 ? dec_n : 1.0),
                m.profile_decode().total() * 1000.0 / (m.profile_decode().steps > 0
                                                           ? (double)m.profile_decode().steps
                                                           : 1.0));
  }
  std::printf("RUN-OUT-BEGIN\n%s\nRUN-OUT-END\n", text.c_str());
  if (print_ids) {
    std::printf("PROMPT-IDS");
    for (auto id : pin) std::printf(" %d", id);
    std::printf("\nOUT-IDS");
    for (auto id : out) std::printf(" %d", id);
    std::printf("\n");
  }
  return 0;
}

}  // namespace ours

static void usage() {
  std::printf("Usage: ours {info|gemm|kv|h4|spec|run|pool|roofline} ...\n"
              "  ours info --model X.gguf\n"
              "  ours gemm --model X.gguf [--threads T] [--repeats R]\n"
              "  ours kv   --model X.gguf [--depths 2K,8K,16K,32K]\n"
              "  ours h4   --model X.gguf [--threads T]\n"
              "  ours pool --threads T [--iters N]\n"
              "  ours spec --model X.gguf --prompts file.txt [--K 8]\n"
              "  ours run  --model X.gguf --prompt \"...\" [--max-new N] [--temp T] [--threads H]\n"
              "            [--no-tiled] [--hlq] [--spec K] [--kv-history] [--kv-exact]\n"
              "            [--llama-kernel] [--print-ids] [--profile] [--head-q4] [--lut2]\n"
              "  ours roofline --bw GB/s --bytes N --tg T\n");
}

int main(int argc, char** argv) {
  if (argc < 2) { usage(); return 2; }
  std::string cmd = argv[1];
  auto get = [&](const char* k, const char* dflt) -> std::string {
    for (int i = 2; i < argc; ++i) {
      if (std::strcmp(argv[i], k) == 0 && i + 1 < argc) return argv[i + 1];
    }
    return dflt ? dflt : "";
  };
  auto has = [&](const char* k) -> bool {
    for (int i = 2; i < argc; ++i)
      if (std::strcmp(argv[i], k) == 0) return true;
    return false;
  };
  if (cmd == "roofline") {
    double bw = std::atof(get("--bw", "0").c_str());
    double by = std::atof(get("--bytes", "0").c_str());
    double tg = std::atof(get("--tg", "0").c_str());
    return ours::run_roofline(bw, by, tg);
  }
  if (cmd == "info") {
    std::string mp = get("--model", "");
    if (mp.empty()) mp = ours::default_model();
    if (mp.empty()) { usage(); return 2; }
    return ours::run_info_real(mp);
  }
  if (cmd == "gemm") {
    std::string mp = get("--model", "");
    if (mp.empty()) mp = ours::default_model();
    if (mp.empty()) { usage(); return 2; }
    int th = std::atoi(get("--threads", "4").c_str());
    int rp = std::atoi(get("--repeats", "5").c_str());
    return ours::run_gemm_real(mp, th, rp);
  }
  if (cmd == "kv") {
    std::string mp = get("--model", "");
    if (mp.empty()) mp = ours::default_model();
    if (mp.empty()) { usage(); return 2; }
    return ours::run_kv_real(mp, get("--depths", "2K,8K,16K,32K"));
  }
  if (cmd == "pool") {
    int th = std::atoi(get("--threads", "6").c_str());
    int it = std::atoi(get("--iters", "2000").c_str());
    return ours::run_pool_bench(th, it);
  }
  if (cmd == "h4") {
    std::string mp = get("--model", "");
    if (mp.empty()) mp = ours::default_model();
    if (mp.empty()) { usage(); return 2; }
    int th = std::atoi(get("--threads", "4").c_str());
    return ours::run_h4_real(mp, th);
  }
  if (cmd == "spec") {
    std::string mp = get("--model", "");
    if (mp.empty()) mp = ours::default_model();
    std::string p = get("--prompts", "");
    if (p.empty() || mp.empty()) { usage(); return 2; }
    int K = std::atoi(get("--K", "8").c_str());
    return ours::run_spec_real(mp, p, K);
  }
  if (cmd == "run") {
    std::string mp = get("--model", "");
    if (mp.empty()) mp = ours::default_model();
    std::string pr = get("--prompt", "");
    const std::string pids = get("--prompt-ids", "");
    if (mp.empty() || (pr.empty() && pids.empty())) { usage(); return 2; }
    int mx = std::atoi(get("--max-new", "64").c_str());
    float tp = (float)std::atof(get("--temp", "0").c_str());
    int th = std::atoi(get("--threads", "4").c_str());
    bool tiled = !has("--no-tiled");
    bool hlq = has("--hlq");
    bool kv_hist = has("--kv-history");
    bool llama_kernel = has("--llama-kernel");
    bool kv_exact = has("--kv-exact");
    bool print_ids = has("--print-ids");
    bool profile = has("--profile");
    bool q4_head = has("--head-q4");
    bool lut2 = has("--lut2");
    int spec_k = std::atoi(get("--spec", "0").c_str());
    {
      ours::gguf::ModelInfo mi;
      std::string aerr;
      if (ours::gguf::open(mp, mi, aerr) && mi.arch == "qwen35") {
        return ours::run_generate_qwen35(mp, pr, pids, mx, tp, th, print_ids, profile, lut2,
                                        has("--lut2-no-head"), q4_head, has("--no-q4p") ? false : true,
                                        !has("--no-batch-prefill"));
      }
    }
    return ours::run_generate_real(mp, pr, mx, tp, th, tiled, hlq, spec_k, kv_hist,
                                   llama_kernel, kv_exact, print_ids, profile, q4_head,
                                   lut2);
  }
  usage();
  return 2;
}
