#pragma once
// qwen35.h - Qwen3.5 hybrid decode: full attention layers + gated delta net.
//
// The architecture is not llama. Every (interval)-th layer is full attention
// with a joint QG projection, per-head QK RMS norm and a sigmoid gate on the
// attention output. All other layers are gated delta net (linear attention):
// a 128x128 float state per head updated once per token, plus a causal
// depthwise conv of kernel 4 over the fused QKV projection.
//
// Weight layout follows the GGUF tensor names exactly; see load().
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "gguf.h"
#include "lut2.h"
#include "sampler.h"
#include "threadpool.h"
#include "tokenizer.h"

namespace ours {

struct Q35Dims {
  int32_t n_layer = 0;
  int32_t n_embd = 0;
  int32_t n_head = 0;       // attention heads (full attention layers)
  int32_t n_kv = 0;
  int32_t head_dim = 0;     // attention head dim
  int32_t n_ff = 0;
  int32_t vocab = 0;
  int32_t interval = 4;     // full attention every `interval` layers
  int32_t n_state = 0;      // delta net key/value dim (128)
  int32_t n_k_heads = 0;    // delta net key heads (16)
  int32_t n_v_heads = 0;    // delta net value heads (16)
  int32_t head_v = 0;       // delta net head dim (128)
  int32_t d_inner = 0;      // n_v_heads * head_v (2048)
  int32_t conv_k = 4;
  int32_t n_rot = 64;       // partial rotary dims on attention layers
  float eps = 1e-6f;
  float rope_theta = 1e7f;
  bool is_attn(int il) const { return interval > 0 && ((il + 1) % interval) == 0; }
};

struct Q35Profile {
  double matvec = 0.0;     // all weight matvecs except the lm_head
  double delta_state = 0.0;  // recurrent 128x128 update
  double conv = 0.0;         // depthwise conv + gate activations
  double attn_core = 0.0;    // rope, kv append, softmax, gate
  double norms = 0.0;        // rmsnorm / l2norm / gated norm
  double head = 0.0;         // lm_head
  long long steps = 0;
};

class Qwen35Model {
 public:
  ~Qwen35Model() {
    if (gemv_stats.empty() || !std::getenv("Q35_GEMVSTAT")) return;
    std::printf("GEMVSTAT rows cols      ms/tok    calls   GB/s\n");
    for (const auto& kv : gemv_stats) {
      const double mb = (double)kv.first.first * kv.first.second * 0.5625 / 1048576.0;
      const double ms = kv.second.first / (double)kv.second.second;
      std::printf("GEMVSTAT %6zu %5zu %10.3f %7zu %6.2f\n", kv.first.first,
                  kv.first.second, ms, kv.second.second, mb / (ms / 1000.0) / 1000.0);
    }
  }
  bool load(const std::string& path, int threads, int n_ctx, std::string& err,
            bool use_lut2 = false, bool lut2_head = true, bool head_q4 = false,
            bool use_q4p = true);
  bool decode_step(int32_t token, int pos, std::vector<float>& logits, std::string& err);
  void set_batch_prefill(bool v) { batch_prefill_ = v; }
  bool batch_prefill_ = true;
  bool generate_timed(const std::vector<int32_t>& prompt, int max_new, const SamplerConfig& scfg,
                      std::vector<int32_t>& out, std::string& err,
                      double* prefill_s, double* decode_s);
  void reset_state();

  const Q35Dims& dims() const { return d_; }
  void set_profile(bool on) { prof_on_ = on; }
  const Q35Profile& profile() const { return prof_; }
  const Tokenizer& tok() const { return tok_; }
  const gguf::ModelInfo& meta() const { return mi_; }
  size_t weight_bytes() const;

 private:
  struct QW {
    uint32_t qtype = 0;
    size_t cols = 0, rows = 0;
    std::vector<uint8_t> raw;
    lut2::Pack lut;   // 2-bit LUT form (built at load when --lut2)
    bool lut_ok = false;
    std::vector<uint8_t> q4p;  // 8-row interleaved Q4_0 (see q4p.h)
    bool q4p_ok = false;
    std::vector<uint8_t> q8p_qs, q8p_ds;  // 8-row interleaved Q8_0 (see q4p.h)
    bool q8p_ok = false;
  };
  struct Layer {
    bool is_attn = false;
    std::vector<float> attn_norm, post_norm;
    QW ffn_gate, ffn_up, ffn_down;
    // full attention
    QW attn_q, attn_k, attn_v, attn_out;
    std::vector<float> q_norm, k_norm;
    // gated delta net
    QW qkv, gate, alpha, beta, ssm_out;
    std::vector<float> conv_w;  // [conv_k][d_inner*3]
    std::vector<float> ssm_a, dt_bias, ssm_norm;
    // recurrent state (delta layers): conv history + per-head matrix
    std::vector<float> conv_hist;  // [conv_k-1][channels]
    std::vector<float> mat;        // [n_v_heads][head_v][head_v]
    // kv cache (attention layers)
    std::vector<float> kcache, vcache;  // [n_ctx][n_kv][head_dim]
  };

  bool gemv(const QW& w, const float* x, float* y, bool reuse_tables = false);
  bool pack_qw(QW& w);
  bool decode_step_internal(int32_t token, int pos, std::string& err,
                            bool want_logits = true);
  void dequant_row(const QW& w, size_t row, float* out);
  void rmsnorm(const float* x, const float* w, float* y, int n);
  float inv_rms(const float* x, int n) const;
  double rms_sq(const float* x, int n) const;
  void rope(float* a, int pos);
  void attn_layer(int il, int pos);
  void delta_layer(int il, int pos);
  void ffn_layer(int il, const std::vector<float>& norm_w);
  // Batched prompt ingestion: same math, but each weight block is multiplied by
  // several activations per read. Only the recurrent/state part stays per token.
  void batch_reserve(int k);
  void gemm_batch(const QW& w, int k, const float* X, float* Y);
  void delta_state_body(int il);         // qkv_/z_/ab_ in, y_ out
  void attn_core_body(int il, int pos);  // qg_/kk_/vv_ in, ak_ out
  void delta_layer_batch(int il, int k);
  void attn_layer_batch(int il, int k, int pos0);
  void ffn_layer_batch(int il, int k, const std::vector<float>& norm_w);
  bool prefill_chunk(const std::vector<int32_t>& toks, int pos0, bool want_logits,
                     std::string& err);

  Q35Dims d_;
  gguf::ModelInfo mi_;
  Tokenizer tok_;
  std::map<std::string, size_t> index_;
  std::vector<Layer> layers_;
  QW tok_embd_;
  QW head_;            // lm_head; Q4_0 copy of tok_embd_ when --head-q4
  float head_req_err_ = 0.0f;
  std::vector<float> out_norm_;
  ThreadPool pool_{0, true};
  Q35Profile prof_;
  bool use_lut2_ = false;
  bool q4p_use_ = false;  // take the 8-row interleaved Q4_0 kernel in gemv()
  std::vector<float> q4p_sx_;  // per-block bias correction for that kernel
  // xq_/xd_/q4p_sx_ cache: several projections share one activation vector, so
  // quantizing it (and the bias sums) once per input saves a pass each time.
  bool xq_valid_ = false;
  size_t xq_cols_ = 0;
  std::map<std::pair<size_t, size_t>, std::pair<double, size_t>> gemv_stats;
  bool lut2_head_ = true;
  lut2::Tables tab_;
  bool tab_valid_ = false;
  size_t tab_cols_ = 0;
  float tab_dx_ = 0.0f;
  float lut_nmse_ = 0.0f;  // bytes-weighted 2-bit error, reported at load
  bool prof_on_ = false;
  int n_ctx_ = 0;

  std::vector<float> x_, xn_, ox_;
  std::vector<float> qg_, kk_, vv_, qbuf_;
  std::vector<float> ak_, av_;
  std::vector<float> qkv_, conv_, z_, ab_, y_;
  std::vector<float> fg_, fu_;
  std::vector<float> logits_;
  std::vector<int8_t> xq_;
  std::vector<float> xd_;
  // batched prefill scratch
  std::vector<float> bx_, bxn_, bqkv_, bz_, bab_, by_, bqg_, bkk_, bvv_, bak_, box_, bfg_,
      bfu_;
  std::vector<int8_t> bxq_;
  std::vector<float> bxd_;
  int batch_cap_ = 0;
};

}  // namespace ours
