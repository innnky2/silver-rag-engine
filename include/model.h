#pragma once
// model.h — llama-arch transformer on GGUF weights.
// Full decode path: embed -> per-layer attn (GQA+RoPE+Q8 KV) -> SwiGLU FFN
// -> output_norm -> lm_head -> sampler.
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "gguf.h"
#include "kv_q8.h"
#include "lut2.h"
#include "sampler.h"
#include "threadpool.h"
#include "tokenizer.h"

namespace ours {

struct LlamaDims {
  int32_t n_layer = 0;
  int32_t n_embd = 0;
  int32_t n_head = 0;
  int32_t n_kv = 0;
  int32_t head_dim = 0;
  int32_t n_ff = 0;
  int32_t vocab = 0;
  float norm_eps = 1e-5f;
  float rope_theta = 10000.0f;
  // YaRN / linear scaling (GGUF rope.scaling.* when present; 1.0 = off).
  float rope_scale = 1.0f;
  float rope_beta_fast = 32.0f;  // llama.cpp YaRN defaults
  float rope_beta_slow = 1.0f;
  int32_t rope_orig_ctx = 0;
};

// Opt-in per-stage timing for one decode phase. Every field is wall time in
// seconds summed over `steps` decode_step() calls, so matvec shares are
// comparable and nothing is double-counted.
struct StageProfile {
  double embed = 0.0;       // token_embd row dequant
  double attn_norm = 0.0;   // rmsnorm before qkv
  double matvec_qkv = 0.0;  // attn_q + attn_k + attn_v
  double rope = 0.0;        // RoPE on q and k
  double kv_append = 0.0;   // Q8 KV append
  double attn = 0.0;        // attention over all heads
  double matvec_attn_out = 0.0;  // attn_output matvec + residual add
  double ffn_norm = 0.0;    // rmsnorm before ffn
  double matvec_ffn = 0.0;  // ffn_gate + ffn_up + silu + ffn_down
  double head_norm = 0.0;   // output_norm
  double matvec_head = 0.0; // lm_head
  double sampler = 0.0;     // sample_logits over the vocab
  double gap = 0.0;         // loop bookkeeping not covered above
  long long steps = 0;

  double total() const {
    return embed + attn_norm + matvec_qkv + rope + kv_append + attn +
           matvec_attn_out + ffn_norm + matvec_ffn + head_norm + matvec_head;
  }
  double matvec_total() const { return matvec_qkv + matvec_attn_out + matvec_ffn + matvec_head; }
};

struct WeightBlob {
  uint32_t qtype = 0;
  std::vector<uint64_t> dims;  // GGUF order: [cols, rows]
  std::vector<uint8_t> raw;    // exact tensor_nbytes()
  // H4 repack tiled-32 (prod nibble layout + per-32-block scales), built at load.
  std::vector<uint8_t> tiled;
  std::vector<float> tiled_scales;
  size_t tiled_cols = 0, tiled_rows = 0;
  bool tiled_ok = false;
  // Optional HLQ 2-bit bit-serial LUT path (requantized at load).
  std::vector<uint8_t> hlq_masks;  // [rows][ngroups]
  std::vector<float> hlq_s, hlq_mn;  // [rows][nblocks]
  size_t hlq_cols = 0, hlq_rows = 0, hlq_ngroups = 0, hlq_nblocks = 0;
  bool hlq_ok = false;
  // Optional 2-bit LUT path (T-MAC style): 2-bit codes + fp16 block scale and
  // zero point, evaluated with 4-bit-indexed tables instead of a dot product.
  lut2::Pack lut2;
};

class LlamaModel {
 public:
  LlamaModel() = default;
  // use_tiled: H4 repack tiled-32 for Q4_0 decode (default on).
  // use_hlq:   HLQ 2-bit bit-serial LUT path for Q4_0 decode (default off).
  bool load(const std::string& gguf_path, int threads, bool pin, std::string& err,
            bool use_tiled = true, bool use_hlq = false, bool kv_history = false,
            bool llama_kernel = false, bool kv_exact = false, bool q4_head = false,
            bool use_lut2 = false);
  bool loaded() const { return loaded_; }

  const LlamaDims& dims() const { return dims_; }
  const Tokenizer& tok() const { return tok_; }
  const gguf::ModelInfo& meta() const { return mi_; }

  // Single decode step: given previous token + position, produce logits.
  // logits sized [vocab]. Uses per-layer Q8 KV caches (member kv_).
  bool decode_step(int32_t token, int pos, std::vector<float>& logits, std::string& err);
  void reset_kv();
  // Greedy/sampled generation of up to max_new tokens.
  bool generate(const std::vector<int32_t>& prompt, int max_new, const SamplerConfig& scfg,
                std::vector<int32_t>& out_ids, std::string& err);
  // Same, but splits prefill and decode wall time (H5 needs decode-only TPS).
  bool generate_timed(const std::vector<int32_t>& prompt, int max_new,
                      const SamplerConfig& scfg, std::vector<int32_t>& out_ids,
                      std::string& err, double* prefill_s, double* decode_s);
  // H3: n-gram draft + target-verify (greedy target only). spec_k <= 8.
  bool generate_spec(const std::vector<int32_t>& prompt, int max_new, const SamplerConfig& scfg,
                     int spec_k, std::vector<int32_t>& out_ids,
                     long long* drafted, long long* accepted, std::string& err,
                     double* prefill_s = nullptr, double* decode_s = nullptr);
  void truncate_kv(int n);

  // Per-stage timing. Off by default: when disabled every lap() is two
  // predicated branches, so measured TPS stays comparable to runs without it.
  void set_profile(bool on) { prof_on_ = on; }
  bool profile_on() const { return prof_on_; }
  const StageProfile& profile_decode() const { return prof_decode_; }
  const StageProfile& profile_prefill() const { return prof_prefill_; }

 private:
  bool get_row(const std::string& name, size_t row, std::vector<float>& out, std::string& err);
  bool matvec_weight(const std::string& name, const float* x, size_t n_in, size_t n_out,
                     float* y, std::string& err);
  bool matvec_weight_q8fast(const WeightBlob& wb, const std::vector<int8_t>& q8buf,
                            float dx, float* y, std::string& err);
  bool matvec_weight_q8_0(const WeightBlob& wb, const std::vector<int8_t>& q8buf,
                          float dx, float* y, std::string& err);
  bool matvec_weight_q4_llama(const WeightBlob& wb, const std::vector<int8_t>& q8buf,
                              float dx, float* y, std::string& err);

  std::string gguf_path_;
  gguf::ModelInfo mi_;
  LlamaDims dims_;
  Tokenizer tok_;
  std::map<std::string, WeightBlob> weights_;
  std::map<std::string, size_t> index_;
  std::vector<KvCacheQ8> kv_;
  ThreadPool pool_{0, true};
  // Scratch (sized on load).
  std::vector<float> xb_, xb2_, hb_, hb2_, q_, k_, v_, att_, logits_f_;
  std::vector<float> tmp_attn_;
  std::vector<float> w_, attn_out_, ffn_out_;
  std::vector<int8_t> q8buf_;
  bool loaded_ = false;
  bool use_tiled_ = true;
  bool use_hlq_ = false;
  bool kv_history_ = false;
  bool use_llama_kernel_ = false;
  bool kv_exact_ = false;
  bool q4_head_ = false;
  bool use_lut2_ = false;
  lut2::Tables lut2_tab_;
  bool prof_on_ = false;
  StageProfile prof_acc_;       // accumulator while a phase runs
  StageProfile prof_prefill_;   // frozen snapshot of the prefill phase
  StageProfile prof_decode_;    // frozen snapshot of the decode phase
};

}  // namespace ours
