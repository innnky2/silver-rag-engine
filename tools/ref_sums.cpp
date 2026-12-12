// ref_sums.cpp - per-node checksums from llama.cpp's own graph.
//
// The stock llama-eval-callback prints tensor contents and crashes on this
// model (views of the recurrent cache). This tool installs the same kind of
// callback but only prints the sum of selected op outputs, which is enough to
// compare against our engine node by node.
//
// Build: see tools/build_ref_sums.txt
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "arg.h"
#include "common.h"
#include "llama.h"

static const char * kWanted[] = {
    "input_embed", "norm-", "attn_norm", "linear_attn_qkv", "z-", "beta", "alpha",
    "a_softplus", "gate", "conv_output_raw", "conv_output_silu", "q_conv", "k_conv",
    "v_conv", "attn_output", "final_output", "linear_attn_out", "attn_post_norm",
    "ffn_out", "post_ffn", "l_out", "result_norm", "result_output", "Qcur_full",
    "Qcur_normed", "Kcur_normed", "attn_pregate", "attn_gated", "ffn_gate", "ffn_up",
    "ffn_down", "state_predelta",
};

static bool wanted(const std::string & name) {
  for (const char * w : kWanted) {
    if (name.find(w) != std::string::npos) return true;
  }
  return false;
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
  if (ask) return true;
  if (t == nullptr || t->data == nullptr) return true;
  if (t->type != GGML_TYPE_F32) return true;
  const std::string name = t->name;
  if (!wanted(name)) return true;
  const int64_t n = ggml_nelements(t);
  const float * p = (const float *) t->data;
  double s = 0.0;
  for (int64_t i = 0; i < n; ++i) s += (double) p[i];
  std::printf("SUM %s %.6f\n", name.c_str(), s);
  std::fflush(stdout);
  return true;
}

int main(int argc, char ** argv) {
  common_params params;
  common_init();
  if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;

  llama_backend_init();
  llama_numa_init(params.numa);

  params.cb_eval = cb_eval;
  params.warmup = false;

  auto init = common_init_from_params(params);
  auto * ctx = init->context();
  if (ctx == nullptr) {
    std::fprintf(stderr, "init failed\n");
    return 1;
  }
  const llama_model * model = init->model();
  const llama_vocab * vocab = llama_model_get_vocab(model);
  const bool add_bos = llama_vocab_get_add_bos(vocab);
  std::vector<llama_token> toks = common_tokenize(ctx, params.prompt, add_bos, true);
  std::printf("PROMPT_TOKENS");
  for (auto t : toks) std::printf(" %d", (int) t);
  std::printf("\n");
  if (toks.empty()) return 1;
  common_batch batch = common_batch_get_one(ctx, toks);
  if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
    std::fprintf(stderr, "decode failed\n");
    return 1;
  }
  return 0;
}
