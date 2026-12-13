// test_qwen35.cpp - load a qwen35 GGUF, run fixed prompt ids, greedy decode.
//
// The gate is token-id equality with llama.cpp: pass the ids printed by
// llama-tokenize for a text prompt, then compare OUT-IDS with a greedy
// llama-cli run on the same text at temperature 0.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "qwen35.h"

static std::vector<int32_t> parse_ids(const std::string& s) {
  std::vector<int32_t> v;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && (s[i] == ' ' || s[i] == ',')) ++i;
    if (i >= s.size()) break;
    char* end = nullptr;
    const long x = std::strtol(s.c_str() + i, &end, 10);
    if (end == s.c_str() + i) break;
    v.push_back((int32_t)x);
    i = (size_t)(end - s.c_str());
  }
  return v;
}

int main(int argc, char** argv) {
  std::string model, ids;
  int n = 8, threads = 6, ctx = 512;
  bool check = false;
  std::string force;
  int probs = 0;
  bool nll = false;
  bool lut2 = false, no_head = false, no_q4p = false;
  std::string probe;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
    if (a == "--model") model = next();
    else if (a == "--ids") ids = next();
    else if (a == "--n") n = std::atoi(next().c_str());
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--ctx") ctx = std::atoi(next().c_str());
    else if (a == "--check") check = true;
    else if (a == "--force") force = next();
    else if (a == "--probs") probs = std::atoi(next().c_str());
    else if (a == "--nll") nll = true;
    else if (a == "--lut2") lut2 = true;
    else if (a == "--no-q4p") no_q4p = true;
    else if (a == "--no-head") no_head = true;
    else if (a == "--probe") probe = next();
  }
  if (model.empty() || (!check && !nll && ids.empty())) {
    std::printf("usage: t_qwen35 --model X.gguf --ids \"1 2 3\" [--n 8] [--threads 6]\n");
    return 2;
  }
  const auto prompt = parse_ids(ids);
  if (!check && !nll && prompt.empty()) {
    std::printf("empty --ids\n");
    return 2;
  }

  ours::Qwen35Model m;
  std::string err;
  if (!m.load(model, threads, ctx, err, lut2, !no_head, false, !no_q4p)) {
    std::printf("LOAD FAIL: %s\n", err.c_str());
    return 2;
  }
  const auto& d = m.dims();
  std::printf("LOAD ok layers=%d embd=%d heads=%d kv=%d hd=%d ff=%d vocab=%d interval=%d\n",
              d.n_layer, d.n_embd, d.n_head, d.n_kv, d.head_dim, d.n_ff, d.vocab, d.interval);
  std::printf("LOAD delta: heads=%d head_v=%d state=%d conv_k=%d weights=%.1f MB\n",
              d.n_v_heads, d.head_v, d.n_state, d.conv_k,
              (double)m.weight_bytes() / (1024.0 * 1024.0));

  ours::SamplerConfig sc;
  sc.temp = 0.0f;
  sc.top_k = 0;
  sc.top_p = 1.0f;

  if (check) {
    // Teacher forcing: feed the reference sequence, report where our logits
    // rank the reference next token. A rank > 1 with a tiny gap is numeric,
    // while a large gap is a bug in the math.
    const auto seq = parse_ids(force);
    if (seq.size() < 2) {
      std::printf("--check needs --force with >= 2 ids\n");
      return 2;
    }
    std::vector<float> logits;
    for (size_t i = 0; i + 1 < seq.size(); ++i) {
      if (!m.decode_step(seq[i], (int)i, logits, err)) {
        std::printf("step %zu failed: %s\n", i, err.c_str());
        return 1;
      }
      const int32_t want = seq[i + 1];
      int32_t best = 0;
      for (int32_t v = 1; v < d.vocab; ++v)
        if (logits[v] > logits[best]) best = v;
      int rank = 1;
      for (int32_t v = 0; v < d.vocab; ++v)
        if (logits[v] > logits[want]) ++rank;
      std::printf("STEP %zu top1=%d(%.4f) want=%d(%.4f) rank=%d gap=%.4f\n", i, best,
                  logits[best], want, logits[want], rank, logits[best] - logits[want]);
    }
    return 0;
  }


  if (!probe.empty()) {
    const auto ids2 = parse_ids(probe);
    std::vector<float> logits;
    for (size_t i = 0; i < prompt.size(); ++i) {
      if (!m.decode_step(prompt[i], (int)i, logits, err)) {
        std::printf("step %zu failed: %s\n", i, err.c_str());
        return 1;
      }
    }
    double mx = -1e30;
    for (float v : logits) mx = v > mx ? v : mx;
    double sum = 0.0;
    for (float v : logits) sum += std::exp((double)v - mx);
    const double lse = mx + std::log(sum);
    std::printf("PROBE");
    for (int32_t id : ids2) std::printf(" %d:%.4f", id, (double)logits[(size_t)id] - lse);
    std::printf("\n");
    return 0;
  }

  if (nll) {
    const auto seq = parse_ids(force);
    if (seq.size() < 2) {
      std::printf("--nll needs --force with >= 2 ids\n");
      return 2;
    }
    std::vector<float> logits;
    double nllsum = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i + 1 < seq.size(); ++i) {
      if (!m.decode_step(seq[i], (int)i, logits, err)) {
        std::printf("step %zu failed: %s\n", i, err.c_str());
        return 1;
      }
      double mx = -1e30;
      for (float v : logits) mx = v > mx ? v : mx;
      double sum = 0.0;
      for (float v : logits) sum += std::exp((double)v - mx);
      const double lse = mx + std::log(sum);
      nllsum += lse - (double)logits[(size_t)seq[i + 1]];
      ++cnt;
    }
    const double mean = cnt ? nllsum / (double)cnt : 0.0;
    std::printf("NLL %.6f PPL %.4f TOKENS %zu\n", mean, std::exp(mean), cnt);
    return 0;
  }

  if (probs > 0) {
    std::vector<float> logits;
    for (size_t i = 0; i < prompt.size(); ++i) {
      if (!m.decode_step(prompt[i], (int)i, logits, err)) {
        std::printf("step %zu failed: %s\n", i, err.c_str());
        return 1;
      }
    }
    double mx = -1e30;
    for (float v : logits) mx = v > mx ? v : mx;
    double sum = 0.0;
    for (float v : logits) sum += std::exp((double)v - mx);
    std::vector<int32_t> idx((size_t)d.vocab);
    for (int32_t i = 0; i < d.vocab; ++i) idx[(size_t)i] = i;
    const int k = probs < d.vocab ? probs : d.vocab;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[(size_t)a] > logits[(size_t)b]; });
    std::printf("TOP");
    for (int i = 0; i < k; ++i) {
      const int32_t id = idx[(size_t)i];
      std::printf(" %d:%.5f", id, std::exp((double)logits[(size_t)id] - mx) / sum);
    }
    std::printf("\n");
    return 0;
  }

  std::vector<int32_t> out;
  double prefill_s = 0.0, decode_s = 0.0;
  if (!m.generate_timed(prompt, n, sc, out, err, &prefill_s, &decode_s)) {
    std::printf("RUN FAIL: %s\n", err.c_str());
    return 1;
  }
  std::printf("PREFILL %.3fs (%.2f tok/s) DECODE %.3fs (%.2f tok/s)\n", prefill_s,
              (double)prompt.size() / (prefill_s > 0 ? prefill_s : 1e-9), decode_s,
              decode_s > 0 ? (double)(n > 0 ? n - 1 : 0) / decode_s : 0.0);
  std::printf("PROMPT-IDS");
  for (auto id : prompt) std::printf(" %d", id);
  std::printf("\nOUT-IDS");
  for (auto id : out) std::printf(" %d", id);
  std::printf("\n");
  return 0;
}
