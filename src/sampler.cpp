// sampler.cpp — greedy/temp/top-k/top-p/min-p.
#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ours {
namespace {
uint64_t xorshift64(uint64_t& s) {
  if (s == 0) s = 0x9E3779B97F4A7C15ULL;
  s ^= s << 13; s ^= s >> 7; s ^= s << 17;
  return s;
}
double rand01(uint64_t& s) {
  return (double)(xorshift64(s) >> 11) * (1.0 / 9007199254740992.0);
}

// First index holding the maximum value: identical result to a serial
// "best = i if logits[i] > logits[best]" scan (ties keep the earlier index),
// but the search runs 8 lanes wide. The serial scan was 0.097 ms/token, about
// 15% of decode time, because of a loop-carried dependency on `best`.
int32_t argmax_first(const float* v, size_t n) {
#if defined(__AVX2__)
  size_t i = 0;
  __m256 vmax = _mm256_set1_ps(-INFINITY);
  for (; i + 8 <= n; i += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(v + i));
  __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
  m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
  m4 = _mm_max_ps(m4, _mm_movehdup_ps(m4));
  float mx = _mm_cvtss_f32(m4);
  for (; i < n; ++i) if (v[i] > mx) mx = v[i];
  const __m256 vmx = _mm256_set1_ps(mx);
  for (i = 0; i + 8 <= n; i += 8) {
    const __m256 eq = _mm256_cmp_ps(_mm256_loadu_ps(v + i), vmx, _CMP_EQ_OQ);
    const int mask = _mm256_movemask_ps(eq);
    if (mask) return (int32_t)(i + (size_t)__builtin_ctz((unsigned)mask));
  }
  for (; i < n; ++i) if (v[i] == mx) return (int32_t)i;
  return 0;
#else
  int32_t best = 0;
  for (size_t i = 1; i < n; ++i)
    if (v[i] > v[best]) best = (int32_t)i;
  return best;
#endif
}
}  // namespace

int32_t sample_logits(const float* logits, size_t n_vocab, const SamplerConfig& cfg,
                      uint64_t& rng_state) {
  if (!logits || n_vocab == 0) return 0;
  if (cfg.temp <= 0.0f) return argmax_first(logits, n_vocab);
  // Temperature + top-k prefilter, then top-p/min-p on softmax.
  std::vector<int32_t> idx(n_vocab);
  for (size_t i = 0; i < n_vocab; ++i) idx[i] = (int32_t)i;
  float t = cfg.temp > 0 ? cfg.temp : 1.0f;
  if (cfg.top_k > 0 && (size_t)cfg.top_k < n_vocab) {
    std::nth_element(idx.begin(), idx.begin() + cfg.top_k, idx.end(),
                     [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    idx.resize((size_t)cfg.top_k);
  }
  std::vector<double> p(idx.size());
  double mx = -1e300;
  for (size_t i = 0; i < idx.size(); ++i) {
    double v = (double)logits[idx[i]] / (double)t;
    if (v > mx) mx = v;
  }
  double sum = 0;
  for (size_t i = 0; i < idx.size(); ++i) { p[i] = std::exp((double)logits[idx[i]] / (double)t - mx); sum += p[i]; }
  for (auto& v : p) v /= sum;
  // Sort by prob desc for top-p/min-p.
  std::vector<size_t> order(idx.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return p[a] > p[b]; });
  size_t keep = order.size();
  if (cfg.top_p < 1.0f && !order.empty()) {
    double csum = 0;
    keep = order.size();
    for (size_t k = 0; k < order.size(); ++k) {
      csum += p[order[k]];
      if (csum >= cfg.top_p) { keep = k + 1; break; }
    }
  }
  if (cfg.min_p > 0.0f && !order.empty()) {
    double pmax = p[order[0]];
    size_t k2 = 0;
    for (size_t k = 0; k < keep; ++k)
      if (p[order[k]] >= cfg.min_p * pmax) k2 = k + 1;
    keep = k2 > 0 ? k2 : 1;
  }
  double kept_sum = 0;
  for (size_t k = 0; k < keep; ++k) kept_sum += p[order[k]];
  if (kept_sum <= 0) return idx[order[0]];
  double r = rand01(rng_state) * kept_sum;
  double acc = 0;
  for (size_t k = 0; k < keep; ++k) {
    acc += p[order[k]];
    if (r <= acc) return idx[order[k]];
  }
  return idx[order[keep - 1]];
}

}  // namespace ours
