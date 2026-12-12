// Isolated Q4_0 GEMV comparison: plain 8-row kernel vs 8-row interleaved.
// Reports GB/s per kernel and the max abs difference between their outputs.
#include "q4p.h"
#include "threadpool.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

#if defined(__AVX2__)
inline float hsum_ps(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}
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
  const float dw = _cvtsh_ss(*(const uint16_t*)p);
  return _mm256_fmadd_ps(_mm256_set1_ps(dw * dx), _mm256_cvtepi32_ps(s), acc);
}
#endif

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "gemmcheck") == 0) {
    // Verify the batched kernel against four single-token calls on real scales.
    const size_t rows = 3584, cols = 1024, nblk = cols / 32;
    std::mt19937 rng(7);
    std::vector<uint8_t> raw(rows * nblk * 18);
    for (auto& b : raw) b = (uint8_t)(rng() & 0xFF);
    for (size_t r = 0; r < rows; ++r)
      for (size_t b = 0; b < nblk; ++b) {
        const uint16_t d = 0x2C00;  // f16 0.0625
        std::memcpy(raw.data() + r * nblk * 18 + b * 18, &d, 2);
      }
    std::vector<uint8_t> packed;
    ours::q4p::pack(raw.data(), rows, cols, packed);

    const int K = 4;
    std::vector<int8_t> xq(K * cols);
    std::vector<float> xd(K * nblk, 0.0137f), sx(K * nblk, 0.0f);
    for (auto& v : xq) v = (int8_t)((int)(rng() % 255) - 127);
    for (int t = 0; t < K; ++t)
      for (size_t b = 0; b < nblk; ++b) {
        int32_t s = 0;
        for (int i = 0; i < 32; ++i) s += (int32_t)xq[t * cols + b * 32 + i];
        sx[t * nblk + b] = 8.0f * (float)s;
      }

    std::vector<float> y1(K * rows, 0.0f), y2(K * rows, 0.0f);
    for (int t = 0; t < K; ++t)
      ours::q4p::gemv(packed.data(), nblk, 0, rows / 8, xq.data() + (size_t)t * cols,
                      xd.data() + (size_t)t * nblk, sx.data() + (size_t)t * nblk,
                      y1.data() + (size_t)t * rows);
    ours::q4p::gemm(packed.data(), nblk, 0, rows / 8, K, xq.data(), xd.data(), y2.data(),
                    rows);
    double maxd = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < y1.size(); ++i) {
      const double d = std::fabs((double)y1[i] - y2[i]);
      if (d > 1e-3 * (1.0 + std::fabs((double)y1[i]))) ++bad;
      maxd = std::fmax(maxd, d);
    }
    std::printf("gemm vs 4xgemv: max abs diff %.6g, mismatches %zu / %zu\n", maxd, bad,
                y1.size());
    return bad == 0 ? 0 : 1;
  }

  const size_t rows = argc > 1 ? (size_t)std::atoi(argv[1]) : 3584;
  const size_t cols = argc > 2 ? (size_t)std::atoi(argv[2]) : 1024;
  const int threads = argc > 3 ? std::atoi(argv[3]) : 6;
  const int iters = argc > 4 ? std::atoi(argv[4]) : 40;
  const size_t nblk = cols / 32;
  const size_t row_bytes = nblk * 18;

  std::mt19937 rng(1234);
  std::vector<uint8_t> raw(rows * row_bytes);
  for (auto& b : raw) b = (uint8_t)(rng() & 0xFF);
  std::vector<int8_t> xq(cols);
  for (auto& v : xq) v = (int8_t)((int)(rng() % 255) - 127);
  std::vector<float> xd(nblk, 0.0137f);
  std::vector<float> sx(nblk, 0.0f);
  for (size_t b = 0; b < nblk; ++b) {
    int32_t acc = 0;
    for (int i = 0; i < 32; ++i) acc += (int32_t)xq[b * 32 + i];
    sx[b] = 8.0f * (float)acc;
  }
  std::vector<float> y_old(rows), y_new(rows);

  ours::ThreadPool pool(threads, true);

#if defined(__AVX2__)
  auto old_run = [&](size_t lo, size_t hi) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m8 = _mm256_set1_epi8(8);
    const __m256i ones = _mm256_set1_epi16(1);
    size_t r = lo;
    for (; r + 8 <= hi; r += 8) {
      const uint8_t* p0 = raw.data() + r * row_bytes;
      __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0,
             a6 = a0, a7 = a0;
      for (size_t b = 0; b < nblk; ++b) {
        const __m256i xv = _mm256_loadu_si256((const __m256i*)(xq.data() + b * 32));
        const float dx = xd[b];
        a0 = q4_block_acc(p0 + b * 18, xv, ones, m4, m8, dx, a0);
        a1 = q4_block_acc(p0 + row_bytes + b * 18, xv, ones, m4, m8, dx, a1);
        a2 = q4_block_acc(p0 + 2 * row_bytes + b * 18, xv, ones, m4, m8, dx, a2);
        a3 = q4_block_acc(p0 + 3 * row_bytes + b * 18, xv, ones, m4, m8, dx, a3);
        a4 = q4_block_acc(p0 + 4 * row_bytes + b * 18, xv, ones, m4, m8, dx, a4);
        a5 = q4_block_acc(p0 + 5 * row_bytes + b * 18, xv, ones, m4, m8, dx, a5);
        a6 = q4_block_acc(p0 + 6 * row_bytes + b * 18, xv, ones, m4, m8, dx, a6);
        a7 = q4_block_acc(p0 + 7 * row_bytes + b * 18, xv, ones, m4, m8, dx, a7);
      }
      y_old[r + 0] = hsum_ps(a0);
      y_old[r + 1] = hsum_ps(a1);
      y_old[r + 2] = hsum_ps(a2);
      y_old[r + 3] = hsum_ps(a3);
      y_old[r + 4] = hsum_ps(a4);
      y_old[r + 5] = hsum_ps(a5);
      y_old[r + 6] = hsum_ps(a6);
      y_old[r + 7] = hsum_ps(a7);
    }
  };
#else
  auto old_run = [&](size_t, size_t) {};
#endif

  std::vector<uint8_t> packed;
  ours::q4p::pack(raw.data(), rows, cols, packed);

  if (argc > 6 && std::strcmp(argv[6], "mix") == 0) {
    // Emulate one decode token's body: the real tensor shapes and call order.
    struct T { size_t r, c, count; };
    const T spec[] = {{6144, 1024, 18}, {2048, 1024, 18}, {16, 1024, 36},
                      {1024, 2048, 18}, {256, 1024, 12}, {2048, 1024, 18},
                      {3584, 1024, 72}, {1024, 3584, 24}};
    std::vector<std::vector<uint8_t>> arena;
    std::vector<std::pair<size_t, size_t>> shapes;  // index -> (rows, cols)
    for (const T& t : spec) {
      for (size_t i = 0; i < t.count; ++i) {
        std::vector<uint8_t> src(t.r * (t.c / 32) * 18);
        for (auto& b : src) b = (uint8_t)(rng() & 0xFF);
        std::vector<uint8_t> dst;
        ours::q4p::pack(src.data(), t.r, t.c, dst);
        arena.push_back(std::move(dst));
        shapes.push_back({t.r, t.c});
      }
    }
    double bytes = 0.0;
    for (const auto& a : arena) bytes += (double)a.size();
    std::vector<float> yy(8192);
    const int reps = iters;
    ours::q4p::gemv(arena[0].data(), shapes[0].second / 32, 0, shapes[0].first / 8,
                    xq.data(), xd.data(), sx.data(), yy.data());
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < reps; ++rep) {
      for (size_t i = 0; i < arena.size(); ++i) {
        const size_t nb = shapes[i].second / 32;
        const size_t gr = shapes[i].first / 8;
        if (gr >= 4) {
          pool.parallel_ranges(gr, [&](size_t lo, size_t hi) {
            ours::q4p::gemv(arena[i].data(), nb, lo, hi, xq.data(), xd.data(), sx.data(), yy.data());
          });
        } else {
          ours::q4p::gemv(arena[i].data(), nb, 0, gr, xq.data(), xd.data(), sx.data(), yy.data());
        }
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    std::printf("mix %zu calls  %8.3f ms  %6.2f GB/s  (%.1f MB)\n", arena.size(), ms,
                bytes / 1e9 / (ms / 1000.0), bytes / 1048576.0);
    return 0;
  }

  auto timed = [&](const char* name, auto&& fn) {
    fn();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)iters;
    const double gb = (double)rows * nblk * 18 / 1e9;
    std::printf("%-10s %8.3f ms   %6.2f GB/s\n", name, ms, gb / (ms / 1000.0));
  };

  const size_t groups = rows / 8;
  timed("plain", [&] {
    pool.parallel_ranges(groups, [&](size_t lo, size_t hi) { old_run(lo * 8, hi * 8); });
  });
  timed("packed", [&] {
    pool.parallel_ranges(groups, [&](size_t lo, size_t hi) {
      ours::q4p::gemv(packed.data(), nblk, lo, hi, xq.data(), xd.data(), sx.data(), y_new.data());
    });
  });
  if (argc > 5) {
    const size_t ncalls = (size_t)std::atoi(argv[5]);
    const size_t per = groups / ncalls;
    char label[64];
    std::snprintf(label, sizeof(label), "p/%zu call", ncalls);
    timed(label, [&] {
      for (size_t c = 0; c < ncalls; ++c) {
        const size_t lo = c * per;
        const size_t hi = (c + 1 == ncalls) ? groups : (c + 1) * per;
        pool.parallel_ranges(hi - lo, [&](size_t a, size_t b) {
          ours::q4p::gemv(packed.data(), nblk, lo + a, lo + b, xq.data(), xd.data(),
                          sx.data(), y_new.data());
        });
      }
    });
  }

  double maxd = 0.0;
  for (size_t r = 0; r < rows; ++r) maxd = std::fmax(maxd, std::fabs((double)y_old[r] - y_new[r]));
  std::printf("max |plain - packed| = %.6g  (row0 %.6g vs %.6g)\n", maxd, (double)y_old[0],
              (double)y_new[0]);
  return 0;
}
