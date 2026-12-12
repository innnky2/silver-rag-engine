// bench_lut2.cpp - isolate the 2-bit LUT GEMV rate (MB/s). Not a unit test.
// g++ -std=c++17 -O2 -mavx2 -mfma -mf16c -Iinclude src/lut2.cpp src/quant.cpp
//     tests/bench_lut2.cpp -o build-gpp/b_lut2
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "lut2.h"
#include "quant.h"
#include "threadpool.h"

int main(int argc, char** argv) {
  const std::size_t R = argc > 1 ? (std::size_t)std::atoi(argv[1]) : 288;
  const std::size_t C = argc > 2 ? (std::size_t)std::atoi(argv[2]) : 288;
  const int threads = argc > 3 ? std::atoi(argv[3]) : 6;
  const int iters = argc > 4 ? std::atoi(argv[4]) : 2000;

  std::vector<float> W(R * C), x(C);
  std::srand(7);
  for (auto& v : W) v = (float)((std::rand() % 2001) - 1000) / 1000.0f * 0.08f;
  for (auto& v : x) v = (float)((std::rand() % 2001) - 1000) / 1000.0f;

  ours::lut2::Pack p;
  if (!ours::lut2::pack_from_f32(W.data(), R, C, p)) { std::printf("pack failed\n"); return 1; }
  std::vector<int8_t> q8(C);
  float dx = 0.0f;
  ours::quant::quant_f32_to_q8(x.data(), C, q8.data(), dx);
  ours::lut2::Tables t;
  ours::lut2::build_tables(q8.data(), C, t);
  ours::ThreadPool pool(threads, true);
  std::vector<float> y(R, 0.0f);

  for (int i = 0; i < 50; ++i) ours::lut2::gemv(p, t, q8.data(), dx, y.data(), pool);
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) ours::lut2::gemv(p, t, q8.data(), dx, y.data(), pool);
  const double us = std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - t0).count() / iters;

  const double bytes =
      (double)p.idx.size() + 2.0 * (double)p.scale.size() + 2.0 * (double)p.zero.size();
  const double macs = (double)R * (double)C;
  std::printf("LUT2 %zux%zu threads=%d  %.2f us/call  %.2f GB/s  %.1f G-MAC/s  (%.3f ops/MAC budget)\n",
              R, C, threads, us, bytes / us / 1e3, macs / us / 1e3, 0.0);

  // Table build alone, for reference.
  auto t1 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) ours::lut2::build_tables(q8.data(), C, t);
  const double us_b = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - t1).count() / iters;
  std::printf("LUT2 build_tables %.2f us/call (%zu blocks)\n", us_b, t.nblocks);
  return 0;
}
