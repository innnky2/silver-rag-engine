// test_lut2.cpp - numeric gate for the 2-bit LUT GEMV.
// Build: g++ -std=c++17 -O2 -mavx2 -mfma -mf16c -Iinclude tests/test_lut2.cpp
//        build-gpp/lut2.o build-gpp/quant.o -o build-gpp/t_lut2
//
// Three checks:
//   1. kernel output == scalar reference that decodes the SAME packed weights
//      (isolates kernel bugs from quantisation error)
//   2. error vs the exact f32 dot (quantisation quality; NMSE reported)
//   3. tables must be per-block consistent: repeated calls give identical bits
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "lut2.h"
#include "quant.h"
#include "threadpool.h"

static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %d %s\n", __LINE__, msg); ++fails; } } while (0)

static float frand() { return (float)((std::rand() % 2001) - 1000) / 1000.0f; }

int main() {
  const std::size_t R = 48, C = 96;  // 3 tiles, 3 blocks
  std::vector<float> W(R * C), x(C);
  std::srand(1234);
  for (auto& v : W) v = frand() * 0.08f;
  for (auto& v : x) v = frand();

  ours::lut2::Pack pack;
  CHECK(ours::lut2::pack_from_f32(W.data(), R, C, pack), "pack ok");
  CHECK(pack.ok && pack.rows == R && pack.nblocks == C / 32, "pack dims");
  CHECK(pack.scale.size() == pack.nblocks * R, "scale layout");
  std::printf("PACK nmse=%.6f (2-bit, per-32 scale, real-valued zero point)\n", pack.nmse);

  std::vector<int8_t> q8(C);
  float dx = 0.0f;
  ours::quant::quant_f32_to_q8(x.data(), C, q8.data(), dx);
  ours::lut2::Tables tab;
  ours::lut2::build_tables(q8.data(), C, tab);

  ours::ThreadPool pool(1, false);
  std::vector<float> y(R, 0.0f);
  ours::lut2::gemv(pack, tab, q8.data(), dx, y.data(), pool);

  double se_ref = 0, sv_ref = 0, se_exact = 0, sv_exact = 0;
  std::vector<double> refs(R);
  double max_abs_exact = 0.0, max_abs_ref_err = 0.0;
  for (std::size_t r = 0; r < R; ++r) {
    refs[r] = (double)ours::lut2::row_dot_reference(pack, r, q8.data(), dx);
    double exact = 0.0;
    for (std::size_t c = 0; c < C; ++c) exact += (double)W[r * C + c] * (double)x[c];
    const double d_ref = (double)y[r] - refs[r];
    const double d_exact = (double)y[r] - exact;
    se_ref += d_ref * d_ref;
    sv_ref += refs[r] * refs[r];
    se_exact += d_exact * d_exact;
    sv_exact += exact * exact;
    if (std::fabs(exact) > max_abs_exact) max_abs_exact = std::fabs(exact);
    if (std::fabs(d_ref) > max_abs_ref_err) max_abs_ref_err = std::fabs(d_ref);
  }
  const double nmse_ref = sv_ref > 0 ? se_ref / sv_ref : 0;
  const double nmse_exact = sv_exact > 0 ? se_exact / sv_exact : 0;
  const double max_abs_bound = 0.02 * max_abs_exact;
  std::printf("KERNEL vs scalar ref: nmse=%.3e maxabs=%.3e (bound %.3e)\n", nmse_ref,
              max_abs_ref_err, max_abs_bound);
  std::printf("KERNEL vs exact f32 : nmse=%.3e (table quant + 2-bit weights)\n", nmse_exact);
  CHECK(nmse_ref < 1e-4, "kernel matches scalar reference");
  CHECK(max_abs_ref_err < max_abs_bound, "kernel within 2% of the largest dot");
  // 2-bit round-to-nearest is expected around 8% NMSE; the gate only catches a
  // broken packer (e.g. wrong nibble order), not the intrinsic quantisation.
  CHECK(nmse_exact < 0.15, "nmse vs exact f32 within the 2-bit expectation");

  // Determinism: same inputs must give bit-identical outputs.
  std::vector<float> y2(R, 0.0f);
  ours::lut2::gemv(pack, tab, q8.data(), dx, y2.data(), pool);
  bool same = true;
  for (std::size_t r = 0; r < R; ++r) if (y[r] != y2[r]) same = false;
  CHECK(same, "deterministic");

  // Multi-thread path must agree with the single-thread path.
  ours::ThreadPool pool6(6, false);
  std::vector<float> y3(R, 0.0f);
  ours::lut2::gemv(pack, tab, q8.data(), dx, y3.data(), pool6);
  bool same6 = true;
  for (std::size_t r = 0; r < R; ++r) if (y[r] != y3[r]) same6 = false;
  CHECK(same6, "thread count does not change the result");

  if (fails == 0) std::printf("PASS test_lut2 (4 groups)\n");
  return fails ? 1 : 0;
}
