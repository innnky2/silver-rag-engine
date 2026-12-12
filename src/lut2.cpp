// lut2.cpp - 2-bit weights, 4-bit-indexed LUT per 4 weights, AVX2 vpshufb.
//
// Design notes that matter for correctness:
//  * The table depends only on the activations, so it is built once per token
//    and shared by every output row (this is the whole economic argument of
//    LUT-GEMM Eq. 2: C_build = 2^g * n/g is independent of m).
//  * Both bit-planes of a 2-bit code share the same 16-entry table; only the
//    index differs (plane 0 -> low nibble, plane 1 -> high nibble). So 8 groups
//    of 4 weights need 8 tables, not 16.
//  * `_mm256_shuffle_epi8` uses the 16-byte table of the *same* 128-bit lane,
//    so one load holds table(group 2j) in lane 0 and table(group 2j+1) in
//    lane 1 and one instruction serves both groups.
//  * Table entries are quantised to int8 with one scale per 32-value block,
//    which is what keeps |sum| inside int16 during accumulation.
//  * Nothing here subtracts a per-weight zero point from the table: the bias
//    -z*sum(a) is applied once per block in the float epilogue, so it costs one
//    multiply-add per 16 channels instead of one per lookup.
#include "lut2.h"

#include <cmath>
#include <cstring>

#include "quant.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ours {
namespace lut2 {
namespace {
constexpr int kTileRows = 16;   // output rows per tile (one 128-bit lane)
constexpr int kGroups = 8;      // groups of 4 weights per 32-value block
constexpr int kGroupSize = 4;

// Round to nearest, ties away from zero. std::lrintf is a libm call here and
// dominated the table build (5.6 us per token per matvec, 128 calls per block).
inline int round_i(float v) { return (int)(v + (v >= 0.0f ? 0.5f : -0.5f)); }
}  // namespace

bool pack_from_f32(const float* w, std::size_t rows, std::size_t cols, Pack& out) {
  if (!w || rows == 0 || cols == 0) return false;
  if (cols % 32 != 0 || rows % kTileRows != 0) return false;
  const std::size_t nblocks = cols / 32;
  const std::size_t ctiles = rows / kTileRows;
  out.idx.assign(ctiles * nblocks * 4 * 32, 0);
  out.scale.assign(nblocks * rows, 0);
  out.zero.assign(nblocks * rows, 0);
  out.rows = rows;
  out.cols = cols;
  out.nblocks = nblocks;
  double se = 0.0, sv = 0.0;
  for (std::size_t t = 0; t < ctiles; ++t) {
    for (std::size_t b = 0; b < nblocks; ++b) {
      uint8_t* dst = out.idx.data() + (t * nblocks + b) * 4 * 32;
      for (int ch = 0; ch < kTileRows; ++ch) {
        const std::size_t r = t * kTileRows + (std::size_t)ch;
        const float* v = w + r * cols + b * 32;
        float mn = v[0], mx = v[0];
        for (int i = 1; i < 32; ++i) {
          if (v[i] < mn) mn = v[i];
          if (v[i] > mx) mx = v[i];
        }
        const float span = mx - mn;
        const float s = span > 0.0f ? span / 3.0f : 1.0f;
        const float z = -mn / s;  // real valued zero point, stored as fp16
        const uint16_t hs = quant::fp32_to_fp16(s);
        const uint16_t hz = quant::fp32_to_fp16(z);
        out.scale[b * rows + r] = hs;
        out.zero[b * rows + r] = hz;
        const float sd = quant::fp16_to_fp32(hs);
        const float zd = quant::fp16_to_fp32(hz);
        int code[32];
        for (int i = 0; i < 32; ++i) {
          int c = (int)std::lrintf(v[i] / sd + zd);
          if (c < 0) c = 0;
          if (c > 3) c = 3;
          code[i] = c;
          const double rec = (double)sd * (double)((double)c - (double)zd);
          const double e = (double)v[i] - rec;
          se += e * e;
          sv += (double)v[i] * (double)v[i];
        }
        for (int g = 0; g < kGroups; ++g) {
          const int j = g / 2, lane = g % 2;
          int n0 = 0, n1 = 0;
          for (int i = 0; i < kGroupSize; ++i) {
            const int c = code[g * kGroupSize + i];
            n0 |= ((c >> 0) & 1) << i;
            n1 |= ((c >> 1) & 1) << i;
          }
          dst[j * 32 + lane * kTileRows + ch] = (uint8_t)(n0 | (n1 << 4));
        }
      }
    }
  }
  out.nmse = sv > 0.0 ? (float)(se / sv) : 0.0f;
  out.ok = true;
  return true;
}

void build_tables(const int8_t* q8, std::size_t cols, Tables& t) {
  const std::size_t nblocks = cols / 32;
  t.nblocks = nblocks;
  t.tbl.assign(nblocks * 4 * 32, 0);
  t.lut_scale.assign(nblocks, 1.0f);
  t.block_sum.assign(nblocks, 0.0f);
  int16_t raw[kGroups][16];
  for (std::size_t b = 0; b < nblocks; ++b) {
    const int8_t* a = q8 + b * 32;
    double sum = 0.0;
    for (int i = 0; i < 32; ++i) sum += a[i];
    t.block_sum[b] = (float)sum;
    int amax = 0;
    for (int g = 0; g < kGroups; ++g) {
      int16_t* T = raw[g];
      // Subset-sum doubling: 16 entries in 15 adds, O(2^g) not O(g*2^g).
      T[0] = 0;
      for (int i = 0; i < kGroupSize; ++i) {
        const int16_t ai = (int16_t)a[g * kGroupSize + i];
        const int base = 1 << i;
        for (int k = 0; k < base; ++k) T[base + k] = (int16_t)(T[k] + ai);
      }
      // Track the magnitude bound during the same pass over the table.
      for (int k = 0; k < 16; ++k) {
        const int v = T[k] < 0 ? -T[k] : T[k];
        if (v > amax) amax = v;
      }
    }
    const float s = amax > 0 ? (float)amax / 127.0f : 1.0f;
    t.lut_scale[b] = s;
    const float inv = amax > 0 ? 127.0f / (float)amax : 1.0f;
#if defined(__AVX2__)
    // Quantise 16 entries at a time: int16 -> f32 -> scale -> round -> int8,
    // saturating to [-127,127]. The scalar version cost 1.7-3.4 us per call,
    // and matvec_weight calls this once per matvec (~43 per token).
    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256 vlo = _mm256_set1_ps(-127.0f);
    const __m256 vhi = _mm256_set1_ps(127.0f);
    for (int j = 0; j < 4; ++j) {
      for (int lane = 0; lane < 2; ++lane) {
        const int16_t* T = raw[j * 2 + lane];
        __m128i lo = _mm_loadu_si128((const __m128i*)T);
        __m128i hi = _mm_loadu_si128((const __m128i*)(T + 8));
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi));
        f0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f0, vinv), vlo), vhi);
        f1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f1, vinv), vlo), vhi);
        const __m256i q0 = _mm256_cvtps_epi32(f0);
        const __m256i q1 = _mm256_cvtps_epi32(f1);
        // packs works within 128-bit lanes, so pack per lane to keep the entry
        // order: [0..7] then [8..15]. A single _mm256_packs_epi32(q0,q1) would
        // interleave the two halves and silently scramble the table.
        const __m128i p16a = _mm_packs_epi32(_mm256_castsi256_si128(q0),
                                             _mm256_extracti128_si256(q0, 1));
        const __m128i p16b = _mm_packs_epi32(_mm256_castsi256_si128(q1),
                                             _mm256_extracti128_si256(q1, 1));
        const __m128i bytes = _mm_packs_epi16(p16a, p16b);
        _mm_storeu_si128((__m128i*)(t.tbl.data() + (b * 4 + j) * 32 + lane * kTileRows),
                         bytes);
      }
    }
#else
    for (int j = 0; j < 4; ++j) {
      for (int lane = 0; lane < 2; ++lane) {
        const int16_t* T = raw[j * 2 + lane];
        int8_t* dst = t.tbl.data() + (b * 4 + j) * 32 + lane * kTileRows;
        for (int k = 0; k < 16; ++k) {
          int v = round_i((float)T[k] * inv);
          if (v < -127) v = -127;
          if (v > 127) v = 127;
          dst[k] = (int8_t)v;
        }
      }
    }
#endif
  }
}

void gemv(const Pack& p, const Tables& t, const int8_t* q8, float d_x, float* y,
          ThreadPool& pool) {
  if (!p.ok || !q8 || !y || p.nblocks == 0) return;
  const std::size_t ctiles = p.rows / kTileRows;
  const std::size_t nb = p.nblocks;
  pool.parallel_ranges(ctiles, [&](std::size_t c0, std::size_t c1) {
#if defined(__AVX2__)
    const __m256i mask = _mm256_set1_epi8(0x0F);
    for (std::size_t c = c0; c < c1; ++c) {
      __m256 acc0 = _mm256_setzero_ps();
      __m256 acc1 = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        __m256i acc = _mm256_setzero_si256();
        const uint8_t* wi = p.idx.data() + (c * nb + b) * 4 * 32;
        for (int j = 0; j < 4; ++j) {
          const __m256i T =
              _mm256_loadu_si256((const __m256i*)(t.tbl.data() + (std::size_t)(b * 4 + j) * 32));
          const __m256i w = _mm256_loadu_si256((const __m256i*)(wi + j * 32));
          const __m256i i0 = _mm256_and_si256(w, mask);
          const __m256i i1 = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask);
          const __m256i v0 = _mm256_shuffle_epi8(T, i0);
          const __m256i v1 = _mm256_shuffle_epi8(T, i1);
          const __m256i s0 = _mm256_add_epi16(
              _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0)),
              _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v0, 1)));
          const __m256i s1 = _mm256_add_epi16(
              _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1)),
              _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v1, 1)));
          acc = _mm256_add_epi16(acc, _mm256_add_epi16(s0, _mm256_add_epi16(s1, s1)));
        }
        __m256 f0 = _mm256_cvtepi32_ps(
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc)));
        __m256 f1 = _mm256_cvtepi32_ps(
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc, 1)));
        const __m256 ls = _mm256_set1_ps(t.lut_scale[b]);
        const __m256 bs = _mm256_set1_ps(t.block_sum[b]);
        f0 = _mm256_mul_ps(f0, ls);
        f1 = _mm256_mul_ps(f1, ls);
        const uint16_t* sp = p.scale.data() + b * p.rows + c * kTileRows;
        const uint16_t* zp = p.zero.data() + b * p.rows + c * kTileRows;
        const __m256 sw0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)sp));
        const __m256 sw1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(sp + 8)));
        const __m256 z0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)zp));
        const __m256 z1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(zp + 8)));
        f0 = _mm256_mul_ps(_mm256_sub_ps(f0, _mm256_mul_ps(z0, bs)), sw0);
        f1 = _mm256_mul_ps(_mm256_sub_ps(f1, _mm256_mul_ps(z1, bs)), sw1);
        acc0 = _mm256_add_ps(acc0, f0);
        acc1 = _mm256_add_ps(acc1, f1);
      }
      const __m256 dx = _mm256_set1_ps(d_x);
      _mm256_storeu_ps(y + c * kTileRows, _mm256_mul_ps(acc0, dx));
      _mm256_storeu_ps(y + c * kTileRows + 8, _mm256_mul_ps(acc1, dx));
    }
#else
    for (std::size_t c = c0; c < c1; ++c) {
      for (int i = 0; i < kTileRows; ++i)
        y[c * kTileRows + i] = row_dot_reference(p, c * kTileRows + i, q8, d_x);
    }
#endif
  });
}

float row_dot_reference(const Pack& p, std::size_t row, const int8_t* q8, float d_x) {
  const std::size_t tile = row / kTileRows;
  const int ch = (int)(row % kTileRows);
  double acc = 0.0;
  for (std::size_t b = 0; b < p.nblocks; ++b) {
    const uint8_t* wi = p.idx.data() + (tile * p.nblocks + b) * 4 * 32;
    const float s = quant::fp16_to_fp32(p.scale[b * p.rows + row]);
    const float z = quant::fp16_to_fp32(p.zero[b * p.rows + row]);
    double partial = 0.0;
    const int8_t* a = q8 + b * 32;
    for (int g = 0; g < kGroups; ++g) {
      const int j = g / 2, lane = g % 2;
      const uint8_t byte = wi[j * 32 + lane * kTileRows + ch];
      const int n0 = byte & 0x0F, n1 = (byte >> 4) & 0x0F;
      for (int i = 0; i < kGroupSize; ++i) {
        const int ai = a[g * kGroupSize + i];
        if ((n0 >> i) & 1) partial += ai;
        if ((n1 >> i) & 1) partial += 2 * ai;
      }
    }
    double sum = 0.0;
    for (int i = 0; i < 32; ++i) sum += a[i];
    acc += (double)s * (partial - (double)z * sum);
  }
  return (float)(acc * d_x);
}

}  // namespace lut2
}  // namespace ours
