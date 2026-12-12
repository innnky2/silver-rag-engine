#pragma once
// q4p.h - Q4_0 repacked 8 rows per block.
//
// The plain Q4_0 GEMM reads one 16-byte nibble run per row per 32-weight block,
// so a 256-bit register can only hold the even/odd split of a single row: one
// maddubs covers 32 MACs while the other lane of the same register is spent on
// the same row's odd columns. Packing 8 rows together pairs two rows in one
// 256-bit register, so one load and one unpack pass feed two maddubs (64 MAC
// total). The MAC count per instruction is unchanged; the load/unpack cost per
// MAC halves, which is what makes this kernel ~1.6x cheaper per MAC on AVX2.
//
// Layout, for one group of 8 rows and one 32-weight block, 144 bytes total
// (exactly the same bytes as 8 plain Q4_0 blocks):
//   [ 8 x f16 scale ][ pair0: row0 nibbles 16B | row1 nibbles 16B ]
//   [ pair1: row2 | row3 ][ pair2: row4 | row5 ][ pair3: row6 | row7 ]
// Blocks are stored group-major so a group's walk over blocks is sequential.
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ours {
namespace q4p {

constexpr size_t kGroup = 8;
constexpr size_t kPairBytes = 32;                 // 2 rows x 16 nibble bytes
constexpr size_t kBlockBytes = 16 + 4 * kPairBytes;  // 144

// Q8_0 groups: the 8 scales of a block sit together (one cvtph feeds all 8
// rows) and each row's 32 quant bytes stay contiguous and 32-byte aligned.
constexpr size_t kQ8RowBytes = 32;
constexpr size_t kQ8QSBytes = kGroup * kQ8RowBytes;  // 256 per (group, block)
constexpr size_t kQ8DBytes = 16;                     // 8 x f16

inline size_t q8_packed_qs_bytes(size_t rows, size_t cols) {
  return (rows / kGroup) * (cols / 32) * kQ8QSBytes;
}
inline size_t q8_packed_d_bytes(size_t rows, size_t cols) {
  return (rows / kGroup) * (cols / 32) * kQ8DBytes;
}

inline void pack_q8(const uint8_t* src, size_t rows, size_t cols, std::vector<uint8_t>& qs,
                    std::vector<uint8_t>& ds) {
  const size_t nblk = cols / 32;
  const size_t groups = rows / kGroup;
  const size_t src_row = nblk * 34;
  qs.assign(groups * nblk * kQ8QSBytes, 0);
  ds.assign(groups * nblk * kQ8DBytes, 0);
  for (size_t g = 0; g < groups; ++g) {
    for (size_t b = 0; b < nblk; ++b) {
      const size_t at = g * nblk + b;
      uint8_t* d = ds.data() + at * kQ8DBytes;
      uint8_t* q = qs.data() + at * kQ8QSBytes;
      for (size_t r = 0; r < kGroup; ++r) {
        const uint8_t* s = src + (g * kGroup + r) * src_row + b * 34;
        std::memcpy(d + r * 2, s, 2);
        std::memcpy(q + r * kQ8RowBytes, s + 2, kQ8RowBytes);
      }
    }
  }
}

inline size_t packed_bytes(size_t rows, size_t cols) {
  return (rows / kGroup) * (cols / 32) * kBlockBytes;
}

// rows must be a multiple of 8, cols a multiple of 32.
inline void pack(const uint8_t* src, size_t rows, size_t cols, std::vector<uint8_t>& dst) {
  const size_t nblk = cols / 32;
  const size_t groups = rows / kGroup;
  const size_t src_row = nblk * 18;
  dst.assign(groups * nblk * kBlockBytes, 0);
  for (size_t g = 0; g < groups; ++g) {
    for (size_t b = 0; b < nblk; ++b) {
      uint8_t* d = dst.data() + (g * nblk + b) * kBlockBytes;
      for (size_t r = 0; r < kGroup; ++r) {
        const uint8_t* s = src + (g * kGroup + r) * src_row + b * 18;
        std::memcpy(d + r * 2, s, 2);
        // Pair layout: the low 128-bit lane of a pair register is the even row,
        // the high lane the odd row.
        const size_t pair = r / 2;
        const size_t half = (r % 2) * 16;
        std::memcpy(d + 16 + pair * kPairBytes + half, s + 2, 16);
      }
    }
  }
}

#if defined(__AVX2__)
inline float hsum_128(__m128 v) {
  v = _mm_hadd_ps(v, v);
  v = _mm_hadd_ps(v, v);
  return _mm_cvtss_f32(v);
}

// Sum over one group of 8 rows. y is indexed by absolute row. sx[b] holds
// 8 * sum(activation block b) * dx, the exact correction that removes the +8
// bias of the unsigned nibbles, so the inner loop needs no sign fixups.
inline void gemv_group(const uint8_t* base, size_t nblk, size_t g, const int8_t* xq,
                       const float* xd, const float* sx, float* y) {
  const __m256i m4 = _mm256_set1_epi8(0x0F);
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i idx01 = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
  const __m256i idx23 = _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);
  const __m256i idx45 = _mm256_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5);
  const __m256i idx67 = _mm256_setr_epi32(6, 6, 6, 6, 7, 7, 7, 7);
  const __m256i* idx[4] = {&idx01, &idx23, &idx45, &idx67};

  const uint8_t* gb = base + g * nblk * kBlockBytes;
  __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
  __m256 drift = _mm256_setzero_ps();
  __m256* acc[4] = {&acc0, &acc1, &acc2, &acc3};

  for (size_t b = 0; b < nblk; ++b) {
    const uint8_t* p = gb + b * kBlockBytes;
    // Even columns in the low lane, odd columns in the high lane, duplicated so
    // each 128-bit lane of the weight register pairs with the right weights.
    const __m256i xv = _mm256_loadu_si256((const __m256i*)(xq + b * 32));
    const __m256i xlo = _mm256_permute2x128_si256(xv, xv, 0x00);
    const __m256i xhi = _mm256_permute2x128_si256(xv, xv, 0x11);
    const __m256 dv = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p)),
                                   _mm256_set1_ps(xd[b]));
    drift = _mm256_fmadd_ps(dv, _mm256_set1_ps(sx[b]), drift);
    for (int i = 0; i < 4; ++i) {
      const __m256i v = _mm256_loadu_si256((const __m256i*)(p + 16 + i * kPairBytes));
      const __m256i lo = _mm256_and_si256(v, m4);
      const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
      const __m256i t = _mm256_add_epi16(_mm256_maddubs_epi16(lo, xlo),
                                         _mm256_maddubs_epi16(hi, xhi));
      const __m256i s = _mm256_madd_epi16(t, ones);
      const __m256 dperm = _mm256_permutevar8x32_ps(dv, *idx[i]);
      *acc[i] = _mm256_fmadd_ps(dperm, _mm256_cvtepi32_ps(s), *acc[i]);
    }
  }
  const __m128 dlo = _mm256_castps256_ps128(drift);
  const __m128 dhi = _mm256_extractf128_ps(drift, 1);
  float corr[8];
  _mm_storeu_ps(corr + 0, dlo);
  _mm_storeu_ps(corr + 4, dhi);
  for (int i = 0; i < 4; ++i) {
    const __m256 a = *acc[i];
    y[g * kGroup + i * 2 + 0] = hsum_128(_mm256_castps256_ps128(a)) - corr[i * 2 + 0];
    y[g * kGroup + i * 2 + 1] = hsum_128(_mm256_extractf128_ps(a, 1)) - corr[i * 2 + 1];
  }
}

// sx must already include the 8x bias factor and dx.
inline void gemv(const uint8_t* base, size_t nblk, size_t g_lo, size_t g_hi,
                 const int8_t* xq, const float* xd, const float* sx, float* y) {
  for (size_t g = g_lo; g < g_hi; ++g) gemv_group(base, nblk, g, xq, xd, sx, y);
}
#else
inline void gemv(const uint8_t*, size_t, size_t, size_t, const int8_t*, const float*,
                 const float*, float*) {}
#endif

#if defined(__AVX2__)
// Batched form of the Q4_0 kernel: one weight block is held in registers while
// up to kTile activation vectors are multiplied by it, so the bytes per token
// drop by the tile width. This is what makes prompt ingestion a GEMM instead of
// k separate GEMVs.
constexpr int kTile = 8;

// xq/xd are [ktok][cols] / [ktok][nblk]; y is [ktok][ystride]. The bias sums sx
// are not needed here because the kernel keeps the -8 zero point inline.
inline void gemm_group(const uint8_t* base, size_t nblk, size_t g, int ktok,
                       const int8_t* xq, const float* xd, float* y, size_t ystride) {
  const __m256i m4 = _mm256_set1_epi8(0x0F);
  const __m256i m8 = _mm256_set1_epi8(8);
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i idxs[4] = {
      _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1), _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3),
      _mm256_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5), _mm256_setr_epi32(6, 6, 6, 6, 7, 7, 7, 7)};

  const uint8_t* gb = base + g * nblk * kBlockBytes;
  const size_t cols = nblk * 32;
  for (int t0 = 0; t0 < ktok; t0 += kTile) {
    const int nt = (ktok - t0 < kTile) ? (ktok - t0) : kTile;
    for (int p = 0; p < 4; ++p) {
      __m256 acc[kTile];
      for (int i = 0; i < nt; ++i) acc[i] = _mm256_setzero_ps();
      for (size_t b = 0; b < nblk; ++b) {
        const uint8_t* q = gb + b * kBlockBytes;
        const __m256i w = _mm256_loadu_si256((const __m256i*)(q + 16 + p * kPairBytes));
        const __m256i lo = _mm256_sub_epi8(_mm256_and_si256(w, m4), m8);
        const __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(w, 4), m4), m8);
        const __m256i wa0 = _mm256_sign_epi8(lo, lo);
        const __m256i wa1 = _mm256_sign_epi8(hi, hi);
        const __m256 dv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)q));
        const __m256 dp = _mm256_permutevar8x32_ps(dv, idxs[p]);
        for (int i = 0; i < nt; ++i) {
          const int t = t0 + i;
          const __m256i xv =
              _mm256_loadu_si256((const __m256i*)(xq + (size_t)t * cols + b * 32));
          const __m256i xlo = _mm256_permute2x128_si256(xv, xv, 0x00);
          const __m256i xhi = _mm256_permute2x128_si256(xv, xv, 0x11);
          const __m256i s =
              _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wa0, _mm256_sign_epi8(xlo, lo)),
                                                 _mm256_maddubs_epi16(wa1, _mm256_sign_epi8(xhi, hi))),
                                ones);
          const __m256 d = _mm256_mul_ps(dp, _mm256_set1_ps(xd[(size_t)t * nblk + b]));
          acc[i] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc[i]);
        }
      }
      for (int i = 0; i < nt; ++i) {
        const int t = t0 + i;
        float* yt = y + (size_t)t * ystride + g * kGroup;
        yt[p * 2 + 0] = hsum_128(_mm256_castps256_ps128(acc[i]));
        yt[p * 2 + 1] = hsum_128(_mm256_extractf128_ps(acc[i], 1));
      }
    }
  }
}

inline void gemm(const uint8_t* base, size_t nblk, size_t g_lo, size_t g_hi, int ktok,
                 const int8_t* xq, const float* xd, float* y, size_t ystride) {
  for (size_t g = g_lo; g < g_hi; ++g)
    gemm_group(base, nblk, g, ktok, xq, xd, y, ystride);
}
#else
inline void gemm(const uint8_t*, size_t, size_t, size_t, int, const int8_t*, const float*,
                 float*, size_t) {}
#endif

#if defined(__AVX2__)
// One group of 8 rows, Q8_0 weights. Scales are fetched and converted once per
// block for all 8 rows; each row keeps its own accumulator so no horizontal
// reduction happens inside the block loop.
inline void gemv_group_q8(const uint8_t* qs, const uint8_t* ds, size_t nblk, size_t g,
                          const int8_t* xq, const float* xd, float* y) {
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i idx[8] = {
      _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0), _mm256_setr_epi32(1, 1, 1, 1, 1, 1, 1, 1),
      _mm256_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2), _mm256_setr_epi32(3, 3, 3, 3, 3, 3, 3, 3),
      _mm256_setr_epi32(4, 4, 4, 4, 4, 4, 4, 4), _mm256_setr_epi32(5, 5, 5, 5, 5, 5, 5, 5),
      _mm256_setr_epi32(6, 6, 6, 6, 6, 6, 6, 6), _mm256_setr_epi32(7, 7, 7, 7, 7, 7, 7, 7)};

  __m256 acc[8];
  for (int i = 0; i < 8; ++i) acc[i] = _mm256_setzero_ps();
  const uint8_t* gqs = qs + g * nblk * kQ8QSBytes;
  const uint8_t* gds = ds + g * nblk * kQ8DBytes;

  for (size_t b = 0; b < nblk; ++b) {
    const __m256i xv = _mm256_loadu_si256((const __m256i*)(xq + b * 32));
    const __m256 dv = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(gds + b * kQ8DBytes))),
                                    _mm256_set1_ps(xd[b]));
    const uint8_t* q = gqs + b * kQ8QSBytes;
    for (int r = 0; r < 8; ++r) {
      const __m256i w = _mm256_loadu_si256((const __m256i*)(q + r * kQ8RowBytes));
      const __m256i wa = _mm256_sign_epi8(w, w);
      const __m256i xs = _mm256_sign_epi8(xv, w);
      const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(wa, xs), ones);
      const __m256 dperm = _mm256_permutevar8x32_ps(dv, idx[r]);
      acc[r] = _mm256_fmadd_ps(dperm, _mm256_cvtepi32_ps(s), acc[r]);
    }
  }
  for (int r = 0; r < 8; ++r)
    y[g * kGroup + r] = hsum_128(_mm256_castps256_ps128(acc[r])) +
                        hsum_128(_mm256_extractf128_ps(acc[r], 1));
}

inline void gemv_q8(const uint8_t* qs, const uint8_t* ds, size_t nblk, size_t g_lo,
                    size_t g_hi, const int8_t* xq, const float* xd, float* y) {
  for (size_t g = g_lo; g < g_hi; ++g) gemv_group_q8(qs, ds, nblk, g, xq, xd, y);
}
#else
inline void gemv_q8(const uint8_t*, const uint8_t*, size_t, size_t, size_t, const int8_t*,
                    const float*, float*) {}
#endif

}  // namespace q4p
}  // namespace ours
