// quant.cpp — dequant for F32/F16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1 + K-quants.
#include "quant.h"

#include <cmath>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ours {
namespace quant {

float fp16_to_fp32(uint16_t h) {
  uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
  uint32_t f;
  if (e == 0) {
    if (m == 0) f = s << 31;
    else {
      e = 1;
      while (!(m & 0x400)) { m <<= 1; --e; }
      m &= 0x3FF;
      f = (s << 31) | ((e + 112) << 23) | (m << 13);
    }
  } else if (e == 31) {
    f = (s << 31) | (0xFF << 23) | (m << 13);
  } else {
    f = (s << 31) | ((e + 112) << 23) | (m << 13);
  }
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}

namespace {
// ---- plain blocks ----
inline void deq_q4_0_blk(const uint8_t* b, float* y) {
  // GGML-exact (ggml-quants.c dequantize_row_q4_0): split-halves nibbles.
  // Byte j holds element j (low nibble) and element j+16 (high nibble).
  uint16_t h; std::memcpy(&h, b, 2);
  float d = fp16_to_fp32(h);
  const uint8_t* qs = b + 2;
  for (int j = 0; j < 16; ++j) {
    y[j]      = d * ((int)(qs[j] & 0x0F) - 8);
    y[j + 16] = d * ((int)(qs[j] >> 4) - 8);
  }
}
inline void deq_q4_1_blk(const uint8_t* b, float* y) {
  // GGML-exact (dequantize_row_q4_1): split-halves, block = d(2)+m(2)+16 = 20B.
  uint16_t hd, hm; std::memcpy(&hd, b, 2); std::memcpy(&hm, b + 2, 2);
  float d = fp16_to_fp32(hd), m = fp16_to_fp32(hm);
  const uint8_t* qs = b + 4;
  for (int j = 0; j < 16; ++j) {
    y[j]      = d * (int)(qs[j] & 0x0F) + m;
    y[j + 16] = d * (int)(qs[j] >> 4) + m;
  }
}
inline void deq_q5_0_blk(const uint8_t* b, float* y) {
  // GGML-exact (dequantize_row_q5_0): split-halves; qh bit j -> element j
  // (high bit), qh bit j+16 -> element j+16. Block = d(2)+qh(4)+16 = 22B.
  uint16_t h; std::memcpy(&h, b, 2);
  float d = fp16_to_fp32(h);
  uint32_t qh; std::memcpy(&qh, b + 2, 4);
  const uint8_t* qs = b + 6;
  for (int j = 0; j < 16; ++j) {
    int h0 = (qh >> j) & 1, h1 = (qh >> (j + 16)) & 1;
    y[j]      = d * ((int)((qs[j] & 0x0F) | (h0 << 4)) - 16);
    y[j + 16] = d * ((int)((qs[j] >> 4) | (h1 << 4)) - 16);
  }
}
inline void deq_q5_1_blk(const uint8_t* b, float* y) {
  // GGML-exact (dequantize_row_q5_1): split-halves + split qh bits.
  // Block = d(2)+m(2)+qh(4)+16 = 24B.
  uint16_t hd, hm; std::memcpy(&hd, b, 2); std::memcpy(&hm, b + 2, 2);
  float d = fp16_to_fp32(hd), m = fp16_to_fp32(hm);
  uint32_t qh; std::memcpy(&qh, b + 4, 4);
  const uint8_t* qs = b + 8;
  for (int j = 0; j < 16; ++j) {
    int h0 = (qh >> j) & 1, h1 = (qh >> (j + 16)) & 1;
    y[j]      = d * (int)((qs[j] & 0x0F) | (h0 << 4)) + m;
    y[j + 16] = d * (int)((qs[j] >> 4) | (h1 << 4)) + m;
  }
}
inline void deq_q8_0_blk(const uint8_t* b, float* y) {
  uint16_t h; std::memcpy(&h, b, 2);
  float d = fp16_to_fp32(h);
  const int8_t* qs = (const int8_t*)(b + 2);
  for (int i = 0; i < 32; ++i) y[i] = d * (float)qs[i];
}
inline void deq_q8_1_blk(const uint8_t* b, float* y) {
  // GGML Q8_1: fp16 d, fp16 s(sum), 32 x int8.
  uint16_t hd, hs; std::memcpy(&hd, b, 2); std::memcpy(&hs, b + 2, 2);
  float d = fp16_to_fp32(hd), s = fp16_to_fp32(hs);
  const int8_t* qs = (const int8_t*)(b + 4);
  for (int i = 0; i < 32; ++i) y[i] = d * (float)qs[i] + s;
}
// ---- K-quants: super-block 256 ----
inline void get_scale_min_k4(int j, const uint8_t* sc, uint8_t& d, uint8_t& m) {
  if (j < 4) { d = sc[j] & 63; m = sc[j + 8] & 63; }
  else { d = (uint8_t)((sc[j + 8] & 0xF) | ((sc[j - 4] >> 6) << 4)); m = (uint8_t)((sc[j + 8] >> 4) | ((sc[j] >> 6) << 4)); }
}
inline void deq_q4_K_blk(const uint8_t* b, float* y) {
  // GGML-exact (dequantize_row_q4_K): per 64-elem chunk c, two (sc,mn) pairs
  // via get_scale_min_k4(2c),(2c+1); first 32 outs = LOW nibbles of qs[0..31]
  // with (d1,m1), next 32 = HIGH nibbles with (d2,m2).
  uint16_t hd, hmin; std::memcpy(&hd, b, 2); std::memcpy(&hmin, b + 2, 2);
  float dall = fp16_to_fp32(hd), dmin = fp16_to_fp32(hmin);
  const uint8_t* scales = b + 4;
  const uint8_t* qs = b + 16;
  for (int c = 0; c < 4; ++c) {
    uint8_t sc, mn; get_scale_min_k4(2 * c, scales, sc, mn);
    float d1 = dall * sc, m1 = dmin * mn;
    get_scale_min_k4(2 * c + 1, scales, sc, mn);
    float d2 = dall * sc, m2 = dmin * mn;
    for (int l = 0; l < 32; ++l) {
      y[c * 64 + l]      = d1 * (float)(qs[c * 32 + l] & 0x0F) - m1;
      y[c * 64 + 32 + l] = d2 * (float)(qs[c * 32 + l] >> 4) - m2;
    }
  }
}
inline void deq_q5_K_blk(const uint8_t* b, float* y) {
  // GGML-exact (dequantize_row_q5_K): block = d(2)+dmin(2)+scales(12)+qs(128)
  // +qh(32) = 176B. Per 64-chunk c: (d1,m1),(d2,m2); low 32 = ql low nibbles
  // + qh bit (2c) of qh[0..31]; high 32 = ql high nibbles + qh bit (2c+1).
  uint16_t hd, hmin; std::memcpy(&hd, b, 2); std::memcpy(&hmin, b + 2, 2);
  float dall = fp16_to_fp32(hd), dmin = fp16_to_fp32(hmin);
  const uint8_t* scales = b + 4;
  const uint8_t* ql = b + 16;
  const uint8_t* qh = b + 144;
  for (int c = 0; c < 4; ++c) {
    uint8_t sc, mn; get_scale_min_k4(2 * c, scales, sc, mn);
    float d1 = dall * sc, m1 = dmin * mn;
    get_scale_min_k4(2 * c + 1, scales, sc, mn);
    float d2 = dall * sc, m2 = dmin * mn;
    for (int l = 0; l < 32; ++l) {
      int hb0 = (qh[l] >> (2 * c)) & 1, hb1 = (qh[l] >> (2 * c + 1)) & 1;
      y[c * 64 + l]      = d1 * (float)(((ql[c * 32 + l]) & 0x0F) + (hb0 ? 16 : 0)) - m1;
      y[c * 64 + 32 + l] = d2 * (float)(((ql[c * 32 + l]) >> 4) + (hb1 ? 16 : 0)) - m2;
    }
  }
}
inline void deq_q6_K_blk(const uint8_t* b, float* y) {
  // GGML-exact (dequantize_row_q6_K): block = ql[128]+qh[64]+scales[16](int8)
  // +d(2) = 210B. Per 128-chunk n: for l<32, is=l/16, four 6-bit quants from
  // ql[l],ql[l+32] low/high nibbles + qh[l] bit-pairs, scales sc0[is..is+6].
  const uint8_t* ql = b;
  const uint8_t* qh = b + 128;
  const int8_t* sc = (const int8_t*)(b + 192);
  uint16_t hd; std::memcpy(&hd, b + 208, 2);
  float d = fp16_to_fp32(hd);
  for (int n = 0; n < 2; ++n) {
    const uint8_t* ql0 = ql + n * 64;
    const uint8_t* qh0 = qh + n * 32;
    const int8_t* sc0 = sc + n * 8;
    for (int l = 0; l < 32; ++l) {
      int is = l / 16;
      int q1 = ((ql0[l] & 0x0F) | (((qh0[l] >> 0) & 3) << 4)) - 32;
      int q2 = ((ql0[l + 32] & 0x0F) | (((qh0[l] >> 2) & 3) << 4)) - 32;
      int q3 = ((ql0[l] >> 4) | (((qh0[l] >> 4) & 3) << 4)) - 32;
      int q4 = ((ql0[l + 32] >> 4) | (((qh0[l] >> 6) & 3) << 4)) - 32;
      y[n * 128 + l]      = d * (float)sc0[is] * (float)q1;
      y[n * 128 + 32 + l] = d * (float)sc0[is + 2] * (float)q2;
      y[n * 128 + 64 + l] = d * (float)sc0[is + 4] * (float)q3;
      y[n * 128 + 96 + l] = d * (float)sc0[is + 6] * (float)q4;
    }
  }
}
inline void deq_q8_K_blk(const uint8_t* b, float* y) {
  // GGML-exact (dequantize_row_q8_K): block = d(f32,4)+qs[256]+bsums[32] = 292B.
  // bsums (int16 partial sums for matvec) are intentionally not read here.
  float d; std::memcpy(&d, b, 4);
  const int8_t* qs = (const int8_t*)(b + 4);
  for (int i = 0; i < 256; ++i) y[i] = d * (float)qs[i];
}
inline void deq_q2_K_blk(const uint8_t* b, float* y) {
  // GGML-exact (dequantize_row_q2_K): block = d(2)+dmin(2)+scales[16]
  // (lo=sc,hi=mn per 16-group) + qs[64] = 84B. qs packing is STRIDED per
  // 128-chunk: byte l of each 32B quarter holds elements {l, l+32, l+64,
  // l+96} of the chunk (2 bits each). 8 scales per 128-chunk.
  uint16_t hd, hmin; std::memcpy(&hd, b, 2); std::memcpy(&hmin, b + 2, 2);
  float dall = fp16_to_fp32(hd), dmin = fp16_to_fp32(hmin);
  const uint8_t* sc = b + 4;
  const uint8_t* qs = b + 20;
  int is = 0;
  for (int n = 0; n < 2; ++n) {
    const uint8_t* qb = qs + n * 32;
    for (int j = 0; j < 4; ++j) {
      uint8_t s0 = sc[is++], s1 = sc[is++];
      float dl0 = dall * (s0 & 0xF), ml0 = dmin * (s0 >> 4);
      float dl1 = dall * (s1 & 0xF), ml1 = dmin * (s1 >> 4);
      for (int l = 0; l < 16; ++l) {
        y[n * 128 + j * 32 + l]      = dl0 * (float)((qb[l] >> (2 * j)) & 3) - ml0;
        y[n * 128 + j * 32 + 16 + l] = dl1 * (float)((qb[16 + l] >> (2 * j)) & 3) - ml1;
      }
    }
  }
}
inline void deq_q3_K_blk(const uint8_t* b, float* y) {
  // GGML-exact (dequantize_row_q3_K): block = d(fp16,2) + qs[64] (2-bit low)
  // + hmask[32] (high bit; bit-plane k of byte e covers element 32*k+e) +
  // scales[12] (custom-packed 16 int8, unpacked via the aux-shuffle below;
  // effective scale = dall*(sc-32)). qs packing is strided per 128-chunk
  // like Q2_K. hmask[32] is shared across both chunks (mask bit selects plane).
  uint16_t hd; std::memcpy(&hd, b, 2);
  float dall = fp16_to_fp32(hd);
  const uint8_t* ql = b + 2;       // 64
  const uint8_t* hm = b + 66;      // 32
  const uint8_t* sc12 = b + 98;    // 12
  uint32_t aux[4];
  std::memcpy(aux, sc12, 12);
  uint32_t tmp = aux[2];
  const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
  aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
  aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
  aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
  aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
  const int8_t* sc = (const int8_t*)aux;
  int is = 0;
  uint8_t m = 1;
  for (int n = 0; n < 2; ++n) {
    const uint8_t* qb = ql + n * 32;
    for (int j = 0; j < 4; ++j) {
      float dl0 = dall * (float)(sc[is++] - 32);
      float dl1 = dall * (float)(sc[is++] - 32);
      for (int l = 0; l < 16; ++l) {
        int q0 = (qb[l] >> (2 * j)) & 3, q1 = (qb[16 + l] >> (2 * j)) & 3;
        y[n * 128 + j * 32 + l]      = dl0 * ((float)q0 - ((hm[l] & m) ? 0.0f : 4.0f));
        y[n * 128 + j * 32 + 16 + l] = dl1 * ((float)q1 - ((hm[16 + l] & m) ? 0.0f : 4.0f));
      }
      m <<= 1;
    }
  }
}

}  // namespace

bool dequant_to_f32(uint32_t qtype, const uint8_t* src, size_t src_bytes,
                    size_t n_elems, std::vector<float>& out, std::string& err) {
  out.assign(n_elems, 0.0f);
  if (!src) { err = "null payload"; return false; }
  const uint8_t* p = src;
  float* y = out.data();
  switch (qtype) {
    case 0: {  // F32
      if (src_bytes < n_elems * 4) { err = "F32 truncated"; return false; }
      std::memcpy(y, src, n_elems * 4);
      return true;
    }
    case 1: {  // F16
      if (src_bytes < n_elems * 2) { err = "F16 truncated"; return false; }
      for (size_t i = 0; i < n_elems; ++i) { uint16_t h; std::memcpy(&h, src + i * 2, 2); y[i] = fp16_to_fp32(h); }
      return true;
    }
    case 2: { size_t nb = n_elems / 32; if (src_bytes < nb * 18) { err = "Q4_0 truncated"; return false; }
      for (size_t b = 0; b < nb; ++b) deq_q4_0_blk(p + b * 18, y + b * 32); return true; }
    case 3: { size_t nb = n_elems / 32; if (src_bytes < nb * 20) { err = "Q4_1 truncated"; return false; }
      for (size_t b = 0; b < nb; ++b) deq_q4_1_blk(p + b * 20, y + b * 32); return true; }
    case 6: { size_t nb = n_elems / 32; if (src_bytes < nb * 22) { err = "Q5_0 truncated"; return false; }
      for (size_t b = 0; b < nb; ++b) deq_q5_0_blk(p + b * 22, y + b * 32); return true; }
    case 7: { size_t nb = n_elems / 32; if (src_bytes < nb * 24) { err = "Q5_1 truncated"; return false; }
      for (size_t b = 0; b < nb; ++b) deq_q5_1_blk(p + b * 24, y + b * 32); return true; }
    case 8: { size_t nb = n_elems / 32; if (src_bytes < nb * 34) { err = "Q8_0 truncated"; return false; }
      for (size_t b = 0; b < nb; ++b) deq_q8_0_blk(p + b * 34, y + b * 32); return true; }
    case 9: { size_t nb = n_elems / 32; if (src_bytes < nb * 36) { err = "Q8_1 truncated"; return false; }
      for (size_t b = 0; b < nb; ++b) deq_q8_1_blk(p + b * 36, y + b * 32); return true; }
    case 10: { size_t nb = n_elems / 256; if (src_bytes < nb * 84) { err = "Q2_K truncated"; return false; }
      for (size_t b = 0; b < nb; ++b) deq_q2_K_blk(p + b * 84, y + b * 256); return true; }
    case 11: { size_t nb = n_elems / 256; if (src_bytes < nb * 110) { err = "Q3_K truncated"; return false; }
      for (size_t b = 0; b < nb; ++b) deq_q3_K_blk(p + b * 110, y + b * 256); return true; }
    case 12: { size_t nb = n_elems / 256; if (src_bytes < nb * 144) { err = "Q4_K truncated"; return false; }
      for (size_t b = 0; b < nb; ++b) deq_q4_K_blk(p + b * 144, y + b * 256); return true; }
    case 13: { size_t nb = n_elems / 256; if (src_bytes < nb * 176) { err = "Q5_K truncated"; return false; }
      for (size_t b = 0; b < nb; ++b) deq_q5_K_blk(p + b * 176, y + b * 256); return true; }
    case 14: { size_t nb = n_elems / 256; if (src_bytes < nb * 210) { err = "Q6_K truncated"; return false; }
      for (size_t b = 0; b < nb; ++b) deq_q6_K_blk(p + b * 210, y + b * 256); return true; }
    case 15: { size_t nb = n_elems / 256; if (src_bytes < nb * 292) { err = "Q8_K truncated"; return false; }
      for (size_t b = 0; b < nb; ++b) deq_q8_K_blk(p + b * 292, y + b * 256); return true; }
    default: err = "unsupported quant type (IQ/BF16/unknown): needs conversion"; return false;
  }
}

bool dequant_row_to_f32(uint32_t qtype, const uint8_t* payload, size_t payload_bytes,
                        size_t n_cols, size_t n_rows, size_t row,
                        std::vector<float>& out, std::string& err) {
  out.assign(n_cols, 0.0f);
  if (!payload) { err = "null payload"; return false; }
  if (row >= n_rows) { err = "row out of range"; return false; }
  size_t row_bytes = 0;
  switch (qtype) {
    case 0: row_bytes = n_cols * 4; break;
    case 1: row_bytes = n_cols * 2; break;
    case 2: row_bytes = (n_cols / 32) * 18; break;
    case 3: row_bytes = (n_cols / 32) * 20; break;
    case 6: row_bytes = (n_cols / 32) * 22; break;
    case 7: row_bytes = (n_cols / 32) * 24; break;
    case 8: row_bytes = (n_cols / 32) * 34; break;
    case 9: row_bytes = (n_cols / 32) * 36; break;
    case 10: row_bytes = (n_cols / 256) * 84; break;
    case 11: row_bytes = (n_cols / 256) * 110; break;
    case 12: row_bytes = (n_cols / 256) * 144; break;
    case 13: row_bytes = (n_cols / 256) * 176; break;
    case 14: row_bytes = (n_cols / 256) * 210; break;
    case 15: row_bytes = (n_cols / 256) * 292; break;
    default: err = "unsupported quant for row read"; return false;
  }
  if ((row + 1) * row_bytes > payload_bytes) { err = "row out of payload bounds"; return false; }
  // Dequant only the row slice: no full-tensor temp (bounded to n_cols elems).
  return dequant_to_f32(qtype, payload + row * row_bytes, row_bytes, n_cols, out, err);
}

void quant_f32_to_q8(const float* x, size_t n, int8_t* q8, float& d_x) {
  float amax = 0.0f;
  for (size_t i = 0; i < n; ++i) { float a = std::fabs(x[i]); if (a > amax) amax = a; }
  d_x = amax > 0 ? amax / 127.0f : 1.0f;
  float inv = 1.0f / d_x;
  for (size_t i = 0; i < n; ++i) {
    int q = (int)std::nearbyint(x[i] * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    q8[i] = (int8_t)q;
  }
}

// H1 integer-dot with per-32-block scales: pure integer inner loop
// (u8 x i8 -> i32), one FP scale per block. Prod nibbles are sequential
// even=LOW, as q4_0_to_prod emits (Jacob affine, arXiv:1712.05877 Eq.1).
//
// AVX2 shape: the per-block integer sum is converted to float lanes and
// accumulated across blocks, so the horizontal reduction runs once per row
// instead of once per 32 values. The horizontal chain (three shuffle-adds with
// ~3-cycle latency each) was the throughput limiter: it capped the kernel at
// ~5.3 GB/s per thread, which is exactly the 6-thread 32 GB/s plateau that was
// measured before this change.
float q4_blockscales_dot(size_t n, const uint8_t* q4, const float* blk_scales,
                         size_t blk_n, const int8_t* q8, float d_x) {
#if defined(__AVX2__)
  // Single-pass signed dot. The Lean identity
  //   sum (q-8)*a = sum q*a - 8*sum a
  // is evaluated inside the byte lanes instead of as two separate dots:
  //   maddubs(|q-8|, sign(q-8)*a) = sum (q-8)*a
  // because maddubs takes its first operand as unsigned and its second as
  // signed. The integer sum is exact and identical to the two-dot form.
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i eight = _mm256_set1_epi8(8);
  __m256 vacc = _mm256_setzero_ps();
  double tail = 0.0;
  size_t nblocks = (n + 31) / 32;
  if (blk_n < nblocks) nblocks = blk_n;
  for (size_t b = 0; b < nblocks; ++b) {
    size_t base = b * 32;
    size_t blen = (base + 32 <= n) ? 32 : (n - base);
    const __m256 vscale = _mm256_set1_ps(blk_scales[b]);
    size_t done = 0;
    for (; done + 32 <= blen; done += 32) {
      // 32 prod nibbles = 16 packed bytes: even = low nibble, odd = high.
      __m128i packed = _mm_loadu_si128((const __m128i*)(q4 + ((base + done) >> 1)));
      __m128i low8 = _mm_and_si128(packed, _mm_set1_epi8(0x0F));
      __m128i hi8 = _mm_and_si128(_mm_srli_epi16(packed, 4), _mm_set1_epi8(0x0F));
      __m128i inter_lo = _mm_unpacklo_epi8(low8, hi8);  // l0 h0 l1 h1 ...
      __m128i inter_hi = _mm_unpackhi_epi8(low8, hi8);
      __m256i w = _mm256_set_m128i(inter_hi, inter_lo);
      w = _mm256_sub_epi8(w, eight);                    // signed -8..7
      __m256i x = _mm256_loadu_si256((const __m256i*)(q8 + base + done));
      const __m256i aw = _mm256_sign_epi8(w, w);        // |w|, unsigned slot
      const __m256i sx = _mm256_sign_epi8(x, w);        // sign(w) * x
      const __m256i p = _mm256_maddubs_epi16(aw, sx);   // 16 x i16
      const __m256i ps = _mm256_madd_epi16(p, ones16);  // 8 x i32
      vacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ps), vscale, vacc);
    }
    if (done < blen) {
      long long sum_blk = 0;
      for (; done < blen; ++done) {
        size_t gi = base + done;
        uint8_t byte = q4[gi >> 1];
        int w = (gi & 1) ? (byte >> 4) : (byte & 0x0F);
        sum_blk += (long long)(w - 8) * (long long)q8[gi];
      }
      tail += (double)sum_blk * (double)blk_scales[b];
    }
  }
  __m128 r = _mm_add_ps(_mm256_castps256_ps128(vacc), _mm256_extractf128_ps(vacc, 1));
  r = _mm_add_ps(r, _mm_movehl_ps(r, r));
  r = _mm_add_ss(r, _mm_movehdup_ps(r));
  return (float)((double)_mm_cvtss_f32(r) + tail) * d_x;
#else
  double acc = 0.0;
  size_t nblocks = (n + 31) / 32;
  if (blk_n < nblocks) nblocks = blk_n;
  for (size_t b = 0; b < nblocks; ++b) {
    size_t base = b * 32;
    size_t blen = (base + 32 <= n) ? 32 : (n - base);
    double bs = 0.0;
    for (size_t i = 0; i < blen; ++i) {
      size_t gi = base + i;
      uint8_t byte = q4[gi >> 1];
      int w = (gi & 1) ? (byte >> 4) : (byte & 0x0F);
      bs += (double)(w - 8) * (double)q8[gi];
    }
    acc += bs * (double)blk_scales[b];
  }
  return (float)(acc * (double)d_x);
#endif
}

// Expand 32 prod nibbles (16 packed bytes) and dot them with one 32-wide Q8
// block. Returns 8 x i32 partial sums for the block.
#if defined(__AVX2__)
static inline __m256i q4_blk_ps(const uint8_t* packed16, __m256i x,
                                __m256i eight, __m256i ones16) {
  __m128i packed = _mm_loadu_si128((const __m128i*)packed16);
  __m128i low8 = _mm_and_si128(packed, _mm_set1_epi8(0x0F));
  __m128i hi8 = _mm_and_si128(_mm_srli_epi16(packed, 4), _mm_set1_epi8(0x0F));
  __m128i inter_lo = _mm_unpacklo_epi8(low8, hi8);
  __m128i inter_hi = _mm_unpackhi_epi8(low8, hi8);
  __m256i w = _mm256_set_m128i(inter_hi, inter_lo);
  w = _mm256_sub_epi8(w, eight);
  const __m256i aw = _mm256_sign_epi8(w, w);
  const __m256i sx = _mm256_sign_epi8(x, w);
  const __m256i p = _mm256_maddubs_epi16(aw, sx);
  return _mm256_madd_epi16(p, ones16);
}

static inline float hsum_ps8(__m256 v) {
  __m128 r = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  r = _mm_add_ps(r, _mm_movehl_ps(r, r));
  r = _mm_add_ss(r, _mm_movehdup_ps(r));
  return _mm_cvtss_f32(r);
}
#endif

void q4_blockscales_dot4(size_t n, const uint8_t* const q4[4],
                         const float* const blk_scales[4], size_t blk_n,
                         const int8_t* q8, float d_x, float out[4]) {
#if defined(__AVX2__)
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i eight = _mm256_set1_epi8(8);
  __m256 v[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                 _mm256_setzero_ps()};
  double tail[4] = {0.0, 0.0, 0.0, 0.0};
  size_t nblocks = (n + 31) / 32;
  if (blk_n < nblocks) nblocks = blk_n;
  for (size_t b = 0; b < nblocks; ++b) {
    const size_t base = b * 32;
    const size_t blen = (base + 32 <= n) ? 32 : (n - base);
    __m256 vs[4];
    for (int i = 0; i < 4; ++i) vs[i] = _mm256_set1_ps(blk_scales[i][b]);
    size_t done = 0;
    for (; done + 32 <= blen; done += 32) {
      const size_t byte_off = (base + done) >> 1;
      const __m256i x = _mm256_loadu_si256((const __m256i*)(q8 + base + done));
      for (int i = 0; i < 4; ++i) {
        const __m256i ps = q4_blk_ps(q4[i] + byte_off, x, eight, ones16);
        v[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ps), vs[i], v[i]);
      }
    }
    if (done < blen) {
      for (int i = 0; i < 4; ++i) {
        long long s = 0;
        for (size_t t = done; t < blen; ++t) {
          const size_t gi = base + t;
          const uint8_t byte = q4[i][gi >> 1];
          const int w = (gi & 1) ? (byte >> 4) : (byte & 0x0F);
          s += (long long)(w - 8) * (long long)q8[gi];
        }
        tail[i] += (double)s * (double)blk_scales[i][b];
      }
    }
  }
  for (int i = 0; i < 4; ++i)
    out[i] = (float)((double)hsum_ps8(v[i]) + tail[i]) * d_x;
#else
  for (int i = 0; i < 4; ++i)
    out[i] = q4_blockscales_dot(n, q4[i], blk_scales[i], blk_n, q8, d_x);
#endif
}

void q8_0_dot4(size_t n, const uint8_t* const rows[4], const int8_t* q8,
               float d_x, float out[4]) {
  const size_t nb = n / 32;
#if defined(__AVX2__)
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 v[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                 _mm256_setzero_ps()};
  for (size_t b = 0; b < nb; ++b) {
    const __m256i x = _mm256_loadu_si256((const __m256i*)(q8 + b * 32));
    for (int i = 0; i < 4; ++i) {
      const uint8_t* rp = rows[i] + b * 34;
      uint16_t h;
      std::memcpy(&h, rp, 2);
      const __m256i wv = _mm256_loadu_si256((const __m256i*)(rp + 2));
      const __m256i aw = _mm256_abs_epi8(wv);      // |w| -> unsigned slot
      const __m256i sx = _mm256_sign_epi8(x, wv);  // sign(w) * x
      const __m256i p = _mm256_maddubs_epi16(aw, sx);
      const __m256i s = _mm256_madd_epi16(p, ones16);
      v[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s),
                             _mm256_set1_ps(fp16_to_fp32(h)), v[i]);
    }
  }
  for (int i = 0; i < 4; ++i) out[i] = hsum_ps8(v[i]) * d_x;
#else
  for (int i = 0; i < 4; ++i) {
    double acc = 0.0;
    for (size_t b = 0; b < nb; ++b) {
      const uint8_t* rp = rows[i] + b * 34;
      uint16_t h;
      std::memcpy(&h, rp, 2);
      const int8_t* w = (const int8_t*)(rp + 2);
      long long dot = 0;
      for (int j = 0; j < 32; ++j) dot += (long long)w[j] * (long long)q8[b * 32 + j];
      acc += (double)dot * (double)fp16_to_fp32(h);
    }
    out[i] = (float)(acc * (double)d_x);
  }
#endif
}

uint16_t fp32_to_fp16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  uint32_t mag = x & 0x7FFFFFFFu;
  if (mag >= 0x7F800000u) {  // inf / nan
    return (uint16_t)(sign | 0x7C00u | (mag > 0x7F800000u ? 0x0200u : 0u));
  }
  if (mag < 0x38800000u) return (uint16_t)sign;  // underflows to +-0
  int32_t exp = (int32_t)(mag >> 23) - 127 + 15;
  uint32_t mant = mag & 0x007FFFFFu;
  if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);  // clamp to max finite
  uint16_t h;
  if (exp <= 0) {  // subnormal half
    const uint32_t shift = (uint32_t)(14 - exp);
    uint32_t m = (mant | 0x00800000u) >> shift;
    const uint32_t rem = (mant | 0x00800000u) & ((1u << shift) - 1u);
    if (rem > (1u << (shift - 1)) ||
        (rem == (1u << (shift - 1)) && (m & 1u)))
      ++m;
    h = (uint16_t)(sign | m);
  } else {
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
      ++m;
      if (m == 0x400u) { m = 0; ++exp; }
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    h = (uint16_t)(sign | ((uint32_t)exp << 10) | m);
  }
  return h;
}

float q8_0_to_q4_0(const uint8_t* src, size_t n_elems, uint8_t* dst) {
  const size_t nb = n_elems / 32;
  float worst = 0.0f;
  float v[32];
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* sb = src + b * 34;
    uint16_t h;
    std::memcpy(&h, sb, 2);
    const float d8 = fp16_to_fp32(h);
    const int8_t* q = (const int8_t*)(sb + 2);
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      v[i] = (float)q[i] * d8;
      const float a = std::fabs(v[i]);
      if (a > amax) amax = a;
    }
    const float s4 = amax > 0.0f ? amax / 7.0f : 1.0f;
    uint8_t* db = dst + b * 18;
    const uint16_t hs = fp32_to_fp16(s4);
    std::memcpy(db, &hs, 2);
    int code[32];
    for (int i = 0; i < 32; ++i) {
      int c = (int)std::lrintf(v[i] / s4);
      if (c < -7) c = -7;
      if (c > 7) c = 7;
      code[i] = c + 8;  // 1..15, zero point 8
      const float err = std::fabs((float)(c * s4) - v[i]);
      if (amax > 0.0f) {
        const float rel = err / amax;
        if (rel > worst) worst = rel;
      }
    }
    // GGML Q4_0 block: low nibbles = values 0..15, high nibbles = 16..31.
    for (int i = 0; i < 16; ++i)
      db[2 + i] = (uint8_t)((code[i] & 0x0F) | ((code[16 + i] & 0x0F) << 4));
  }
  return worst;
}

}  // namespace quant
}  // namespace ours
