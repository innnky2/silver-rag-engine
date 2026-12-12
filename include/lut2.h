#pragma once
// lut2.h - 2-bit weights with a 4-bit-indexed lookup table (T-MAC style).
//
// Why 2 bits: a table lookup replaces the multiply-accumulate for a group of
// four weights, and one `vpshufb` serves 32 lookups. At 4 bits that is a loss
// against an int8 `maddubs` dot (measured instruction counts, T-MAC EuroSys'25
// and this engine's own 4-bit kernel), because the dot already handles 32
// products per instruction. At 2 bits the table path wins, and the weight
// stream shrinks from 4.5 bits to 3 bits per value.
//
// Layout, per 32-value block, for a tile of 16 output rows:
//   idx[ctile][block][j][32]   j covers groups 2j and 2j+1
//     byte t of 128-bit lane L = nibble0 | nibble1<<4 for channel t,
//     where nibble_p = sum over i<4 of bit_p(code[4g+i]) << i, g = 2j+L.
//   scale[block][row] (fp16)   value = s_w * s_lut * sum(a*code) - s_w*z*sum(a)
//   zero [block][row] (fp16)   z = -min/s_w, real valued (not forced integer)
//
// Tables, per token and 32-value block:
//   tbl[block][j][32]  lane L = T(group 2j+L), entries int8
//   T(g)[k] = sum over i<4 of (bit_i(k) ? a[4g+i] : 0), scaled by 1/s_lut
// Both bit-planes share the same table; only the index differs, so the table is
// built once per group and used twice.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "threadpool.h"

namespace ours {
namespace lut2 {

struct Pack {
  std::vector<uint8_t> idx;    // [ctiles][nblocks][4][32]
  std::vector<uint16_t> scale; // fp16, [nblocks][rows]
  std::vector<uint16_t> zero;  // fp16, [nblocks][rows]
  std::size_t rows = 0, cols = 0, nblocks = 0;
  bool ok = false;
  float nmse = 0.0f;  // quantisation error vs the f32 input, for reporting
};

// Quantise a row-major f32 matrix into the packed 2-bit form.
// Requires cols % 32 == 0 and rows % 16 == 0.
bool pack_from_f32(const float* w, std::size_t rows, std::size_t cols, Pack& out);

struct Tables {
  std::vector<int8_t> tbl;      // [nblocks][4][32]
  std::vector<float> lut_scale; // [nblocks]
  std::vector<float> block_sum; // [nblocks] sum of activation codes
  std::size_t nblocks = 0;
};

// Build the per-token tables from the int8 activation codes of one vector.
void build_tables(const int8_t* q8, std::size_t cols, Tables& t);

// y[rows] = W x, with x represented by q8 codes scaled by d_x.
void gemv(const Pack& p, const Tables& t, const int8_t* q8, float d_x, float* y,
          ThreadPool& pool);

// Reference (scalar, no SIMD) dot of one packed row against q8 codes, in the
// same dequantised units as the input matrix. Used by the unit test only.
float row_dot_reference(const Pack& p, std::size_t row, const int8_t* q8, float d_x);

}  // namespace lut2
}  // namespace ours
