#pragma once
// lut2.h: 2-bit weights with a 4-bit indexed lookup table (T-MAC style).
//
// A vpshufb table replaces the multiply-accumulate for a group of four weights,
// so the weight stream drops from 4.5 to 3 bits per value. At 4 bits the table
// path loses to an int8 maddubs dot, which already handles 32 products per
// instruction.
//
// Layout per 32-value block, for a tile of 16 output rows:
//   idx[ctile][block][j][32]  byte t of lane L = nibble0 | nibble1<<4 for
//     channel t, nibble_p = sum over i<4 of bit_p(code[4g+i]) << i
//   scale[block][row], zero[block][row] fp16
// Tables per token and 32-value block:
//   tbl[block][j][32]  lane L = T(group 2j+L), entries int8
//   T(g)[k] = sum over i<4 of (bit_i(k) ? a[4g+i] : 0), scaled by 1/s_lut
// Both bit planes share one table, only the index differs.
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
