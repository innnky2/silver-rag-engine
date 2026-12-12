#pragma once
// quant.h — dequant/quant for GGUF types.
// Reference: GGML dequant semantics (llama.cpp ggml.c), Jacob affine.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ours {
namespace quant {

float fp16_to_fp32(uint16_t h);
// Dequant one full tensor payload (any supported type) to f32 vector.
// Returns false on IQ/BF16/unknown with err set.
bool dequant_to_f32(uint32_t qtype, const uint8_t* src, size_t src_bytes,
                    size_t n_elems, std::vector<float>& out, std::string& err);
// Dequant one matrix row (n_cols elems) from a 2-D tensor payload.
bool dequant_row_to_f32(uint32_t qtype, const uint8_t* payload, size_t payload_bytes,
                        size_t n_cols, size_t n_rows, size_t row,
                        std::vector<float>& out, std::string& err);
// float activations -> int8 Q8 with scale (per-tensor). Returns scale via d_x.
void quant_f32_to_q8(const float* x, size_t n, int8_t* q8, float& d_x);
// int dot used by H1 on any Q4 nibble row + Q8 act (per-block scales version).
float q4_blockscales_dot(size_t n, const uint8_t* q4, const float* blk_scales,
                         size_t blk_n, const int8_t* q8, float d_x);
// Same dot for four rows in one pass. The Q8 activation vector is unpacked
// once and reused by all four rows, and four independent row streams keep the
// memory pipeline busy (single-row streams leave ~half the bandwidth idle on
// this machine). Per-row arithmetic is the same as q4_blockscales_dot, so the
// results are bit-identical.
void q4_blockscales_dot4(size_t n, const uint8_t* const q4[4],
                         const float* const blk_scales[4], size_t blk_n,
                         const int8_t* q8, float d_x, float out[4]);
// Q8_0 x Q8 dot for four rows in one pass (GGML 34-byte blocks: fp16 scale +
// 32 int8). Same idea as q4_blockscales_dot4: one activation load per block,
// four independent row streams, horizontal reduction once per row.
void q8_0_dot4(size_t n, const uint8_t* const rows[4], const int8_t* q8,
               float d_x, float out[4]);
// float -> IEEE fp16 (round to nearest even). Needed to emit valid GGML blocks.
uint16_t fp32_to_fp16(float f);
// Requantize a Q8_0 payload (34-byte blocks) into a Q4_0 payload (18-byte
// blocks): dequantize, then symmetric 4-bit with one scale per 32-value block
// and zero point 8, which is exactly what q4_0_to_prod expects. This is the
// memory-traffic lever that LUT-GEMM's own analysis says matters at batch 1,
// applied to the one tensor that dominates per-token bytes (lm_head).
// dst must hold (n_elems/32)*18 bytes. Returns the max relative requant error
// seen (relative to the block max), for reporting.
float q8_0_to_q4_0(const uint8_t* src, size_t n_elems, uint8_t* dst);
}  // namespace quant
}  // namespace ours
