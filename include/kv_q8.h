// kv_q8.h - H2: per-32-block Q8 KV cache, O(ND) append.
//
// Decode is memory-bound, so K and V are stored as symmetric int8 with one
// float32 scale per 32-element group, computed from the token being appended.
// That makes append O(n_head*head_dim) and never rewrites earlier rows, which
// is the shape llama.cpp's Q8_0 KV uses (16-level->256-level symmetric block
// quantization, one scale per 32 values).
//
// Two modes:
//   keep_history=false : int8 K/V + scales only (~0.56x FP16 resident).
//   keep_history=true  : the same quantized data plus the exact float rows, so
//                        the fidelity probe can read unquantized K/V and the
//                        extra resident cost is visible (~2.5x FP16).
//
// The earlier running-min/max scheme was removed: a per-dimension running
// range widens on almost every token, and each widening requantized the whole
// block, which made append O(len*ND) and the sequence O(n^2). Block scales are
// fixed at append time, so no widening exists.
//
// References: KIVI (Liu et al., ICML 2024, arXiv:2402.02750) for
// per-token/per-channel grouping, FlexGen (Sheng et al., 2023) and
// PagedAttention (Kwon et al., SOSP 2023, arXiv:2309.06180) for block storage.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ours {

struct KvBlockQ8 {
  static constexpr int kBlock = 256;  // tokens per block
  static constexpr int kGroup = 32;   // values sharing one scale (Q8_0 block)
  int n_head = 0;    // KV heads (GQA)
  int head_dim = 0;  // dim per head
  int len = 0;       // tokens stored in this block (0..kBlock)
  int ngroup = 0;    // ceil(n_head*head_dim / kGroup)

  std::vector<int8_t> kdata, vdata;  // [kBlock][ngroup*kGroup] int8
  std::vector<float> k_sc, v_sc;     // [kBlock][ngroup] float32 scales
  std::vector<float> k_hist, v_hist; // [kBlock][n_head*head_dim] exact floats
  bool keep_history = true;

  KvBlockQ8() = default;
  KvBlockQ8(int n_head_, int head_dim_, bool keep_history_ = true);

  // Write one token: K/V rows are [n_head][head_dim] floats.
  bool append_key(const float* k_row, const float* v_row);

  // Read one head-h row at position p -> float (dequantized).
  void load_k_row(int h, int p, float* out) const;
  void load_v_row(int h, int p, float* out) const;
  // Exact (unquantized) read when float history is retained.
  void load_k_row_exact(int h, int p, float* out) const;
  void load_v_row_exact(int h, int p, float* out) const;

  std::size_t stride() const { return (std::size_t)ngroup * kGroup; }
  std::size_t bytes_full() const;
  std::size_t bytes_used() const;        // resident: K/V + scales + history
  std::size_t bytes_wire_full() const;   // K/V + scales, no history
  std::size_t bytes_wire_used() const;
};

struct KvCacheQ8 {
  int n_head = 0, head_dim = 0;
  bool keep_history = true;
  std::vector<KvBlockQ8> blocks;

  KvCacheQ8() = default;
  KvCacheQ8(int n_head_, int head_dim_, bool keep_history_ = true);
  void append(const float* k_row, const float* v_row);  // k/v: [n_head][head_dim]
  int seq_len() const;
  // H3 draft verification: drop tokens so the cache holds exactly n (0..seq_len).
  void truncate(int n);
  std::size_t bytes_total() const;
  std::size_t bytes_wire_total() const;
  std::size_t bytes_fp16_same_len() const;
};

}  // namespace ours
