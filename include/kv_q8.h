// kv_q8.h: H2 per-32-block Q8 KV cache, O(ND) append.
//
// K and V are symmetric int8 with one float32 scale per 32 values, computed at
// append time, so no stored row is ever rewritten. keep_history=false keeps the
// quantized data only (~0.56x FP16 resident), while keep_history=true also stores the
// exact float rows for the fidelity probe (~2.5x FP16). Symmetric range
// [-127,127] with a non-zero scale, so 0 dequantizes to 0.
// References: KIVI (arXiv:2402.02750), FlexGen 2023, PagedAttention
// (arXiv:2309.06180).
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
