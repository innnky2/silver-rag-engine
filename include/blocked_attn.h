// blocked_attn.h: single-query decode attention over Q8 KV (H2 decode path).
//
// Scaled dot-product attention with a 1xL score row: pass 1 accumulates Q.K_p
// with a running max, pass 2 applies the stable softmax, pass 3 reloads V rows
// for the weighted sum. Exact two-pass streaming, not an online-softmax kernel
// (no FlashAttention tiling), with KV traversal on fixed 256-token blocks
// (PagedAttention layout idea, Kwon et al., SOSP 2023). The score loop stays
// scalar by design: 1xL decode is bound by bytes, not FLOPs.
#pragma once
#include <cstddef>
#include "kv_q8.h"

namespace ours {

// One decode step for one head. q: [head_dim] float.
// tmp: caller-provided scratch [seq_len + 2*head_dim] float.
// out: [head_dim] float.
void attn_decode_step(const KvCacheQ8& kv, int head, const float* q,
                      float* tmp, float* out, bool exact = false);

// FP16 reference path (H2 ground truth for overhead measurement).
// K, V: [seq_len][n_head][head_dim] contiguous float (row = position).
// Same math as attn_decode_step, no quantization. Overhead% = (Q8-FP16)/FP16.
void attn_decode_step_fp16(const float* K, const float* V, int seq_len,
                           int n_head, int head_dim, int head, const float* q,
                           float* tmp, float* out);

}  // namespace ours
