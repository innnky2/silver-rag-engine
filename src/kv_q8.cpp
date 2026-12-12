// kv_q8.cpp - per-32-block Q8 KV with separate K/V buffers.
//
// Append is O(n_head*head_dim): the scale of each 32-value group is derived
// from the token being appended, so no stored row is ever rewritten. Earlier
// rows keep the scale they were quantized with, which is what makes the cost
// linear in sequence length instead of quadratic.
//
// Dequantize on read is one multiply per value (symmetric, zero point = 0):
//   v = q * scale
//
// keep_history=true additionally stores the exact float rows; reads through
// load_*_row_exact then bypass quantization entirely (fidelity probe only).
#include "kv_q8.h"

#include <cmath>
#include <cstring>

namespace ours {

KvBlockQ8::KvBlockQ8(int n_head_, int head_dim_, bool keep_history_)
    : n_head(n_head_), head_dim(head_dim_), keep_history(keep_history_) {
  const int ND = n_head * head_dim;
  ngroup = (ND + kGroup - 1) / kGroup;
  const std::size_t payload = (std::size_t)kBlock * stride();
  kdata.assign(payload, 0);
  vdata.assign(payload, 0);
  k_sc.assign((std::size_t)kBlock * (std::size_t)ngroup, 1.0f);
  v_sc.assign((std::size_t)kBlock * (std::size_t)ngroup, 1.0f);
  if (keep_history) {
    const std::size_t n = (std::size_t)kBlock * (std::size_t)ND;
    k_hist.assign(n, 0.0f);
    v_hist.assign(n, 0.0f);
  }
}

bool KvBlockQ8::append_key(const float* k_row, const float* v_row) {
  if (len >= kBlock) return false;
  if (!k_row || !v_row) return false;
  const int ND = n_head * head_dim;
  const std::size_t base = (std::size_t)len * stride();
  float* ksc = k_sc.data() + (std::size_t)len * (std::size_t)ngroup;
  float* vsc = v_sc.data() + (std::size_t)len * (std::size_t)ngroup;

  for (int g = 0; g < ngroup; ++g) {
    const int j0 = g * kGroup;
    const int j1 = j0 + kGroup < ND ? j0 + kGroup : ND;
    float kamax = 0.0f, vamax = 0.0f;
    for (int j = j0; j < j1; ++j) {
      const float ka = std::fabs(k_row[j]), va = std::fabs(v_row[j]);
      if (ka > kamax) kamax = ka;
      if (va > vamax) vamax = va;
    }
    // Symmetric range [-127,127]; keep a non-zero scale so 0 dequantizes to 0.
    const float ks = kamax > 0.0f ? kamax / 127.0f : 1.0f / 127.0f;
    const float vs = vamax > 0.0f ? vamax / 127.0f : 1.0f / 127.0f;
    ksc[g] = ks;
    vsc[g] = vs;
    for (int j = j0; j < j1; ++j) {
      int kq = (int)std::lrintf(k_row[j] / ks);
      int vq = (int)std::lrintf(v_row[j] / vs);
      kq = kq < -127 ? -127 : (kq > 127 ? 127 : kq);
      vq = vq < -127 ? -127 : (vq > 127 ? 127 : vq);
      kdata[base + (std::size_t)j] = (int8_t)kq;
      vdata[base + (std::size_t)j] = (int8_t)vq;
    }
  }
  if (keep_history) {
    std::memcpy(k_hist.data() + (std::size_t)len * (std::size_t)ND, k_row,
                (std::size_t)ND * sizeof(float));
    std::memcpy(v_hist.data() + (std::size_t)len * (std::size_t)ND, v_row,
                (std::size_t)ND * sizeof(float));
  }
  ++len;
  return true;
}

void KvBlockQ8::load_k_row(int h, int p, float* out) const {
  const int j0 = h * head_dim;
  const std::size_t base = (std::size_t)p * stride() + (std::size_t)j0;
  const float* sc = k_sc.data() + (std::size_t)p * (std::size_t)ngroup;
  for (int d = 0; d < head_dim; ++d) {
    const int j = j0 + d;
    out[d] = (float)kdata[base + (std::size_t)d] * sc[j / kGroup];
  }
}

void KvBlockQ8::load_v_row(int h, int p, float* out) const {
  const int j0 = h * head_dim;
  const std::size_t base = (std::size_t)p * stride() + (std::size_t)j0;
  const float* sc = v_sc.data() + (std::size_t)p * (std::size_t)ngroup;
  for (int d = 0; d < head_dim; ++d) {
    const int j = j0 + d;
    out[d] = (float)vdata[base + (std::size_t)d] * sc[j / kGroup];
  }
}

void KvBlockQ8::load_k_row_exact(int h, int p, float* out) const {
  if (!keep_history || k_hist.empty() || p < 0 || p >= len) {
    load_k_row(h, p, out);
    return;
  }
  const std::size_t base =
      (std::size_t)p * (std::size_t)(n_head * head_dim) + (std::size_t)(h * head_dim);
  std::memcpy(out, k_hist.data() + base, (std::size_t)head_dim * sizeof(float));
}

void KvBlockQ8::load_v_row_exact(int h, int p, float* out) const {
  if (!keep_history || v_hist.empty() || p < 0 || p >= len) {
    load_v_row(h, p, out);
    return;
  }
  const std::size_t base =
      (std::size_t)p * (std::size_t)(n_head * head_dim) + (std::size_t)(h * head_dim);
  std::memcpy(out, v_hist.data() + base, (std::size_t)head_dim * sizeof(float));
}

std::size_t KvBlockQ8::bytes_full() const {
  const std::size_t ND = (std::size_t)n_head * (std::size_t)head_dim;
  std::size_t payload = (std::size_t)kBlock * ND * 2;                       // K+V int8
  std::size_t scales = (std::size_t)kBlock * (std::size_t)ngroup * 4 * 2;   // K+V scales
  return payload + scales;
}

std::size_t KvBlockQ8::bytes_used() const {
  const std::size_t ND = (std::size_t)n_head * (std::size_t)head_dim;
  std::size_t payload = (std::size_t)len * ND * 2;
  std::size_t scales = (std::size_t)len * (std::size_t)ngroup * 4 * 2;
  std::size_t hist = 0;
  if (keep_history) hist = (std::size_t)len * ND * sizeof(float) * 2;
  return payload + scales + hist;
}

std::size_t KvBlockQ8::bytes_wire_full() const {
  const std::size_t ND = (std::size_t)n_head * (std::size_t)head_dim;
  return (std::size_t)kBlock * ND * 2 +
         (std::size_t)kBlock * (std::size_t)ngroup * 4 * 2;
}

std::size_t KvBlockQ8::bytes_wire_used() const {
  const std::size_t ND = (std::size_t)n_head * (std::size_t)head_dim;
  return (std::size_t)len * ND * 2 +
         (std::size_t)len * (std::size_t)ngroup * 4 * 2;
}

KvCacheQ8::KvCacheQ8(int n_head_, int head_dim_, bool keep_history_)
    : n_head(n_head_), head_dim(head_dim_), keep_history(keep_history_) {}

void KvCacheQ8::append(const float* k_row, const float* v_row) {
  if (blocks.empty() || blocks.back().len >= KvBlockQ8::kBlock)
    blocks.emplace_back(n_head, head_dim, keep_history);
  blocks.back().append_key(k_row, v_row);
}

void KvCacheQ8::truncate(int n) {
  if (n < 0) n = 0;
  int keep = n;
  std::vector<KvBlockQ8> kept;
  for (auto& b : blocks) {
    if (keep <= 0) break;
    if (b.len <= keep) {
      kept.push_back(std::move(b));
      keep -= b.len;
    } else {
      b.len = keep;
      keep = 0;
      kept.push_back(std::move(b));
    }
  }
  blocks.swap(kept);
}

int KvCacheQ8::seq_len() const {
  int s = 0;
  for (auto& b : blocks) s += b.len;
  return s;
}

std::size_t KvCacheQ8::bytes_total() const {
  std::size_t s = 0;
  for (auto& b : blocks) s += b.bytes_used();
  return s;
}

std::size_t KvCacheQ8::bytes_wire_total() const {
  std::size_t s = 0;
  for (auto& b : blocks) s += b.bytes_wire_used();
  return s;
}

std::size_t KvCacheQ8::bytes_fp16_same_len() const {
  return (std::size_t)seq_len() * n_head * head_dim * 2 /*K+V*/ * 2 /*fp16*/;
}

}  // namespace ours
