// tokenizer.cpp — GGUF tokenizer: BPE merge ranks (GPT-2 style) + SPM
// score-merge (llama/SentencePiece vocab with no explicit merges) + byte fallback.
#include "tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <unordered_map>

namespace ours {

int32_t Tokenizer::find_piece(const std::string& s) const {
  for (size_t i = 0; i < pieces.size(); ++i)
    if (pieces[i] == s) return (int32_t)i;
  return -1;
}

// Space marker used by the vocabulary: U+2581 (SPM), U+0120 (GPT-2) or ' '.
static std::string space_marker(const std::vector<std::string>& pieces) {
  for (const auto& p : pieces)
    if (p.find("\xE2\x96\x81") != std::string::npos) return "\xE2\x96\x81";
  for (const auto& p : pieces)
    if (p.find("\xC4\xA0") != std::string::npos) return "\xC4\xA0";
  return " ";
}

// Byte-fallback pieces are written as "<0xXX>".
static bool byte_piece(const std::string& p, unsigned char& b) {
  if (p.size() != 6 || p[0] != '<' || p[1] != '0' || p[2] != 'x' || p[5] != '>') return false;
  auto hex = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  int h = hex(p[3]), l = hex(p[4]);
  if (h < 0 || l < 0) return false;
  b = (unsigned char)((h << 4) | l);
  return true;
}

static std::string map_space(const std::string& s) {
  std::string o;
  o.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (i + 2 < s.size() && (unsigned char)s[i] == 0xE2 &&
        (unsigned char)s[i + 1] == 0x96 && (unsigned char)s[i + 2] == 0x81) {
      o.push_back(' ');
      i += 2;
    } else if (i + 1 < s.size() && (unsigned char)s[i] == 0xC4 &&
               (unsigned char)s[i + 1] == 0xA0) {
      // GPT-2 byte-level BPE (Qwen and friends) encodes the space as U+0120.
      o.push_back(' ');
      ++i;
    } else if (i + 1 < s.size() && (unsigned char)s[i] == 0xC4 &&
               (unsigned char)s[i + 1] == 0x8A) {
      o.push_back('\n');
      ++i;
    } else {
      o.push_back(s[i]);
    }
  }
  return o;
}

void Tokenizer::encode(const std::string& text, std::vector<int32_t>& out, bool add_bos_flag) const {
  out.clear();
  if (pieces.empty()) return;
  if (add_bos_flag && bos >= 0) out.push_back(bos);
  const bool spm = merges.empty();
  const std::string marker = space_marker(pieces);
  std::string src = text;
  // SentencePiece vocabularies use an implicit leading space (U+2581 prefix).
  if (spm && (src.empty() || src[0] != ' ')) src = " " + src;

  // 1) One symbol per UTF-8 character; spaces become the vocabulary marker.
  std::vector<std::string> syms;
  syms.reserve(src.size());
  for (size_t i = 0; i < src.size();) {
    unsigned char c = (unsigned char)src[i];
    size_t len = 1;
    if ((c & 0x80) == 0) len = 1;
    else if ((c & 0xE0) == 0xC0) len = 2;
    else if ((c & 0xF0) == 0xE0) len = 3;
    else if ((c & 0xF8) == 0xF0) len = 4;
    if (i + len > src.size()) len = 1;
    std::string ch = src.substr(i, len);
    if (ch == " ") ch = marker;
    syms.push_back(ch);
    i += len;
  }

  if (!spm) {
    // 2a) BPE: merge the globally lowest-rank adjacent pair until fixpoint.
    std::unordered_map<std::string, int> rank;
    rank.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) rank[merges[i]] = (int)i;
    while (syms.size() >= 2) {
      int best_rank = -1;
      size_t best_pos = 0;
      for (size_t p = 0; p + 1 < syms.size(); ++p) {
        auto it = rank.find(syms[p] + " " + syms[p + 1]);
        if (it != rank.end() && (best_rank < 0 || it->second < best_rank)) {
          best_rank = it->second;
          best_pos = p;
        }
      }
      if (best_rank < 0) break;
      syms[best_pos] += syms[best_pos + 1];
      syms.erase(syms.begin() + (long)best_pos + 1);
    }
  } else {
    // 2b) SentencePiece: merge the adjacent pair whose concatenation has the
    // highest vocabulary score (ties: leftmost), until no pair matches.
    std::unordered_map<std::string, int32_t> id_of;
    std::unordered_map<std::string, float> score_of;
    id_of.reserve(pieces.size() * 2);
    score_of.reserve(pieces.size() * 2);
    for (size_t i = 0; i < pieces.size(); ++i) {
      id_of[pieces[i]] = (int32_t)i;
      score_of[pieces[i]] = i < scores.size() ? scores[i] : 0.0f;
    }
    while (syms.size() >= 2) {
      float best_score = 0.0f;
      size_t best_pos = (size_t)-1;
      for (size_t p = 0; p + 1 < syms.size(); ++p) {
        auto it = score_of.find(syms[p] + syms[p + 1]);
        if (it != score_of.end() && (best_pos == (size_t)-1 || it->second > best_score)) {
          best_score = it->second;
          best_pos = p;
        }
      }
      if (best_pos == (size_t)-1) break;
      syms[best_pos] += syms[best_pos + 1];
      syms.erase(syms.begin() + (long)best_pos + 1);
    }
  }

  // 3) Map symbols to ids via the exact piece table; byte fallback otherwise.
  std::unordered_map<std::string, int32_t> mp;
  std::unordered_map<std::string, int32_t> byte_ids;
  mp.reserve(pieces.size() * 2);
  size_t max_piece = 1;
  for (size_t i = 0; i < pieces.size(); ++i) {
    mp[pieces[i]] = (int32_t)i;
    if (pieces[i].size() > max_piece) max_piece = pieces[i].size();
    unsigned char b;
    if (byte_piece(pieces[i], b)) byte_ids[std::string(1, (char)b)] = (int32_t)i;
  }
  for (auto& s : syms) {
    auto it = mp.find(s);
    unsigned char sb;
    if (it != mp.end() && !byte_piece(s, sb)) {
      out.push_back(it->second);
      continue;
    }
    // Greedy longest-prefix split, then byte fallback, then unk.
    size_t pos = 0;
    bool ok_all = true;
    while (pos < s.size()) {
      size_t best_len = 0;
      int32_t best_id = -1;
      size_t lim = s.size() - pos < max_piece ? s.size() - pos : max_piece;
      for (size_t l = 1; l <= lim; ++l) {
        auto jt = mp.find(s.substr(pos, l));
        if (jt != mp.end()) {
          unsigned char b;
          if (byte_piece(s.substr(pos, l), b)) continue;
          best_len = l; best_id = jt->second;
        }
      }
      if (best_id < 0) { ok_all = false; break; }
      out.push_back(best_id);
      pos += best_len;
    }
    if (!ok_all) {
      for (unsigned char c : s) {
        auto bt = byte_ids.find(std::string(1, (char)c));
        if (bt != byte_ids.end()) out.push_back(bt->second);
        else out.push_back(unk);
      }
    }
  }
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
  std::string o;
  for (int32_t id : ids) {
    if (id < 0 || (size_t)id >= pieces.size()) continue;
    if (id == bos || id == eos) continue;
    const std::string& p = pieces[(size_t)id];
    unsigned char b;
    if (byte_piece(p, b)) {
      o.push_back((char)b);
      continue;
    }
    o += map_space(p);
  }
  return o;
}

}  // namespace ours
