#!/usr/bin/env python3
"""Merge the two prefill sessions into one pooled record.

Session A ran while the machine was idle; session B collided with background load
in two of its six rounds (every arm fell together). Pooling the 12 paired rounds
and taking medians keeps the contaminated rounds from deciding the number, the
same way the decode figure pools 80 rounds over 6 sessions.

The raw arrays from session A were read off the run log because that JSON was
overwritten by session B.
"""
import json
import statistics as st

A = {
    "pertoken_raw": [57.53, 62.01, 58.36, 60.04, 24.51, 48.78],
    "chunked_raw": [154.69, 167.23, 158.97, 157.94, 68.89, 85.54],
    "llama_raw": [371.94, 340.80, 340.11, 339.26, 300.12, 277.80],
    "clock_min_mhz": 2635,
    "clock_max_mhz": 2996,
    "clock_median_pct_of_max": 83.2,
}
B = json.load(open(r"results\qwen35_prefill_threeway.json", encoding="utf-8"))
MAX_MHZ = 3301.0


def cv(xs):
    return st.pstdev(xs) / st.mean(xs) * 100.0


pt = A["pertoken_raw"] + B["pertoken_raw"]
ck = A["chunked_raw"] + B["chunked_raw"]
ll = A["llama_raw"] + B["llama_raw"]
ratios = [c / l for c, l in zip(A["chunked_raw"], A["llama_raw"])] + \
         [c / l for c, l in zip(B["chunked_raw"], B["llama_raw"])]
clock_med = st.median([A["clock_median_pct_of_max"], B["clock_median_pct_of_max"]]) \
    / 100.0 * MAX_MHZ

doc = {
    "model": "Qwen3.5-0.8B-Q4_0.gguf",
    "threads": 6,
    "cpu": "AMD Ryzen 5 7535HS, 6C/12T, 3301 MHz max",
    "ours_prompt_tokens": 521,
    "llama_prompt_tokens": 512,
    "max_new": 1,
    "sessions": 2,
    "rounds": len(pt),
    "note": "Dua sesi digabung, tiap sesi mengukur tiga jalur berpasangan dalam ronde "
            "yang sama dengan urutan dirotasi. max-new 1 sehingga angka = laju "
            "penyerapan prompt saja. tok/s/GHz memakai clock median sesi sebagai "
            "pembagi bersama, karena semua jalur berjalan pada clock yang sama.",
    "pertoken_raw": pt,
    "chunked_raw": ck,
    "llama_raw": ll,
    "pertoken_median": st.median(pt),
    "chunked_median": st.median(ck),
    "llama_median": st.median(ll),
    "pertoken_cv_pct": round(cv(pt), 1),
    "chunked_cv_pct": round(cv(ck), 1),
    "llama_cv_pct": round(cv(ll), 1),
    "chunk_vs_pertoken": st.median(ck) / st.median(pt),
    "chunk_vs_llama": st.median(ck) / st.median(ll),
    "ratio_cv_pct": round(cv(ratios), 1),
    "clock_min_mhz": min(A["clock_min_mhz"], B["clock_min_mhz"]),
    "clock_max_mhz": max(A["clock_max_mhz"], B["clock_max_mhz"]),
    "clock_median_pct_of_max": round(clock_med / MAX_MHZ * 100, 1),
    "tok_s_per_ghz": {
        "pertoken": round(st.median(pt) / clock_med * 1000, 1),
        "chunked": round(st.median(ck) / clock_med * 1000, 1),
        "llama": round(st.median(ll) / clock_med * 1000, 1),
    },
}
with open(r"results\qwen35_prefill_pooled.json", "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2)

print("rounds %d (2 sesi), clock %d-%d MHz (median %.0f%% of max)"
      % (doc["rounds"], doc["clock_min_mhz"], doc["clock_max_mhz"],
         doc["clock_median_pct_of_max"]))
for k in ("pertoken", "chunked", "llama"):
    print("%-9s median %6.2f tok/s  CV %4.1f%%  %.1f tok/s/GHz"
          % (k, doc[k + "_median"], doc[k + "_cv_pct"], doc["tok_s_per_ghz"][k]))
print("chunked/per-token %.2fx ; chunked/llama %.3fx (ratio CV %.1f%%)"
      % (doc["chunk_vs_pertoken"], doc["chunk_vs_llama"], doc["ratio_cv_pct"]))
print("wrote results/qwen35_prefill_pooled.json")
