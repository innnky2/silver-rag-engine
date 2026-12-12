#!/usr/bin/env python3
"""Three-arm interleaved prefill comparison, one session.

Arms: ours token-by-token (--no-batch-prefill), ours chunked GEMM (default), and
llama.cpp pp512. All three run inside the same round with the order rotated, so
whatever the laptop does to its clock hits every arm.

Noise indicators written to the JSON:
  * per-arm coefficient of variation (CV)
  * clock range from the Windows counter "Processor Frequency"
  * throughput per GHz for each arm (removes the clock from the comparison)
  * CV of the per-round ratios, which is what the paired design is for
"""
import json
import re
import statistics as st
import subprocess
import time

OURS = r"build-gpp\ours.exe"
BENCH = r"C:\Users\idepa\Downloads\magang\coba-llamacpp\llama-bin\llama-bench.exe"
MODEL = r"C:\Users\idepa\Downloads\magang\coba-llamacpp\models\Qwen3.5-0.8B-Q4_0.gguf"
PROMPT = open(r"results\prefill_prompt.txt", encoding="utf-8").read()
ROUNDS = 6
MAX_MHZ = 3301.0
RE_PREFILL = re.compile(r"prefill=([0-9.]+)s \(([0-9.]+) tok/s\)")

# rotation keeps each arm in each position of the round
ORDERS = [
    ["pertoken", "chunked", "llama"],
    ["llama", "chunked", "pertoken"],
    ["chunked", "pertoken", "llama"],
    ["pertoken", "llama", "chunked"],
    ["llama", "pertoken", "chunked"],
    ["chunked", "llama", "pertoken"],
]


def clock_mhz():
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-Counter '\\Processor Information(_Total)\\Processor Frequency')."
         "CounterSamples.CookedValue"],
        capture_output=True, text=True)
    try:
        return float(out.stdout.strip().splitlines()[-1].replace(",", "."))
    except (ValueError, IndexError):
        return float("nan")


def ours(flags):
    c0 = clock_mhz()
    cmd = [OURS, "run", "--model", MODEL, "--prompt", PROMPT, "--max-new", "1",
           "--temp", "0", "--threads", "6"] + flags
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if p.returncode != 0:
        raise RuntimeError(p.stdout + p.stderr)
    return {"tok_s": float(RE_PREFILL.search(p.stdout).group(2)),
            "mhz": (c0 + clock_mhz()) / 2}


def llama():
    c0 = clock_mhz()
    cmd = [BENCH, "-m", MODEL, "-p", "512", "-n", "0", "-r", "1", "-t", "6",
           "-ngl", "0", "-o", "json"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if p.returncode != 0:
        raise RuntimeError(p.stdout + p.stderr)
    rows = json.loads(p.stdout[p.stdout.index("["):])
    return {"tok_s": rows[0]["avg_ts"], "mhz": (c0 + clock_mhz()) / 2}


def cv(xs):
    return st.pstdev(xs) / st.mean(xs) * 100.0


print("[cooldown] 20s", flush=True)
time.sleep(20)

arms = {"pertoken": [], "chunked": [], "llama": []}
for r in range(ROUNDS):
    for who in ORDERS[r]:
        res = llama() if who == "llama" else ours(
            ["--no-batch-prefill"] if who == "pertoken" else [])
        arms[who].append(res)
        print("[round %d] %-8s %7.2f tok/s @ %.0f MHz"
              % (r + 1, who, res["tok_s"], res["mhz"]), flush=True)

ot = [x["tok_s"] for x in arms["pertoken"]]
ct = [x["tok_s"] for x in arms["chunked"]]
lt = [x["tok_s"] for x in arms["llama"]]
mhz = [x["mhz"] for a in arms.values() for x in a]

doc = {
    "model": "Qwen3.5-0.8B-Q4_0.gguf",
    "threads": 6,
    "cpu": "AMD Ryzen 5 7535HS, 6C/12T, 3301 MHz max",
    "ours_prompt_tokens": 520,
    "llama_prompt_tokens": 512,
    "max_new": 1,
    "note": "Tiga jalur diukur berpasangan dalam satu ronde, urutan dirotasi tiap "
            "ronde. max-new 1 sehingga angka = laju penyerapan prompt saja. Clock "
            "dibaca dari perf counter Windows 'Processor Frequency'.",
    "rounds": ROUNDS,
    "pertoken_raw": [round(x, 2) for x in ot],
    "chunked_raw": [round(x, 2) for x in ct],
    "llama_raw": [round(x, 2) for x in lt],
    "pertoken_median": st.median(ot),
    "chunked_median": st.median(ct),
    "llama_median": st.median(lt),
    "pertoken_cv_pct": round(cv(ot), 1),
    "chunked_cv_pct": round(cv(ct), 1),
    "llama_cv_pct": round(cv(lt), 1),
    "chunk_vs_pertoken": st.median(ct) / st.median(ot),
    "chunk_vs_llama": st.median(ct) / st.median(lt),
    "clock_min_mhz": round(min(mhz)),
    "clock_max_mhz": round(max(mhz)),
    "clock_median_pct_of_max": round(st.median(mhz) / MAX_MHZ * 100, 1),
    "tok_s_per_ghz": {
        "pertoken": round(st.median([t / x["mhz"] * 1000
                                     for t, x in zip(ot, arms["pertoken"])]), 1),
        "chunked": round(st.median([t / x["mhz"] * 1000
                                    for t, x in zip(ct, arms["chunked"])]), 1),
        "llama": round(st.median([t / x["mhz"] * 1000
                                  for t, x in zip(lt, arms["llama"])]), 1),
    },
    "ratio_cv_pct": round(cv([c / l for c, l in zip(ct, lt)]), 1),
}
with open(r"results\qwen35_prefill_threeway.json", "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2)

pc, cvp = doc["pertoken_median"], doc["pertoken_cv_pct"]
cc, cvc = doc["chunked_median"], doc["chunked_cv_pct"]
lc, cvl = doc["llama_median"], doc["llama_cv_pct"]
print()
print("clock %d-%d MHz (median %.0f%% of max)"
      % (doc["clock_min_mhz"], doc["clock_max_mhz"], doc["clock_median_pct_of_max"]))
print("token-by-token %6.2f tok/s  CV %4.1f%%  (%.1f tok/s/GHz)"
      % (pc, cvp, doc["tok_s_per_ghz"]["pertoken"]))
print("chunked GEMM   %6.2f tok/s  CV %4.1f%%  (%.1f tok/s/GHz)"
      % (cc, cvc, doc["tok_s_per_ghz"]["chunked"]))
print("llama pp512    %6.2f tok/s  CV %4.1f%%  (%.1f tok/s/GHz)"
      % (lc, cvl, doc["tok_s_per_ghz"]["llama"]))
print("chunked/per-token %.2fx ; chunked/llama %.3fx (ratio CV %.1f%%)"
      % (doc["chunk_vs_pertoken"], doc["chunk_vs_llama"], doc["ratio_cv_pct"]))
print("wrote results/qwen35_prefill_threeway.json")
