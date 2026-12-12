#!/usr/bin/env python3
"""Interleaved prefill A/B with a noise indicator.

Absolute prefill numbers drift with the thermal state of the laptop, so the only
number that survives is the paired ratio measured by alternating the two engines
inside one round. Order is flipped every round.

What makes the spread: the CPU clock, not the kernel. This script samples the
Windows performance counter "% of Maximum Frequency" around every run, so the
report can show (a) the clock range during the session, (b) throughput per GHz,
which is clock-independent, and (c) how much of the run-to-run variance follows
the clock.
"""
import json
import re
import statistics as st
import subprocess
import time

OURS = r"build-gpp\ours.exe"
BENCH = r"C:\Users\idepa\Downloads\magang\coba-llamacpp\llama-bin\llama-bench.exe"
MODEL = r"C:\Users\idepa\Downloads\magang\coba-llamacpp\models\Qwen3.5-0.8B-Q4_0.gguf"
PROMPT = open(r"results\prefill_prompt.txt", encoding="utf-8").read().strip()
ROUNDS = 8
MAX_MHZ = 3301.0

RE_PREFILL = re.compile(r"prefill=([0-9.]+)s \(([0-9.]+) tok/s\)")


def clock_mhz():
    """Effective core clock from the Windows perf counter (MHz)."""
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-Counter '\\Processor Information(_Total)\\Processor Frequency')."
         "CounterSamples.CookedValue"],
        capture_output=True, text=True)
    try:
        return float(out.stdout.strip().splitlines()[-1].replace(",", "."))
    except (ValueError, IndexError):
        return float("nan")


def ours():
    c0 = clock_mhz()
    cmd = [OURS, "run", "--model", MODEL, "--prompt", PROMPT, "--max-new", "1",
           "--temp", "0", "--threads", "6"]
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


def corr(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return num / den if den else float("nan")


print("[cooldown] 20s", flush=True)
time.sleep(20)

oa, la = [], []
for r in range(ROUNDS):
    order = ["ours", "llama"] if r % 2 == 0 else ["llama", "ours"]
    ro = rl = None
    for who in order:
        res = ours() if who == "ours" else llama()
        if who == "ours":
            ro = res
        else:
            rl = res
        print("[round %d] %-5s %7.2f tok/s @ %.0f MHz" % (r + 1, who, res["tok_s"],
                                                          res["mhz"]), flush=True)
    oa.append(ro)
    la.append(rl)

ot = [x["tok_s"] for x in oa]
lt = [x["tok_s"] for x in la]
of = [x["mhz"] for x in oa]
lf = [x["mhz"] for x in la]
rt = [o / l for o, l in zip(ot, lt)]
og = [t / f * 1000 for t, f in zip(ot, of)]
lg = [t / f * 1000 for t, f in zip(lt, lf)]

doc = {
    "model": "Qwen3.5-0.8B-Q4_0.gguf",
    "threads": 6,
    "cpu": "AMD Ryzen 5 7535HS, 6C/12T, 3301 MHz max",
    "ours_prompt_tokens": 520,
    "llama_prompt_tokens": 512,
    "note": "Berpasangan per ronde, urutan dibalik tiap ronde. Ours = chunked GEMM "
            "default (blok 64 token), max-new 1. llama = llama-bench -p 512 -n 0 "
            "-r 1 -t 6 -ngl 0. Clock dibaca dari perf counter Windows "
            "'Processor Frequency' sebelum dan sesudah tiap run.",
    "rounds": ROUNDS,
    "ours_raw": [round(x, 2) for x in ot],
    "llama_raw": [round(x, 2) for x in lt],
    "ours_mhz": [round(x) for x in of],
    "llama_mhz": [round(x) for x in lf],
    "ours_median": st.median(ot),
    "llama_median": st.median(lt),
    "ours_cv_pct": round(cv(ot), 1),
    "llama_cv_pct": round(cv(lt), 1),
    "ours_tok_s_per_ghz": round(st.median(og), 1),
    "llama_tok_s_per_ghz": round(st.median(lg), 1),
    "clock_range_mhz": [round(min(of + lf)), round(max(of + lf))],
    "clock_pct_of_max_median": round(st.median(of + lf) / MAX_MHZ * 100, 1),
    "corr_clock_throughput_ours": round(corr(of, ot), 2),
    "corr_clock_throughput_llama": round(corr(lf, lt), 2),
    "paired_ratio_median": st.median(rt),
    "paired_ratio_min": min(rt),
    "paired_ratio_max": max(rt),
    "paired_ratio_cv_pct": round(cv(rt), 1),
    "paired_ratios": [round(x, 3) for x in rt],
}
with open(r"results\qwen35_prefill_paired.json", "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2)

print()
print("clock %.0f-%.0f MHz (median %.0f%% of max)"
      % (doc["clock_range_mhz"][0], doc["clock_range_mhz"][1],
         doc["clock_pct_of_max_median"]))
print("ours  median %6.2f tok/s  CV %4.1f%%  -> %.1f tok/s/GHz"
      % (doc["ours_median"], doc["ours_cv_pct"], doc["ours_tok_s_per_ghz"]))
print("llama median %6.2f tok/s  CV %4.1f%%  -> %.1f tok/s/GHz"
      % (doc["llama_median"], doc["llama_cv_pct"], doc["llama_tok_s_per_ghz"]))
print("corr(clock, tok/s): ours %+.2f  llama %+.2f"
      % (doc["corr_clock_throughput_ours"], doc["corr_clock_throughput_llama"]))
print("paired ratio %.3f [%.3f, %.3f]  CV %.1f%%"
      % (doc["paired_ratio_median"], doc["paired_ratio_min"],
         doc["paired_ratio_max"], doc["paired_ratio_cv_pct"]))
print("wrote results/qwen35_prefill_paired.json")
