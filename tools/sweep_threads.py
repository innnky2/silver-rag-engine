#!/usr/bin/env python3
"""sweep_threads.py - thread scaling + per-stage profile for ours-engine vs llama.cpp.

One factor changes between rows: the thread count. Everything else is fixed
(same model file, same prompt, same max_new, greedy).

Two questions this answers:

  1. Does more parallelism actually buy throughput? If ours decode TPS is flat
     in the thread count while llama.cpp scales, the limit is per-token
     dispatch/barrier overhead, not memory bandwidth.

  2. Where does the time go at each thread count? The profile run splits a
     token into matvec / attention / KV / norm, so a stage that does not
     shrink with threads is the serial part (Amdahl) and a stage that shrinks
     less than linearly is contention.

Protocol: warmup discarded, N measured runs per thread count, llama-bench run
with the same thread count, medians reported. Nothing is combined: prefill and
decode stay separate, and ours vs llama.cpp prefill are labelled non-equivalent
because llama.cpp batches the prompt while ours decodes token by token.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

PROMPT = (
    "Once upon a time there was a little girl named Lily. "
    "She loved to play in the garden with her dog."
)

RE_PREFILL = re.compile(r"prefill=([0-9.]+)s \(([0-9.]+) tok/s\)")
RE_DECODE = re.compile(r"decode=([0-9.]+)s \(([0-9.]+) tok/s\)")
RE_STAGE = re.compile(r"STAGE (\w+) (\w+) ([0-9.]+) ([0-9.]+)")
RE_BENCH_PP = re.compile(r"\|\s*pp(\d+)\s*\|\s*([0-9.]+)")
RE_BENCH_TG = re.compile(r"\|\s*tg(\d+)\s*\|\s*([0-9.]+)")


def ours_run(exe, model, threads, max_new, profile=False):
    cmd = [exe, "run", "--model", model, "--prompt", PROMPT, "--max-new", str(max_new),
           "--temp", "0", "--threads", str(threads)]
    if profile:
        cmd.append("--profile")
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ours failed: {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    out = p.stdout
    m_pre = RE_PREFILL.search(out)
    m_dec = RE_DECODE.search(out)
    if not (m_pre and m_dec):
        raise RuntimeError(f"unparsable ours output:\n{out}")
    rec = {
        "prefill_tps": float(m_pre.group(2)),
        "decode_tps": float(m_dec.group(2)),
    }
    if profile:
        stages = {}
        for phase, name, ms, pct in RE_STAGE.findall(out):
            if phase == "decode":
                stages[name] = {"ms": float(ms), "pct": float(pct)}
        rec["decode_stages"] = stages
        m_wall = re.search(r"profilewall decode=([0-9.]+)ms/tok", out)
        if m_wall:
            rec["decode_ms_per_tok"] = float(m_wall.group(1))
    return rec


def llama_bench(bench_exe, model, threads, max_new, reps):
    cmd = [bench_exe, "-m", model, "-p", "25", "-n", str(max_new), "-r", str(reps),
           "-t", str(threads), "-ngl", "0", "-o", "md"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"llama-bench failed: {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    out = p.stdout
    pp = RE_BENCH_PP.search(out)
    tg = RE_BENCH_TG.search(out)
    if not (pp and tg):
        raise RuntimeError(f"unparsable llama-bench output:\n{out}")
    return {
        "pp25_tps": float(pp.group(2)),
        "pp25_sd": 0.0,
        "tg64_tps": float(tg.group(2)),
        "tg64_sd": 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="build-gpp/ours.exe")
    ap.add_argument("--bench", required=True, help="path to llama-bench.exe")
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads-list", default="1,2,3,4,6")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--llama-reps", type=int, default=5)
    ap.add_argument("--cooldown-s", type=float, default=120.0)
    ap.add_argument("--out", default=os.path.join("results", "thread_sweep.json"))
    args = ap.parse_args()

    for path in (args.exe, args.bench, args.model):
        if not os.path.isfile(path):
            print(f"missing file: {path}", file=sys.stderr)
            return 2

    threads_list = [int(t) for t in args.threads_list.split(",") if t.strip()]
    if 1 not in threads_list:
        threads_list.insert(0, 1)

    print("[warmup]", flush=True)
    ours_run(args.exe, args.model, threads_list[-1], args.max_new)
    if args.cooldown_s > 0:
        print(f"[cooldown] {args.cooldown_s:.0f}s", flush=True)
        time.sleep(args.cooldown_s)

    rows = []
    for t in threads_list:
        print(f"[threads={t}] ours", flush=True)
        samples = [ours_run(args.exe, args.model, t, args.max_new) for _ in range(args.runs)]
        prof = ours_run(args.exe, args.model, t, args.max_new, profile=True)
        bench = llama_bench(args.bench, args.model, t, args.max_new, args.llama_reps)
        rows.append({
            "threads": t,
            "ours_prefill_tps": statistics.median(s["prefill_tps"] for s in samples),
            "ours_decode_tps": statistics.median(s["decode_tps"] for s in samples),
            "ours_decode_min": min(s["decode_tps"] for s in samples),
            "ours_decode_max": max(s["decode_tps"] for s in samples),
            "ours_decode_samples": [round(s["decode_tps"], 2) for s in samples],
            "ours_decode_stages": prof.get("decode_stages", {}),
            "ours_decode_ms_per_tok": prof.get("decode_ms_per_tok"),
            "llama_pp25_tps": bench["pp25_tps"],
            "llama_pp25_sd": bench["pp25_sd"],
            "llama_tg64_tps": bench["tg64_tps"],
            "llama_tg64_sd": bench["tg64_sd"],
        })

    base = rows[0]  # threads == 1
    for r in rows:
        r["ours_decode_scaling"] = r["ours_decode_tps"] / base["ours_decode_tps"]
        r["llama_tg_scaling"] = r["llama_tg64_tps"] / base["llama_tg64_tps"]
        r["ours_parallel_efficiency"] = r["ours_decode_scaling"] / r["threads"]
        r["llama_parallel_efficiency"] = r["llama_tg_scaling"] / r["threads"]
        r["decode_ratio_ours_over_llama"] = r["ours_decode_tps"] / r["llama_tg64_tps"]
        r["prefill_ratio_ours_over_llama"] = r["ours_prefill_tps"] / r["llama_pp25_tps"]

    doc = {
        "schema": "ours.thread_sweep.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": os.path.abspath(args.model),
        "exe": os.path.abspath(args.exe),
        "bench": os.path.abspath(args.bench),
        "protocol": {
            "one_factor": "thread count only",
            "warmup_runs": 1,
            "measured_runs": args.runs,
            "llama_reps": args.llama_reps,
            "max_new": args.max_new,
            "temp": 0,
            "prompt": PROMPT,
            "prefill_comparison": "NOT equivalent: ours decodes the prompt token by "
                                  "token, llama.cpp batches it as one GEMM",
        },
        "rows": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)

    print(f"\nwrote {args.out}\n")
    print(f"{'thr':>3s} {'ours dec':>9s} {'scale':>6s} {'eff':>5s} "
          f"{'llama tg':>9s} {'scale':>6s} {'eff':>5s} {'dec ratio':>9s} {'pp ratio':>8s}")
    for r in rows:
        print(f"{r['threads']:3d} {r['ours_decode_tps']:9.1f} {r['ours_decode_scaling']:6.2f} "
              f"{r['ours_parallel_efficiency']:5.2f} {r['llama_tg64_tps']:9.1f} "
              f"{r['llama_tg_scaling']:6.2f} {r['llama_parallel_efficiency']:5.2f} "
              f"{r['decode_ratio_ours_over_llama']:9.3f} {r['prefill_ratio_ours_over_llama']:8.3f}")

    print("\ndecode stage profile (ms/token, % of stage total), per thread count:")
    stage_names = ["matvec_qkv", "matvec_attn_out", "matvec_ffn", "matvec_head",
                   "attn", "kv_append", "rope", "attn_norm", "ffn_norm"]
    print(f"{'thr':>3s} {'total':>7s} " + " ".join(f"{n[:13]:>13s}" for n in stage_names))
    for r in rows:
        st = r["ours_decode_stages"]
        cells = " ".join(
            f"{st[n]['ms']:13.4f}" if n in st else f"{'-':>13s}" for n in stage_names)
        print(f"{r['threads']:3d} {r['ours_decode_ms_per_tok'] or 0:7.3f} {cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
