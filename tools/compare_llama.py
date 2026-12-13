#!/usr/bin/env python3
"""compare_llama.py: interleaved ours-vs-llama.cpp comparison.

Per round: one `ours run` and one `llama-bench` with the same threads, max_new
and greedy decoding, order alternated, and -r 1 so llama-bench measures the same
short burst. Only the paired ratio is defensible on a throttling laptop.

Usage:
  python tools/compare_llama.py --model M.gguf --bench llama-bench.exe \
      --threads 6 --max-new 64 --rounds 8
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

import envcfg

PROMPT = "Once upon a time there was a little girl named Lily."
RE_DECODE = re.compile(r"decode=([0-9.]+)s \(([0-9.]+) tok/s\)")
RE_PREFILL = re.compile(r"prefill=([0-9.]+)s \(([0-9.]+) tok/s\)")
RE_BENCH_PP = re.compile(r"\|\s*pp(\d+)\s*\|\s*([0-9.]+)")
RE_BENCH_TG = re.compile(r"\|\s*tg(\d+)\s*\|\s*([0-9.]+)")


def ours(exe, model, threads, max_new, flags):
    cmd = [exe, "run", "--model", model, "--prompt", PROMPT, "--max-new", str(max_new),
           "--temp", "0", "--threads", str(threads)] + flags
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"ours failed\n{p.stdout}\n{p.stderr}")
    md = RE_DECODE.search(p.stdout)
    mp = RE_PREFILL.search(p.stdout)
    if not (md and mp):
        raise RuntimeError(f"unparsable ours output:\n{p.stdout}")
    return {"decode": float(md.group(2)), "prefill": float(mp.group(2))}


def llama(bench, model, threads, max_new):
    cmd = [bench, "-m", model, "-p", "25", "-n", str(max_new), "-r", "1",
           "-t", str(threads), "-ngl", "0", "-o", "md"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"llama-bench failed\n{p.stdout}\n{p.stderr}")
    pp = RE_BENCH_PP.search(p.stdout)
    tg = RE_BENCH_TG.search(p.stdout)
    if not (pp and tg):
        raise RuntimeError(f"unparsable llama-bench output:\n{p.stdout}")
    return {"tg": float(tg.group(2)), "pp": float(pp.group(2))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=envcfg.get("OURS", "build-gpp/ours.exe"))
    ap.add_argument("--bench", default=envcfg.get("BENCH"), help="llama-bench path (default: .env BENCH)")
    ap.add_argument("--model", default=envcfg.get("MODEL"), help="GGUF path (default: .env MODEL)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=envcfg.get_int("ROUNDS", 8))
    ap.add_argument("--cooldown-s", type=float, default=60.0)
    ap.add_argument("--ours-flags", default="")
    ap.add_argument("--out", default=os.path.join("results", "compare_llama.json"))
    args = ap.parse_args()
    if not args.bench or not args.model:
        ap.error("--bench and --model are required (set BENCH/MODEL in .env)")
    args.exe, args.bench, args.model = (envcfg.resolve(args.exe), envcfg.resolve(args.bench),
                                        envcfg.resolve(args.model))
    for p in (args.exe, args.bench, args.model):
        if not os.path.isfile(p):
            print(f"missing: {p}", file=sys.stderr)
            return 2
    fl = args.ours_flags.split()

    ours(args.exe, args.model, args.threads, args.max_new, fl)
    llama(args.bench, args.model, args.threads, args.max_new)
    if args.cooldown_s > 0:
        print(f"[cooldown] {args.cooldown_s:.0f}s", flush=True)
        time.sleep(args.cooldown_s)

    oa, la = [], []
    for r in range(args.rounds):
        order = ["ours", "llama"] if r % 2 == 0 else ["llama", "ours"]
        ro = rl = None
        for who in order:
            print(f"[round {r + 1}] {who}", flush=True)
            if who == "ours":
                ro = ours(args.exe, args.model, args.threads, args.max_new, fl)
            else:
                rl = llama(args.bench, args.model, args.threads, args.max_new)
        oa.append(ro)
        la.append(rl)

    rt = [o["decode"] / l["tg"] for o, l in zip(oa, la)]
    rp = [o["prefill"] / l["pp"] for o, l in zip(oa, la)]
    doc = {
        "schema": "ours.compare_llama.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": os.path.abspath(args.model),
        "threads": args.threads,
        "max_new": args.max_new,
        "ours_flags": fl,
        "rounds": args.rounds,
        "ours_decode_median": statistics.median(x["decode"] for x in oa),
        "llama_tg_median": statistics.median(x["tg"] for x in la),
        "paired_decode_ratio_median": statistics.median(rt),
        "paired_decode_ratio_min": min(rt),
        "paired_decode_ratio_max": max(rt),
        "ours_prefill_median": statistics.median(x["prefill"] for x in oa),
        "llama_pp_median": statistics.median(x["pp"] for x in la),
        "paired_prefill_ratio_median": statistics.median(rp),
        "ours_raw": [round(x["decode"], 1) for x in oa],
        "llama_raw": [round(x["tg"], 1) for x in la],
        "paired_ratios": [round(x, 3) for x in rt],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)

    print(f"\nours  decode median {doc['ours_decode_median']:.1f} tok/s")
    print(f"llama tg   median {doc['llama_tg_median']:.1f} tok/s")
    print(f"paired decode ours/llama {doc['paired_decode_ratio_median']:.3f} "
          f"[{doc['paired_decode_ratio_min']:.3f}, {doc['paired_decode_ratio_max']:.3f}]")
    print(f"paired prefill ours/llama {doc['paired_prefill_ratio_median']:.3f}")
    print(f"per-round ratios: {doc['paired_ratios']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
