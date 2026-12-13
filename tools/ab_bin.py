#!/usr/bin/env python3
"""ab_bin.py: paired A/B between two builds of the same engine.

Rounds alternate A,B,B,A so thermal creep lands on both builds. Reports the
median of each and the paired per-round ratio A/B. Never compare builds from
separate sessions.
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

PROMPT = (
    "Once upon a time there was a little girl named Lily. "
    "She loved to play in the garden with her dog."
)
RE_DECODE = re.compile(r"decode=([0-9.]+)s \(([0-9.]+) tok/s\)")
RE_PREFILL = re.compile(r"prefill=([0-9.]+)s \(([0-9.]+) tok/s\)")
RE_IDS = re.compile(r"OUT-IDS((?: -?[0-9]+)+)")


def run(exe, model, threads, max_new, extra):
    cmd = [exe, "run", "--model", model, "--prompt", PROMPT, "--max-new", str(max_new),
           "--temp", "0", "--threads", str(threads), "--print-ids"] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"{exe} failed\n{p.stdout}\n{p.stderr}")
    m = RE_DECODE.search(p.stdout)
    mp = RE_PREFILL.search(p.stdout)
    mi = RE_IDS.search(p.stdout)
    if not (m and mp):
        raise RuntimeError(f"unparsable output from {exe}:\n{p.stdout}")
    return {
        "decode_tps": float(m.group(2)),
        "prefill_tps": float(mp.group(2)),
        "out_ids": [int(x) for x in mi.group(1).split()] if mi else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline binary")
    ap.add_argument("--b", required=True, help="variant binary")
    ap.add_argument("--a-flags", default="", help="extra flags for A, space separated")
    ap.add_argument("--b-flags", default="", help="extra flags for B, space separated")
    ap.add_argument("--model", default=envcfg.get("MODEL"), help="GGUF path (default: .env MODEL)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=envcfg.get_int("ROUNDS", 6))
    ap.add_argument("--cooldown-s", type=float, default=60.0)
    ap.add_argument("--out", default=os.path.join("results", "ab.json"))
    args = ap.parse_args()
    if not args.model:
        ap.error("--model is required (set MODEL in .env)")
    args.a, args.b, args.model = (envcfg.resolve(args.a), envcfg.resolve(args.b),
                                  envcfg.resolve(args.model))

    for path in (args.a, args.b, args.model):
        if not os.path.isfile(path):
            print(f"missing: {path}", file=sys.stderr)
            return 2
    afl = args.a_flags.split()
    bfl = args.b_flags.split()

    run(args.a, args.model, args.threads, args.max_new, afl)
    run(args.b, args.model, args.threads, args.max_new, bfl)
    if args.cooldown_s > 0:
        print(f"[cooldown] {args.cooldown_s:.0f}s", flush=True)
        time.sleep(args.cooldown_s)

    sa, sb = [], []
    for r in range(args.rounds):
        order = [("a", args.a), ("b", args.b)] if r % 2 == 0 else [("b", args.b), ("a", args.a)]
        for tag, exe in order:
            print(f"[round {r + 1}] {tag}", flush=True)
            rec = run(exe, args.model, args.threads, args.max_new,
                      afl if tag == "a" else bfl)
            (sa if tag == "a" else sb).append(rec)

    ratio = [b["decode_tps"] / a["decode_tps"] for a, b in zip(sa, sb)]
    ratio_pf = [b["prefill_tps"] / a["prefill_tps"] for a, b in zip(sa, sb)]
    same_ids = (sa[-1]["out_ids"] == sb[-1]["out_ids"]) if sa[-1]["out_ids"] else None
    doc = {
        "schema": "ours.ab.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "a": os.path.abspath(args.a),
        "b": os.path.abspath(args.b),
        "model": os.path.abspath(args.model),
        "threads": args.threads,
        "max_new": args.max_new,
        "rounds": args.rounds,
        "a_decode_median": statistics.median(x["decode_tps"] for x in sa),
        "b_decode_median": statistics.median(x["decode_tps"] for x in sb),
        "paired_b_over_a_median": statistics.median(ratio),
        "paired_b_over_a_min": min(ratio),
        "paired_b_over_a_max": max(ratio),
        "a_prefill_median": statistics.median(x["prefill_tps"] for x in sa),
        "b_prefill_median": statistics.median(x["prefill_tps"] for x in sb),
        "paired_prefill_b_over_a_median": statistics.median(ratio_pf),
        "out_ids_identical": same_ids,
        "a_raw": [round(x["decode_tps"], 2) for x in sa],
        "b_raw": [round(x["decode_tps"], 2) for x in sb],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)

    print(f"\nA {os.path.basename(args.a)} decode median {doc['a_decode_median']:.1f} tok/s")
    print(f"B {os.path.basename(args.b)} decode median {doc['b_decode_median']:.1f} tok/s")
    print(f"paired B/A decode {doc['paired_b_over_a_median']:.3f} "
          f"[{doc['paired_b_over_a_min']:.3f}, {doc['paired_b_over_a_max']:.3f}]")
    print(f"paired B/A prefill {doc['paired_prefill_b_over_a_median']:.3f}")
    print(f"output ids identical: {same_ids}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
