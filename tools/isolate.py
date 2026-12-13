#!/usr/bin/env python3
"""isolate.py: one-factor-at-a-time isolation for ours-engine.

Every configuration changes one factor from the reference:
  reference   : tiled-32 + ours integer-dot kernel + Q8 KV (no history)
  kernel      : --llama-kernel        (ggml port; same layout, same math)
  layout      : --no-tiled            (same kernel, raw GGML layout)
  kv_requant  : --kv-history          (same Q8 KV, exact requant history)
  kv_exact    : --kv-exact            (attention reads exact float K/V)
  spec        : --spec 4              (n-gram draft + verify)
  hlq         : --hlq                 (2-bit HLQ requant + LUT)

Protocol: one model, prompt, thread count and max_new; one warmup discarded,
then N measured runs; prefill and decode reported separately. Prompt ids must
match the reference, and output ids must match for math-equivalent configs
(hlq may differ by design). The model file is never modified and every run uses
the same binary.
"""
from __future__ import annotations

import argparse
import json
import os
import random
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

CONFIGS = {
    "reference": [],
    "kernel": ["--llama-kernel"],
    "layout": ["--no-tiled"],
    "kv_requant": ["--kv-history"],
    "kv_exact": ["--kv-exact"],
    "spec": ["--spec", "4"],
    "hlq": ["--hlq"],
}

EQUIVALENT = {"reference", "kernel", "layout", "kv_requant", "kv_exact", "spec"}

RE_PREFILL = re.compile(r"prefill=([0-9.]+)s \(([0-9.]+) tok/s\)")
RE_DECODE = re.compile(r"decode=([0-9.]+)s \(([0-9.]+) tok/s\)")
RE_PROMPT_IDS = re.compile(r"PROMPT-IDS((?: -?[0-9]+)+)")
RE_OUT_IDS = re.compile(r"OUT-IDS((?: -?[0-9]+)+)")


def run_once(exe: str, model: str, flags: list[str], max_new: int, threads: int) -> dict:
    cmd = [exe, "run", "--model", model, "--prompt", PROMPT, "--max-new", str(max_new),
           "--temp", "0", "--threads", str(threads), "--print-ids"] + flags
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    out = p.stdout
    m_pre = RE_PREFILL.search(out)
    m_dec = RE_DECODE.search(out)
    m_pid = RE_PROMPT_IDS.search(out)
    m_oid = RE_OUT_IDS.search(out)
    if not (m_pre and m_dec and m_pid and m_oid):
        raise RuntimeError(f"unparsable output:\n{out}")
    return {
        "prefill_s": float(m_pre.group(1)),
        "prefill_tps": float(m_pre.group(2)),
        "decode_s": float(m_dec.group(1)),
        "decode_tps": float(m_dec.group(2)),
        "prompt_ids": [int(x) for x in m_pid.group(1).split()],
        "out_ids": [int(x) for x in m_oid.group(1).split()],
        "wall_s": wall,
    }


def summarize(samples: list[dict]) -> dict:
    return {
        "prefill_tps_median": statistics.median(s["prefill_tps"] for s in samples),
        "decode_tps_median": statistics.median(s["decode_tps"] for s in samples),
        "decode_tps_min": min(s["decode_tps"] for s in samples),
        "decode_tps_max": max(s["decode_tps"] for s in samples),
        "prefill_tps_min": min(s["prefill_tps"] for s in samples),
        "prefill_tps_max": max(s["prefill_tps"] for s in samples),
        "runs": len(samples),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=envcfg.get("OURS", "build-gpp/ours.exe"))
    ap.add_argument("--model", default=envcfg.get("MODEL"), help="GGUF path (default: .env MODEL)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--cooldown-s", type=float, default=60.0,
                    help="idle seconds before the measured rounds (thermal settling)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default=os.path.join("results", "isolation.json"))
    args = ap.parse_args()
    if not args.model:
        ap.error("--model is required (set MODEL in .env)")
    args.exe, args.model = envcfg.resolve(args.exe), envcfg.resolve(args.model)

    if not os.path.isfile(args.exe):
        print(f"missing executable: {args.exe}", file=sys.stderr)
        return 2
    if not os.path.isfile(args.model):
        print(f"missing model: {args.model}", file=sys.stderr)
        return 2

    results = {}
    print(f"[warmup] one pass over {len(CONFIGS)} configs", flush=True)
    for name, flags in CONFIGS.items():
        run_once(args.exe, args.model, flags, args.max_new, args.threads)
    if args.cooldown_s > 0:
        print(f"[cooldown] {args.cooldown_s:.0f}s idle before measured rounds", flush=True)
        time.sleep(args.cooldown_s)

    # Round-robin with a fresh random order each round: every round runs every
    # config once, so thermal drift cancels in the paired ratio
    # (config / reference within the same round).
    samples = {name: [] for name in CONFIGS}
    names = list(CONFIGS)
    rng = random.Random(args.seed)
    for rep in range(args.runs):
        order = names[:]
        rng.shuffle(order)
        for name in order:
            print(f"[round {rep + 1}/{args.runs}] {name}", flush=True)
            samples[name].append(run_once(args.exe, args.model, CONFIGS[name],
                                          args.max_new, args.threads))
    for name, flags in CONFIGS.items():
        s = samples[name]
        ref_s = samples["reference"]
        paired_dec = [a["decode_tps"] / b["decode_tps"]
                      for a, b in zip(s, ref_s) if b["decode_tps"]]
        paired_pre = [a["prefill_tps"] / b["prefill_tps"]
                      for a, b in zip(s, ref_s) if b["prefill_tps"]]
        results[name] = {
            "flags": flags,
            "summary": summarize(s),
            "paired_decode_ratio_median": statistics.median(paired_dec),
            "paired_decode_ratio_min": min(paired_dec),
            "paired_decode_ratio_max": max(paired_dec),
            "paired_prefill_ratio_median": statistics.median(paired_pre),
            "prompt_ids": s[-1]["prompt_ids"],
            "out_ids": s[-1]["out_ids"],
            "raw": s,
        }

    ref = results["reference"]
    equivalence = {}
    for name in EQUIVALENT:
        r = results[name]
        equivalence[name] = {
            "prompt_ids_equal": r["prompt_ids"] == ref["prompt_ids"],
            "out_ids_equal": r["out_ids"] == ref["out_ids"],
        }
        if name != "reference" and not equivalence[name]["out_ids_equal"]:
            common = 0
            for a, b in zip(r["out_ids"], ref["out_ids"]):
                if a != b:
                    break
                common += 1
            equivalence[name]["first_divergence"] = common
    equivalence["hlq"] = {
        "prompt_ids_equal": results["hlq"]["prompt_ids"] == ref["prompt_ids"],
        "out_ids_equal": results["hlq"]["out_ids"] == ref["out_ids"],
        "note": "different arithmetic by design; reported separately",
    }

    base = ref["summary"]["decode_tps_median"]
    ref_raw = ref["raw"]
    drift = (ref_raw[-1]["decode_tps"] / ref_raw[0]["decode_tps"]) if ref_raw[0]["decode_tps"] else None
    table = []
    for name, r in results.items():
        s = r["summary"]
        table.append({
            "config": name,
            "prefill_tps": round(s["prefill_tps_median"], 2),
            "decode_tps": round(s["decode_tps_median"], 2),
            "decode_range": [round(s["decode_tps_min"], 2), round(s["decode_tps_max"], 2)],
            "paired_decode_ratio": round(r["paired_decode_ratio_median"], 3),
            "paired_decode_ratio_range": [round(r["paired_decode_ratio_min"], 3),
                                          round(r["paired_decode_ratio_max"], 3)],
            "decode_vs_reference": round(s["decode_tps_median"] / base, 3) if base else None,
            "out_ids_equal": equivalence[name]["out_ids_equal"],
        })

    doc = {
        "schema": "ours.isolation.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {
            "one_factor_at_a_time": True,
            "warmup_runs": 1,
            "measured_runs": args.runs,
            "threads": args.threads,
            "max_new": args.max_new,
            "temp": 0,
            "prompt": PROMPT,
            "prompt_and_decode_reported_separately": True,
        },
        "model": os.path.abspath(args.model),
        "exe": os.path.abspath(args.exe),
        "thermal_drift_reference_last_over_first": drift,
        "table": table,
        "equivalence": equivalence,
        "results": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(f"\nwrote {args.out}\n")
    print(f"{'config':12s} {'prefill t/s':>12s} {'decode t/s':>11s} "
          f"{'paired':>8s} {'range':>15s} {'ids':>4s}")
    for row in table:
        pr = row["paired_decode_ratio"]
        lo, hi = row["paired_decode_ratio_range"]
        print(f"{row['config']:12s} {row['prefill_tps']:12.2f} {row['decode_tps']:11.2f} "
              f"{pr:8.3f} {f'{lo:.3f}-{hi:.3f}':>15s} {str(row['out_ids_equal']):>4s}")
    bad = [k for k, v in equivalence.items() if not v["prompt_ids_equal"]]
    if bad:
        print(f"\nINVALID: prompt ids differ for {bad}", file=sys.stderr)
        return 1
    print("\nprompt token IDs identical across all configurations.")
    if drift is not None and not (0.8 <= drift <= 1.25):
        print(f"WARNING: reference thermal drift {drift:.3f} (last/first) is outside 0.80-1.25; "
              "treat absolute TPS as unstable and prefer paired ratios.", file=sys.stderr)
    for row in table:
        lo, hi = row["paired_decode_ratio_range"]
        if row["config"] != "reference" and lo <= 1.0 <= hi:
            print(f"NOTE: {row['config']} paired ratio {lo:.3f}-{hi:.3f} includes 1.0 "
                  "(not separable from reference at this sample size).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
