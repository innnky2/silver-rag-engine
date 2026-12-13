#!/usr/bin/env python3
"""ref_nll.py: reference per-token logprobs from llama-server.

Posts raw token ids to /v1/completions with echo=true, so every prompt token's
logprob comes from the reference implementation: the same quantity --nll
computes, position by position, with no chunking ambiguity.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import urllib.request

import envcfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=envcfg.get("LLAMA_SERVER"), help="llama-server path (default: .env LLAMA_SERVER)")
    ap.add_argument("--model", default=envcfg.get("MODEL"), help="GGUF path (default: .env MODEL)")
    ap.add_argument("--ids", required=True, help="space separated token ids")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--port", type=int, default=envcfg.get_int("LLAMA_NLL_PORT", 8127))
    args = ap.parse_args()
    if not args.server or not args.model:
        ap.error("--server and --model are required (set LLAMA_SERVER/MODEL in .env)")
    args.server, args.model = envcfg.resolve(args.server), envcfg.resolve(args.model)
    ids = [int(x) for x in args.ids.replace(",", " ").split()]

    proc = subprocess.Popen(
        [args.server, "-m", args.model, "-t", str(args.threads), "-ngl", "0",
         "-c", "2048", "--port", str(args.port), "--no-warmup"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        base = f"http://127.0.0.1:{args.port}"
        for _ in range(160):
            try:
                with urllib.request.urlopen(base + "/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.25)
        body = json.dumps({
            "prompt": ids,
            "max_tokens": 1,
            "echo": True,
            "logprobs": 1,
            "temperature": 0.0,
        }).encode()
        req = urllib.request.Request(base + "/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.load(r)
        lp = data["choices"][0]["logprobs"]
        toks = lp["token_logprobs"]
        # The first token has no logprob (nothing predicts it). Compare over
        # the same positions our --nll scores: token i+1 given 0..i.
        vals = [v for v in toks[1:] if v is not None]
        mean = -sum(vals) / len(vals)
        print("TOKENS", len(ids), "SCORED", len(vals))
        print("NLL %.6f PPL %.4f" % (mean, math.exp(mean)))
        print("PER-TOKEN", " ".join("%.4f" % v for v in vals))
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
