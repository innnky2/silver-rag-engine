#!/usr/bin/env python3
"""ref_ids.py: reference greedy token ids from llama-server /completion.

Raw completion endpoint (no chat template), so the prompt is exactly the text.
Prints the generated token ids and decoded content, which our engine's OUT-IDS
must equal.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request

import envcfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=envcfg.get("LLAMA_SERVER"), help="llama-server path (default: .env LLAMA_SERVER)")
    ap.add_argument("--model", default=envcfg.get("MODEL"), help="GGUF path (default: .env MODEL)")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--probs", type=int, default=0, help="request n_probs top-k at each step")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--port", type=int, default=envcfg.get_int("LLAMA_PORT", 8123))
    args = ap.parse_args()
    if not args.server or not args.model:
        ap.error("--server and --model are required (set LLAMA_SERVER/MODEL in .env)")
    args.server, args.model = envcfg.resolve(args.server), envcfg.resolve(args.model)

    proc = subprocess.Popen(
        [args.server, "-m", args.model, "-t", str(args.threads), "-ngl", "0",
         "-c", "512", "--port", str(args.port), "--no-warmup"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        url = f"http://127.0.0.1:{args.port}"
        for _ in range(120):
            try:
                with urllib.request.urlopen(url + "/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.25)
        body = json.dumps({
            "prompt": args.prompt,
            "n_predict": args.n,
            "temperature": 0.0,
            "top_k": 1,
            "seed": 1,
            "cache_prompt": False,
            "return_tokens": True,
            "n_probs": args.probs,
            "stream": False,
        }).encode()
        req = urllib.request.Request(url + "/completion", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.load(r)
        ids = data.get("tokens", [])
        ids = [t["id"] if isinstance(t, dict) else t for t in ids]
        print("CONTENT", json.dumps(data.get("content", ""), ensure_ascii=False))
        print("IDS", " ".join(str(i) for i in ids))
        cps = data.get("completion_probabilities") or []
        if cps and args.probs > 0:
            first = cps[0]
            print("TOP", " ".join(
                f"{p['id']}:{p['logprob']:.4f}" for p in first.get("top_logprobs", [])[:args.probs]))
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
