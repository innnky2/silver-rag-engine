#!/usr/bin/env python3
"""Re-measure the prefill stages under the documented protocol.

Same model, same 521-token prompt, 6 threads, greedy, max-new 1 so the number
reported is the prompt ingestion rate and nothing else. The three stages are run
interleaved (chunked / per-token / chunked / ...) so a thermal drift hits both
paths equally, then llama.cpp pp512 is measured on the same file.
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
ROUNDS = 3

RE_PREFILL = re.compile(r"prefill=([0-9.]+)s \(([0-9.]+) tok/s\)")
RE_TOKENS = re.compile(r"prompt_tokens=(\d+)")


def ours(flags):
    cmd = [OURS, "run", "--model", MODEL, "--prompt", PROMPT, "--max-new", "1",
           "--temp", "0", "--threads", "6"] + flags
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if p.returncode != 0:
        raise RuntimeError(p.stdout + p.stderr)
    m = RE_PREFILL.search(p.stdout)
    n = RE_TOKENS.search(p.stdout)
    return {"tok_s": float(m.group(2)), "seconds": float(m.group(1)),
            "prompt_tokens": int(n.group(1))}


def llama_pp():
    cmd = [BENCH, "-m", MODEL, "-p", "512", "-n", "0", "-r", "1", "-t", "6",
           "-ngl", "0", "-o", "json"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if p.returncode != 0:
        raise RuntimeError(p.stdout + p.stderr)
    rows = json.loads(p.stdout[p.stdout.index("["):])
    return rows[0]["avg_ts"]


print("[cooldown] 20s", flush=True)
time.sleep(20)

chunked, pertok = [], []
for r in range(ROUNDS):
    order = [("chunked", []), ("per-token", ["--no-batch-prefill"])]
    if r % 2:
        order.reverse()
    for name, fl in order:
        res = ours(fl)
        (chunked if name == "chunked" else pertok).append(res)
        print("[round %d] %-9s %7.2f tok/s  (%.3fs, %d tokens)"
              % (r + 1, name, res["tok_s"], res["seconds"], res["prompt_tokens"]),
              flush=True)

pp = []
for i in range(3):
    v = llama_pp()
    pp.append(v)
    print("[llama %d] pp512 %7.2f tok/s" % (i + 1, v), flush=True)

ck = [x["tok_s"] for x in chunked]
pt = [x["tok_s"] for x in pertok]
med_c, med_p = st.median(ck), st.median(pt)
doc = {
    "model": "Qwen3.5-0.8B-Q4_0.gguf",
    "threads": 6,
    "prompt_tokens": chunked[0]["prompt_tokens"],
    "note": "Diukur ulang 12 Des 2026 dengan build-gpp/ours.exe (rebuild 17:39). "
            "max-new 1, greedy, prompt sama dengan results/prefill_prompt.txt. "
            "Chunked = default (blok 64 token), per-token = --no-batch-prefill. "
            "llama.cpp = llama-bench -p 512 -n 0 -t 6 -ngl 0.",
    "chunked_runs": ck,
    "pertoken_runs": pt,
    "llama_pp512_runs": pp,
    "chunked_median": med_c,
    "pertoken_median": med_p,
    "llama_pp512_median": st.median(pp),
    "chunked_vs_pertoken": med_c / med_p,
    "chunked_vs_llama": med_c / st.median(pp),
}
with open(r"results\qwen35_prefill_verify.json", "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2)

print()
print("chunked   median %6.2f tok/s  (%s)" % (med_c, ", ".join("%.1f" % x for x in ck)))
print("per-token median %6.2f tok/s  (%s)" % (med_p, ", ".join("%.1f" % x for x in pt)))
print("llama pp512 median %6.2f tok/s (%s)"
      % (st.median(pp), ", ".join("%.1f" % x for x in pp)))
print("chunked / per-token = %.2fx ; chunked / llama = %.3fx"
      % (med_c / med_p, med_c / st.median(pp)))
print("wrote results/qwen35_prefill_verify.json")
