#!/usr/bin/env python3
"""Check that the shipped integer-dot path emits the same greedy ids as the plain
dot path, and store the evidence the report cites for H1.

Runs `ours run --print-ids` twice on the same prompt: once with the 8-row pack
(default) and once with --no-q4p, which falls back to the plain Q4_0 dot.
"""
import json
import re
import subprocess
import time

EXE = r"build-gpp\ours.exe"
MODEL = r"C:\Users\idepa\Downloads\magang\coba-llamacpp\models\Qwen3.5-0.8B-Q4_0.gguf"
PROMPT = ("Sebutkan tiga kota di Indonesia beserta provinsinya, lalu jelaskan "
          "satu alasan mengapa kota itu dipilih.")
MAX_NEW = 16

RE_OUT = re.compile(r"OUT-IDS((?: \d+)+)")


def run(flags):
    cmd = [EXE, "run", "--model", MODEL, "--prompt", PROMPT, "--max-new",
           str(MAX_NEW), "--temp", "0", "--threads", "6", "--print-ids"] + flags
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if p.returncode != 0:
        raise RuntimeError(p.stdout + p.stderr)
    m = RE_OUT.search(p.stdout)
    if not m:
        raise RuntimeError("no OUT-IDS in output:\n" + p.stdout)
    return [int(x) for x in m.group(1).split()]


a = run([])
b = run(["--no-q4p"])

# a third run guards against a one-off sampler difference
c = run([])

doc = {
    "model": "Qwen3.5-0.8B-Q4_0.gguf",
    "threads": 6,
    "max_new": MAX_NEW,
    "temp": 0,
    "prompt": PROMPT,
    "note": "ours run --print-ids, greedy. Default = 8-row Q4_0 pack + packed Q8_0 "
            "head; --no-q4p = plain Q4_0 dot on the same file. Equality of OUT-IDS "
            "is the evidence for H1 'tanpa mengubah token yang dihasilkan'.",
    "q4p_ids": a,
    "plain_ids": b,
    "q4p_repeat_ids": c,
    "ids_identical": a == b,
    "repeat_stable": a == c,
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
with open(r"results\qwen35_ids_check.json", "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2)

print("q4p   :", " ".join(map(str, a)))
print("plain :", " ".join(map(str, b)))
print("repeat:", " ".join(map(str, c)))
print("identical:", doc["ids_identical"], "| repeat stable:", doc["repeat_stable"])
print("wrote results/qwen35_ids_check.json")
