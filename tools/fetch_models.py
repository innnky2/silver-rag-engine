#!/usr/bin/env python3
"""fetch_models.py — download GGUF test models (stdlib only, resumable).

Usage:
  python tools/fetch_models.py --list
  python tools/fetch_models.py --model tiny
  python tools/fetch_models.py --model qwen2b --dry-run
  python tools/fetch_models.py --all --dest models

Notes:
  * TinyStories is the small smoke-test model (llama arch, Q4_0).
  * Qwen3.5 entries are Q4_K_M GGUFs. Their repository ids are placeholders:
    set them to the exact Hugging Face repo you use, or pass --repo/--file.
  * Downloads resume with HTTP Range and are verified by byte size when the
    manifest size is known. Nothing is written outside --dest (+ .part files).
  * No third-party packages are required.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

MANIFEST = {
    "tiny-q4_0": {
        "repo": "shibatch/stories-converted",
        "file": "stories15M.Q4_0.gguf",
        "size": 19077408,
        "dest": "stories15M.Q4_0.gguf",
        "role": "smoke test (llama arch, 15M params)",
    },
    "tiny-q8_0": {
        "repo": "shibatch/stories-converted",
        "file": "stories15M.Q8_0.gguf",
        "size": 26671392,
        "dest": "stories15M.Q8_0.gguf",
        "role": "Q8_0 comparator",
    },
    "qwen25_05": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "file": "qwen2.5-0.5b-instruct-q4_0.gguf",
        "size": 428730208,
        "dest": "qwen2.5-0.5b-instruct-q4_0.gguf",
        "role": "llama-arch Qwen, Q4_0 (409 MB)",
    },
    "qwen08": {
        "repo": "ggml-org/Qwen3.5-0.8B-GGUF",
        "file": "Qwen3.5-0.8B-Q4_0.gguf",
        "size": 563036064,
        "dest": "Qwen3.5-0.8B-Q4_0.gguf",
        "role": "primary (Q4_0, native llama.cpp kernel; 537 MB)",
    },
    "qwen2b": {
        "repo": "Qwen/Qwen3.5-2B-GGUF",
        "file": "Qwen3.5-2B-Q4_K_M.gguf",
        "size": None,
        "dest": "Qwen3.5-2B-Q4_K_M.gguf",
        "role": "primary (office PC)",
    },
    "qwen4b": {
        "repo": "Qwen/Qwen3.5-4B-GGUF",
        "file": "Qwen3.5-4B-Q4_K_M.gguf",
        "size": None,
        "dest": "Qwen3.5-4B-Q4_K_M.gguf",
        "role": "dev machine only",
    },
}
ALIASES = {"tiny": "tiny-q4_0", "tiny-q8": "tiny-q8_0"}


def url_for(repo: str, filename: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{filename}?download=true"


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} GB"


def head_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            v = r.headers.get("Content-Length")
            return int(v) if v and v.isdigit() else None
    except urllib.error.HTTPError as e:
        print(f"  HEAD {e.code}: {url}", file=sys.stderr)
        return None
    except Exception as e:  # noqa: BLE001 - network errors are reported, not raised
        print(f"  HEAD failed: {e}", file=sys.stderr)
        return None


def download(url: str, out: str, expect: int | None) -> bool:
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    part = out + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if expect is not None and have > expect:
        os.remove(part)
        have = 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab") as f:
            total = expect
            cl = r.headers.get("Content-Length")
            if total is None and cl and cl.isdigit():
                total = have + int(cl)
            done = have
            t0 = time.time()
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100.0 * done / total
                    sys.stdout.write(f"\r  {human(done)} / {human(total)} ({pct:5.1f}%)")
                else:
                    sys.stdout.write(f"\r  {human(done)}")
                sys.stdout.flush()
    except urllib.error.HTTPError as e:
        print(f"\n  download failed: HTTP {e.code} ({url})", file=sys.stderr)
        return False
    except Exception as e:  # noqa: BLE001
        print(f"\n  download failed: {e}", file=sys.stderr)
        return False
    print()
    final = os.path.getsize(part)
    if expect is not None and final != expect:
        print(f"  size mismatch: got {final}, expected {expect} (kept {part})", file=sys.stderr)
        return False
    os.replace(part, out)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Download GGUF test models.")
    ap.add_argument("--list", action="store_true", help="list manifest entries")
    ap.add_argument("--model", action="append", default=[], help="entry key or alias (repeatable)")
    ap.add_argument("--all", action="store_true", help="download every entry")
    ap.add_argument("--dest", default="models", help="destination directory (default: models)")
    ap.add_argument("--dry-run", action="store_true", help="print URLs, download nothing")
    ap.add_argument("--check", action="store_true", help="HEAD each URL and print sizes")
    ap.add_argument("--repo", default=None, help="override Hugging Face repo id")
    ap.add_argument("--file", default=None, help="override remote filename")
    ap.add_argument("--json", action="store_true", help="machine-readable listing")
    args = ap.parse_args()

    if args.list or not (args.model or args.all):
        rows = [{"key": k, **v} for k, v in MANIFEST.items()]
        if args.json:
            print(json.dumps(rows, indent=2))
            return 0
        for r in rows:
            size = human(r["size"]) if r["size"] else "unknown"
            print(f"{r['key']:10s} {r['repo']:38s} {r['file']:34s} {size:>10s}  {r['role']}")
        print("\nPick one: --model tiny | qwen08 | qwen2b | qwen4b")
        return 0

    keys = list(MANIFEST) if args.all else []
    for m in args.model:
        keys.append(ALIASES.get(m, m))
    bad = [k for k in keys if k not in MANIFEST]
    if bad:
        print(f"unknown model key(s): {', '.join(bad)}", file=sys.stderr)
        return 2

    failures = 0
    for key in keys:
        e = dict(MANIFEST[key])
        repo = args.repo or e["repo"]
        remote = args.file or e["file"]
        url = url_for(repo, remote)
        out = os.path.join(args.dest, e["dest"])
        print(f"[{key}] {repo}/{remote}")
        print(f"  -> {out}")
        if args.dry_run:
            print(f"  (dry-run) {url}")
            continue
        if args.check:
            got = head_size(url)
            print(f"  remote size: {human(got) if got else 'unknown'}")
            continue
        ok = download(url, out, e["size"])
        if not ok:
            failures += 1
            continue
        print(f"  OK {human(os.path.getsize(out))}")
    if not args.dry_run and not args.check:
        print("\nNext: uncomment the matching line in include/models.h,")
        print("      or pass --model directly on the command line.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
