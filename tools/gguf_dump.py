#!/usr/bin/env python3
"""gguf_dump.py: minimal GGUF metadata + tensor table dump (stdlib only).

Prints the header, every metadata kv and every tensor descriptor (name, dims,
type, bytes). Used to port a new architecture: the loader needs the exact split
of fused projections.
"""
from __future__ import annotations

import argparse
import struct
import sys

import envcfg

TYPES = {
    0: ("F32", 4), 1: ("F16", 2), 2: ("Q4_0", None), 3: ("Q4_1", None),
    6: ("Q5_0", None), 7: ("Q5_1", None), 8: ("Q8_0", None), 9: ("Q8_1", None),
    10: ("Q2_K", None), 11: ("Q3_K", None), 12: ("Q4_K", None), 13: ("Q5_K", None),
    14: ("Q6_K", None), 15: ("Q8_K", None), 24: ("I8", 1), 25: ("I16", 2),
    26: ("I32", 4), 27: ("I64", 8), 28: ("F64", 8),
}


class Reader:
    def __init__(self, f):
        self.f = f

    def bytes(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("short read")
        return b

    def u32(self):
        return struct.unpack("<I", self.bytes(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.bytes(8))[0]

    def i32(self):
        return struct.unpack("<i", self.bytes(4))[0]

    def i64(self):
        return struct.unpack("<q", self.bytes(8))[0]

    def f32(self):
        return struct.unpack("<f", self.bytes(4))[0]

    def f64(self):
        return struct.unpack("<d", self.bytes(8))[0]

    def string(self):
        n = self.u64()
        return self.bytes(n).decode("utf-8", "replace")

    def value(self, vtype):
        if vtype == 0: return struct.unpack("<B", self.bytes(1))[0]
        if vtype == 1: return struct.unpack("<b", self.bytes(1))[0]
        if vtype == 2: return struct.unpack("<H", self.bytes(2))[0]
        if vtype == 3: return struct.unpack("<h", self.bytes(2))[0]
        if vtype == 4: return self.u32()
        if vtype == 5: return self.i32()
        if vtype == 6: return self.f32()
        if vtype == 7: return bool(struct.unpack("<B", self.bytes(1))[0])
        if vtype == 8: return self.string()
        if vtype == 9:
            atype = self.u32()
            n = self.u64()
            return [self.value(atype) for _ in range(n)]
        if vtype == 10: return self.u64()
        if vtype == 11: return self.i64()
        if vtype == 12: return self.f64()
        raise ValueError(f"unknown kv type {vtype}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=envcfg.get("MODEL"), help="GGUF path (default: .env MODEL)")
    ap.add_argument("--filter", default="")
    ap.add_argument("--meta-only", action="store_true")
    args = ap.parse_args()
    if not args.model:
        ap.error("--model is required (set MODEL in .env)")
    args.model = envcfg.resolve(args.model)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    with open(args.model, "rb") as f:
        r = Reader(f)
        magic = r.bytes(4)
        if magic != b"GGUF":
            print("not a GGUF file", file=sys.stderr)
            return 2
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        print(f"GGUF version={version} tensors={n_tensors} kv={n_kv}")
        for _ in range(n_kv):
            key = r.string()
            vtype = r.u32()
            val = r.value(vtype)
            if isinstance(val, list) and len(val) > 6:
                val = f"[{len(val)} items] {val[:4]}..."
            print(f"META {key} = {val}")
        if args.meta_only:
            return 0
        print()
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            ttype = r.u32()
            r.u64()  # offset
            tn, _sz = TYPES.get(ttype, (f"type{ttype}", None))
            count = 1
            for d in dims:
                count *= d
            if args.filter and args.filter not in name:
                continue
            print(f"T {name:44s} {tn:6s} dims={dims} n={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
