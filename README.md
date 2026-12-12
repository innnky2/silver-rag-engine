# OURS ENGINE - full decode on GGUF weights

Status: code path for `.gguf` files. RNG is used only for sampling (temp>0).
`ours kv` fills the cache from blk.0 attn_k/v weight rows.
`ours spec` encodes prompts with the GGUF BPE tokenizer (requires `--model`).
No numbers here are measured. Run on the defense machine before any claim.

## 1. Architecture thesis

llama.cpp Q4 loses not because its C++ is bad, but because every decode token
pays twice: (a) byte overhead, about 4.89 bits per weight read from DRAM, and
(b) dequantization overhead, nibble to FP plus FMA. Ours attacks both without
changing the model: integer-dot plus a single final scale, Q8 KV-cache with
separate K/V blocks, runtime `1/sqrt(D)` attention, tiled-32 with a pinned
persistent `ThreadPool`, n-gram draft with target-verify, and explicit roofline
attribution.

## 2. Scope (complete, real files)

| File | Role |
|---|---|
| `include/gguf.h`, `src/gguf.cpp` | GGUFv3 full-spec: all KV types, tokenizer arrays, all common quants (F32/F16, Q4_0 to Q8_1, Q2_K to Q8_K) + explicit IQ/BF16 sizes |
| `include/quant.h`, `src/quant.cpp` | GGML-exact dequant for F32/F16, Q4_0 to Q8_1, and Q2_K to Q8_K (split-halves/strided, aux-shuffle Q3_K), f32 to Q8 act quant, per-block-scales integer dot |
| `include/threadpool.h` | Pinned persistent pool, chunked parallel_for (1 job/worker) |
| `include/norm_rope.h`, `src/norm_rope.cpp` | RMSNorm, NeoX RoPE, llama-faithful YaRN NTK-by-parts (linear ramp + mscale), SiLU, softmax, f32 matvec |
| `include/tokenizer.h`, `src/tokenizer.cpp` | Longest-match BPE from `tokenizer.ggml.*`, byte-fallback, BOS/EOS |
| `include/sampler.h`, `src/sampler.cpp` | Greedy/temp/top-k/top-p/min-p |
| `include/model.h`, `src/model.cpp` | Full Llama decode: embed → attn GQA+YaRN+Q8-KV → SwiGLU → norm → lm_head → generate |
| `include/engine.h`, `src/engine.cpp` | Engine wrapper: info/GEMV-H1/H4 + real-text generate |
| `include/lut_gemm.h`, `src/lut_gemm.cpp` | H1 integer-dot + tiled GEMV (persistent pool, aligned arena) |
| `include/kv_q8.h`, `src/kv_q8.cpp` | H2 separate K/V, len-aware wire vs resident |
| `include/blocked_attn.h`, `src/blocked_attn.cpp` | Exact two-pass decode attention, runtime `1/sqrt(D)` |
| `include/ngram_spec.h`, `src/ngram_spec.cpp` | H3 draft + target-verify |
| `include/hlq_tmac.h`, `src/hlq_tmac.cpp` | HLQ CPU path (complement mirror; D.1 interleave; full per-group + AVX2/NEON; packed-file path; global-scale = upper-bound wrapper) |
| `tools/export_hlq_cpu.py` | Real bitplane packer (scales.json required; ngroups/plane_bytes manifest; read-back verify) |
| `src/main.cpp` | CLI `ours {info|gemm|kv|h4|spec|run|roofline}` |

## 3. Hypotheses H1-H5 (measured on the defense machine)

| H | Mechanism | Pass when | Fail when |
|---|---|---|---|
| H1 | `lut_gemm.*` INT4×INT8, `q4_q8_dot` | checksum OK vs ref on real GGUF rows | mismatch / gain <5% |
| H2 | `kv_q8.*` separate 256-block K/V + exact running min/max, len-aware `bytes_wire_total()` | ≤8K overhead <5% + small error | >5% at ≤8K → per-channel |
| H3 | `ngram_spec.*` order-4, K≤8, 20% dup-guard | speedup≥1.2 ∧ accept≥0.6 on real prompts | below → drop draft |
| H4 | `pack_q4_tiled_mat` + aligned arena + persistent pool (`q4_blockscales_gemv_tiled_pool`) | ≥+5% vs serial naive on real rows | <5% → bandwidth saturated |
| H5 | `run_roofline`: ceiling = BW/bytes | 40-60% healthy; Ours ≥90% of same-bytes llama | <30% = misconfigured |

## 4. Notes

1. `q4_0_to_prod` keeps per-block 32-element scales (never averaged);
   the fast Q4_0 path uses per-block scales, the generic path uses full dequant.
   `q4_blockscales_dot` and `matvec_weight_q8fast` use integer-dot
   (AVX2 `maddubs` when available, exact scalar fallback).
2. Q4_K_M / Q5_K_M / Q6_K / Q8_K are supported via full dequant + `ours run`
   (not rejected). IQ/BF16 need model conversion first (explicit error).
3. The `gemm/h4` act = a `token_embd` row slice (model vector, Q8).
4. `kv` reads `blk.0.attn_k/v` weight rows + reports
   `wire` vs `resident` (includes exact history) + maxabs/MSE.
   `spec` encodes prompts to BPE ids (requires `--model`; exits 2 without one).
5. Only claim "faster than llama.cpp" against a `-ngl 0` baseline on
   the same machine/threads/file (see §5).

## 5. Qwen3.5 decode: packed kernels (measured)

The plain Q4_0 body kernel was instruction bound: at 6 threads it moved
~12 GB/s while the Q8_0 head reached ~25 GB/s at the same MAC/s, because a
256-bit `maddubs` could only cover one row (32 MACs) at a time.

Fix, in `include/q4p.h`: Q4_0 and Q8_0 tensors are repacked at load into
8-row interleaved blocks. Same bytes, same nibbles, same f16 scales, so no
weight value changes.

- one 256-bit `maddubs` covers two rows (64 MACs) instead of one
- the 8 scales of a block are fetched with one 16-byte load and one `cvtph`
- nibbles stay unsigned; the +8 zero point is removed with an exact integer
  drift term, which drops two `sign` ops per register
- Q8_0 head rows keep 32-byte aligned loads and share the scale fetch
- `raw` is released once packed, so the resident footprint stays at 526 MB

Interleaved paired runs (`tools/compare_llama.py`, 6 threads, 48 new tokens,
16 rounds, same file and thread count):

| metric | value |
|---|---|
| paired decode ours/llama (median) | **1.057** |
| per-round ratios | 0.88 - 1.16 (13/16 rounds >= 1.00) |
| llama.cpp median | 36.8 tok/s |

Quality, same weights, A/B on the packed vs plain path over a 180-token corpus:

| path | NLL | PPL |
|---|---|---|
| packed (default) | 2.9523 | 19.15 |
| plain (`--no-q4p`) | 2.9550 | 19.20 |

Greedy token ids are identical over 129 generated steps. Stage profile before
and after (ms/token, 6 threads): `matvec` 22.5 -> 15.0, `head` 11.1 -> 9.7.

### Prefill (prompt ingestion)

Decode works one token at a time, so a prompt used to cost the same as a
generated token: 526 MB of weights read per prompt token. Two changes:

1. only the last prompt token runs the lm_head (258 MB of the 526 MB)
2. chunked forward over 64-token chunks: each weight block is multiplied by
   a tile of 8 activations per read (Q4P GEMM in `include/q4p.h`), while the
   recurrent parts (delta-net state, conv history, attention, KV writes) stay
   per token in order

Measured on a 521-token prompt, 6 threads:

| | before | after |
|---|---|---|
| prefill | 36.0 tok/s | 105.6 tok/s |
| vs llama.cpp pp512 (3 interleaved runs) | 0.15x | 0.29x |

Greedy token ids for that prompt are identical between the batched and the
per-token path (`--no-batch-prefill` restores the old path). Decode is
untouched: same build still measures a 1.05 paired median against llama.cpp.

Figures for both routes live in `benc_plot/` and are regenerated from the raw
JSONs by `tools/plot_qwen35.py`:

| file | content |
|---|---|
| `benc_plot/decode_qwen35.png` | paired decode ratio per optimisation stage (left) and absolute tok/s (right) |
| `benc_plot/prefill_qwen35.png` | prompt ingestion: 36 -> 55 -> 106 tok/s against llama.cpp pp512 |
| `benc_plot/data_used.json` | exact numbers behind both figures |

Prefill is not at parity yet. The remaining gap is the GEMM running ~2x off the
memory roofline plus per-token attention that llama.cpp does as a batched
kernel; both are separate pieces of work.

## 6. Usage
```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
./build/ours info --model model.gguf
./build/ours gemm --model model.gguf --threads 4
./build/ours kv   --model model.gguf --depths 2K,8K,16K,32K
./build/ours h4   --model model.gguf --threads 4
./build/ours spec --model model.gguf --prompts real_work.txt --K 8
./build/ours run  --model model.gguf --prompt "Hello world" --max-new 64 --temp 0 --threads 4
./build/ours run  --model Qwen3.5-0.8B-Q4_0.gguf --prompt "Hello" --max-new 64 --profile
./build/ours run  --model Qwen3.5-0.8B-Q4_0.gguf --prompt "Hello" --max-new 64 --no-q4p
./build/ours roofline --bw 38 --bytes 4900000000 --tg 3.6
```
