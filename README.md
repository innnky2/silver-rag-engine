# OURS Engine

A CPU inference engine for GGUF weights. It runs full prefill and decode on
quantized models with no GPU and no change to the weights.

## Overview

Ours Engine reads a standard `.gguf` file and generates text on the CPU. The
decode loop is built around integer dot products. Weights are not turned into
floats for every token. The multiply runs on integers and one float scale is
applied per block.

The engine targets Llama style architectures and the Qwen3.5 hybrid stack. It
is a research engine. Every command reads a real GGUF file and there is no
synthetic tensor in any path. The random number generator is used only for
sampling when `--temp` is above zero.

## Support

| Architecture | Status |
|---|---|
| `llama` covers Llama 1 to 3 and Qwen2.5 and TinyStories style files | Full prefill and decode |
| `qwen35` mixes full attention layers with gated delta net layers | Full prefill and decode through `src/qwen35.cpp` |
| Any other architecture | `info` works and `run` refuses |

GGUF v3 metadata is read in full including every key value type and the
tokenizer arrays under `tokenizer.ggml.*`.

| Weight type | Handling |
|---|---|
| F32 and F16 | Exact dequant |
| Q4_0 to Q8_1 | Exact dequant plus a fast integer dot for Q4_0 |
| Q2_K to Q8_K | Full dequant with the GGML block layout |
| IQ types and BF16 | Rejected with an explicit error. Convert the file first |

Per block scales are never averaged. A block of 32 values keeps its own scale.

## Build

The tested path is the MinGW script. It compiles every translation unit and
writes `build-gpp/ours.exe`.

```sh
build-mingw.bat
```

The portable path is CMake. The library target still needs `src/lut2.cpp` and
`src/qwen35.cpp` added before the link step will succeed.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The x86 build enables AVX2 and FMA. Sources guard each SIMD path with
`__AVX2__` or `__ARM_NEON__` so ARM builds stay scalar and NEON only.

## Quick start

```sh
python tools/fetch_models.py --list
python tools/fetch_models.py --model tiny --dest models
build-gpp/ours.exe info --model models/stories15M.Q4_0.gguf
build-gpp/ours.exe run  --model models/stories15M.Q4_0.gguf \
    --prompt "Once upon a time" --max-new 64 --temp 0 --threads 6
```

`tools/fetch_models.py` downloads with HTTP range requests and checks the byte
size. It needs no third party package. Pick one default model in
`include/models.h` to drop the `--model` flag. A flag on the command line
always overrides that default.

## Commands

| Command | What it does |
|---|---|
| `info` | Prints the version and the architecture and the hyperparameters and the tensor type counts |
| `gemm` | Compares the integer dot against a float reference on real Q4_0 rows |
| `kv` | Quantizes the blk.0 attention weights into the Q8 cache at 2K 8K 16K and 32K depths and reports wire bytes and max error and MSE |
| `h4` | Runs the tiled-32 pooled kernel against the serial naive kernel |
| `pool` | Measures pool dispatch cost against plain arithmetic |
| `spec` | Encodes prompt lines and reports n-gram draft acceptance |
| `run` | Full prefill and decode with sampling |
| `roofline` | Compares measured throughput against the bandwidth ceiling |

## Flags that change the result rather than the speed

| Flag | Path | Effect |
|---|---|---|
| `--no-q4p` | qwen35 | Disables the packed 8-row kernel |
| `--no-batch-prefill` | qwen35 | Restores prompt ingestion one token at a time |
| `--spec K` | llama | Drafts K tokens with the n-gram table and verifies them |
| `--kv-exact` | llama | Uses exact attention arithmetic in the cache |
| `--head-q4` | both | Quantizes the output head to Q4 |
| `--lut2` | both | Selects the 2-bit lookup table path |
| `--hlq` | llama | Selects the HLQ CPU mirror path |
| `--max-new --temp --threads` | both | Token budget and sampling temperature and worker count |

## How the kernels work

**Integer dot.** A Q4_0 block holds 16 bytes of nibbles and one f16 scale. The
engine leaves the nibbles unsigned and accumulates two integer quantities per
block. The bias of the unsigned nibbles is removed once per block with an exact
integer term. That drops two sign operations per register and leaves one float
scale multiply per block.

**Packed 8-row blocks.** A 256 bit maddubs covers one row of 32 values, so the
plain Q4_0 kernel is instruction bound. `include/q4p.h` repacks the weights at
load into 8-row interleaved blocks. Bytes and nibbles and f16 scales stay the
same. One maddubs then covers two rows and one cvtph fetches the eight
scales of a block. The raw copy is released after packing so the resident
footprint stays at 526 MB.

**Q8 cache.** Keys and values live in separate 256 value blocks with an exact
running min and max. Decode attention reads the wire form and the resident form
separately so byte accounting stays honest.

**Prompt ingestion.** Only the last prompt token runs the lm_head which is 258 MB
of the 526 MB. The forward pass then runs in 64 token chunks and each weight
block is multiplied by a tile of 8 activations per read. The recurrent parts
stay per token in order.

**Draft and verify.** The n-gram table proposes up to 8 tokens from the local
history and the target model verifies every one of them. A duplicate guard
drops the draft when the prompt file repeats itself above 20 percent.

## Results

One machine. AMD Ryzen 5 7535HS with 6 cores and 12 threads and 7.2 GB of RAM.
Windows. 6 worker threads. The comparison build is llama.cpp b12674
win-cpu-x64 on the same file and the same thread count. Runs are interleaved
and paired inside one round with the order rotated.

### Qwen3.5-0.8B decode and prefill against llama.cpp

Left, paired decode over 16 rounds with a median ratio of 1.064. Right, prefill
of a 521 token prompt over 12 rounds, where the chunked path reaches 130.1
tok/s against 308.2 tok/s for llama.cpp pp512. Every number is read from
`results/qwen35_ship_t6.json` and `results/qwen35_prefill_pooled.json` by
`tools/plot_compare_4panel.py`.

![Paired Qwen3.5-0.8B decode and prefill against llama.cpp](benc_plot/compare_qwen_2panel.png)

Qwen3.5-0.8B Q4_0

| Metric | Decode | Prefill |
|---|---|---|
| Ours (median) | 39.39 tok/s | 130.1 tok/s |
| llama.cpp (median) | 37.00 tok/s | 308.2 tok/s |
| Paired ratio | 1.064 | 0.42 |
| Rounds at or above 1.00 | 15 of 16 | 0 of 12 |

Decode is parity. The 80 round aggregate gives 1.064 with a range of 0.945 to
1.203, so individual rounds land on both sides of 1.00. The engine is not
faster than llama.cpp on this box by a margin worth claiming.

Prefill is not at parity. The per token path starts at 51.8 tok/s and the
chunked path lifts it to 130.1 tok/s which is 2.5 times faster. Greedy output
ids are identical between the two paths and `--no-batch-prefill` restores the
old one.

### Packed kernels against plain kernels on the same weights over a 180 token corpus

| Path | NLL | PPL |
|---|---|---|
| Packed (default) | 2.9523 | 19.15 |
| Plain (`--no-q4p`) | 2.9550 | 19.20 |

Greedy ids are identical across 129 generated steps. At 6 threads the stage
profile drops matvec from 22.5 to 15.0 ms per token and head from 11.1 to
9.7.

### TinyStories 15M

Measured 2026-12-14 with the current build. 10 paired rounds per model with the
order alternated. Prompt of 25 tokens and 64 new tokens. Greedy.

| Model | Phase | Ours | llama.cpp | Ratio |
|---|---|---|---|---|
| stories15M Q4_0 | decode | 1,947.0 tok/s | 2,216.2 tok/s | 0.854 |
| stories15M Q4_0 | prefill | 1,828.5 tok/s | 16,497.3 tok/s | 0.115 |
| stories15M Q8_0 | decode | 1,380.7 tok/s | 1,710.7 tok/s | 0.888 |
| stories15M Q8_0 | prefill | 1,514.0 tok/s | 11,775.3 tok/s | 0.130 |

This 15M model is honest ground for the limits of the engine. Decode sits at
0.85 to 0.89 of native because pool dispatch and per layer overheads dominate
at that size. Prefill sits at 0.12 because the Llama path still ingests the
prompt one token at a time and the chunked prefill exists only on the Qwen3.5
path.

Per round spread is wide here. Q4_0 decode ranges from 0.707 to 0.939 and Q8_0
decode ranges from 0.555 to 1.131. Two Q8_0 rounds are above 1.00 yet the
median stays at 0.888. A 15M model cannot carry a speed claim.

## Reproduce

| Tool | What it does |
|---|---|
| `tools/fetch_models.py` | Downloads the test files and checks the size |
| `tools/compare_llama.py` | Interleaved decode and prefill A/B against llama.cpp |
| `tools/prefill_threeway.py` | Per token and chunked and llama.cpp in one round |
| `tools/isolate.py` | One factor at a time ablation over the path flags |
| `tools/sweep_threads.py` | Thread sweep with decode stages |
| `tools/ids_check.py` | Compares prompt ids and output ids between paths |
| `tools/ref_nll.py` | Reference NLL and PPL |
| `tools/plot_compare_4panel.py` | Regenerates the figure above |
| `tools/export_hlq_cpu.py` | Packs the HLQ bitplane files and verifies the read back |

The rule for any speed claim. Same machine. Same thread count. Same file. A
`-ngl 0` llama.cpp baseline. Interleaved rounds. If one of those is missing the
number does not go in this section.

```sh
python tools/compare_llama.py --exe build-gpp/ours.exe \
    --bench path/to/llama-bench.exe \
    --model models/stories15M.Q4_0.gguf \
    --threads 6 --max-new 64 --rounds 10 \
    --out results/tinystories_q4_0_compare.json
```

Paths and round counts can also live in `.env` at the repo root, copied from
`.env.example`. The scripts read them automatically, and a command line flag
still overrides the file.

## Layout

| Path | Contents |
|---|---|
| `include/` | Public headers. One module per concern |
| `src/` | Implementation. `main.cpp` holds the CLI |
| `tests/` | Per module test binaries |
| `tools/` | Bench harnesses and the model fetcher |
| `results/` | Raw JSON from every run |
| `benc_plot/` | Figures and the aggregate data behind them |
| `proofs/` | Lean proof of the Q4 bias identity |
| `build-gpp/` | MinGW build output. Ignored by git |

## Tests

`cmake -D OURS_BUILD_TESTS=ON` builds `test_gguf` and `test_quant` and
`test_norm_rope` and `test_kv_attn` and `test_token_sampler` and `test_hlq`
and `test_model`. Two more tests exist and are not wired into the loop yet,
`tests/test_lut2.cpp` and `tests/test_qwen35.cpp`.

The self checking path needs no harness. `ours gemm` and `ours h4` print
`CHECKSUM-OK` only when the integer dot matches a float reference on the same
real rows. `ours kv` prints max error and MSE against the source floats.

## Known issues

The CMake library target misses `src/lut2.cpp` and `src/qwen35.cpp`. Both are
in the repository and in `build-mingw.bat`. The CMake link fails until they are
added and the MinGW script is not affected.

Prefill is 0.42 of llama.cpp on Qwen3.5 and 0.12 on TinyStories. The open
pieces are the GEMM running about twice off the memory roofline and attention
that llama.cpp batches into one kernel.

`BENCHMARK.md` still carries the November numbers and its `bench_plot.png` is
built from them. Treat this section as the current state.

## License

MIT, see `LICENSE`. Copyright (c) 2026 innnky.

Portions of `src/lut_gemm.cpp`, `src/quant.cpp` and `src/norm_rope.cpp` are
derived from llama.cpp / ggml, Copyright (c) 2023-2026 The ggml authors, also
under the MIT License. The full notice and the derived code list are in
`THIRD_PARTY_NOTICES.md`.

Model weights are not distributed with this repository and keep their own
licenses. `llama.cpp` binaries used for comparison are run as external tools,
not bundled.
