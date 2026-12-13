# Third-Party Notices

## llama.cpp / ggml

Portions of this project are derived from llama.cpp and ggml
(https://github.com/ggml-org/llama.cpp), licensed under the MIT License.

Derived code, with the ggml file and function each part follows. The exact
reference is also stated in the comment above the ported code.

- `src/lut_gemm.cpp`: `k_hsum_f8`, `k_mulsum_i8` and `q4_q8_dot_ggml_raw`
  follow `ggml_vec_dot_q4_0_q8_0`
  (`ggml/src/ggml-cpu/arch/x86/quants.c`).
- `src/quant.cpp`: GGML block layouts and dequantization order
  (`dequantize_row_q4_0` and the K-quant variants in `ggml-quants.c`).
- `src/norm_rope.cpp`: `yarn_corr_dim` and `yarn_ramp` follow
  `ggml_rope_yarn_corr_dim` and `rope_yarn_ramp`.
- `src/gguf.cpp`, `src/model.cpp`, `src/tokenizer.cpp`: GGUF and tokenizer
  layout compatibility. These are reimplementations, not copied code.

These portions were modified and reimplemented for this engine. They remain
under the MIT License below.

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Models and data

Model weights (`.gguf`) are not distributed with this repository and are not
covered by the MIT License. Qwen models are published by their authors under
their own terms, TinyStories files come from `shibatch/stories-converted`
(MIT). Check the license of each model file before redistributing it.

## Benchmark tools

`llama.cpp` binaries used for comparison (`llama-bench`, `llama-server`) are
run as external tools and are not redistributed with this project. If they are
ever bundled in a release, include this notice and the llama.cpp MIT text
with that bundle.
