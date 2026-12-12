#pragma once
// models.h — default model selection for the CLI.
//
// Uncomment EXACTLY ONE line. `--model path.gguf` on the command line always
// overrides this default. `tools/fetch_models.py` downloads the files named
// here into models/ and prints the line to uncomment.

// TinyStories 15M (llama arch, tiny, fast smoke test):
#define OURS_DEFAULT_MODEL "models/stories15M.Q4_0.gguf"

// Qwen3.5 small family (Q4_K_M GGUF, needs ~1-5 GB RAM):
// #define OURS_DEFAULT_MODEL "models/Qwen3.5-0.8B-Q4_K_M.gguf"
// #define OURS_DEFAULT_MODEL "models/Qwen3.5-2B-Q4_K_M.gguf"
// #define OURS_DEFAULT_MODEL "models/Qwen3.5-4B-Q4_K_M.gguf"
