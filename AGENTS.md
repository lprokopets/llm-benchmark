# AGENTS.md

## Running Benchmarks

```bash
./bench                    # Interactive menu
./bench models             # List models
./bench prompts            # List prompts
./bench test -m 1,2 -p all    # Test specific models
./bench test -m 8,9,12 -p all  # Test new local models
python -m llmbench models  # Alternative via Python
```

Local models are loaded **one at a time** by the test runner — no need to start servers manually for benchmarking.
(Exception: models on the 90xx WSL2 ports are benchmarked against already-running servers — see note under Local Models.)

## Local Models

**Servers (for manual use):**
```bash
bash serve.sh start                # Start all
bash serve.sh start primary        # Qwen3.5-35B-A3B (port 11435, llama.cpp)
bash serve.sh start secondary      # Qwen3.5-27B TriAttention (port 8091, MLX)
bash serve.sh start ternary        # Ternary Bonsai 8B (port 8092, MLX)
bash serve.sh start supergemma     # SuperGemma4 26B (port 8093, mlx-vlm)
bash serve.sh start gemma4         # Gemma 4 26B A4B IT (port 11436, llama.cpp)
bash serve.sh start qwen3-tiny     # Qwen3 0.6B (port 11437, llama.cpp)
bash serve.sh start reap           # Gemma 4 19B REAP (port 8094, mlx-vlm)
bash serve.sh start qwopus         # Qwopus 3.5-27B-v3 (port 8095, MLX)
bash serve.sh start qwen36         # Qwen3.6-35B-A3B (port 8098, MLX)
bash serve.sh test                 # Connectivity test
bash serve.sh stop                 # Stop all
```

> **WSL2 rig note (2026-11):** the live config on this box is the 90xx-port set in `config.yaml`
> (qwen36-35b-ud-q3km-mtp on :9089 etc., llama.cpp turboquant builds). The `serve.sh` targets above
> are the Mac Studio set and are **not** wired into `PORT_TO_SERVE_TARGET` (which still maps the old
> 80xx ports) — models on 90xx ports are tested against already-running servers, no restart.

### Model Weights

Local models store weights under `models/`:
- `models/Qwen3.5-35B-A3B-Q4_K_M.gguf` — Primary (21 GB, GGUF, llama.cpp)
- `models/Qwen3.5-27B-Q4_K_M.gguf` — Secondary (GGUF, llama.cpp, also MLX)
- `models/Qwen3-0.6B-Q4_K_M.gguf` — Tiny baseline (378 MB, GGUF)
- `models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` — Gemma 4 26B (16 GB, GGUF)
- `models/ternary-bonsai-8b/` — Ternary (2 GB, MLX safetensors)
- `models/supergemma4-26b-mlx-4bit/` — SuperGemma (14.5 GB, MLX 4-bit)
- `models/supergemma4-26b-abliterated-multimodal/` — SuperGemma abliterated (15 GB)
- `models/gemma-4-19b-reap-mlx-4bit/` — REAP pruned (12.6 GB, MLX 4-bit)
- `models/qwopus35-27b-v3-mlx-4bit/` — Qwopus (16.5 GB, MLX 4-bit)
- `models/qwen36-35b-a3b-mlx-4bit/` — Qwen3.6 (19 GB, MLX 4-bit)
- `models/gemma-4-31b-paro/` — Gemma 4 PARO (18 GB, disabled — tokenizer issue)
- `models/qwen35-35b-a3b-paro/` — Qwen PARO (19.2 GB, disabled — load timeout)

### Prerequisites

- **llama.cpp**: `brew install llama.cpp` (90xx-port WSL2 models use the custom turboquant build at `~/llama-cpp-turboquant`)
- **Python venv**: `.venv/` with `mlx-lm>=0.31`, `mlx-vlm>=0.4`, `huggingface_hub`
- Cloud models need `.env` with API keys (copy from `.env.example`)

## Project Structure

- `llmbench/` - Python package (providers, tester, scorer)
- `config.yaml` - Model definitions (PARO models commented out)
- `serve.sh` - Master server manager (all 10 active models)
- `serve-primary.sh` - llama.cpp server (GGUF)
- `serve-secondary.py` - MLX + TriAttention server
- `serve-ternary.py` - MLX server (Ternary Bonsai)
- `serve-supergemma.py` - mlx-vlm server (SuperGemma4, REAP)
- `serve-qwopus.py` - MLX server (Qwopus, Qwen3.6)
- `triattention_mlx.py` - TriAttention KV compression module
- `models/` - Model weight files

## Test Prompts (21 total)

**Original (8):** `reasoning`, `strawberry`, `widgets`, `coding`, `haiku`, `bat_ball`, `truth_liar`, `sql_injection`

**Coding challenges (13):** `coding_parser`, `coding_concurrent`, `coding_refactor`, `coding_lru_cache`, `coding_min_heap`, `coding_async_debug`, `coding_producer_consumer`, `coding_api_design`, `coding_middleware`, `coding_regex`, `coding_template_engine`, `coding_binary_search`, `coding_merge_intervals`

## Latest Benchmark Results

Suite is now **810 pts**: 21 quality prompts (210) + 60 dataset prompts (AIME / GPQA Diamond / MMLU-Pro, 20 each, 10 pts per item, exec off).

### This rig (WSL2, 2× RTX 3060, llama.cpp turboquant + RustingStrata)

| Model | Score | tok/s | Wall | Date |
|-------|-------|-------|------|------|
| qwen36-35b-ud-q3km-mtp (:9089, PRODUCTION) | **727/810** — AIME 19/20, GPQA 15/20, MMLU-Pro 18/20, quality 208/210 | 103.5 | 32.6m | 2026-11-07 |
| qwen38-flash-next-iq2-xs-strata (:8080, RustingStrata 1.4.1, 2× 3060, official mtp-…-shared-Q8_0 head) | **722/810** — AIME 19/20, GPQA 18/20, MMLU-Pro 15/20 | 45.4 | 65.0m | 2026-11-27 |
| inkling2-mini-iq4nl-strata (:8081, RustingStrata 1.4.1, 2× 3060 + DSpark drafter, thinking ON — template has no off switch) | **658/810** — AIME 19/20, GPQA 12/20, MMLU-Pro 17/20 | 25.0 | 381.3m | 2026-11-27 |
| bonsai25-27b-ptq1-mtp-prism (:9127, PrismML llama.cpp b12232, GPU 1, 262K ctx, MTP n-max 3, q4_0 KV, thinking off) | **685/810** — AIME 18/20, GPQA 13/20, MMLU-Pro 17/20 | 75.2 | 61.4m | 2026-11-28 |
| qwen36-35b-strata (:9123, RustingStrata 1.4.1, GPU 0 ONLY, 131K ctx, mtp 4 cal, thinking off) | **747/810** — AIME 19/20, GPQA 17/20, MMLU-Pro 18/20 | 102.8 | 31.8m | 2026-11-28 |
| qwen36-35b-strata (:9123, RustingStrata 1.4.1, GPU 0, 131K ctx, thinking off — same unit/args as the 2026-11-28 747 row above, now in 2× 35B layout; agentbench same day: 8/10 @ 25.17 s/chal, thinking on, budget 768) | **745/810** — AIME 20/20, GPQA 17/20, MMLU-Pro 17/20, quality 205/210 | 98.1 | 33.4m | 2026-12-18 |
| minicpmv47-35b-ad-q4k-iq4xs | 525/810 — AIME 3/20, GPQA 11/20, MMLU-Pro 18/20 | 74.6 | 52.7m | 2026-10-24 |

### Historical (Mac Studio / cloud era, 210-pt suite — not directly comparable)

| Model | Score | tok/s | Type |
|-------|-------|-------|------|
| kimi-k2.5-or | 200/210 | 10.2 | Cloud (OpenRouter) |
| gemma-4-19b-reap | 209/210 | 55.7 | Local (MLX 4-bit, pruned) |
| qwen36-35b-a3b | 201/210 | 70.5 | Local (MLX 4-bit) |
| ternary-bonsai-8b | 192/210 | 94.5 | Local (MLX 1.58-bit) |
| supergemma4-26b | 207/210 | 52.4 | Local (MLX 4-bit) |
| qwen35-35b-a3b | 195/210 | 50.7 | Local (llama.cpp) |
| qwopus35-27b-v3 | 149/210 | varies | Local (MLX 4-bit) |
| gemma-4-26b-a4b-it | 188/210 | 41.4 | Local (llama.cpp) |
| glm-5.1 | 141/210 | 25.5 | Cloud (thinking, exhausts tokens) |
| glm-4.7-flash | 132/210 | 14.6 | Cloud (thinking, exhausts tokens) |

## Known Issues

- **GLM thinking models**: Use all `max_tokens` on reasoning, producing 0 visible output on complex prompts. Known limitation.
- **PARO models**: Disabled — Gemma 4 PARO outputs pad tokens (tokenizer incompatibility), Qwen PARO hangs on load.
- **Verbose models**: Qwen3.6, REAP hit `max_tokens: 16384` on simple prompts like `haiku`, wasting ~240s. (Not observed on the 2026-11-07 qwen36-35b-ud-q3km-mtp run — haiku was 21 tok / 0.4s.)
- **Inkling 2 Mini via Strata**: thinking cannot be disabled (template ignores `enable_thinking`, server `--think false` is a no-op) — hard MCQs run away to the full 16,384-token budget with empty `content` (score 0, ~13 min each at ~21 tok/s long-context decode). 2026-11-27 run: GPQA 12/20 with 8 zeros, mostly runaways; quality tests api_design/middleware/template_engine also runaway. Bench speed 55-65 tok/s drops to ~21 at 16K context. An aborted temp-0.7 + max-tokens-4096 rerun made it WORSE: legit coding answers need 8-11K tokens (lru_cache 10,624; refactor 9,593), so the 4K cap zeroed the whole coding block (78/210 quality pace vs 178/210 at 16K) — cap at ≥12K if capping runaways at all; temp 0.7 also flipped widgets 10→0 with no MCQ gain. 658/810 stands as the config-matched score.

## Adding Models

Edit `config.yaml`. Each entry needs: `name`, `provider`, `model_id` (cloud) or `port` (local), `type`.
Add the serve target name to `PORT_TO_SERVE_TARGET` in `llmbench/tester.py` and add `start_<name>()` to `serve.sh`.
