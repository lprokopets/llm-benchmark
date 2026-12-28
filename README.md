# LLM Benchmark Suite

Quality + latency benchmarking for local and cloud LLMs on Apple Silicon.
MLX-only local models with speculative decoding (n-gram, DFlash, MTP, EAGLE3) and KV-cache quantization.

## Quick Start

```bash
cd ~/dev/llm-benchmark

# 1. Set up API keys (optional — only needed for cloud models)
cp .env.example .env
# Edit .env with your OpenRouter / Hugging Face keys

# 2. Run the CLI (local models are loaded/unloaded automatically)
./bench
```

Local MLX models download from HuggingFace on first serve. The main `.venv/` has
`mlx-lm`, `mlx-vlm` (0.5.0), and all model-serving dependencies. A separate
`~/dev/eagle-venv/` (mlx_vlm 0.6.3) is used for EAGLE3 and Gemma4Unified targets
that need the newer API.

## CLI Commands

```bash
# Interactive mode (menu-driven)
./bench

# List models and their status
./bench models

# List available test prompts (21 total)
./bench prompts

# Run tests — specific models and prompts
./bench test -m 1,3,5 -p reasoning,strawberry,coding

# Run all prompts on all available models
./bench test -m all -p all

# View last scorecard
./bench results
```

### Model Selection (`-m`)

Use numbers from the `models` command, comma-separated:
- `-m 1` — just model #1
- `-m 1,2` — models 1 and 2
- `-m all` — all models

### Prompt Selection (`-p`)

Use prompt names or `all`:
- `-p reasoning,strawberry,coding` — specific prompts
- `-p all` — all 21 prompts

**Original prompts (8):** `reasoning`, `strawberry`, `widgets`, `coding`, `haiku`, `bat_ball`, `truth_liar`, `sql_injection`

**Coding prompts (13):** `coding_parser`, `coding_concurrent`, `coding_refactor`, `coding_lru_cache`, `coding_min_heap`, `coding_async_debug`, `coding_producer_consumer`, `coding_api_design`, `coding_middleware`, `coding_regex`, `coding_template_engine`, `coding_binary_search`, `coding_merge_intervals`

## Server Management

Local models are loaded **one at a time** by the test runner (managed servers).
For manual use:

```bash
bash serve.sh start nex-n2-mini    # nex n-gram + 8-bit KV-quant
bash serve.sh start gemma4-31b-eagle3   # Gemma 31B + EAGLE3 speculator
bash serve.sh start gemma4-12b-mtp      # Gemma 12B Unified + assistant MTP draft
bash serve.sh start gemma4-26b-kvquant  # Gemma 26B + TurboQuant KV-quant
bash serve.sh start dflash              # Qwen 35B-A3B + DFlash
bash serve.sh start mtplx               # Qwen 27B + native MTP (needs API key)
bash serve.sh status                    # Show running servers
bash serve.sh stop                      # Stop all
```

### Model Catalog (23 local MLX models)

| Target | Model | Port | Speculator | KV-quant | Notes |
|--------|-------|------|------------|----------|-------|
| `nex-n2-mini` | Nex-N2-mini OptiQ 4-bit | 8118 | n-gram | 8-bit | Hybrid KV+linear-attn; **top quality (207/210)** |
| `gemma4-31b-eagle3` | Gemma 4 31B QAT 4-bit | 8124 | EAGLE3 | — (QAT skip) | via mlx_vlm 0.6.3 (eagle-venv) |
| `diffusion-gemma` | DiffusionGemma-26B-A4B 6-bit | 8128 | diffusion (not spec) | — | masked block-diffusion; 205/210 but high wall-clock variance |
| `gemma4-12b-mtp` | Gemma 4 12B Unified 4-bit | 8126 | MTP (assistant) | TurboQuant 3.5 | via mlx_vlm 0.6.3 (eagle-venv) |
| `gemma4-26b-kvquant` | Gemma 4 26B A4B 4-bit | 8125 | — | TurboQuant 3.5 | via mlx_vlm |
| `gemma4-26b-qat` | Gemma 4 26B A4B QAT 4-bit | 8117 | — | — (QAT skip) | |
| `gemma4-26b` | Gemma 4 26B A4B TurboQuant 4-bit | 8113 | — | — | |
| `gemma4-26b-mtp` | Gemma 4 26B + native MTP | 8116 | MTP | — | |
| `qwen36-35b-dflash` | Qwen 3.6 35B-A3B TurboQuant | 8099 | DFlash | — | **fastest tok/s (~69)** |
| `qwen36-35b-mlx` | Qwen 3.6 35B-A3B TurboQuant | 8110 | — | — | |
| `qwen36-35b-vlm` | (same, VLM slot) | 8109 | — | — | mirrors qwen36-35b-mlx |
| `qwen36-27b-dflash` | Qwen 3.6 27B 4-bit | 8101 | DFlash | — | |
| `qwen36-27b-mtplx` | Qwen 3.6 27B MTPLX | 8000 | MTP | — | needs API key; `--reasoning off` |
| `qwen36-27b-text` | Qwen 3.6 27B 4-bit | 8104 | — | — | mlx_lm.server |
| `qwen36-27b-mxfp4` | Qwen 3.6 27B MXFP4 | 8106 | — | — | |
| `qwen36-27b-optiq` | Qwen 3.6 27B OptiQ 4-bit | 8107 | — | — | |
| `qwen36-27b-paro` | Qwen 3.6 27B PARO INT4 | 8114 | — | — | paroquant runtime |
| `qwen36-27b-ud-mlx` | Qwen 3.6 27B UD-MLX 4-bit | 8115 | — | — | mlx_vlm.server |
| `qwen3-4b` | Qwen3 4B MLX 4-bit | 8108 | — | — | baseline |
| `coder` | Qwen3-Coder-Next 27B MLX 4-bit | 8112 | — | — | |
| `ternary` | Ternary Bonsai 8B (1.58-bit) | 8092 | — | — | |

### Speculative Decoding Methods

| Method | Runner | Models | How it works |
|--------|--------|--------|--------------|
| **n-gram** | `serve-ngram-35b.py` | nex | Greedy n-gram draft + verify; deep-copy cache rollback for hybrid KV+linear-attn |
| **DFlash** | `dflash_mlx.serve` | qwen-35b, qwen-27b | Block-diffusion draft (z-lab drafters) |
| **MTP** | MTPLX / mlx_vlm | qwen-27b, gemma-12b | Native multi-token prediction (model's own assistant head) |
| **EAGLE3** | mlx_vlm 0.6.3 | gemma-31b | Trained EAGLE-3 speculator (RedHatAI) |

### KV-Cache Quantization

| Target | Method | Bits | Applies? |
|--------|--------|------|----------|
| nex-n2-mini | `QuantizedKVCache` (mlx_lm) | 8 | ✅ on the 10 KV layers (30 linear-attn layers use O(1) state) |
| gemma4-26b-kvquant | TurboQuant (mlx_vlm) | 3.5 | ✅ |
| gemma4-12b-mtp | TurboQuant (mlx_vlm 0.6.3) | 3.5 | ✅ |
| QAT checkpoints | — | — | ❌ mlx skips KV-quant for quantization-aware models |

## Cloud Providers

Cloud models are accessed via OpenRouter (OpenAI-compatible API).

### Available Cloud Models

| Model | Provider | Notes |
|-------|----------|-------|
| DeepSeek V3.2 | OpenRouter | Cheap, strong coding |
| Claude Sonnet 4.6 | OpenRouter | Top-tier coding/agents |
| GPT-5.4 | OpenRouter | Frontier |
| Qwen3 Coder Plus | OpenRouter | 1M context, autonomous coding |
| GLM-5.1 (Z.AI) | OpenRouter | Thinking model |
| GLM-4.7 Flash (Z.AI) | OpenRouter | Fast/cheap, thinking model |
| Kimi K2.5 | OpenRouter | Multimodal, visual coding |

## Latest Benchmark Results

Primary metrics are **quality and total wall-clock time**. The 21-prompt quick bench and 81-prompt full battery (810 points) are reported separately; tok/s is secondary and can mislead for diffusion.

**Newest full-suite pass:** OXIL Mistral 5 Nano 95B Q2.5-FITQ on OXIL v0.2.10 (2026-12-24; thinking off/on; section below). The broad multi-model comparison remains the [2026-11-29 pass](#full-suite--2026-11-29-81-prompts-810-points). Earlier 21-prompt MLX results follow for reference.

| Model | Score | Wall clock | tok/s | Type |
|-------|-------|------------|-------|------|
| nex-n2-mini-optiq (no KV) | **209**/210 | ~6.4 min | 52.5 | Local (MLX OptiQ 4-bit + n-gram) |
| gemma4-26b-qat | 208/210 | ~5.2 min | 59.9 | Local (MLX QAT 4-bit) |
| qwen36-35b-dflash | 208/210 | ~4.5 min | 69.0 | Local (TurboQuant + DFlash) |
| nex-n2-mini-optiq (8-bit KV) | 207/210 | ~6.4 min | 51.5 | Local (MLX OptiQ 4-bit + n-gram + 8-bit KV) |
| qwen36-27b-mtplx | 206/210 | ~13.5 min | 23.2 | Local (MTPLX native-MTP, --reasoning off) |
| diffusion-gemma-26b | 205/210 | **18.1 min** | 22.6 | Local (DiffusionGemma 6-bit, masked block-diffusion) |
| gemma4-31b-eagle3 | 204/210 | ~20 min | 15.4 | Local (MLX QAT 4-bit + EAGLE3) |
| qwen36-27b-dflash | 202/210 | ~16 min | 19.6 | Local (MLX 4-bit + DFlash) |

### Full suite — 2026-12-28 Gemma 4 26B-A4B IT QAT Q4_0 GGUF, text-only, thinking off (M4 Mac mini 24 GB)

`google/gemma-4-26B-A4B-it-qat-q4_0-gguf` — 14.44 GB model only (**no mmproj**),
served by **llama.cpp 1.2.0 build 13368** (`llama-server -ngl 999 -fa on -c 32768
--cache-type-k q8_0 --cache-type-v q8_0 --jinja -rea off`), 14.3 GB RSS, 32K ctx.

| Model | Score | Wall clock | tok/s | Type |
|-------|-------|------------|-------|------|
| gemma-4-26b-qat-q4_0-llamacpp | **628/810** | 79.7 min | 32.7* | Local (llama.cpp, Q4_0 text-only, 14.3 GB resident) |

Dataset accuracy: AIME 16/20 (80%), GPQA-Diamond 10/20 (50%), MMLU-Pro 16/20 (80%).

Fastest wall clock of any local model here (79.7 min) and 32.7 tok/s — but the
lowest score of the Qwen4 engines except dotori. GPQA 50% is the weak spot.
Thinking was **off** (`-rea off`); with thinking on it thinks in
`reasoning_content` at ~1k tokens per trivial prompt and the suite did not
finish inside 4 h (50/81 prompts, all 10/10 at the time).

### Full suite — 2026-12-28 Qwen4-35B-A3B on botdevhq MLX-24GB pack (M4 Mac mini 24 GB)

`botdevhq/Qwen4-35B-A3B-MLX-24GB` (25.9 GiB, 13.9 GiB loaded, 12.0 GiB PLE table
disk-mapped) served by **mlx-serve v26.12.4-botdev.12** via `botdev-local` 0.2.7,
32K ctx, MTP on, `--no-ple-gpu`, max-concurrent 1.

| Model | Score | Wall clock | tok/s | Type |
|-------|-------|------------|-------|------|
| qwen4-35b-a3b-botdevhq | **725/810** | 146.1 min | 16.1* | Local (mlx-serve, 25.9 GiB pack, 13.9 GiB resident) |

Dataset accuracy: AIME 20/20 (100%), GPQA-Diamond 15/20 (75%), MMLU-Pro 18/20 (90%).

Best Qwen4-35B-A3B score so far — 725/810, eight points clear of Sushi
(717/810) — at 13.9 GiB resident instead of 17.8. Cold probe: 33.3 tok/s on a
250-token code completion (Sushi 54.0, Splash 26.1, dotori 18.0).

### Full suite — 2026-12-27 Qwen4-35B-A3B on dotori (M4 Mac mini 24 GB)

`sciencemj/Qwen4-35B-A3B-4bit-dotori-16GB-Mac` (32.7 GB pack, experts on SSD,
~7 GB resident) on **dotori** (`uvx dotori serve`, MLX), 32K ctx, turbo mode on.

| Model | Score | Wall clock | tok/s | Type |
|-------|-------|------------|-------|------|
| qwen4-35b-a3b-dotori | **584/810** | 252.4 min | 10.1* | Local (dotori, 32.7 GB pack, ~7 GB resident) |

Dataset accuracy: AIME 13/20 (65%), GPQA-Diamond 12/20 (60%), MMLU-Pro 17/20 (85%).

Weakest of the three Qwen4 engines on quality and the slowest overall (4.2 h):
**584/810** against Sushi's 717 and Splash's 697. AIME and GPQA are the drag —
7 AIME and 8 GPQA zeros, consistent with truncation at the output cap rather
than wrong answers, plus four coding zeros (`coding_concurrent`,
`coding_middleware`, `coding_regex`, `coding_template_engine`).

Harness note: dotori serves no `/health` endpoint, which exposed a bug in
`check_health()` — it returned False on a non-200 `/health` without falling back
to `/v1/models`, so the model was skipped as "server not responding". Fixed to
fall through unless `/health` is 200.

### Full suite — 2026-12-27 Qwen4-35B-A3B on Sushi 1.11.2 (M4 Mac mini 24 GB)

`beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw` (STQ 3 bits/weight) on **Sushi 1.11.2**,
Zig/native-Metal engine, MTP on, 8-bit KV, 32K ctx, thinking on.
Serve flags in the 2026-12-27 agentbench note in the other repo.

| Model | Score | Wall clock | tok/s | Type |
|-------|-------|------------|-------|------|
| qwen4-35b-a3b-sushi | **717/810** | 121.9 min | 21.1* | Local (Sushi, 53 GB pack, 17.8 GB resident, MTP) |

Dataset accuracy: **AIME 20/20 (100%)**, **GPQA-Diamond 16/20 (80%)**, MMLU-Pro 17/20 (85%).

**Highest full-suite score recorded on this box** and 65 min faster than Splash
on the same model family (697/810 @ 187.3 min). GPQA 16/20 is the best GPQA
result here, ahead of Neutrino-2's 13/20 at a 30,000-token budget.

Only quality softness: `reasoning` 8, `coding_async_debug` 0, `coding_regex` 0,
`coding_producer_consumer` 9, and three MMLU-Pro misses.

Probe speeds on the same server: 54 tok/s on a 250-token code completion,
39.6 tok/s short arithmetic, `37*24−89` = 799.

### Full suite — 2026-12-27 Qwen4-35B-A3B on Splash 1.9.2 (M4 Mac mini 24 GB)

`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` (35B-A3B MoE) on **Splash 1.9.2**,
DFlash2 draft active, 1M context, vision on, thinking on (model default), no
thinking-token budget. Server flags and model id in the 2026-12-27 agentbench
note in the other repo; `splash serve --model-dir ~/models/qwen4-splash/UD-Q4_K_M`.

| Model | Score | Wall clock | tok/s | Type |
|-------|-------|------------|-------|------|
| qwen4-35b-a3b-splash | **697/810** | 187.3 min | 14.1* | Local (Splash, 36 GB GGUF, DFlash2) |

Dataset accuracy: **AIME 20/20 (100%)**, GPQA-Diamond 14/20 (70%), MMLU-Pro 17/20 (85%).

**Best full-suite score recorded on this box** — +52 over Neutrino-2 (645/810)
and +50 over the upstream Strata Compact run (647/810 on a P104-100).

Why the wall clock is long while the engine is not slow: the 14.1 figure is
answer tokens over wall clock (see the `*` note below). Across the 81 prompts
Splash produced **71,486 answer tokens + 297,497 thinking tokens** in 11,238 s,
i.e. **32.8 tok/s of real decode** — but 3,673 thinking tokens per prompt on
average, 2.2x Neutrino's 1,619, with 8 prompts pinned at the 16,384 output cap.
Neutrino-2 at 40.4 tok/s of real decode and far less thinking finishes the same
suite in 68.8 min. `splash serve --thinking-token-budget N` exists and would cut
this materially; this run deliberately left it uncapped to match the default
protocol.

Misses: `coding_regex` 0, `coding_parser` 1, and three MMLU-Pro zeroes — all
16,384-token thinking loops, not wrong answers.

### Full suite — 2026-12-27 DeepSeek-V4-Pro-Qwen3.5-9B heretic oQ4h-mtp (oMLX, M4 24 GB)

`mlx-community/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-oQ4h-mtp` — Qwen3.5-9B
base, abliterated ("heretic") tune, oQ mixed precision at **5.405 bits/weight**,
6.52 GB on disk including a vision tower (0.456B) and an MTP head (0.243B).
oMLX on MLX 0.33.0, M4 Mac mini 24 GB, thinking on (model default), temp 0.3.

| Model | Score | Wall clock | tok/s | Type |
|-------|-------|------------|-------|------|
| deepseek-v4pro-qwen35-9b-heretic | **541/810** | 181.6 min | 5.2 | Local (oMLX, 6.1 GB, MTP) |

Dataset accuracy: AIME **14/20 (70%)**, MMLU-Pro 16/20 (80%), **GPQA-Diamond 7/20 (35%)**.

The 21-prompt quality subset is **207/210** — but the tail is ugly and it is all
one failure mode: `truth_liar` 1, `coding_parser` 1, `coding_refactor` 2,
`coding_template_engine` 0. Each of those ran into a **16,384-token thinking
cap** (`gpqa_149`, `gpqa_145`, `truth_liar` all show `0 tok (+16384 thinking)`
after 295–320 s), so the visible answer never arrived. It is not a wrong-answer
model so much as a model that loses the plot and never stops.

GPQA 35% is the worst of anything measured on this box — half of Neutrino-2's
65% at a comparable thinking budget.

### Full suite — 2026-12-26 Neutrino-2 (Fermion Research, 4.8 GB, fermion-research runtime)

26.4B looped reasoning model compressed 10.87×, served by `fermion serve neutrino-2`
on the M4 Mac mini: 4.79 GB weights, **5.47 GB resident** + 303 MB Fermion-KV at
32K context, speculative head active. Default `effort medium` = 4,096 thinking tokens.

| Model | Score | Wall clock | tok/s | Type |
|-------|-------|------------|-------|------|
| neutrino-2-fermion | 645/810 | 68.8 min | 10.1* | Local (Fermion runtime, 4.8 GB, spec head) |

\* The tok/s column divides **visible** completion tokens by wall clock, so on a
reasoning model it understates decode badly — thinking tokens are excluded from
the numerator but not from the wall clock. Measured directly on the same server,
Neutrino-2 decodes at **48–53 tok/s thinking off** and **~39 tok/s thinking on**
(structured JSON 48.4, prose 52.7). Read this column as tokens of *answer* per
second, not model throughput.

Dataset accuracy: **AIME 18/20 (90%)**, MMLU-Pro 16/20 (80%), **GPQA-Diamond 10/20 (50%)**.

On the 21-prompt quick subset it scores **205/210** — against 166/210 for
Nemotron-Cascade-3-30B-A3B oQ2.7e run the same day. Every quick prompt scores 9–10
except `reasoning` 9, `coding` 9 and `coding_async_debug` 7.

GPQA is the weak spot, and raising the thinking budget moves it in small steps:

| thinking budget | GPQA Diamond | note |
|---|---|---|
| 4,096 (default medium) | 10/20 (50%) | 4 failures stopped at the 4,096 cap |
| 12,288 (`--effort high`) | 12/20 (60%) | 1 failure hit the cap |
| 30,000 (card's B=30,000 protocol) | **13/20 (65%)** | 2 items solved, 1 regressed |

At 30,000 the failures are no longer budget-limited — several ran 5,900–14,500
thinking tokens and still answered wrong (`gpqa_032` burned 29,998 and missed).
`gpqa_145` solved at 12K and failed at 30K, so the curve is not monotonic
(temperature 0.3). The card reports 78.8% on the full 396-item set; on our 20
sampled items the gap is 3–4 items, i.e. real but only coarsely measured.

### 21-prompt quick bench — 2026-12-26 Nemotron-Cascade-3-30B-A3B oQ2.7e (oMLX, M4 Mac mini 24 GB)

Hybrid `nemotron_h` (Mamba-2 + MoE + attention), 128 experts / 6 active, 12.61 GB resident, 52 layers with only 6 attention layers. Served by oMLX 0.8.9 on the tailnet; thinking is **on by default** for this chat template.

| Model | Score | Wall clock | tok/s | Type |
|-------|-------|------------|-------|------|
| nemotron-cascade-30b-oq2.7e | 166/210 | 71.0 min | 8.6 | Local (oMLX, 2-bit oQ2.7e, thinking on) |

The score is not a comprehension failure — fifteen of 21 prompts scored 9–10. Four prompts (**haiku, coding_parser, coding_template_engine, coding_merge_intervals**) burned the entire 16,384-token thinking budget and returned 0–1 visible tokens after ~500 s each, and `coding_async_debug` scored 5. Everything that terminated cleanly scored 9–10, including all of reasoning, strawberry, widgets, coding, bat_ball, truth_liar, sql_injection and seven of nine coding prompts. Same failure class as the GLM thinking models below: token-exhaustion, not capability.

### Core 8-prompt set — 2026-11-28 (warm-up + SM clock pinned at 1380 MHz)

Core prompts (reasoning, strawberry, widgets, coding, haiku, bat_ball, truth_liar, sql_injection), `thinking: false`, quality /80. Each model received a 3 × 256-token warm-up, with the V100 SM clock pinned at 1380 MHz (`nvidia-smi -lgc 1380`); unpinned it can sit at ~1042 MHz and read 25–35% slow. Hardware only — endpoints omitted.

| Model | Hardware | Think | Score | Wall | tok/s |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B (ninfer) | V100 32GB | off | 80/80 | 25 s | 114.6 |
| Inkling 2 Mini (Lapilli) | V100 32GB | always on | 78/80 | 44 s | 105.9 |
| Qwen3.6-35B-A3B oQ4e MTP d2 | M1 Ultra 64GB | off | 80/80 | 34 s | 98.5 |
| Qwen3.6-35B-A3B | RTX 3060 12GB | off | 79/80 | 36 s | 92.6 |
| Ternary-Bonsai-2.5-27B | RTX 3060 12GB | off (disabled) | 79/80 | 39 s | 74.3 |
| Qwen3.8-27B (ninfer) | V100 32GB | off | 80/80 | 46 s | 71.4 |
| Qwen3.8-27B (Lapilli) | V100 32GB | off | 80/80 | 49 s | 71.2 |
| Inkling 2 Mini (ninfer) | V100 32GB | always on | 79/80 | 2.0 min | 18.5 |

`off` = `enable_thinking: false` plus `chat_template_kwargs`; Bonsai reasons by default and is disabled per request. Inkling has no thinking switch, so its wall/tok/s include reasoning tokens.

**Variance warning:** even at a fixed 1380 MHz the same 27B measured 82.1 and 71.4 tok/s in different passes; acceptance moves with prompt shape (prose 31–43%, code 78–86%). Single-run tok/s is ±15% — use medians of ≥3 runs before ranking close models. Inkling always reasons, so its rate is a reasoning floor, not a clean decode rate.

### Full suite — 2026-11-29 (81 prompts, 810 points)

All 81 prompts (21 core + 60 dataset), `thinking: false` except Inkling (always on), V100 power capped at 190 W to hold HBM ≤ 80 °C (better cooling pending). Whole pass took 6.3 h.

| Model | Hardware | Think | Score | Wall | tok/s |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B oQ4e MTP d2 | M1 Ultra 64GB | off | **739/810** | 30.8 min | 106.2 |
| Qwen3.6-35B-A3B | RTX 3060 12GB | off | 727/810 | 34.9 min | 102.1 |
| Qwen3.8-27B (Lapilli) | V100 32GB | off | 710/810 | 37.0 min | 98.7 |
| Inkling 2 Mini (Lapilli) | V100 32GB | always on | 707/810 | 33.3 min | 125.8 |
| Qwen3.6-35B-A3B (ninfer) | V100 32GB | off | 706/810 | 25.3 min | 134.6 |
| Qwen3.8-27B (ninfer) | V100 32GB | off | 705/810 | 38.7 min | 87.8 |
| Ternary-Bonsai-2.5-27B | RTX 3060 12GB | off (disabled) | 687/810 | 51.7 min | 83.9 |
| Qwen3.8-Flash-Next Q2_0 (Strata) | V100 32GB | off | 667/810 | 40.5 min | 80.1 |
| Inkling 2 Mini (ninfer) | V100 32GB | always on | 662/810 | 127.2 min | 8.9 |

tok/s here is the run average including prefill and short prompts, so it isn't comparable with decode-only figures. Inkling-ninfer's 127 min on only 37 K output tokens is reasoning volume, not decode speed.

### Full suite — 2026-12-04 (81 prompts, 810 points) — Qwen4-35B-A3B family

Mac Studio M1 Ultra 64 GB, oMLX 0.8.5, MTP d2, thinking off. n-gram/PLE table
SSD-offloaded to an external drive (`qwen4_ple_ssd_offload`); Jundot 8117 lane
down during runs. Weights: mlx-community/Qwen4-35B-A3B-oQ6e-mtp (6.86 bits/wt)
and oQ4e-mtp (4.84 bits/wt). tok/s = run average incl. prefill.

| Model | Hardware | Think | Score | Wall | tok/s | AIME | GPQA | MMLU-Pro |
|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B oQ6e MTP d2 | M1 Ultra 64GB | off | **710/810** | 24.1 min | 73.1 | 16/20 | 16/20 | 18/20 |
| Qwen4-35B-A3B oQ4e MTP d2 | M1 Ultra 64GB | off | 660/810 | 23.3 min | 72.7 | 14/20 | 13/20 | 18/20 |

All 16 coding tests 10/10 on both. Agentbench (exec-verified, 14 tasks):
oQ6e **13/14 @ 12.23 s/chal** — best local agent run recorded; see
`lprokopets/agentbench` results 2026-12-04. The +2 bits recovered the reasoning
gap to Jundot (736/810 @ 40.8 min) at ~2x the throughput. PLE SSD offload is
effectively free here: full-RAM mode measured 63.4 tok/s avg — no gain, and
35.2 GB resident blocks co-residency, so offload stays the default.

### Full suite — 2026-12-21 (81 prompts, 810 points) — OXIL Mistral 5 Nano 95B Q2.5-FITQ

Mac Studio M1 Ultra 64 GB, OXIL 0.2.1 (Homebrew, Direct Metal 4, MTP d3,
TQ4 KV, 1M ctx) serving `oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP`
(34.99 GB) on loopback. Weights on external SSD. Thinking mode is an OXIL
server default (`oxil config set reasoning off|high` + restart); both rows
below also sent per-request `enable_thinking`. tok/s = run average incl.
prefill.

| Model | Hardware | Think | Score | Wall | tok/s | AIME | GPQA | MMLU-Pro |
|---|---|---|---|---|---|---|---|---|
| OXIL Mistral 5 Nano 95B Q2.5-FITQ | M1 Ultra 64GB | off | **716/810** | 56.8 min | 50.9 | 20/20 | 16/20 | 17/20 |
| OXIL Mistral 5 Nano 95B Q2.5-FITQ | M1 Ultra 64GB | on | 700/810 | 118.7 min | 51.5 | 19/20 | 15/20 | 18/20 |

Thinking-off wins both boards at half the wall — same verdict as the
agentbench pass (14/14 @ 14.36 s/chal think-off, a first 14/14; 11/14 @
206.56 think-on — see `lprokopets/agentbench` results 2026-12-21). 716/810
is the 2nd-best local battery score behind Jundot's 736 (oMLX), with the
only perfect AIME (20/20) recorded locally. Decode ~51 tok/s both modes;
the 95B-A7B 2.5-bit pack trades throughput for quality-per-GB. All 16
coding tests 10/10 think-off except `widgets` (0) and haiku 2/10 — see
scorecard `quality_20261220_222049`.

### Full suite — 2026-12-24 (81 prompts, 810 points) — OXIL Mistral 5 Nano 95B Q2.5-FITQ

Mac Studio M1 Ultra 64 GB; OXIL v0.2.10 built from the latest tagged release
(Direct Metal 4, MTP enabled, TQ4 KV, 1M context), serving
`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP`. The two reasoning
modes ran sequentially, one pass each. tok/s is the run average including
prefill.

| Model | Think | Score | Wall | tok/s | Output tokens | AIME | GPQA | MMLU-Pro |
|---|---|---|---|---|---:|---|---|---|
| OXIL Mistral 5 Nano 95B Q2.5-FITQ | off | 682/810 | 50.3 min | 55.5 | 164,833 | 18/20 | 15/20 | 17/20 |
| OXIL Mistral 5 Nano 95B Q2.5-FITQ | on | **733/810** | 111.0 min | 55.6 | 362,268 | 20/20 | 17/20 | 18/20 |

AgentBench companion (14 tasks): off 13/14 @ 12.36 s/challenge (160.7 s total;
22 attempts); on 13/14 @ 79.82 s/challenge (1,037.7 s; 18 attempts). See the
[2026-12-24 AgentBench report](https://github.com/lprokopets/agentbench/blob/main/results/RESULTS-2026-12-24.md).

Thinking-on scored 51 points higher but took 60.7 additional minutes; thinking-off
was much faster on AgentBench. One pass per mode only, so treat timing and score
deltas as observational, not multi-trial estimates. Historical OXIL v0.2.1
results remain in the 2026-12-21 section above.

### Full suite — 2026-12-21 (81 prompts, 810 points) — OXIL Swift-Qwen4-35B-A3B MLX-4bit

Mac Studio M1 Ultra 64 GB, OXIL 0.2.1 serving
`ukisai/Swift-Qwen4-35B-A3B-MLX-4bit` (31.56 GB, Direct Metal 4, MTP, TQ4
KV, 1M ctx) plus `RadixArk/Qwen4-35B-A3B-Dflash2` on loopback. Weights on
external SSD. Thinking toggled with `oxil config set reasoning off|high`
+ restart; both rows also sent per-request `enable_thinking`. tok/s = run
average incl. prefill. Banners verified: `oxil-swift-qwen4` / `-think`.

| Model | Hardware | Think | Score | Wall | tok/s | AIME | GPQA | MMLU-Pro |
|---|---|---|---|---|---|---|---|---|
| OXIL Swift-Qwen4-35B MLX-4bit | M1 Ultra 64GB | off | 608/810 | **13.0 min** | 99.0 | 12/20 | 13/20 | 15/20 |
| OXIL Swift-Qwen4-35B MLX-4bit | M1 Ultra 64GB | on | **669/810** | 59.5 min | 108.0 | 15/20 | 15/20 | 17/20 |

Opposite of the same-day Mistral 95B pass: **thinking-on wins quality**
(+61 points, AIME +3) at 4.6× wall. Decode ~100–108 tok/s (~2× Mistral
Q2.5-FITQ). Agentbench 9/14 @ 30.26 s/chal think-off, 10/14 @ 76.83
think-on (extra solve = task_02) — see `lprokopets/agentbench`
`RESULTS-2026-12-21-swift-qwen4.md`. Do not adopt as Studio default:
loses to OXIL Mistral think-off (716/810, 14/14) and oMLX Qwen4 oQ6e
(710/810, 13/14 @ 12.23). Speed lane only. Scorecards
`quality_20261221_033403` (off), `quality_20261221_040041` (on).

### Full suite — 2026-12-26 (81 prompts, 810 points) — Qwen4-35B-A3B Compact on P104-100

NVIDIA P104-100 8 GB (GP104 mining card, Pascal, sm_61), **PCIe Gen1 x1**
(0.2 GB/s measured by the engine; chipset x1 slot), 62 GB RAM, stock clocks,
i7-9800X. Strata Terminal 0.2.36, CUDA 12 engine 0.1.94, Qwen4-35B-A3B Compact,
32K context, **thinking off**, pictures off (`--vision off` frees ~1.2 GB VRAM
for the expert cache: 3261 of 10240 experts resident in VRAM), temp 0.3.
Single run. Per-prompt timeout 3600 s (no prompt errored); tok/s = run average
incl. prefill.

| Model | Hardware | Think | Score | Wall | tok/s | AIME | GPQA | MMLU-Pro |
|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B Compact (Strata) | P104-100 8GB | off | **647/810** | 94.4 min | 17.2 | 16/20 | 13/20 | 15/20 |

Quality prompts: **207/210** (`reasoning` 9, `coding_async_debug` 8, the other
19 × 10). `gpqa_121` ran to the 16,384-token cap (664 s) and scored 0. 118,373
output tokens total (20.9 tok/s aggregate); zero request errors.

vs the 2026-12-20 GTX 1080 Ti 11 GB pass (618/810 @ 46.1 min, 34.7 tok/s):
+29 points here, with 12 prompts flipping (7 up, 5 down) — run-to-run sampling
variance at temp 0.3. Wall is 2.05× and tok/s 2.0× slower: the 8 GB card keeps
fewer experts in VRAM and the card sits in a x1 slot at Gen1 (the 1080 Ti ran
Gen3 x1), so more routed experts are read from RAM over PCIe. Agentbench on
the same server: **11/14 @ 107.64 s/chal** (vs 14/14 @ 35.89 s/chal on the
1080 Ti) — see `lprokopets/agentbench` 2026-12-26 pass.

### Full suite — 2026-12-20 (81 prompts, 810 points) — Qwen4-35B-A3B Compact on GTX 1080 Ti

GTX 1080 Ti 11 GB (Pascal, sm_61), Strata Terminal 0.2.36, CUDA 12 engine,
Qwen4-35B-A3B Compact, 32K context, thinking off, temp 0.3. Single run, stock
clocks. `STRATA_SOURCE=huggingface` for download (auto-switch to ModelScope
timed out on DNS). tok/s = run average incl. prefill.

| Model | Hardware | Think | Score | Wall | tok/s | AIME | GPQA | MMLU-Pro |
|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B Compact (Strata) | GTX 1080 Ti 11GB | off | **618/810** | 46.1 min | 34.7 | 15/20 | 12/20 | 14/20 |

Quality prompts: **208/210** (20 × 10, `coding_async_debug` 8). Rescored
2026-12-21: `score_widgets` now accepts markdown heading/bold phrasings
(`## 5 Minutes`, "The answer is **5 minutes**.") and rejects negated
five-minute answers (original run scored `widgets` 0/10 due to the regex miss).

Agentbench (exec-verified, 14 tasks): **14/14 @ 35.89 s/chal** (502 s,
27 attempts); see `lprokopets/agentbench` 2026-12-20 pass.

## Known Issues

- **QAT models skip KV-quant**: mlx_vlm/mlx_lm detect QAT checkpoints as "quantization aware" and refuse to quantize their KV cache. Use the non-QAT (plain 4-bit) variant for KV-quant to apply (e.g., `gemma4-26b-kvquant` uses `gemma-4-26b-a4b-it-4bit`, not the QAT).
- **MTPLX verbosity**: Default `--reasoning` policy emits long thinking traces (4–5× token count). `serve.sh` sets `--reasoning off` for fair speed comparison. Without it, MTPLX takes ~87 min vs ~6–9 min.
- **Text-only VLM-arch checkpoints**: Models like nex (`Qwen3_5MoeForConditionalGeneration`, no vision weights) can't load in mlx_vlm (expects vision_tower). They use mlx_lm's sanitize → served via custom servers (`serve-ngram-35b.py`, `serve-qwopus.py`).
- **model_id must match served name**: mlx_vlm.server and mlx_lm.server reload-on-mismatch. The request's `model` field must equal the loaded repo id, or the server tries to fetch it as a new repo (fails offline). Config `model_id` is set accordingly.
- **gguf/llama.cpp models removed**: This setup is MLX-only. GGUF targets were deleted from config/serve.sh/tester.
- **DiffusionGemma wall-clock variance**: `canvas_length: 256` is the *per-block* denoising window, not a cap — outputs chain multiple blocks to reach `max_tokens`. But wall clock grows super-linearly with output length (each block runs up to 48 denoising steps, each attending over the growing context). Full bench: 205/210 but **18.1 min** with huge variance (haiku 4.5 s → merge_intervals 239 s). Same task can swing 10× run-to-run depending on how many denoising steps the sampler needs. Quality peer of nex/gemma; wall-clock laggard. Served via mlx_vlm 0.6.3 (eagle-venv) — older mlx-vlm lacks the `diffusion_gemma` model type.

## Project Structure

```
llm-benchmark/
├── config.yaml             # 23 local + 7 cloud model definitions
├── serve.sh                # Server manager (start/stop/status for all targets)
├── serve-ngram-35b.py      # N-gram speculative server (nex) with KV-quant
├── serve-qwopus.py         # Plain MLX AR server (gemma, qwen text-only)
├── serve-gemma-mtp.py      # Gemma MTP speculative server
├── serve-dflash.py         # DFlash block-diffusion server
├── serve-ternary.py        # Ternary Bonsai server
├── llmbench/               # Python package
│   ├── cli.py              # Interactive CLI (click-based)
│   ├── providers.py        # Local + cloud API abstraction
│   ├── tester.py           # Test runner (sequential model loading + PORT_TO_SERVE_TARGET)
│   ├── scorer.py           # Quality scoring functions
│   ├── prompts.py          # 21 test prompts
│   └── reporter.py         # Scorecard generation
├── models/                 # Local MLX weights (symlinks to HF cache or standalone)
├── ~/dev/eagle-venv/       # Separate venv: mlx_vlm 0.6.3 (eagle3 + gemma4_unified)
└── results/                # Benchmark output
    └── quality_YYYYMMDD_HHMMSS/
        ├── scorecard.md
        └── model_name/
            └── prompt.json
```

## Hardware

Mac Studio M1 Ultra, 64 GB unified memory. All models run via MLX (Metal GPU).
Local models are loaded **one at a time** to fit within 64 GB RAM.

### Venvs
- **`.venv/`** (Python 3.14): `mlx-lm >= 0.31`, `mlx-vlm 0.5.0`, `dflash_mlx`, `mtplx`, `paroquant`, `huggingface_hub`, `hf_transfer`. Used by all standard targets.
- **`~/dev/eagle-venv/`** (Python 3.13): `mlx_vlm 0.6.3`. Needed for EAGLE3 (`--draft-kind eagle3`) and Gemma4Unified (`gemma4_unified` model type + `gemma4_unified_assistant` drafter). Referenced as `$EAGLE_PYTHON` in `serve.sh`.

## Adding/Removing Models

Edit `config.yaml`. Each model entry:

```yaml
- name: my-model
  provider: local_mlx         # must match a provider section
  port: 81XX                  # unique port
  model_id: "org/model-name"  # must match what the server serves (for mlx_vlm/mlx_lm)
  description: "Description"
  type: local
```

For local models, also:
1. Add `81XX: "my-target"` to `PORT_TO_SERVE_TARGET` in `llmbench/tester.py`.
2. Add `start_my_target()` + dispatch (`my-target) start_my_target ;;`) to `serve.sh`.
3. Ensure the model is cached (HF cache or `models/` dir).

**Important**: For mlx_vlm/mlx_lm served models, `model_id` must equal the repo id
the server loads (these servers reload-on-mismatch). For `serve-qwopus.py` (which
sets `--model-name`), match the name there.
