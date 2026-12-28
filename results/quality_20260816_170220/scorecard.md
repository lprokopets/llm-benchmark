# LLM Quality + Latency Scorecard
**Date:** 2026-08-16

## Quality Scores (0-10 per test)

| Test | lfm25-8b-a1b |
|------|------|
| reasoning | - |
| strawberry | - |
| widgets | - |
| coding | - |
| haiku | *2* |
| bat_ball | - |
| truth_liar | - |
| sql_injection | - |
| coding_parser | - |
| coding_concurrent | - |
| coding_refactor | - |
| coding_lru_cache | - |
| coding_min_heap | - |
| coding_async_debug | - |
| coding_producer_consumer | - |
| coding_api_design | - |
| coding_middleware | - |
| coding_regex | - |
| coding_template_engine | - |
| coding_binary_search | - |
| coding_merge_intervals | - |
| **Total** | **2/210** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Wall Clock | Type |
|-------|-----------|-----------------|------------|------|
| lfm25-8b-a1b | 80.5 | 15.7 | 15.7s | LFM2.5-8B-A1B MoE (local, MLX 4-bit, 1B active) |

## Full Responses

### REASONING

### STRAWBERRY

### WIDGETS

### CODING

### HAIKU

<details><summary><b>lfm25-8b-a1b</b> — score: 2/10, 1260 tokens, 15.7s, 80.5 tok/s</summary>

```
<think>
The user asks: "Write a haiku about programming. Output ONLY the haiku — no title, no explanation, no additional text."

We need to produce a haiku (3 lines, 5-7-5 syllable structure). Usually English haiku is 5-7-5 syllables. But we can also do free form? The instruction: output only the haiku, no title, no explanation, no extra text. So just three lines of text.

We need to ensure it's about programming. Let's craft something that fits 5-7-5 syllable pattern.

Potential haiku:

"Keyboards click at dusk" -> that's 5? Let's count: Key-bo-docks clicK (4?) Actually "keyboard" is 2 syllables (key-bo-docks?), but "keyboard" is two syllables: key-bo-docks? Wait typical pronunciation: /ˈkɛˌbɔːrk/ = two syllables. So "keyboard" is 2. "click" is 1. So "keyboard click" would be 2+1=3. Not good.

We need 5-7-5. Let's design:

Line1 (5 syllables): "Midnight code glows" (Midnight = 2, code = 1, glows = 1 => total 4? Actually "midnight" is 2, "code" 1, "glows" 1 = 4. Need 5. Could add another word: "Midnight code glows bright". Count: Mid-night (2) + code (1) + glows (1) + bright (1) = 5? That's 5? Let's count syllables: Mid-night (2), code (1), glows (1), bright (1) = 5. But we have four words, that's okay. However it's not a perfect haiku but okay.

But maybe better to use classic nature imagery mixed with programming: "Silent loops echo" (Silent=2, loops=1, echo=2 => total 7). That's line2. Then line3: "Developer dreams" (Develop-er=3? Actually "develop" is 3 syllables? develop...
```
</details>

### BAT_BALL

### TRUTH_LIAR

### SQL_INJECTION

### CODING_PARSER

### CODING_CONCURRENT

### CODING_REFACTOR

### CODING_LRU_CACHE

### CODING_MIN_HEAP

### CODING_ASYNC_DEBUG

### CODING_PRODUCER_CONSUMER

### CODING_API_DESIGN

### CODING_MIDDLEWARE

### CODING_REGEX

### CODING_TEMPLATE_ENGINE

### CODING_BINARY_SEARCH

### CODING_MERGE_INTERVALS
