# LLM Quality + Latency Scorecard
**Date:** 2026-06-07

## Quality Scores (0-10 per test)

| Test | gemma-4-26b-a4b-it-qat-mlx | gemma4-26b-a4b-it-mxfp4 |
|------|------|------|
| reasoning | *0* | *0* |
| strawberry | *0* | *0* |
| widgets | *0* | *0* |
| coding | *0* | *0* |
| haiku | *0* | *0* |
| bat_ball | - | - |
| truth_liar | - | - |
| sql_injection | - | - |
| coding_parser | - | - |
| coding_concurrent | - | - |
| coding_refactor | - | - |
| coding_lru_cache | - | - |
| coding_min_heap | - | - |
| coding_async_debug | - | - |
| coding_producer_consumer | - | - |
| coding_api_design | *0* | *0* |
| coding_middleware | *0* | *0* |
| coding_regex | - | - |
| coding_template_engine | - | - |
| coding_binary_search | - | - |
| coding_merge_intervals | - | - |
| **Total** | **0/210** | **0/210** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Type |
|-------|-----------|-----------------|------|
| gemma-4-26b-a4b-it-qat-mlx | ERROR | ERROR | |
| gemma4-26b-a4b-it-mxfp4 | ERROR | ERROR | |

## Full Responses

### REASONING

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 0/10, 0 tokens, 3.7s, 0.0 tok/s</summary>

```
ERROR: HTTP 500: {"error": {"message": "Generation failed: There is no Stream(gpu, 2) in current thread.", "type": "invalid_request_error"}}
```
</details>

<details><summary><b>gemma4-26b-a4b-it-mxfp4</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: HTTP 404: {"error":{"message":"Model 'gemma4-26b-a4b-it-mxfp4' not found. Available models: gemma-4-26b-a4b-it-assistant-bf16, gemma-4-26b-a4b-it-mxfp4, gemma-4-26B-A4B-it-DFlash","type":"not_found_error","param":null,"code":null}}
```
</details>

### STRAWBERRY

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 0/10, 0 tokens, 0.2s, 0.0 tok/s</summary>

```
ERROR: HTTP 500: {"error": {"message": "Generation failed: There is no Stream(gpu, 2) in current thread.", "type": "invalid_request_error"}}
```
</details>

<details><summary><b>gemma4-26b-a4b-it-mxfp4</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: HTTP 404: {"error":{"message":"Model 'gemma4-26b-a4b-it-mxfp4' not found. Available models: gemma-4-26b-a4b-it-assistant-bf16, gemma-4-26b-a4b-it-mxfp4, gemma-4-26B-A4B-it-DFlash","type":"not_found_error","param":null,"code":null}}
```
</details>

### WIDGETS

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 0/10, 0 tokens, 0.2s, 0.0 tok/s</summary>

```
ERROR: HTTP 500: {"error": {"message": "Generation failed: There is no Stream(gpu, 2) in current thread.", "type": "invalid_request_error"}}
```
</details>

<details><summary><b>gemma4-26b-a4b-it-mxfp4</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: HTTP 404: {"error":{"message":"Model 'gemma4-26b-a4b-it-mxfp4' not found. Available models: gemma-4-26b-a4b-it-assistant-bf16, gemma-4-26b-a4b-it-mxfp4, gemma-4-26B-A4B-it-DFlash","type":"not_found_error","param":null,"code":null}}
```
</details>

### CODING

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 0/10, 0 tokens, 0.2s, 0.0 tok/s</summary>

```
ERROR: HTTP 500: {"error": {"message": "Generation failed: There is no Stream(gpu, 2) in current thread.", "type": "invalid_request_error"}}
```
</details>

<details><summary><b>gemma4-26b-a4b-it-mxfp4</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: HTTP 404: {"error":{"message":"Model 'gemma4-26b-a4b-it-mxfp4' not found. Available models: gemma-4-26b-a4b-it-assistant-bf16, gemma-4-26b-a4b-it-mxfp4, gemma-4-26B-A4B-it-DFlash","type":"not_found_error","param":null,"code":null}}
```
</details>

### HAIKU

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 0/10, 0 tokens, 0.2s, 0.0 tok/s</summary>

```
ERROR: HTTP 500: {"error": {"message": "Generation failed: There is no Stream(gpu, 2) in current thread.", "type": "invalid_request_error"}}
```
</details>

<details><summary><b>gemma4-26b-a4b-it-mxfp4</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: HTTP 404: {"error":{"message":"Model 'gemma4-26b-a4b-it-mxfp4' not found. Available models: gemma-4-26b-a4b-it-assistant-bf16, gemma-4-26b-a4b-it-mxfp4, gemma-4-26B-A4B-it-DFlash","type":"not_found_error","param":null,"code":null}}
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

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 0/10, 0 tokens, 0.2s, 0.0 tok/s</summary>

```
ERROR: HTTP 500: {"error": {"message": "Generation failed: There is no Stream(gpu, 2) in current thread.", "type": "invalid_request_error"}}
```
</details>

<details><summary><b>gemma4-26b-a4b-it-mxfp4</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: HTTP 404: {"error":{"message":"Model 'gemma4-26b-a4b-it-mxfp4' not found. Available models: gemma-4-26b-a4b-it-assistant-bf16, gemma-4-26b-a4b-it-mxfp4, gemma-4-26B-A4B-it-DFlash","type":"not_found_error","param":null,"code":null}}
```
</details>

### CODING_MIDDLEWARE

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 0/10, 0 tokens, 0.2s, 0.0 tok/s</summary>

```
ERROR: HTTP 500: {"error": {"message": "Generation failed: There is no Stream(gpu, 2) in current thread.", "type": "invalid_request_error"}}
```
</details>

<details><summary><b>gemma4-26b-a4b-it-mxfp4</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: HTTP 404: {"error":{"message":"Model 'gemma4-26b-a4b-it-mxfp4' not found. Available models: gemma-4-26b-a4b-it-assistant-bf16, gemma-4-26b-a4b-it-mxfp4, gemma-4-26B-A4B-it-DFlash","type":"not_found_error","param":null,"code":null}}
```
</details>

### CODING_REGEX

### CODING_TEMPLATE_ENGINE

### CODING_BINARY_SEARCH

### CODING_MERGE_INTERVALS
