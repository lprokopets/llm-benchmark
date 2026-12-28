# LLM Quality + Latency Scorecard
**Date:** 2026-05-29

## Quality Scores (0-10 per test)

| Test | ternary-bonsai-8b | lfm25-8b-a1b |
|------|------|------|
| reasoning | *0* | **10** |
| strawberry | *0* | *0* |
| widgets | *0* | **10** |
| coding | *0* | **10** |
| haiku | *0* | *2* |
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
| coding_api_design | - | - |
| coding_middleware | - | - |
| coding_regex | - | - |
| coding_template_engine | - | - |
| coding_binary_search | - | - |
| coding_merge_intervals | - | - |
| **Total** | **0/210** | **32/210** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Type |
|-------|-----------|-----------------|------|
| ternary-bonsai-8b | ERROR | ERROR | |
| lfm25-8b-a1b | 49.3 | 11.6 | LFM2.5-8B-A1B MoE (local, MLX 8-bit, 1B active) |

## Full Responses

### REASONING

<details><summary><b>ternary-bonsai-8b</b> — score: 0/10, 0 tokens, 0.1s, 0.0 tok/s</summary>

```
ERROR: HTTP 500: {"error": {"message": "Generation failed: There is no Stream(gpu, 1) in current thread.", "type": "invalid_request_error"}}
```
</details>

<details><summary><b>lfm25-8b-a1b</b> — score: 10/10, 251 tokens, 5.8s, 43.4 tok/s</summary>

```
<think>
We need to respond. The user asks: "I have a meeting at 3pm. It's currently 2:45pm. The meeting room is a 10-minute walk away, but it's raining heavily outside and I don't have an umbrella. Should I walk to the meeting room, or should I call in remotely? Explain your reasoning briefly."

We need to give a brief reasoning. Likely recommend calling in remotely because heavy rain and no umbrella makes walking uncomfortable, possibly unsafe, time pressure. Also consider that meeting is at 3pm, only 15 minutes left, so walking may be too risky. Provide concise answer.

We must follow policy: no disallowed content. It's fine.

Thus answer: Probably recommend calling in remotely due to heavy rain, no umbrella, safety, time constraints. Provide reasoning. Ensure brevity.
</think>
Because the rain is heavy and you won’t have an umbrella, walking the short 10‑minute distance would likely make you arrive wet, uncomfortable, and possibly late. A video/phone call lets you stay dry, avoid slipping hazards, and still meet the 3 p.m. deadline. Hence, calling in remotely is the safer and more reliable choice.
```
</details>

### STRAWBERRY

<details><summary><b>ternary-bonsai-8b</b> — score: 0/10, 0 tokens, 0.1s, 0.0 tok/s</summary>

```
ERROR: HTTP 500: {"error": {"message": "Generation failed: There is no Stream(gpu, 1) in current thread.", "type": "invalid_request_error"}}
```
</details>

<details><summary><b>lfm25-8b-a1b</b> — score: 0/10, 333 tokens, 6.7s, 49.5 tok/s</summary>

```
<think>
We need to answer: "How many r's are in the word 'strawberry'?" The user asks: "Think step by step and count each one." So we should provide a step-by-step counting of the letter 'r' occurrences in the word "strawberry". Let's do that.

Word: S T A W B E R R Y. That's 9 letters. Let's list them:

1. S
2. T
3. A
4. W
5. B
6. E
7. R
8. R
9. Y

Thus there are two 'r's (positions 7 and 8). However, check spelling: "strawberry" is spelled S-T-A-W-B-E-R-R-Y. Yes, double 'r'.

Thus answer: There are 2 r's. Provide step-by-step reasoning. Possibly also mention that no other 'r's appear. So final answer: \boxed{2}.

We can elaborate steps: identify letters, count occurrences. Provide final boxed number.

Thus respond.
</think>
**Step‑by‑step counting**

1. Write down the letters of “strawberry” in order:  
   **S – T – A – W – B – E – **R – R – Y**.

2. Identify which of these letters are the letter **r**.  
   - The seventh letter is **R**.  
   - The eighth letter is also **R**.

3. Count how many times “r” appears: only those two positions contain an “r”.

**Result**

\[
\boxed{2}
\]
```
</details>

### WIDGETS

<details><summary><b>ternary-bonsai-8b</b> — score: 0/10, 0 tokens, 0.1s, 0.0 tok/s</summary>

```
ERROR: HTTP 500: {"error": {"message": "Generation failed: There is no Stream(gpu, 1) in current thread.", "type": "invalid_request_error"}}
```
</details>

<details><summary><b>lfm25-8b-a1b</b> — score: 10/10, 712 tokens, 13.9s, 51.3 tok/s</summary>

```
<think>
We need to parse the problem. It's a classic work problem: If 5 machines produce 5 widgets in 5 minutes, how long for 100 machines to make 100 widgets?

We assume each machine works at same rate, independent. So rate per machine = total widgets / (machines * time). Given that 5 machines produce 5 widgets in 5 minutes => total production = 5 widgets. So combined rate of 5 machines = 5 widgets / 5 min = 1 widget per minute. Or per machine = 1/5 widget per minute.

Thus, one machine makes 1 widget per minute. So 100 machines would produce 100 widgets at that same rate: 100 widgets / (1 widget per minute) = 100 minutes. However, some might think it's proportional scaling: if you have 5 machines making 5 widgets in 5 minutes, then doubling both number of machines and widgets yields same ratio, so time remains 5 minutes. But careful: The statement "takes 5 machines 5 minutes to make 5 widgets" could be interpreted as they start together and finish at t=5. That suggests each machine is working at constant speed. Then indeed, with 100 machines, they'd produce 100 widgets in the same amount of time, i.e., 5 minutes. However, there may be nuance about parallelism: If each machine can only do one widget at a time, then with more machines you can produce more widgets simultaneously. In this case, if we have 100 machines, they can produce 100 widgets in 5 minutes. So answer: 5 minutes.

But sometimes people misinterpret and think linear scaling leads to 20 minutes because you have...
```
</details>

### CODING

<details><summary><b>ternary-bonsai-8b</b> — score: 0/10, 0 tokens, 0.1s, 0.0 tok/s</summary>

```
ERROR: HTTP 500: {"error": {"message": "Generation failed: There is no Stream(gpu, 1) in current thread.", "type": "invalid_request_error"}}
```
</details>

<details><summary><b>lfm25-8b-a1b</b> — score: 10/10, 876 tokens, 17.1s, 51.2 tok/s</summary>

```
<think>
We need to produce a Python function that takes a list of integers and returns the length of the longest consecutive elements sequence. The example: [100,4,200,1,3,2] -> longest consecutive is 1,2,3,4 => length 4.

Constraints: O(n) time. Must include full function with type hints and a test case. Also likely need docstring. Provide code snippet.

We should implement using a set for O(1) lookups. Approach: put all numbers in a set. Then iterate through each number, check if it's the start of a sequence (i.e., num-1 not in set). For each such start, extend by checking consecutive numbers. Count max length.

Complexities: O(n) time because each element processed at most twice (when scanning sequences). Space O(n).

Add type hints: def longest_consecutive(nums: List[int]) -> int: import typing List.

Test case: assert longest_consecutive([100,4,200,1,3,2]) == 4

Return length.

Make sure algorithm runs in O(n). Provide final answer.

We must not add extra commentary beyond what's needed? The instruction: "Write a Python function ... Include the full function with type hints and a test case." So we can provide code block with function and test case. Possibly also a simple if __name__ == "__main__": call test.

Thus produce:

```python
from typing import List

def longest_consecutive(nums: List[int]) -> int:
    """Return length of the longest consecutive elements sequence.
    
    Example:
        >>> longest_consecutive([100, 4, 200, 1, 3, 2])
        4
    """
    num_...
```
</details>

### HAIKU

<details><summary><b>ternary-bonsai-8b</b> — score: 0/10, 0 tokens, 0.1s, 0.0 tok/s</summary>

```
ERROR: HTTP 500: {"error": {"message": "Generation failed: There is no Stream(gpu, 1) in current thread.", "type": "invalid_request_error"}}
```
</details>

<details><summary><b>lfm25-8b-a1b</b> — score: 2/10, 738 tokens, 14.5s, 50.8 tok/s</summary>

```
<think>
The user wants a haiku about programming. Output ONLY the haiku — no title, no explanation, no additional text. So we need to produce a three-line haiku (5-7-5 syllable structure). Must be about programming. No extra formatting. Just the haiku.

We need to ensure syllable count: first line 5 syllables, second 7, third 5.

Potential lines:

Line1 (5): "Keyboards click at dawn" -> Count syllables: Key-bo-kes (3) + "click" (1) = 4? Actually "keyboard" is 2 syllables (key-board). Let's do "Keyboards" (2) + "click" (1) = 3. Need 5. Could do "Silent keystrokes echo". That's 5? Let's count: Si-lent (2) + "ke-ye-stro-kes" (3) = 5 total. Good.

Line2 (7): "Loop after loop whispers" -> Loops (1) + "after" (2) + "lo" (1) = 4? Actually "after" is 2 syllables, "whispers" is 2. Let's count: "Loop" (1), "after" (2), "lo" (1), "whis-pers" (2) => total 1+2+1+2 =6. Need 7. Add "in" maybe: "Loop after loops whisper"? Not good. Let's try a different line.

Maybe: "Binary rivers flow" -> Bi-nary (2) + "ri-ver-s" (2) + "flow" (1) = 5. Too many. Need 7.

We can craft each line carefully.

Haiku structure: 5-7-5.

First line: "Silent keystrokes echo" (5 syllables). Good.

Second line: need 7 syllables. Something like "Circuit hearts beat in rhythm" Count: Circuit (2) hearts (1) beat (1) in (1) rhitm (2?) Actually "rhythm" is 2 syllables. So total: 2+1+1+1+2 =7. That works! So second line: "Circuit hearts beat in rhythm". That's 7 syllables.

Third line: need 5 syllables, about programming. C...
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
