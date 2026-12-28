# LLM Quality + Latency Scorecard
**Date:** 2026-05-29

## Quality Scores (0-10 per test)

| Test | ternary-bonsai-8b | lfm25-8b-a1b |
|------|------|------|
| reasoning | **10** | **10** |
| strawberry | **10** | *0* |
| widgets | **10** | **10** |
| coding | **10** | **10** |
| haiku | **10** | *2* |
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
| **Total** | **50/210** | **32/210** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Type |
|-------|-----------|-----------------|------|
| ternary-bonsai-8b | 35.4 | 5.2 | Ternary Bonsai 8B MLX 2-bit (1.58-bit) |
| lfm25-8b-a1b | 47.7 | 15.5 | LFM2.5-8B-A1B MoE (local, MLX 8-bit, 1B active) |

## Full Responses

### REASONING

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 109 tokens, 3.1s, 35.1 tok/s</summary>

```
You should **call in remotely**.

**Reasoning:**  
You're only 15 minutes away from the meeting (10-minute walk + 5 minutes to get there). However, since it's **heavily raining** and you **don't have an umbrella**, walking could be **dangerous or impractical**—you might get wet, have difficulty seeing, or be delayed. Calling in remotely is a **safer and more reliable option** that ensures you can participate without the risk of being caught in the rain.
```
</details>

<details><summary><b>lfm25-8b-a1b</b> — score: 10/10, 276 tokens, 6.5s, 42.4 tok/s</summary>

```
<think>
We need to answer: decision between walking or calling in remote given meeting at 3pm, currently 2:45pm, rain heavy, no umbrella. Provide brief reasoning.

We should consider time needed for walk (10 minutes), weather, risk of being late, reliability of remote option, possible flexibility, etc. Also mention that if you are more than a few minutes away, you might be cutting it close; but maybe you can call in early? The question asks "Should I walk... or should I call in remotely?" So we give recommendation: likely call in remotely because you don't have an umbrella and the walk is short but you might be late due to traffic or just being too wet. However, if you value punctuality and can wait out the rain, you could walk quickly. But given heavy rain, safety concerns, and potential lateness, remote is safer.

Thus answer: call in remotely, explain reasoning briefly.

We must not add extra commentary. Provide concise answer. Probably one paragraph.

Let's produce.
</think>
Because you don’t have an umbrella and the rain is heavy, the walk would leave you drenched and could jeopardize both your comfort and punctuality; a remote call eliminates the exposure and travel time altogether, ensuring you’re available for the 3 p.m. meeting without risking a late arrival.
```
</details>

### STRAWBERRY

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 195 tokens, 4.9s, 39.5 tok/s</summary>

```
Let's count the number of **r's** in the word **"strawberry"** step by step.

### Step 1: Write out the word
**"strawberry"**

### Step 2: Break it down letter by letter
Let's list each letter:

1. **s**
2. **t**
3. **r**
4. **a**
5. **w**
6. **b**
7. **b**
8. **r**
9. **r**
10. **y**

### Step 3: Look for the letter **r**
- The 3rd letter is **r**
- The 8th letter is **r**
- The 9th letter is **r**

### Step 4: Count the **r's**
There are **3** **r's** in the word **"strawberry"**.

---

### ✅ Final Answer: **3** r's
```
</details>

<details><summary><b>lfm25-8b-a1b</b> — score: 0/10, 309 tokens, 6.5s, 47.9 tok/s</summary>

```
<think>
The user asks: "How many r's are in the word 'strawberry'? Think step by step and count each one."

We need to answer. The word "strawberry" has letters: s t r a w b e r r y. Let's write it out: S T R A W B E R R Y. Counting the letter 'r' occurrences: there is an 'r' after 't', then another 'r' before the final 'y'. So total of 2 r's.

Thus answer: There are 2 r's. Provide step-by-step reasoning.

We should be concise but include step-by-step counting. Also ensure no disallowed content. It's fine.

Thus final answer: \boxed{2}.
</think>
**Step‑by‑step counting**

1. Write the word **strawberry** in full:  
   **s – t – r – a – w – b – e – r – r – y**

2. Identify every occurrence of the letter **r**:  
   - The third letter **r** (after “st”).  
   - The eighth letter **r** (just before the final “y”).

3. Tally them up:  

| Position | Letter | Is it an ‘r’? |
|----------|--------|--------------|
| 3        | r      | ✔ |
| 8        | r      | ✔ |

That gives **2** instances of the letter **r**.

\[
\boxed{2}
\]
```
</details>

### WIDGETS

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 225 tokens, 5.6s, 39.9 tok/s</summary>

```
Let's break this down carefully.

### Given:
- **5 machines** take **5 minutes** to make **5 widgets**.

### Step 1: Determine the rate of widget production per machine
If 5 machines make 5 widgets in 5 minutes, then:

- **Each machine makes 1 widget in 5 minutes**.

So, the **rate per machine** is:

$$
\frac{1 \text{ widget}}{5 \text{ minutes}} = 0.2 \text{ widgets per minute}
$$

### Step 2: Determine how long it takes 100 machines to make 100 widgets

If **1 machine makes 1 widget in 5 minutes**, then:

- **100 machines** would make **100 widgets in 5 minutes**.

### Final Answer:
$$
\boxed{5 \text{ minutes}}
$$

### Explanation:
The number of machines and the number of widgets are both scaled up by the same factor (100), so the time required remains the same — **5 minutes**.
```
</details>

<details><summary><b>lfm25-8b-a1b</b> — score: 10/10, 626 tokens, 12.7s, 49.4 tok/s</summary>

```
<think>
We need to parse the question: "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?" This is a classic work problem. Usually we assume each machine works independently and can produce widgets at a constant rate. If 5 machines produce 5 widgets in 5 minutes, then the production rate per machine is 1 widget per 5 minutes (or 0.2 widgets per minute). So with 100 machines, you'd expect them to produce 100 widgets in 5 minutes as well, assuming they all start simultaneously. However, sometimes there might be some nuance: maybe the original statement implies that the 5 machines are working together on those 5 widgets; but if you have more machines, perhaps they can produce more widgets concurrently. The typical answer: same amount of time, 5 minutes.

But let's think carefully: If 5 machines produce 5 widgets in 5 minutes, then each machine produces 1 widget per 5 minutes. So with 100 machines, each producing at same rate, they'd produce 100 widgets in 5 minutes. So answer: 5 minutes.

Alternatively, could there be a twist? For example, maybe the question expects you to consider that the original scenario had diminishing returns or something like that. But no, it's straightforward.

Thus answer: \boxed{5\text{ minutes}}.

But we need to "think carefully" and maybe show reasoning. Let's do step-by-step:

- Rate per machine = total widgets / (machines * time) = 5 widgets / (5 machines * 5 min) = 5 / 25 = 0.2 widgets per...
```
</details>

### CODING

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 466 tokens, 11.7s, 39.9 tok/s</summary>

```
Here's a Python function that finds the **length of the longest consecutive sequence** in a list of integers, running in **O(n)** time. It uses a **set** for O(1) lookups and checks for sequences starting from the smallest number in the set.

### ✅ Function with Type Hints

```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    num_set = set(nums)
    max_length = 0

    for num in num_set:
        # Check if it's the start of a sequence
        if num - 1 not in num_set:
            current_num = num
            current_length = 1

            while current_num + 1 in num_set:
                current_num += 1
                current_length += 1

            max_length = max(max_length, current_length)

    return max_length
```

### ✅ Test Case

```python
def test_longest_consecutive_sequence():
    input_list = [100, 4, 200, 1, 3, 2]
    expected_output = 4
    result = longest_consecutive_sequence(input_list)
    assert result == expected_output, f"Expected {expected_output}, got {result}"
    print("Test passed.")

# Run the test
test_longest_consecutive_sequence()
```

### 🔍 Explanation

- **Step 1:** Convert the list to a `set` for O(1) lookups.
- **Step 2:** Iterate through each number in the set.
- **Step 3:** For each number, check if it is the **start** of a sequence (i.e., `num - 1` is not in the set).
- **Step 4:** If it is the start, follow the sequence by incrementing `current_num` and checking if `current_num + 1` is in...
```
</details>

<details><summary><b>lfm25-8b-a1b</b> — score: 10/10, 1063 tokens, 21.5s, 49.5 tok/s</summary>

```
<think>
We need to produce a Python function that takes a list of integers and returns the length of the longest consecutive elements sequence. Must be O(n) time. Provide full function with type hints and a test case.

We need to think about algorithm: typical solution uses a hash set for O(1) lookups, then for each number, check if it's the start of a sequence (i.e., num-1 not in set). Then extend forward while next number is in set, count length. This yields O(n) average time because each element is processed at most twice.

We'll include type hints: def longest_consecutive(nums: List[int]) -> int: ... and import typing List.

Add docstring maybe.

Test case: example given.

Make sure code runs in O(n). Provide explanation? The prompt says "Write a Python function... Include the full function with type hints and a test case." So we can give just the function and a simple test case using assert or print.

Thus answer: Provide code snippet.

Potential edge cases: empty list returns 0; single element returns 1; duplicates? If duplicates exist, they are irrelevant as set eliminates them.

Implementation:

def longest_consecutive(nums: List[int]) -> int:
    num_set = set(nums)
    max_len = 0
    for n in num_set:
        if n - 1 not in num_set:
            current_n = n
            while current_n + 1 in num_set:
                current_n += 1
            max_len = max(max_len, current_n - n + 1)
    return max_len

Add if not nums: return 0.

But need to handle empty input e...
```
</details>

### HAIKU

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 18 tokens, 0.8s, 22.4 tok/s</summary>

```
Lines of code flow,  
Debugging the silent night—  
Logic finds its way.
```
</details>

<details><summary><b>lfm25-8b-a1b</b> — score: 2/10, 1502 tokens, 30.4s, 49.4 tok/s</summary>

```
<think>
The user wants a haiku about programming. Output ONLY the haiku — no title, no explanation, no additional text.

We need to produce a haiku: 5-7-5 syllable structure. Typically nature or something but can be about programming. Must be only the haiku, nothing else. No formatting like bold, etc. So just three lines:

Line1: 5 syllables
Line2: 7 syllables
Line3: 5 syllables

Let's craft something appropriate.

Possible lines:

Lines of code (5) - "Lines of code" is 2? Let's count: "Li nes of code" = 4? Actually "Li nees of code" = 4? Let's think.

We need 5 syllables for first line. Something like "Silent compilers hum". Count: Si-lent (2), com-pil-ers (3?), hmm.

Better to write:

First line: "Silent compilers hum" -> Syllables: Si-lent (2), com-pil-ers (3), hum (1) = total 6? Actually "silently" would be more. Let's not overthink; we can approximate.

But we need exactly 5-7-5.

Line1 (5): "Midnight debug whispers" -> Mid night (2), de bug (2), whis perses (3?) That's too many.

Maybe simpler: "Code flows like sunrise". Count: Code (1), flows (1), like (1), sun rise (2) = total 5? Actually "Code flows like sun rise": Code (1), flows (1), like (1), sun (1), rise (1) = 4? Wait "sun rise" is two words, each one syllable, so total 5? Let's count: Code (1), flows (1), like (1), sun (1), rise (1) = 5. Good! So line1 = "Code flows like sun rise". That's 5 syllables.

Line2 (7): Something about keyboards or logic. Example: "Keyboards click in rhythm" -> Ke yb okes (3), cl i ck...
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
