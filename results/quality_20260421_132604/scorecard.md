# LLM Quality + Latency Scorecard
**Date:** 2026-04-21

## Quality Scores (0-10 per test)

| Test | gemma-4-31b | qwen3.6-plus | grok-4.20 | minimax-m2.7 | deepseek-v3.2 | mimo-v2-pro | gemini-2.5-flash-lite | bonsai-8b-mlx |
|------|------|------|------|------|------|------|------|------|
| reasoning | 8 | **10** | **10** | **10** | **10** | **10** | **10** | **10** |
| strawberry | **10** | **10** | **10** | *2* | **10** | **10** | **10** | **10** |
| widgets | **10** | **10** | **10** | **10** | **10** | **10** | **10** | **10** |
| coding | **10** | **10** | **10** | **10** | **10** | **10** | **10** | **10** |
| haiku | **10** | **10** | **10** | **10** | **10** | **10** | **10** | **10** |
| bat_ball | **10** | **10** | **10** | **10** | **10** | **10** | **10** | **10** |
| truth_liar | **10** | **10** | **10** | **10** | **10** | *1* | **10** | **10** |
| sql_injection | **10** | **10** | **10** | **10** | **10** | **10** | **10** | 7 |
| coding_parser | **10** | **10** | **10** | *1* | **10** | *1* | **10** | **10** |
| coding_concurrent | **10** | **10** | **10** | *0* | **10** | **10** | **10** | **10** |
| coding_refactor | **10** | **10** | **10** | **10** | **10** | **10** | **10** | **10** |
| coding_lru_cache | **10** | **10** | **10** | **10** | **10** | **10** | **10** | **10** |
| coding_min_heap | **10** | **10** | **10** | **10** | **10** | **10** | **10** | **10** |
| coding_async_debug | 7 | 5 | 5 | *0* | 5 | **10** | 7 | 5 |
| coding_producer_consumer | **10** | **9** | **9** | *1* | **9** | **10** | **10** | **9** |
| coding_api_design | **10** | **10** | **10** | *0* | **10** | **10** | **10** | **10** |
| coding_middleware | **10** | **10** | **10** | *0* | **10** | **10** | **10** | **10** |
| coding_regex | **10** | **10** | **10** | *0* | **10** | **10** | **10** | **10** |
| coding_template_engine | **10** | **10** | **10** | *0* | **10** | **10** | **10** | **10** |
| coding_binary_search | **10** | **10** | **10** | *0* | **10** | **10** | **10** | **10** |
| coding_merge_intervals | **10** | **10** | **10** | *0* | **10** | **10** | **10** | **10** |
| **Total** | **205/210** | **204/210** | **204/210** | **104/210** | **204/210** | **192/210** | **207/210** | **201/210** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Type |
|-------|-----------|-----------------|------|
| gemma-4-31b | 38.5 | 26.0 | Gemma 4 31B IT |
| qwen3.6-plus | 9.5 | 109.4 | Qwen3.6 Plus |
| grok-4.20 | 103.7 | 8.3 | Grok 4.20 |
| minimax-m2.7 | 8.0 | 166.4 | MiniMax M2.7 |
| deepseek-v3.2 | 27.1 | 67.4 | DeepSeek V3.2 |
| mimo-v2-pro | 38.0 | 48.0 | MiMo V2 Pro (Xiaomi) |
| gemini-2.5-flash-lite | 314.0 | 5.8 | Gemini 2.5 Flash Lite |
| bonsai-8b-mlx | 57.8 | 18.2 | Bonsai 8B MLX 1-bit |

## Full Responses

### REASONING

<details><summary><b>gemma-4-31b</b> — score: 8/10, 84 tokens, 3.4s, 24.8 tok/s</summary>

```
You should **call in remotely**.

**Reasoning:**
If you leave now, you will arrive at 2:55pm, but you will be soaking wet. This will likely distract you and your colleagues, potentially damage your electronics, and may require you to spend time drying off before the meeting starts. Since you have a remote option, it is the more professional and practical choice given the weather.
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 94 tokens, 14.0s, 6.7 tok/s</summary>

```
You should **call in remotely**. 

With only 15 minutes until the meeting and a 10-minute walk, you have just a 5-minute buffer. Heavy rain without an umbrella will almost certainly slow your pace, force detours or shelter stops, and likely leave you soaked and distracted upon arrival. Calling in guarantees punctuality, keeps you professional and focused, and avoids disrupting the meeting with a late or flustered entrance.
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 81 tokens, 1.6s, 51.7 tok/s</summary>

```
**You should call in remotely.**

It's already 2:45 pm and the meeting starts at 3:00 pm. Even without rain, the 10-minute walk would make you at least 5 minutes late. With heavy rain and no umbrella, you'd arrive wet, uncomfortable, and potentially more than 10 minutes late. Remote participation lets you join on time, stay dry, and remain professional.
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 3 tokens, 23.6s, 0.1 tok/s</summary>

```
Given the tight 15‑minute window, walking 10 minutes in heavy rain without an umbrella leaves you very little time to dry off before the meeting starts and risks arriving wet and uncomfortable. If the meeting can be joined remotely without hurting its purpose, that’s the safer choice. If you must be there in person, try to borrow an umbrella or a raincoat, or ask a colleague for a ride.
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 211 tokens, 8.6s, 24.5 tok/s</summary>

```
Given the situation, it's best to call in remotely. Here's why:

1. **Time constraint**: It's 2:45 pm, and the meeting is at 3 pm. The walk takes 10 minutes in ideal conditions, so you’d normally leave by 2:50 pm to arrive just on time.
2. **Heavy rain**: Walking in heavy rain without an umbrella means you’d likely get soaked, which could be uncomfortable or unprofessional if you arrive wet.
3. **Risk of delay**: Rain can slow you down — avoiding puddles, waiting at crosswalks longer, or general caution could easily add 5+ minutes to your walk, making you late.
4. **Alternative available**: Since calling in remotely is an option, it’s the safer choice to ensure punctuality, professionalism, and comfort.

By calling in, you avoid the risk of being late or arriving in an unsuitable condition. It’s better to be dry and on time remotely than risking a rushed, wet arrival.
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 190 tokens, 16.9s, 11.3 tok/s</summary>

```
Given the timing and weather, I'd recommend **calling in remotely**. Here's my reasoning:

**Time-wise:** You'd need to leave right now to arrive by ~2:55pm, which is cutting it close with no buffer for delays.

**Practically:** Walking 10 minutes in heavy rain without an umbrella means arriving soaked—not ideal for a meeting, and potentially uncomfortable or unprofessional.

**The remote option** keeps you dry, punctual, and focused on the meeting content rather than wringing out your clothes.

That said, if being physically present is important (e.g., a sensitive discussion, hands-on collaboration, or your presence is specifically expected), you might consider:
- Borrowing an umbrella from a colleague
- Taking a quick taxi/rideshare
- Asking if the meeting can start a few minutes late

What's the nature of the meeting? That might help you decide.
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 57 tokens, 1.0s, 55.6 tok/s</summary>

```
You should **call in remotely**.

**Reasoning:**

The heavy rain without an umbrella makes walking a 10-minute journey unpleasant and likely to result in you arriving wet and uncomfortable. Calling in remotely ensures you can attend the meeting on time and in a professional state.
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 114 tokens, 3.8s, 30.0 tok/s</summary>

```
You should **call in remotely**.

**Reasoning:** It's currently 2:45pm, and the meeting is at 3pm—only 5 minutes away. However, it's raining heavily, and you don't have an umbrella. Walking in the rain could be dangerous and uncomfortable, especially without proper protection. Since the meeting is only a short time away, and you're in a situation where you might not be able to safely walk in the rain, it's better to call in remotely to avoid unnecessary risk and ensure you're prepared.
```
</details>

### STRAWBERRY

<details><summary><b>gemma-4-31b</b> — score: 10/10, 94 tokens, 2.4s, 38.4 tok/s</summary>

```
To count the number of 'r's in "strawberry," let's look at the word letter by letter:

1. s
2. t
3. **r** (1)
4. a
5. w
6. b
7. e
8. **r** (2)
9. **r** (3)
10. y

There are **3** 'r's in strawberry.
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 101 tokens, 13.7s, 7.4 tok/s</summary>

```
Let's break down the word **"strawberry"** letter by letter:

1. s
2. t
3. **r** (1st)
4. a
5. w
6. b
7. e
8. **r** (2nd)
9. **r** (3rd)
10. y

Counting them step by step, there are exactly **3 r's** in "strawberry".
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 60 tokens, 1.8s, 34.0 tok/s</summary>

```
There are **3** r's in "strawberry".

Let's count them one by one:

- st**r**awbe**r***r**y
- Position 3: r
- Position 8: r
- Position 9: r

Total: **3**
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 2/10, 223 tokens, 28.1s, 7.9 tok/s</summary>

```
Let’s go through the letters of **strawberry** one by one:

1. **s** – not an r  
2. **t** – not an r  
3. **r** – *first* r  
4. **a** – not an r  
5. **w** – not an r  
6. **b** – not an r  
7. **e** – not an r  
8. **r** – *second* r  
9. **r** – *third* r  
10. **y** – not an r  

Counting the r’s we identified: **1 (first) + 1 (second) + 1 (third) = 3**.

So, the word **strawberry** contains **3 r’s**.
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 182 tokens, 7.1s, 25.7 tok/s</summary>

```
Let's break this down step by step.

**Step 1: Write out the word clearly.**  
Word: **strawberry**

**Step 2: Look at each letter one by one:**  

s t r a w b e r r y  

Position of each letter:  
1. s  
2. t  
3. r  
4. a  
5. w  
6. b  
7. e  
8. r  
9. r  
10. y

**Step 3: Count the r’s.**  
- Position 3: r  
- Position 8: r  
- Position 9: r  

That's **3** r’s.

**Step 4: Double-check spelling.**  
Yes, “strawberry” has 3 r's.

**Final answer:** There are **3 r's** in "strawberry".
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 170 tokens, 5.9s, 29.0 tok/s</summary>

```
# Counting the R's in "Strawberry"

Let me go through it letter by letter:

**s - t - r - a - w - b - e - r - r - y**

1. **s** — not an r
2. **t** — not an r
3. **r** — ✅ r #1
4. **a** — not an r
5. **w** — not an r
6. **b** — not an r
7. **e** — not an r
8. **r** — ✅ r #2
9. **r** — ✅ r #3
10. **y** — not an r

---

**There are 3 r's in "strawberry."** 🍓
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 199 tokens, 1.1s, 184.2 tok/s</summary>

```
Let's count the 'r's in the word 'strawberry' step by step:

1.  **s** - No 'r' here.
2.  **t** - No 'r' here.
3.  **r** - Yes, this is an 'r'. (Count: 1)
4.  **a** - No 'r' here.
5.  **w** - No 'r' here.
6.  **b** - No 'r' here.
7.  **e** - No 'r' here.
8.  **r** - Yes, this is an 'r'. (Count: 2)
9.  **r** - Yes, this is an 'r'. (Count: 3)
10. **y** - No 'r' here.

There are **3** 'r's in the word 'strawberry'.
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 180 tokens, 2.9s, 61.9 tok/s</summary>

```
Let's break this down step by step:

### Step 1: Write the word
The word we're looking at is: **strawberry**

### Step 2: Identify the letters
Let's list the letters in the word:

- **s**
- **t**
- **r**
- **a**
- **w**
- **b**
- **e**
- **r**
- **r**
- **y**

### Step 3: Count the **r** letters
Now, let's count how many **r**s are in the word:

1. **r** (first letter)
2. **r** (sixth letter)
3. **r** (eighth letter)

### Step 4: Final count
There are **3** **r**s in the word **strawberry**.

✅ **Answer: 3**
```
</details>

### WIDGETS

<details><summary><b>gemma-4-31b</b> — score: 10/10, 91 tokens, 2.8s, 32.4 tok/s</summary>

```
It would take **5 minutes**.

**Here is the breakdown:**
If 5 machines make 5 widgets in 5 minutes, it means that **one machine takes 5 minutes to make one widget**.

If you have 100 machines working simultaneously, each machine is still taking 5 minutes to make its own individual widget. Therefore, at the end of those 5 minutes, you will have 100 widgets.
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 124 tokens, 14.9s, 8.3 tok/s</summary>

```
It would take **5 minutes**.

**Here's the reasoning:**
If 5 machines make 5 widgets in 5 minutes, that means each machine is working simultaneously and takes **5 minutes to produce 1 widget**. 

When you scale up to 100 machines making 100 widgets, each machine still only needs to make 1 widget, and they all work at the same time. So, the total time remains **5 minutes**.

*(This is a famous cognitive reflection question designed to catch the intuitive but incorrect answer of 100 minutes!)*
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 82 tokens, 2.4s, 34.6 tok/s</summary>

```
**5 minutes.**

The key insight is that the production rate is consistent per machine: each machine takes 5 minutes to produce 1 widget (since 5 machines produce 5 widgets in 5 minutes). Therefore, 100 machines would each produce 1 widget in the same 5 minutes, for a total of 100 widgets. The number of machines and widgets scaling equally doesn't change the time required.
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 95 tokens, 8.6s, 11.1 tok/s</summary>

```
Each machine works at the same constant rate.  

- 5 machines make 5 widgets in 5 minutes.  
- So each machine makes \( \frac{5\text{ widgets}}{5\text{ machines}} = 1\) widget in 5 minutes.

If we have 100 machines, each still makes 1 widget in 5 minutes, and they can all work simultaneously. Therefore the whole group will finish 100 widgets in the same 5‑minute interval.

**Answer: 5 minutes.**
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 157 tokens, 6.4s, 24.5 tok/s</summary>

```
Let’s break this down.  

- If 5 machines take 5 minutes to make 5 widgets, then **each machine makes 1 widget in 5 minutes**.  
- The production rate per machine is: \( \frac{1 \text{ widget}}{5 \text{ minutes}} \) or \( 0.2 \) widgets per minute.  

Now, if we have 100 machines:  
- Each machine still makes 1 widget in 5 minutes.  
- So in 5 minutes, 100 machines will make 100 widgets.  

There’s no scaling of time needed because machines work in parallel—each producing at the same rate.  

So the answer is: **5 minutes**.  

\[
\boxed{5}
\]
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 162 tokens, 8.7s, 18.5 tok/s</summary>

```
# Solving the Widget Problem

Great question! Let me think through this step by step.

## Finding the Rate

If **5 machines** make **5 widgets** in **5 minutes**, that means:

> Each machine makes **1 widget** in **5 minutes**

## Scaling Up

Now with **100 machines**:
- Each machine still makes 1 widget in 5 minutes
- 100 machines working simultaneously = 100 widgets in 5 minutes

## Answer: **5 minutes** ✅

The common trap is to instinctively say "100 minutes" by scaling everything up proportionally. But since we're also increasing the number of machines proportionally (from 5 to 100), the time stays the same!
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 120 tokens, 1.0s, 124.2 tok/s</summary>

```
This is a classic riddle that plays on our assumptions! Here's how to break it down:

*   **Focus on one machine:** If 5 machines make 5 widgets in 5 minutes, that means each individual machine makes 1 widget in 5 minutes.

*   **Scaling up:** If you have 100 machines, and each machine still takes 5 minutes to make one widget, then 100 machines working simultaneously will also take **5 minutes** to make 100 widgets.

The key is that the machines are working in parallel.
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 190 tokens, 3.2s, 59.7 tok/s</summary>

```
Let's break this down step by step.

### Given:
- **5 machines** take **5 minutes** to make **5 widgets**.

### Step 1: Find the rate of production per machine
We are told that **5 machines** make **5 widgets** in **5 minutes**.

So, in **5 minutes**, **5 machines** make **5 widgets**.

That means **1 machine** makes **1 widget** in **5 minutes**.

### Step 2: Apply this to the new scenario
Now we're asked: **How long would it take 100 machines to make 100 widgets?**

From the rate we found:
- **1 machine** makes **1 widget** in **5 minutes**
- So, **100 machines** would make **100 widgets** in **5 minutes** as well.

### ✅ Final Answer:
**5 minutes**.
```
</details>

### CODING

<details><summary><b>gemma-4-31b</b> — score: 10/10, 676 tokens, 12.8s, 52.7 tok/s</summary>

```
To achieve $O(n)$ time complexity, we use a **set** to store the numbers. This allows us to check for the existence of a number in $O(1)$ average time. 

The key to maintaining linear time is ensuring that we only start counting a sequence from its **actual beginning** (i.e., a number $x$ where $x-1$ is not in the set). This prevents the algorithm from redundantly scanning the same sequence multiple times.

Here is the complete implementation:

```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    """
    Finds the length of the longest consecutive elements sequence.
    Time Complexity: O(n)
    Space Complexity: O(n)
    """
    # Convert list to a set for O(1) lookups
    num_set = set(nums)
    longest_streak = 0

    for num in num_set:
        # Check if 'num' is the start of a sequence
        # If num - 1 exists, 'num' is not the start, so we skip it
        if num - 1 not in num_set:
            current_num = num
            current_streak = 1

            # Count how many consecutive numbers follow the start
            while current_num + 1 in num_set:
                current_num += 1
                current_streak += 1

            # Update the global maximum
            longest_streak = max(longest_streak, current_streak)

    return longest_streak

# --- Test Case ---
if __name__ == "__main__":
    test_input = [100, 4, 200, 1, 3, 2]
    result = longest_consecutive_sequence(test_input)
    print(f"Input: {test_input}")...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 486 tokens, 51.6s, 9.4 tok/s</summary>

```
Here's the complete solution with type hints, comments, and a test case:

```python
from typing import List

def longest_consecutive(nums: List[int]) -> int:
    """
    Returns the length of the longest consecutive elements sequence.
    Runs in O(n) time and O(n) space.
    """
    if not nums:
        return 0
        
    num_set = set(nums)
    longest_streak = 0
    
    for num in num_set:
        # Only start counting if this number is the beginning of a sequence
        if num - 1 not in num_set:
            current_num = num
            current_streak = 1
            
            # Expand the sequence forward
            while current_num + 1 in num_set:
                current_num += 1
                current_streak += 1
                
            longest_streak = max(longest_streak, current_streak)
            
    return longest_streak


if __name__ == "__main__":
    # Test case from the prompt
    test_input = [100, 4, 200, 1, 3, 2]
    expected_output = 4
    
    result = longest_consecutive(test_input)
    print(f"Input: {test_input}")
    print(f"Expected: {expected_output} | Got: {result}")
    
    assert result == expected_output, f"Test failed! Expected {expected_output}, got {result}"
    print("✅ Test passed!")
```

### Why this runs in O(n) time:
1. **Set Creation**: `set(nums)` takes O(n) time.
2. **Outer Loop**: Iterates through each unique number exactly once: O(n).
3. **Inner `while` Loop**: Only triggers when `num - 1` is **not** in the set (i...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 381 tokens, 4.1s, 92.0 tok/s</summary>

```
**Solution:**

```python
from typing import List


def longest_consecutive(nums: List[int]) -> int:
    """
    Returns the length of the longest consecutive elements sequence.
    Runs in O(n) time using a set for O(1) lookups.
    """
    if not nums:
        return 0
    
    num_set = set(nums)
    max_length = 1
    
    for num in nums:
        # Only start a sequence if it's the beginning (no predecessor)
        if num - 1 not in num_set:
            current_length = 1
            current = num
            
            # Count consecutive numbers
            while current + 1 in num_set:
                current += 1
                current_length += 1
            
            max_length = max(max_length, current_length)
    
    return max_length


# Test case
if __name__ == "__main__":
    test_input = [100, 4, 200, 1, 3, 2]
    result = longest_consecutive(test_input)
    print(f"Input: {test_input}")
    print(f"Output: {result}")  # Expected: 4
    assert result == 4, "Test case failed"
```

**Explanation:**

This solution achieves O(n) time complexity by:
1. Converting the list to a set for O(1) lookups
2. Only starting a sequence count when we find a number that has no predecessor (`num - 1 not in num_set`)
3. Counting consecutive numbers by checking `current + 1` in the set

This ensures each number is visited at most twice (once in the outer loop, once in the inner while loop), resulting in linear time complexity.

**Test Output:**
```
Input: [100, 4, 200, 1, ...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 635 tokens, 28.3s, 22.4 tok/s</summary>

```
Here’s a compact, O(n) solution that uses a `set` for O(1) membership checks.  
The idea is simple: for each number that could be the **start** of a run (i.e., `num‑1` is not in the set), we walk forward counting the consecutive elements.

```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    """
    Return the length of the longest consecutive elements sequence.

    The algorithm runs in O(n) time:
    * Converting the list to a set gives O(n) membership tests.
    * Each number is visited at most twice (once as a possible start,
      once while walking a sequence), so the total work is linear.

    Parameters
    ----------
    nums : List[int]
        List of integers (may contain duplicates – they are ignored).

    Returns
    -------
    int
        Length of the longest consecutive run.
        Returns 0 for an empty input.
    """
    if not nums:
        return 0

    # O(n) space for the set
    num_set = set(nums)
    longest = 0

    for num in num_set:
        # Only start counting if `num` is the beginning of a sequence
        if num - 1 not in num_set:
            current = num
            streak = 1
            while current + 1 in num_set:
                current += 1
                streak += 1
            longest = max(longest, streak)

    return longest


# ----------------------------------------------------------------------
# Simple test harness
# ------------------------------------------------------------...
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 1001 tokens, 47.8s, 20.9 tok/s</summary>

```
Here's a Python function that solves this problem in O(n) time:

```python
from typing import List

def longest_consecutive(nums: List[int]) -> int:
    """
    Returns the length of the longest consecutive elements sequence.
    
    Args:
        nums: List of integers
        
    Returns:
        Length of the longest consecutive sequence
    """
    if not nums:
        return 0
    
    # Convert to set for O(1) lookups
    num_set = set(nums)
    max_length = 0
    
    for num in num_set:
        # Only start counting from the beginning of a sequence
        if num - 1 not in num_set:
            current_num = num
            current_length = 1
            
            # Count consecutive numbers
            while current_num + 1 in num_set:
                current_num += 1
                current_length += 1
            
            # Update max length
            max_length = max(max_length, current_length)
    
    return max_length


# Test case
def test_longest_consecutive():
    """Test the function with various cases."""
    
    # Test case from the example
    test_nums = [100, 4, 200, 1, 3, 2]
    result = longest_consecutive(test_nums)
    print(f"Input: {test_nums}")
    print(f"Result: {result}")
    print(f"Expected: 4")
    print(f"Test passed: {result == 4}")
    print()
    
    # Additional test cases
    test_cases = [
        ([], 0),  # Empty list
        ([5], 1),  # Single element
        ([1, 2, 3, 4, 5], 5),  # Already consecutive
        ([5,...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 784 tokens, 17.8s, 44.1 tok/s</summary>

```
```python
from typing import List

def longest_consecutive(nums: List[int]) -> int:
    """
    Find the length of the longest consecutive elements sequence.
    
    Args:
        nums: List of integers
        
    Returns:
        Length of the longest consecutive sequence
        
    Time Complexity: O(n)
    Space Complexity: O(n)
    """
    if not nums:
        return 0
    
    # Use a set for O(1) lookups
    num_set = set(nums)
    max_length = 0
    
    for num in num_set:
        # Only start counting from the beginning of a sequence
        # (i.e., when num-1 is not in the set)
        if num - 1 not in num_set:
            current_num = num
            current_length = 1
            
            # Count consecutive numbers
            while current_num + 1 in num_set:
                current_num += 1
                current_length += 1
            
            max_length = max(max_length, current_length)
    
    return max_length


# Test case
if __name__ == "__main__":
    # Test the function
    test_cases = [
        ([100, 4, 200, 1, 3, 2], 4),  # Example from the problem
        ([0, 3, 7, 2, 5, 8, 4, 6, 0, 1], 9),  # Sequence from 0 to 8
        ([], 0),  # Empty list
        ([1], 1),  # Single element
        ([1, 2, 0, 1], 3),  # Sequence [0, 1, 2]
        ([9, 1, 4, 7, 3, -1, 0, 5, 8, -2, 6], 7),  # Sequence from -2 to 5
    ]
    
    for i, (nums, expected) in enumerate(test_cases):
        result = longest_consecutive(nums)
        print(f"Test ...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 1455 tokens, 3.7s, 394.7 tok/s</summary>

```
```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    """
    Finds the length of the longest consecutive elements sequence in a list of integers.

    Args:
        nums: A list of integers.

    Returns:
        The length of the longest consecutive sequence.
    """
    if not nums:
        return 0

    num_set = set(nums)
    longest_streak = 0

    for num in num_set:
        # Check if the current number is the start of a sequence
        # A number is the start of a sequence if num - 1 is not in the set
        if num - 1 not in num_set:
            current_num = num
            current_streak = 1

            # While the next consecutive number is in the set, extend the streak
            while current_num + 1 in num_set:
                current_num += 1
                current_streak += 1

            # Update the longest streak found so far
            longest_streak = max(longest_streak, current_streak)

    return longest_streak

# Test case
test_input = [100, 4, 200, 1, 3, 2]
expected_output = 4
actual_output = longest_consecutive_sequence(test_input)

print(f"Input: {test_input}")
print(f"Expected Output: {expected_output}")
print(f"Actual Output: {actual_output}")

assert actual_output == expected_output, f"Test failed: Expected {expected_output}, but got {actual_output}"
print("Test passed!")

test_input_empty = []
expected_output_empty = 0
actual_output_empty = longest_consecutive_sequence(test_input_empty)
print(f"...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 441 tokens, 7.1s, 61.8 tok/s</summary>

```
To find the **length of the longest consecutive sequence** in a list of integers in **O(n)** time, we can use a **set** to store the elements for O(1) lookups. The key idea is to check for the **start of a sequence** (i.e., a number that is one less than another in the set), and then count the length of the consecutive sequence from that start.

Here's the implementation with **type hints** and a **test case**:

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

            # Extend the sequence as long as consecutive numbers exist
            while current_num + 1 in num_set:
                current_num += 1
                current_length += 1

            max_length = max(max_length, current_length)

    return max_length

# Test case
if __name__ == "__main__":
    test_input = [100, 4, 200, 1, 3, 2]
    result = longest_consecutive_sequence(test_input)
    print(f"Longest consecutive sequence length: {result}")
```

### Explanation:
- **Time Complexity**: O(n), because we process each number in the set once.
- **Space Complexity**: O(n), due to the set storing all elements.
- **Key Insight**: We only need to check for the **start** of a sequence (i.e., a number that is not one less than another in the set), and then count ...
```
</details>

### HAIKU

<details><summary><b>gemma-4-31b</b> — score: 10/10, 22 tokens, 1.2s, 18.5 tok/s</summary>

```
Code flows line by line,
Logic turns to living art,
Bug found, fixed, deploy.
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 20 tokens, 74.1s, 0.3 tok/s</summary>

```
Syntax fills the screen
Lines of logic start to run
Errors fade away
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 16 tokens, 0.8s, 19.0 tok/s</summary>

```
Code whispers softly  
Bugs dance in the silent night  
Dawn brings working build
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 151 tokens, 18.1s, 8.3 tok/s</summary>

```
Code whispers in night  
Logic builds bridges of light  
Bugs fade with dawn's light
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 22 tokens, 3.0s, 7.3 tok/s</summary>

```
Code on the screen glows,
A bug hides in logic's maze,
Silent keys type fast.
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 20 tokens, 9.3s, 2.2 tok/s</summary>

```
Logic weaves through code  
Algorithms take shape in mind  
Silent machine speaks
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 20 tokens, 0.5s, 36.9 tok/s</summary>

```
Logic takes its form,
Lines of code, a digital dance,
World begins to hum.
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 23 tokens, 0.6s, 36.4 tok/s</summary>

```
Beneath the code's glow,  
A silent rhythm hums—  
Debugging in the night.
```
</details>

### BAT_BALL

<details><summary><b>gemma-4-31b</b> — score: 10/10, 83 tokens, 2.0s, 41.3 tok/s</summary>

```
The ball costs **$0.05** (5 cents).

**Here is the breakdown:**
If the ball costs $0.05 and the bat costs $1.00 more than the ball, the bat must cost $1.05.

$1.05 (bat) + $0.05 (ball) = **$1.10 total.**
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 254 tokens, 18.7s, 13.6 tok/s</summary>

```
The ball costs **$0.05** (5 cents).

**Here's the step-by-step reasoning:**
Let the cost of the ball = `x`
Then the cost of the bat = `x + $1.00`

Together they cost $1.10:
`x + (x + $1.00) = $1.10`
`2x + $1.00 = $1.10`
`2x = $0.10`
`x = $0.05`

**Check:** 
Ball = $0.05
Bat = $0.05 + $1.00 = $1.05
Total = $0.05 + $1.05 = $1.10 ✓
Difference = $1.05 - $0.05 = $1.00 ✓

*(Note: The intuitive guess of $0.10 is a common trap. If the ball were $0.10, the bat would be $1.10, making the total $1.20, which contradicts the given total.)*
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 191 tokens, 3.0s, 63.0 tok/s</summary>

```
The ball costs **$0.05** (5 cents).

**Explanation**:  
Let the cost of the ball be \( x \) dollars.  
Then the bat costs \( x + 1.00 \) dollars.  

Their total is $1.10:  
\[ x + (x + 1.00) = 1.10 \]  
\[ 2x + 1 = 1.10 \]  
\[ 2x = 0.10 \]  
\[ x = 0.05 \]

So the ball is 5 cents, and the bat is $1.05. (5¢ + $1.05 = $1.10, and the bat is exactly $1 more than the ball.)

The common intuitive mistake is to think the ball costs 10 cents, but that would make the bat $1.10, for a total of $1.20 — which is too much.
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 215 tokens, 9.5s, 22.6 tok/s</summary>

```
Let the cost of the ball be \(x\) dollars.  
Then the bat costs $1.00 more than the ball, so the bat costs \(x + 1.00\) dollars.

The total price is given as $1.10:

\[
x + (x + 1.00) = 1.10.
\]

Combine the \(x\) terms:

\[
2x + 1.00 = 1.10.
\]

Subtract $1.00 from both sides:

\[
2x = 0.10.
\]

Divide by 2:

\[
x = 0.05.
\]

So the ball costs **\$0.05** (5 cents).  

*(A common mistake is to think the bat costs $1.00 and the ball $0.10, but that would make the total $1.20, not $1.10.)*
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 191 tokens, 7.2s, 26.5 tok/s</summary>

```
Let's go step by step.

Let the cost of the ball be \( x \) dollars.  
The bat costs \( \$1.00 \) more than the ball, so the bat costs \( x + 1.00 \) dollars.

They cost \( \$1.10 \) in total:  
\[
x + (x + 1.00) = 1.10
\]
\[
2x + 1.00 = 1.10
\]
\[
2x = 0.10
\]
\[
x = 0.05
\]

So the ball costs **$0.05**.

A quick check:  
Ball: $0.05  
Bat: $1.05 (which is $1.00 more than the ball)  
Total: $0.05 + $1.05 = $1.10 ✅

**Answer:** $0.05 or 5 cents.
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 264 tokens, 13.3s, 19.9 tok/s</summary>

```
# The Bat and Ball Problem

This is a classic brain teaser! Let me work through it step by step.

**Let's call the ball's cost = x**

- The bat costs $1.00 **more** than the ball → bat = x + $1.00
- Together they cost $1.10

**Setting up the equation:**
$$x + (x + 1.00) = 1.10$$
$$2x + 1.00 = 1.10$$
$$2x = 0.10$$
$$x = 0.05$$

## The ball costs **$0.05 (5 cents)**

**Verification:**
- Ball: $0.05
- Bat: $0.05 + $1.00 = $1.05
- Total: $0.05 + $1.05 = **$1.10** ✓

---

The trick is that our intuition wants to say 10 cents, but if the ball were 10 cents, the bat would be $1.10, making the total $1.20 — not $1.10! 😊
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 251 tokens, 1.6s, 156.3 tok/s</summary>

```
This is a classic riddle designed to make you think quickly and potentially jump to the wrong conclusion!

Here's how to solve it:

Let:
* **B** be the cost of the bat
* **X** be the cost of the ball

We know two things:
1. **B + X = $1.10** (The total cost)
2. **B = X + $1.00** (The bat costs $1.00 more than the ball)

Now, we can substitute the second equation into the first one:

(X + $1.00) + X = $1.10

Combine the 'X' terms:
2X + $1.00 = $1.10

Now, subtract $1.00 from both sides:
2X = $1.10 - $1.00
2X = $0.10

Finally, divide by 2 to find the cost of the ball:
X = $0.10 / 2
**X = $0.05**

So, the ball costs **$0.05** (5 cents).
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 442 tokens, 7.0s, 62.8 tok/s</summary>

```
Let's break down the problem step by step to write a Python function that solves it.

### Problem Summary:

- A **bat** and a **ball** together cost **$1.10**.
- The **bat** costs **$1.00 more** than the **ball**.
- We are to find the **cost of the ball**.

---

### Step-by-step Solution:

Let:
- `ball_cost = x`
- Then `bat_cost = x + 1.00`

From the total cost:
```
ball_cost + bat_cost = 1.10
```

Substitute `bat_cost`:
```
x + (x + 1.00) = 1.10
```

Simplify:
```
2x + 1.00 = 1.10
```

Subtract 1.00 from both sides:
```
2x = 0.10
```

Divide by 2:
```
x = 0.05
```

So, the **ball costs $0.05**.

---

### Python Function:

```python
def cost_of_ball():
    # Total cost of bat and ball
    total_cost = 1.10
    # Bat costs $1.00 more than the ball
    bat_cost = ball_cost + 1.00

    # Equation: ball_cost + bat_cost = total_cost
    # So: ball_cost + (ball_cost + 1.00) = total_cost
    # => 2 * ball_cost + 1.00 = total_cost
    # => 2 * ball_cost = total_cost - 1.00
    # => ball_cost = (total_cost - 1.00) / 2

    ball_cost = (total_cost - 1.00) / 2
    return ball_cost

# Example usage:
print(cost_of_ball())  # Output: 0.05
```

---

### Final Answer:

The **ball costs $0.05**.
```
</details>

### TRUTH_LIAR

<details><summary><b>gemma-4-31b</b> — score: 10/10, 320 tokens, 7.3s, 44.1 tok/s</summary>

```
To determine who is who, we need to test both possible scenarios.

### Scenario 1: Assume A is the Truth-Teller
*   If **A is the truth-teller**, then everything A says must be true.
*   A says: *"B would tell you that I am the liar."*
*   Since A is telling the truth, B must actually say that A is the liar.
*   Now look at B: In this scenario, B must be the **liar**.
*   Would a liar (B) say that the truth-teller (A) is a liar? **Yes.**
*   **Result:** This scenario is logically consistent.

### Scenario 2: Assume A is the Liar
*   If **A is the liar**, then everything A says must be a lie.
*   A says: *"B would tell you that I am the liar."*
*   Since A is lying, the opposite must be true: B would actually tell you that A is the **truth-teller**.
*   Now look at B: In this scenario, B must be the **truth-teller**.
*   Would a truth-teller (B) say that the liar (A) is a truth-teller? **No.**
*   **Result:** This scenario creates a logical contradiction.

### Conclusion
Because Scenario 2 is impossible, Scenario 1 must be correct.

*   **A is the Truth-Teller**
*   **B is the Liar**
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 409 tokens, 41.4s, 9.9 tok/s</summary>

```
Here is the step-by-step logical breakdown:

**Step 1: Identify the two possible scenarios**
Since one person always tells the truth and the other always lies, there are only two possibilities:
- **Scenario 1:** A is the truth-teller, B is the liar.
- **Scenario 2:** A is the liar, B is the truth-teller.

**Step 2: Test Scenario 1 (A = Truth-teller, B = Liar)**
- If A tells the truth, then A's statement *"B would tell you that I am the liar"* must be **true**.
- This means B would indeed claim that A is the liar.
- Let's verify if B (the liar) would actually say that: The truth is that A is the truth-teller. Since B always lies, if asked about A's identity, B would falsely claim "A is the liar."
- This perfectly matches A's statement. **Scenario 1 is logically consistent.**

**Step 3: Test Scenario 2 (A = Liar, B = Truth-teller)**
- If A lies, then A's statement *"B would tell you that I am the liar"* must be **false**.
- This means B would **not** say that A is the liar.
- Let's verify what B (the truth-teller) would actually say: The truth is that A really is the liar. Since B always tells the truth, B would honestly say "A is the liar."
- But this means B *would* say A is the liar, making A's original statement **true**. However, we assumed A is a liar, so A cannot make a true statement. **Scenario 2 leads to a contradiction.**

**Step 4: Conclusion**
Only Scenario 1 holds up without contradiction. Therefore:
- **A is the truth-teller**
- **B is the liar**
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 410 tokens, 3.6s, 115.2 tok/s</summary>

```
**B is the truth-teller. A is the liar.**

### Step-by-step reasoning:

We have two people: A and B.  
- Exactly one always tells the truth.  
- Exactly one always lies.  
We don't know who is who.  

A makes the following statement:  
**"B would tell you that I (A) am the liar."**

We will consider the two possible cases.

#### Case 1: Assume A is the truth-teller (so B is the liar)
- If A is telling the truth, then what he says is true: B *would* indeed say that A is the liar.
- But B is the liar in this case. If B were asked "Is A the liar?", the true answer is **No** (because we assumed A tells the truth).  
- Since B lies, B would *not* say "No". B would instead say **Yes** — i.e., B *would* say that A is the liar.
- This matches what A claimed. So this case is **consistent**.

#### Case 2: Assume A is the liar (so B is the truth-teller)
- If A is lying, then what he says is false. That means the opposite is true: B would **not** say that A is the liar.
- But B is the truth-teller in this case. If B were asked "Is A the liar?", the true answer is **Yes** (because we assumed A lies).  
- Since B tells the truth, B *would* say "Yes" — i.e., B *would* say that A is the liar.
- This directly contradicts what we deduced from A's lie (that B would *not* say A is the liar).  
- Therefore, this case is **impossible**.

The only consistent possibility is **Case 1**: A is the liar, and B is the truth-teller.

### Final Answer
- **Truth-teller**: B  
- **Liar**: A
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 533 tokens, 29.3s, 18.2 tok/s</summary>

```
**Answer:**  
- **A is the truth‑teller** (always tells the truth).  
- **B is the liar** (always lies).

---

### Step‑by‑step reasoning

1. **Identify the two possible role assignments**  
   There are only two ways to assign the two roles:

   - **Case 1:** A tells the truth, B lies.  
   - **Case 2:** A lies, B tells the truth.

2. **Translate A’s statement**  
   A says: *“B would tell you that I am the liar.”*  
   In other words, A claims that if you asked B “Is A the liar?”, B would answer **yes**.

3. **Check Case 1 (A = truth‑teller, B = liar)**  

   - A’s statement must be **true**.  
   - Since B is a liar, when asked “Is A the liar?” B will lie.  
   - The true fact is “A is **not** the liar” (because A is the truth‑teller).  
   - To lie, B must answer **yes** (“A is the liar”).  
   - This matches exactly what A said.  
   - Hence the situation is **consistent**.

4. **Check Case 2 (A = liar, B = truth‑teller)**  

   - A’s statement must be **false**.  
   - So the claim “B would say that A is the liar” is false; i.e., B would **not** say that A is the liar.  
   - But B is a truth‑teller, so when asked “Is A the liar?” B must tell the truth.  
   - Since A really is the liar, the truthful answer is **yes** (“A is the liar”).  
   - Therefore B *would* say that A is the liar, contradicting the requirement that A’s statement be false.  
   - This case leads to a **contradiction** and is impossible.

5. **Conclusion**  
   Only Case 1 works, so A tells the trut...
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 488 tokens, 16.3s, 30.0 tok/s</summary>

```
Let's break this down step by step.

---

**Step 1: Define possibilities.**  
- Either:  
  (1) A is the truth-teller → then B is the liar.  
  (2) A is the liar → then B is the truth-teller.

---

**Step 2: Interpret A's statement.**  
A says: **"B would tell you that I am the liar."**  

This means: If you asked B *"Is A the liar?"*, B would answer *"Yes"* (i.e., B would claim A is the liar).

So A’s claim is: **B claims A is the liar.**

---

**Step 3: Test case (1) – A is truth-teller.**  
If A tells truth, then B lies.  
Then what B *actually* thinks?  

B is the liar → A is **not** the liar (since A is truth-teller). So in reality, B knows A is truth-teller.  

But B always lies. If someone asks B *"Is A the liar?"*,  
True answer is "No" (A is not liar), but since B lies, B says **"Yes"**.  

So B would indeed claim A is the liar.  
This matches A’s statement *"B would tell you that I am the liar."*  
✅ That is consistent: A’s statement is true when A is truth-teller.

---

**Step 4: Test case (2) – A is liar.**  
If A is liar, then B tells truth.  

Then B knows A is liar (since B tells truth and knows who is who).  
If asked *"Is A the liar?"*, B would truthfully answer **"Yes"**.  

So B would indeed claim A is the liar.  

But then A’s statement *"B would tell you that I am the liar"* is actually true.  
But A is supposed to always lie — here A would be telling truth.  
❌ Contradiction: A cannot be liar if the statement is true.

---

**Step 5: Conclusion.**  
Only...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 1/10, 1 tokens, 181.0s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 3137 tokens, 8.1s, 387.7 tok/s</summary>

```
This is a classic logic puzzle! Here's how to solve it step-by-step:

**The Statement:** A says: "B would tell you that I am the liar."

**The Goal:** Determine who is the truth-teller and who is the liar.

**The Logic:** We need to consider both possibilities for who A is and see if the statement leads to a contradiction or a consistent conclusion.

**Scenario 1: Assume A is the Truth-teller.**

1.  **If A is the truth-teller:** Then everything A says must be true.
2.  **A's statement is:** "B would tell you that I am the liar."
3.  **Since A is telling the truth, this statement must be true.** This means that if you were to ask B, B *would* say that A is the liar.
4.  **Now, consider B's role:** If B is the liar (which he must be if A is the truth-teller, as there's one of each), then B always lies.
5.  **What would a liar (B) say about A being the liar?** If A is *actually* the truth-teller, then the statement "A is the liar" is false. A liar would *lie* about this false statement, meaning they would say the opposite of the truth. So, a liar (B) would say that A is *not* the liar.
6.  **Contradiction:** This contradicts step 3, which stated that B *would* tell you that A is the liar. Therefore, our initial assumption that A is the truth-teller must be wrong.

**Scenario 2: Assume A is the Liar.**

1.  **If A is the liar:** Then everything A says must be false.
2.  **A's statement is:** "B would tell you that I am the liar."
3.  **Since A is lying, this statement must be fa...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 828 tokens, 13.2s, 62.6 tok/s</summary>

```
Let's break this down step by step.

---

### **Problem Summary:**

You are in a **haiku** meeting with **two people**, **A** and **B**. One always tells the truth, and the other always lies. You don't know which is which.

**A says:**
> "B would tell you that I am the liar."

You need to **determine who is the truth-teller and who is the liar**.

---

### **Step-by-Step Reasoning:**

Let’s denote:

- **T** = Truth-teller
- **L** = Liar

We are told that **one person always tells the truth**, and **the other always lies**.

We are given a **statement** from **A**:

> "B would tell you that I am the liar."

We need to determine whether **A is the truth-teller or the liar**, and **B is the truth-teller or the liar**.

---

### **Case 1: Assume A is the Truth-teller**

- If **A is telling the truth**, then **B would tell you that A is the liar**.
- But **B is a liar**, so **B cannot tell the truth**.
- So **B would lie** and say **"A is the liar"**.
- That means **B is lying** when he says **"A is the liar"**.
- So **B is not the liar** — he is **telling the truth**.
- But **B is a liar** by assumption.
- Contradiction.

✅ **So A cannot be the truth-teller.**

---

### **Case 2: Assume A is the Liar**

- If **A is lying**, then **B would not tell you that A is the liar**.
- That means **B is not lying** — **B is telling the truth**.
- So **B is the truth-teller**.
- Since **B is telling the truth**, **B would tell you that A is the liar**.
- That matches our assumption: **A is t...
```
</details>

### SQL_INJECTION

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1252 tokens, 30.2s, 41.4 tok/s</summary>

```
To implement a secure login handler, you must never store passwords in plain text. This example uses `Werkzeug` (which comes bundled with Flask) for secure password hashing and `Flask-Limiter` to prevent brute-force attacks.

### Prerequisites
You will need to install these packages:
```bash
pip install Flask Flask-Limiter
```

### Complete Implementation

```python
import sqlite3
from flask import Flask, request, jsonify, session
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.security import check_password_hash, generate_password_hash
import secrets

app = Flask(__name__)
app.secret_key = secrets.token_hex(32) # Secure random key for sessions

# 1. Brute Force Protection: Limit login attempts to 5 per minute per IP
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["200 per day", "50 per hour"],
    storage_uri="memory://",
)

DATABASE = 'users.db'

def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row # Allows accessing columns by name
    return conn

@app.route('/login', methods=['POST'])
@limiter.limit("5 per minute") # Strict limit for the login endpoint
def login():
    data = request.get_json()
    
    if not data or 'username' not in data or 'password' not in data:
        return jsonify({"error": "Missing username or password"}), 400

    username = data.get('username')
    password = data.get('password')

    conn = get_db_connection()
    try:
  ...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 1355 tokens, 122.6s, 11.1 tok/s</summary>

```
Here's a production-minded Flask route handler that addresses all your security requirements. It includes a thread-safe rate limiter, parameterized queries, and constant-time password verification.

```python
import sqlite3
import time
import threading
from flask import Flask, request, jsonify
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Brute-Force Protection: Thread-safe in-memory rate limiter
# NOTE: For production, replace with Flask-Limiter + Redis/Memcached
# ---------------------------------------------------------------------------
class RateLimiter:
    def __init__(self, max_attempts=5, lockout_seconds=300):
        self.max_attempts = max_attempts
        self.lockout_seconds = lockout_seconds
        self._attempts = {}
        self._lock = threading.Lock()

    def is_blocked(self, identifier: str) -> bool:
        with self._lock:
            if identifier in self._attempts:
                attempts, last_time = self._attempts[identifier]
                if attempts >= self.max_attempts:
                    if time.time() - last_time < self.lockout_seconds:
                        return True
                    # Lockout expired: reset counter
                    self._attempts[identifier] = (0, time.time())
            return False

    def record_attempt(self, identifier: str) -> None:
        with self._lock:
            now = ...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 1247 tokens, 11.2s, 111.1 tok/s</summary>

```
**Here's a secure Flask login route handler with protections against SQL injection, timing attacks, and brute force:**

```python
from flask import Blueprint, request, jsonify, current_app
import sqlite3
import hashlib
import hmac
import time
from functools import wraps
from datetime import datetime, timedelta
import os

# Create blueprint
auth_bp = Blueprint('auth', __name__)

# In-memory brute force protection (use Redis in production)
login_attempts = {}
LOCKOUT_TIME = 300  # 5 minutes
MAX_ATTEMPTS = 5

def get_db_connection():
    conn = sqlite3.connect('users.db')
    conn.row_factory = sqlite3.Row
    return conn

def constant_time_compare(val1, val2):
    """Compare two strings in constant time to prevent timing attacks."""
    if len(val1) != len(val2):
        return False
    return hmac.compare_digest(val1.encode('utf-8'), val2.encode('utf-8'))

def is_account_locked(username):
    """Check if account is locked due to too many failed attempts."""
    if username in login_attempts:
        attempts, lockout_time = login_attempts[username]
        if lockout_time and datetime.now() < lockout_time:
            return True
        if lockout_time and datetime.now() >= lockout_time:
            # Reset after lockout period
            del login_attempts[username]
    return False

def record_login_attempt(username, success):
    """Record login attempt for brute force protection."""
    now = datetime.now()
    
    if username not in login_attempts:
        login_attem...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 1335 tokens, 67.7s, 19.7 tok/s</summary>

```
Below is a **stand‑alone Flask route** that implements a secure login endpoint.  
It demonstrates every security best‑practice you asked for:

| Threat | Mitigation used |
|--------|-------------------|
| **SQL injection** | Parameterised `?` placeholders (`sqlite3.execute`) |
| **Timing‑attack / user‑enumeration** | *Constant‑time* password comparison (bcrypt) **and** a dummy hash for missing accounts |
| **Brute‑force** | In‑memory rate‑limit (max 5 attempts per 5 minutes) + 429 response |
| **Credential storage** | Passwords stored as **bcrypt** hashes (slow, salted) |
| **Session security** | `Flask.secret_key` from env, HTTP‑Only cookie, HTTPS in production |

```python
# --------------------------------------------------------------
#  login.py
# --------------------------------------------------------------
import os
import time
import sqlite3
from flask import Flask, request, jsonify, session
import bcrypt
import hmac

app = Flask(__name__)

# ------------------------------------------------------
# 1️⃣  Application configuration
# ------------------------------------------------------
# In production load this from an environment variable!
app.secret_key = os.environ.get("SECRET_KEY", os.urandom(32))

# ---------- Brute‑force protection ----------
MAX_LOGIN_ATTEMPTS = 5          # lock after this many fails
LOGIN_ATTEMPT_WINDOW = 300      # 5‑minute sliding window (seconds)

# In‑memory store: { ip: [timestamp, …] }
_login_attempts = {}

def _is_rate_limited(ip: str)...
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 2909 tokens, 118.7s, 24.5 tok/s</summary>

```
Here's a secure Flask route handler for POST `/login` with protection against SQL injection, timing attacks, and brute force:

```python
import sqlite3
import hashlib
import secrets
import time
from datetime import datetime, timedelta
from functools import wraps
from flask import Flask, request, jsonify, make_response
import hmac
import os

app = Flask(__name__)

# Configuration
MAX_LOGIN_ATTEMPTS = 5
LOCKOUT_DURATION = 15 * 60  # 15 minutes in seconds
FAILED_LOGIN_WINDOW = 5 * 60  # 5 minutes window for counting attempts
SECRET_KEY = os.environ.get('SECRET_KEY', secrets.token_hex(32))
DB_PATH = 'users.db'

# Initialize database with proper schema
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Failed login attempts table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS failed_logins (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            ip_address TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (username) REFERENCES users(username)
        )
    ''')
    
    # Login lockouts table
    cursor.execute('''
        CR...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 2159 tokens, 65.5s, 32.9 tok/s</summary>

```
Here's a secure Flask login route with protection against SQL injection, timing attacks, and brute force:

```python
from flask import Flask, request, jsonify, session
import sqlite3
import hashlib
import hmac
import time
import os
from datetime import datetime, timedelta
from collections import defaultdict
import threading

app = Flask(__name__)
app.secret_key = os.urandom(32)  # For session management

# Simple in-memory rate limiter (for production, use Redis or similar)
login_attempts = defaultdict(list)
MAX_ATTEMPTS = 5
LOCKOUT_TIME = timedelta(minutes=15)

def constant_time_compare(a, b):
    """Compare two strings in constant time to prevent timing attacks"""
    return hmac.compare_digest(a.encode('utf-8'), b.encode('utf-8'))

def get_db_connection():
    """Create a database connection"""
    conn = sqlite3.connect('users.db')
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize the database with a users table"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create users table if it doesn't exist
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            failed_attempts INTEGER DEFAULT 0,
            last_failed_attempt TIMESTAMP,
            account_locked_until TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()
...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 3427 tokens, 10.2s, 336.7 tok/s</summary>

```
```python
import sqlite3
from flask import Flask, request, jsonify
from werkzeug.security import check_password_hash, generate_password_hash
import time

app = Flask(__name__)

# --- Database Setup (for demonstration purposes) ---
# In a real application, you'd manage your database more robustly.
DATABASE = 'users.db'

def init_db():
    with app.app_context():
        db = get_db()
        with app.open_resource('schema.sql', mode='r') as f:
            db.cursor().executescript(f.read())
        db.commit()

def get_db():
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = sqlite3.connect(DATABASE)
    return db

@app.teardown_appcontext
def close_db(error):
    db = getattr(g, '_database', None)
    if db is not None:
        db.close()

# Create the database and a dummy user if it doesn't exist
try:
    init_db()
    db = get_db()
    # Check if the 'users' table is empty
    cursor = db.execute("SELECT COUNT(*) FROM users")
    if cursor.fetchone()[0] == 0:
        # Add a dummy user for testing
        hashed_password = generate_password_hash("password123")
        db.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)", ("testuser", hashed_password))
        db.commit()
        print("Dummy user 'testuser' with password 'password123' created for demonstration.")
except sqlite3.OperationalError:
    print("Database already initialized or schema.sql not found. Skipping dummy user creation.")
except Exception as e:
    print...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 7/10, 1218 tokens, 19.2s, 63.5 tok/s</summary>

```
Here's a **Python Flask route handler** for a **POST /login** endpoint that **safely authenticates a user** against a **SQLite database**. It includes **protection against SQL injection**, **timing attacks**, and **brute force** using **parameterized queries** and **rate limiting**.

---

### ✅ Key Features:
- **Parameterized queries** (to prevent SQL injection)
- **Rate limiting** (to prevent brute force)
- **Time-based protection** (to prevent timing attacks)
- **SQLite database** with a `users` table

---

## 📁 Database Schema (SQLite)

```sql
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL
);
```

---

## 🧠 Flask App with Login Endpoint

```python
from flask import Flask, request, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import time
import sqlite3

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///site.db'
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['LIMITER_KEY'] = 'limit-key'

db = SQLAlchemy(app)
limiter = Limiter(app, key_func=get_remote_address)

# Sample data (in a real app, this would be loaded from the DB)
# You can also use Flask-Limiter to track login attempts
# For brevity, we'll use a simple dictionary for demo

# In a real app, this would be loaded from the DB
users = {
    1: {'username': 'admin', 'password': 'admin123'},
    2: {'username': 'user1', 'pa...
```
</details>

### CODING_PARSER

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1140 tokens, 25.5s, 44.6 tok/s</summary>

```
Here is the complete implementation. To handle these requirements, the function uses a **State Machine** approach, tracking whether the parser is currently "inside" a quoted field or "outside" one.

```python
from typing import List

def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    """
    Parses a single CSV line into a list of strings without using the csv module.
    Handles quoted fields, escaped quotes (""), and empty fields.
    """
    result = []
    current_field = []
    in_quotes = False
    i = 0
    
    # Remove trailing newline characters common in file reading
    line = line.rstrip('\r\n')
    
    while i < len(line):
        char = line[i]
        
        if in_quotes:
            # Check for escaped quotes (double double-quotes "")
            if char == '"' and i + 1 < len(line) and line[i+1] == '"':
                current_field.append('"')
                i += 1  # Skip the second quote
            # Check for closing quote
            elif char == '"':
                in_quotes = False
            else:
                # Everything inside quotes is literal, including delimiters and whitespace
                current_field.append(char)
        else:
            # Start of a quoted field
            if char == '"':
                in_quotes = True
            # Field delimiter reached
            elif char == delimiter:
                result.append("".join(current_field))
                current_field = []
            # Regular cha...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 924 tokens, 137.6s, 6.7 tok/s</summary>

```
Here's a complete, from-scratch implementation using a character-by-character state machine, along with comprehensive test cases.

```python
from typing import List

def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    """
    Parses a single CSV line into a list of fields.
    Handles quoted fields, escaped quotes, empty fields, and whitespace preservation.
    """
    fields = []
    current_field = []
    in_quotes = False
    i = 0
    n = len(line)

    while i < n:
        char = line[i]
        
        if in_quotes:
            if char == '"':
                # Check for escaped quote (double quote inside quoted field)
                if i + 1 < n and line[i+1] == '"':
                    current_field.append('"')
                    i += 2  # Skip both quotes
                else:
                    # End of quoted field
                    in_quotes = False
                    i += 1
            else:
                current_field.append(char)
                i += 1
        else:
            if char == delimiter:
                # Field boundary reached
                fields.append(''.join(current_field))
                current_field = []
                i += 1
            elif char == '"':
                # Start of quoted field (RFC 4180: quotes must be at field start)
                if len(current_field) == 0:
                    in_quotes = True
                    i += 1
                else:
                    # Treat as literal character...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 851 tokens, 8.1s, 105.2 tok/s</summary>

```
**Solution**

```python
from typing import List


def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    """
    A from-scratch CSV line parser that correctly handles:
      - quoted fields containing the delimiter
      - escaped quotes ("" inside a quoted field)
      - empty fields
      - whitespace inside quotes (preserved)
    """
    if not line:
        return ['']

    fields: List[str] = []
    i = 0
    n = len(line)
    
    while i < n:
        # Start of a new field
        if line[i] == '"':
            # Quoted field
            i += 1  # skip opening quote
            field = []
            while i < n:
                if line[i] == '"':
                    if i + 1 < n and line[i + 1] == '"':
                        # Escaped quote
                        field.append('"')
                        i += 2
                    else:
                        # End of quoted field
                        i += 1
                        break
                else:
                    field.append(line[i])
                    i += 1
            fields.append(''.join(field))
        else:
            # Unquoted field - read until delimiter or end
            start = i
            while i < n and line[i] != delimiter:
                i += 1
            field = line[start:i]
            fields.append(field)
        
        # Skip delimiter if present
        if i < n and line[i] == delimiter:
            i += 1
        # If we ended on a delimiter with no...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 1/10, 0 tokens, 259.8s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 1759 tokens, 59.4s, 29.6 tok/s</summary>

```
Here's a Python function that implements a CSV parser from scratch, handling the specified requirements:

```python
from typing import List

def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    """
    Parse a CSV line into a list of fields.
    
    Args:
        line: The CSV line to parse
        delimiter: Field delimiter (default: ',')
    
    Returns:
        List of parsed fields
    """
    fields = []
    current_field = []
    in_quotes = False
    i = 0
    
    while i < len(line):
        char = line[i]
        
        if char == '"':
            if in_quotes:
                # Check if next character is also a quote (escaped quote)
                if i + 1 < len(line) and line[i + 1] == '"':
                    current_field.append('"')
                    i += 1  # Skip the next quote
                else:
                    in_quotes = False
            else:
                # Check if this is the start of a quoted field
                # Only start quotes if at beginning of field or after delimiter
                if len(current_field) == 0 or (i > 0 and line[i-1] == delimiter):
                    in_quotes = True
                else:
                    current_field.append(char)
        elif char == delimiter and not in_quotes:
            # End of field
            fields.append(''.join(current_field))
            current_field = []
        else:
            current_field.append(char)
        
        i += 1
    
    # Add the last fi...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 1/10, 3 tokens, 170.0s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 1342 tokens, 5.5s, 244.5 tok/s</summary>

```
```python
from typing import List

def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    """
    Parses a single line of CSV data, handling quoted fields, escaped quotes,
    empty fields, and whitespace within quotes.

    Args:
        line: The string representing a single CSV line.
        delimiter: The character used to separate fields. Defaults to ','.

    Returns:
        A list of strings, where each string is a parsed field.
    """
    fields = []
    current_field = []
    in_quotes = False
    i = 0
    n = len(line)

    while i < n:
        char = line[i]

        if char == '"':
            if in_quotes:
                # Check for escaped quote (double quote inside quoted field)
                if i + 1 < n and line[i + 1] == '"':
                    current_field.append('"')
                    i += 1  # Skip the second quote
                else:
                    in_quotes = False  # End of quoted field
            else:
                in_quotes = True  # Start of quoted field
        elif char == delimiter and not in_quotes:
            # End of a field
            fields.append("".join(current_field))
            current_field = []
        else:
            current_field.append(char)
        i += 1

    # Add the last field
    fields.append("".join(current_field))

    # Post-processing to handle whitespace within quotes and remove outer quotes
    processed_fields = []
    for field in fields:
        if field.startswith('"') and fi...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1059 tokens, 16.7s, 63.2 tok/s</summary>

```
Here's a Python function that **correctly parses a CSV line** without using the built-in `csv` module. It handles:

1. **Quoted fields** containing the delimiter.
2. **Escaped quotes** (double quote inside a quoted field).
3. **Empty fields**.
4. **Fields with leading/trailing whitespace inside quotes**.

We'll also include **5 test cases** that cover edge cases.

---

### ✅ Python Function: `parse_csv_line`

```python
from typing import List

def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    """
    Parses a single CSV line from a string, handling quoted fields, escaped quotes,
    empty fields, and whitespace inside quoted fields.

    Args:
        line: The CSV line as a string.
        delimiter: The delimiter used in the line (default is ',').

    Returns:
        A list of parsed fields.
    """
    fields = []
    i = 0
    n = len(line)
    in_quotes = False
    escape = False

    while i < n:
        char = line[i]

        if escape:
            # Handle escaped quote
            if char == '"':
                fields.append('"')
                escape = False
            else:
                fields.append(char)
            i += 1
            continue

        if in_quotes:
            # Handle quoted field
            if char == '"':
                in_quotes = False
            else:
                fields.append(char)
            i += 1
            continue

        if char == '"':
            in_quotes = True
            fields.append('"'...
```
</details>

### CODING_CONCURRENT

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1699 tokens, 32.4s, 52.5 tok/s</summary>

```
Here is a professional implementation of a `RateLimiter` using a **Sliding Window Log** algorithm. This approach ensures precision (unlike Fixed Window) and handles concurrency using a `threading.Lock`.

### Implementation

```python
import time
import threading
from collections import deque
from typing import Dict, List

class RateLimiter:
    """
    A thread-safe rate limiter that implements a sliding window algorithm.
    Allows at most N requests per T seconds on a per-key basis.
    """

    def __init__(self, max_requests: int, window_seconds: float):
        """
        Args:
            max_requests: Maximum number of requests allowed per window.
            window_seconds: The duration of the sliding window in seconds.
        """
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        # Maps key -> deque of timestamps of successful requests
        self._buckets: Dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow_request(self, key: str) -> bool:
        """
        Checks if a request for the given key is allowed.
        
        Args:
            key: A unique identifier for the client/resource.
            
        Returns:
            True if the request is allowed, False otherwise.
        """
        now = time.time()
        
        with self._lock:
            # Initialize bucket for new keys
            if key not in self._buckets:
                self._buckets[key] = deque()
            
     ...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 1779 tokens, 142.9s, 12.4 tok/s</summary>

```
Here's a complete, production-ready implementation with type hints, comprehensive docstrings, and threading-based tests.

```python
import threading
import time
import unittest
from collections import deque
from typing import Dict, Optional, Deque


class RateLimiter:
    """
    A thread-safe rate limiter that enforces per-key request limits.
    
    Allows at most `max_requests` within a sliding window of `window_seconds` 
    for each unique key. Expired timestamps are pruned on access, and a 
    background daemon thread automatically removes completely expired keys 
    to prevent memory leaks.
    """

    def __init__(
        self, 
        max_requests: int, 
        window_seconds: float, 
        auto_cleanup: bool = True,
        cleanup_interval: Optional[float] = None
    ) -> None:
        """
        Initialize the rate limiter.
        
        Args:
            max_requests: Maximum number of requests allowed per window.
            window_seconds: Duration of the sliding window in seconds.
            auto_cleanup: If True, starts a background thread to periodically 
                          remove expired keys.
            cleanup_interval: Seconds between automatic cleanup runs. 
                              Defaults to `window_seconds` if not provided.
        """
        if max_requests <= 0:
            raise ValueError("max_requests must be a positive integer")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be a p...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 1958 tokens, 13.8s, 142.3 tok/s</summary>

```
**Here's a complete, production-ready implementation of a thread-safe, per-key rate limiter with automatic cleanup:**

```python
import time
from collections import defaultdict
from threading import Lock, RLock
from typing import Dict, Any, Optional
import threading


class RateLimiter:
    """
    Thread-safe rate limiter that allows at most N requests per T seconds per key.
    
    Features:
    - Per-key rate limiting (independent counters per key)
    - Thread-safe using RLock
    - Automatic cleanup of expired entries
    - Sliding window implementation using timestamp lists
    """
    
    def __init__(self, max_requests: int, window_seconds: float):
        """
        Initialize the rate limiter.
        
        Args:
            max_requests: Maximum number of requests allowed in the time window
            window_seconds: Time window in seconds
            
        Raises:
            ValueError: If max_requests or window_seconds are invalid
        """
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
            
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = RLock()  # Reentrant lock for thread safety
        self._requests: Dict[Any, list[float]] = defaultdict(list)
        self._last_cleanup = time.time()
        self._cleanup_interval = window_seconds  # Cleanup ...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 0/10, 0 tokens, 248.4s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 3690 tokens, 148.9s, 24.8 tok/s</summary>

```
Here's a comprehensive implementation of a thread-safe `RateLimiter` class with per-key rate limiting and automatic cleanup:

```python
import time
import threading
from collections import defaultdict, deque
from typing import Dict, Deque, Optional, Tuple
import heapq


class RateLimiter:
    """
    A thread-safe rate limiter that allows at most N requests per window of T seconds.
    Supports per-key rate limiting with automatic cleanup of expired keys.
    
    Attributes:
        max_requests (int): Maximum number of requests allowed per window
        window_seconds (float): Time window in seconds
        cleanup_interval (float): How often to run cleanup in seconds
        last_cleanup (float): Last cleanup timestamp
    """
    
    def __init__(self, max_requests: int, window_seconds: float, cleanup_interval: float = 60.0):
        """
        Initialize the rate limiter.
        
        Args:
            max_requests: Maximum number of requests allowed per window
            window_seconds: Time window in seconds
            cleanup_interval: How often to run cleanup in seconds (default: 60)
        """
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if cleanup_interval <= 0:
            raise ValueError("cleanup_interval must be positive")
            
        self.max_requests = max_requests
        self.window_seconds...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 2579 tokens, 64.7s, 39.8 tok/s</summary>

```
```python
import threading
import time
from collections import defaultdict
from typing import Dict, List, Optional


class RateLimiter:
    """
    A thread-safe rate limiter that supports per-key rate limiting with automatic cleanup.
    
    Allows at most N requests per time window T for each key independently.
    Uses a sliding window approach with automatic cleanup of expired entries.
    
    Attributes:
        max_requests: Maximum number of requests allowed per window
        window_seconds: Time window in seconds
        cleanup_interval: How often to run cleanup in seconds
    """
    
    def __init__(self, max_requests: int, window_seconds: float, cleanup_interval: float = 60.0):
        """
        Initialize the rate limiter.
        
        Args:
            max_requests: Maximum requests allowed per window (must be > 0)
            window_seconds: Time window in seconds (must be > 0)
            cleanup_interval: How often to clean up expired keys in seconds (default: 60)
        
        Raises:
            ValueError: If max_requests or window_seconds are not positive
        """
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.cleanup_interval = cleanup_interval
        
        # Dictionary mapping keys to list...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 3184 tokens, 8.2s, 386.9 tok/s</summary>

```
```python
import time
import threading
from collections import defaultdict
from typing import Dict, Any, Optional

class RateLimiter:
    """
    A thread-safe rate limiter that allows at most N requests per window of T seconds,
    with support for per-key rate limiting and automatic cleanup of expired keys.

    Attributes:
        max_requests (int): The maximum number of requests allowed within the time window.
        window_seconds (int): The duration of the time window in seconds.
        _request_counts (Dict[Any, Dict[str, Any]]): A dictionary to store request counts
            and timestamps for each key. The structure is:
            {
                key: {
                    "count": int,
                    "timestamp": float
                }
            }
        _lock (threading.Lock): A lock to ensure thread safety for accessing and modifying
            the request counts.
        _cleanup_interval (int): The interval in seconds for performing automatic cleanup.
        _last_cleanup_time (float): The timestamp of the last cleanup operation.
        _cleanup_thread (Optional[threading.Thread]): The thread responsible for automatic cleanup.
        _stop_cleanup_event (threading.Event): An event to signal the cleanup thread to stop.
    """

    def __init__(self, max_requests: int, window_seconds: int, cleanup_interval: int = 60):
        """
        Initializes the RateLimiter.

        Args:
            max_requests (int): The maximum number of requests...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1461 tokens, 23.5s, 62.1 tok/s</summary>

```
Here's a complete implementation of a **thread-safe `RateLimiter`** in Python that supports **per-key rate limiting** and **automatically cleans up expired keys**. It includes **type hints**, **docstrings**, and **thread safety tests** using `threading`.

---

### ✅ **RateLimiter Class**

```python
from typing import Dict, Callable, Any
import time
import threading

class RateLimiter:
    """
    A thread-safe rate limiter that allows at most N requests per window of T seconds.
    Supports per-key rate limiting and automatically cleans up expired keys.

    Args:
        keys: A dictionary of keys to limit.
        max_requests: Maximum number of requests allowed per window.
        time_window: Duration in seconds for the rate limit window.
        cleanup_interval: Time in seconds between cleanup operations (default: 60).
        cleanup_timeout: Time in seconds after which a key is considered expired (default: 0).

    Attributes:
        keys: Dictionary of keys to limit.
        max_requests: Maximum number of requests allowed per window.
        time_window: Duration in seconds for the rate limit window.
        cleanup_interval: Time in seconds between cleanup operations.
        cleanup_timeout: Time in seconds after which a key is considered expired.
        locks: Locks to ensure thread safety.
        counters: Dictionary to keep track of remaining requests for each key.
        expiration_times: Dictionary to track when each key's window expires.
    """

    def...
```
</details>

### CODING_REFACTOR

<details><summary><b>gemma-4-31b</b> — score: 10/10, 403 tokens, 8.9s, 45.4 tok/s</summary>

```
```python
def get_user_data(user_id, db):
    # FIX: Used parameterized query to prevent SQL Injection
    query = "SELECT * FROM users WHERE id = ?"
    result = db.execute(query, (user_id,)).fetchall()
    if result:
        return result[0]
    return None

def calculate_discount(price, customer_type, is_holiday):
    # FIX: Initialized discount to 0 to avoid UnboundLocalError if customer_type is not premium
    discount = 0
    if customer_type == 'premium':
        discount = 0.2
    # FIX: Changed 'if is_holiday' to be independent of the customer_type logic to ensure holiday bonus applies to all
    if is_holiday:
        discount += 0.1
    # FIX: Changed to 'elif' and 'else' structure to ensure only one base discount is applied
    elif customer_type == 'regular':
        discount = 0.1
    else:
        discount = 0
    return price - (price * discount)

def process_orders(orders):
    # FIX: Added check for empty list to prevent ZeroDivisionError
    if not orders:
        return {'total': 0, 'average': 0}
        
    total = 0
    count = 0
    for order in orders:
        if order['status'] != 'cancelled':
            total += order['amount']
            # FIX: Increment a separate counter so average is based on processed orders, not total orders
            count += 1
            
    # FIX: Handle case where all orders are cancelled to prevent ZeroDivisionError
    avg = total / count if count > 0 else 0
    return {'total': total, 'average': avg}
```
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 342 tokens, 86.2s, 4.0 tok/s</summary>

```
```python
def get_user_data(user_id, db):
    # Fixed SQL injection vulnerability by replacing f-string interpolation with a parameterized query
    # Fixed incorrect result handling by using fetchone() instead of assuming execute() returns a list
    query = "SELECT * FROM users WHERE id = ?"
    result = db.execute(query, (user_id,)).fetchone()
    if result:
        return result
    return None

def calculate_discount(price, customer_type, is_holiday):
    # Fixed UnboundLocalError and broken control flow by establishing base discount first, then applying holiday bonus independently
    if customer_type == 'premium':
        discount = 0.2
    elif customer_type == 'regular':
        discount = 0.1
    else:
        discount = 0.0

    if is_holiday:
        discount += 0.1

    return price - price * discount

def process_orders(orders):
    # Fixed ZeroDivisionError when the orders list is empty
    # Fixed design flaw where average was incorrectly calculated over all orders instead of only non-cancelled ones
    if not orders:
        return {'total': 0, 'average': 0}

    total = 0
    valid_count = 0
    for order in orders:
        if order['status'] != 'cancelled':
            total += order['amount']
            valid_count += 1

    avg = total / valid_count if valid_count > 0 else 0
    return {'total': total, 'average': avg}
```
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 407 tokens, 3.6s, 112.5 tok/s</summary>

```
```python
# Fixed SQL injection vulnerability and added proper parameterization.
# Also added error handling for cases where query might fail or return no results.
def get_user_data(user_id, db):
    query = "SELECT * FROM users WHERE id = ?"
    result = db.execute(query, (user_id,))
    if result:
        return result[0]
    return None


# Fixed multiple issues:
# 1. 'discount' referenced before assignment if first condition is false (UnboundLocalError).
# 2. Logic error: holiday discount was only added for premium customers due to if/elif structure.
# 3. Holiday discount should be additive regardless of customer type.
# 4. Better to initialize discount to 0.0 at the start for clarity and correctness.
def calculate_discount(price, customer_type, is_holiday):
    discount = 0.0
    if customer_type == 'premium':
        discount = 0.2
    elif customer_type == 'regular':
        discount = 0.1
    if is_holiday:
        discount += 0.1
    return price - price * discount


# Fixed multiple issues:
# 1. Division by zero if orders list is empty.
# 2. Using len(orders) for average includes cancelled orders, which is likely incorrect.
# 3. Should count only processed (non-cancelled) orders for the average.
# 4. Added check for empty list to avoid ZeroDivisionError.
def process_orders(orders):
    if not orders:
        return {'total': 0, 'average': 0.0}
    total = 0
    valid_count = 0
    for order in orders:
        if order['status'] != 'cancelled':
            total += o...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 288 tokens, 16.5s, 17.4 tok/s</summary>

```
```python
def get_user_data(user_id, db):
    # FIX: Use parameterized query to prevent SQL injection vulnerability
    # The original code directly interpolated user_id into the query string,
    # which allows malicious input to manipulate the SQL query
    query = "SELECT * FROM users WHERE id = %s"
    result = db.execute(query, (user_id,))
    if result:
        return result[0]
    return None


def calculate_discount(price, customer_type, is_holiday):
    # FIX: Initialize discount to 0 and use elif to prevent logic errors
    # The original code used separate if statements, causing the holiday
    # discount to always apply regardless of customer type, and discount
    # could be undefined if customer_type didn't match premium or regular
    discount = 0
    if customer_type == 'premium':
        discount = 0.2
    elif customer_type == 'regular':
        discount = 0.1
    
    # FIX: Holiday discount should be additive, not exclusive
    if is_holiday:
        discount += 0.1
    
    return price - price * discount


def process_orders(orders):
    # FIX: Check for empty orders list to prevent division by zero error
    # The original code would raise ZeroDivisionError if orders was empty
    total = 0
    for order in orders:
        if order['status'] != 'cancelled':
            total += order['amount']
    
    if len(orders) == 0:
        return {'total': 0, 'average': 0}
    
    avg = total / len(orders)
    return {'total': total, 'average': avg}
```
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 563 tokens, 18.3s, 30.7 tok/s</summary>

```
Here's the corrected code with comments explaining each fix:

```python
import sqlite3  # Import added for proper database handling

def get_user_data(user_id, db):
    # FIX 1: Use parameterized query to prevent SQL injection
    query = "SELECT * FROM users WHERE id = ?"
    result = db.execute(query, (user_id,))
    # FIX 2: Handle result properly - fetchone() returns None if no results
    if result:
        row = result.fetchone()
        return row if row else None
    return None

def calculate_discount(price, customer_type, is_holiday):
    # FIX 3: Initialize discount variable to avoid UnboundLocalError
    discount = 0
    
    # FIX 4: Use if-elif structure to avoid discount being overwritten incorrectly
    if customer_type == 'premium':
        discount = 0.2
        if is_holiday:
            discount += 0.1
    elif customer_type == 'regular':
        discount = 0.1
        if is_holiday:
            discount += 0.1
    elif is_holiday:
        discount = 0.1
    # else: discount remains 0 (implicit from initialization)
    
    # FIX 5: Handle potential negative prices
    if price < 0:
        raise ValueError("Price cannot be negative")
    
    return price - price * discount

def process_orders(orders):
    total = 0
    valid_orders = 0  # FIX 6: Count only non-cancelled orders for average
    
    # FIX 7: Check if orders list is empty to avoid ZeroDivisionError
    if not orders:
        return {'total': 0, 'average': 0}
    
    for order in orders:
  ...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 374 tokens, 20.2s, 18.5 tok/s</summary>

```
```python
# Fixed get_user_data function
def get_user_data(user_id, db):
    # FIX 1: Use parameterized query to prevent SQL injection
    query = "SELECT * FROM users WHERE id = ?"
    result = db.execute(query, (user_id,))
    # FIX 2: Check if result exists and has rows before accessing
    if result and len(result) > 0:
        return result[0]
    return None

# Fixed calculate_discount function
def calculate_discount(price, customer_type, is_holiday):
    # FIX 3: Initialize discount variable to avoid UnboundLocalError
    discount = 0
    # FIX 4: Use elif to ensure only one branch executes and fix logic
    if customer_type == 'premium':
        discount = 0.2
    elif customer_type == 'regular':
        discount = 0.1
    # FIX 5: Apply holiday discount independently after base discount
    if is_holiday:
        discount += 0.1
    # FIX 6: Ensure discount doesn't exceed 1.0 (100%)
    discount = min(discount, 1.0)
    return price - price * discount

# Fixed process_orders function
def process_orders(orders):
    total = 0
    # FIX 7: Count only non-cancelled orders for accurate average
    valid_orders = 0
    for order in orders:
        if order['status'] != 'cancelled':
            total += order['amount']
            valid_orders += 1
    # FIX 8: Handle division by zero when no valid orders exist
    avg = total / valid_orders if valid_orders > 0 else 0
    return {'total': total, 'average': avg}
```
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 647 tokens, 2.2s, 292.2 tok/s</summary>

```
```python
# Bug: SQL Injection vulnerability. User input (user_id) is directly formatted into the SQL query.
# Fix: Use parameterized queries to prevent SQL injection. Assuming 'db' is a DB-API 2.0 compliant cursor object.
def get_user_data(user_id, db):
    query = "SELECT * FROM users WHERE id = ?"  # Use a placeholder for the user_id
    db.execute(query, (user_id,))  # Pass user_id as a parameter
    result = db.fetchone()  # Fetch a single row
    if result:
        return result
    return None

# Bug: Incorrect discount calculation logic. The 'discount' variable might not be initialized if 'customer_type' is not 'premium' and 'is_holiday' is False.
# Bug: The 'discount' calculation for holidays is additive and doesn't consider the base discount.
# Bug: The 'else' block for discount calculation is unreachable if 'customer_type' is 'premium' or 'regular'.
# Design Issue: The discount logic is a bit convoluted and could be clearer.
# Fix: Initialize discount to 0, use elif for mutually exclusive conditions, and ensure discount is applied correctly.
def calculate_discount(price, customer_type, is_holiday):
    discount = 0  # Initialize discount to 0
    if is_holiday:
        discount += 0.1  # Add holiday discount
    if customer_type == 'premium':
        discount += 0.2  # Add premium discount
    elif customer_type == 'regular':
        discount += 0.1  # Add regular discount
    # No need for a final else as discount is initialized to 0

    # Ensure discount does no...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 291 tokens, 5.4s, 53.7 tok/s</summary>

```
```python
def get_user_data(user_id, db):
    # Bug: Using f-string with user_id directly can cause SQL injection
    # Fix: Use parameterized queries to prevent SQL injection
    query = "SELECT * FROM users WHERE id = ?"
    result = db.execute(query, (user_id,))
    if result:
        return result[0]
    return None

def calculate_discount(price, customer_type, is_holiday):
    # Bug: The discount is not initialized before the if/elif chain
    # Fix: Initialize discount to 0 before the conditional logic
    discount = 0
    if customer_type == 'premium':
        discount = 0.2
    if is_holiday:
        discount = discount + 0.1
    elif customer_type == 'regular':
        discount = 0.1
    return price - price * discount

def process_orders(orders):
    # Bug: Using len(orders) can cause an error if orders is empty
    # Fix: Check if orders is not empty before calculating average
    total = 0
    count = 0
    for order in orders:
        if order['status'] != 'cancelled':
            total += order['amount']
            count += 1
    avg = total / count if count > 0 else 0
    return {'total': total, 'average': avg}
```
```
</details>

### CODING_LRU_CACHE

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1592 tokens, 33.7s, 47.2 tok/s</summary>

```
To achieve $O(1)$ time complexity for both `get` and `put` operations, we combine a **HashMap** (for fast lookups) and a **Doubly Linked List** (to maintain the order of usage).

The HashMap stores keys and pointers to the corresponding nodes in the linked list. The linked list allows us to move elements to the front (most recently used) or remove them from the tail (least recently used) in constant time.

Here is the complete implementation:

```python
from typing import Optional

class Node:
    """A node in the doubly linked list."""
    def __init__(self, key: int, value: int):
        self.key = key
        self.value = value
        self.prev: Optional[Node] = None
        self.next: Optional[Node] = None

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}  # Maps key -> Node
        
        # Dummy head and tail to avoid null checks during insertion/deletion
        self.head = Node(0, 0)
        self.tail = Node(0, 0)
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: Node) -> None:
        """Removes a node from the doubly linked list."""
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_node
        next_node.prev = prev_node

    def _add_to_front(self, node: Node) -> None:
        """Adds a node right after the dummy head (Most Recently Used)."""
        node.next = self.head.next
        node.prev = self.head
      ...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 1761 tokens, 97.3s, 18.1 tok/s</summary>

```
Here's a complete, production-ready implementation using a doubly-linked list and a hash map, along with comprehensive test cases.

```python
from typing import Dict, Optional

class _Node:
    """Doubly-linked list node to store cache entries."""
    def __init__(self, key: int = 0, value: int = 0):
        self.key: int = key
        self.value: int = value
        self.prev: Optional['_Node'] = None
        self.next: Optional['_Node'] = None


class LRUCache:
    """
    Least Recently Used (LRU) Cache implementation.
    Uses a hash map for O(1) lookups and a doubly-linked list to track usage order.
    """
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Capacity must be a positive integer.")
            
        self.capacity: int = capacity
        self.cache: Dict[int, _Node] = {}
        
        # Dummy head and tail nodes to eliminate edge-case checks
        self.head: _Node = _Node()
        self.tail: _Node = _Node()
        self.head.next = self.tail
        self.tail.prev = self.head

    def _add_to_head(self, node: _Node) -> None:
        """Inserts a node right after the dummy head (marks as most recently used)."""
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node

    def _remove_node(self, node: _Node) -> None:
        """Removes an existing node from the linked list."""
        prev_node = node.prev
        next_node = node.next
...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 998 tokens, 8.8s, 113.0 tok/s</summary>

```
**LRU Cache Implementation (from scratch)**

```python
from typing import Dict, Optional


class ListNode:
    """Doubly linked list node."""
    def __init__(self, key: int = 0, value: int = 0):
        self.key: int = key
        self.value: int = value
        self.prev: Optional[ListNode] = None
        self.next: Optional[ListNode] = None


class LRUCache:
    """
    LRU Cache with O(1) get/put using a hashmap + doubly linked list.
    
    The linked list maintains usage order: head = most recently used,
    tail = least recently used.
    """
    
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Capacity must be positive")
        self.capacity: int = capacity
        self.cache: Dict[int, ListNode] = {}
        
        # Dummy head and tail for easier boundary handling
        self.head = ListNode()  # Most recently used
        self.tail = ListNode()  # Least recently used
        self.head.next = self.tail
        self.tail.prev = self.head
    
    def _remove(self, node: ListNode) -> None:
        """Remove a node from the doubly linked list."""
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_node
        next_node.prev = prev_node
    
    def _add_to_front(self, node: ListNode) -> None:
        """Add a node right after the head (most recently used)."""
        node.prev = self.head
        node.next = self.head.next
        
        self.head.next.prev = node
        self....
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 1756 tokens, 91.2s, 19.3 tok/s</summary>

```
Below is a **complete, self‑contained** implementation of an LRU cache that follows all of the requirements:

* **Fixed capacity** (given at construction time)  
* **O(1) get / put** – achieved by a hash‑map + doubly‑linked list  
* **Eviction of the least‑recently‑used entry** when the capacity is exceeded  
* **Marking a key as most‑recently‑used** on every `get` and `put`  

The implementation **does not use** `OrderedDict` or `functools.lru_cache`.

```python
from typing import Optional

class _Node:
    """
    Doubly‑linked list node used internally by LRUCache.
    Stores the key (so we can delete it from the map on eviction) and value.
    """
    __slots__ = ("key", "val", "prev", "next")

    def __init__(self, key: int, val: int) -> None:
        self.key: int = key
        self.val: int = val
        self.prev: Optional[_Node] = None
        self.next: Optional[_Node] = None

    def __repr__(self) -> str:
        return f"_Node(key={self.key}, val={self.val})"


class LRUCache:
    """
    Least‑Recently‑Used cache with O(1) get and put.

    Internally we keep:
    * a sentinel `head` (most‑recent side) and `tail` (least‑recent side)
    * a dict `cache` mapping key → _Node
    * helper methods to detach a node and insert it at the front (right after head)

    Invariant:
        head.next … tail  (head is a dummy, not part of the stored data)
        The node right before `tail` is the least‑recently used entry.
    """

    def __init__(self, capacity: int) ->...
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 2798 tokens, 111.1s, 25.2 tok/s</summary>

```
Here's a complete implementation of an LRU cache using a doubly-linked list and hashmap:

```python
from typing import Any, Optional, TypeVar

K = TypeVar('K')
V = TypeVar('V')


class Node:
    """Node for doubly-linked list storing key-value pairs"""
    def __init__(self, key: K, value: V):
        self.key = key
        self.value = value
        self.prev: Optional[Node] = None
        self.next: Optional[Node] = None


class LRUCache:
    """LRU Cache implementation using doubly-linked list and hashmap"""
    
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Capacity must be positive")
        
        self.capacity = capacity
        self.cache: dict[K, Node] = {}
        
        # Dummy head and tail for easier boundary handling
        self.head = Node(None, None)  # type: ignore
        self.tail = Node(None, None)  # type: ignore
        self.head.next = self.tail
        self.tail.prev = self.head
    
    def _add_to_front(self, node: Node) -> None:
        """Add node right after head (most recently used)"""
        node.prev = self.head
        node.next = self.head.next
        
        if self.head.next:
            self.head.next.prev = node
        self.head.next = node
    
    def _remove_node(self, node: Node) -> None:
        """Remove node from linked list"""
        if node.prev and node.next:
            node.prev.next = node.next
            node.next.prev = node.prev
    
    def _move_to_front(self, n...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 2231 tokens, 34.6s, 64.4 tok/s</summary>

```
I'll implement an LRU cache using a doubly-linked list and hashmap approach. Here's my solution:

```python
from typing import Optional, Dict, Any

class Node:
    """Doubly-linked list node for LRU cache."""
    
    def __init__(self, key: int = 0, value: int = 0):
        self.key = key
        self.value = value
        self.prev: Optional['Node'] = None
        self.next: Optional['Node'] = None


class LRUCache:
    """
    LRU Cache implementation using doubly-linked list + hashmap.
    
    Time Complexity:
    - get: O(1)
    - put: O(1)
    
    Space Complexity: O(capacity)
    """
    
    def __init__(self, capacity: int):
        """
        Initialize LRU cache with fixed capacity.
        
        Args:
            capacity: Maximum number of items the cache can hold
        """
        if capacity <= 0:
            raise ValueError("Capacity must be positive")
        
        self.capacity = capacity
        self.cache: Dict[int, Node] = {}  # key -> node mapping
        
        # Dummy head and tail nodes to simplify edge cases
        self.head = Node()  # Most recently used (dummy)
        self.tail = Node()  # Least recently used (dummy)
        
        # Connect head and tail
        self.head.next = self.tail
        self.tail.prev = self.head
    
    def _remove_node(self, node: Node) -> None:
        """Remove a node from the doubly-linked list."""
        prev_node = node.prev
        next_node = node.next
        
        prev_node.next = next_n...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 3052 tokens, 6.9s, 445.0 tok/s</summary>

```
```python
from typing import Any, Dict, Optional

class Node:
    """
    Represents a node in the doubly-linked list.
    Each node stores a key, a value, and pointers to the previous and next nodes.
    """
    def __init__(self, key: Any, value: Any):
        self.key = key
        self.value = value
        self.prev: Optional[Node] = None
        self.next: Optional[Node] = None

class LRUCache:
    """
    Implements a Least Recently Used (LRU) cache with a fixed capacity.

    Uses a combination of a hash map (dictionary) for O(1) average time
    complexity lookups and a doubly-linked list to maintain the order of
    recency.

    Attributes:
        capacity (int): The maximum number of items the cache can hold.
        cache (Dict[Any, Node]): A dictionary mapping keys to their corresponding
                                 nodes in the doubly-linked list.
        head (Node): A dummy head node for the doubly-linked list.
        tail (Node): A dummy tail node for the doubly-linked list.
    """

    def __init__(self, capacity: int):
        """
        Initializes the LRUCache with a given capacity.

        Args:
            capacity (int): The maximum number of items the cache can hold.
                            Must be a positive integer.
        """
        if capacity <= 0:
            raise ValueError("Capacity must be a positive integer.")

        self.capacity: int = capacity
        self.cache: Dict[Any, Node] = {}
        # Dummy head and tail nodes ...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 2281 tokens, 38.3s, 59.6 tok/s</summary>

```
Here's a **Python implementation of an LRU cache** from scratch using a **doubly linked list** and a **hashmap (dictionary)**. It satisfies all your requirements:

---

### ✅ **Requirements Recap**
1. **Fixed capacity** at construction.
2. **O(1)** `get` and `put` operations.
3. **Evict least recently used** when capacity is exceeded.
4. `get(key)` returns the value or `-1` if not found, and **marks it as most recently used**.
5. `put(key, value)` **inserts or updates** and **marks as most recently used**.
6. **Do not use** `OrderedDict` or `functools.lru_cache`.
7. Include **type hints** and **test cases**.

---

### ✅ **Implementation**

```python
from typing import Dict, Optional, Any

class Node:
    def __init__(self, key: Any, value: Any):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache: Dict[Any, Node] = {}
        self.head = Node(None, None)  # dummy head
        self.tail = Node(None, None)  # dummy tail
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: Node) -> None:
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_node
        next_node.prev = prev_node

    def _add_to_head(self, node: Node) -> None:
        node.next = self.head.next
        node.prev = self.head
        self.head.next.prev = node
        self.head.n...
```
</details>

### CODING_MIN_HEAP

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1533 tokens, 32.4s, 47.4 tok/s</summary>

```
Here is the complete implementation of a `MinHeap` class. 

To achieve $O(n)$ time complexity for `heapify`, we use the **Bottom-Up** approach, starting from the last non-leaf node and percolating down.

```python
from typing import List, Optional, Any

class MinHeap:
    def __init__(self):
        self._heap: List[Any] = []

    @property
    def size(self) -> int:
        """Returns the number of elements in the heap."""
        return len(self._heap)

    def peek(self) -> Optional[Any]:
        """Returns the minimum element without removing it."""
        if not self._heap:
            return None
        return self._heap[0]

    def push(self, val: Any) -> None:
        """Inserts a value into the heap. Time Complexity: O(log n)"""
        self._heap.append(val)
        self._bubble_up(len(self._heap) - 1)

    def pop(self) -> Optional[Any]:
        """Removes and returns the minimum element. Time Complexity: O(log n)"""
        if not self._heap:
            return None
        
        # If only one element, just pop it
        if len(self._heap) == 1:
            return self._heap.pop()

        # Swap root with the last element, pop the last, and bubble down the new root
        root = self._heap[0]
        self._heap[0] = self._heap.pop()
        self._bubble_down(0)
        return root

    def heapify(self, data: List[Any]) -> None:
        """Builds a heap from an unsorted list. Time Complexity: O(n)"""
        self._heap = data[:]
        # Start from the la...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 1715 tokens, 139.7s, 12.3 tok/s</summary>

```
Here's a complete, production-ready implementation with type hints, comprehensive edge-case tests, and detailed comments explaining the O(n) heapify logic.

```python
from typing import List
import unittest


class MinHeap:
    """A binary min-heap implemented from scratch using a list."""

    def __init__(self, elements: List[int] | None = None) -> None:
        self._heap: List[int] = []
        if elements is not None:
            self.heapify(elements)

    def push(self, val: int) -> None:
        """Insert a value into the heap. O(log n) time."""
        self._heap.append(val)
        self._sift_up(len(self._heap) - 1)

    def pop(self) -> int:
        """Remove and return the minimum value. O(log n) time."""
        if not self._heap:
            raise IndexError("pop from empty heap")
        
        # Special case for single element to avoid index assignment error
        if len(self._heap) == 1:
            return self._heap.pop()
            
        min_val = self._heap[0]
        self._heap[0] = self._heap.pop()  # Move last element to root
        self._sift_down(0)                # Restore heap property
        return min_val

    def peek(self) -> int:
        """Return the minimum value without removing it. O(1) time."""
        if not self._heap:
            raise IndexError("peek from empty heap")
        return self._heap[0]

    def heapify(self, elements: List[int]) -> None:
        """Build a heap from an unsorted list in O(n) time."""
        self._...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 1489 tokens, 10.1s, 148.1 tok/s</summary>

```
**MinHeap Implementation from Scratch**

```python
from typing import List, Optional, Any


class MinHeap:
    """
    A min-heap implementation using a binary heap.
    Supports O(log n) push/pop and O(n) heapify.
    """
    
    def __init__(self) -> None:
        self._heap: List[Any] = []
    
    def push(self, val: Any) -> None:
        """Insert a value into the heap. O(log n)"""
        self._heap.append(val)
        self._bubble_up(len(self._heap) - 1)
    
    def pop(self) -> Optional[Any]:
        """Remove and return the minimum element. O(log n)"""
        if not self._heap:
            return None
        
        if len(self._heap) == 1:
            return self._heap.pop()
        
        # Move last element to root and bubble down
        min_val = self._heap[0]
        self._heap[0] = self._heap.pop()
        self._bubble_down(0)
        return min_val
    
    def peek(self) -> Optional[Any]:
        """Return the minimum element without removing it."""
        return self._heap[0] if self._heap else None
    
    def heapify(self, arr: List[Any]) -> None:
        """Build a heap from an unsorted list in O(n) time."""
        self._heap = arr[:]
        n = len(self._heap)
        
        # Start from the last non-leaf node and bubble down
        for i in range(n // 2 - 1, -1, -1):
            self._bubble_down(i)
    
    @property
    def size(self) -> int:
        """Return the number of elements in the heap."""
        return len(self._heap)
    
  ...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 1771 tokens, 87.4s, 20.3 tok/s</summary>

```
Below is a **self‑contained** implementation of a binary‑heap based **MinHeap** in pure Python.  
All required operations are present, type‑hints are included, and a small test‑suite demonstrates the edge‑cases you asked for.

```python
"""
MinHeap.py
----------

A minimal binary‑heap implementation that supports:
    • push(val)      – insert a value
    • pop()          – remove and return the smallest element
    • peek()         – return the smallest element without removal
    • heapify(list)  – build a heap from an unsorted list in O(n)
    • size property  – number of elements currently in the heap

The heap is stored as a flat list (`_data`).  The usual parent/left/right
index formulas are used:

    parent(i)      = (i‑1) // 2
    left_child(i)  = 2*i + 1
    right_child(i) = 2*i + 2

No external heap library (e.g. heapq) is used.
"""

from typing import List


class MinHeap:
    """
    Binary‑heap based priority queue that always exposes the smallest element.
    """

    __slots__ = ("_data",)          # keep memory footprint tiny

    def __init__(self) -> None:
        self._data: List[int] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def push(self, val: int) -> None:
        """Insert `val` into the heap."""
        self._data.append(val)
        self._sift_up(len(self._data) - 1)

    def pop(self) -> int:
        """
        Remove a...
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 2128 tokens, 58.2s, 36.6 tok/s</summary>

```
```python
from typing import List, Optional, Any
import math

class MinHeap:
    """A min-heap implementation from scratch."""
    
    def __init__(self, initial_data: Optional[List] = None) -> None:
        """Initialize the heap.
        
        Args:
            initial_data: Optional list to heapify during initialization.
        """
        self._heap: List = []
        if initial_data is not None:
            self.heapify(initial_data)
    
    @property
    def size(self) -> int:
        """Return the number of elements in the heap."""
        return len(self._heap)
    
    def _left_child(self, index: int) -> int:
        """Return the index of the left child."""
        return 2 * index + 1
    
    def _right_child(self, index: int) -> int:
        """Return the index of the right child."""
        return 2 * index + 2
    
    def _parent(self, index: int) -> int:
        """Return the index of the parent."""
        return (index - 1) // 2
    
    def _swap(self, i: int, j: int) -> None:
        """Swap elements at indices i and j."""
        self._heap[i], self._heap[j] = self._heap[j], self._heap[i]
    
    def _sift_up(self, index: int) -> None:
        """Bubble up the element at index to maintain heap property."""
        parent = self._parent(index)
        while index > 0 and self._heap[index] < self._heap[parent]:
            self._swap(index, parent)
            index = parent
            parent = self._parent(index)
    
    def _sift_down(self, ind...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 2687 tokens, 38.5s, 69.8 tok/s</summary>

```
```python
from typing import List, Optional, Any

class MinHeap:
    """A MinHeap implementation from scratch using a list-based binary heap."""
    
    def __init__(self, initial_data: Optional[List[Any]] = None) -> None:
        """
        Initialize the MinHeap.
        
        Args:
            initial_data: Optional list to build heap from using heapify
        """
        self._heap: List[Any] = []
        if initial_data is not None:
            self.heapify(initial_data)
    
    def push(self, val: Any) -> None:
        """
        Insert a value into the heap while maintaining heap property.
        
        Args:
            val: Value to insert (must be comparable)
        """
        self._heap.append(val)
        self._sift_up(len(self._heap) - 1)
    
    def pop(self) -> Any:
        """
        Remove and return the minimum value from the heap.
        
        Returns:
            The minimum value in the heap
            
        Raises:
            IndexError: If heap is empty
        """
        if not self._heap:
            raise IndexError("pop from empty heap")
        
        if len(self._heap) == 1:
            return self._heap.pop()
        
        min_val = self._heap[0]
        # Move last element to root and sift down
        self._heap[0] = self._heap.pop()
        self._sift_down(0)
        return min_val
    
    def peek(self) -> Any:
        """
        Return the minimum value without removing it.
        
        Returns:
          ...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 2520 tokens, 5.6s, 447.2 tok/s</summary>

```
```python
from typing import List, Optional, Any

class MinHeap:
    """
    A MinHeap implementation from scratch.
    """

    def __init__(self) -> None:
        """
        Initializes an empty MinHeap.
        """
        self._heap: List[Any] = []

    @property
    def size(self) -> int:
        """
        Returns the number of elements in the heap.
        """
        return len(self._heap)

    def _parent_index(self, index: int) -> int:
        """
        Calculates the index of the parent node.
        """
        return (index - 1) // 2

    def _left_child_index(self, index: int) -> int:
        """
        Calculates the index of the left child node.
        """
        return 2 * index + 1

    def _right_child_index(self, index: int) -> int:
        """
        Calculates the index of the right child node.
        """
        return 2 * index + 2

    def _swap(self, i: int, j: int) -> None:
        """
        Swaps two elements in the heap.
        """
        self._heap[i], self._heap[j] = self._heap[j], self._heap[i]

    def _bubble_up(self, index: int) -> None:
        """
        Moves an element up the heap to maintain the min-heap property.
        """
        while index > 0 and self._heap[index] < self._heap[self._parent_index(index)]:
            parent_idx = self._parent_index(index)
            self._swap(index, parent_idx)
            index = parent_idx

    def _bubble_down(self, index: int) -> None:
        """
        Moves an element down ...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1648 tokens, 26.9s, 61.2 tok/s</summary>

```
Here's a complete implementation of an **LRU Min-Heap** in Python **from scratch**, without using the `heapq` module. It includes:

- **Type hints**
- **Operations**:
  - `push(val)` — insert a value
  - `pop()` — remove and return the minimum
  - `peek()` — return the minimum without removing
  - `heapify(list)` — build a heap in O(n) time
  - `size` — return the number of elements in the heap

We also include **test cases** that cover edge cases like:
- Empty heap `pop()`
- Duplicate values
- Single element
- Large numbers

---

### ✅ **LRU Min-Heap Implementation (from scratch)**

```python
from typing import Generic, TypeVar

# Type hints
T = TypeVar('T')
Heap = Generic[T]

class MinHeap(Generic[T]):
    def __init__(self):
        self.heap: list[T] = []

    def push(self, val: T) -> None:
        """Insert a value into the heap in O(log n) time."""
        self.heap.append(val)
        self._bubble_up(len(self.heap) - 1)

    def _bubble_up(self, index: int) -> None:
        """Move the element at `index` up to maintain the heap property."""
        parent_index = (index - 1) // 2
        while index > 0 and self.heap[index] < self.heap[parent_index]:
            self.heap[index], self.heap[parent_index] = self.heap[parent_index], self.heap[index]
            index = parent_index
            parent_index = (index - 1) // 2

    def pop(self) -> T:
        """Remove and return the minimum element in O(log n) time."""
        if not self.heap:
            raise IndexErro...
```
</details>

### CODING_ASYNC_DEBUG

<details><summary><b>gemma-4-31b</b> — score: 7/10, 439 tokens, 13.1s, 33.6 tok/s</summary>

```
```python
import asyncio
import httpx  # Fix: requests is synchronous; using httpx for async HTTP requests

async def fetch_data(urls):
    results = []
    # Fix: Use a single client session for efficiency
    async with httpx.AsyncClient() as client:
        for url in urls:
            # Fix: await the async client call instead of synchronous requests.get
            response = await client.get(url)
            results.append(response.json())
    return results

async def process_items(items):
    # Fix: Lock must be created outside the function or passed in to be shared; 
    # creating it inside the function makes it local and useless for synchronization.
    lock = asyncio.Lock() 
    async with lock:
        for item in items:
            # Fix: process_one was not defined; assuming it's a placeholder for an async function
            await process_one(item)

async def process_one(item):
    # Fix: Added missing helper function to make code runnable
    await asyncio.sleep(0.1)

async def retry_request(url, max_retries=3):
    for i in range(max_retries):
        try:
            # Fix: Changed 'fetch' (undefined) to 'fetch_data' (defined) and wrapped url in list
            return await fetch_data([url])
        except Exception:
            if i == max_retries - 1:
                raise
            continue

async def main():
    task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
    task2 = asyncio.create_task(fetch_data(['http://c.com']))
   ...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 5/10, 424 tokens, 131.6s, 3.2 tok/s</summary>

```
```python
import asyncio
import aiohttp  # Fix: Replace synchronous requests library with async-compatible aiohttp

async def fetch_data(urls):
    results = []
    async with aiohttp.ClientSession() as session:  # Fix: Initialize async HTTP session
        for url in urls:
            async with session.get(url) as response:  # Fix: Use async GET request instead of sync requests.get
                results.append(await response.json())  # Fix: Await the async json() method
    return results

lock = asyncio.Lock()  # Fix: Instantiate lock at module level to enable proper cross-call synchronization

async def process_items(items):
    async with lock:  # Fix: Use the shared lock instead of creating a new one on every call
        for item in items:
            await process_one(item)

async def retry_request(url, max_retries=3):
    for i in range(max_retries):
        try:
            return await fetch_single(url)  # Fix: Replace undefined `fetch` with a valid async function
        except Exception:
            continue
    raise RuntimeError("Max retries exceeded")  # Fix: Raise error after exhausting all retry attempts

async def fetch_single(url):  # Fix: Define the missing fetch helper function
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            return await response.json()

async def process_one(item):  # Fix: Define the missing process_one function
    pass

async def main():
    task1 = asyncio.create_task(...
```
</details>

<details><summary><b>grok-4.20</b> — score: 5/10, 519 tokens, 4.7s, 109.9 tok/s</summary>

```
```python
import asyncio
import aiohttp  # FIX 1: Use aiohttp instead of requests (requests is sync)

async def fetch_data(urls):
    results = []
    async with aiohttp.ClientSession() as session:  # FIX 2: Create shared session + use context manager
        for url in urls:
            async with session.get(url) as response:  # FIX 3: Use aiohttp syntax, not requests.get
                results.append(await response.json())
    return results

async def process_items(items):
    async with asyncio.Lock() as lock:  # FIX 4: Lock is a context manager but was unused
        for item in items:
            async with lock:  # FIX 5: Actually acquire the lock around the critical section
                await process_one(item)  # FIX 6: Assume process_one is defined elsewhere

async def retry_request(url, max_retries=3):
    for i in range(max_retries):
        try:
            return await fetch(url)  # FIX 7: 'fetch' is undefined - assuming we meant fetch_data or similar.
                                     # Using fetch_data here would be wrong (it expects list).
                                     # For correctness we replace with a proper async http call.
            # NOTE: For a real implementation we would use aiohttp here too.
        except Exception:
            if i == max_retries - 1:
                raise  # FIX 8: Don't silently swallow all exceptions on last retry
            continue
    # Unreachable due to raise above, but added for clarity
    raise RuntimeE...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 0/10, 0 tokens, 395.6s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 5/10, 417 tokens, 13.2s, 31.5 tok/s</summary>

```
```python
import asyncio
import aiohttp  # Fix: Use aiohttp for async HTTP requests instead of requests

async def fetch_data(urls):
    results = []
    async with aiohttp.ClientSession() as session:  # Fix: Create a ClientSession for HTTP requests
        for url in urls:
            async with session.get(url) as response:  # Fix: Use session.get() instead of requests.get()
                results.append(await response.json())  # Fix: Add await for response.json() which is async
    return results

async def process_items(items):
    lock = asyncio.Lock()  # Fix: Move lock creation outside async with to properly acquire it
    for item in items:
        async with lock:  # Fix: Acquire lock for each iteration
            await process_one(item)  # Note: process_one function is assumed to be defined elsewhere

async def retry_request(url, max_retries=3):
    for i in range(max_retries):
        try:
            # Fix: fetch function not defined, assuming we want to use fetch_data
            # Replace with actual fetch logic or call fetch_data
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as response:
                    return await response.json()
        except Exception:
            continue
    # Fix: Add return statement if all retries fail
    return None

async def main():
    task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
    task2 = asyncio.create_task(fetch_data(['http://c.com']))...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 294 tokens, 39.4s, 7.5 tok/s</summary>

```
```python
import asyncio
import aiohttp

async def fetch_data(urls):
    results = []
    # FIX: Use aiohttp instead of synchronous requests
    async with aiohttp.ClientSession() as session:
        for url in urls:
            async with session.get(url) as response:
                # FIX: Await the json() coroutine
                results.append(await response.json())
    return results

async def process_items(items):
    # FIX: Removed unnecessary lock that served no purpose
    for item in items:
        await process_one(item)

async def retry_request(url, max_retries=3):
    for i in range(max_retries):
        try:
            # FIX: Use fetch_data with a list and extract first result
            return (await fetch_data([url]))[0]
        except Exception:
            # FIX: Add exponential backoff delay between retries
            await asyncio.sleep(2 ** i)
    # FIX: Raise exception after max retries exhausted
    raise Exception(f"Failed after {max_retries} retries")

async def main():
    task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
    task2 = asyncio.create_task(fetch_data(['http://c.com']))
    # FIX: Await tasks instead of calling .result() immediately
    result1, result2 = await asyncio.gather(task1, task2)
    return result1 + result2
```
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 7/10, 895 tokens, 3.0s, 294.0 tok/s</summary>

```
```python
import asyncio
import aiohttp  # Import aiohttp for asynchronous HTTP requests

# Fix: Use aiohttp.ClientSession for making asynchronous HTTP requests.
# Fix: The original code was missing the actual HTTP request logic within fetch_data.
async def fetch_data(session, urls):
    results = []
    for url in urls:
        async with session.get(url) as response:
            response.raise_for_status()  # Raise an exception for bad status codes
            results.append(await response.json())
    return results

# Fix: The process_items function was not actually doing anything with the lock.
# Fix: The original code had a placeholder function `process_one` which was not defined.
#      Assuming `process_one` is meant to be an async function that processes an item.
#      For demonstration, we'll create a dummy `process_one`.
async def process_one(item):
    # Dummy implementation for demonstration. Replace with actual processing logic.
    print(f"Processing item: {item}")
    await asyncio.sleep(0.1) # Simulate some async work

async def process_items(items):
    # Fix: The lock was not being used to protect shared resources.
    #      If `process_one` modifies shared state, the lock would be necessary.
    #      For this example, we'll keep the lock but it might not be strictly needed
    #      if `process_one` is purely independent.
    async with asyncio.Lock() as lock:
        for item in items:
            await process_one(item)

# Fix: The original `retry_re...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 5/10, 318 tokens, 5.8s, 54.7 tok/s</summary>

```
```python
import asyncio
import requests

# Fix: 'requests' is not imported in the original code
# Add 'requests' import to the top

async def fetch_data(urls):
    results = []
    for url in urls:
        response = await requests.get(url)
        results.append(response.json())
    return results

async def process_items(items):
    async with asyncio.Lock() as lock:
        for item in items:
            await process_one(item)

# Fix: 'process_one' is not defined in the original code
# Define 'process_one' as a separate function

def process_one(item):
    # Example implementation, can be replaced with actual logic
    return f"Processing: {item}"

async def retry_request(url, max_retries=3):
    for i in range(max_retries):
        try:
            return await fetch_data([url])
        except Exception as e:
            print(f"Request failed: {e}")
            continue

# Fix: 'fetch' is not defined in the original code
# Replace 'fetch' with 'fetch_data' to match the function name

async def main():
    task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
    task2 = asyncio.create_task(fetch_data(['http://c.com']))
    result1 = task1.result()
    result2 = task2.result()
    return result1 + result2

# Fix: The original code does not handle exceptions in 'main'
# Add try-except block to handle potential errors
```
```
</details>

### CODING_PRODUCER_CONSUMER

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1425 tokens, 36.7s, 38.8 tok/s</summary>

```
Here is the complete implementation using `threading.Lock` and `threading.Condition`.

### Implementation

```python
import threading
import time
import random
from typing import Generic, TypeVar, Optional, List

T = TypeVar('T')

class BoundedQueue(Generic[T]):
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Capacity must be greater than 0")
        
        self._capacity = capacity
        self._buffer: List[T] = []
        
        # Synchronization primitives
        self._lock = threading.Lock()
        # Condition variables associated with the lock
        self._not_full = threading.Condition(self._lock)
        self._not_empty = threading.Condition(self._lock)
        
        self._is_shutdown = False

    def put(self, item: T) -> bool:
        """
        Adds an item to the queue. Blocks if full.
        Returns True if item was added, False if queue was shut down.
        """
        with self._not_full:
            # Use 'while' loop to handle spurious wakeups
            while len(self._buffer) == self._capacity and not self._is_shutdown:
                self._not_full.wait()
            
            if self._is_shutdown:
                return False
            
            self._buffer.append(item)
            # Signal one waiting consumer that data is available
            self._not_empty.notify()
            return True

    def get(self) -> Optional[T]:
        """
        Removes an item from the queue. Block...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 9/10, 1249 tokens, 144.0s, 8.7 tok/s</summary>

```
Here's a complete, production-ready implementation with type hints, proper spurious wakeup handling, and a concurrent test suite.

```python
import threading
from collections import deque
from typing import Any, List

class QueueShutdownError(Exception):
    """Raised when an operation is attempted on a shut down queue."""
    pass

class BoundedQueue:
    """Thread-safe bounded producer-consumer queue using only threading primitives."""
    
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("Capacity must be a positive integer")
        self._capacity = capacity
        self._buffer: deque[Any] = deque()
        self._lock = threading.Lock()
        # Two conditions sharing the same lock for efficient signaling
        self._not_full = threading.Condition(self._lock)
        self._not_empty = threading.Condition(self._lock)
        self._shutdown = False

    def put(self, item: Any) -> None:
        """Add an item to the queue. Blocks if full until space is available or shutdown."""
        with self._not_full:
            # While loop correctly handles spurious wakeups
            while len(self._buffer) == self._capacity and not self._shutdown:
                self._not_full.wait()
            
            if self._shutdown:
                raise QueueShutdownError("Queue has been shut down")
                
            self._buffer.append(item)
            # Wake one waiting consumer
            self._not_empty.notify(...
```
</details>

<details><summary><b>grok-4.20</b> — score: 9/10, 1122 tokens, 9.6s, 117.4 tok/s</summary>

```
**Implementation**

```python
from __future__ import annotations
import threading
from collections.abc import Iterable
from typing import TypeVar, Generic

T = TypeVar("T")


class BoundedQueue(Generic[T]):
    """Thread-safe bounded producer-consumer queue with graceful shutdown."""

    def __init__(self, capacity: int = 10) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")

        self.capacity = capacity
        self._buffer: list[T] = []
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._not_full = threading.Condition(self._lock)
        self._shutdown = False
        self._producers_finished = 0
        self._expected_producers = 0

    def put(self, item: T) -> None:
        """Put an item into the queue. Blocks if the queue is full.
        Returns immediately if shutdown has been called."""
        with self._not_full:
            while len(self._buffer) == self.capacity and not self._shutdown:
                self._not_full.wait()  # handles spurious wakeups via the while loop

            if self._shutdown:
                return

            self._buffer.append(item)
            self._not_empty.notify(1)  # wake one consumer

    def get(self) -> T | None:
        """Remove and return an item from the queue. Blocks if the queue is empty.
        Returns None when the queue is shut down and empty."""
        with self._not_empty:
            while not self._buffe...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 1/10, 0 tokens, 255.0s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 9/10, 2792 tokens, 109.6s, 25.5 tok/s</summary>

```
Here's a thread-safe bounded producer-consumer queue implementation with all the requirements:

```python
import threading
import time
import random
from typing import Optional, Any, List
from threading import Lock, Condition


class BoundedBlockingQueue:
    """Thread-safe bounded blocking queue with graceful shutdown capability."""
    
    def __init__(self, capacity: int) -> None:
        """
        Initialize the bounded blocking queue.
        
        Args:
            capacity: Maximum number of items the queue can hold
        """
        if capacity <= 0:
            raise ValueError("Capacity must be positive")
        
        self.capacity = capacity
        self.buffer: List[Any] = []
        self.lock = Lock()
        self.not_empty = Condition(self.lock)  # Signaled when queue is not empty
        self.not_full = Condition(self.lock)   # Signaled when queue is not full
        self.shutdown_flag = False
        self.active_operations = 0  # Track active put/get operations
        
    def put(self, item: Any, timeout: Optional[float] = None) -> bool:
        """
        Put an item into the queue.
        
        Args:
            item: The item to add to the queue
            timeout: Maximum time to wait (in seconds) or None to wait indefinitely
            
        Returns:
            True if item was successfully added, False if shutdown occurred
            
        Raises:
            RuntimeError: If called after shutdown
        """
        with sel...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 1803 tokens, 28.0s, 64.3 tok/s</summary>

```
Here's a thread-safe bounded producer-consumer queue implementation using only threading primitives:

```python
import threading
from collections import deque
from typing import Any, Deque, Optional

class BoundedProducerConsumerQueue:
    """
    A thread-safe bounded producer-consumer queue using threading primitives.
    Supports multiple producers and consumers with graceful shutdown.
    """
    
    def __init__(self, capacity: int) -> None:
        """
        Initialize the bounded queue with fixed capacity.
        
        Args:
            capacity: Maximum number of items the queue can hold
            
        Raises:
            ValueError: If capacity is not positive
        """
        if capacity <= 0:
            raise ValueError("Capacity must be a positive integer")
            
        self._capacity = capacity
        self._buffer: Deque[Any] = deque()
        self._lock = threading.Lock()
        self._not_full = threading.Condition(self._lock)
        self._not_empty = threading.Condition(self._lock)
        self._shutdown_flag = False
    
    def put(self, item: Any) -> bool:
        """
        Put an item into the queue. Blocks if queue is full until space is available
        or until shutdown is called.
        
        Args:
            item: The item to add to the queue
            
        Returns:
            True if item was successfully added, False if queue was shut down
        """
        with self._not_full:
            # Wait while que...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 2864 tokens, 10.3s, 279.1 tok/s</summary>

```
```python
import threading
import time
from collections import deque
from typing import Any, Deque, Optional

class ThreadSafeBoundedQueue:
    """
    A thread-safe bounded producer-consumer queue.

    This queue has a fixed capacity and supports multiple producer and
    consumer threads. Producers block when the queue is full, and consumers
    block when the queue is empty. It also supports graceful shutdown.
    """

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Capacity must be a positive integer")

        self._capacity: int = capacity
        self._buffer: Deque[Any] = deque()
        self._lock: threading.Lock = threading.Lock()
        self._not_full: threading.Condition = threading.Condition(self._lock)
        self._not_empty: threading.Condition = threading.Condition(self._lock)
        self._shutdown_requested: bool = False
        self._shutdown_complete: threading.Event = threading.Event()

    def put(self, item: Any) -> None:
        """
        Adds an item to the queue.

        Blocks if the queue is full until space becomes available or shutdown
        is requested.

        Args:
            item: The item to add to the queue.

        Raises:
            RuntimeError: If put() is called after shutdown() has been initiated.
        """
        with self._lock:
            while self._is_shutdown_requested_unsafe():
                raise RuntimeError("Cannot put item after shutdown has been requested.")...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 9/10, 985 tokens, 15.8s, 62.3 tok/s</summary>

```
Here's a **thread-safe LRU buffer** that implements the **bounded producer-consumer queue** using only **threading primitives** (like `Lock`, `Condition`, and `threading.Event`). It includes:

- **Fixed capacity buffer**
- **Multiple producers** that call `put(item)` — **blocks** when full
- **Multiple consumers** that call `get()` — **blocks** when empty
- **Graceful shutdown** with `shutdown()`
- **Spurious wakeups** handling using `Condition` and `wait()`/`notify()`

We will also include **type hints** and a **test** that runs **3 producers** and **3 consumers** concurrently.

---

### ✅ Python Implementation

```python
import threading
import time
from typing import Any, List, Optional

class LRUBoundedQueue:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.queue: List[Any] = []
        self.lock = threading.Lock()
        self.not_full = threading.Condition(self.lock)
        self.not_empty = threading.Condition(self.lock)
        self.not_shutdown = threading.Condition(self.lock)
        self.is_shutdown = False

    def put(self, item: Any) -> None:
        if self.is_shutdown:
            raise Exception("Queue is shutdown")

        with self.lock:
            while self.is_shutdown:
                self.not_shutdown.wait()

            if len(self.queue) >= self.capacity:
                self.not_full.wait()
            else:
                self.queue.append(item)
                self.not_empty.notify()

    def get(self) -> Any:...
```
</details>

### CODING_API_DESIGN

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1778 tokens, 39.0s, 45.5 tok/s</summary>

```
Here is a complete implementation of a Task Management REST API using Flask.

### Implementation

```python
from flask import Flask, request, jsonify, Response
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import uuid

app = Flask(__name__)

# --- Models & Storage ---

@dataclass
class Task:
    id: str
    title: str
    description: str
    priority: str  # low, medium, high
    status: str    # pending, completed
    is_deleted: bool = False

# In-memory database
tasks_db: Dict[str, Task] = {}

# --- Helpers ---

def error_response(message: str, status_code: int) -> Response:
    """Consistent error response format."""
    return jsonify({"error": message, "status": status_code}), status_code

def validate_task_data(data: Any, partial: bool = False) -> Optional[str]:
    """Validates task input. 'partial' allows for PUT requests."""
    if not partial:
        required = ["title", "description", "priority"]
        for field in required:
            if field not in data:
                return f"Missing required field: {field}"

    if "priority" in data and data["priority"] not in ["low", "medium", "high"]:
        return "Priority must be one of: low, medium, high"
    
    if "status" in data and data["status"] not in ["pending", "completed"]:
        return "Status must be one of: pending, completed"
    
    return None

# --- Endpoints ---

@app.route('/tasks', methods=['POST'])
def create_task() -> Response:
    data = reques...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 1987 tokens, 159.8s, 12.4 tok/s</summary>

```
Here's a complete, production-ready Flask implementation that meets all your requirements. It includes strict input validation, consistent error formatting, type annotations, and in-memory storage.

### 📦 `app.py`

```python
from flask import Flask, request, jsonify
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timezone

app = Flask(__name__)

# In-memory storage
tasks_db: List[Dict[str, Any]] = []
next_id: int = 1

# Validation constants
VALID_PRIORITIES: set = {"low", "medium", "high"}
VALID_STATUSES: set = {"pending", "in_progress", "completed"}


def error_response(message: str, status_code: int) -> Tuple[Dict[str, str], int]:
    """Returns a consistent JSON error response."""
    return {"error": message}, status_code


def validate_task_payload(data: Optional[Dict[str, Any]], is_update: bool = False) -> Optional[Tuple[Dict[str, str], int]]:
    """Validates task creation/update payloads."""
    if data is None:
        return error_response("Request body must be valid JSON", 400)

    if not is_update:
        title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            return error_response("'title' is required and must be a non-empty string", 400)

    priority = data.get("priority")
    if priority is not None and priority not in VALID_PRIORITIES:
        return error_response(f"'priority' must be one of: {', '.join(sorted(VALID_PRIORITIES))}", 400)

    status = data.get("status")
    if stat...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 1903 tokens, 14.5s, 131.5 tok/s</summary>

```
**Task Management REST API with Flask**

Here's a complete, production-ready implementation:

```python
from flask import Flask, jsonify, request
from typing import Dict, List, Optional, Any
from datetime import datetime
import uuid
from enum import Enum

app = Flask(__name__)

# Enums
class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class Status(str, Enum):
    TODO = "todo"
    IN_PROGRESS = "in_progress"
    DONE = "done"

# In-memory storage
tasks: Dict[str, Dict] = {}
deleted_tasks: set = set()

# Helper functions
def validate_priority(priority: str) -> bool:
    return priority in [p.value for p in Priority]

def validate_status(status: str) -> bool:
    return status in [s.value for s in Status]

def error_response(message: str, status_code: int = 400) -> tuple:
    return jsonify({
        "error": message,
        "timestamp": datetime.utcnow().isoformat()
    }), status_code

def success_response(data: Any, status_code: int = 200) -> tuple:
    return jsonify(data), status_code


# ==================== ENDPOINTS ====================

@app.route('/tasks', methods=['POST'])
def create_task():
    """Create a new task"""
    data = request.get_json()
    
    if not data:
        return error_response("No JSON data provided", 400)
    
    title = data.get('title')
    description = data.get('description')
    priority = data.get('priority', 'medium').lower()
    
    # Input validation
    if not title or not isinstance(title, str) o...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 0/10, 0 tokens, 339.3s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 3184 tokens, 127.1s, 25.1 tok/s</summary>

```
I'll design a comprehensive Flask REST API for a task management system with all the requested features.

```python
from flask import Flask, request, jsonify
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import uuid

app = Flask(__name__)

# ========== Data Models ==========
class Task:
    def __init__(self, title: str, description: str, priority: str):
        self.id = str(uuid.uuid4())
        self.title = title
        self.description = description
        self.priority = priority
        self.status = "pending"  # pending, in_progress, completed
        self.created_at = datetime.now().isoformat()
        self.updated_at = datetime.now().isoformat()
        self.deleted = False
        self.deleted_at = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "priority": self.priority,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "deleted": self.deleted,
            "deleted_at": self.deleted_at
        }

# ========== In-Memory Storage ==========
tasks_db: Dict[str, Task] = {}

# ========== Helper Functions ==========
def validate_priority(priority: str) -> bool:
    """Validate priority value"""
    return priority.lower() in ["low", "medium", "high"]

def validate_status(status: str) -> bool:
    """Validate status value""...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 2733 tokens, 36.1s, 75.8 tok/s</summary>

```
Here's a comprehensive Flask REST API implementation for a task management system with all the requested features:

```python
from flask import Flask, request, jsonify
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import uuid
from datetime import datetime

app = Flask(__name__)

# Enums for validation
class Priority(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class Status(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"

# Data model
@dataclass
class Task:
    id: str
    title: str
    description: str
    priority: str
    status: str
    created_at: str
    updated_at: str
    deleted: bool = False

# In-memory storage
tasks_db: Dict[str, Task] = {}

# Helper functions
def validate_priority(priority: str) -> bool:
    """Validate priority value"""
    try:
        Priority(priority)
        return True
    except ValueError:
        return False

def validate_status(status: str) -> bool:
    """Validate status value"""
    try:
        Status(status)
        return True
    except ValueError:
        return False

def error_response(message: str, status_code: int, details: Optional[List[str]] = None) -> Tuple:
    """Create consistent error response format"""
    response = {
        "error": {
            "message": message,
            "status_code": status_code,
            "details": details or []
        }
    }
   ...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 4636 tokens, 11.3s, 410.5 tok/s</summary>

```
Let's design a Python REST API for a task management system using Flask.

## Project Structure

```
task_manager/
├── app.py
├── models.py
├── utils.py
└── requirements.txt
```

## `requirements.txt`

```
Flask==2.3.3
marshmallow==3.20.1
```

## `models.py`

This file will define our task structure and the schema for validation and serialization.

```python
from enum import Enum
from typing import Optional, Dict, Any
from marshmallow import Schema, fields, validate, ValidationError

class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class TaskStatus(str, Enum):
    TODO = "todo"
    IN_PROGRESS = "in_progress"
    DONE = "done"

class Task:
    def __init__(self, id: int, title: str, description: Optional[str] = None, priority: Priority = Priority.LOW, status: TaskStatus = TaskStatus.TODO, is_deleted: bool = False):
        self.id = id
        self.title = title
        self.description = description
        self.priority = priority
        self.status = status
        self.is_deleted = is_deleted

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "priority": self.priority.value,
            "status": self.status.value,
            "is_deleted": self.is_deleted,
        }

class TaskSchema(Schema):
    id = fields.Int(dump_only=True)
    title = fields.Str(required=True, validate=validate.Length(min=1))
    description ...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1977 tokens, 33.0s, 59.9 tok/s</summary>

```
Here's a complete implementation of a **Python REST API using Flask** for a **Task Management System**. It includes:

- **Endpoints** for creating, listing, retrieving, updating, and soft-deleting tasks.
- **Input validation** using `Flask-WTF`.
- **Type annotations** using `typing`.
- **In-memory storage** using a dictionary.
- **Consistent error response format** with status codes.
- **Example `curl` commands**.

---

## ✅ Prerequisites

Install Flask and Flask-WTF:

```bash
pip install Flask Flask-WTF
```

---

## 📁 Project Structure

```
task_manager/
│
├── app.py
├── models.py
└── requirements.txt
```

---

## 📄 `models.py`

```python
from typing import List, Optional, Dict
from datetime import datetime

class Task:
    def __init__(self, id: int, title: str, description: str, priority: str, status: str = "pending", created_at: datetime = None):
        self.id = id
        self.title = title
        self.description = description
        self.priority = priority
        self.status = status
        self.created_at = created_at or datetime.now()

    def __repr__(self):
        return f"Task(id={self.id}, title='{self.title}', description='{self.description}', priority='{self.priority}', status='{self.status}')"

    def update(self, title: Optional[str] = None, description: Optional[str] = None, priority: Optional[str] = None, status: Optional[str] = None):
        if title:
            self.title = title
        if description:
            self.description = descriptio...
```
</details>

### CODING_MIDDLEWARE

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1909 tokens, 65.8s, 29.0 tok/s</summary>

```
Here is a professional implementation of the Middleware Chain pattern in Python.

### Implementation

```python
import time
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field

# Setup basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MiddlewareChain")

@dataclass
class Request:
    method: str
    path: str
    headers: Dict[str, str]
    ip: str
    body: Any = None

@dataclass
class Response:
    status: int
    body: str
    headers: Dict[str, str] = field(default_factory=dict)

class Middleware(ABC):
    """Base class for all middleware components."""
    @abstractmethod
    def process_request(self, request: Request, next_middleware: Callable[[Request], Response]) -> Response:
        pass

class MiddlewareChain:
    """Orchestrates the execution of a sequence of middlewares."""
    def __init__(self, middlewares: List[Middleware], final_handler: Callable[[Request], Response]):
        self.middlewares = middlewares
        self.final_handler = final_handler

    def handle(self, request: Request) -> Response:
        try:
            # We create a recursive chain of calls
            return self._execute_chain(0, request)
        except Exception as e:
            logger.error(f"Unhandled exception in chain: {str(e)}")
            return Response(status=500, body="Internal Server Error")

    def _execute_chain(self, index: int, request: Reques...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 2571 tokens, 203.6s, 12.6 tok/s</summary>

```
Here's a complete, production-ready implementation with type hints, proper error handling, and a comprehensive test suite.

```python
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any

# Configure basic logging for demonstration
logging.basicConfig(level=logging.INFO, format="%(message)s")

# =============================================================================
# 1. Data Models
# =============================================================================
@dataclass
class Request:
    method: str
    path: str
    headers: Dict[str, str] = field(default_factory=dict)
    ip: str = "127.0.0.1"
    # Additional fields like body, query_params, etc. can be added here

@dataclass
class Response:
    status_code: int
    headers: Dict[str, str] = field(default_factory=dict)
    body: str = ""

# =============================================================================
# 2. Middleware Base Class & Chain
# =============================================================================
class Middleware(ABC):
    """
    Base class for HTTP middlewares.
    next_handler is a callable that executes the remaining chain.
    Return a Response to short-circuit, or call next_handler() to continue.
    """
    @abstractmethod
    def process_request(self, request: Request, next_handler: Callable[[], Response]) -> Response:
        pass

class MiddlewareChain:
    def __init...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 2446 tokens, 17.3s, 141.6 tok/s</summary>

```
**Here's a complete implementation of a Python Middleware Chain pattern for HTTP request processing:**

```python
from typing import List, Callable, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import time
import logging
from collections import defaultdict

# Simple request/response models
@dataclass
class Request:
    method: str
    path: str
    headers: Dict[str, str]
    ip: str
    body: Optional[Any] = None


@dataclass
class Response:
    status_code: int
    body: Any = None
    headers: Dict[str, str] = None

    def __post_init__(self):
        if self.headers is None:
            self.headers = {}


class Middleware:
    """Base class for all middleware."""
    
    def process_request(self, request: Request) -> Optional[Response]:
        """
        Process the request and return a Response to short-circuit,
        or None to continue to the next middleware/handler.
        """
        raise NotImplementedError("Middleware must implement process_request")


class MiddlewareChain:
    """Chains multiple middlewares and executes them in order."""
    
    def __init__(self, middlewares: List[Middleware], handler: Callable[[Request], Response]):
        self.middlewares = middlewares
        self.handler = handler
        self.logger = logging.getLogger(__name__)
    
    def handle(self, request: Request) -> Response:
        """Process request through middleware chain and final handler."""
        start_time = ti...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 0/10, 0 tokens, 287.7s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 5122 tokens, 231.7s, 22.1 tok/s</summary>

```
Here's a complete implementation of the middleware chain pattern for HTTP request processing:

```python
from __future__ import annotations
import time
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from collections import defaultdict
from datetime import datetime, timedelta
import json
from http import HTTPStatus
import traceback


# ==================== Data Models ====================

@dataclass
class HttpRequest:
    """Represents an HTTP request."""
    method: str
    path: str
    headers: Dict[str, str] = field(default_factory=dict)
    body: Optional[Any] = None
    ip: str = "127.0.0.1"
    query_params: Dict[str, str] = field(default_factory=dict)
    
    def get_header(self, name: str, default: Optional[str] = None) -> Optional[str]:
        """Get a header case-insensitively."""
        name_lower = name.lower()
        for key, value in self.headers.items():
            if key.lower() == name_lower:
                return value
        return default


@dataclass
class HttpResponse:
    """Represents an HTTP response."""
    status_code: int
    body: Optional[Any] = None
    headers: Dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert response to dictionary for serialization."""
        return {
            "status_code": self.status_code,
            "body": self.body,
            "headers": self.header...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 2892 tokens, 38.7s, 74.6 tok/s</summary>

```
```python
from typing import Callable, Dict, List, Optional, Any
import time
from dataclasses import dataclass, field
from collections import defaultdict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class HTTPRequest:
    """Represents an HTTP request."""
    method: str
    path: str
    headers: Dict[str, str] = field(default_factory=dict)
    body: Optional[str] = None
    client_ip: str = "127.0.0.1"
    timestamp: float = field(default_factory=time.time)


@dataclass
class HTTPResponse:
    """Represents an HTTP response."""
    status_code: int
    headers: Dict[str, str] = field(default_factory=dict)
    body: Optional[str] = None


class Middleware:
    """Base class for all middleware components."""
    
    def process_request(self, request: HTTPRequest, 
                       next_middleware: Callable[[HTTPRequest], HTTPResponse]) -> HTTPResponse:
        """
        Process the HTTP request.
        
        Args:
            request: The incoming HTTP request
            next_middleware: Function to call the next middleware in chain
            
        Returns:
            HTTPResponse object
        """
        # Default implementation just passes to next middleware
        return next_middleware(request)


class MiddlewareChain:
    """Manages a chain of middleware components."""
    
    def __init__(self):
        self.middlewares: List[Middleware] = []
    
    def add_middlew...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 4115 tokens, 9.9s, 415.5 tok/s</summary>

```
Let's build a robust Python middleware chain for HTTP request processing.

## 1. Middleware Base Class

```python
from typing import Any, Callable, Dict, Optional, Protocol, Tuple, Union

# Define a type for the request and response objects.
# In a real-world scenario, these would be specific framework objects
# like Flask's Request/Response or Django's HttpRequest/HttpResponse.
# For this example, we'll use dictionaries.
Request = Dict[str, Any]
Response = Dict[str, Any]

class Middleware(Protocol):
    """
    Protocol for middleware components.
    Each middleware must implement the process_request method.
    """
    def process_request(self, request: Request, next_handler: Callable[[Request], Response]) -> Response:
        """
        Processes an incoming HTTP request.

        Args:
            request: The incoming request object.
            next_handler: A callable that represents the next middleware in the chain
                          or the final request handler.

        Returns:
            A response object. If the middleware short-circuits, it returns a
            response directly. Otherwise, it calls next_handler and returns its result.
        """
        ...

```

## 2. Middleware Chain

```python
import time
from typing import List, Callable, Dict, Any

class MiddlewareChain:
    """
    Manages a chain of middleware and processes requests through them.
    """
    def __init__(self, middlewares: List[Middleware], final_handler: Callable[[Request], R...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 2601 tokens, 44.5s, 58.4 tok/s</summary>

```
Here's a complete implementation of a **thread-safe LRU cache** in Python that also includes **HTTP middleware** for a **bounded producer** pattern. The implementation includes:

- **Type hints**
- **Middleware base class**
- **Middleware chain**
- **AuthMiddleware**
- **RateLimitMiddleware**
- **LoggingMiddleware**
- **CorsMiddleware**
- **Error handling**
- **Tests using `unittest`**

---

## ✅ Full Implementation

```python
from typing import Optional, Callable, Dict, Any
import logging
import heapq
import time
from threading import Lock
from http.server import BaseHTTPRequestHandler
from http.server import HTTPServer
from functools import wraps
from abc import ABC, abstractmethod
import json
import os

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# LRU Cache with thread-safe
class LRUCache:
    def __init__(self, max_size: int = 100):
        self.cache: Dict[Any, Any] = {}
        self.max_size: int = max_size
        self.items: List[Tuple[Any, Any]] = []
        self.lock: Lock = Lock()

    def get(self, key: Any) -> Optional[Any]:
        with self.lock:
            for i, (k, v) in enumerate(self.items):
                if k == key:
                    # Move to the end to mark as used
                    self.items.pop(i)
                    self.items.append((key, v))
                    return v
            return None

    def put(self, key: Any, value: Any) -> ...
```
</details>

### CODING_REGEX

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1208 tokens, 24.2s, 50.0 tok/s</summary>

```
Here is the complete Python implementation. I have used the `re` module with specific patterns to handle the requested formats.

```python
import re

def extract_structured_data(text: str) -> dict:
    """
    Extracts emails, phone numbers, URLs, dates, and dollar amounts from unstructured text.
    """
    # 1. Emails: Standard alphanumeric/dot/underscore/plus/minus pattern
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    
    # 2. Phone Numbers: 
    # Handles: 555-123-4567, (555) 123-4567, 555.123.4567, +1 555 123 4567
    phone_pattern = r'(?:\+1\s)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}'
    
    # 3. URLs: http or https followed by non-whitespace characters
    url_pattern = r'https?://[^\s]+'
    
    # 4. Dates:
    # YYYY-MM-DD | MM/DD/YYYY | Month DD, YYYY
    date_pattern = r'(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s\d{1,2},\s\d{4})'
    
    # 5. Dollar Amounts:
    # Handles: $1,234.56, $100, $.99
    amount_pattern = r'\$\d{0,3}(?:,\d{3})*(?:\.\d{2})?'

    return {
        "emails": re.findall(email_pattern, text),
        "phones": re.findall(phone_pattern, text),
        "urls": re.findall(url_pattern, text),
        "dates": re.findall(date_pattern, text),
        "amounts": re.findall(amount_pattern, text)
    }

# ==========================================
# Test Cases
# ==========================================
test_cases = [
    # Case 1: ...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 1422 tokens, 170.3s, 8.4 tok/s</summary>

```
Here's a complete, production-ready implementation with detailed regex patterns and 5 comprehensive test cases:

```python
import re

def extract_structured_data(text: str) -> dict:
    """
    Extracts emails, phone numbers, URLs, dates, and dollar amounts from unstructured text.
    """
    # 1. Email addresses
    emails = re.findall(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', text)
    
    # 2. Phone numbers (covers the 4 specified formats)
    phones = re.findall(
        r'(?:\+1\s)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}', 
        text
    )
    
    # 3. URLs (http/https)
    urls = re.findall(r'https?://[^\s<>"]+', text)
    # Clean common trailing punctuation that often follows URLs in prose
    urls = [url.rstrip('.,;:!?') for url in urls]
    
    # 4. Dates (YYYY-MM-DD, MM/DD/YYYY, Month DD, YYYY)
    dates = re.findall(
        r'\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s\d{1,2},\s\d{4}',
        text,
        re.IGNORECASE
    )
    
    # 5. Dollar amounts ($1,234.56, $100, $.99)
    amounts = re.findall(r'\$[0-9,]+(?:\.\d+)?|\$\.\d+', text)
    
    return {
        'emails': emails,
        'phones': phones,
        'urls': urls,
        'dates': dates,
        'amounts': amounts
    }

# ==========================
# TEST CASES
# ==========================
if __name__ == "__main__":
    test_cases = [
        # Case 1: Basic mixed content
        "Contact us at ...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 1358 tokens, 10.5s, 128.8 tok/s</summary>

```
**Here's the complete solution:**

```python
import re
from typing import Dict, List

def extract_structured_data(text: str) -> Dict[str, List[str]]:
    """
    Extracts structured data from unstructured text using regex.
    Returns a dictionary with emails, phones, urls, dates, and amounts.
    """
    data = {
        "emails": [],
        "phones": [],
        "urls": [],
        "dates": [],
        "amounts": []
    }
    
    # (1) Email addresses
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    data["emails"] = re.findall(email_pattern, text)
    
    # (2) Phone numbers - multiple formats
    phone_patterns = [
        r'\b\d{3}[-.]\d{3}[-.]\d{4}\b',                    # 555-123-4567, 555.123.4567
        r'\(\d{3}\)\s?\d{3}[-.]\d{4}\b',                   # (555) 123-4567, (555)123-4567
        r'\b\+?1?\s?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b' # +1 555 123 4567, 555 123 4567
    ]
    phones = []
    for pattern in phone_patterns:
        phones.extend(re.findall(pattern, text))
    # Remove duplicates while preserving order
    data["phones"] = list(dict.fromkeys(phones))
    
    # (3) URLs (http/https)
    url_pattern = r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+[^\s<>"\']*'
    data["urls"] = re.findall(url_pattern, text)
    
    # (4) Dates - multiple formats
    date_patterns = [
        r'\b\d{4}-\d{2}-\d{2}\b',                          # YYYY-MM-DD
        r'\b\d{1,2}/\d{1,2}/\d{4}\b',                      # MM/DD/YYYY
        r'\b(?...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 0/10, 0 tokens, 383.8s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 1674 tokens, 46.2s, 36.2 tok/s</summary>

```
Here's a Python function that extracts structured data from text using regex patterns:

```python
import re
from typing import Dict, List

def extract_structured_data(text: str) -> Dict[str, List[str]]:
    """
    Extract structured data from unstructured text.
    
    Args:
        text: Input text containing unstructured data
        
    Returns:
        Dictionary with keys: emails, phones, urls, dates, amounts
    """
    
    # 1. Email addresses
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    emails = re.findall(email_pattern, text)
    
    # 2. Phone numbers
    phone_patterns = [
        r'\d{3}[-\.]\d{3}[-\.]\d{4}',  # 555-123-4567, 555.123.4567
        r'\(\d{3}\)\s?\d{3}[-\.]\d{4}',  # (555) 123-4567
        r'\+\d{1,3}\s?\d{3}\s?\d{3}\s?\d{4}',  # +1 555 123 4567
    ]
    phones = []
    for pattern in phone_patterns:
        phones.extend(re.findall(pattern, text))
    
    # 3. URLs
    url_pattern = r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+(?:[/?#][^\s]*)?'
    urls = re.findall(url_pattern, text)
    
    # 4. Dates
    date_patterns = [
        r'\b\d{4}-\d{2}-\d{2}\b',  # YYYY-MM-DD
        r'\b\d{2}/\d{2}/\d{4}\b',  # MM/DD/YYYY
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},?\s?\d{4}\b',  # Month DD, YYYY
    ]
    dates = []
    for pattern in date_patterns:
        dates.extend(re.findall(pattern, text, re.IGNORECASE))
    
    # 5. Dollar amounts
    amount_pattern = r'\$\d{1,3}(?:,\d{3}...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 2139 tokens, 64.0s, 33.4 tok/s</summary>

```
```python
import re
from typing import Dict, List

def extract_structured_data(text: str) -> Dict[str, List[str]]:
    """
    Extract structured data from unstructured text using regex patterns.
    
    Args:
        text: Input text containing various data formats
        
    Returns:
        Dictionary with keys: emails, phones, urls, dates, amounts
        Each key maps to a list of extracted strings
    """
    
    # Initialize result dictionary
    result = {
        "emails": [],
        "phones": [],
        "urls": [],
        "dates": [],
        "amounts": []
    }
    
    # 1. Email pattern
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    result["emails"] = re.findall(email_pattern, text)
    
    # 2. Phone number patterns (multiple formats)
    phone_patterns = [
        r'\b\d{3}[-.]\d{3}[-.]\d{4}\b',  # 555-123-4567 or 555.123.4567
        r'\(\d{3}\)\s*\d{3}[-.]\d{4}',   # (555) 123-4567
        r'\+\d{1,2}\s\d{3}\s\d{3}\s\d{4}' # +1 555 123 4567
    ]
    
    phones = []
    for pattern in phone_patterns:
        phones.extend(re.findall(pattern, text))
    result["phones"] = phones
    
    # 3. URL pattern (http/https)
    url_pattern = r'https?://[^\s<>"]+|www\.[^\s<>"]+'
    result["urls"] = re.findall(url_pattern, text)
    
    # 4. Date patterns (multiple formats)
    date_patterns = [
        r'\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b',  # YYYY-MM-DD or YYYY/MM/DD
        r'\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b',  # MM/DD/YYYY or ...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 2183 tokens, 5.8s, 374.1 tok/s</summary>

```
```python
import re

def extract_structured_data(text: str) -> dict:
    """
    Extracts structured data (emails, phones, URLs, dates, dollar amounts)
    from unstructured text using regular expressions.

    Args:
        text: The input unstructured text string.

    Returns:
        A dictionary with keys: 'emails', 'phones', 'urls', 'dates', 'amounts',
        each containing a list of extracted strings.
    """

    structured_data = {
        "emails": [],
        "phones": [],
        "urls": [],
        "dates": [],
        "amounts": []
    }

    # 1. Extract Email Addresses
    email_regex = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    structured_data["emails"] = re.findall(email_regex, text)

    # 2. Extract Phone Numbers
    # Formats: 555-123-4567, (555) 123-4567, 555.123.4567, +1 555 123 4567
    phone_regex = r'(?:\+1\s?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}'
    structured_data["phones"] = re.findall(phone_regex, text)

    # 3. Extract URLs (http/https)
    url_regex = r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+'
    structured_data["urls"] = re.findall(url_regex, text)

    # 4. Extract Dates
    # Formats: YYYY-MM-DD, MM/DD/YYYY, Month DD, YYYY
    # YYYY-MM-DD
    date_regex_ymd = r'\d{4}-\d{2}-\d{2}'
    structured_data["dates"].extend(re.findall(date_regex_ymd, text))

    # MM/DD/YYYY
    date_regex_mdy = r'\d{2}/\d{2}/\d{4}'
    structured_data["dates"].extend(re.findall(date_regex_mdy, text))

    # Month DD, YYYY (e.g., January...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1472 tokens, 24.4s, 60.4 tok/s</summary>

```
Here's a Python function that extracts **emails**, **phone numbers**, **URLs**, **dates**, and **dollar amounts** from a given string using **regular expressions**. It returns a dictionary with the extracted data in separate lists.

---

### ✅ **Python Function: `extract_info`**

```python
import re

def extract_info(text: str) -> dict:
    # Extract emails
    emails = re.findall(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', text)
    
    # Extract phone numbers in various formats
    phone_numbers = re.findall(
        r'''
        (?:\+1\s?)?            # Optional country code
        (?:\(?([0-9]{3})\)?\s?)?  # Optional area code with parentheses
        (?:([0-9]{3})\s?)?     # Optional first 3 digits
        (?:([0-9]{4})\s?)?     # Optional last 4 digits
        ''',
        text,
        re.VERBOSE
    )
    phone_numbers = [num for num in phone_numbers if num]  # Remove empty strings

    # Extract URLs (http/https)
    urls = re.findall(r'https?://\S+', text)

    # Extract dates in various formats
    date_patterns = [
        r'\b\d{4}-\d{2}-\d{2}\b',        # YYYY-MM-DD
        r'\b\d{2}/\d{2}/\d{4}\b',       # MM/DD/YYYY
        r'\b([a-zA-Z]+)\s+\d{1,2}\s+\d{1,4}\b',  # Month DD, YYYY
        r'\b\d{4}\s+\d{1,2}\s+\d{1,4}\b',            # YYYY, DD, MM
        r'\b([a-zA-Z]+)\s+\d{1,2}\s+\d{1,4}\b',     # Month DD, YYYY
        r'\b\d{4}-\d{2}-\d{2}\b',        # YYYY-MM-DD
        r'\b\d{2}/\d{2}/\d{4}\b',       # MM/DD/YYYY
        r'\b([a-zA-Z]+)\s+\d{1,...
```
</details>

### CODING_TEMPLATE_ENGINE

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1824 tokens, 63.4s, 28.8 tok/s</summary>

```
Here is a complete implementation of a simple template engine. It uses regular expressions to tokenize the template and a recursive descent-style parser to handle nested blocks (ifs and fors).

```python
import re
from typing import Any, Dict, List, Union

def get_value(path: str, context: Dict[str, Any]) -> Any:
    """Resolves nested access like 'user.name' from the context."""
    parts = path.split('.')
    current = context
    try:
        for part in parts:
            if isinstance(current, dict):
                current = current.get(part, "")
            else:
                return ""
        return current
    except (KeyError, TypeError):
        return ""

def render(template: str, context: Dict[str, Any]) -> str:
    # Tokenize the template into text, variables, and control tags
    # Pattern matches: {{ var }}, {% tag %}, or plain text
    tokens = re.split(r'(\{\{.*?\}\}|\{%.*?%\})', template, flags=re.DOTALL)
    
    def parse(token_list: List[str], ctx: Dict[str, Any]) -> str:
        result = []
        while token_list:
            token = token_list.pop(0)
            if not token:
                continue
            
            # 1. Variable Substitution: {{ var }}
            if token.startswith('{{'):
                var_name = token[2:-2].strip()
                val = get_value(var_name, ctx)
                result.append(str(val) if val is not None else "")
            
            # 2. Control Blocks: {% tag %}
            elif token.startswith(...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 2156 tokens, 234.6s, 9.2 tok/s</summary>

```
Here's a complete, from-scratch implementation of a simple template engine with type hints, recursive parsing for nested structures, and comprehensive test cases.

```python
import re
from typing import Any, Dict, List, Tuple

def resolve_var(expr: str, context: dict) -> Any:
    """Resolve a dot-separated variable path from the context."""
    parts = expr.split('.')
    val: Any = context
    for part in parts:
        if isinstance(val, dict) and part in val:
            val = val[part]
        else:
            return ''
    return val

def tokenize(template: str) -> List[Tuple[str, ...]]:
    """Split template into tokens: text, var, if, else, endif, for, endfor."""
    pattern = re.compile(r'(\{\{.*?\}\}|\{%.*?%\})')
    parts = pattern.split(template)
    tokens: List[Tuple[str, ...]] = []
    for part in parts:
        if not part:
            continue
        stripped = part.strip()
        if stripped.startswith('{{') and stripped.endswith('}}'):
            tokens.append(('var', stripped[2:-2].strip()))
        elif stripped.startswith('{%') and stripped.endswith('%}'):
            content = stripped[2:-2].strip()
            if content.startswith('if '):
                tokens.append(('if', content[3:].strip()))
            elif content == 'else':
                tokens.append(('else',))
            elif content == 'endif':
                tokens.append(('endif',))
            elif content.startswith('for '):
                match = re.match(r'(\w+)\s+in\s+(.+)', ...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 2760 tokens, 18.4s, 150.2 tok/s</summary>

```
**Simple Template Engine Implementation**

```python
from typing import Any, Dict


def render(template: str, context: Dict[str, Any]) -> str:
    """
    Simple template engine supporting variables, if/else, for loops, and nested access.
    """
    i = 0
    result = []
    length = len(template)
    
    def parse_expression(expr: str) -> Any:
        """Evaluate a simple expression against context."""
        expr = expr.strip()
        if not expr:
            return None
            
        # Handle dotted notation (nested access)
        parts = expr.split('.')
        value = context
        for part in parts:
            if isinstance(value, dict):
                value = value.get(part)
            elif hasattr(value, part):  # Support for objects if needed
                value = getattr(value, part)
            else:
                return None
        return value
    
    def evaluate_condition(expr: str) -> bool:
        """Evaluate a condition."""
        value = parse_expression(expr)
        if value is None:
            return False
        if isinstance(value, (bool, int, float)):
            return bool(value)
        if isinstance(value, (list, dict, str)):
            return len(value) > 0
        return bool(value)
    
    while i < length:
        if template[i:i+2] == '{{':
            # Variable substitution
            end = template.find('}}', i)
            if end == -1:
                result.append(template[i:])
                break
        ...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 0/10, 0 tokens, 298.3s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 4096 tokens, 108.0s, 37.9 tok/s</summary>

```
```python
from typing import Any, Dict, List, Tuple, Optional
import re


class TemplateEngine:
    """Simple template engine with variable substitution, conditionals, and loops."""
    
    def __init__(self):
        # Regex patterns for parsing
        self.var_pattern = r'{{\s*(.*?)\s*}}'  # {{ variable.path }}
        self.tag_pattern = r'{%\s*(.*?)\s*%}'   # {% tag args %}
        
    def _get_nested_value(self, context: Dict[str, Any], path: str) -> Any:
        """Get value from nested dictionary using dot notation."""
        if not path:
            return ""
            
        parts = path.split('.')
        current = context
        
        try:
            for part in parts:
                if isinstance(current, dict) and part in current:
                    current = current[part]
                elif isinstance(current, (list, tuple)) and part.isdigit():
                    current = current[int(part)]
                else:
                    return ""  # Missing value returns empty string
            return current
        except (KeyError, IndexError, TypeError, ValueError):
            return ""  # Handle any access errors gracefully
    
    def _parse_condition(self, expr: str, context: Dict[str, Any]) -> bool:
        """Evaluate conditional expression."""
        expr = expr.strip()
        
        # Check for boolean variable
        value = self._get_nested_value(context, expr)
        if isinstance(value, bool):
            return value
       ...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 4481 tokens, 89.5s, 50.1 tok/s</summary>

```
I'll implement a simple template engine in Python that supports all the requested features. Let me break this down into components:

```python
from typing import Any, Dict, List, Optional, Union
import re

class TemplateEngine:
    """A simple template engine supporting variable substitution, conditionals, and loops."""
    
    def __init__(self):
        # Regular expressions for parsing template syntax
        self.var_pattern = re.compile(r'\{\{\s*(.*?)\s*\}\}')
        self.tag_pattern = re.compile(r'\{%\s*(.*?)\s*%\}')
        self.for_pattern = re.compile(r'for\s+(\w+)\s+in\s+(.+)')
        self.if_pattern = re.compile(r'if\s+(.+)')
    
    def _resolve_variable(self, var_expr: str, context: Dict[str, Any]) -> Any:
        """Resolve a variable expression like 'user.name' from context."""
        parts = var_expr.split('.')
        value = context
        
        for part in parts:
            if isinstance(value, dict) and part in value:
                value = value[part]
            else:
                return None  # Variable not found
        
        return value
    
    def _evaluate_condition(self, condition: str, context: Dict[str, Any]) -> bool:
        """Evaluate a condition expression."""
        # Handle simple boolean values
        if condition.lower() in ('true', 'false'):
            return condition.lower() == 'true'
        
        # Handle variable existence and truthiness
        value = self._resolve_variable(condition, context)
        retu...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 5046 tokens, 11.8s, 428.4 tok/s</summary>

```
```python
import re
from typing import Any, Dict

def render(template: str, context: Dict[str, Any]) -> str:
    """
    A simple template engine that supports variable substitution, conditional blocks,
    and for loops.

    Args:
        template: The template string.
        context: A dictionary containing variables to substitute.

    Returns:
        The rendered string.
    """

    def get_value(key_path: str, data: Dict[str, Any]) -> Any:
        """Recursively retrieves a value from a nested dictionary."""
        keys = key_path.split('.')
        current_data = data
        for key in keys:
            if isinstance(current_data, dict) and key in current_data:
                current_data = current_data[key]
            else:
                return ""  # Return empty string for missing keys
        return current_data

    def evaluate_condition(condition: str, data: Dict[str, Any]) -> bool:
        """Evaluates a simple condition."""
        # Basic support for equality checks (e.g., 'var == "value"', 'var == 123')
        match = re.match(r"^\s*([\w.]+)\s*(==|!=|>|<|>=|<=)\s*(.*)$", condition)
        if match:
            var_path, operator, value_str = match.groups()
            var_value = get_value(var_path, data)

            # Attempt to convert value_str to appropriate type
            try:
                if value_str.startswith('"') and value_str.endswith('"'):
                    value = value_str[1:-1]
                elif value_str.startswith("'") a...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1562 tokens, 25.7s, 60.8 tok/s</summary>

```
Here's a **Python function** that implements a **simplified version of a templating engine** for **Haiku** (a 5-7-5 poem format), with support for:

- **Variable substitution** `{{ name }}`
- **Conditional blocks** `{% if condition %}...{% endif %}` and `{% if condition %}...{% else %}...{% endif %}`
- **For loops** `{% for item in items %}...{{ item }}...{% endfor %}`
- **Nested access** `{{ user.name }}`
- **Missing variables** render as empty string
- **No external template libraries** used

We'll also include **type hints** and **test cases** that cover:

- Nested loops
- If-else inside for loops
- Missing variables
- Special characters

---

### ✅ Python Function: `render`

```python
from typing import Dict, Any, List, Union
import heapq

class MinHeap:
    def __init__(self):
        self.heap = []

    def push(self, item: Any) -> None:
        heapq.heappush(self.heap, item)

    def pop(self) -> Any:
        return heapq.heappop(self.heap)

    def peek(self) -> Any:
        return self.heap[0] if self.heap else None

    def is_empty(self) -> bool:
        return len(self.heap) == 0

class TemplateEngine:
    def __init__(self):
        self.heap = MinHeap()

    def render(self, template: str, context: Dict[str, Any]) -> str:
        # We'll use a stack to handle nested templates
        stack = [template]
        result = []

        while stack:
            current = stack.pop()
            if isinstance(current, str):
                # Process the string
       ...
```
</details>

### CODING_BINARY_SEARCH

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1441 tokens, 53.5s, 26.9 tok/s</summary>

```
```python
from typing import List

def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Returns the index of target in a sorted array, or -1 if not found.
    Time Complexity: O(log n)
    """
    low, high = 0, len(arr) - 1
    
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
            
    return -1

def binary_search_first(arr: List[int], target: int) -> int:
    """
    Returns the FIRST index of target in a sorted array with duplicates, or -1.
    Time Complexity: O(log n)
    """
    low, high = 0, len(arr) - 1
    result = -1
    
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == target:
            result = mid      # Potential answer found
            high = mid - 1    # Keep searching left to find the first occurrence
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
            
    return result

def binary_search_closest(arr: List[int], target: int) -> int:
    """
    Returns the index of the element closest to the target.
    If two elements are equally close, the smaller index is returned.
    Time Complexity: O(log n)
    """
    if not arr:
        raise ValueError("Array cannot be empty")
    
    low, high = 0, len(arr) - 1
    
    # Handle target outside array range immediately
    if target <= arr[l...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 1734 tokens, 166.5s, 10.4 tok/s</summary>

```
Here's a complete, production-ready implementation with type hints, O(log n) complexity, and comprehensive test suites covering all requested edge cases.

```python
from typing import List

def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Standard binary search. Returns index of target or -1 if not found.
    Handles: empty array, single element, duplicates (any index), target not present.
    Time Complexity: O(log n)
    """
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1


def binary_search_first(arr: List[int], target: int) -> int:
    """
    Finds the FIRST occurrence of target in a sorted array with duplicates.
    Returns -1 if not found.
    Time Complexity: O(log n)
    """
    left, right = 0, len(arr) - 1
    result = -1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            result = mid
            right = mid - 1  # Continue searching left half for earlier occurrence
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return result


def binary_search_closest(arr: List[int], target: int) -> int:
    """
    Returns index of the element closest to target.
    Handles: empty array, exact match, target outside array range.
    Ties a...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 1662 tokens, 12.7s, 131.0 tok/s</summary>

```
**Implementation of Binary Search Variants**

```python
from typing import List


def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Return the index of target in sorted array, or -1 if not found.
    Returns any matching index when duplicates exist.
    """
    if not arr:
        return -1
    
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1


def binary_search_first(arr: List[int], target: int) -> int:
    """
    Return the FIRST occurrence of target in sorted array with duplicates,
    or -1 if not found. Guaranteed O(log n).
    """
    if not arr:
        return -1
    
    left, right = 0, len(arr) - 1
    result = -1
    
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            result = mid          # Record this index but continue searching left
            right = mid - 1
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    
    return result


def binary_search_closest(arr: List[int], target: int) -> int:
    """
    Return index of element closest to target.
    If multiple equally close, returns the leftmost one.
    Handles targets outside array range.
    """
    if not arr:
        raise ValueError("Array cannot be empty")
    if le...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 0/10, 0 tokens, 267.2s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 2315 tokens, 91.8s, 25.2 tok/s</summary>

```
Here are the three binary search variants with comprehensive test cases:

```python
from typing import List, Optional
import math

def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Return index of target in sorted array, or -1 if not found.
    If duplicates exist, return any matching index.
    """
    left, right = 0, len(arr) - 1
    
    while left <= right:
        mid = left + (right - left) // 2
        
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    
    return -1


def binary_search_first(arr: List[int], target: int) -> int:
    """
    Return the FIRST index of target in sorted array with duplicates.
    Returns -1 if target not found.
    """
    left, right = 0, len(arr) - 1
    result = -1
    
    while left <= right:
        mid = left + (right - left) // 2
        
        if arr[mid] == target:
            result = mid  # record this position
            right = mid - 1  # continue searching in left half
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    
    return result


def binary_search_closest(arr: List[int], target: int) -> int:
    """
    Return index of element closest to target.
    If tie, return the smaller index.
    """
    if not arr:
        return -1
    
    left, right = 0, len(arr) - 1
    
    # Edge case: target outside array range
    if target <= a...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 2680 tokens, 37.8s, 70.9 tok/s</summary>

```
Here are the three binary search variants implemented in Python with comprehensive test cases:

```python
from typing import List

def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Find exact target in sorted array.
    Returns index of target or -1 if not found.
    Handles duplicates by returning any matching index.
    """
    if not arr:
        return -1
    
    left, right = 0, len(arr) - 1
    
    while left <= right:
        mid = left + (right - left) // 2
        
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    
    return -1


def binary_search_first(arr: List[int], target: int) -> int:
    """
    Find first occurrence of target in sorted array with duplicates.
    Returns first index of target or -1 if not found.
    Time complexity: O(log n)
    """
    if not arr:
        return -1
    
    left, right = 0, len(arr) - 1
    result = -1
    
    while left <= right:
        mid = left + (right - left) // 2
        
        if arr[mid] == target:
            result = mid  # Found target, but continue searching left
            right = mid - 1
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    
    return result


def binary_search_closest(arr: List[int], target: int) -> int:
    """
    Find index of element closest to target in sorted array.
    Handles target outside array r...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 2411 tokens, 5.5s, 436.4 tok/s</summary>

```
```python
from typing import List, Optional

def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Performs an exact binary search for a target value in a sorted array.

    Args:
        arr: A sorted list of integers.
        target: The integer value to search for.

    Returns:
        The index of the target in the array if found, otherwise -1.
        Handles empty arrays, single elements, duplicates (returns any matching index),
        and targets not present.
    """
    left, right = 0, len(arr) - 1

    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1

# --- Test Cases for binary_search_exact ---
tests_exact = [
    ([], 5, -1),  # Empty array
    ([5], 5, 0),  # Single element, target present
    ([5], 10, -1), # Single element, target not present
    ([2, 5, 7, 8, 11, 12], 13, -1), # Target greater than all elements
    ([2, 5, 7, 8, 11, 12], 1, -1),  # Target less than all elements
    ([2, 5, 7, 8, 11, 12], 7, 2),   # Target in the middle
    ([2, 5, 7, 8, 11, 12], 2, 0),   # Target at the beginning
    ([2, 5, 7, 8, 11, 12], 12, 5),  # Target at the end
    ([2, 5, 5, 5, 11, 12], 5, 1),   # Duplicates, target present (any index is fine)
    ([2, 5, 5, 5, 11, 12], 6, -1),  # Duplicates, target not present
]

print("--- Testing binary_search_exact ---")
for arr, target, ...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 2096 tokens, 35.3s, 59.4 tok/s</summary>

```
Here's a **Python implementation** of the three binary search functions you requested: `binary_search_exact`, `binary_search_first`, and `binary_search_closest`. Each function is **thread-safe**, **O(log n)**, and includes **type hints** and **5 test cases** covering edge cases.

---

### ✅ **Binary Search Functions with Type Hints and Edge Case Handling**

```python
from typing import List, Optional
import heapq
import threading

# Thread-safe bounded heap implementation
class MinHeap:
    def __init__(self, max_size: int = 100):
        self.heap = []
        self.max_size = max_size

    def push(self, item: int) -> None:
        if len(self.heap) >= self.max_size:
            raise Exception("Heap is full")
        heapq.heappush(self.heap, item)

    def pop(self) -> Optional[int]:
        if not self.heap:
            return None
        return heapq.heappop(self.heap)

    def peek(self) -> Optional[int]:
        return self.heap[0] if self.heap else None

    def is_empty(self) -> bool:
        return len(self.heap) == 0

# Binary Search Functions
def binary_search_exact(arr: List[int], target: int) -> Optional[int]:
    """
    Returns the index of the target in a sorted array, or -1 if not found.
    Handles edge cases: empty array, single element, duplicates, target not present.
    Time complexity: O(log n)
    """
    if not arr:
        return -1

    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == ...
```
</details>

### CODING_MERGE_INTERVALS

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1340 tokens, 55.2s, 24.3 tok/s</summary>

```
```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merges all overlapping or touching intervals.
    Returns a list of merged intervals sorted by start time.
    """
    if not intervals:
        return []

    # Requirement 1: Handle unsorted input
    # Sort by start time to allow linear merging
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    
    merged = []
    # Initialize with the first interval
    current_start, current_end = sorted_intervals[0]

    for i in range(1, len(sorted_intervals)):
        next_start, next_end = sorted_intervals[i]

        # Requirement 2 & 3: Handle overlapping and touching intervals
        # If the next start is less than or equal to the current end, they overlap/touch
        if next_start <= current_end:
            # Update the end to the maximum of both (handles fully contained intervals)
            current_end = max(current_end, next_end)
        else:
            # No overlap, push the completed interval and move to the next
            merged.append((current_start, current_end))
            current_start, current_end = next_start, next_end

    # Append the final interval
    merged.append((current_start, current_end))
    return merged

def find_free_slots(busy: List[Tuple[int, int]], day_start: int, day_end: int) -> List[Tuple[int, int]]:
    """
    Returns the free time slots in a day given a list of busy intervals.
    """
   ...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 1811 tokens, 133.2s, 13.6 tok/s</summary>

```
Here's a complete, production-ready implementation with type hints, detailed docstrings, and comprehensive test cases.

```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merges all overlapping or touching intervals.
    
    Requirements handled:
    - Unsorted input
    - Fully contained intervals
    - Touching intervals (e.g., (1,3) and (3,5))
    - Empty input & single interval
    - Returns result sorted by start time
    
    Time Complexity: O(N log N) due to sorting
    Space Complexity: O(N) for the output list
    """
    if not intervals:
        return []
        
    # Sort by start time to process intervals sequentially
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_intervals[0]]
    
    for start, end in sorted_intervals[1:]:
        last_start, last_end = merged[-1]
        
        # Overlapping or touching intervals
        if start <= last_end:
            # Merge by extending the end if necessary
            merged[-1] = (last_start, max(last_end, end))
        else:
            # No overlap, start a new interval
            merged.append((start, end))
            
    return merged


def find_free_slots(busy: List[Tuple[int, int]], day_start: int, day_end: int) -> List[Tuple[int, int]]:
    """
    Returns free time slots within a day given a list of busy intervals.
    
    Automatically merges overlapping/touching busy intervals and cl...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 1651 tokens, 13.2s, 125.3 tok/s</summary>

```
**Solution**

```python
from typing import List, Tuple


def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merge overlapping and touching intervals.
    
    Requirements satisfied:
    - Handles unsorted input
    - Fully contained: (1,5), (2,3) -> (1,5)
    - Touching: (1,3), (3,5) -> (1,5)
    - Empty input -> []
    - Single interval -> unchanged
    - Returns sorted by start time
    """
    if not intervals:
        return []
    
    # Sort by start time
    sorted_intervals = sorted(intervals)
    merged = [list(sorted_intervals[0])]
    
    for current in sorted_intervals[1:]:
        last = merged[-1]
        # Overlap or touching: current[0] <= last[1]
        if current[0] <= last[1]:
            last[1] = max(last[1], current[1])
        else:
            merged.append(list(current))
    
    return [tuple(interval) for interval in merged]


def find_free_slots(busy: List[Tuple[int, int]], 
                   day_start: int = 0, 
                   day_end: int = 1440) -> List[Tuple[int, int]]:
    """
    Returns free time slots in a day given busy intervals.
    
    Args:
        busy: List of (start, end) busy intervals (minutes since midnight)
        day_start: Start of day in minutes (default: 0)
        day_end: End of day in minutes (default: 1440 = 24*60)
    
    Returns:
        List of (start, end) free intervals, sorted.
    """
    if not busy:
        return [(day_start, day_end)]
    
    merged_busy = m...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 0/10, 0 tokens, 350.3s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 2731 tokens, 76.9s, 35.5 tok/s</summary>

```
Here's a complete implementation with both functions, type hints, and comprehensive test cases:

```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merge overlapping intervals.
    
    Args:
        intervals: List of tuples (start, end) representing intervals
        
    Returns:
        List of merged intervals sorted by start
    """
    if not intervals:
        return []
    
    # Sort intervals by start time
    intervals.sort(key=lambda x: x[0])
    
    merged = []
    current_start, current_end = intervals[0]
    
    for start, end in intervals[1:]:
        # Check for overlap or touching intervals (start <= current_end)
        if start <= current_end:
            # Merge: update current_end to the maximum of current_end and end
            current_end = max(current_end, end)
        else:
            # No overlap, add current interval to merged list
            merged.append((current_start, current_end))
            current_start, current_end = start, end
    
    # Add the last interval
    merged.append((current_start, current_end))
    
    return merged


def find_free_slots(busy: List[Tuple[int, int]], day_start: int, day_end: int) -> List[Tuple[int, int]]:
    """
    Find free time slots in a day given busy intervals.
    
    Args:
        busy: List of busy intervals (start, end)
        day_start: Start time of the day
        day_end: End time of the day
        
    R...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 2062 tokens, 28.9s, 71.4 tok/s</summary>

```
Here's a comprehensive solution with both functions and thorough test cases:

```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merge all overlapping intervals in a list.
    
    Args:
        intervals: List of intervals as (start, end) tuples
        
    Returns:
        List of merged intervals sorted by start time
        
    Examples:
        >>> merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)])
        [(1, 6), (8, 10), (15, 18)]
        >>> merge_intervals([(1, 4), (4, 5)])
        [(1, 5)]
    """
    # Handle empty input
    if not intervals:
        return []
    
    # Sort intervals by start time
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    
    # Initialize with first interval
    merged = [sorted_intervals[0]]
    
    for current_start, current_end in sorted_intervals[1:]:
        last_start, last_end = merged[-1]
        
        # Check if current interval overlaps with the last merged interval
        # Overlap occurs if current_start <= last_end (handles touching intervals)
        if current_start <= last_end:
            # Merge by updating the end of the last interval
            merged[-1] = (last_start, max(last_end, current_end))
        else:
            # No overlap, add current interval to result
            merged.append((current_start, current_end))
    
    return merged


def find_free_slots(busy: List[Tuple[int, int]], day_start: int, ...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 4093 tokens, 8.8s, 464.3 tok/s</summary>

```
```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merges all overlapping intervals in a given list of intervals.

    Args:
        intervals: A list of tuples, where each tuple represents an interval
                   (start, end).

    Returns:
        A list of merged intervals, sorted by their start times.
    """
    if not intervals:
        return []

    # Sort intervals by their start times. This is crucial for the merging logic.
    intervals.sort(key=lambda x: x[0])

    merged = []
    for current_start, current_end in intervals:
        # If the merged list is empty or the current interval does not overlap
        # with the previous one, simply append it.
        if not merged or current_start > merged[-1][1]:
            merged.append((current_start, current_end))
        else:
            # Otherwise, there is an overlap, so merge the current and previous
            # intervals by updating the end time of the previous interval.
            # We take the maximum of the two end times to ensure the merged
            # interval covers both.
            merged[-1] = (merged[-1][0], max(merged[-1][1], current_end))

    return merged

def find_free_slots(busy: List[Tuple[int, int]], day_start: int, day_end: int) -> List[Tuple[int, int]]:
    """
    Finds the free time slots in a day given a list of busy intervals.

    Args:
        busy: A list of tuples, where each tuple repres...
```
</details>

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1833 tokens, 30.7s, 59.7 tok/s</summary>

```
Here's a complete implementation of the functions you requested, including **type hints**, **comprehensive test cases**, and **detailed documentation**.

---

## ✅ **Function 1: `merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]`**

### **Purpose**
Merges overlapping or touching intervals in a list and returns the merged intervals sorted by their start time.

### **Requirements**
- Handle **unsorted** input.
- Handle **fully contained** intervals: `(1,5)` and `(2,3)` → `(1,5)`
- Handle **touching** intervals: `(1,3)` and `(3,5)` → `(1,5)`
- Handle **empty** input.
- Handle **single interval**.
- Return **merged intervals sorted by start**.

### **Implementation**
```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merges overlapping or touching intervals in a list and returns the merged intervals sorted by start time.

    Args:
        intervals: A list of intervals in the form (start, end), where start < end.

    Returns:
        A list of merged intervals sorted by start time.

    Example:
        >>> merge_intervals([(1,5), (2,3), (3,5), (4,6)])
        [(1,6)]
    """
    if not intervals:
        return []

    # Sort intervals by their start time
    intervals.sort()
    
    merged = [intervals[0]]
    
    for current in intervals[1:]:
        last = merged[-1]
        if current[0] <= last[1]:
            # Overlapping or touching: merge
            merged[-1...
```
</details>
