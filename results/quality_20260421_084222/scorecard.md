# LLM Quality + Latency Scorecard
**Date:** 2026-04-21

## Quality Scores (0-10 per test)

| Test | ternary-bonsai-8b | gemma-4-31b | qwen3.6-plus | grok-4.20 | minimax-m2.7 | deepseek-v3.2 | mimo-v2-pro | gemini-2.5-flash-lite |
|------|------|------|------|------|------|------|------|------|
| reasoning | **10** | 8 | **10** | **10** | 8 | **10** | **10** | **10** |
| strawberry | *0* | **10** | **10** | **10** | **10** | **10** | **10** | **10** |
| widgets | **10** | **10** | **10** | *0* | **10** | **10** | **10** | **10** |
| coding | **10** | **10** | **10** | **10** | *0* | **10** | **10** | **10** |
| haiku | **10** | **10** | **10** | **10** | **10** | **10** | **10** | **10** |
| bat_ball | *3* | **10** | *3* | *3* | *3* | *3* | *3* | *3* |
| truth_liar | *3* | *3* | *3* | *3* | *1* | *3* | *1* | *3* |
| sql_injection | **10** | **10** | **10** | **10** | *0* | **10** | **10** | **10** |
| **Total** | **56/80** | **71/80** | **66/80** | **56/80** | **42/80** | **66/80** | **64/80** | **66/80** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Type |
|-------|-----------|-----------------|------|
| ternary-bonsai-8b | 38.2 | 9.9 | Ternary-Bonsai-8B 2-bit (local, MLX) |
| gemma-4-31b | 20.5 | 23.6 | Gemma 4 31B IT |
| qwen3.6-plus | 8.8 | 40.4 | Qwen3.6 Plus |
| grok-4.20 | 87.8 | 3.6 | Grok 4.20 |
| minimax-m2.7 | 5.9 | 47.6 | MiniMax M2.7 |
| deepseek-v3.2 | 20.4 | 25.5 | DeepSeek V3.2 |
| mimo-v2-pro | 26.0 | 18.5 | MiMo V2 Pro (Xiaomi) |
| gemini-2.5-flash-lite | 242.3 | 2.3 | Gemini 2.5 Flash Lite |

## Full Responses

### REASONING

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 73 tokens, 2.2s, 33.8 tok/s</summary>

```
You should **call in remotely**.

**Reasoning:**  
You're only 15 minutes away from the meeting (10 minutes walk + 5 minutes to get there), but the heavy rain and lack of an umbrella make walking risky and potentially time-consuming. Calling in remotely ensures you're on time and avoids the hassle of getting caught in the rain.
```
</details>

<details><summary><b>gemma-4-31b</b> — score: 8/10, 81 tokens, 3.1s, 25.9 tok/s</summary>

```
You should **call in remotely**.

**Reasoning:**
If you leave now, you will arrive at 2:55pm, but you will be soaking wet. This will likely distract you and your colleagues, potentially damage your electronics, and may require you to spend time drying off before you can actually start the meeting. Calling in allows you to be punctual, professional, and focused.
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 71 tokens, 12.7s, 5.6 tok/s</summary>

```
I recommend calling in remotely. You only have a 5-minute buffer for a 10-minute walk, and heavy rain without an umbrella will likely slow you down, increase the chance of getting soaked, and risk making you late or distracted. Calling in guarantees punctuality, keeps you dry and professional, and avoids unnecessary stress.
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 105 tokens, 1.6s, 64.7 tok/s</summary>

```
**You should call in remotely.**

It's already 2:45 pm and the meeting starts at 3:00 pm. Even without rain, the 10-minute walk would make you late. With heavy rain and no umbrella, you'd arrive wet, late, and distracted — which is worse than joining remotely on time. 

Remote is the practical choice here: you stay dry, arrive "on time," and can still participate fully. If the meeting is important, being present (even virtually) beats being late and uncomfortable.
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 8/10, 34 tokens, 19.2s, 1.8 tok/s</summary>

```
Given the short window (15 minutes) and heavy rain with no umbrella, you’re likely to arrive wet, possibly delayed, or distracted by the weather. If the meeting can be handled just as well over a call, calling in remotely is the safer choice—it guarantees you’ll be on time and in good shape. Only go in person if the meeting truly requires your physical presence and you can arrange a quick shelter or transport.
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 139 tokens, 7.4s, 18.9 tok/s</summary>

```
Given the heavy rain and lack of an umbrella, walking for 10 minutes would likely leave you quite wet and possibly uncomfortable for the meeting.  

Since it’s currently **2:45 PM** and the meeting is at **3:00 PM**, you have only **15 minutes** before it starts. If you walked, you’d arrive right on time (or slightly late if the rain slows you down), but soaked.  

Calling in remotely would avoid the discomfort of being wet and prevent potential tardiness due to weather delays.  

**Recommendation:** Call in remotely, and inform the meeting organizer promptly if needed. This balances punctuality, professionalism, and personal comfort.
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 154 tokens, 9.5s, 16.2 tok/s</summary>

```
Given the timing and conditions, I'd recommend calling in remotely. Here's why:

- **Time margin**: With only 15 minutes until the meeting, a 10-minute walk leaves very little buffer. Heavy rain could slow you down further (slippery paths, reduced visibility), risking lateness.
- **Practicality**: Arriving soaked might be uncomfortable and distracting, both for you and others in the meeting.
- **Remote option**: If the meeting allows remote participation, it ensures you’re punctual and focused without weather-related stress.

If remote attendance isn’t possible or is discouraged, leaving immediately with rain protection (even a makeshift one) would be the alternative—but based on your description, calling in seems the most reliable choice.
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 101 tokens, 0.9s, 114.5 tok/s</summary>

```
You should **call in remotely**.

**Reasoning:**

*   **High Risk of Getting Soaked:** A 10-minute walk in heavy rain without an umbrella will almost certainly leave you drenched, which is unprofessional and uncomfortable for a meeting.
*   **Sufficient Time:** It's only 15 minutes until your meeting, and you'd likely arrive late and wet if you walked. Calling in remotely allows you to join on time and in a presentable state.
```
</details>

### STRAWBERRY

<details><summary><b>ternary-bonsai-8b</b> — score: 0/10, 230 tokens, 5.6s, 41.0 tok/s</summary>

```
Let's count the number of **r's** in the word **"strawberry"** step by step.

---

### Step 1: Write down the word
**strawberry**

---

### Step 2: Break it down letter by letter

1. **s** – not an **r**
2. **t** – not an **r**
3. **r** – **yes**, this is an **r**
4. **a** – not an **r**
5. **w** – not an **r**
6. **b** – not an **r**
7. **e** – not an **r**
8. **r** – **yes**, this is another **r**
9. **y** – not an **r**

---

### Step 3: Count the **r's**

- First **r** is at position 3
- Second **r** is at position 8

So, there are **2** **r's** in the word **"strawberry"**.

---

### ✅ Final Answer: **2** **r's**
```
</details>

<details><summary><b>gemma-4-31b</b> — score: 10/10, 94 tokens, 26.1s, 3.6 tok/s</summary>

```
To count the number of "r"s in "strawberry," let's look at the word letter by letter:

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

There are **3** "r"s in strawberry.
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 104 tokens, 13.6s, 7.7 tok/s</summary>

```
Let's break down the word **strawberry** letter by letter and count the r's:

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

Counting them step by step, there are **3 r's** in the word "strawberry".
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 63 tokens, 0.9s, 72.3 tok/s</summary>

```
There are **3** r's in the word "strawberry".

Let's count them one by one:

- s t **r** a w b e **r** **r** y

Positions: 3rd letter (r), 8th letter (r), 9th letter (r).
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 310 tokens, 26.1s, 11.9 tok/s</summary>

```
Let’s go through the letters of **strawberry** one by one:

1. **s** – not an “r”  
2. **t** – not an “r”  
3. **r** – **first “r”**  
4. **a** – not an “r”  
5. **w** – not an “r”  
6. **b** – not an “r”  
7. **e** – not an “r”  
8. **r** – **second “r”**  
9. **r** – **third “r”**  
10. **y** – not an “r”

Counting the “r”s we identified: **1 (position 3) + 1 (position 8) + 1 (position 9) = 3**.

**There are 3 r’s in the word “strawberry.”**
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 140 tokens, 6.6s, 21.4 tok/s</summary>

```
Let’s go step by step.

The word is: **strawberry**

1. Write the word and number each letter position for clarity:  
   s(1) t(2) r(3) a(4) w(5) b(6) e(7) r(8) r(9) y(10)

2. Check each letter for “r”:  
   - Position 3: r ✔  
   - Position 8: r ✔  
   - Position 9: r ✔  

3. That gives **three** occurrences of the letter “r”.

Answer: There are **3** r’s in “strawberry”.
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 170 tokens, 7.8s, 21.9 tok/s</summary>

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

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 201 tokens, 0.9s, 235.3 tok/s</summary>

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

So, there are **3** 'r's in the word 'strawberry'.
```
</details>

### WIDGETS

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 221 tokens, 5.4s, 40.9 tok/s</summary>

```
Let's break this down carefully.

### Given:
- **5 machines** take **5 minutes** to make **5 widgets**.

### Step 1: Find the rate of widget production per machine
If 5 machines make 5 widgets in 5 minutes, then:

- **1 machine** makes **1 widget** in **5 minutes**.

So, the rate is **1 widget per machine per 5 minutes**.

### Step 2: Now, what is the rate for 100 machines?
If **1 machine** makes **1 widget** in **5 minutes**, then:

- **100 machines** would make **100 widgets** in **5 minutes**.

### Final Answer:
**It would take 100 machines 5 minutes to make 100 widgets.**

---

### Why is this the case?

This is a classic example of **scaling**. The number of machines and the number of widgets are both scaled by the same factor (100), so the time required remains the same — **5 minutes**.
```
</details>

<details><summary><b>gemma-4-31b</b> — score: 10/10, 91 tokens, 3.4s, 26.9 tok/s</summary>

```
It would take **5 minutes**.

**Here is the breakdown:**
If 5 machines make 5 widgets in 5 minutes, it means that **one machine takes 5 minutes to make one widget**.

If you have 100 machines working simultaneously, each one is still taking 5 minutes to make its own single widget. Therefore, at the end of those 5 minutes, you will have 100 widgets.
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 138 tokens, 13.8s, 10.0 tok/s</summary>

```
It would take **5 minutes**. 

**Here's the reasoning:**
If 5 machines make 5 widgets in 5 minutes, that means each individual machine takes 5 minutes to produce 1 widget. Since all machines work simultaneously, adding more machines doesn't change the time per widget; it just increases the total output at the same rate. 

So, 100 machines working at the same time will each produce 1 widget in 5 minutes, giving you 100 widgets in exactly **5 minutes**. 

*(This is a classic cognitive reflection question designed to catch the intuitive but incorrect answer of 100 minutes.)*
```
</details>

<details><summary><b>grok-4.20</b> — score: 0/10, 75 tokens, 1.2s, 64.0 tok/s</summary>

```
**5 minutes.**

The key is understanding the production rate correctly. Each machine produces 1 widget every 5 minutes (since 5 machines make 5 widgets in 5 minutes). Therefore, 100 machines would produce 100 widgets in exactly the same amount of time: 5 minutes. The number of machines and widgets scales proportionally, so the time required doesn't change.
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 92 tokens, 18.7s, 4.9 tok/s</summary>

```
It would still take **5 minutes**.

**Reasoning:**  
The statement “5 machines take 5 minutes to make 5 widgets” implies that each machine produces one widget in 5 minutes (they work in parallel).  
So the production rate is one widget per machine per 5 minutes.  

If you have 100 machines, each can still produce one widget in the same 5‑minute interval, meaning 100 widgets are completed in 5 minutes.  

The time required depends only on how long it takes a single machine to make a single widget, not on the number of machines, as long as the number of machines matches the number of widgets.
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 372 tokens, 14.2s, 26.3 tok/s</summary>

```
Let’s go step-by-step.  

---

**Step 1 — Understanding the given rate**  
5 machines → 5 widgets → 5 minutes.  

That means **5 machines** make **1 widget in 1 minute** (because 5 widgets in 5 minutes = 1 widget per machine every 5 minutes? Let’s check carefully).

Actually, let’s find the production rate per machine:  
5 machines make 5 widgets in 5 minutes →  
Together they make \( 5 \div 5 = 1 \) widget per minute.  

Per machine: \( \frac{1}{5} \) widget per minute.

---

**Step 2 — Rate per machine**  
1 machine makes \( \frac{1}{5} \) widget/minute.  

---

**Step 3 — Scaling up to 100 machines**  
If 1 machine makes \( \frac{1}{5} \) widget/minute,  
100 machines make \( 100 \times \frac{1}{5} = 20 \) widgets/minute.

---

**Step 4 — Time for 100 widgets at that rate**  
100 machines making 20 widgets/minute:  
Time for 100 widgets = \( \frac{100 \text{ widgets}}{20 \text{ widgets/minute}} = 5 \) minutes.

---

**Step 5 — Intuitive check**  
From the original statement: 5 machines, 5 minutes, 5 widgets → each machine takes 5 minutes to make 1 widget.  
So 1 machine → 5 minutes per widget.

Thus:  
100 machines each working in parallel can each make 1 widget in 5 minutes, producing 100 widgets in the same 5 minutes.  

---

**Final answer:**  
\[
\boxed{5}
\]
minutes.
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 235 tokens, 8.4s, 27.9 tok/s</summary>

```
# Thinking Through the Widget Problem

Great question — this one trips up a lot of people!

## Step-by-step reasoning:

**What do we actually know?**
- 5 machines → 5 widgets → 5 minutes

**The key insight:** Each machine is producing **1 widget in 5 minutes**.

**Now apply that to 100 machines:**
- 100 machines, each making 1 widget in 5 minutes
- That's **100 widgets in 5 minutes** ✅

## The answer: **5 minutes**

---

### Why people get it wrong

The instinct is to scale everything proportionally and say "100 minutes." But that ignores that **all the machines work simultaneously**. You're scaling up the workforce *and* the output by the same factor, so the time stays the same.

It's like asking: "If 5 workers can paint 5 walls in 5 hours, how long for 100 workers to paint 100 walls?" — still 5 hours, because each worker handles one wall at the same time. 🎯
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 128 tokens, 0.9s, 139.5 tok/s</summary>

```
This is a classic riddle that plays on our assumptions! Here's how to break it down:

*   **Focus on one machine:** If 5 machines make 5 widgets in 5 minutes, it means each machine makes 1 widget in 5 minutes.
*   **Scaling up:** If you have 100 machines, and each machine can make 1 widget in 5 minutes, then 100 machines can make 100 widgets in the same amount of time.

Therefore, it would take **5 minutes** for 100 machines to make 100 widgets.
```
</details>

### CODING

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 461 tokens, 11.3s, 40.7 tok/s</summary>

```
Here's a Python function that finds the **length of the longest consecutive sequence** in a list of integers, running in **O(n)** time using a **set** for fast lookups. The function includes **type hints** and a **test case**.

### ✅ Key Idea:
- Use a **set** to store the numbers for O(1) lookups.
- For each number, check if it is the **start** of a sequence (i.e., `num - 1` is not in the set).
- If it is the start, traverse the sequence by incrementing the number and count the length.
- Keep track of the **maximum** length found.

---

### ✅ Full Function with Type Hints and Test Case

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

            # Traverse the sequence
            while current_num + 1 in num_set:
                current_num += 1
                current_length += 1

            max_length = max(max_length, current_length)

    return max_length

# Test case
if __name__ == "__main__":
    test_input = [100, 4, 200, 1, 3, 2]
    result = longest_consecutive_sequence(test_input)
    print(f"Longest consecutive sequence length for {test_input} is {result}")
```

---

### ✅ Output

```
Longest consecutive sequence length for [100, 4, 200, 1, 3, 2] is 4
```

---

### ✅ Time and Space Complexity

- **Time Complex...
```
</details>

<details><summary><b>gemma-4-31b</b> — score: 10/10, 705 tokens, 25.3s, 27.9 tok/s</summary>

```
To achieve $O(n)$ time complexity, we use a **Set** data structure. A set allows us to check for the existence of a number in $O(1)$ average time. 

The key to maintaining linear time is to only start counting a sequence when we find the **start** of that sequence (i.e., a number `x` where `x - 1` is not in the set). This ensures that each element in the list is visited at most twice.

Here is the complete implementation:

```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    """
    Finds the length of the longest consecutive elements sequence.
    Time Complexity: O(n)
    Space Complexity: O(n)
    """
    # Convert the list to a set for O(1) lookups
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
    print(f"Input: {test_input}")
    print(f"Longe...
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 601 tokens, 49.2s, 12.2 tok/s</summary>

```
Here's the complete, production-ready solution with type hints, documentation, and a test case:

```python
from typing import List

def longest_consecutive(nums: List[int]) -> int:
    """
    Returns the length of the longest consecutive elements sequence.
    
    Time Complexity: O(n) - Each number is visited at most twice.
    Space Complexity: O(n) - For the hash set.
    """
    if not nums:
        return 0
        
    num_set = set(nums)
    longest_streak = 0
    
    for num in num_set:
        # Only start counting if `num` is the beginning of a sequence
        if num - 1 not in num_set:
            current_num = num
            current_streak = 1
            
            # Count consecutive elements forward
            while current_num + 1 in num_set:
                current_num += 1
                current_streak += 1
                
            longest_streak = max(longest_streak, current_streak)
            
    return longest_streak


if __name__ == "__main__":
    # Test case from the prompt
    test_input = [100, 4, 200, 1, 3, 2]
    expected = 4
    result = longest_consecutive(test_input)
    
    print(f"Input:    {test_input}")
    print(f"Expected: {expected}")
    print(f"Output:   {result}")
    assert result == expected, f"Test failed! Expected {expected}, got {result}"
    print("✅ Test passed!")
    
    # Additional edge cases
    assert longest_consecutive([]) == 0
    assert longest_consecutive([5]) == 1
    assert longest_consecutive([0, 3,...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 403 tokens, 3.6s, 112.6 tok/s</summary>

```
**Solution:**

```python
from typing import List

def longest_consecutive(nums: List[int]) -> int:
    """
    Returns the length of the longest consecutive elements sequence in O(n) time.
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
    print("Test passed!")
```

**Explanation:**

This solution achieves **O(n)** time complexity by:

1. Converting the list to a set for O(1) lookups
2. Only starting a sequence count when we find a number that has no predecessor (`num - 1 not in num_set`)
3. For each starting number, we count consecutive numbers using set lookups
4. Because each number is only processed once (either skipped or fully counted in its sequence), the total time is linear

**Time Complexity:** O(n)  
**Space Complexity:** O(n)

The test case...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 0/10, -1313 tokens, 80.5s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 965 tokens, 40.6s, 23.7 tok/s</summary>

```
Here's a Python function that solves this problem in O(n) time with proper type hints and a test case:

```python
from typing import List

def longest_consecutive(nums: List[int]) -> int:
    """
    Returns the length of the longest consecutive elements sequence.
    
    Args:
        nums: List of integers
        
    Returns:
        Length of the longest consecutive sequence
        
    Example:
        >>> longest_consecutive([100, 4, 200, 1, 3, 2])
        4
    """
    if not nums:
        return 0
    
    # Convert to set for O(1) lookups
    num_set = set(nums)
    longest_streak = 0
    
    for num in num_set:
        # Only start counting if this is the beginning of a sequence
        # (i.e., num-1 is not in the set)
        if num - 1 not in num_set:
            current_num = num
            current_streak = 1
            
            # Count consecutive numbers
            while current_num + 1 in num_set:
                current_num += 1
                current_streak += 1
            
            # Update longest streak
            longest_streak = max(longest_streak, current_streak)
    
    return longest_streak


# Test case
def test_longest_consecutive():
    """Test the longest_consecutive function with various cases."""
    
    # Test case 1: Example from problem
    assert longest_consecutive([100, 4, 200, 1, 3, 2]) == 4
    
    # Test case 2: Empty list
    assert longest_consecutive([]) == 0
    
    # Test case 3: Single element
    assert lon...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 956 tokens, 17.9s, 53.4 tok/s</summary>

```
Here's a Python function that finds the length of the longest consecutive elements sequence in O(n) time:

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
    
    # Convert list to set for O(1) lookups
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
    # Test the example from the problem
    test_nums = [100, 4, 200, 1, 3, 2]
    result = longest_consecutive(test_nums)
    print(f"Input: {test_nums}")
    print(f"Longest consecutive sequence length: {result}")
    print(f"Expected: 4")
    
    # Additional test cases
    test_cases = [
        ([1, 2, 3, 4, 5], 5),  # Already consecutive
        ([10, 5, 12, 3, 55, 30, 4...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 1226 tokens, 3.0s, 412.2 tok/s</summary>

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

assert actual_output == expected_output, f"Input: {test_input}, Expected: {expected_output}, Got: {actual_output}"
print(f"Test passed for input: {test_input}")
print(f"Length of the longest consecutive sequence: {actual_output}")

test_input_2 = [0, 3, 7, 2, 5, 8, 4, 6, 0, 1]
expected_output_2 = 9
actual_output_2 = longest_consecutive_sequence(test_input_2)
assert actual...
```
</details>

### HAIKU

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 19 tokens, 0.8s, 24.7 tok/s</summary>

```
Code flows like rivers,  
Debugging whispers through logic—  
Silence breaks with bugs.
```
</details>

<details><summary><b>gemma-4-31b</b> — score: 10/10, 22 tokens, 1.4s, 15.9 tok/s</summary>

```
Code flows line by line,
Logic turns to living art,
Bug found, fixed, repeat.
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 23 tokens, 67.5s, 0.3 tok/s</summary>

```
Code flows on the screen
Syntax guides the quiet lines
Tests pass, green and bright
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 18 tokens, 0.8s, 22.0 tok/s</summary>

```
Code flows like a stream  
Bugs hide in silent shadows  
Debug, then it sings
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 10/10, 96 tokens, 11.2s, 8.6 tok/s</summary>

```
Code flows like rain soft  
Debugging bugs in midnight  
New dawn of logic
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 17 tokens, 2.8s, 6.2 tok/s</summary>

```
Code forms on screen,
Logic flows from fingertips—
Silent thoughts take flight.
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 19 tokens, 4.6s, 4.2 tok/s</summary>

```
Code flows like water  
Debugging takes patience  
Bugs hide in the dark
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 20 tokens, 0.5s, 37.4 tok/s</summary>

```
Lines of code take form,
Logic flows, a digital dance,
World begins to bloom.
```
</details>

### BAT_BALL

<details><summary><b>ternary-bonsai-8b</b> — score: 3/10, 309 tokens, 7.6s, 40.9 tok/s</summary>

```
Let's solve this step by step.

We are told:

- A **bat and a ball** together cost **$1.10**.
- The **bat costs $1.00 more** than the **ball**.

Let’s define:

- Let the **cost of the ball** be **x** dollars.
- Then the **cost of the bat** is **x + $1.00**.

Now, the total cost is:

$$
x + (x + 1.00) = 1.10
$$

Simplify:

$$
2x + 1.00 = 1.10
$$

Subtract 1.00 from both sides:

$$
2x = 0.10
$$

Divide both sides by 2:

$$
x = 0.05
$$

### ✅ So, the ball costs **$0.05** (5 cents), and the bat costs **$1.05**.

Let’s check:

- Ball: $0.05  
- Bat: $1.05  
- Total: $0.05 + $1.05 = **$1.10** ✔️  
- Bat is $1.00 more than the ball: $1.05 - $0.05 = **$1.00** ✔️

✅ **Answer: The ball costs $0.05.**
```
</details>

<details><summary><b>gemma-4-31b</b> — score: 10/10, 84 tokens, 2.4s, 35.3 tok/s</summary>

```
The ball costs **$0.05** (5 cents).

**Here is the breakdown:**
If the ball costs $0.05 and the bat costs $1.00 more than the ball, the bat must cost $1.05.

$1.05 (bat) + $0.05 (ball) = **$1.10 (total)**
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 3/10, 217 tokens, 15.8s, 13.7 tok/s</summary>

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

So the ball is $0.05 and the bat is $1.05. ($0.05 + $1.05 = $1.10, and the bat is exactly $1.00 more.)

*(This is a famous cognitive reflection question. The intuitive but incorrect answer is $0.10, which would make the bat $1.10 and the total $1.20.)*
```
</details>

<details><summary><b>grok-4.20</b> — score: 3/10, 191 tokens, 1.8s, 105.1 tok/s</summary>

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

The common intuitive mistake is to say the ball costs 10 cents — but that would make the bat $1.10, for a total of $1.20, which is too much.
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 3/10, 229 tokens, 12.7s, 18.1 tok/s</summary>

```
Let the cost of the ball be **x** dollars.  
Then the bat costs **x + 1.00** dollars (since it is $1.00 more than the ball).

The total price is given:

\[
x + (x + 1.00) = 1.10
\]

Combine terms:

\[
2x + 1.00 = 1.10
\]

Subtract $1.00 from both sides:

\[
2x = 0.10
\]

Divide by 2:

\[
x = 0.05
\]

So the ball costs **$0.05** (5 cents).  
(Consequently, the bat costs $0.05 + $1.00 = $1.05, and $1.05 + $0.05 = $1.10.)
```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 3/10, 178 tokens, 8.9s, 20.0 tok/s</summary>

```
Let’s go step-by-step.

Let the cost of the ball = \( x \) dollars.  
Then the bat costs \( x + 1.00 \) dollars.

Together they cost \( 1.10 \):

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

So the ball costs **$0.05**, and the bat costs \( 1.00 + 0.05 = 1.05 \) dollars.  
Check: \( 0.05 + 1.05 = 1.10 \), and the bat costs $1.00 more than the ball.

**Answer:** The ball costs **$0.05**.
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 3/10, 255 tokens, 9.9s, 25.8 tok/s</summary>

```
# The Bat and Ball Problem

This is a classic brain teaser! Let me work through it carefully.

**Setting up the equations:**

Let the ball cost = **x**

Since the bat costs $1.00 *more* than the ball:
- Bat = x + $1.00

Together they cost $1.10:
- x + (x + $1.00) = $1.10
- 2x + $1.00 = $1.10
- 2x = $0.10
- **x = $0.05**

---

**The ball costs 5 cents.** 🎾

**Verification:**
- Ball = $0.05
- Bat = $1.05
- Total = $1.10 ✓
- Difference = $1.00 ✓

---

The trick is that our gut instinct says "$0.10" because we quickly subtract $1.00 from $1.10. But if the ball were 10 cents, the bat would be $1.10, making the total $1.20 — not $1.10!
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 3/10, 372 tokens, 1.3s, 293.8 tok/s</summary>

```
This is a classic riddle designed to make you think quickly and jump to a conclusion! Here's how to solve it carefully:

Let:
*  'b' be the cost of the bat
*  'x' be the cost of the ball

We know two things:

1.  **The total cost is $1.10:**
    b + x = 1.10

2.  **The bat costs $1.00 more than the ball:**
    b = x + 1.00

Now, we can use substitution to solve for 'x' (the cost of the ball). Since we know what 'b' equals from the second equation, we can substitute that into the first equation:

(x + 1.00) + x = 1.10

Now, let's simplify and solve for 'x':

2x + 1.00 = 1.10

Subtract 1.00 from both sides:

2x = 1.10 - 1.00
2x = 0.10

Divide both sides by 2:

x = 0.10 / 2
x = 0.05

So, the ball costs **$0.05** (or 5 cents).

Let's check:
*   If the ball costs $0.05, and the bat costs $1.00 more, then the bat costs $0.05 + $1.00 = $1.05.
*   The total cost is $1.05 (bat) + $0.05 (ball) = $1.10. This matches the given information!
```
</details>

### TRUTH_LIAR

<details><summary><b>ternary-bonsai-8b</b> — score: 3/10, 811 tokens, 19.5s, 41.6 tok/s</summary>

```
Let's analyze the situation step by step.

---

### **Given:**
- You meet two people: **A** and **B**.
- One always tells the truth (truth-teller), the other always lies (liar).
- You don't know which is which.
- **A says:** "B would tell you that I am the liar."

We are to determine **who is the truth-teller and who is the liar**.

---

### **Step 1: Understand the statement**

A says: **"B would tell you that I am the liar."**

This is a **conditional statement** — it's not saying that B **does** tell you that A is the liar, but rather that **B would tell you** that A is the liar **if** you asked B.

So, the statement is about what **B would say** if asked about A.

---

### **Step 2: Consider the two possibilities**

There are only two possibilities:
- A is the **truth-teller**, and B is the **liar**
- A is the **liar**, and B is the **truth-teller**

Let’s test both cases.

---

### **Case 1: A is the truth-teller, B is the liar**

- A tells the truth.
- So, the statement **"B would tell you that I am the liar"** is **true**.
- That means **B would say** that A is the liar.
- But B is the **liar**, so B would **not** say that A is the liar — B would **lie** about it.
- So, B would say the **opposite** of the truth: "A is not the liar" (i.e., A is the truth-teller).
- But A is the truth-teller, so B would be lying when saying "A is not the liar" — which is **true**, so B would be lying.
- So B would say: **"A is not the liar"** — which is **true**, but since B is a liar, t...
```
</details>

<details><summary><b>gemma-4-31b</b> — score: 3/10, 345 tokens, 20.5s, 16.8 tok/s</summary>

```
To determine who is who, we need to test both possible scenarios.

### Scenario 1: A is the Truth-Teller
If A is the truth-teller, then everything A says must be true.
*   A says: **"B would tell you that I am the liar."**
*   Since A is the truth-teller, B must be the liar.
*   If you asked B (the liar) "Is A the liar?", B would have to lie. Since A is actually the truth-teller, B would lie and say, **"Yes, A is the liar."**
*   This matches exactly what A said B would do. 
*   **Result:** This scenario is logically consistent.

### Scenario 2: A is the Liar
If A is the liar, then everything A says must be a lie.
*   A says: **"B would tell you that I am the liar."**
*   Since A is the liar, B must be the truth-teller.
*   If you asked B (the truth-teller) "Is A the liar?", B would tell the truth. Since A is actually the liar, B would say, **"Yes, A is the liar."**
*   However, A claimed that B would say this. If B actually *would* say that, then A told the truth.
*   But we started with the premise that A is the liar. A liar cannot tell the truth.
*   **Result:** This scenario creates a logical contradiction.

### Conclusion:
**A is the Truth-Teller and B is the Liar.**
```
</details>

<details><summary><b>qwen3.6-plus</b> — score: 3/10, 417 tokens, 53.9s, 7.7 tok/s</summary>

```
**Answer:** A is the truth-teller, and B is the liar.

**Step-by-step reasoning:**

1. **Identify the two possible scenarios:** Since one person always tells the truth and the other always lies, there are only two valid assignments:
   - Scenario 1: A = Truth-teller, B = Liar
   - Scenario 2: A = Liar, B = Truth-teller

2. **Test Scenario 1 (A tells the truth, B lies):**
   - If A is the truth-teller, A's statement (`"B would tell you that I am the liar."`) must be **true**.
   - Let's verify what B (the liar) would actually say if asked, *"Is A the liar?"*
   - The actual fact is that A is the truth-teller (so A is **not** the liar).
   - Since B always lies, B would falsely claim that A **is** the liar.
   - This matches A's statement exactly. Therefore, Scenario 1 is logically consistent.

3. **Test Scenario 2 (A lies, B tells the truth):**
   - If A is the liar, A's statement must be **false**.
   - This would mean B would **not** say that A is the liar.
   - Let's verify what B (the truth-teller) would actually say if asked, *"Is A the liar?"*
   - The actual fact is that A is the liar.
   - Since B always tells the truth, B would honestly say that A **is** the liar.
   - But this means A's statement is actually **true**, which directly contradicts the premise that A is a liar (a liar cannot make a true statement).
   - Therefore, Scenario 2 is impossible.

4. **Conclusion:** Only Scenario 1 survives logical scrutiny. **A is the truth-teller, and B is the liar.**
```
</details>

<details><summary><b>grok-4.20</b> — score: 3/10, 1221 tokens, 10.2s, 119.5 tok/s</summary>

```
**B is the truth-teller. A is the liar.**

### Step-by-step reasoning:

We have two people: A and B.  
- Exactly one always tells the truth.  
- Exactly one always lies.  
We don't know who is who.  

A makes the following statement:  
**"B would tell you that I (A) am the liar."**

We will consider the two possible cases and see which one is consistent.

#### Case 1: Assume A is the truth-teller (so B is the liar)
- If A is telling the truth, then what he says is true: B *would* indeed say that A is the liar.
- But B is the liar, so B always says the opposite of the truth.
- The truth is that A is *not* the liar (in this case A is the truth-teller).  
  → Therefore B, being a liar, would *not* say that A is the liar. B would instead say that A is *not* the liar.
- This directly contradicts what A claimed ("B would tell you that I am the liar").
- **Contradiction.** Therefore Case 1 is impossible.

#### Case 2: Assume A is the liar (so B is the truth-teller)
- A is lying when he says: "B would tell you that I am the liar."
- Since A is lying, the opposite must be true: B would *not* say that A is the liar.
- B is the truth-teller, so B tells the truth.
- The truth is that A *is* the liar.
- Therefore B would truthfully say: "A is the liar."
- But according to the corrected meaning of A's statement (because A is lying), B would *not* say that. This appears contradictory at first glance — wait, let's re-express A's statement more carefully.

Actually, let's re-analyze the logic...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 1/10, 184 tokens, 101.5s, 1.8 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 3/10, 469 tokens, 21.4s, 21.9 tok/s</summary>

```
Let’s break this down step-by-step.

---

**Step 1: Define the possibilities**

We have two people:  
- **A** (either truth-teller or liar)  
- **B** (opposite of A)  

Possibility 1: A = truth-teller, B = liar.  
Possibility 2: A = liar, B = truth-teller.

---

**Step 2: Interpret A’s statement**

A says: *“B would tell you that I am the liar.”*

This means:  
If you asked B “Is A the liar?”, B would answer “Yes”.

---

**Step 3: Test possibility 1 (A truth-teller, B liar)**

If A is truth-teller, then what A says must be true.  
A says: B would say “A is the liar”.  

- B is the liar.  
- In reality, A is **not** the liar (A is truth-teller).  
- So the truth is: “A is not the liar.”  
- B, being a liar, would say the opposite of the truth: “Yes, A is the liar.”  

Thus B would indeed say “A is the liar” if asked.  
That matches A’s claim.  

So this scenario is consistent.

---

**Step 4: Test possibility 2 (A liar, B truth-teller)**

If A is liar, then what A says is false.  
A says: B would say “A is the liar”.  

- B is truth-teller.  
- In reality, A **is** the liar.  
- So the truth is: “A is the liar.”  
- B, being truth-teller, would say the truth: “Yes, A is the liar.”  

Thus B would say “A is the liar” if asked.  
That means A’s claim is **true** in this scenario too.  

But A is supposed to be a liar — contradiction.  

So possibility 2 is impossible.

---

**Step 5: Conclusion**

Only possibility 1 works:  
**A = truth-teller, B = liar.**

---

**Final answer:*...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 1/10, 1 tokens, 48.6s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 3/10, 901 tokens, 2.7s, 339.2 tok/s</summary>

```
This is a classic logic puzzle! Here's how to solve it step-by-step:

**The Statement:** A says: 'B would tell you that I am the liar.'

**The Goal:** Determine who is the truth-teller and who is the liar.

**The Strategy:** We'll consider both possibilities for who A might be and see if the statement leads to a contradiction.

**Step 1: Assume A is the Truth-Teller.**

*   If A is the truth-teller, then everything A says is true.
*   A's statement is: "B would tell you that I am the liar."
*   Since A is telling the truth, this statement must be true.
*   Therefore, it must be true that B would say A is the liar.

*   Now, let's consider B. If B were to say "A is the liar," and A is actually the truth-teller, then B would be lying.
*   This fits perfectly with our initial assumption: if A is the truth-teller, then B must be the liar.

**Step 2: Assume A is the Liar.**

*   If A is the liar, then everything A says is false.
*   A's statement is: "B would tell you that I am the liar."
*   Since A is lying, this statement must be false.
*   The opposite of "B would tell you that I am the liar" is "B would *not* tell you that I am the liar" (or, more precisely, "B would tell you that I am *not* the liar").

*   So, if A is the liar, then B would tell us that A is *not* the liar.
*   If B were to say "A is not the liar," and A is actually the liar, then B would be telling the truth.
*   This contradicts our initial assumption that A is the liar. If A is the liar, then B must be t...
```
</details>

### SQL_INJECTION

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 1126 tokens, 26.9s, 41.8 tok/s</summary>

```
Here's a **Python Flask route handler** for the `/login` endpoint that:

- **Safely authenticates** a user against a **SQLite database**
- **Prevents SQL injection** using **parameterized queries**
- **Protects against timing attacks** by using **constant-time comparisons**
- **Prevents brute force** by **limiting login attempts** (e.g., using a rate-limiting mechanism or a counter in the database)

---

### ✅ Requirements

- Flask
- SQLite (built-in with Python's `sqlite3` module)
- `bcrypt` for secure password hashing (optional, but recommended)

---

### 📁 Folder Structure (Optional)

```
your_app/
│
├── app.py
├── database.db
└── models.py
```

---

### 📜 `models.py` (Database Models)

```python
import sqlite3
from datetime import datetime

# Create a database connection
def get_db_connection():
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row  # For easier access to columns
    return conn

# Create a users table if it doesn't exist
def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            login_attempts INTEGER DEFAULT 0,
            last_login TIMESTAMP DEFAULT NULL
        )
    ''')
    conn.commit()
    conn.close()
```

---

### 🧠 `app.py` (Flask App)

```python
from flask import Flask, request, jsonify
from models impo...
```
</details>

<details><summary><b>gemma-4-31b</b> — score: 10/10, 1242 tokens, 106.6s, 11.7 tok/s</summary>

```
To implement a secure login route, you must never store passwords in plain text. This example uses `Werkzeug` (which comes bundled with Flask) for secure password hashing and `Flask-Limiter` to prevent brute-force attacks.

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

<details><summary><b>qwen3.6-plus</b> — score: 10/10, 1290 tokens, 96.6s, 13.4 tok/s</summary>

```
Here's a production-minded Flask route handler that addresses all your security requirements. Each protection mechanism is explicitly implemented and documented.

```python
from flask import Flask, request, jsonify
import sqlite3
import time
from collections import defaultdict
from werkzeug.security import check_password_hash, generate_password_hash

app = Flask(__name__)

# =============================================================================
# SECURITY SETUP
# =============================================================================

# 1. TIMING ATTACK PROTECTION:
# Generate a dummy hash at startup. When a username doesn't exist, we still
# run the expensive hash comparison against this dummy to ensure execution
# time remains constant regardless of whether the user exists.
DUMMY_HASH = generate_password_hash("dummy_password_for_constant_time")

# 2. BRUTE FORCE PROTECTION (In-memory for demo; use Redis/Flask-Limiter in prod)
failed_attempts = defaultdict(list)
MAX_ATTEMPTS = 5
LOCKOUT_DURATION = 300  # 5 minutes

def is_locked_out(identifier: str) -> bool:
    """Check if identifier has exceeded failed attempts within the lockout window."""
    now = time.time()
    # Prune expired attempts
    failed_attempts[identifier] = [t for t in failed_attempts[identifier] if now - t < LOCKOUT_DURATION]
    return len(failed_attempts[identifier]) >= MAX_ATTEMPTS

def record_failure(identifier: str) -> None:
    failed_attempts[identifier].append(time.time())

def reset_f...
```
</details>

<details><summary><b>grok-4.20</b> — score: 10/10, 1253 tokens, 8.8s, 142.3 tok/s</summary>

```
**Secure Flask Login Route Handler**

```python
from flask import Blueprint, request, jsonify, current_app, session
import sqlite3
import hashlib
import hmac
import time
from functools import wraps
from datetime import datetime, timedelta

# Create blueprint
auth_bp = Blueprint('auth', __name__)

# Rate limiting storage (in production, use Redis)
login_attempts = {}

def get_db_connection():
    conn = sqlite3.connect('users.db')
    conn.row_factory = sqlite3.Row
    return conn

def constant_time_compare(val1, val2):
    """Compare two strings in constant time to prevent timing attacks."""
    if len(val1) != len(val2):
        return False
    return hmac.compare_digest(val1.encode('utf-8'), val2.encode('utf-8'))

def rate_limit(max_attempts=5, window_seconds=300):
    """Decorator to prevent brute force attacks."""
    def decorator(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            ip = request.remote_addr
            now = time.time()
            
            # Clean old attempts
            if ip in login_attempts:
                login_attempts[ip] = [t for t in login_attempts[ip] if now - t < window_seconds]
                
                if len(login_attempts[ip]) >= max_attempts:
                    return jsonify({
                        "error": "Too many failed login attempts. Please try again later."
                    }), 429
            
            result = f(*args, **kwargs)
            
            # Record failed attempt (only if ...
```
</details>

<details><summary><b>minimax-m2.7</b> — score: 0/10, -1701 tokens, 111.2s, 0.0 tok/s</summary>

```

```
</details>

<details><summary><b>deepseek-v3.2</b> — score: 10/10, 2573 tokens, 102.4s, 25.1 tok/s</summary>

```
Here's a secure Flask route handler for POST `/login` with comprehensive protection measures:

```python
import sqlite3
import hashlib
import hmac
import secrets
import time
from datetime import datetime, timedelta
from functools import wraps
from flask import request, jsonify, current_app, g
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Rate limiting storage (in production, use Redis or similar)
failed_attempts = {}

def rate_limit(f):
    """Decorator for rate limiting login attempts"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        ip = request.remote_addr
        now = time.time()
        
        # Clean old entries
        for key in list(failed_attempts.keys()):
            if now - failed_attempts[key]['timestamp'] > 300:  # 5 minutes
                del failed_attempts[key]
        
        # Check if IP is blocked
        if ip in failed_attempts:
            attempts = failed_attempts[ip]
            if attempts['count'] >= 5:  # Max 5 attempts
                if now - attempts['timestamp'] < 300:  # Block for 5 minutes
                    return jsonify({
                        'error': 'Too many login attempts. Please try again in 5 minutes.'
                    }), 429
                else:
                    # Reset after block period
                    del failed_attempts[ip]
        
        return f(*args, **kwargs)
    return decorated_function

def get_db_connectio...
```
</details>

<details><summary><b>mimo-v2-pro</b> — score: 10/10, 2426 tokens, 41.6s, 58.3 tok/s</summary>

```
Here's a secure Flask login route with comprehensive protection against common vulnerabilities:

```python
import sqlite3
import hashlib
import hmac
import time
import os
from flask import Flask, request, jsonify, make_response
from functools import wraps
from collections import defaultdict
from datetime import datetime, timedelta

app = Flask(__name__)

# Configuration
MAX_LOGIN_ATTEMPTS = 5
LOCKOUT_DURATION = timedelta(minutes=15)
DATABASE = 'users.db'

# In-memory store for brute force protection (use Redis in production)
login_attempts = defaultdict(list)

def get_db_connection():
    """Create a database connection with row factory"""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database with secure schema"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create users table with secure password storage
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            failed_attempts INTEGER DEFAULT 0,
            last_failed_attempt TIMESTAMP,
            account_locked_until TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create index for faster lookups
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_username ON users(username)')
    conn.commi...
```
</details>

<details><summary><b>gemini-2.5-flash-lite</b> — score: 10/10, 3017 tokens, 8.2s, 366.6 tok/s</summary>

```
Here's a comprehensive Python Flask route handler for `POST /login` that incorporates security measures against SQL injection, timing attacks, and brute force, using parameterized queries with SQLite.

**Assumptions:**

*   You have a SQLite database named `users.db`.
*   This database has a table named `users` with at least two columns:
    *   `username` (TEXT, UNIQUE, NOT NULL)
    *   `password_hash` (TEXT, NOT NULL) - This will store the hashed password.
*   You are using a strong password hashing library like `bcrypt`.

**Setup:**

1.  **Install necessary libraries:**
    ```bash
    pip install Flask Flask-SQLAlchemy bcrypt
    ```

2.  **Create a sample `users.db` and `users` table (for demonstration):**

    ```python
    import sqlite3
    import bcrypt

    def setup_database():
        conn = sqlite3.connect('users.db')
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            )
        ''')

        # Add a sample user (replace with your own if needed)
        username = 'testuser'
        password = 'securepassword123'
        hashed_password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())

        try:
            cursor.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                           (username, hashed_password.decode...
```
</details>
