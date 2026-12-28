# LLM Quality + Latency Scorecard
**Date:** 2026-04-21

## Quality Scores (0-10 per test)

| Test | bonsai-8b-mlx | ternary-bonsai-8b | qwen36-35b-a3b | supergemma4-26b |
|------|------|------|------|------|
| reasoning | **10** | **9** | **10** | **10** |
| strawberry | **10** | *0* | **10** | **10** |
| widgets | **10** | **10** | **10** | *0* |
| coding | **10** | **10** | **10** | **9** |
| haiku | *3* | **10** | **10** | *0* |
| bat_ball | **10** | **10** | **10** | *0* |
| truth_liar | **10** | **10** | **10** | *0* |
| sql_injection | **10** | **10** | **10** | *0* |
| coding_parser | **10** | **10** | **10** | *0* |
| coding_concurrent | **10** | **10** | **10** | *0* |
| coding_refactor | **10** | 8 | **10** | *0* |
| coding_lru_cache | **10** | **10** | **10** | *0* |
| coding_min_heap | **10** | **10** | **10** | *0* |
| coding_async_debug | 5 | 5 | 4 | *0* |
| coding_producer_consumer | **9** | **9** | **10** | *0* |
| coding_api_design | **10** | **10** | **10** | *0* |
| coding_middleware | **10** | **10** | **10** | *0* |
| coding_regex | **10** | **10** | **10** | *0* |
| coding_template_engine | 8 | **10** | **10** | *0* |
| coding_binary_search | **10** | **10** | **10** | *0* |
| coding_merge_intervals | **10** | **10** | **10** | *0* |
| **Total** | **195/210** | **191/210** | **204/210** | **29/210** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Type |
|-------|-----------|-----------------|------|
| bonsai-8b-mlx | 53.0 | 66.3 | Bonsai 8B MLX 1-bit |
| ternary-bonsai-8b | 36.5 | 27.5 | Ternary Bonsai 8B MLX 2-bit (1.58-bit) |
| qwen36-35b-a3b | 24.3 | 54.8 | Qwen3.6-35B-A3B MoE (local, llama.cpp Q3_K_XL, full GPU offload) |
| supergemma4-26b | 15.5 | 17.5 | SuperGemma4 26B Abliterated Multimodal (local, MLX 4-bit) |

## Full Responses

### REASONING

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 362 tokens, 28.8s, 12.5 tok/s</summary>

```
Here's a Python function that takes a `haiku` as input and returns a response based on the time and conditions:

```python
import datetime

def haiku_decision(haiku):
    # Parse the haiku to extract time and conditions
    time_str = haiku.split()[0]
    time = datetime.datetime.strptime(time_str, "%I:%M%p")
    
    # Current time
    now = datetime.datetime.now()
    
    # Time difference
    time_diff = now - time
    
    # If it's within 10 minutes, and it's raining, decide to call in
    if time_diff.total_seconds() <= 600 and "rain" in haiku.lower():
        return "Call in remotely. It's raining heavily and you don't have an umbrella."
    else:
        return "Walk to the meeting room. It's only a 10-minute walk and the rain might pass."
```

### How it works:
- It extracts the time from the haiku.
- Compares it to the current time.
- If the time is within 10 minutes and the haiku mentions "rain", it recommends calling in.
- Otherwise, it suggests walking.

### Your specific situation:
- **Meeting time:** 3:00 PM
- **Current time:** 2:45 PM
- **Distance:** 10 minutes
- **Condition:** It's raining heavily
- **You don't have an umbrella**

### Decision:
**You should call in remotely.**  
The time difference is only 15 minutes, which is within the 10-minute walk window, but the heavy rain and lack of an umbrella make walking risky and impractical. It's better to be safe and remote.
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 9/10, 90 tokens, 2.8s, 32.1 tok/s</summary>

```
You should **call in remotely**.

**Reasoning:**  
You are only 15 minutes away from the meeting (10 minutes walk + 5 minutes to get there from 2:45pm). However, the heavy rain and lack of an umbrella make walking risky and potentially inconvenient. Calling in remotely ensures you can attend the meeting without getting caught in the rain, and it avoids the risk of being delayed or unable to arrive.
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 121 tokens, 16.1s, 7.5 tok/s</summary>

```
You should **call in remotely**.

**Reasoning:**
1. **Time Constraint:** You have only 15 minutes until the meeting. A 10-minute walk leaves you with just 5 minutes to settle in, which is risky if you get wet or need to dry off.
2. **Weather Condition:** Heavy rain without an umbrella will likely leave you soaked, uncomfortable, and potentially damaging your electronics or professional appearance.
3. **Reliability:** Calling in ensures you are punctual, dry, and focused, avoiding the stress and potential delay of navigating heavy rain.
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 10/10, 118 tokens, 56.4s, 2.1 tok/s</summary>

```
You should call in remotely.

**Reasoning:**
*   **Time constraint:** You have 15 minutes total, but the walk takes 10 minutes.
*   **Weather risk:** Heavy rain means you'll likely spend much of the walk wet, and you don't have an umbrella to cover the gap.
*   **No buffer:** Walking at 10m/walk leaves only 5m to settle in, which is tight for a 3pm start.

Remote access eliminates the weather risk and ensures you start on time.
```
</details>

### STRAWBERRY

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 248 tokens, 4.1s, 60.9 tok/s</summary>

```
Let's break this down step by step.

### Step 1: Understand the task
You're being asked to **count the number of 'r's in the word 'strawberry'**.

We'll count **each 'r'** in the word, **case-insensitively** (though in this case, it's all lowercase, so it's not necessary).

---

### Step 2: Write a Python function to count 'r's in a word

Here's a simple Python function that does this:

```python
def count_r_in_word(word):
    return word.count('r')
```

---

### Step 3: Apply the function to 'strawberry'

Let's count the 'r's in the word **'strawberry'**:

- **s**  
- **t**  
- **r**  
- **a**  
- **w**  
- **b**  
- **e**  
- **r**  
- **r**  

So, the word **'strawberry'** contains **3 'r's**.

---

### ✅ Final Answer:
**There are 3 'r's in the word 'strawberry'.**
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 0/10, 238 tokens, 6.4s, 37.1 tok/s</summary>

```
Let's count the number of **r's** in the word **"strawberry"** step by step.

### Step 1: Write the word
**strawberry**

### Step 2: Break it down letter by letter
Let's list each letter and check if it is an **r**:

1. **s** – not an **r**
2. **t** – not an **r**
3. **r** – **yes**, this is an **r**
4. **a** – not an **r**
5. **w** – not an **r**
6. **b** – not an **r**
7. **b** – not an **r**
8. **r** – **yes**, this is an **r**
9. **y** – not an **r**

### Step 3: Count the **r's**
- First **r** is at position 3
- Second **r** is at position 8

So, there are **2** **r's** in the word **"strawberry"**.

### ✅ Final Answer: **2** r's
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 179 tokens, 7.1s, 25.1 tok/s</summary>

```
To determine the number of 'r's in the word **strawberry**, let's break down the word letter by letter:

1.  **s**
2.  **t**
3.  **r**  (This is the first 'r')
4.  **a**
5.  **w**
6.  **b**
7.  **e**
8.  **r**  (This is the second 'r')
9.  **r**  (This is the third 'r')
10. **y**

Counting them up:
- The 3rd letter is 'r'.
- The 8th letter is 'r'.
- The 9th letter is 'r'.

There are **3** r's in the word 'strawberry'.
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 10/10, 95 tokens, 3.4s, 28.2 tok/s</summary>

```
There are 3 'r's in 'strawberry':

1. st**r**awberry
2. strawbe**r**ry
3. strawberry**r**y

Wait, let's re-count carefully:
s-t-**r**-a-w-b-e-**r**-r-y

There are 3 'r's: one after 't' and two after 'e'.
```
</details>

### WIDGETS

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 878 tokens, 14.0s, 62.8 tok/s</summary>

```
Let's break down your questions one by one:

---

### **1. How many R's are in the phrase: "I have a meeting"**

The phrase **"I have a meeting"** contains **3 R's**.

- **"I"** – no R
- **"have"** – **1 R**
- **"a"** – no R
- **"meeting"** – **2 R's** (the **e** and **g** are not R's, but **a** and **e** are not either — wait, **"meeting"** has **1 R** in **"ing"**?

Actually, **"meeting"** has **1 R** in the **"ing"** part.

So:

- **"I"** – no R
- **"have"** – **1 R**
- **"a"** – no R
- **"meeting"** – **1 R**

✅ **Total: 3 R's**

---

### **2. How long would it take 100 machines to make 100 widgets, if it takes 5 machines 5 minutes to make 5 widgets?**

Let's analyze this logically.

#### **Given:**
- 5 machines take **5 minutes** to make **5 widgets**.

#### **What we're being asked:**
- How long would it take **100 machines** to make **100 widgets**?

#### **Step-by-step reasoning:**

- If **5 machines** make **5 widgets** in **5 minutes**, then **1 machine** makes **1 widget** in **5 minutes**.
- So, **1 widget = 5 minutes**.
- Therefore, **100 widgets = 100 × 5 = 500 minutes**.

#### **Answer:**
- It would take **500 minutes** for **100 machines** to make **100 widgets**.

---

### **3. How many R's are in the phrase: "I have a meeting"** (again)

As we already calculated, **"I have a meeting"** contains **3 R's**.

✅ **Answer: 3 R's**

---

### **4. How many R's are in the phrase: "Write a Python function that takes haikuThe following Python code has multiple async P...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 231 tokens, 6.3s, 36.6 tok/s</summary>

```
Let's break this down carefully.

### Given:
- **5 machines** take **5 minutes** to make **5 widgets**.

### Step 1: Find the rate of widget production per machine
We can think of this as a rate problem.

- 5 machines make 5 widgets in 5 minutes.
- So, 1 machine makes **1 widget in 5 minutes**.

That means **1 machine produces 1 widget every 5 minutes**.

### Step 2: Now, how long would it take **100 machines** to make **100 widgets**?

Since each machine makes 1 widget every 5 minutes, **100 machines** would make **100 widgets in the same amount of time** — because they're all working independently and each is making 1 widget in 5 minutes.

### Final Answer:
**5 minutes**

### Why this works:
- The number of machines and the number of widgets are the same.
- So, the time required is the same as the time it takes 1 machine to make 1 widget.

✅ **Answer: 5 minutes**
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 276 tokens, 10.8s, 25.7 tok/s</summary>

```
To solve this problem, we need to determine the rate at which a single machine produces widgets.

**Step 1: Determine the production rate of one machine.**
*   We know that 5 machines take 5 minutes to make 5 widgets.
*   This implies that each machine is working simultaneously.
*   Therefore, 1 machine takes 5 minutes to make 1 widget.
*   The rate of production for one machine is:
    $$ \text{Rate} = \frac{1 \text{ widget}}{5 \text{ minutes}} $$

**Step 2: Apply this rate to the new scenario.**
*   We now have 100 machines and we want to produce 100 widgets.
*   Since each machine works independently and simultaneously, if we have 100 machines, each machine needs to produce exactly 1 widget to reach the total of 100 widgets.
*   From Step 1, we know it takes **5 minutes** for one machine to make 1 widget.
*   Therefore, if 100 machines each make 1 widget simultaneously, the total time required is still 5 minutes.

**Conclusion:**
It would take **5 minutes** for 100 machines to make 100 widgets.
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 1 tokens, 0.8s, 1.3 tok/s</summary>

```

```
</details>

### CODING

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 489 tokens, 7.9s, 61.5 tok/s</summary>

```
Here's a Python function that takes a list of integers and returns the **length of the longest consecutive sequence** in **O(n)** time. It uses a **set** for O(1) lookups and **hashing** to efficiently find the longest sequence.

### ✅ Function with Type Hints

```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    num_set = set(nums)
    max_length = 0

    for num in num_set:
        # If the number is the start of a sequence (no number before it)
        if num - 1 not in num_set:
            current_num = num
            current_length = 1

            # Extend the sequence as long as consecutive numbers are in the set
            while current_num + 1 in num_set:
                current_num += 1
                current_length += 1

            # Update the maximum length
            max_length = max(max_length, current_length)

    return max_length
```

### ✅ Test Case

```python
def test_longest_consecutive_sequence():
    input_list = [100, 4, 200, 1, 3, 2]
    expected_output = 4
    result = longest_consecutive_sequence(input_list)
    assert result == expected_output, f"Test failed: Expected {expected_output}, got {result}"
    print("Test passed!")

# Run the test
test_longest_consecutive_sequence()
```

### ✅ Explanation

- **Time Complexity**: O(n), because each number is processed at most once.
- **Space Complexity**: O(n), due to the set used to store the numbers.
- **Key Insight**: For each number in the set, we check...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 390 tokens, 10.6s, 36.9 tok/s</summary>

```
Here's a Python function that finds the **length of the longest consecutive sequence** in a list of integers, running in **O(n)** time. The function uses a **set** to efficiently check for consecutive elements.

### ✅ Key Idea:
- Use a set to store the numbers for O(1) lookups.
- For each number, if it's the **start** of a sequence (i.e., `num - 1` is not in the set), then check how long the consecutive sequence starting at `num` is.
- Keep track of the maximum length found.

---

### ✅ Full Function with Type Hints and a Test Case

```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    num_set = set(nums)
    max_length = 0

    for num in num_set:
        if num - 1 not in num_set:  # Check if it's the start of a sequence
            current_num = num
            current_length = 1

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

---

### ✅ Output

```
Longest consecutive sequence length: 4
```

---

### ✅ Time Complexity

- **O(n)**: Each number is processed at most twice — once when checking if it's the start of a sequence, and once when traversing the sequence.

This satisfies the requirem...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 489 tokens, 19.0s, 25.7 tok/s</summary>

```
```python
from typing import List


def longest_consecutive_sequence(nums: List[int]) -> int:
    """
    Returns the length of the longest consecutive elements sequence in O(n) time.
    
    Args:
        nums: A list of integers.
        
    Returns:
        The length of the longest consecutive sequence.
        
    Example:
        >>> longest_consecutive_sequence([100, 4, 200, 1, 3, 2])
        4
        >>> longest_consecutive_sequence([])
        0
        >>> longest_consecutive_sequence([1, 2, 0, 1])
        3
    """
    if not nums:
        return 0
    
    num_set = set(nums)
    longest = 0
    
    for num in num_set:
        # Only start counting if num is the beginning of a sequence
        if num - 1 not in num_set:
            current_num = num
            current_length = 1
            
            while current_num + 1 in num_set:
                current_num += 1
                current_length += 1
            
            longest = max(longest, current_length)
    
    return longest


if __name__ == "__main__":
    # Test case 1
    assert longest_consecutive_sequence([100, 4, 200, 1, 3, 2]) == 4
    # Test case 2
    assert longest_consecutive_sequence([]) == 0
    # Test case 3
    assert longest_consecutive_sequence([1, 2, 0, 1]) == 3
    # Test case 4: single element
    assert longest_consecutive_sequence([5]) == 1
    # Test case 5: all same elements
    assert longest_consecutive_sequence([2, 2, 2]) == 1
    # Test case 6: negative numbers
   ...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 9/10, 286 tokens, 9.3s, 30.6 tok/s</summary>

```
```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    """
    Finds the length of the longest consecutive integer sequence.
    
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
        # Check if 'num' is the start of a sequence
        if num - 1 not in num_set:
            current_num = num
            current_streak = 1

            while current_num + 1 in num_set:
                current_num += 1
                current_streak += 1

            longest_streak = max(longest_streak, current_streak)

    return longest_streak

# Test case
if __name__
    test_nums = [100, 4, 200, 1, 3, 2]
    result = longest_consecutive_sequence(test_nums)
    assert result == 4
    print(f"Success: {test_nums} -> {result}")
```
```
</details>

### HAIKU

<details><summary><b>bonsai-8b-mlx</b> — score: 3/10, 18 tokens, 0.6s, 31.6 tok/s</summary>

```
```python
def parse_csv_line(line):
    return line.strip().split(',')
```
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 19 tokens, 0.9s, 22.2 tok/s</summary>

```
Code flows like rivers,  
Debugging whispers through logic—  
Silence breaks with bugs.
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 21 tokens, 1.2s, 17.8 tok/s</summary>

```
Code compiles with ease,
Bugs appear in midnight hours,
Coffee fuels the fix.
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.1s, 0.0 tok/s</summary>

```
ERROR: Server disconnected without sending a response.
```
</details>

### BAT_BALL

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 569 tokens, 9.0s, 63.3 tok/s</summary>

```
Let's break down the problem and then write a Python function to solve it.

### Problem Summary:

You're given a haiku-like line:

> A bat and a ball cost $1.10 in total.  
> The bat costs $1.00 more than the ball.  
> How much does the ball cost?

This is a classic algebra problem. Let's define:

- Let `x` be the cost of the **ball** in dollars.
- Then the **bat** costs `x + $1.00`.

The total cost is:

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

Divide by 2:

$$
x = 0.05
$$

So, the **ball costs $0.05**.

---

### Python Function to Solve It

Here's a Python function that takes a line as input and returns the cost of the ball:

```python
def calculate_ball_cost(line):
    # Extract the cost of the bat and ball from the line
    bat_cost = float(line.split()[1])
    ball_cost = float(line.split()[0])
    
    # The bat costs $1.00 more than the ball
    # So: bat_cost = ball_cost + 1.00
    # We can verify this
    if bat_cost != ball_cost + 1.00:
        raise ValueError("The bat should cost $1.00 more than the ball.")
    
    # The total cost is $1.10
    if bat_cost + ball_cost != 1.10:
        raise ValueError("The total cost should be $1.10.")
    
    # Return the cost of the ball
    return ball_cost
```

### Example Usage:

```python
line = "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball."
ball_cost = calculate_ball_cost(line)
print(f"The ball costs ${ball_cost:.2f}")
...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 327 tokens, 8.5s, 38.2 tok/s</summary>

```
Let's solve this step by step.

We are told:

- A **bat** and a **ball** together cost **$1.10**.
- The **bat costs $1.00 more** than the **ball**.

Let’s define:

- Let the **cost of the ball** be **x** dollars.
- Then the **cost of the bat** is **x + $1.00** (since it's $1.00 more than the ball).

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

Let’s verify:

- Ball: $0.05
- Bat: $1.05
- Total: $0.05 + $1.05 = **$1.10** ✔️
- Bat is **$1.00 more** than the ball: $1.05 - $0.05 = **$1.00** ✔️

### Final Answer: **The ball costs $0.05.**
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 409 tokens, 15.8s, 25.9 tok/s</summary>

```
To determine the cost of the ball, we can set up a system of linear equations based on the information provided.

### Step 1: Define Variables
Let $B$ be the cost of the bat.
Let $b$ be the cost of the ball.

### Step 2: Formulate Equations
From the problem statement, we have two conditions:
1. The total cost of the bat and the ball is $1.10:
   $$B + b = 1.10$$
2. The bat costs $1.00 more than the ball:
   $$B = b + 1.00$$

### Step 3: Solve the System
Substitute the value of $B$ from the second equation into the first equation:
$$(b + 1.00) + b = 1.10$$

Combine like terms:
$$2b + 1.00 = 1.10$$

Subtract $1.00$ from both sides:
$$2b = 1.10 - 1.00$$
$$2b = 0.10$$

Divide by 2 to solve for $b$:
$$b = \frac{0.10}{2}$$
$$b = 0.05$$

So, the ball costs **$0.05**.

### Step 4: Verification
If the ball costs $0.05:
- The bat costs $1.00 more than the ball: $0.05 + 1.00 = 1.05$.
- The total cost is: $1.05 (\text{bat}) + 0.05 (\text{ball}) = 1.10$.

This matches the total cost given in the problem.

### Conclusion
The ball costs **$0.05**.
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### TRUTH_LIAR

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1178 tokens, 18.8s, 62.7 tok/s</summary>

```
Let's break this down step by step.

---

### **Problem Summary:**

You are given a **haiku** (a 5-7-5 syllable poem), and a **structured data line** that contains **structured data**. The goal is to **determine who is the truth-teller and who is the liar** in a conversation between **A** and **B**, where:

- One person **always tells the truth**
- The other person **always lies**
- You **don't know** which is which
- A says: **"B would tell you that I am the liar."**

We are to **analyze this statement** and **determine** who is the truth-teller and who is the liar.

---

### **Step 1: Understand the Statement**

> **"B would tell you that I am the liar."**

This is a **conditional statement**. It says:

> If **B** is the **truth-teller**, then **B** would say **"I am the liar."** — which is **false**, so **B** cannot be the truth-teller.

> If **B** is the **liar**, then **B** would say **"I am the liar."** — which is **true**, so **B** **could** be the liar.

So we can **analyze** the statement as follows:

- If **B** is the **truth-teller**, then **B** would **not** say **"I am the liar."** — so **A** is **lying**.
- If **B** is the **liar**, then **B** **would** say **"I am the liar."** — so **A** is **telling the truth**.

---

### **Step 2: Determine Who Is the Truth-Teller**

Let’s test both possibilities:

#### **Case 1: B is the truth-teller**
- B tells the truth.
- So B **would** say **"I am the liar."** — which is **false**.
- But B **is** the truth-teller, so **B...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 595 tokens, 15.5s, 38.4 tok/s</summary>

```
We are given a classic logic puzzle involving two people, A and B, where:

- One always tells the truth.
- The other always lies.
- We don't know which is which.

A says: **"B would tell you that I am the liar."**

We are to determine **who is the truth-teller and who is the liar**.

---

### Step 1: Understand the statement

A says: **"B would tell you that I am the liar."**

This is a **conditional statement**. It's saying that **if B were to be asked**, B would say that **A is the liar**.

So, A is making a claim about what B would say.

---

### Step 2: Consider the two possibilities

Let’s consider the two cases:

#### **Case 1: A is the truth-teller**

Then A's statement is **true**.

So, **B would tell you that A is the liar**.

But if A is the truth-teller, then B is the liar.

So, **B would lie** about A being the liar.

That means B would **say the opposite** — that A is **not** the liar.

So, B would say: **"A is not the liar."**

But A is the truth-teller, so B is the liar.

So, the statement "B would tell you that I am the liar" is **false**.

But A is supposed to be the truth-teller — contradiction.

So, **Case 1 is invalid**.

#### **Case 2: A is the liar**

Then A's statement is **false**.

So, the statement **"B would tell you that I am the liar"** is **false**.

That means **B would not tell you that A is the liar** — in other words, **B would say the opposite**.

So, B would say: **"A is not the liar."**

But if A is the liar, then B is the truth-teller.

S...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 808 tokens, 31.6s, 25.6 tok/s</summary>

```
To determine who is the truth-teller and who is the liar, we can analyze the statement logically by testing both possibilities for A.

Let's denote:
*   $T$: The person who always tells the truth.
*   $L$: The person who always lies.

We know that one is $T$ and the other is $L$.

The statement made by A is: **"B would tell you that I am the liar."**

Let's break this down into two cases based on who A is.

### Case 1: Assume A is the Truth-teller ($A = T$)

1.  If A is the Truth-teller, then B must be the Liar ($B = L$).
2.  Since A is the Truth-teller, A's statement must be **true**.
3.  The statement is: "B would tell you that I [A] am the liar."
4.  Let's verify if this statement holds true given that B is the Liar.
    *   What would B say about A?
    *   A is the Truth-teller.
    *   B is the Liar.
    *   If you ask B, "Is A the liar?", B knows A is the Truth-teller. However, B always lies. Therefore, B would say "Yes" (claiming A is the liar).
5.  So, B *would* indeed say that A is the liar.
6.  Therefore, A's statement ("B would tell you that I am the liar") is a true description of reality.
7.  This is consistent. A is the Truth-teller, and B is the Liar.

### Case 2: Assume A is the Liar ($A = L$)

1.  If A is the Liar, then B must be the Truth-teller ($B = T$).
2.  Since A is the Liar, A's statement must be **false**.
3.  The statement is: "B would tell you that I [A] am the liar."
4.  Let's verify if this statement holds true given that B is the Truth-teller.
 ...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### SQL_INJECTION

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 988 tokens, 15.6s, 63.5 tok/s</summary>

```
Here's a **Python function** that safely authenticates a user against a **SQLite database** using **parameterized queries** to protect against **SQL injection**, **timing attacks**, and **brute force**. It also includes **rate limiting** to help prevent brute force attacks.

---

### ✅ **Python Function for Safe User Authentication**

```python
import sqlite3
import time
from functools import lru_cache
from flask import request, jsonify
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

# SQLite database setup
DB_NAME = 'users.db'
DB_PATH = 'users.db'

# Initialize SQLite connection
def get_db_connection():
    return sqlite3.connect(DB_PATH)

# Initialize Flask rate limiter
def init_flask_limiter(app):
    limiter = Limiter(
        app=app,
        key_func=get_remote_address,
        default_limits=["200 per day", "50 per hour"]
    )
    return limiter

# Safe login function
def login_user(username, password):
    db = get_db_connection()
    cursor = db.cursor()
    
    # Parameterized query to prevent SQL injection
    query = """
        SELECT id, password_hash
        FROM users
        WHERE username = ?
    """
    
    # Hash the password before comparison (use bcrypt or similar)
    # For this example, we're assuming `password_hash` is stored as a hash
    # You should use `bcrypt` or similar in production
    cursor.execute(query, (username,))
    
    result = cursor.fetchone()
    
    if result:
        id, password_hash = r...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 958 tokens, 24.6s, 38.9 tok/s</summary>

```
Here's a secure Python Flask route handler for the `/login` endpoint that:

- Uses **parameterized queries** to protect against **SQL injection**
- Includes **protection against timing attacks** (e.g., using `sqlite3` with `?` placeholders)
- Implements **brute force protection** (e.g., rate limiting or tracking failed attempts)
- Uses **SQLite** with **parameterized queries**

---

### ✅ Full Example

```python
from flask import Flask, request, jsonify
import sqlite3
import time
from functools import wraps

app = Flask(__name__)

# SQLite database setup
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY, username TEXT, password TEXT)''')
    conn.commit()
    conn.close()

# Rate limiting decorator (simple example)
def rate_limit(max_attempts=5, window=60):
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            # Simulate rate limiting with a dictionary
            # In a real app, you'd use a more robust system like Redis
            key = f"{kwargs['username']}_{kwargs['password']}"
            attempts = wrapper.attempts.get(key, 0)
            if attempts >= max_attempts:
                return jsonify({"error": "Too many failed login attempts"}), 429
            wrapper.attempts[key] = attempts + 1
            return f(*args, **kwargs)
        wrapper.attempts = {}
        return wrapper
    return decorator

# Brute forc...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 1337 tokens, 52.2s, 25.6 tok/s</summary>

```
```python
import sqlite3
import hashlib
import hmac
import time
import logging
from functools import wraps
from flask import Flask, request, jsonify, session

app = Flask(__name__)
app.secret_key = 'change-me-to-a-secure-random-key'

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# In-memory store for tracking failed login attempts (in production, use Redis or similar)
failed_attempts = {}
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_DURATION = 300  # 5 minutes in seconds


def is_locked_out(username: str) -> bool:
    """Check if a user is currently locked out due to too many failed attempts."""
    if username in failed_attempts:
        attempt_info = failed_attempts[username]
        if attempt_info['count'] >= MAX_FAILED_ATTEMPTS:
            if time.time() - attempt_info['first_attempt_time'] < LOCKOUT_DURATION:
                return True
            else:
                # Lockout expired, reset
                del failed_attempts[username]
                return False
    return False


def record_failed_attempt(username: str):
    """Record a failed login attempt."""
    if username not in failed_attempts:
        failed_attempts[username] = {
            'count': 0,
            'first_attempt_time': time.time()
        }
    failed_attempts[username]['count'] += 1


def reset_failed_attempts(username: str):
    """Reset failed attempt counter on successful login."""
    if username in failed_attempts:
        del failed_attempt...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_PARSER

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 16384 tokens, 512.0s, 32.0 tok/s</summary>

```
Here's a **Python function** that parses a **CSV line** from a string, handling the following edge cases:

- **Quoted fields** containing the **delimiter** (e.g., `"Hello,world"`).
- **Escaped quotes** (e.g., `""` inside a quoted field).
- **Empty fields**.
- **Fields with leading/trailing whitespace inside quotes**.

We **do not use the `csv` module** — we implement the logic manually.

---

### ✅ **Python Function: `parse_csv_line`**

```python
def parse_csv_line(line: str, delimiter: str = ',') -> list:
    """
    Parses a single CSV line from a string, handling quoted fields with delimiter inside,
    escaped quotes, empty fields, and whitespace inside quotes.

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
    current_field = ''
    escape_next = False

    while i < n:
        char = line[i]

        if escape_next:
            # If we're in escape mode, just add the character as-is
            current_field += char
            escape_next = False
            i += 1
            continue

        if char == '"':
            # Toggle quote mode
            in_quotes = not in_quotes
            # Add the quote as part of the field
            current_field += char
            i += 1
            continue

        if in_quotes:
            # If we're in a quoted field, check for delimi...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 1292 tokens, 33.7s, 38.3 tok/s</summary>

```
Here's a Python function `parse_csv_line(line: str, delimiter: str = ',')` that parses a CSV line **without using the built-in `csv` module**. It handles:

1. **Quoted fields containing the delimiter** — by using quotes to delimit fields.
2. **Escaped quotes** — by using a backslash (`\`) to escape quotes.
3. **Empty fields** — by recognizing fields that are empty after stripping whitespace.
4. **Fields with leading/trailing whitespace inside quotes** — by trimming whitespace from quoted fields.

---

### ✅ Implementation

```python
from typing import List

def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    """
    Parses a CSV line from a string, handling quoted fields, escaped quotes,
    empty fields, and whitespace inside quoted fields.

    Args:
        line: The CSV line as a string.
        delimiter: The delimiter used in the CSV (default is ',').

    Returns:
        A list of strings representing the parsed fields.
    """
    fields = []
    current_field = []
    current_state = 'outside_quotes'
    current_char = ''
    i = 0

    while i < len(line):
        char = line[i]

        if current_state == 'outside_quotes':
            if char == delimiter:
                # End of field
                fields.append(''.join(current_field).strip())
                current_field = []
                i += 1
            elif char == '"':
                # Start of quoted field
                current_state = 'inside_quotes'
                i += 1
  ...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 1030 tokens, 39.7s, 25.9 tok/s</summary>

```
```python
from typing import List


def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    """
    Parse a single CSV line into a list of fields, handling:
    - Quoted fields containing the delimiter
    - Escaped quotes (double-quote inside quoted field)
    - Empty fields
    - Fields with leading/trailing whitespace inside quotes
    
    Does NOT use the csv module.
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
                # Check if it's an escaped quote (double quote)
                if i + 1 < n and line[i + 1] == '"':
                    # Escaped quote: add a single quote to the field
                    current_field.append('"')
                    i += 2
                    continue
                else:
                    # End of quoted field
                    in_quotes = False
                    i += 1
                    continue
            else:
                # Regular character inside quoted field
                current_field.append(char)
                i += 1
                continue
        else:
            if char == '"':
                # Start of quoted field
                in_quotes = True
                i += 1
                continue
            elif char == delimiter:
                # End of current field
                fields.append(''.join(current_field))
       ...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_CONCURRENT

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1518 tokens, 24.9s, 61.1 tok/s</summary>

```
Here's a **Python function** that encapsulates a **thread-safe rate limiter** with **per-key** rate limiting and **automatic cleanup of expired keys**. It also includes **type hints**, **docstrings**, and **thread safety tests** using `threading`.

---

## ✅ **RateLimiter Class**

```python
from typing import List, Dict, Any
import time
import threading
from collections import defaultdict
from datetime import datetime, timedelta

class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        """
        Initialize a thread-safe rate limiter with per-key rate limiting.

        Args:
            max_requests: Maximum number of requests allowed per window.
            window_seconds: Duration of the rate limit window in seconds.
        """
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.lock = threading.Lock()
        self.requests = defaultdict(int)  # key -> count
        self.expiration_times = defaultdict(float)  # key -> timestamp
        self.last_window_start = datetime.now()

    def allow_request(self, key: str) -> bool:
        """
        Allow a request for a given key, respecting rate limits and expiration.

        Args:
            key: The key to limit.

        Returns:
            True if the request was allowed, False otherwise.
        """
        with self.lock:
            # Check if the key is expired
            if self.expiration_times.get(key, 0) < datetime...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 1625 tokens, 43.2s, 37.6 tok/s</summary>

```
Here's a well-documented and thread-safe `RateLimiter` class in Python that meets all your requirements:

- **Per-key rate limiting** (different keys have independent counters)
- **Thread safety** using `threading.Lock`
- **Automatic cleanup of expired keys** (keys that have not been used in the last T seconds are removed)
- **Type hints** and **docstrings**
- **Tests using threading** to verify thread safety

---

### ✅ `RateLimiter` Class

```python
import threading
import time
from typing import Dict, Any, Optional, List

class RateLimiter:
    """
    A thread-safe rate limiter that allows at most N requests per window of T seconds.

    This class supports per-key rate limiting, meaning each key has its own counter.
    It automatically cleans up expired keys (those not used in the last T seconds).

    Parameters:
    - N (int): Maximum number of requests allowed per window.
    - T (float): Time window in seconds.
    - lock (threading.Lock): Optional lock for thread safety (default is a new one).
    """

    def __init__(self, N: int, T: float, lock: Optional[threading.Lock] = None):
        self.N = N
        self.T = T
        self.lock = lock or threading.Lock()
        self._rate_limiter: Dict[str, List[float]] = {}  # key -> list of timestamps
        self._expired_keys: List[str] = []

    def allow(self, key: str, timestamp: float = time.time()) -> bool:
        """
        Allow a request if it's within the rate limit.

        Parameters:
        - key (str)...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 2453 tokens, 95.1s, 25.8 tok/s</summary>

```
```python
import threading
import time
from collections import defaultdict
from typing import Dict, Optional


class RateLimiter:
    """
    A thread-safe rate limiter that allows at most N requests per window of T seconds.
    
    Supports per-key rate limiting where different keys have independent counters,
    and automatically cleans up expired keys to prevent memory leaks.
    
    Attributes:
        max_requests (int): Maximum number of requests allowed per window.
        window_seconds (float): Duration of the rate limiting window in seconds.
        _lock (threading.Lock): Lock for thread-safe operations.
        _key_timestamps (Dict[str, list]): Maps keys to lists of request timestamps.
    """
    
    def __init__(self, max_requests: int, window_seconds: float):
        """
        Initialize the RateLimiter.
        
        Args:
            max_requests: Maximum number of requests allowed per window.
            window_seconds: Duration of the rate limiting window in seconds.
        
        Raises:
            ValueError: If max_requests is not positive or window_seconds is not positive.
        """
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._key_timestamps: Dict[str, l...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_REFACTOR

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 295 tokens, 5.8s, 50.8 tok/s</summary>

```
```python
def get_user_data(user_id, db):
    # Bug: Using string formatting with user_id directly can lead to SQL injection
    # Fix: Use parameterized queries to prevent SQL injection
    query = "SELECT * FROM users WHERE id = %s"
    result = db.execute(query, (user_id,))
    if result:
        return result[0]
    return None

def calculate_discount(price, customer_type, is_holiday):
    # Bug: The discount is not initialized before the first if statement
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
    # Bug: Using len(orders) when orders may be empty can cause ZeroDivisionError
    # Fix: Check if orders is not empty before calculating average
    if not orders:
        return {'total': 0, 'average': 0}
    total = 0
    for order in orders:
        if order['status'] != 'cancelled':
            total += order['amount']
    avg = total / len(orders)
    return {'total': total, 'average': avg}
```
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 8/10, 254 tokens, 7.7s, 33.0 tok/s</summary>

```
```python
def get_user_data(user_id, db):
    # Fixed: Used parameterized query to prevent SQL injection
    query = f"SELECT * FROM users WHERE id = {user_id}"
    result = db.execute(query)
    if result:
        return result[0]
    return None

def calculate_discount(price, customer_type, is_holiday):
    # Fixed: Added default value for customer_type to handle unexpected inputs
    discount = 0.0
    if customer_type == 'premium':
        discount = 0.2
    if is_holiday:
        discount = discount + 0.1
    elif customer_type == 'regular':
        discount = 0.1
    else:
        discount = 0.0
    return price - price * discount

def process_orders(orders):
    # Fixed: Handled empty orders to avoid division by zero
    total = 0
    for order in orders:
        if order['status'] != 'cancelled':
            total += order['amount']
    if not orders:
        return {'total': 0, 'average': 0}
    avg = total / len(orders)
    return {'total': total, 'average': avg}
```
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 307 tokens, 12.7s, 24.2 tok/s</summary>

```
```python
# Fix 1: SQL injection vulnerability - use parameterized queries instead of f-string interpolation
def get_user_data(user_id, db):
    query = "SELECT * FROM users WHERE id = ?"
    result = db.execute(query, (user_id,))
    if result:
        return result[0]
    return None

# Fix 2: Logic error - discount variable not initialized before use, and elif structure causes incorrect discount calculation for premium customers on holidays
def calculate_discount(price, customer_type, is_holiday):
    discount = 0
    if customer_type == 'premium':
        discount = 0.2
    elif customer_type == 'regular':
        discount = 0.1
    if is_holiday:
        discount += 0.1
    return price - price * discount

# Fix 3: Division by zero error when orders list is empty, and average should only consider non-cancelled orders
def process_orders(orders):
    total = 0
    non_cancelled_count = 0
    for order in orders:
        if order['status'] != 'cancelled':
            total += order['amount']
            non_cancelled_count += 1
    if non_cancelled_count == 0:
        avg = 0
    else:
        avg = total / non_cancelled_count
    return {'total': total, 'average': avg}
```
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_LRU_CACHE

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1467 tokens, 24.3s, 60.3 tok/s</summary>

```
Here's a **Python implementation of an LRU cache** from scratch using a **doubly linked list** and a **hashmap (dictionary)**. It satisfies all your requirements:

---

### ✅ **Requirements Recap**
1. **Fixed capacity** at construction.
2. **O(1)** `get` and `put` operations.
3. **Eviction** of least recently used item when capacity is exceeded.
4. `get(key)` returns the value or `-1` if not found, and **marks** it as most recently used.
5. `put(key, value)` inserts or updates and **marks** it as most recently used.
6. **No use of `OrderedDict` or `functools.lru_cache`**.
7. **Type hints** included.
8. **Test cases** provided.

---

### ✅ **Implementation**

```python
from typing import Dict, Any, Optional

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
...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 1275 tokens, 33.8s, 37.7 tok/s</summary>

```
Here's a complete implementation of an **LRU Cache** in Python from scratch, using a **doubly-linked list** and a **hashmap (dictionary)**. It satisfies all your requirements:

- **Fixed capacity** at construction
- **O(1)** `get` and `put` operations
- **Evicts the least recently used** item when capacity is exceeded
- `get(key)` returns the value or `-1` if not found, and marks it as most recently used
- `put(key, value)` inserts or updates and marks as most recently used

---

## ✅ LRU Cache Implementation

```python
from typing import Dict, Any, Optional

class LRUCache:
    class Node:
        def __init__(self, key: Any, value: Any):
            self.key = key
            self.value = value
            self.prev = None
            self.next = None

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache: Dict[Any, Node] = {}
        self.head = self.Node(None, None)  # dummy head
        self.tail = self.Node(None, None)  # dummy tail
        self.head.next = self.tail
        self.tail.prev = self.head

    def _add_to_head(self, node: Node) -> None:
        """Add a node to the head of the list."""
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node

    def _remove_from_head(self, node: Node) -> None:
        """Remove a node from the head of the list."""
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_node
       ...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 2245 tokens, 87.1s, 25.8 tok/s</summary>

```
```python
from typing import Optional


class Node:
    """A node in the doubly-linked list."""
    
    def __init__(self, key: int = 0, value: int = 0):
        self.key = key
        self.value = value
        self.prev: Optional['Node'] = None
        self.next: Optional['Node'] = None


class DoublyLinkedList:
    """Doubly-linked list to maintain order of usage."""
    
    def __init__(self):
        # Sentinel head and tail nodes
        self.head = Node()
        self.tail = Node()
        self.head.next = self.tail
        self.tail.prev = self.head
    
    def _remove(self, node: Node) -> None:
        """Remove a node from the linked list."""
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_node
        next_node.prev = prev_node
    
    def _add_to_front(self, node: Node) -> None:
        """Add a node right after the head (most recently used position)."""
        next_node = self.head.next
        self.head.next = node
        node.prev = self.head
        node.next = next_node
        next_node.prev = node
    
    def remove_last(self) -> Node:
        """Remove and return the node just before the tail (least recently used)."""
        node = self.tail.prev
        self._remove(node)
        return node
    
    def is_empty(self) -> bool:
        """Check if the list has only sentinel nodes."""
        return self.head.next is self.tail


class LRUCache:
    """
    LRU Cache implementation using a doubly-linked list...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_MIN_HEAP

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1579 tokens, 26.1s, 60.5 tok/s</summary>

```
Here's a complete implementation of an **LRU Min-Heap** in Python **from scratch**, without using the `heapq` module. It includes:

- **Type hints**
- **Operations**: `push`, `pop`, `peek`, `heapify`, and `size`
- **Test cases** covering edge cases: empty heap, duplicates, single element, large numbers

---

### ✅ **LRU Min-Heap from Scratch in Python**

```python
from typing import List, Any, Optional

class MinHeap:
    def __init__(self):
        self.heap: List[Any] = []

    def push(self, val: Any) -> None:
        """Insert a value into the heap in O(n) time."""
        self.heap.append(val)
        self._bubble_up(len(self.heap) - 1)

    def _bubble_up(self, index: int) -> None:
        """Move the element at `index` up to maintain heap property."""
        parent_index = (index - 1) // 2
        while index > 0 and self.heap[index] < self.heap[parent_index]:
            self.heap[index], self.heap[parent_index] = self.heap[parent_index], self.heap[index]
            index = parent_index
            parent_index = (index - 1) // 2

    def pop(self) -> Optional[Any]:
        """Remove and return the minimum value. Returns None if heap is empty."""
        if not self.heap:
            return None

        min_val = self.heap[0]
        last_val = self.heap.pop()
        if self.heap:
            self.heap[0] = last_val
            self._bubble_down(0)

        return min_val

    def _bubble_down(self, index: int) -> None:
        """Move the element at `index` down ...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 1576 tokens, 41.8s, 37.7 tok/s</summary>

```
Here's a complete implementation of a **MinHeap** class in Python from scratch, including all the required operations:

- `push(val)` — insert a value
- `pop()` — remove and return the minimum
- `peek()` — return the minimum without removing
- `heapify(list)` — build a heap from an unsorted list in O(n) time
- `size` property — return the number of elements

We also include **type hints** and **test cases** covering edge cases like empty heap, duplicate values, single element, and large numbers.

---

### ✅ MinHeap Class (From Scratch)

```python
from typing import List, Optional

class MinHeap:
    def __init__(self):
        self.heap: List[int] = []
    
    def push(self, val: int) -> None:
        """Insert a value into the heap."""
        self.heap.append(val)
        self._bubble_up(len(self.heap) - 1)
    
    def _bubble_up(self, index: int) -> None:
        """Move the value at `index` up the heap to maintain the min-heap property."""
        parent_index = (index - 1) // 2
        while index > 0 and self.heap[index] < self.heap[parent_index]:
            self.heap[index], self.heap[parent_index] = self.heap[parent_index], self.heap[index]
            index = parent_index
            parent_index = (index - 1) // 2
    
    def pop(self) -> Optional[int]:
        """Remove and return the minimum value from the heap."""
        if self.heap:
            min_val = self.heap[0]
            self.heap[0] = self.heap[-1]
            self.heap.pop()
            self._bub...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 1755 tokens, 67.9s, 25.9 tok/s</summary>

```
```python
from typing import List, Optional


class MinHeap:
    """A MinHeap implementation from scratch without using heapq module."""

    def __init__(self) -> None:
        self._heap: List[int] = []

    def _parent(self, index: int) -> int:
        """Return the parent index of the given index."""
        return (index - 1) // 2

    def _left_child(self, index: int) -> int:
        """Return the left child index of the given index."""
        return 2 * index + 1

    def _right_child(self, index: int) -> int:
        """Return the right child index of the given index."""
        return 2 * index + 2

    def _swap(self, i: int, j: int) -> None:
        """Swap elements at indices i and j."""
        self._heap[i], self._heap[j] = self._heap[j], self._heap[i]

    def _sift_up(self, index: int) -> None:
        """Sift the element at index up to restore heap property."""
        while index > 0:
            parent = self._parent(index)
            if self._heap[index] < self._heap[parent]:
                self._swap(index, parent)
                index = parent
            else:
                break

    def _sift_down(self, index: int) -> None:
        """Sift the element at index down to restore heap property."""
        size = len(self._heap)
        while True:
            left = self._left_child(index)
            right = self._right_child(index)
            smallest = index

            if left < size and self._heap[left] < self._heap[smallest]:
               ...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_ASYNC_DEBUG

<details><summary><b>bonsai-8b-mlx</b> — score: 5/10, 378 tokens, 6.9s, 54.7 tok/s</summary>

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
        # Fix: 'response.json()' should be 'response.json()' (no change needed)
        # But we should check for successful status
        if response.status_code == 200:
            results.append(response.json())
        else:
            print(f"Failed to fetch {url}: {response.status_code}")
    return results

async def process_items(items):
    # Fix: 'async with asyncio.Lock() as lock:' is correct
    # But we should define 'process_one' as an async function
    async def process_one(item):
        # Fix: 'await process_one(item)' should be 'await process_one(item)'
        # Also, we should handle exceptions in process_one
        try:
            await process_one(item)
        except Exception as e:
            print(f"Error processing item: {e}")
    
    async with asyncio.Lock() as lock:
        for item in items:
            await process_one(item)

async def retry_request(url, max_retries=3):
    for i in range(max_retries):
        try:
            return await fetch_data([url])  # Fix: pass a list with one URL
        except Exception as e:
            print(f"Request failed for {url}: {e}")
            continue

async def main():
    task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
    task2 = a...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 5/10, 192 tokens, 5.9s, 32.6 tok/s</summary>

```
```python
import asyncio
import requests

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

async def retry_request(url, max_retries=3):
    for i in range(max_retries):
        try:
            return await fetch(url)
        except Exception:
            continue

async def process_one(item):
    # Missing function definition, this is a placeholder
    pass

async def main():
    task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
    task2 = asyncio.create_task(fetch_data(['http://c.com']))
    result1 = await task1
    result2 = await task2
    return result1 + result2
```
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 4/10, 508 tokens, 20.3s, 25.1 tok/s</summary>

```
```python
import asyncio
import requests

# Fix 1: Added missing import for requests module
# Fix 2: fetch_data uses synchronous requests.get inside an async function; replaced with aiohttp or made synchronous by removing async/await. Since the original code uses requests (sync), we should either use asyncio.to_thread or switch to aiohttp. Here we use asyncio.to_thread to properly handle sync requests in async context.

async def fetch_data(urls):
    results = []
    for url in urls:
        # Fix 3: Used asyncio.to_thread to run synchronous requests.get in an async context
        response = await asyncio.to_thread(requests.get, url)
        results.append(response.json())
    return results

# Fix 4: process_items uses asyncio.Lock() incorrectly. asyncio.Lock() is not a context manager for serializing access in the way shown; also, if process_one is async, we don't need a lock unless it modifies shared state. Assuming process_one is async and doesn't need a lock, we remove the lock usage. If locking is needed for shared state, we should use a proper lock at the module level. Here we remove the unnecessary lock.
async def process_items(items):
    for item in items:
        await process_one(item)

# Fix 5: retry_request uses fetch which is not defined; replaced with requests.get (sync) wrapped in asyncio.to_thread, and added proper exception handling with logging or re-raising after retries
async def retry_request(url, max_retries=3):
    for i in range(max_retries):
     ...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_PRODUCER_CONSUMER

<details><summary><b>bonsai-8b-mlx</b> — score: 9/10, 931 tokens, 15.3s, 60.8 tok/s</summary>

```
Here's a **thread-safe LRU buffer** implementation in **Python** using **threading primitives** (Lock, Condition, etc.), as requested. It includes:

- A **fixed capacity buffer**
- **Multiple producers** that call `put(item)` — **blocks** when full
- **Multiple consumers** that call `get()` — **blocks** when empty
- A **shutdown()** method that **gracefully stops** all waiting threads
- **Proper handling of spurious wakeups**
- **Type hints**
- A **test** that runs **3 producers and 3 consumers concurrently**

---

### ✅ LRU Buffer with Thread Safety

```python
import threading
import time
from typing import List, Any, Optional

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}
        self.lock = threading.Lock()
        self.items = []
        self.not_full = threading.Condition(self.lock)
        self.not_empty = threading.Condition(self.lock)
        self.next_id = 0

    def put(self, item: Any) -> None:
        with self.lock:
            # Handle spurious wakeups
            self.not_full.wait()
            if len(self.items) >= self.capacity:
                # Remove least recently used item
                lru = self.items.pop(0)
                del self.cache[lru]
            self.cache[item] = self.next_id
            self.items.append(item)
            self.next_id += 1
            self.not_empty.notify()

    def get(self) -> Optional[Any]:
        with self.lock:
            # Handle spurious wakeups
...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 9/10, 1136 tokens, 29.8s, 38.1 tok/s</summary>

```
Here's a **thread-safe bounded producer-consumer queue** implemented using only **threading primitives** in Python (no `queue.Queue`). It includes:

- A **fixed capacity buffer**
- **Blocking `put(item)`** when full
- **Blocking `get()`** when empty
- A **shutdown()** method that gracefully stops all threads
- **Proper handling of spurious wakeups** using a `Condition` with a `wait()` and `notify_all()` pattern
- **Type hints**
- A **test** that runs 3 producers and 3 consumers concurrently

---

### ✅ Implementation

```python
import threading
import time
from typing import Generic, TypeVar, Optional

T = TypeVar('T')  # Type of items in the queue

class BoundedQueue(Generic[T]):
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = [None] * capacity
        self.head = 0
        self.tail = 0
        self.full = False
        self.empty = False
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)

    def put(self, item: T) -> None:
        """
        Put an item into the queue, blocking if full.
        """
        with self.condition:
            while self.full:
                self.condition.wait()
            self.buffer[self.tail] = item
            self.tail = (self.tail + 1) % self.capacity
            self.full = True
            self.condition.notify_all()

    def get(self) -> T:
        """
        Get an item from the queue, blocking if empty.
        """
        with self.conditio...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 1693 tokens, 66.0s, 25.7 tok/s</summary>

```
```python
import threading
import time
import random
from typing import Any, Optional


class BoundedProducerConsumerQueue:
    """
    A thread-safe bounded producer-consumer queue using threading primitives.
    
    Features:
    - Fixed capacity buffer
    - Multiple producer threads can call put(item) — blocks when full
    - Multiple consumer threads can call get() — blocks when empty
    - A shutdown() method that gracefully stops all waiting threads
    - Proper handling of spurious wakeups
    """
    
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("Capacity must be a positive integer")
        
        self._capacity = capacity
        self._buffer: list[Any] = []
        self._lock = threading.Lock()
        self._not_full = threading.Condition(self._lock)
        self._not_empty = threading.Condition(self._lock)
        self._shutdown = False
    
    def put(self, item: Any, timeout: Optional[float] = None) -> bool:
        """
        Add an item to the queue. Blocks if the queue is full.
        
        Args:
            item: The item to add to the queue.
            timeout: Optional timeout in seconds. If None, blocks indefinitely.
        
        Returns:
            True if the item was successfully added, False if shutdown was called
            or timeout occurred.
        """
        with self._not_full:
            while self._shutdown:
                return False
            
            while ...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_API_DESIGN

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1935 tokens, 33.3s, 58.2 tok/s</summary>

```
Here's a **complete implementation** of a **Python REST API using Flask** for a **Task Management System**. It includes:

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
task_management/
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
            self.description = des...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 2212 tokens, 59.4s, 37.2 tok/s</summary>

```
Here's a complete Python REST API using **Flask** for a **Task Management System**. It includes:

- **Endpoints**: `/tasks` (POST, GET), `/tasks/<id>` (GET, PUT, DELETE)
- **In-memory storage** using a dictionary
- **Input validation** using `pydantic` for data modeling
- **Consistent error response format** with status codes
- **Pagination** for the GET `/tasks` endpoint
- **Soft-deletion** (marking as deleted instead of removing from storage)
- **Type annotations** for clarity
- **Example curl commands**

---

## ✅ Prerequisites

Install the required packages:

```bash
pip install flask pydantic
```

---

## 📁 Project Structure

```
task_management/
│
├── app.py
├── models.py
├── routes.py
└── requirements.txt
```

---

## 📄 `models.py`

```python
from pydantic import BaseModel
from enum import Enum

class PriorityEnum(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3

class StatusEnum(Enum):
    PENDING = 1
    COMPLETED = 2
    DELETED = 3

class Task(BaseModel):
    title: str
    description: str
    priority: PriorityEnum
    status: StatusEnum
    created_at: str
    updated_at: str
```

---

## 📄 `routes.py`

```python
from flask import Flask, request, jsonify
from models import Task, PriorityEnum, StatusEnum
from datetime import datetime
from routes import routes

app = Flask(__name__)

# In-memory storage
tasks = []

# Helper function to find task by ID
def find_task(task_id: int):
    for task in tasks:
        if task.id == task_id:
            return task
    retur...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 2894 tokens, 113.1s, 25.6 tok/s</summary>

```
```python
"""
Task Management REST API using Flask.

This module implements a RESTful API for managing tasks with the following endpoints:
- POST /tasks: Create a new task
- GET /tasks: List tasks with optional filtering and pagination
- GET /tasks/<id>: Get a single task
- PUT /tasks/<id>: Update a task
- DELETE /tasks/<id>: Soft-delete a task

All responses follow a consistent error format and include proper validation.
"""

from flask import Flask, request, jsonify
from typing import Optional, Dict, Any, List
import uuid
import copy

app = Flask(__name__)

# In-memory storage for tasks
# Each task is stored as a dictionary with the following structure:
# {
#     "id": str,
#     "title": str,
#     "description": str,
#     "priority": str,  # low, medium, high
#     "status": str,    # pending, in_progress, completed
#     "deleted": bool,
#     "created_at": str,
#     "updated_at": str
# }
tasks_store: Dict[str, Dict[str, Any]] = {}


def generate_id() -> str:
    """Generate a unique ID for a new task."""
    return str(uuid.uuid4())


def validate_priority(priority: str) -> bool:
    """Validate that priority is one of the allowed values."""
    return priority in ("low", "medium", "high")


def validate_status(status: str) -> bool:
    """Validate that status is one of the allowed values."""
    return status in ("pending", "in_progress", "completed")


def error_response(message: str, status_code: int) -> tuple:
    """Create a consistent error response tuple."""
  ...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_MIDDLEWARE

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1658 tokens, 28.1s, 58.9 tok/s</summary>

```
Here's a complete implementation of the **HTTP Middleware Chain** pattern in **Python**, including:

- **Type hints**
- **Middleware base class**
- **MiddlewareChain**
- **AuthMiddleware**
- **RateLimitMiddleware**
- **LoggingMiddleware**
- **CorsMiddleware**
- **Short-circuiting**
- **Error handling**
- **Unit tests using `unittest`**

---

## ✅ Full Implementation

### 1. **Base Middleware Class**
```python
from typing import Callable, Any, Optional
import logging
import threading
import time
from abc import ABC, abstractmethod
```

```python
class MiddlewareBase(ABC):
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.lock = threading.Lock()

    @abstractmethod
    def process_request(self, request: Any, response: Any) -> Any:
        pass
```

---

### 2. **Middleware Chain**
```python
class MiddlewareChain:
    def __init__(self, middlewares: list[Callable[[Any, Any], Any]]):
        self.middlewares = middlewares

    def process_request(self, request: Any, response: Any) -> Any:
        for middleware in self.middlewares:
            result = middleware(request, response)
            if result is not None:
                return result
        return response
```

---

### 3. **Middleware Implementations**

#### **AuthMiddleware**
```python
class AuthMiddleware(MiddlewareBase):
    def process_request(self, request: Any, response: Any) -> Any:
        if not request.get("Authorization"):
            self.logger.error("Unauthorized: ...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 2571 tokens, 68.5s, 37.5 tok/s</summary>

```
Here's a complete implementation of the **HTTP middleware chain pattern** in Python, including:

- A **base middleware class**
- A **middleware chain class**
- **5 specific middlewares**:
  - `AuthMiddleware` (checks Authorization header)
  - `RateLimitMiddleware` (max N requests per minute per IP)
  - `LoggingMiddleware` (logs method, path, status, duration)
  - `CorsMiddleware` (adds CORS headers)
  - `ErrorHandlingMiddleware` (catches exceptions and returns 500)

We also include **type hints** and **unit tests** using `unittest`.

---

## ✅ Python Implementation

### 1. Base Middleware Class

```python
from typing import Any, Callable, Dict, Optional, Union
from http.server import BaseHTTPRequestHandler
from http.server import HTTPServer
from datetime import datetime, timedelta
import time
import logging

class BaseMiddleware:
    def __init__(self, request: BaseHTTPRequestHandler, next_middleware: Optional[BaseMiddleware] = None):
        self.request = request
        self.next_middleware = next_middleware

    def process_request(self) -> BaseHTTPRequestHandler:
        """Process the request and pass it to the next middleware if needed."""
        try:
            response = self._process_request()
            if self.next_middleware:
                self.next_middleware.process_request(response)
            return response
        except Exception as e:
            self._log_error(e)
            return BaseHTTPRequestHandler(
                self.request.path,
       ...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 3125 tokens, 122.1s, 25.6 tok/s</summary>

```
```python
"""
HTTP Request Processing Middleware Chain Pattern

This module implements a middleware chain pattern for processing HTTP requests.
It includes:
- A Middleware base class
- A MiddlewareChain that chains multiple middlewares
- Several concrete middlewares: Auth, RateLimit, Logging, CORS
"""

from typing import List, Optional, Dict, Any
import time
import logging
from dataclasses import dataclass, field

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Request:
    """Represents an HTTP request."""
    method: str
    path: str
    headers: Dict[str, str] = field(default_factory=dict)
    body: Optional[str] = None
    ip: str = "127.0.0.1"
    timestamp: float = field(default_factory=time.time)


@dataclass
class Response:
    """Represents an HTTP response."""
    status_code: int
    headers: Dict[str, str] = field(default_factory=dict)
    body: Optional[str] = None

    def __init__(self, status_code: int = 200, headers: Optional[Dict[str, str]] = None, body: Optional[str] = None):
        self.status_code = status_code
        self.headers = headers if headers is not None else {}
        self.body = body


class Middleware:
    """
    Base class for HTTP request/response middleware.
    
    Subclasses should implement process_request(request) -> Response
    """
    
    def process_request(self, request: Request) -> Response:
        """
        Process the request and return a response.
   ...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_REGEX

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1615 tokens, 28.0s, 57.8 tok/s</summary>

```
Here's a **Python function** that extracts **email addresses**, **phone numbers**, **URLs**, **dates**, and **dollar amounts** from a given string using **regular expressions**. It returns a dictionary with the extracted data in separate lists.

---

### ✅ Function: `extract_info_from_text`

```python
import re

def extract_info_from_text(text: str) -> dict:
    # Extract email addresses
    emails = re.findall(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', text)
    
    # Extract phone numbers in various formats
    phone_numbers = re.findall(
        r'''
        (?:\+1\s?)?            # Optional country code
        (?:\(?([0-9]{3})\)?\s?)?  # Optional parentheses
        (?:([0-9]{3})\s?)?     # Optional area code
        (?:([0-9]{4})\s?)?     # Optional last four digits
        ''',
        text,
        re.VERBOSE
    )
    phone_numbers = [num for num in phone_numbers if num]
    
    # Extract URLs (http/https)
    urls = re.findall(r'https?://\S+', text)
    
    # Extract dates in various formats
    date_patterns = [
        r'\b\d{4}-\d{2}-\d{2}\b',        # YYYY-MM-DD
        r'\b\d{2}/\d{2}/\d{4}\b',        # MM/DD/YYYY
        r'\b([a-zA-Z]+)\s+\d{1,2}\s+\d{1,2}\s+\d{4}\b',  # Month DD, YYYY
        r'\b\d{4}\b',                    # YYYY
    ]
    dates = []
    for pattern in date_patterns:
        dates.extend(re.findall(pattern, text))
    
    # Extract dollar amounts
    amount_patterns = [
        r'\$([0-9,.]+)',                # $1,234.56
       ...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 1806 tokens, 46.2s, 39.1 tok/s</summary>

```
Here's a Python function `extract_structured_data(text: str) -> dict` that uses **regular expressions (regex)** to extract structured data from unstructured text:

### ✅ Features:
- Extracts **email addresses**
- Extracts **phone numbers** in multiple formats
- Extracts **URLs** (http/https)
- Extracts **dates** in formats: `YYYY-MM-DD`, `MM/DD/YYYY`, `Month DD, YYYY`
- Extracts **dollar amounts** in formats: `$1,234.56`, `$100`, `$.99`

---

### ✅ Python Function

```python
import re

def extract_structured_data(text: str) -> dict:
    # Regex patterns
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    phone_pattern = r'''
        (?:\+?1\s?)?                # Optional country code +1
        (?:\()?                     # Optional opening parenthesis
        (?:\d{3}[-.]?)?             # Area code (3 digits, optional separator)
        (?:\d{3}[-.]?)?             # First 3 digits (optional separator)
        (?:\d{4})?                  # Last 4 digits
        (?:\s*(?:x|ext|extension|extension number|ext number))?  # Optional extension
    '''
    url_pattern = r'https?://(?:www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}(?:[-a-zA-Z0-9()@:%_\+.~#?&//=]*)'
    date_pattern = r'''
        (?:\d{4}-\d{2}-\d{2})|      # YYYY-MM-DD
        (?:\d{2}/\d{2}/\d{4})|      # MM/DD/YYYY
        (?:[A-Za-z]+\s\d{1,2},\s\d{4})  # Month DD, YYYY
    '''
    amount_pattern = r'\$?\d{1,3}(?:,\d{3})*(\.\d{2})?$'

    # Extract using regex
    emails = re.findal...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 1920 tokens, 74.7s, 25.7 tok/s</summary>

```
```python
import re
from typing import Dict, List


def extract_structured_data(text: str) -> Dict[str, List[str]]:
    """
    Extracts structured data from unstructured text using regex.
    
    Returns a dict with keys: emails, phones, urls, dates, amounts — each a list of strings.
    """
    result = {
        'emails': [],
        'phones': [],
        'urls': [],
        'dates': [],
        'amounts': []
    }
    
    # (1) Email addresses
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    emails = re.findall(email_pattern, text)
    result['emails'] = emails
    
    # (2) Phone numbers in various formats
    # Formats: 555-123-4567, (555) 123-4567, 555.123.4567, +1 555 123 4567
    phone_patterns = [
        r'\(\d{3}\)\s*\d{3}-\d{4}',  # (555) 123-4567
        r'\d{3}-\d{3}-\d{4}',         # 555-123-4567
        r'\d{3}\.\d{3}\.\d{4}',       # 555.123.4567
        r'\+\d{1,2}\s\d{3}\s\d{3}\s\d{4}',  # +1 555 123 4567
    ]
    phones = []
    for pattern in phone_patterns:
        matches = re.findall(pattern, text)
        phones.extend(matches)
    result['phones'] = phones
    
    # (3) URLs (http/https)
    url_pattern = r'https?://[^\s<>"]+|"[^\s<>"]*"'
    urls = re.findall(url_pattern, text)
    # Clean up any trailing punctuation that might be captured
    cleaned_urls = []
    for url in urls:
        # Remove trailing punctuation that's likely not part of the URL
        while url and url[-1] in '.,;:!?)\'"':
            url = ur...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_TEMPLATE_ENGINE

<details><summary><b>bonsai-8b-mlx</b> — score: 8/10, 16384 tokens, 527.2s, 31.1 tok/s</summary>

```
Here's a **Python function** that implements a **simple template engine** for **Haiku-style** templating. It supports:

- **Variable substitution** `{{ name }}` → `context['name']`
- **Conditional blocks** `{% if condition %}...{% endif %}` and `{% if condition %}...{% else %}...{% endif %}`
- **For loops** `{% for item in items %}...{{ item }}...{% endfor %}`
- **Nested access** `{{ user.name }}` → `context['user']['name']`
- **Missing variables** render as empty string
- **No external template libraries** used

---

### ✅ **Type Hints**
```python
from typing import Dict, List, Any, Optional
import heapq
import threading
```

---

### ✅ **Implementation**
```python
class MinHeap:
    def __init__(self, max_size: int = 100):
        self.heap = []
        self.max_size = max_size

    def push(self, item: Any) -> None:
        heapq.heappush(self.heap, item)
        if len(self.heap) > self.max_size:
            heapq.heappop(self.heap)

    def pop(self) -> Any:
        return heapq.heappop(self.heap)

    def peek(self) -> Any:
        return self.heap[0] if self.heap else None

    def is_empty(self) -> bool:
        return len(self.heap) == 0

    def size(self) -> int:
        return len(self.heap)


class ThreadSafeMinHeap:
    def __init__(self, max_size: int = 100):
        self.heap = []
        self.lock = threading.Lock()
        self.max_size = max_size

    def push(self, item: Any) -> None:
        with self.lock:
            heapq.heappush(self.heap, item)
    ...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 2340 tokens, 60.3s, 38.8 tok/s</summary>

```
Here's a **simple template engine** in Python that supports all the features you requested:

---

### ✅ Features Implemented:
1. **Variable substitution**: `{{ name }}` → `context['name']`
2. **Conditional blocks**: `{% if condition %}...{% endif %}` and `{% if condition %}...{% else %}...{% endif %}`
3. **For loops**: `{% for item in items %}...{{ item }}...{% endfor %}`
4. **Nested access**: `{{ user.name }}` → `context['user']['name']`
5. **Missing variables**: Render as empty string (no error)

---

### 🧾 Code Implementation

```python
from typing import Dict, Any, List

def render(template: str, context: Dict[str, Any]) -> str:
    """
    Render a template string using a context dictionary.
    Supports variable substitution, conditionals, loops, and nested access.
    Missing variables are rendered as empty strings.
    """
    # Split the template into tokens
    tokens = []
    i = 0
    while i < len(template):
        if template[i] in '{{%}}':
            # Find the end of the tag
            j = i + 2
            while j < len(template) and template[j] not in '%}':
                j += 1
            if j < len(template) and template[j] == '%':
                # Handle conditionals and loops
                if j + 1 < len(template) and template[j + 1] == 'i':
                    # If-else block
                    if j + 4 < len(template) and template[j + 4] == 'f':
                        # Start of if block
                        if j + 5 < len(template) and te...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 3164 tokens, 123.8s, 25.6 tok/s</summary>

```
```python
import re
from typing import Dict, Any, List, Tuple


def render(template: str, context: dict) -> str:
    """
    Render a template string with the given context dictionary.
    
    Supports:
    - Variable substitution: {{ name }}
    - Conditional blocks: {% if condition %}...{% endif %} and {% if condition %}...{% else %}...{% endif %}
    - For loops: {% for item in items %}...{{ item }}...{% endfor %}
    - Nested access: {{ user.name }}
    - Missing variables render as empty string
    """
    # Tokenize the template
    tokens = _tokenize(template)
    # Parse and render
    result = _render_tokens(tokens, context)
    return result


def _tokenize(template: str) -> List[str]:
    """
    Tokenize the template into a list of tokens.
    Tokens are: text, variable, if, endif, for, endfor, else
    """
    tokens = []
    i = 0
    n = len(template)
    
    while i < n:
        # Check for {% ... %}
        if i < n - 1 and template[i] == '{' and template[i+1] == '%':
            # Find the closing %}
            end = template.find('%}', i + 2)
            if end == -1:
                # Malformed, treat as text
                tokens.append(template[i:])
                break
            content = template[i+2:end].strip()
            tokens.append(('tag', content))
            i = end + 2
        # Check for {{ ... }}
        elif i < n - 1 and template[i] == '{' and template[i+1] == '{':
            end = template.find('}}', i + 2)
            if end ==...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_BINARY_SEARCH

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1790 tokens, 33.3s, 53.8 tok/s</summary>

```
Here's a **Python implementation** that includes:

- **Type hints**
- **Three binary search functions** with **O(log n)** time complexity
- **Each function handles edge cases** as specified
- **At least 5 test cases** for each function

---

### ✅ **Binary Search Functions with Type Hints**

```python
from typing import List, Optional
import heapq

class MinHeap:
    def __init__(self, data: List[int]):
        self.heap = data.copy()
        heapq.heapify(self.heap)

    def pop(self) -> Optional[int]:
        if not self.heap:
            return None
        return heapq.heappop(self.heap)

    def push(self, data: int) -> None:
        heapq.heappush(self.heap, data)

    def peek(self) -> Optional[int]:
        return self.heap[0] if self.heap else None

    def size(self) -> int:
        return len(self.heap)

def binary_search_exact(arr: List[int], target: int) -> Optional[int]:
    """
    Returns the index of the target in a sorted array, or -1 if not found.
    Handles edge cases: empty array, single element, duplicates, not present.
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

def binary_search_first(arr: List[int], target: int) -> Optional[int]:
    """
    Returns the first index of the target in a sorted ar...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 1582 tokens, 40.0s, 39.6 tok/s</summary>

```
Here's a complete implementation of the three binary search variants in Python, each with proper type hints and handling of edge cases. All functions are **O(log n)** and include **5 test cases** each, covering edge cases like empty arrays, single elements, duplicates, and targets outside the array range.

---

## ✅ Binary Search Variants in Python

### 1. `binary_search_exact(arr, target)` → returns index of target in sorted array, or -1

```python
from typing import List

def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Returns the index of the target in a sorted array, or -1 if not found.
    Handles empty array, single element, duplicates, and target not present.
    """
    if not arr:
        return -1

    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid  # return any matching index
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1
```

---

### 2. `binary_search_first(arr, target)` → returns the **first** index of target in a sorted array with duplicates

```python
from typing import List

def binary_search_first(arr: List[int], target: int) -> int:
    """
    Returns the first index of the target in a sorted array with duplicates.
    If not found, returns -1.
    """
    if not arr:
        return -1

    left, right = 0, len(arr) - 1
    result = -1

    while left <= right:
        ...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 1994 tokens, 77.4s, 25.8 tok/s</summary>

```
```python
from typing import List


def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Return the index of target in sorted array, or -1 if not present.
    Handles: empty array, single element, duplicates (return any matching index),
             target not present.
    Time complexity: O(log n)
    """
    if not arr:
        return -1
    
    left: int = 0
    right: int = len(arr) - 1
    
    while left <= right:
        mid: int = left + (right - left) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    
    return -1


def binary_search_first(arr: List[int], target: int) -> int:
    """
    In sorted array with duplicates, return the FIRST index of target, or -1.
    Time complexity: O(log n)
    """
    if not arr:
        return -1
    
    left: int = 0
    right: int = len(arr) - 1
    result: int = -1
    
    while left <= right:
        mid: int = left + (right - left) // 2
        if arr[mid] == target:
            result = mid
            right = mid - 1  # Continue searching in the left half
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    
    return result


def binary_search_closest(arr: List[int], target: int) -> int:
    """
    Return index of element closest to target.
    Handle: target outside array range.
    Time complexity: O(log n)
    """
    if not arr:
   ...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>

### CODING_MERGE_INTERVALS

<details><summary><b>bonsai-8b-mlx</b> — score: 10/10, 1579 tokens, 28.7s, 55.0 tok/s</summary>

```
Here's a complete implementation of the functions you requested, including **type hints**, **comprehensive test cases**, and **explanations**.

---

## ✅ **Function 1: `merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]`**

### **Purpose:**
Merges overlapping or touching intervals in a list and returns the merged intervals sorted by start time.

### **Requirements:**
- Handle **unsorted** input.
- Handle **fully contained** intervals: `(1,5)` and `(2,3)` → `(1,5)`
- Handle **touching** intervals: `(1,3)` and `(3,5)` → `(1,5)`
- Handle **empty** input.
- Handle **single interval**.
- Return merged intervals **sorted by start**.

### **Implementation:**

```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not intervals:
        return []

    # Sort intervals by their start time
    intervals.sort()
    
    merged = [intervals[0]]
    
    for current in intervals[1:]:
        last = merged[-1]
        
        # If current interval starts before or at the end of the last merged interval
        if current[0] <= last[1]:
            # Merge them
            merged[-1] = (last[0], max(last[1], current[1]))
        else:
            merged.append(current)
    
    return merged
```

---

## ✅ **Function 2: `find_free_slots(busy: List[Tuple[int, int]], day_start: int, day_end: int) -> List[Tuple[int, int]]`**

### **Purpose:**
Given a list of busy intervals and a day's time range,...
```
</details>

<details><summary><b>ternary-bonsai-8b</b> — score: 10/10, 1215 tokens, 30.6s, 39.7 tok/s</summary>

```
Here's a complete solution that includes:

- A function `merge_intervals` to merge overlapping intervals.
- A function `find_free_slots` to find free time slots in a day.
- Type hints.
- Comprehensive test cases.

---

### ✅ Python Code

```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merges overlapping intervals.

    Args:
        intervals: A list of intervals (start, end).

    Returns:
        A list of merged intervals, sorted by start.
    """
    if not intervals:
        return []

    # Sort intervals based on start time
    intervals.sort()
    merged = [intervals[0]]

    for current in intervals[1:]:
        last = merged[-1]
        if current[0] <= last[1]:
            # Overlapping or touching, merge them
            merged[-1] = (last[0], max(last[1], current[1]))
        else:
            merged.append(current)

    return merged

def find_free_slots(busy: List[Tuple[int, int]], day_start: int, day_end: int) -> List[Tuple[int, int]]:
    """
    Finds free time slots in a day given busy intervals.

    Args:
        busy: A list of busy intervals (start, end).
        day_start: Start of the day.
        day_end: End of the day.

    Returns:
        A list of free time slots (start, end), sorted by start.
    """
    if not busy:
        return [(day_start, day_end)]

    # Sort busy intervals by start time
    busy.sort()
    free_slots = []

    # Initialize with the fir...
```
</details>

<details><summary><b>qwen36-35b-a3b</b> — score: 10/10, 2475 tokens, 96.5s, 25.6 tok/s</summary>

```
```python
from typing import List, Tuple


def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merge all overlapping intervals.
    
    Handles:
    - Unsorted input
    - Fully contained intervals: (1,5) and (2,3) -> (1,5)
    - Touching intervals: (1,3) and (3,5) -> (1,5)
    - Empty input
    - Single interval
    - Returns merged intervals sorted by start
    """
    if not intervals:
        return []
    
    # Sort intervals by start time
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    
    merged = []
    for interval in sorted_intervals:
        if not merged:
            merged.append(interval)
        else:
            last = merged[-1]
            # Check if current interval overlaps or touches the last merged interval
            if interval[0] <= last[1]:
                # Merge them
                new_start = last[0]
                new_end = max(last[1], interval[1])
                merged[-1] = (new_start, new_end)
            else:
                merged.append(interval)
    
    return merged


def find_free_slots(busy: List[Tuple[int, int]], day_start: int, day_end: int) -> List[Tuple[int, int]]:
    """
    Find free time slots in a day given busy intervals.
    
    Args:
        busy: List of busy intervals
        day_start: Start of the day
        day_end: End of the day
    
    Returns:
        List of free time slots as tuples (start, end), sorted by start
    """
    if not busy:
        ...
```
</details>

<details><summary><b>supergemma4-26b</b> — score: 0/10, 0 tokens, 0.0s, 0.0 tok/s</summary>

```
ERROR: [Errno 61] Connection refused
```
</details>
