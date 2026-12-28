# LLM Quality + Latency Scorecard
**Date:** 2026-06-07

## Quality Scores (0-10 per test)

| Test | gemma-4-26b-a4b-it-qat-mlx |
|------|------|
| reasoning | **10** |
| strawberry | **10** |
| widgets | - |
| coding | **10** |
| haiku | - |
| bat_ball | **10** |
| truth_liar | - |
| sql_injection | **10** |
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
| **Total** | **50/210** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Type |
|-------|-----------|-----------------|------|
| gemma-4-26b-a4b-it-qat-mlx | 31.1 | 17.1 | Gemma 4 26B A4B IT QAT (local, MLX 4-bit, MTP + TurboQuant) |

## Full Responses

### REASONING

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 127 tokens, 9.3s, 13.7 tok/s</summary>

```
You should **call in remotely**.

**Reasoning:**
1.  **Time Constraint:** You only have 15 minutes. A 10-minute walk plus the time to dry off and settle in means you will likely arrive late or arrive soaking wet.
2.  **Professionalism:** Arriving at a meeting drenched from the rain can be distracting to other participants and may make you feel uncomfortable for the remainder of the meeting.
3.  **Efficiency:** Calling in allows you to be ready exactly at 3:00 PM without the risk of being delayed by the weather or the commute.
```
</details>

### STRAWBERRY

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 151 tokens, 4.6s, 33.1 tok/s</summary>

```
To find out how many "r"s are in the word "strawberry," let's break it down step by step:

1.  **Identify the word:** strawberry
2.  **Break the word into individual letters:** s - t - **r** - a - w - b - e - **r** - **r** - y
3.  **Count each "r" as we go:**
    *   The 3rd letter is **r** (1)
    *   The 8th letter is **r** (2)
    *   The 9th letter is **r** (3)

There are **3** "r"s in the word strawberry.
```
</details>

### WIDGETS

### CODING

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 720 tokens, 21.1s, 34.1 tok/s</summary>

```
To achieve $O(n)$ time complexity, we use a **Python set**. Looking up an element in a set takes $O(1)$ on average. By iterating through the list and only starting a sequence count when we find the "start" of a sequence (i.e., `number - 1` is not in the set), we ensure that each number is visited only a constant number of times.

Here is the implementation:

```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    """
    Finds the length of the longest consecutive elements sequence in O(n) time.
    
    Args:
        nums: A list of integers.
        
    Returns:
        The length of the longest consecutive sequence.
    """
    # Convert list to a set for O(1) average lookup time
    num_set = set(nums)
    max_length = 0

    for num in num_set:
        # Check if 'num' is the start of a sequence.
        # If 'num - 1' exists in the set, 'num' is not the start of a sequence.
        if (num - 1) not in num_set:
            current_num = num
            current_streak = 1

            # Incrementally check for the next numbers in the sequence
            while (current_num + 1) in num_set:
                current_num += 1
                current_streak += 1

            max_length = max(max_length, current_streak)

    return max_length

# --- Test Case ---
if __name__ == "__main__":
    # Example 1: Provided in the prompt
    input_list = [100, 4, 200, 1, 3, 2]
    result = longest_consecutive_sequence(input_list)
    print(f"Inp...
```
</details>

### HAIKU

### BAT_BALL

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 199 tokens, 5.0s, 40.0 tok/s</summary>

```
The ball costs **$0.05** (5 cents).

Here is the breakdown:

1.  Let the cost of the ball be $x$.
2.  The bat costs $1.00 more than the ball, so the bat is $x + \$1.00$.
3.  Together, they cost $1.10:
    $x + (x + 1.00) = 1.10$
4.  Simplify the equation:
    $2x + 1.00 = 1.10$
5.  Subtract 1.00 from both sides:
    $2x = 0.10$
6.  Divide by 2:
    $x = 0.05$

**Check:**
Ball ($0.05) + Bat ($1.05) = $1.10.
```
</details>

### TRUTH_LIAR

### SQL_INJECTION

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 1579 tokens, 45.5s, 34.7 tok/s</summary>

```
To implement this securely, we need to use several layers of defense:
1.  **SQL Injection Protection:** Use parameterized queries (the `?` placeholder in `sqlite3`).
2.  **Timing Attack Protection:** Use `werkzeug.security` for constant-time password comparison and ensure the database query runs even if the user is not found (to prevent username enumeration via response time).
3.  **Brute Force Protection:** Implement a "rate limiting" mechanism. In a production environment, you should use **Flask-Limiter** with Redis, but I will demonstrate a logic-based approach here.

Here is the complete implementation:

```python
import sqlite3
import time
from flask import Flask, request, jsonify
from werkzeug.security import check_password_hash, generate_password_hash

app = Flask(__name__)

# --- MOCK DATABASE SETUP ---
def init_db():
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            failed_attempts INTEGER DEFAULT 0,
            lockout_until REAL DEFAULT 0
        )
    ''')
    # Seed a test user: username 'admin', password 'password123'
    # In a real app, you'd do this via a registration route
    hashed = generate_password_hash('password123')
    try:
        cursor.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)", ('admin', hashed))
 ...
```
</details>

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
