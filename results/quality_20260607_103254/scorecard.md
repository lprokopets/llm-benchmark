# LLM Quality + Latency Scorecard
**Date:** 2026-06-07

## Quality Scores (0-10 per test)

| Test | gemma-4-12b-it-qat-4bit |
|------|------|
| reasoning | **10** |
| strawberry | **10** |
| widgets | - |
| coding | **10** |
| haiku | - |
| bat_ball | **10** |
| truth_liar | - |
| sql_injection | 8 |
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
| **Total** | **48/210** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Type |
|-------|-----------|-----------------|------|
| gemma-4-12b-it-qat-4bit | 15.3 | 30.1 | Gemma 4 12B IT QAT (local, MLX 4-bit, mlx-vlm, MTP + TurboQuant) |

## Full Responses

### REASONING

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 135 tokens, 11.4s, 11.8 tok/s</summary>

```
You should **call in remotely.**

Here is the reasoning:

1.  **Time Constraint:** You only have 15 minutes before the meeting starts. A 10-minute walk leaves you with only 5 minutes to settle in, find your seat, and get your tech ready.
2.  **Risk of Delay:** Because it is raining heavily, you risk getting soaked, dealing with puddles, or being slowed down by the weather, which could make you late or arrive in an unprofessional state.
3.  **Professionalism:** Arriving drenched and stressed is less professional than joining a meeting promptly and dry from your current location.
```
</details>

### STRAWBERRY

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 130 tokens, 7.4s, 17.7 tok/s</summary>

```
To count the number of "r"s in the word "strawberry," let's look at it step by step:

1.  **s**
2.  **t**
3.  **r** (Count: 1)
4.  **a**
5.  **w**
6.  **b**
7.  **e**
8.  **r** (Count: 2)
9.  **r** (Count: 3)
10. **y**

There are **3** "r"s in the word "strawberry."
```
</details>

### WIDGETS

### CODING

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 689 tokens, 43.5s, 15.8 tok/s</summary>

```
To achieve $O(n)$ time complexity, we use a **HashSet**. This allows for $O(1)$ average-time lookups. The strategy is to only start counting a sequence when we find the "beginning" of it (i.e., a number $x$ where $x-1$ does not exist in the set).

Here is the implementation:

```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    """
    Returns the length of the longest consecutive elements sequence.
    
    Time Complexity: O(n) - Each number is visited at most twice.
    Space Complexity: O(n) - To store the numbers in a set.
    """
    # Convert the list to a set for O(1) lookups
    num_set = set(nums)
    longest_streak = 0

    for num in num_set:
        # Check if 'num' is the start of a sequence.
        # If 'num - 1' exists, 'num' is not the start, so we skip it.
        if (num - 1) not in num_set:
            current_num = num
            current_streak = 1

            # Count how many<image|>            consecutive numbers follow
            while (current_num + 1) in num_set:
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
    print(f"Longest consecutive sequence length: {result}")
    
...
```
</details>

### HAIKU

### BAT_BALL

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 139 tokens, 8.3s, 16.8 tok/s</summary>

```
The ball costs **$0.05** (5 cents).

Here is the breakdown:

1.  If the ball costs **$0.05** and the bat costs $1.00 more, the bat costs **$1.05**.
2.  Adding them together: $1.05 + $0.05 = **$1.10**.

**Common mistake:** Many people instinctively say the ball costs $0.10. However, if the ball were $0.10 and the bat were $1.00 more ($1.10), the total would be $1.20.
```
</details>

### TRUTH_LIAR

### SQL_INJECTION

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 8/10, 1172 tokens, 80.1s, 14.6 tok/s</summary>

```
To implement a secure login system, we need to combine several layers of security: **Parameterized Queries** (SQLi protection), **Constant-time Comparisons** (Timing attack protection), and **Rate Limiting** (Brute force protection).

Below is a production-ready implementation using `Flask`, `SQLAlchemy` (the standard for safe DB interaction), `Werkzeug` (for password hashing), and `Flask-Limiter`.

### Prerequisites
You will need to install these packages:
```bash
pip install Flask Flask-SQLAlchemy Werkzeug Flask-Limiter
```

### The Implementation

```python
import time
from flask import Flask, request, jsonify
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

app = Flask(__name__)

# Configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Initialize Rate Limiter (Brute Force Protection)
# Limits a single IP to 5 login attempts per minute
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["200 per day", "500 per hour"],
    storage_uri="memory://"
)

# Database Model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)

# Create the database (Run once)
with app.app_context():
    db.cre...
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
