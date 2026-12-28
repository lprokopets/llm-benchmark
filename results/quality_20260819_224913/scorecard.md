# LLM Quality + Latency Scorecard
**Date:** 2026-08-19

## Quality Scores (0-10 per test)

| Test | ling-3.0-tiny-mlx-4bit |
|------|------|
| reasoning | **10** |
| strawberry | **10** |
| widgets | **10** |
| coding | **10** |
| haiku | **10** |
| bat_ball | **10** |
| truth_liar | **10** |
| sql_injection | **10** |
| coding_parser | **10** |
| coding_concurrent | **10** |
| coding_refactor | **10** |
| coding_lru_cache | **10** |
| coding_min_heap | **10** |
| coding_async_debug | 5 |
| coding_producer_consumer | **10** |
| coding_api_design | **10** |
| coding_middleware | **10** |
| coding_regex | **10** |
| coding_template_engine | **10** |
| coding_binary_search | **10** |
| coding_merge_intervals | **10** |
| **Total** | **205/210** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Wall Clock | Type |
|-------|-----------|-----------------|------------|------|
| ling-3.0-tiny-mlx-4bit | 92.9 | 14.8 | 5m09s | Ling 3.0 tiny (7.9B total / 1.3B active sparse MoE, rapid-mlx MLX 4-bit) |

## Full Responses

### REASONING

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 188 tokens, 2.2s, 84.9 tok/s</summary>

```
Given the current situation, it's best to call in remotely. Here's why:

1. **Weather Conditions**: It's raining heavily, and you don't have an umbrella. Walking in heavy rain without protection can be uncomfortable and potentially unsafe, especially if the rain intensifies quickly.

2. **Time Constraint**: You have a meeting at 3pm, and it's currently 2:45pm. This gives you only 15 minutes to decide and get to the meeting room. Walking in the rain might not be feasible within this time frame, especially if the rain is heavy and the walk is 10 minutes.

3. **Reliability**: Calling in remotely ensures that you won't be late for the meeting. It's a safer and more reliable option given the current conditions.

So, it's advisable to call in remotely to ensure you're on time and comfortable.
```
</details>

### STRAWBERRY

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 170 tokens, 1.8s, 95.1 tok/s</summary>

```
Let's go through the word **'strawberry'** letter by letter and count the **r's**.

**Step 1:** Write out the word:  
**s t r a w b e r r y**

**Step 2:** Identify each **'r'** in the word:  
- 1st **'r'** is in **'str'**  
- 2nd **'r'** is in **'ber'**  
- 3rd **'r'** is in **'rr'** (the double 'r' at the end)

**Step 3:** Count them:  
There are **3** r's in the word **'strawberry'**.

**Final Answer:** **3**
```
</details>

### WIDGETS

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 406 tokens, 4.1s, 98.3 tok/s</summary>

```
Let's think this through step by step.

---

**Step 1: Understand the given rate**

We are told:  
5 machines take 5 minutes to make 5 widgets.

That means:  
- 5 machines → 5 widgets in 5 minutes.  
So, in 5 minutes, each machine makes 1 widget (since 5 machines × 1 widget/machine = 5 widgets).

---

**Step 2: Find the rate per machine**

From above:  
Rate = 1 widget per machine per 5 minutes.

But let's check:  
If 5 machines make 5 widgets in 5 minutes, then in 1 minute, 5 machines make 1 widget.  
So each machine makes \( \frac{1}{5} \) widget per minute.

---

**Step 3: Scale to 100 machines**

If 1 machine makes \( \frac{1}{5} \) widget per minute, then 100 machines make:  
\( 100 \times \frac{1}{5} = 20 \) widgets per minute.

---

**Step 4: Time to make 100 widgets**

We need 100 widgets.  
At 20 widgets per minute, time = \( \frac{100}{20} = 5 \) minutes.

---

**Step 5: Check for consistency**

Alternatively, think proportionally:  
5 machines → 5 widgets in 5 minutes.  
So 1 machine → 1 widget in 5 minutes.  
Then 100 machines → 100 widgets in 5 minutes.

Yes, that’s consistent.

---

\[
\boxed{5}
\]
```
</details>

### CODING

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 410 tokens, 4.3s, 96.3 tok/s</summary>

```
Here's a Python function that finds the length of the longest consecutive sequence in O(n) time:

```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    """
    Returns the length of the longest consecutive elements sequence.
    Runs in O(n) time.
    """
    if not nums:
        return 0

    num_set = set(nums)
    max_length = 0

    for num in num_set:
        # Check if this is the start of a sequence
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
test_input = [100, 4, 200, 1, 3, 2]
result = longest_consecutive_sequence(test_input)
print(f"Longest consecutive sequence length: {result}")  # Output: 4
```

### Explanation:
1. **Convert to Set**: We convert the list to a set for O(1) lookups.
2. **Find Sequence Starts**: For each number, we check if it's the start of a sequence (i.e., `num - 1` is not in the set).
3. **Count Consecutive Numbers**: If it's a start, we count how many consecutive numbers follow.
4. **Track Maximum**: We keep track of the maximum length found.

### Time Complexity:
- **O(n)**: Each number is processed at most twice (once when checking if it's a start, and once when counting). The set operations are O(1) on av...
```
</details>

### HAIKU

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 23 tokens, 0.4s, 61.8 tok/s</summary>

```
Code flows like a river,
Debugging thoughts, lines of light,
Silence, then compile.
```
</details>

### BAT_BALL

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 271 tokens, 2.8s, 96.4 tok/s</summary>

```
Let's think through this carefully.

Let the cost of the **ball** be **x** dollars.

Then the **bat** costs **x + 1.00** dollars (since it costs $1.00 more than the ball).

The total cost is $1.10:

$$x + (x + 1.00) = 1.10$$
$$2x + 1.00 = 1.10$$
$$2x = 0.10$$
$$x = 0.05$$

So the **ball costs $0.05** (5 cents).

**Check:** The bat costs $0.05 + $1.00 = $1.05. Total = $0.05 + $1.05 = $1.10 ✓

A common mistake is to say the ball costs $0.10, but that would make the bat $1.10, and the total would be $1.20 — not $1.10. The key is to remember that the bat costs $1.00 **more** than the ball, not $1.00 **more** than the total.
```
</details>

### TRUTH_LIAR

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 1981 tokens, 20.6s, 96.0 tok/s</summary>

```
Let’s break this down step by step.

---

## **Step 1: Understanding the setup**
We have two people:
- **Truth-teller** (always tells the truth)
- **Liar** (always lies)

We don’t know who is who.

A says:  
> "B would tell you that I am the liar."

---

## **Step 2: Interpret A’s statement**
A says: “B would tell you that I am the liar.”

This means:  
If B were to speak, B would say something like “A is the liar.”

But we don’t know what B actually says — we only know what A claims B would say.

---

## **Step 3: Consider cases**

### **Case 1: A is the truth-teller**
If A is the truth-teller, then what A says is true.  
So B would indeed tell you that A is the liar.  
That means B is the liar (because if B were the truth-teller, B would say “A is the liar” — but if B is the truth-teller, then A is the liar, which contradicts A being the truth-teller).  

Let’s check:  
If A is truth-teller, then B is liar.  
B (liar) would say “A is the liar” — but that’s false, because A is the truth-teller.  
So B would not say that.  
But A says B would say that.  
If A is truth-teller, then B would actually say that, but B is liar so B would not say that.  
Contradiction.

So **A cannot be the truth-teller** in this case.

---

### **Case 2: A is the liar**
If A is the liar, then what A says is false.  
So the statement “B would tell you that I am the liar” is false.  
That means B would **not** tell you that A is the liar.  

So what would B actually say?  
If B is the truth-teller, B...
```
</details>

### SQL_INJECTION

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 1295 tokens, 13.3s, 97.2 tok/s</summary>

```
Here's a comprehensive Flask route handler for `/login` that addresses SQL injection, timing attacks, and brute force protection:

```python
from flask import Flask, request, jsonify
import sqlite3
import hashlib
import time
import os
import re

app = Flask(__name__)

# Configuration
DB_PATH = os.path.join(os.path.dirname(__file__), 'users.db')
MAX_LOGIN_ATTEMPTS = 5
LOCKOUT_DURATION = 300  # 5 minutes
PASSWORD_SALT_LENGTH = 16

def get_salt():
    """Generate a random salt for password hashing."""
    return os.urandom(PASSWORD_SALT_LENGTH).hex()

def hash_password(password, salt):
    """Hash a password with the given salt using SHA-256."""
    return hashlib.sha256((password + salt).encode()).hexdigest()

def get_user(cursor, username):
    """Retrieve user by username with parameterized query."""
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    return cursor.fetchone()

def check_timing_attack(username, password):
    """Check for timing attacks by measuring response time."""
    start_time = time.time()
    # Simulate a small delay to prevent timing attacks
    time.sleep(0.001)
    return time.time() - start_time

def is_rate_limited(ip_address, timestamp):
    """Check if the IP address has exceeded the rate limit."""
    # In a real application, you would use a database or Redis to track attempts
    # For simplicity, we'll use an in-memory dictionary
    if ip_address not in rate_limit_store:
        rate_limit_store[ip_address] = []
    ...
```
</details>

### CODING_PARSER

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 1140 tokens, 11.7s, 97.6 tok/s</summary>

```
Here's a Python function that parses a CSV line from scratch, handling quoted fields, escaped quotes, empty fields, and whitespace:

```python
from typing import List

def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    """
    Parse a single CSV line, handling:
    - Quoted fields containing the delimiter
    - Escaped quotes (double-quote inside quoted field)
    - Empty fields
    - Fields with leading/trailing whitespace inside quotes
    """
    result = []
    i = 0
    n = len(line)
    
    while i < n:
        # Skip leading whitespace
        while i < n and line[i].isspace():
            i += 1
        
        if i >= n:
            break
        
        # If current char is a comma, it's an empty field
        if line[i] == delimiter:
            result.append('')
            i += 1
            continue
        
        # If current char is a quote, we have a quoted field
        if line[i] == '"':
            # Find the end of the quoted field
            j = i + 1
            while j < n:
                if line[j] == '"':
                    # Check if it's an escaped quote (double-quote)
                    if j + 1 < n and line[j + 1] == '"':
                        j += 2  # Skip the escaped quote
                        continue
                    else:
                        # End of quoted field
                        break
                j += 1
            
            if j < n:
                # Extract the field content (remove ...
```
</details>

### CODING_CONCURRENT

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 2221 tokens, 23.3s, 95.5 tok/s</summary>

```
Here's a complete implementation of the `RateLimiter` class with all the requested features, including type hints, docstrings, and thread-safe tests.

```python
import time
import threading
from collections import defaultdict
from typing import Optional


class RateLimiter:
    """
    A thread-safe rate limiter that allows at most N requests per window of T seconds.
    Each key has independent rate limiting.
    """

    def __init__(self, max_requests: int, window_seconds: float):
        """
        Initialize the RateLimiter.

        Args:
            max_requests (int): Maximum number of requests allowed per window.
            window_seconds (float): Duration of the rate limit window in seconds.
        """
        if max_requests <= 0:
            raise ValueError("max_requests must be a positive integer")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be a positive float")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._timestamps: dict[str, list[float]] = defaultdict(list)

    def allow(self, key: str) -> bool:
        """
        Check if a request is allowed for the given key.

        Args:
            key (str): The key to rate limit.

        Returns:
            bool: True if the request is allowed, False otherwise.
        """
        with self._lock:
            now = time.time()
            # Clean up expired timestamps
           ...
```
</details>

### CODING_REFACTOR

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 274 tokens, 3.0s, 89.9 tok/s</summary>

```
```python
def get_user_data(user_id, db):
    query = f"SELECT * FROM users WHERE id = {user_id}"  # Fix: Use parameterized query to prevent SQL injection
    result = db.execute(query)
    if result:
        return result[0]
    return None

def calculate_discount(price, customer_type, is_holiday):
    if customer_type == 'premium':
        discount = 0.2
    elif is_holiday:  # Fix: Changed 'if' to 'elif' to handle both premium and holiday conditions correctly
        discount = discount + 0.1
    elif customer_type == 'regular':
        discount = 0.1
    else:
        discount = 0
    return price - price * discount

def process_orders(orders):
    total = 0
    for order in orders:
        if order['status'] != 'cancelled':
            total += order['amount']
    if len(orders) == 0:  # Fix: Added check to avoid division by zero
        return {'total': total, 'average': 0}
    avg = total / len(orders)
    return {'total': total, 'average': avg}
```
```
</details>

### CODING_LRU_CACHE

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 2621 tokens, 27.9s, 94.1 tok/s</summary>

```
```python
from typing import Any, Optional


class Node:
    """Doubly-linked list node for LRU cache."""

    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key: Any = None, value: Any = None) -> None:
        self.key: Any = key
        self.value: Any = value
        self.prev: Optional[Node] = None
        self.next: Optional[Node] = None


class LRUCache:
    """
    LRU (Least Recently Used) Cache with O(1) get and put operations.
    Uses a doubly-linked list + hashmap for efficient operations.

    Args:
        capacity (int): Maximum number of items the cache can hold.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("Capacity must be a positive integer")
        self._capacity: int = capacity
        self._size: int = 0
        self._head: Optional[Node] = None
        self._tail: Optional[Node] = None
        self._map: dict[Any, Node] = {}

    def get(self, key: Any) -> int:
        """
        Retrieve the value of the key if it exists in the cache.
        Marks the key as most recently used.

        Args:
            key: The key to look up.

        Returns:
            The value if found, otherwise -1.
        """
        node = self._map.get(key)
        if node is None:
            return -1
        self._move_to_front(node)
        return node.value

    def put(self, key: Any, value: Any) -> None:
        """
        Insert or update the key-value pair in the cache.
   ...
```
</details>

### CODING_MIN_HEAP

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 1798 tokens, 18.7s, 96.2 tok/s</summary>

```
Here's a complete implementation of a `MinHeap` class with all required operations, type hints, and test cases:

```python
from typing import Any

class MinHeap:
    """A MinHeap implementation with O(n) heapify and standard heap operations."""
    
    def __init__(self) -> None:
        self._heap: list[Any] = []
    
    @property
    def size(self) -> int:
        return len(self._heap)
    
    def push(self, val: Any) -> None:
        """Insert a value into the heap in O(log n) time."""
        self._heap.append(val)
        self._sift_up(len(self._heap) - 1)
    
    def pop(self) -> Any:
        """Remove and return the minimum value in O(log n) time.
        Raises IndexError if the heap is empty."""
        if self.size == 0:
            raise IndexError("pop from empty heap")
        min_val = self._heap[0]
        last = self._heap.pop()
        if self.size > 0:
            self._heap[0] = last
            self._sift_down(0)
        return min_val
    
    def peek(self) -> Any:
        """Return the minimum value without removing it.
        Raises IndexError if the heap is empty."""
        if self.size == 0:
            raise IndexError("peek from empty heap")
        return self._heap[0]
    
    def heapify(self, lst: list[Any]) -> None:
        """Build a heap from an unsorted list in O(n) time."""
        self._heap = lst.copy()
        n = len(self._heap)
        # Start from the last non-leaf node and sift down each
        for i in range(n // 2 - 1, -1,...
```
</details>

### CODING_ASYNC_DEBUG

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 5/10, 235 tokens, 2.6s, 88.8 tok/s</summary>

```
```python
import asyncio
import requests  # Added missing import

async def fetch_data(urls):
    results = []
    for url in urls:
        response = await requests.get(url)  # Fixed: used requests.get instead of fetch
        results.append(response.json())
    return results

async def process_items(items):
    async with asyncio.Lock() as lock:
        for item in items:
            await process_one(item)  # Fixed: process_one is defined but not called

async def retry_request(url, max_retries=3):
    for i in range(max_retries):
        try:
            return await fetch(url)  # Fixed: used fetch instead of fetch_data
        except Exception:
            continue

async def main():
    task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
    task2 = asyncio.create_task(fetch_data(['http://c.com']))
    result1 = task1.result()
    result2 = task2.result()
    return result1 + result2
```
```
</details>

### CODING_PRODUCER_CONSUMER

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 1227 tokens, 12.6s, 97.3 tok/s</summary>

```
Here's a thread-safe bounded producer-consumer queue implementation in Python using threading primitives:

```python
import threading
import time
from typing import Any, Optional


class BoundedQueue:
    """
    A thread-safe bounded queue with fixed capacity.
    Producers block when the queue is full, consumers block when the queue is empty.
    Supports graceful shutdown via shutdown() method.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("Capacity must be positive")
        self._capacity = capacity
        self._queue: list[Any] = []
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._not_full = threading.Condition(self._lock)
        self._shutdown = False

    def put(self, item: Any) -> None:
        """
        Add an item to the queue. Blocks if the queue is full.
        """
        with self._lock:
            while len(self._queue) >= self._capacity:
                self._not_full.wait()
            self._queue.append(item)
            self._not_empty.notify()

    def get(self) -> Any:
        """
        Remove and return an item from the queue. Blocks if the queue is empty.
        """
        with self._lock:
            while len(self._queue) == 0:
                self._not_empty.wait()
            item = self._queue.pop(0)
            self._not_full.notify()
            return item

    def size(self) -> int:
        """Return the curr...
```
</details>

### CODING_API_DESIGN

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 1745 tokens, 18.1s, 96.2 tok/s</summary>

```
Here's a complete implementation of a Flask REST API for a task management system with all the required endpoints, input validation, error handling, and in-memory storage.

```python
from flask import Flask, request, jsonify
from typing import Optional, Dict, Any
from datetime import datetime
import uuid

app = Flask(__name__)

# In-memory storage
tasks_db: Dict[str, Dict[str, Any]] = {}

# Error response format
def error_response(status_code: int, message: str, errors: list = None) -> tuple:
    return jsonify({"error": message, "errors": errors or []}), status_code

# Task validation
def validate_task(data: dict) -> tuple:
    errors = []
    
    # Validate title
    if 'title' not in data or not data['title'] or not isinstance(data['title'], str):
        errors.append("Title is required and must be a string")
    
    # Validate description
    if 'description' not in data or not data['description'] or not isinstance(data['description'], str):
        errors.append("Description is required and must be a string")
    
    # Validate priority
    valid_priorities = ['low', 'medium', 'high']
    if 'priority' not in data or data['priority'] not in valid_priorities:
        errors.append("Priority must be one of: low, medium, high")
    
    # Validate status
    valid_statuses = ['pending', 'in_progress', 'done']
    if 'status' not in data or data['status'] not in valid_statuses:
        errors.append("Status must be one of: pending, in_progress, done")
    
    return err...
```
</details>

### CODING_MIDDLEWARE

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 1964 tokens, 20.6s, 95.4 tok/s</summary>

```
Here's a comprehensive implementation of the middleware chain pattern for HTTP request processing in Python, following all the specified requirements:

```python
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional


class Request:
    """Represents an HTTP request."""

    def __init__(
        self,
        method: str,
        path: str,
        headers: Dict[str, str] = None,
        body: bytes = b"",
    ):
        self.method = method
        self.path = path
        self.headers = headers or {}
        self.body = body


class Response:
    """Represents an HTTP response."""

    def __init__(
        self,
        status_code: int,
        body: bytes = b"",
        headers: Dict[str, str] = None,
    ):
        self.status_code = status_code
        self.body = body
        self.headers = headers or {}


class Middleware(ABC):
    """Abstract base class for middleware components."""

    @abstractmethod
    def process_request(self, request: Request) -> Optional[Response]:
        """Process the request and return a response if short-circuiting."""
        pass


class AuthMiddleware(Middleware):
    """Middleware that checks the Authorization header."""

    def process_request(self, request: Request) -> Optional[Response]:
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return Response(...
```
</details>

### CODING_REGEX

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 2672 tokens, 28.6s, 93.5 tok/s</summary>

```
```python
import re
from typing import Dict, List


def extract_structured_data(text: str) -> Dict[str, List[str]]:
    """
    Extracts structured data from unstructured text using regex.

    Extracts:
      - Email addresses
      - Phone numbers (various formats)
      - URLs (http/https)
      - Dates (various formats)
      - Dollar amounts

    Args:
        text: Unstructured input string.

    Returns:
        A dictionary with keys 'emails', 'phones', 'urls', 'dates', 'amounts',
        each mapping to a list of extracted strings.
    """

    # --- Email addresses ---
    # Matches: [word chars]@[word chars].[word chars]
    emails = re.findall(r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9._%+\-]+\.[a-zA-Z]{2,}', text)

    # --- Phone numbers ---
    # Matches:
    #   555-123-4567
    #   (555) 123-4567
    #   555.123.4567
    #   +1 555 123 4567
    phone_pattern = r'(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{4})'
    phones = re.findall(phone_pattern, text)

    # --- URLs ---
    # Matches: http:// or https:// followed by domain
    urls = re.findall(r'https?://[a-zA-Z0-9./-]+', text)

    # --- Dates ---
    # Matches:
    #   YYYY-MM-DD
    #   MM/DD/YYYY
    #   Month DD, YYYY
    date_pattern = (
        r'\b\d{4}-\d{2}-\d{2}\b|'  # YYYY-MM-DD
        r'\b\d{2}/\d{2}/\d{4}\b|'  # MM/DD/YYYY
        r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b'
    )
    dates = re.findall(date_pattern, t...
```
</details>

### CODING_TEMPLATE_ENGINE

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 3706 tokens, 40.6s, 91.4 tok/s</summary>

```
Here's a comprehensive implementation of a simple template engine in Python:

```python
import re
from typing import Any


def render(template: str, context: dict) -> str:
    """
    Render a template string with a given context dictionary.
    
    Supports:
    - Variable substitution: {{ name }}
    - Conditional blocks: {% if condition %}...{% endif %} and {% if condition %}...{% else %}...{% endif %}
    - For loops: {% for item in items %}...{{ item }}...{% endfor %}
    - Nested access: {{ user.name }}
    - Missing variables render as empty string
    """
    # Preprocess: replace special characters in the template
    # to avoid issues with regex
    template = template.replace('\\', '\\\\')
    template = template.replace('{%', '{{')
    template = template.replace('}', '}}')

    # Tokenize the template into tokens
    tokens = tokenize(template)

    # Render the tokens
    return render_tokens(tokens, context)


def tokenize(template: str) -> list:
    """Tokenize the template into a list of tokens."""
    tokens = []
    i = 0
    while i < len(template):
        if template[i:i+2] == '{{':
            # Variable substitution: {{ name }}
            tokens.append(('variable', template[i+2:]))
            i += 2
        elif template[i:i+2] == '{%':
            # Control structure
            if template[i+2:i+4] == 'if':
                # Conditional block
                tokens.append(('if', template[i+2:i+4]))
                i += 4
            elif template[...
```
</details>

### CODING_BINARY_SEARCH

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 2033 tokens, 21.3s, 95.3 tok/s</summary>

```
Here are the implementations with comprehensive test cases:

```python
from typing import List


def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Standard binary search for exact match.
    Returns any matching index or -1 if not found.
    O(log n) time complexity.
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
    Binary search for the first occurrence of target in sorted array with duplicates.
    Returns the first index of target or -1 if not found.
    O(log n) time complexity.
    """
    left, right = 0, len(arr) - 1
    result = -1
    while left <= right:
        mid = left + (right - left) // 2
        if arr[mid] == target:
            result = mid
            right = mid - 1  # Continue searching left for earlier occurrence
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return result


def binary_search_closest(arr: List[int], target: int) -> int:
    """
    Binary search for the element closest to target.
    Returns the index of the closest element.
    O(log n) time complexity.
    """
    left, right = 0, len(arr) - 1
    if left > right:
        return 0  # Empty array, return first...
```
</details>

### CODING_MERGE_INTERVALS

<details><summary><b>ling-3.0-tiny-mlx-4bit</b> — score: 10/10, 2926 tokens, 31.5s, 93.0 tok/s</summary>

```
Here's a comprehensive solution with both functions and test cases:

```python
from typing import List, Tuple


def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merges overlapping intervals from a list of intervals.
    
    Args:
        intervals: List of tuples (start, end) representing intervals.
        
    Returns:
        List of merged intervals sorted by start time.
        
    Examples:
        >>> merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)])
        [(1, 6), (8, 10), (15, 18)]
        
        >>> merge_intervals([(1, 5), (2, 3)])
        [(1, 5)]
        
        >>> merge_intervals([(1, 3), (3, 5)])
        [(1, 5)]
        
        >>> merge_intervals([])
        []
        
        >>> merge_intervals([(5, 5)])
        [(5, 5)]
    """
    if not intervals:
        return []
    
    # Sort intervals by start time
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    
    merged = []
    current_start, current_end = sorted_intervals[0]
    
    for start, end in sorted_intervals[1:]:
        if start <= current_end:  # Overlapping or touching intervals
            # Merge by extending the end if needed
            current_end = max(current_end, end)
        else:  # No overlap
            merged.append((current_start, current_end))
            current_start, current_end = start, end
    
    # Add the last interval
    merged.append((current_start, current_end))
    
    return merged


def find_fr...
```
</details>
