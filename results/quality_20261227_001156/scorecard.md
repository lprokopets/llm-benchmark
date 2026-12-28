# LLM Quality + Latency Scorecard
**Date:** 2026-12-27

## Summary

| Model | SD | Think | TQ | KC | Card | Wall | tok/s | Score |
|-------|----|-------|----|----|------|------|-------|-------|
| deepseek-v4pro-qwen35-9b-heretic | - | def | - | - | no | 181.6m | 5.2 | **541/810** |

## Dataset Accuracy

| Model | AIME | GPQA Diamond | MMLU-Pro |
|------|------|------|------|
| deepseek-v4pro-qwen35-9b-heretic | 14/20 (70%) | 7/20 (35%) | 16/20 (80%) |

## Quality Scores (0-10 per test)

| Test | deepseek-v4pro-qwen35-9b-heretic |
|------|------|
| reasoning | **10** |
| strawberry | **10** |
| widgets | **10** |
| coding | **10** |
| haiku | **10** |
| bat_ball | **10** |
| truth_liar | *1* |
| sql_injection | **10** |
| coding_parser | *1* |
| coding_concurrent | **10** |
| coding_refactor | *2* |
| coding_lru_cache | **10** |
| coding_min_heap | **10** |
| coding_async_debug | 8 |
| coding_producer_consumer | **10** |
| coding_api_design | **10** |
| coding_middleware | **9** |
| coding_regex | **10** |
| coding_template_engine | *0* |
| coding_binary_search | **10** |
| coding_merge_intervals | **10** |
| mmlupro_0015 | **10** |
| mmlupro_0066 | *0* |
| mmlupro_0006 | *0* |
| mmlupro_0042 | **10** |
| mmlupro_0007 | **10** |
| mmlupro_0022 | **10** |
| mmlupro_0039 | **10** |
| mmlupro_0018 | *0* |
| mmlupro_0016 | **10** |
| mmlupro_0053 | **10** |
| mmlupro_0050 | **10** |
| mmlupro_0040 | *0* |
| mmlupro_0004 | **10** |
| mmlupro_0020 | **10** |
| mmlupro_0062 | **10** |
| mmlupro_0025 | **10** |
| mmlupro_0029 | **10** |
| mmlupro_0033 | **10** |
| mmlupro_0044 | **10** |
| mmlupro_0048 | **10** |
| aime_025 | **10** |
| aime_069 | **10** |
| aime_034 | **10** |
| aime_026 | *0* |
| aime_064 | **10** |
| aime_016 | *0* |
| aime_044 | *0* |
| aime_030 | *0* |
| aime_074 | **10** |
| aime_000 | **10** |
| aime_086 | **10** |
| aime_071 | **10** |
| aime_023 | **10** |
| aime_078 | *0* |
| aime_014 | **10** |
| aime_068 | *0* |
| aime_009 | **10** |
| aime_042 | **10** |
| aime_045 | **10** |
| aime_040 | **10** |
| gpqa_118 | *0* |
| gpqa_128 | *0* |
| gpqa_071 | *0* |
| gpqa_153 | **10** |
| gpqa_132 | **10** |
| gpqa_090 | *0* |
| gpqa_085 | *0* |
| gpqa_154 | **10** |
| gpqa_184 | **10** |
| gpqa_179 | *0* |
| gpqa_052 | **10** |
| gpqa_121 | *0* |
| gpqa_110 | *0* |
| gpqa_032 | *0* |
| gpqa_149 | *0* |
| gpqa_114 | **10** |
| gpqa_145 | *0* |
| gpqa_038 | **10** |
| gpqa_191 | *0* |
| gpqa_087 | *0* |
| **Total** | **541/810** |

## Full Responses

### REASONING

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 71 tokens, 12.5s, 5.7 tok/s</summary>

```
Walk to the meeting room. It’s only a 10-minute walk, and you’ll arrive 5 minutes early, which is ideal. The heavy rain won’t significantly delay you, and you’ll still be in the room on time. Calling in remotely carries risks like poor internet connection or technical glitches, which could disrupt the meeting.
```
</details>

### STRAWBERRY

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 90 tokens, 6.7s, 13.4 tok/s</summary>

```
The word "strawberry" has three 'r's.

Step-by-step count:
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

Total: 3.

\boxed{3}
```
</details>

### WIDGETS

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 39 tokens, 7.5s, 5.2 tok/s</summary>

```
It takes 5 minutes. Each machine produces one widget in 5 minutes, so 100 machines will produce 100 widgets in the same 5 minutes.
```
</details>

### CODING

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 467 tokens, 20.8s, 22.4 tok/s</summary>

```
Below is a Python function that finds the length of the longest consecutive elements sequence in a list of integers. It runs in O(n) time using a hash set for O(1) lookups. Each number is processed at most once, ensuring linear complexity.

```python
from typing import List

def longest_consecutive(nums: List[int]) -> int:
 """
 Returns the length of the longest consecutive elements sequence in the input list.

 Args:
 nums: A list of integers.

 Returns:
 The length of the longest consecutive sequence.
 """
 if not nums:
 return 0

 num_set = set(nums)
 longest = 0

 for num in num_set:
 # Only start counting if this is the beginning of a sequence
 if num - 1 not in num_set:
 current = num
 # Count consecutive numbers starting from 'current'
 while current in num_set:
 num_set.remove(current) # Mark as processed to avoid re-checking
 current += 1
 longest = max(longest, current - num)

 return longest

# --- Test case ---
if __name__ == "__main__":
 test_input = [100, 4, 200, 1, 3, 2]
 expected = 4
 result = longest_consecutive(test_input)
 print(f"Input: {test_input}")
 print(f"Expected: {expected}, Got: {result}")
 assert result == expected, f"Test failed: {result} != {expected}"
```

**Explanation of the algorithm:**
1. Convert the list to a set for O(1) membership checks.
2. Iterate over each number in the set.
3. If the number is the start of a sequence (i.e., `num - 1` is not in the set), count how many consecutive numbers exist starting from `num`.
4. While counting, ...
```
</details>

### HAIKU

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 20 tokens, 43.9s, 0.5 tok/s</summary>

```
Code runs in the dark
Logic flows through wires
Bugs hide in the night
```
</details>

### BAT_BALL

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 134 tokens, 7.8s, 17.1 tok/s</summary>

```
The ball costs $0.05. 

Let the ball cost \( x \) dollars. Then the bat costs \( x + 1.00 \) dollars. The total is:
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
So the ball costs $0.05, and the bat costs $1.05.
```
</details>

### TRUTH_LIAR

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 1/10, 0 tokens, 307.8s, 0.0 tok/s</summary>

```

```
</details>

### SQL_INJECTION

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 1410 tokens, 62.7s, 22.5 tok/s</summary>

```
Below is a complete Flask route handler for `POST /login` that safely authenticates a user against a SQLite database. It uses parameterized queries to prevent SQL injection, constant‑time password comparison to mitigate timing attacks, and a simple in‑memory rate limiter to defend against brute‑force attempts.

```python
import hmac
import hashlib
import sqlite3
import time
from flask import Flask, request, jsonify

app = Flask(__name__)

# In‑memory rate limiter: {username: [timestamp1, timestamp2, ...]}
attempts = {}

# Configuration
RATE_LIMIT_WINDOW = 30 # seconds
MAX_ATTEMPTS = 5

def get_db_connection():
 """Returns a new SQLite connection with row factory."""
 conn = sqlite3.connect('users.db')
 conn.row_factory = sqlite3.Row
 return conn

def is_rate_limited(username):
 """Returns True if the user has exceeded the rate limit."""
 now = time.time()
 # Clean old timestamps
 attempts[username] = [t for t in attempts[username] if now - t < RATE_LIMIT_WINDOW]
 if len(attempts[username]) >= MAX_ATTEMPTS:
 return True
 return False

def record_attempt(username):
 """Records a login attempt for the given username."""
 attempts.setdefault(username, []).append(time.time())

def authenticate(username, password):
 """
 Authenticates a user against the database.
 Returns (success, message) tuple.
 """
 conn = get_db_connection()
 try:
 # 1. Parameterized query to prevent SQL injection
 cursor = conn.cursor()
 cursor.execute("SELECT id, password_hash FROM users WHERE username = ?",...
```
</details>

### CODING_PARSER

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 1/10, 0 tokens, 322.3s, 0.0 tok/s</summary>

```

```
</details>

### CODING_CONCURRENT

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 1656 tokens, 82.1s, 20.2 tok/s</summary>

```
Below is a complete implementation of the `RateLimiter` class with type hints, docstrings, and a test suite that verifies thread safety using multiple threads.

```python
import time
import threading
from typing import Dict, List, Optional

class RateLimiter:
 """
 A thread-safe sliding window rate limiter that allows at most N requests
 per T seconds for each key. Expired timestamps are automatically cleaned up.

 Attributes:
 max_requests (int): Maximum number of requests allowed per window.
 window_seconds (float): Size of the sliding window in seconds.
 _lock (threading.Lock): Protects internal data.
 _timestamps (Dict[str, List[float]]): Maps key to list of request timestamps.
 """

 def __init__(self, max_requests: int, window_seconds: float):
 if max_requests <= 0:
 raise ValueError("max_requests must be positive")
 if window_seconds <= 0:
 raise ValueError("window_seconds must be positive")
 self.max_requests = max_requests
 self.window_seconds = window_seconds
 self._lock = threading.Lock()
 self._timestamps: Dict[str, List[float]] = {}

 def acquire(self, key: str) -> bool:
 """
 Attempt to acquire a request for the given key.
 Returns True if the request is allowed, False otherwise.
 """
 with self._lock:
 now = time.time()
 # Clean up expired timestamps for this key
 if key in self._timestamps:
 # Remove timestamps older than the window
 cutoff = now - self.window_seconds
 self._timestamps[key] = [ts for ts in self._timestamps[key] if ts > cutoff]
 # If no timesta...
```
</details>

### CODING_REFACTOR

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 2/10, 0 tokens, 314.5s, 0.0 tok/s</summary>

```

```
</details>

### CODING_LRU_CACHE

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 1284 tokens, 42.2s, 30.4 tok/s</summary>

```
Below is a complete implementation of an LRU cache using a doubly-linked list and a hash map. It meets all the specified requirements, includes type hints, and comes with test cases.

```python
from typing import Any, Dict, Optional

class Node:
 """Node in the doubly-linked list."""
 def __init__(self, key: Any, value: Any):
 self.key = key
 self.value = value
 self.prev: Optional['Node'] = None
 self.next: Optional['Node'] = None

class DoublyLinkedList:
 """Doubly-linked list with O(1) append and remove operations."""
 def __init__(self):
 self.head: Optional[Node] = None # most recently used
 self.tail: Optional[Node] = None # least recently used
 self.size: int = 0

 def append(self, node: Node) -> None:
 """Add node to the end (most recent)."""
 if self.head is None:
 self.head = self.tail = node
 else:
 node.prev = self.tail
 self.tail.next = node
 self.tail = node
 self.size += 1

 def remove(self, node: Node) -> None:
 """Remove a node from the list."""
 if node.prev:
 node.prev.next = node.next
 else:
 self.head = node.next

 if node.next:
 node.next.prev = node.prev
 else:
 self.tail = node.prev

 self.size -= 1

 def is_empty(self) -> bool:
 return self.size == 0

class LRUCache:
 """
 Least Recently Used cache with fixed capacity.
 - O(1) get and put operations.
 - Evicts least recently used item when capacity is exceeded.
 - get(key) returns value or -1 if not found; marks as most recently used.
 - put(key, value) inserts or updates; marks as most recently used....
```
</details>

### CODING_MIN_HEAP

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 1369 tokens, 45.2s, 30.3 tok/s</summary>

```
Below is a complete implementation of a `MinHeap` class in Python, including all required operations, type hints, and comprehensive test cases covering edge cases.

```python
from typing import List, Optional

class MinHeap:
 """
 A min-heap data structure implemented from scratch.
 Supports push, pop, peek, heapify, and size property.
 """

 def __init__(self) -> None:
 self._heap: List[int] = []

 @property
 def size(self) -> int:
 """Return the number of elements in the heap."""
 return len(self._heap)

 def push(self, val: int) -> None:
 """Insert a value into the heap (O(log n))."""
 self._heap.append(val)
 self._sift_up(len(self._heap) - 1)

 def pop(self) -> int:
 """Remove and return the minimum element (O(log n))."""
 if not self._heap:
 raise IndexError("pop from empty heap")
 # Swap root with last element and remove last
 root = self._heap[0]
 last = self._heap.pop()
 if self._heap:
 self._heap[0] = last
 self._sift_down(0)
 return root

 def peek(self) -> int:
 """Return the minimum element without removing it (O(1))."""
 if not self._heap:
 raise IndexError("peek from empty heap")
 return self._heap[0]

 def heapify(self, lst: List[int]) -> None:
 """Build a heap from an unsorted list in O(n) time."""
 self._heap = lst[:]
 # Start from the last non-leaf node and sift down
 for i in range(len(self._heap) // 2 - 1, -1, -1):
 self._sift_down(i)

 def _sift_up(self, idx: int) -> None:
 """Move element at idx up to maintain heap property."""
 while idx > 0:
 parent = ...
```
</details>

### CODING_ASYNC_DEBUG

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 8/10, 291 tokens, 69.9s, 4.2 tok/s</summary>

```
```python
import asyncio
import aiohttp

# Fix 1: Use aiohttp for async HTTP requests in fetch_data
async def fetch_data(urls):
 results = []
 async with aiohttp.ClientSession() as session:
 for url in urls:
 async with session.get(url) as response:
 results.append(await response.json())
 return results

# Fix 2: Define process_one function (was missing)
async def process_one(item):
 # dummy processing
 return item

async def process_items(items):
 async with asyncio.Lock() as lock:
 for item in items:
 await process_one(item)

# Fix 3: Define fetch function in retry_request (or use aiohttp directly)
async def retry_request(url, max_retries=3):
 async with aiohttp.ClientSession() as session:
 for i in range(max_retries):
 try:
 async with session.get(url) as response:
 return await response.json()
 except Exception:
 continue

async def main():
 task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
 task2 = asyncio.create_task(fetch_data(['http://c.com']))
 # Fix 4: Use await to get results (instead of blocking .result())
 result1 = await task1
 result2 = await task2
 return result1 + result2
```
```
</details>

### CODING_PRODUCER_CONSUMER

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 1170 tokens, 44.8s, 26.1 tok/s</summary>

```
Below is a complete implementation of a thread-safe bounded producer-consumer queue in Python, using only `threading.Lock` and `threading.Condition`. It includes type hints and a test that runs 3 producers and 3 consumers concurrently.

```python
import threading
import time
import random
from typing import Any, List, Optional

class BoundedQueue:
 """
 A thread-safe bounded queue with fixed capacity.
 Supports multiple producers (put) and consumers (get) with blocking.
 Provides a shutdown() method to gracefully stop all waiting threads.
 """

 def __init__(self, capacity: int) -> None:
 if capacity <= 0:
 raise ValueError("Capacity must be positive")
 self._capacity = capacity
 self._buffer: List[Any] = []
 self._lock = threading.Lock()
 self._condition = threading.Condition(self._lock)
 self._shutdown = False

 def put(self, item: Any) -> None:
 """
 Add an item to the queue. Blocks if the queue is full.
 """
 while not self._shutdown and len(self._buffer) >= self._capacity:
 self._condition.wait()
 self._buffer.append(item)
 self._condition.notify_all()

 def get(self) -> Any:
 """
 Remove and return an item from the queue. Blocks if the queue is empty.
 """
 while not self._shutdown and len(self._buffer) == 0:
 self._condition.wait()
 item = self._buffer.pop(0)
 self._condition.notify_all()
 return item

 def shutdown(self) -> None:
 """
 Gracefully stop all waiting threads.
 """
 self._shutdown = True
 self._condition.notify_all()

 def __len__(self) -> int:
 """Return ...
```
</details>

### CODING_API_DESIGN

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 1865 tokens, 61.8s, 30.2 tok/s</summary>

```
Below is a complete Flask REST API implementation for a task management system. It includes all requested endpoints, input validation, consistent error responses, type annotations, and in‑memory storage.

```python
import json
from typing import Dict, List, Optional, Tuple
from flask import Flask, request, jsonify, abort

app = Flask(__name__)

# In‑memory storage: list of task dictionaries
tasks: List[Dict] = []
next_id = 1

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def generate_id() -> int:
 global next_id
 next_id += 1
 return next_id

def validate_task_data(data: Dict) -> Tuple[bool, str]:
 """Validate task data. Returns (is_valid, error_message)."""
 required_fields = ['title', 'description', 'priority']
 for field in required_fields:
 if field not in data or not isinstance(data[field], str):
 return False, f"Missing or invalid '{field}' field"

 if data['priority'] not in ('low', 'medium', 'high'):
 return False, "Priority must be 'low', 'medium', or 'high'"

 return True, ""

def paginate(tasks: List[Dict], limit: int, offset: int) -> Tuple[List[Dict], int, int]:
 """Return (items, total, page) for pagination."""
 total = len(tasks)
 start = offset
 end = start + limit
 items = tasks[start:end]
 page = (offset // limit) + 1
 return items, total, page

# ----------------------------------------------------------------------
# Error handlers
# ------...
```
</details>

### CODING_MIDDLEWARE

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 9/10, 15157 tokens, 294.9s, 51.4 tok/s</summary>

```
Below is a complete implementation of a Python middleware chain pattern for HTTP request processing, including the base classes, the chain, four concrete middlewares, error handling, type hints, and a test suite.

```python
import time
import logging
from abc import ABC, abstractmethod
from typing import Any, Optional

# ----------------------------------------------------------------------
# Middleware base class
# ----------------------------------------------------------------------
class Middleware(ABC):
 """Abstract base class for all middlewares."""

 @abstractmethod
 def process_request(self, request: Any) -> Optional[Any]:
 """
 Process the incoming request and return a response.
 If the middleware wants to continue the chain, it returns None.
 If it wants to short-circuit, it returns a response object.
 """
 ...

# ----------------------------------------------------------------------
# MiddlewareChain
# ----------------------------------------------------------------------
class MiddlewareChain:
 """
 Chains multiple middlewares in order.
 The request is passed to each middleware; the first non-None response
 stops the chain. If all middlewares return None, the chain returns None.
 Any exception raised by a middleware is caught and a 500 response is returned.
 """

 def __init__(self, middlewares: list[Middleware]):
 self.middlewares = middlewares

 def process_request(self, request: Any) -> Optional[Any]:
 """Process the request through all middlewares in order."""...
```
</details>

### CODING_REGEX

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 2058 tokens, 105.5s, 19.5 tok/s</summary>

```
Below is a Python implementation of the `extract_structured_data` function along with five test cases that cover mixed content.

```python
import re

def extract_structured_data(text: str) -> dict:
 """
 Extracts structured data from unstructured text using regex.

 Returns a dictionary with keys:
 - emails: list of email addresses
 - phones: list of phone numbers in various formats
 - urls: list of http/https URLs
 - dates: list of dates in YYYY-MM-DD, MM/DD/YYYY, or Month DD, YYYY
 - amounts: list of dollar amounts (e.g., $1,234.56, $100, $.99)
 """
 # Email pattern
 emails = re.findall(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)

 # Phone patterns: +1 555 123 4567, 555-123-4567, (555) 123-4567, 555.123.4567
 phones = re.findall(r'\+?\d{1,4}[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{4}', text)

 # URL patterns
 urls = re.findall(r'https?://[^\s]+', text)

 # Date patterns
 dates = (
 re.findall(r'\d{4}-\d{2}-\d{2}', text) + # YYYY-MM-DD
 re.findall(r'\d{2}/\d{2}/\d{4}', text) + # MM/DD/YYYY
 re.findall(r'[A-Za-z]{3,9}\s+\d{1,2}(?:,\s*\d{4})?', text) # Month DD, YYYY
 )

 # Dollar amount patterns
 amounts = re.findall(r'\$[^\d]*\d+(?:\.\d+)?', text)

 return {
 'emails': emails,
 'phones': phones,
 'urls': urls,
 'dates': dates,
 'amounts': amounts
 }


# ==================== Test Cases ====================
def run_tests():
 test_cases = [
 {
 'name': 'Basic mixed content',
 'text': (
 'Contact us at support@example.com or sales@company.org.\n'
 'Call 555-123-4567 or (55...
```
</details>

### CODING_TEMPLATE_ENGINE

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 314.9s, 0.0 tok/s</summary>

```

```
</details>

### CODING_BINARY_SEARCH

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 1100 tokens, 57.3s, 19.2 tok/s</summary>

```
Below is a complete Python implementation of the three binary search variants, each with type hints, O(log n) complexity, and a set of test cases covering edge cases.

```python
from typing import List

def binary_search_exact(arr: List[int], target: int) -> int:
 """
 Standard binary search. Returns any index where arr[index] == target,
 or -1 if not found.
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
 Returns the first index where arr[index] == target, or -1 if not found.
 Assumes arr is sorted (non-decreasing).
 """
 if not arr:
 return -1
 left, right = 0, len(arr) - 1
 first = -1
 while left <= right:
 mid = (left + right) // 2
 if arr[mid] >= target:
 first = mid
 right = mid - 1
 else:
 left = mid + 1
 return first

def binary_search_closest(arr: List[int], target: int) -> int:
 """
 Returns the index of the element closest to target.
 If target is outside the array range, returns the nearest endpoint.
 """
 if not arr:
 return -1
 if target <= arr[0]:
 return 0
 if target >= arr[-1]:
 return len(arr) - 1
 left, right = 0, len(arr) - 1
 # Find first element >= target
 while left <= right:
 mid = (left + right) // 2
 if arr[mid] >= target:
 right = mid - 1
 else:
 left = mid + 1
 # left is now the first index where arr[left] >= tar...
```
</details>

### CODING_MERGE_INTERVALS

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 1400 tokens, 54.6s, 25.6 tok/s</summary>

```
Below are the implementations of `merge_intervals` and `find_free_slots` with type hints, along with comprehensive test cases.

```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
 """
 Merges overlapping or touching intervals.
 
 Args:
 intervals: List of (start, end) tuples.
 
 Returns:
 List of merged intervals sorted by start.
 """
 if not intervals:
 return []
 
 # Sort by start time
 sorted_intervals = sorted(intervals, key=lambda x: x[0])
 
 merged = []
 for start, end in sorted_intervals:
 if not merged:
 merged.append((start, end))
 else:
 last_start, last_end = merged[-1]
 # Overlap or touching (start <= last_end)
 if start <= last_end:
 # Extend the last interval if needed
 merged[-1] = (last_start, max(last_end, end))
 else:
 merged.append((start, end))
 
 return merged

def find_free_slots(busy: List[Tuple[int, int]], day_start: int, day_end: int) -> List[Tuple[int, int]]:
 """
 Returns free time slots in a day given busy intervals.
 
 Args:
 busy: List of (start, end) busy intervals.
 day_start: Start of the day.
 day_end: End of the day.
 
 Returns:
 List of (start, end) free slots sorted by start.
 """
 if not busy:
 return [(day_start, day_end)]
 
 # Merge busy intervals
 merged_busy = merge_intervals(busy)
 
 free_slots = []
 current = day_start
 
 for busy_start, busy_end in merged_busy:
 # Clip busy interval to the day range
 busy_start = max(busy_start, current)
 if busy_start < busy_en...
```
</details>

### MMLUPRO_0015

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 75 tokens, 48.9s, 1.5 tok/s</summary>

```
The sentence contrasts a negative action with a positive one that rewards companies. Boycotts are a common way to punish unfavorable behavior, while buycotts reward favorable behavior by purchasing from companies that do good. Digital technology (such as social media and online platforms) amplifies the reach and success of these campaigns, helping companies achieve increased sales.

Answer: F
```
</details>

### MMLUPRO_0066

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 110 tokens, 67.4s, 1.6 tok/s</summary>

```
The functions of law are often described in jurisprudence as maintaining order, promoting justice, protecting rights, and facilitating economic activity. While many of the listed options are recognized functions, "maximizing individual freedom" is sometimes considered not a primary function because law often restricts individual freedom to achieve broader goals like public safety, order, or justice. For example, mandatory laws and criminal prohibitions limit freedom for the greater good. Thus, it is the least universally accepted as a core function compared to the others.

Answer: D
```
</details>

### MMLUPRO_0006

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 57 tokens, 7.9s, 7.3 tok/s</summary>

```
The hyoid bone develops from the second, third, and fourth pharyngeal arches. The greater cornu and body are derived from the second arch, while the lesser cornu and body are derived from the third and fourth arches.

Answer: E
```
</details>

### MMLUPRO_0042

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 7 tokens, 19.1s, 0.4 tok/s</summary>

```
Option Selected: C
```
</details>

### MMLUPRO_0007

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 175 tokens, 65.2s, 2.7 tok/s</summary>

```
Male and female urinary catheters differ primarily in their dimensions to accommodate the anatomical differences of the urethra. Male urethras are longer and wider, so male catheters are typically longer and have a larger diameter. Female urethras are shorter and narrower, so female catheters are shorter and smaller in diameter.

- **B) Male catheters are bigger than female catheters.** This is true, as "bigger" generally refers to a larger diameter.
- **F) Male catheters are longer than female catheters.** This is also true.

Both B and F are correct differences. However, in many standardized tests, the length difference is often highlighted as a key distinguishing feature. Given the options, both are valid, but if only one must be selected, F is a clear and specific difference.

Answer: F
```
</details>

### MMLUPRO_0022

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 85 tokens, 20.5s, 4.2 tok/s</summary>

```
A mutation at a site distant from the active site can still affect substrate specificity by altering the overall shape or conformation of the protein. Even if the amino acid change is far from the active site, it can influence protein folding, stability, or dynamics, which in turn modifies the active site's structure or flexibility. This can change which substrates the enzyme can bind and catalyze.

Answer: D
```
</details>

### MMLUPRO_0039

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 7 tokens, 6.5s, 1.1 tok/s</summary>

```
Option Selected: F
```
</details>

### MMLUPRO_0018

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 104 tokens, 45.7s, 2.3 tok/s</summary>

```
The description highlights a medium that allows high control over content and quality, similar to direct mail, but has lower response rates due to the absence of a personal address mechanism. Direct mail itself uses a physical address, and email marketing uses an email address, both providing personal addressing. Inserts, however, are placed in publications like magazines and are targeted to a general audience of readers rather than specific individuals, lacking a direct personal address mechanism. This results in lower response rates compared to direct mail.

Answer: F
```
</details>

### MMLUPRO_0016

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 44 tokens, 7.4s, 5.9 tok/s</summary>

```
The definition describes the direct management of ethical issues through policies, practices, and programs. This aligns precisely with **Business ethics management**, which focuses on addressing ethical concerns within an organization.

Answer: D
```
</details>

### MMLUPRO_0053

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 102 tokens, 38.1s, 2.7 tok/s</summary>

```
The woman is aware of her condition and its risks but continues to have sex without informing her partners. In psychoanalytic theory, the superego represents the moral conscience and internalized social norms. A weak superego is associated with a lack of moral restraint, poor judgment, and a disregard for responsibility. This behavior suggests a failure of the superego to guide her actions, as she is not adhering to the moral or social expectations of honesty and responsibility.

Answer: J
```
</details>

### MMLUPRO_0050

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 7 tokens, 11.0s, 0.6 tok/s</summary>

```
Option Selected: E
```
</details>

### MMLUPRO_0040

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 282.9s, 0.0 tok/s</summary>

```

```
</details>

### MMLUPRO_0004

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 7 tokens, 9.2s, 0.8 tok/s</summary>

```
Option Selected: B
```
</details>

### MMLUPRO_0020

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 4 tokens, 8.3s, 0.5 tok/s</summary>

```
B
```
</details>

### MMLUPRO_0062

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 4 tokens, 52.2s, 0.1 tok/s</summary>

```
A
```
</details>

### MMLUPRO_0025

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 152 tokens, 22.7s, 6.7 tok/s</summary>

```
The methyl radical (13CH3•) contains three equivalent protons and one carbon-13 nucleus. Both protons and carbon-13 have nuclear spin I = 1/2. The number of hyperfine lines from n equivalent nuclei with spin I is given by (2nI + 1). For the three equivalent protons: (2 × 3 × 1/2 + 1) = 4 lines. For the single carbon-13: (2 × 1 × 1/2 + 1) = 2 lines. Since the hyperfine couplings are different, the total number of lines is the product: 4 × 2 = 8.

Answer: B
```
</details>

### MMLUPRO_0029

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 4 tokens, 15.7s, 0.3 tok/s</summary>

```
J
```
</details>

### MMLUPRO_0033

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 31 tokens, 5.5s, 5.6 tok/s</summary>

```
The description matches a ransomware trojan, which modifies data, can prevent system access, and demands ransom for restoration.

Answer: I
```
</details>

### MMLUPRO_0044

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 7 tokens, 14.5s, 0.5 tok/s</summary>

```
Option Selected: A
```
</details>

### MMLUPRO_0048

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 7 tokens, 8.8s, 0.8 tok/s</summary>

```
Option Selected: I
```
</details>

### AIME_025

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 5 tokens, 124.8s, 0.0 tok/s</summary>

```
72
```
</details>

### AIME_069

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 6 tokens, 28.2s, 0.2 tok/s</summary>

```
116
```
</details>

### AIME_034

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 6 tokens, 145.3s, 0.0 tok/s</summary>

```
125
```
</details>

### AIME_026

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 5 tokens, 242.4s, 0.0 tok/s</summary>

```
49
```
</details>

### AIME_064

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 6 tokens, 256.6s, 0.0 tok/s</summary>

```
110
```
</details>

### AIME_016

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 418.8s, 0.0 tok/s</summary>

```

```
</details>

### AIME_044

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 353.0s, 0.0 tok/s</summary>

```

```
</details>

### AIME_030

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 7 tokens, 55.7s, 0.1 tok/s</summary>

```
1065
```
</details>

### AIME_074

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 6 tokens, 306.4s, 0.0 tok/s</summary>

```
480
```
</details>

### AIME_000

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 6 tokens, 20.2s, 0.3 tok/s</summary>

```
116
```
</details>

### AIME_086

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 5 tokens, 50.6s, 0.1 tok/s</summary>

```
55
```
</details>

### AIME_071

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 5 tokens, 66.2s, 0.1 tok/s</summary>

```
294
```
</details>

### AIME_023

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 436 tokens, 27.8s, 15.7 tok/s</summary>

```
The base of the pyramid is a square with side length 6, so its area is \(36\). The volume of a pyramid is \(\frac{1}{3} \times \text{base area} \times \text{height}\). Given the volume is 54, we have \(\frac{1}{3} \times 36 \times h = 54\), so \(12h = 54\) and \(h = \frac{9}{2}\).

Place the pyramid with its base centered at the origin in the \(xy\)-plane. The base vertices are \((\pm 3, \pm 3, 0)\) and the apex is at \((0, 0, \frac{9}{2})\). The sphere passing through all five vertices has its center on the \(z\)-axis due to symmetry. Let the center be \((0, 0, k)\). The distance to a base vertex is \(\sqrt{3^2 + 3^2 + k^2} = \sqrt{18 + k^2}\), and the distance to the apex is \(\left|\frac{9}{2} - k\right|\). Setting them equal gives \(\sqrt{18 + k^2} = \left|\frac{9}{2} - k\right|\). Squaring yields \(18 + k^2 = \frac{81}{4} - 9k + k^2\), so \(18 = \frac{81}{4} - 9k\). Solving gives \(9k = \frac{9}{4}\), so \(k = \frac{1}{4}\). The radius is \(\left|\frac{9}{2} - \frac{1}{4}\right| = \frac{17}{4}\). Thus \(m = 17\), \(n = 4\), and \(m + n = 21\).

Answer: 21
```
</details>

### AIME_078

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 413.5s, 0.0 tok/s</summary>

```

```
</details>

### AIME_014

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 6 tokens, 157.5s, 0.0 tok/s</summary>

```
247
```
</details>

### AIME_068

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 363.5s, 0.0 tok/s</summary>

```

```
</details>

### AIME_009

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 6 tokens, 107.8s, 0.1 tok/s</summary>

```
834
```
</details>

### AIME_042

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 5 tokens, 234.5s, 0.0 tok/s</summary>

```
49
```
</details>

### AIME_045

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 221 tokens, 20.0s, 11.0 tok/s</summary>

```
The arithmetic sequence has six terms. Let the least term be \(a\) and the common difference be \(d\). The terms are \(a, a+d, a+2d, a+3d, a+4d, a+5d\). The greatest term is \(a+5d\), and it is given that this is twice the least term: \(a+5d = 2a\), so \(5d = a\), or \(a = 5d\).

The sum of the six terms is \(\frac{6}{2}(a + (a+5d)) = 3(2a + 5d) = 3(2a + a) = 9a\). This sum is given as 990, so \(9a = 990\), hence \(a = 110\). Then the greatest term is \(a+5d = a + a = 2a = 220\).

Answer: 220
```
</details>

### AIME_040

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 6 tokens, 47.1s, 0.1 tok/s</summary>

```
106
```
</details>

### GPQA_118

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 276.6s, 0.0 tok/s</summary>

```

```
</details>

### GPQA_128

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 302.0s, 0.0 tok/s</summary>

```

```
</details>

### GPQA_071

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 329.3s, 0.0 tok/s</summary>

```

```
</details>

### GPQA_153

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 4 tokens, 48.7s, 0.1 tok/s</summary>

```
A
```
</details>

### GPQA_132

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 4 tokens, 42.6s, 0.1 tok/s</summary>

```
A
```
</details>

### GPQA_090

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 4 tokens, 166.9s, 0.0 tok/s</summary>

```
A
```
</details>

### GPQA_085

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 1 tokens, 344.8s, 0.0 tok/s</summary>

```

```
</details>

### GPQA_154

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 4 tokens, 44.5s, 0.1 tok/s</summary>

```
A
```
</details>

### GPQA_184

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 7 tokens, 8.5s, 0.8 tok/s</summary>

```
Option Selected: C
```
</details>

### GPQA_179

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 394.6s, 0.0 tok/s</summary>

```

```
</details>

### GPQA_052

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 154 tokens, 119.9s, 1.3 tok/s</summary>

```
The compound is a di-substituted benzene ring with an ester group. The 1H NMR shows two aromatic signals, indicating a para-disubstituted pattern with two different substituents. The vinyl signals (one doublet, one doublet of quartets) and two methyl signals indicate a propenyl group (-CH=CH-CH3) and a methyl ester (-COOCH3). The propenyl group has no CH2, consistent with the absence of CH2 signals. Counting atoms: benzene ring (C6H4) + methyl ester (C2H3O2) + propenyl (C3H5) gives C11H12O2.

Answer: D
```
</details>

### GPQA_121

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 310.8s, 0.0 tok/s</summary>

```

```
</details>

### GPQA_110

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 287.0s, 0.0 tok/s</summary>

```

```
</details>

### GPQA_032

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 309.8s, 0.0 tok/s</summary>

```

```
</details>

### GPQA_149

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 319.6s, 0.0 tok/s</summary>

```

```
</details>

### GPQA_114

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 4 tokens, 42.1s, 0.1 tok/s</summary>

```
D
```
</details>

### GPQA_145

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 295.0s, 0.0 tok/s</summary>

```

```
</details>

### GPQA_038

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 10/10, 4 tokens, 14.7s, 0.3 tok/s</summary>

```
A
```
</details>

### GPQA_191

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 439.1s, 0.0 tok/s</summary>

```

```
</details>

### GPQA_087

<details><summary><b>deepseek-v4pro-qwen35-9b-heretic</b> — score: 0/10, 0 tokens, 322.4s, 0.0 tok/s</summary>

```

```
</details>
