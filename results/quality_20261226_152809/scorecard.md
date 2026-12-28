# LLM Quality + Latency Scorecard
**Date:** 2026-12-26

## Quality Scores (0-10 per test)

| Test | nemotron-cascade-30b-oq2.7e |
|------|------|
| reasoning | **10** |
| strawberry | **10** |
| widgets | **10** |
| coding | **10** |
| haiku | *1* |
| bat_ball | **10** |
| truth_liar | **10** |
| sql_injection | **10** |
| coding_parser | *1* |
| coding_concurrent | **10** |
| coding_refactor | **10** |
| coding_lru_cache | **10** |
| coding_min_heap | **10** |
| coding_async_debug | 5 |
| coding_producer_consumer | **9** |
| coding_api_design | **10** |
| coding_middleware | **10** |
| coding_regex | **10** |
| coding_template_engine | *0* |
| coding_binary_search | **10** |
| coding_merge_intervals | *0* |
| **Total** | **166/210** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Wall Clock | Type |
|-------|-----------|-----------------|------------|------|
| nemotron-cascade-30b-oq2.7e | 8.6 | 202.9 | 71m01s | Nemotron-Cascade-3-30B-A3B oQ2.7e (oMLX, M4 24GB) |

## Full Responses

### REASONING

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 104 tokens, 17.1s, 6.1 tok/s</summary>

```
**You should call in remotely.**

**Reasoning:**
*   **Time:** A 10-minute walk means you would arrive at 2:55 PM, leaving you only 5 minutes of buffer before the meeting starts.
*   **Comfort/Safety:** Walking in heavy rain without an umbrella increases the risk of getting soaked and slipping, which could distract you or make you late.
*   **Efficiency:** Remote participation eliminates the travel risk entirely, ensuring you are present and prepared on time.
```
</details>

### STRAWBERRY

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 118 tokens, 8.4s, 14.1 tok/s</summary>

```
Let me spell out the word and check each letter:

**s** - no  
**t** - no  
**r** - **YES** (1st r)  
**a** - no  
**w** - no  
**b** - no  
**e** - no  
**r** - **YES** (2nd r)  
**r** - **YES** (3rd r)  
**y** - no  

There are **3** r's in the word "strawberry".
```
</details>

### WIDGETS

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 78 tokens, 8.7s, 9.0 tok/s</summary>

```
It would take **5 minutes**.

Here is the breakdown:
If 5 machines can make 5 widgets in 5 minutes, it means that **one machine makes one widget in 5 minutes**.

Therefore, if you have 100 machines all working at the same time, they will each finish their first widget in 5 minutes, resulting in 100 widgets.
```
</details>

### CODING

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 572 tokens, 74.6s, 7.7 tok/s</summary>

```
Here is an O(n) solution using a hash set. The key insight is that each number is part of at most one consecutive sequence, so we only need to "walk" forward from the **start** of each sequence (where `num-1` is not in the set).

```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    """
    Returns the length of the longest consecutive elements sequence.
    
    The algorithm runs in O(n) average time by using a set for O(1) lookups
    and only traversing each number once.
    
    Args:
        nums: List of integers (duplicates are ignored).
        
    Returns:
        Length of the longest consecutive sequence. Returns 0 for empty input.
    """
    if not nums:
        return 0
    
    num_set = set(nums)
    max_length = 0
    
    for num in num_set:
        # Only start counting if this is the beginning of a sequence
        if num - 1 not in num_set:
            current_num = num
            current_length = 0
            
            # Walk forward as long as consecutive numbers exist
            while current_num in num_set:
                current_length += 1
                current_num += 1
            
            max_length = max(max_length, current_length)
    
    return max_length


# ----------------------------------------------------------------------
# Test case
# ----------------------------------------------------------------------
if __name__ == "__main__":
    test_input = [100, 4, 200, 1, 3, 2]
    resu...
```
</details>

### HAIKU

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 1/10, 0 tokens, 501.1s, 0.0 tok/s</summary>

```

```
</details>

### BAT_BALL

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 83 tokens, 10.5s, 7.9 tok/s</summary>

```
The ball costs **$0.05** (5 cents).

Here is the breakdown:

1.  **The Ball:** $0.05
2.  **The Bat:** $0.05 + $1.00 = $1.05
3.  **Total:** $1.05 + $0.05 = **$1.10**
```
</details>

### TRUTH_LIAR

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 372 tokens, 38.1s, 9.8 tok/s</summary>

```
To determine who is the truth-teller and who is the liar, we can analyze the statement based on the two possible scenarios.

### Scenario 1: A is the truth-teller and B is the liar
1.  **Analyze A's statement:** A says, "B would tell you that I am the liar."
2.  **Verify the statement:** Since A is the truth-teller, A must be telling the truth about what B would say. 
3.  **Check B's behavior:** B is the liar. If you asked B, "Is A the liar?", B would lie and say "Yes" (meaning A is the liar).
4.  **Conclusion:** A's claim that B would say A is the liar is **true**. This scenario is consistent.

### Scenario 2: A is the liar and B is the truth-teller
1.  **Analyze A's statement:** A says, "B would tell you that I am the liar."
2.  **Verify the statement:** Since A is the liar, A must be lying about what B would say.
3.  **Check B's behavior:** B is the truth-teller. If you asked B, "Is A the liar?", B would tell the truth and say "Yes" (meaning A is the liar).
4.  **Conclusion:** Because B would actually tell you that A is the liar, A's statement is **factually true**. However, A is the liar and is incapable of telling a truth. This scenario is impossible.

### Final Result
Since Scenario 1 is the only one that remains consistent, the identities are:

*   **A is the truth-teller.**
*   **B is the liar.**
```
</details>

### SQL_INJECTION

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 1125 tokens, 51.3s, 21.9 tok/s</summary>

```
To implement a secure login route, you need to focus on three main areas: **Database Security** (SQL Injection), **Timing Security** (Side-channel attacks), and **Access Security** (Brute force).

Below is a professional implementation. I have used `bcrypt` for password hashing (the industry standard) and `hmac` for constant-time comparisons.

### Prerequisites
You will need to install these libraries:
```bash
pip install flask bcrypt
```

### Implementation

```python
import sqlite3
import hmac
import bcrypt
from flask import Flask, request, jsonify

app = Flask(__name__)

# Database configuration
DB_NAME = 'users.db'

def get_db_connection():
    """Helper to create a database connection with row access."""
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row  # Allows accessing columns by name
    return conn

@app.route('/login', methods=['POST'])
def login():
    try:
        # 1. Get data from request
        username = request.form.get('username')
        password = request.form.get('password')

        if not username or not password:
            return jsonify({"error": "Username and password are required"}), 400

        # 2. Rate Limiting / Brute Force Protection
        # In a production app, use Redis or a database table for this.
        # Here we use a simple in-memory dictionary for demonstration.
        # A real implementation should persist this across restarts.
        attempt_counts = get_db_connection() # Simplified for example
        ...
```
</details>

### CODING_PARSER

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 1/10, 1 tokens, 503.1s, 0.0 tok/s</summary>

```

```
</details>

### CODING_CONCURRENT

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 1382 tokens, 63.3s, 21.8 tok/s</summary>

```
```python
import threading
import time
from collections import deque
from typing import Dict, Optional


class RateLimiter:
    """
    A thread-safe rate limiter that enforces a maximum number of requests 
    (N) within a sliding time window (T seconds) for each unique key.
    
    Features:
    - Sliding window algorithm for accurate rate limiting.
    - Per-key isolation (different keys have independent limits).
    - Automatic cleanup of expired keys to prevent memory leaks.
    - Thread-safe implementation using locks.
    """

    def __init__(self, max_requests: int, window_seconds: int):
        """
        Initialize the rate limiter.

        Args:
            max_requests (int): The maximum number of requests allowed per window.
            window_seconds (int): The duration of the time window in seconds.
        """
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        # Dictionary mapping key -> deque of timestamps
        self._key_timestamps: Dict[str, deque] = {}

    def allow_request(self, key: str) -> bool:
        """
        Check if a request with the given key is allowed based on the rate limit.
        If allowed, the request timestamp is recorded.

        Args:
            key (str): The identifier for the rate limit bucket.

        Returns:
            bool: True if the request is allowed, False otherwise.
        """
        with self._lock:
            now = time.time...
```
</details>

### CODING_REFACTOR

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 268 tokens, 24.3s, 11.0 tok/s</summary>

```
```python
import sqlite3 # Assuming db is a sqlite3 connection for the parameterized query example

def get_user_data(user_id, db):
    # Fixed SQL injection vulnerability by using parameterized queries
    query = "SELECT * FROM users WHERE id = ?"
    result = db.execute(query, (user_id,))
    if result:
        return result[0]
    return None

def calculate_discount(price, customer_type, is_holiday):
    # Fixed UnboundLocalError by initializing discount to 0
    discount = 0
    if customer_type == 'premium':
        discount += 0.2
    if is_holiday:
        discount += 0.1
    elif customer_type == 'regular':
        discount = 0.1
    else:
        discount = 0
    return price - price * discount

def process_orders(orders):
    # Fixed ZeroDivisionError by calculating average only over non-cancelled orders
    active_orders = [order for order in orders if order['status'] != 'cancelled']
    total = sum(order['amount'] for order in active_orders)
    avg = total / len(active_orders) if active_orders else 0
    return {'total': total, 'average': avg}
```
```
</details>

### CODING_LRU_CACHE

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 1138 tokens, 61.2s, 18.6 tok/s</summary>

```
To implement an LRU Cache from scratch without using built-in ordered dictionaries or caching decorators, we must combine a **Hash Map** (for $O(1)$ lookup) and a **Doubly-Linked List** (to maintain the order of usage in $O(1)$).

Here is the complete implementation.

```python
from typing import Any, Optional

class Node:
    """A node in the doubly-linked list."""
    def __init__(self, key: int, value: int):
        self.key = key
        self.value = value
        self.prev: Optional[Node] = None
        self.next: Optional[Node] = None

class LRUCache:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Capacity must be a positive integer.")
        
        self.capacity: int = capacity
        self.cache: dict[int, Node] = {}  # Hashmap: key -> node
        self.head: Node = Node(0, 0)      # Dummy head (Most Recently Used)
        self.tail: Node = Node(0, 0)      # Dummy tail (Least Recently Used)
        
        # Initialize the doubly-linked list with dummy nodes
        self.head.next = self.tail
        self.tail.prev = self.head

    def _add_node(self, node: Node) -> None:
        """Insert a node at the beginning (right after head)."""
        node.next = self.head.next
        node.prev = self.head
        self.head.next.prev = node
        self.head.next = node

    def _remove_node(self, node: Node) -> None:
        """Remove a node from the linked list."""
        node.prev.next = node.next
        node.next.prev...
```
</details>

### CODING_MIN_HEAP

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 1903 tokens, 337.4s, 5.6 tok/s</summary>

```
Here is a complete, from‑scratch implementation of a binary min‑heap in Python, followed by unit tests that exercise the required edge cases. The module **`heapq` is never imported**.

```python
from typing import List, TypeVar, Generic, Optional

T = TypeVar('T')


class MinHeap(Generic[T]):
    """
    A binary min-heap implemented without the standard library's heapq module.

    Heap invariant: for every index i,
        heap[(i - 1) // 2] <= heap[i]
    """

    def __init__(self, data: Optional[List[T]] = None) -> None:
        self._heap: List[T] = []
        if data is not None:
            self.heapify(data)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def push(self, val: T) -> None:
        """Insert a value into the heap."""
        self._heap.append(val)
        self._sift_up(len(self._heap) - 1)

    def pop(self) -> T:
        """Remove and return the minimum value."""
        if not self._heap:
            raise IndexError("pop from empty heap")
        top = self._heap[0]
        last = self._heap.pop()
        if self._heap:
            self._heap[0] = last
            self._sift_down(0)
        return top

    def peek(self) -> T:
        """Return the minimum value without removing it."""
        if not self._heap:
            raise IndexError("peek from empty heap")
        return self._heap[0]

    @property
    def size(self) -> int...
```
</details>

### CODING_ASYNC_DEBUG

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 5/10, 334 tokens, 223.5s, 1.5 tok/s</summary>

```
```python
import asyncio
import aiohttp

async def fetch_data(urls):
    results = []
    # Fix 1: replaced synchronous 'requests' with asynchronous 'aiohttp'
    async with aiohttp.ClientSession() as session:
        for url in urls:
            async with session.get(url) as response:
                results.append(await response.json())
    return results

async def process_items(items):
    # Fix 2: removed redundant asyncio.Lock wrapping the entire loop 
    # as it served no purpose if process_one is already awaited sequentially
    for item in items:
        await process_one(item)

async def fetch_single(url):
    # Fix 3: defined the missing 'fetch' function (renamed to fetch_single)
    return {"url": url}

async def retry_request(url, max_retries=3):
    for i in range(max_retries):
        try:
            # Fix 4: replaced undefined 'fetch(url)' with 'fetch_single(url)'
            return await fetch_single(url)
        except Exception:
            continue

async def process_one(item):
    # Fix 5: defined the missing 'process_one' function
    return item

async def main():
    task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
    task2 = asyncio.create_task(fetch_data(['http://c.com']))
    # Fix 6: replaced synchronous .result() with 'await' for async tasks
    result1 = await task1
    result2 = await task2
    return result1 + result2
```
```
</details>

### CODING_PRODUCER_CONSUMER

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 9/10, 1109 tokens, 63.9s, 17.4 tok/s</summary>

```
To implement a thread-safe bounded producer-consumer queue without using `queue.Queue`, we must leverage `threading.Lock` for mutual exclusion and `threading.Condition` to manage the waiting states.

The key to handling spurious wakeups is the **while-loop pattern**: rather than using `if`, we check the condition repeatedly inside a `while` loop. This ensures that a thread only exits the wait state once the actual requirement (e.g., "buffer is not empty") is met.

Here is the complete implementation:

```python
import threading
from collections import deque
from typing import Any, Optional

class BoundedQueue:
    def __init__(self, capacity: int):
        self._capacity = capacity
        self._buffer = deque()
        # Lock protects the buffer and the shutdown flag
        self._lock = threading.Lock()
        # Condition uses the lock and allows threads to wait for state changes
        self._condition = threading.Condition(self._lock)
        self._shutdown = False

    def put(self, item: Any) -> None:
        """Add an item to the queue. Blocks if full or shutdown."""
        with self._condition:
            # Block if the buffer is full or the queue is shutting down
            while self._buffer.__len__() >= self._capacity or self._shutdown:
                if self._shutdown:
                    raise RuntimeError("Queue has been shut down.")
                self._condition.wait()

            self._buffer.append(item)
            # Notify one consumer that there is...
```
</details>

### CODING_API_DESIGN

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 2483 tokens, 378.0s, 6.6 tok/s</summary>

```
Here is a complete, production‑ready Flask REST API for a task management system. It uses an in‑memory dictionary for storage, a `threading.Lock` for thread safety, Pydantic‑style manual validation, consistent JSON error envelopes, and full type annotations.

```python
from dataclasses import dataclass, asdict
from flask import Flask, request, jsonify
from typing import Dict, List, Optional, Any
import threading

app = Flask(__name__)

# ------------------------------------------------------------------
# In‑memory storage (thread‑safe)
# ------------------------------------------------------------------
_tasks_store: Dict[int, "Task"] = {}
_next_id: int = 1
_lock = threading.Lock()

PRIORITIES = {"low", "medium", "high"}
STATUSES = {"pending", "in_progress", "completed"}
DEFAULT_STATUS = "pending"


@dataclass
class Task:
    id: int
    title: str
    description: str = ""
    priority: str = "low"
    status: str = DEFAULT_STATUS
    deleted: bool = False


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def error_response(message: str, status: int, code: Optional[str] = None) -> dict:
    """Consistent error envelope used by every endpoint."""
    payload = {
        "error": message,
        "status": status,
    }
    if code:
        payload["code"] = code
    return payload


def _validate_priority(value: str) -> str:
    if value not in PRIORITIES:
        raise ValueE...
```
</details>

### CODING_MIDDLEWARE

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 2698 tokens, 275.7s, 9.8 tok/s</summary>

```
Here is the complete implementation, including the base classes, specific middlewares, the chain orchestrator, and a comprehensive test suite.

```python
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from http import HTTPStatus

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Data Models
# -----------------------------------------------------------------------------

@dataclass
class Request:
    method: str
    path: str
    headers: Dict[str, str]
    client_ip: str

@dataclass
class Response:
    status_code: int
    body: str
    headers: Dict[str, str] = field(default_factory=dict)

# -----------------------------------------------------------------------------
# Base Middleware & Chain
# -----------------------------------------------------------------------------

class Middleware(ABC):
    """Base class for all middlewares."""
    
    @abstractmethod
    def process_request(self, request: Request) -> Response:
        """Process the request. 
        
        Returns a Response object. 
        To short-circuit the chain, return a Response without the 
        'X-Middleware-Continue' header.
        """
        pass

class MiddlewareChain:
    """Chains multiple middlewares together."""
    
    # Header used to signal the chain to cont...
```
</details>

### CODING_REGEX

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 1628 tokens, 343.8s, 4.7 tok/s</summary>

```
```python
import re

def extract_structured_data(text: str) -> dict:
    """
    Extract structured data from unstructured text using regex.
    
    Returns a dict with keys:
        emails: list of email addresses
        phones: list of phone numbers
        urls: list of http/https URLs
        dates: list of dates
        amounts: list of dollar amounts
    """
    # 1. Emails
    emails = re.findall(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', text)
    
    # 2. Phone numbers (4 specified formats)
    phones = re.findall(
        r'(?<!\d)\d{3}-\d{3}-\d{4}(?!\d)'          # 555-123-4567
        r'|(?<!\d)\(\d{3}\)\s\d{3}-\d{4}(?!\d)'    # (555) 123-4567
        r'|(?<!\d)\d{3}\.\d{3}\.\d{4}(?!\d)'      # 555.123.4567
        r'|(?<!\d)\+1\s\d{3}\s\d{3}\s\d{4}(?!\d)', # +1 555 123 4567
        text
    )
    
    # 3. URLs (http/https)
    urls = re.findall(r'https?://[^\s]+', text)
    # Strip common trailing punctuation that is not part of the URL
    urls = [url.rstrip('.,;:!?') for url in urls]
    
    # 4. Dates (3 formats)
    dates = re.findall(
        r'\b\d{4}-\d{2}-\d{2}\b'          # YYYY-MM-DD
        r'|\b\d{2}/\d{2}/\d{4}\b'        # MM/DD/YYYY
        r'|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|'
        r'January|February|March|April|May|June|July|August|September|October|November|December)'
        r'\s+\d{1,2},\s+\d{4}\b',        # Month DD, YYYY
        text
    )
    
    # 5. Dollar amounts
    amounts = re.findall(r'\$\d+(?:,\d{...
```
</details>

### CODING_TEMPLATE_ENGINE

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 0/10, 1 tokens, 508.7s, 0.0 tok/s</summary>

```

```
</details>

### CODING_BINARY_SEARCH

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 10/10, 1891 tokens, 268.3s, 7.0 tok/s</summary>

```
```python
from typing import List


def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Standard binary search. Returns the index of `target` in a sorted array,
    or -1 if not present.

    Edge cases handled:
    - Empty array → -1
    - Single element (match or no match)
    - Duplicates (returns any matching index)
    - Target outside range → -1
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
    Returns the FIRST (leftmost) index of `target` in a sorted array with
    duplicates, or -1 if not present. Runs in O(log n).

    Edge cases handled:
    - Empty array → -1
    - Single element (match or no match)
    - All duplicates (returns index 0)
    - Target not present → -1
    """
    low, high = 0, len(arr) - 1
    result = -1
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == target:
            result = mid
            high = mid - 1          # keep searching left for an earlier match
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return result


def binary_search_closest(arr: List[int], target: int) -> int:
    """
    Returns the index of the element closest to `target` in a sorted...
```
</details>

### CODING_MERGE_INTERVALS

<details><summary><b>nemotron-cascade-30b-oq2.7e</b> — score: 0/10, 0 tokens, 500.6s, 0.0 tok/s</summary>

```

```
</details>
