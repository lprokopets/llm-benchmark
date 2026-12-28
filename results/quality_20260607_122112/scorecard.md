# LLM Quality + Latency Scorecard
**Date:** 2026-06-07

## Quality Scores (0-10 per test)

| Test | gemma-4-26b-a4b-it-qat-mlx |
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

| Model | Avg tok/s | Avg Latency (s) | Type |
|-------|-----------|-----------------|------|
| gemma-4-26b-a4b-it-qat-mlx | 34.4 | 29.5 | Gemma 4 26B A4B IT QAT (local, MLX 4-bit, MTP + TurboQuant) |

## Full Responses

### REASONING

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 131 tokens, 5.7s, 23.1 tok/s</summary>

```
You should **call in remotely**.

**Reasoning:**
1.  **Time Constraint:** You only have 15 minutes. A 10-minute walk plus the time to dry off and settle in means you will likely arrive late or arrive soaking wet.
2.  **Professionalism:** Arriving at a meeting drenched from the rain can be distracting to other participants and may make you feel uncomfortable/unprofessional for the duration of the meeting.
3.  **Efficiency:** Calling in immediately allows you to be present and prepared for the 3:00 PM start time without the stress of rushing through a storm.
```
</details>

### STRAWBERRY

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 151 tokens, 3.9s, 38.4 tok/s</summary>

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

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 107 tokens, 3.1s, 34.5 tok/s</summary>

```
It would take **5 minutes**.

Here is the breakdown:
1. If 5 machines make 5 widgets in 5 minutes, it means **each individual machine takes 5 minutes to make 1 widget**.
2. If you have 100 machines working simultaneously, each machine is still only making 1 widget every 5 minutes.
3. Therefore, after 5 minutes, all 100 machines will have finished their 1 widget each, resulting in 100 widgets.
```
</details>

### CODING

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 720 tokens, 19.2s, 37.5 tok/s</summary>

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

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 19 tokens, 1.0s, 19.5 tok/s</summary>

```
Logic flows in lines,
Errors hide in silent code,
Run it once again.
```
</details>

### BAT_BALL

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 199 tokens, 4.9s, 40.3 tok/s</summary>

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

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 424 tokens, 10.8s, 39.3 tok/s</summary>

```
To solve this puzzle, we need to test both possible scenarios: one where A is the truth-teller and one where A is the liar.

### Scenario 1: Assume A is the Truth-Teller
1. If **A is the truth-teller**, then everything A says must be true.
2. A says: *"B would tell you that I am the liar."*
3. Since A is telling the truth, it must be true that B would call A a liar.
4. In this scenario, B must be the **liar** (because there is only one of each).
5. If B is the liar, and A is actually the truth-teller, B would indeed lie and say, "A is the liar."
6. **Result:** This scenario is logically consistent.

### Scenario 2: Assume A is the Liar
1. If **A is the liar**, then everything A says must be a lie.
2. A says: *"B would tell you that I am the liar."*
3. Since A is lying, the **opposite** of what A said must be true. The opposite is: *"B would tell you that I am the truth-teller."*
4. In this scenario, B must be the **truth-teller** (because A is the liar).
5. If B is the truth-teller, and A is actually the liar, B would tell the truth and say, "A is the liar."
6. **Wait!** This creates a contradiction. We established that for A's statement to be a lie, B would have to say A is a truth-teller. But a truth-teller (B) would never say a liar (A) is a truth-teller.
7. **Result:** This scenario is logically impossible.

### Conclusion
Since Scenario 2 results in a contradiction, Scenario 1 must be the correct one.

* **A is the Truth-Teller**
* **B is the Liar**
```
</details>

### SQL_INJECTION

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 1567 tokens, 44.4s, 35.3 tok/s</summary>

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

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 1187 tokens, 34.0s, 34.9 tok/s</summary>

```
To implement a CSV parser from scratch, we need to treat the line as a sequence of characters and maintain a "state" (whether we are currently inside a quoted field or not).

Here is the implementation using a state-machine approach.

```python
from typing import List

def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    """
    Parses a single CSV line manually without using the csv module.
    Handles quoted fields, escaped quotes, and empty fields.
    """
    result = []
    current_field = []
    in_quotes = False
    i = 0
    
    # Remove trailing newline characters if present
    line = line.rstrip('\r\n')
    
    while i < len(line):
        char = line[i]

        if in_quotes:
            # Check for escaped quote: a double quote inside a quoted field
            if char == '"':
                # Look ahead to see if the next char is also a quote
                if i + 1 < len(line) and line[i + 1] == '"':
                    current_field.append('"')
                    i += 1  # Skip the second quote
                else:
                    # This is the closing quote
                    in_quotes = False
            else:
                current_field.append(char)
        else:
            if char == '"':
                in_quotes = True
            elif char == delimiter:
                # End of field reached
                result.append("".join(current_field))
                current_field = []
            else:
                current_fi...
```
</details>

### CODING_CONCURRENT

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 1597 tokens, 44.1s, 36.2 tok/s</summary>

```
To implement this, we will use a **Sliding Window Log** algorithm. This approach is more accurate than a "Fixed Window" because it prevents bursts of traffic at the boundary of time windows.

We will use `collections.deque` to store timestamps for each key and a `threading.Lock` to ensure atomicity during the "check-and-update" phase.

```python
import time
import threading
from collections import deque
from typing import Dict, Deque

class RateLimiter:
    """
    A thread-safe sliding window rate limiter that supports per-key limiting
    and automatic cleanup of expired entries.
    """

    def __init__(self, max_requests: int, window_seconds: float):
        """
        Args:
            max_requests: Maximum number of requests allowed within the window.
            window_seconds: The duration of the sliding window in seconds.
        """
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        
        # Maps key -> deque of timestamps of successful requests
        self._storage: Dict[str, Deque[float]] = {}
        # A single lock to protect the storage dictionary and deques
        self._lock = threading.Lock()

    def allow_request(self, key: str) -> bool:
        """
        Checks if a request for a specific key is allowed.
        
        Args:
            key: A unique identifier for the client/resource.
            
        Returns:
            True if the request is allowed, False otherwise.
        """
        now = tim...
```
</details>

### CODING_REFACTOR

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 384 tokens, 10.7s, 35.9 tok/s</summary>

```
```python
def get_user_data(user_id, db):
    # FIX: Use parameterized queries instead of f-strings to prevent SQL Injection
    query = "SELECT * FROM users WHERE id = ?"
    result = db.execute(query, (user_id,))
    if result:
        return result[0]
    return None

def calculate_discount(price, customer_type, is_holiday):
    # FIX: Initialize discount variable to avoid UnboundLocalError if customer_type is not 'premium' or 'regular'
    discount = 0
    if customer_type == 'premium':
        discount = 0.2
    
    # FIX: Use 'elif' for holiday check to prevent logic errors and ensure discount is calculated correctly
    if is_holiday:
        discount = discount + 0.1
    elif customer_type == 'regular':
        # FIX: Changed to 'elif' to prevent overwriting the holiday discount logic
        discount = 0.1
    else:
        # FIX: Removed redundant 'else' that was overwriting previous discount assignments
        pass
        
    return price - price * discount

def process_orders(orders):
    total = 0
    # FIX: Filter orders first to ensure the average is calculated based on valid orders, not total input length
    valid_orders = [order for order in orders if order['status'] != 'cancelled']
    
    for order in valid_orders:
        total += order['amount']
    
    # FIX: Added check for empty list to prevent ZeroDivisionError
    avg = total / len(valid_orders) if valid_orders else 0
    return {'total': total, 'average': avg}
```
```
</details>

### CODING_LRU_CACHE

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 1557 tokens, 42.8s, 36.4 tok/s</summary>

```
To achieve $O(1)$ time complexity for both `get` and `put` operations, we must combine two data structures:
1.  **A Hash Map (Dictionary):** Provides $O(1)$ access to any node given its key.
2.  **A Doubly Linked List:** Allows $O(1)$ removal and insertion of nodes at the head/tail, which is necessary to track the "recency" of items.

Here is the implementation:

```python
from typing import Any, Optional

class Node:
    """A node in the doubly linked list."""
    def __init__(self, key: Any, value: Any):
        self.key = key
        self.value = value
        self.prev: Optional['Node'] = None
        self.next: Optional['Node'] = None

class LRUCache:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Capacity must be greater than 0")
        
        self.capacity = capacity
        self.cache: dict[Any, Node] = {}
        
        # Dummy head and tail to avoid null checks during node manipulation
        self.head = Node(None, None)
        self.tail = Node(None, None)
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: Node) -> None:
        """Removes an existing node from the linked list."""
        prev_node = node.prev
        next_node = node.next
        if prev_node and next_node:
            prev_node.next = next_node
            next_node.prev = prev_node

    def _add_to_front(self, node: Node) -> None:
        """Adds a new node right after the dummy head (most recen...
```
</details>

### CODING_MIN_HEAP

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 1607 tokens, 49.1s, 32.7 tok/s</summary>

```
Here is the implementation of a `MinHeap` class in Python. It uses a zero-indexed list to represent the binary tree, where for any element at index `i`, its children are at `2i + 1` and `2i + 2`.

```python
from typing import List, Optional, Any

class MinHeap:
    def __init__(self, initial_list: Optional[List[Any]] = None) -> None:
        """
        Initializes the heap. If a list is provided, it uses heapify 
        to build the heap in O(n) time.
        """
        self._heap: List[Any] = []
        if initial_list is not None:
            self._heap = list(initial_list)
            self._heapify()

    @property
    def size(self) -> int:
        """Returns the number of elements in the heap."""
        return len(self._heap)

    def peek(self) -> Any:
        """Returns the minimum element without removing it."""
        if self.size == 0:
            raise IndexError("peek from empty heap")
        return self._heap[0]

    def push(self, val: Any) -> None:
        """Inserts a value into the heap. O(log n)"""
        self._heap.append(val)
        self._bubble_up(self.size - 1)

    def pop(self) -> Any:
        """Removes and returns the minimum element. O(log n)"""
        if self.size == 0:
            raise IndexError("pop from empty heap")
        
        # If only one element left
        if self.size == 1:
            return self._heap.pop()

        # Swap root with last element, pop last, then bubble down the new root
        min_val = self._heap[0]
   ...
```
</details>

### CODING_ASYNC_DEBUG

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 5/10, 455 tokens, 14.6s, 31.1 tok/s</summary>

```
```python
import asyncio
import aiohttp  # Fix: 'requests' is synchronous; 'aiohttp' is required for async HTTP requests

# Fix: Changed 'requests.get' to 'session.get' using aiohttp to prevent blocking the event loop
async def fetch_data(urls):
    results = []
    async with aiohttp.ClientSession() as session:
        for url in urls:
            async with session.get(url) as response:
                results.append(await response.json())
    return results

async def process_items(items):
    # Fix: Moved 'async with lock' outside the loop or removed it; 
    # locking inside the loop with 'async with' creates a new lock every time, making it useless.
    # If the goal is to serialize processing, the lock should be passed in or defined outside.
    lock = asyncio.Lock()
    for item in items:
        async with lock:
            await process_one(item)

async def retry_request(url, max_retries=3):
    # Fix: Added 'await' to the return statement and ensured the function name matches the intended logic
    for i in range(max_retries):
        try:
            return await fetch_data([url]) # Fix: Changed 'fetch' to 'fetch_data' to match defined function
        except Exception:
            if i == max_retries - 1:
                raise
            continue

async def main():
    task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
    task2 = asyncio.create_task(fetch_data(['http://c.com']))
    
    # Fix: Used 'await' instead of '.result()'. '.resul...
```
</details>

### CODING_PRODUCER_CONSUMER

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 1420 tokens, 38.9s, 36.5 tok/s</summary>

```
To implement a thread-safe bounded queue from scratch, we use a `threading.Lock` to protect the internal state and two `threading.Condition` objects: one to signal when the queue is no longer full (notifying producers) and one to signal when the queue is no longer empty (notifying consumers).

Here is the complete implementation:

```python
import threading
import time
import collections
from typing import TypeVar, Generic, Optional

T = TypeVar('T')

class ShutdownError(Exception):
    """Raised when an operation is attempted on a shut down queue."""
    pass

class BoundedQueue(Generic[T]):
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Capacity must be greater than 0")
        
        self._capacity = capacity
        self._queue = collections.deque()
        self._is_shutdown = False
        
        # Synchronization primitives
        self._lock = threading.Lock()
        # Condition to notify producers when space becomes available
        self._not_full = threading.Condition(self._lock)
        # Condition to notify consumers when items become available
        self._not_empty = threading.Condition(self._lock)

    def put(self, item: T) -> None:
        """Adds an item to the queue. Blocks if the queue is full."""
        with self._not_full:
            # Use a while loop to handle spurious wakeups
            while len(self._queue) >= self._capacity and not self._is_shutdown:
                self._not_full.wait()
    ...
```
</details>

### CODING_API_DESIGN

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 1858 tokens, 51.4s, 36.1 tok/s</summary>

```
This implementation uses **Flask** for the web framework and **Pydantic** for robust data validation. We use an in-memory dictionary to store tasks, simulating a database.

### Prerequisites
You will need to install the following:
```bash
pip install flask pydantic
```

### The Python Implementation (`app.py`)

```python
from flask import Flask, request, jsonify, Response
from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional, Dict
import uuid

app = Flask(__name__)

# --- Models & Validation ---

class TaskPriority(str):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class TaskBase(BaseModel):
    title: str = Field(..., min_length=1, max_length=100)
    description: str = Field(..., min_length=1, max_length=500)
    priority: str  # low, medium, high

    def validate_priority(self):
        if self.priority not in [TaskPriority.LOW, TaskPriority.MEDIUM, TaskPriority.HIGH]:
            raise ValueError("Priority must be low, medium, or high")

class TaskCreate(TaskBase):
    pass

class TaskUpdate(BaseModel):
    title: Optional[str] = Field(None, min_length=1, max_length=100)
    description: Optional[str] = Field(None, min_length=1, max_length=500)
    priority: Optional[str] = None
    status: Optional[str] = None

class Task(TaskBase):
    id: str
    status: str = "pending"  # pending, completed, deleted
    is_deleted: bool = False

# --- In-Memory Storage ---
tasks_db: Dict[str, Task] = {}

# --- Helper Functions ---

def e...
```
</details>

### CODING_MIDDLEWARE

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 1837 tokens, 51.0s, 36.0 tok/s</summary>

```
This implementation uses a functional approach to the "Chain of Responsibility" pattern, where each middleware receives the request and a `next_call` function (the rest of the chain), allowing for both pre-processing and post-processing (like measuring duration).

```python
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Any

# --- Core Models ---

@dataclass
class Request:
    method: str
    path: str
    headers: Dict[str, str]
    ip: str
    body: Any = None

@dataclass
class Response:
    status_code: int
    body: str
    headers: Dict[str, str] = field(default_factory=dict)

# Type alias for the next function in the chain
NextMiddleware = Callable[[Request], Response]

# --- Base Classes ---

class Middleware(ABC):
    @abstractmethod
    def __call__(self, request: Request, next_call: NextMiddleware) -> Response:
        """
        Each middleware implements this. 
        It can return a response directly (short-circuit) 
        or call next_call(request) to continue the chain.
        """
        pass

class MiddlewareChain:
    def __init__(self, middlewares: List[Middleware]):
        self.middlewares = middlewares

    def execute(self, request: Request) -> Response:
        # The final handler in the chain (the actual application logic)
        def core_handler(req: Request) -> Response:
            return Response(200, "OK")

        # Wrap the core han...
```
</details>

### CODING_REGEX

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 1352 tokens, 39.2s, 34.4 tok/s</summary>

```
Here is the Python implementation using the `re` module. 

To ensure accuracy, I have used specific regex patterns for each requirement, including handling word boundaries (`\b`) to prevent partial matches (like matching a number inside a larger string of digits).

```python
import re

def extract_structured_data(text: str) -> dict:
    """
    Extracts emails, phone numbers, URLs, dates, and dollar amounts from text.
    """
    
    # 1. Email regex: Standard user@domain.tld pattern
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    
    # 2. Phone regex: Handles 555-123-4567, (555) 123-4567, 555.123.4567, +1 555 123 4567
    # This pattern looks for optional +1, optional parentheses, and separators (-, ., or space)
    phone_pattern = r'(?:\+1\s?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}'
    
    # 3. URL regex: Matches http or https
    url_pattern = r'https?://(?:www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#=?&/]*)'
    
    # 4. Date regex: YYYY-MM-DD, MM/DD/YYYY, or Month DD, YYYY
    # We use an alternation | to catch the three specific formats requested
    date_pattern = r'(?:\d{4}-\d{2}-\d{2})|(?:\d{2}/\d{2}/\d{4})|(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2}, \d{4})'
    
    # 5. Dollar amount regex: $1,234.56, $100, $.99
    # Matches $ followed by optional digits, commas, and decimal parts
    amount_pattern = r'\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?|\$\.\d{2}'

    return {
        "ema...
```
</details>

### CODING_TEMPLATE_ENGINE

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 2513 tokens, 72.8s, 34.5 tok/s</summary>

```
Here is a complete implementation of a lightweight template engine using Python's `re` module.

```python
import re
from typing import Any, Dict, List, Union

class TemplateEngine:
    def __init__(self):
        # Regex patterns for different template tags
        self.var_pattern = re.compile(r"\{\{\s*(.*?)\s*\}\}")
        self.tag_pattern = re.compile(r"\{%\s*(.*?)\s*%\}")

    def _get_value(self, path: str, context: Dict[str, Any]) -> Any:
        """Supports nested access via dot notation (e.g., 'user.name')"""
        parts = path.strip().split('.')
        current = context
        try:
            for part in parts:
                if isinstance(current, dict):
                    current = current.get(part)
                elif hasattr(current, part):
                    current = getattr(current, part)
                else:
                    return ""
                if current is None:
                    return ""
            return current
        except (KeyError, AttributeError, TypeError):
            return ""

    def _parse_blocks(self, tokens: List[str], context: Dict[str, Any]) -> str:
        """Recursive parser to handle nested if/for blocks."""
        output = []
        i = 0
        while i < len(tokens):
            token = tokens[i]

            # Handle For Loops: {% for item in items %}
            if token.startswith("for ") and token.endswith("}"):
                match = re.match(r"for\s+(\w+)\s+in\s+(.*)", token)
                if match...
```
</details>

### CODING_BINARY_SEARCH

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 1462 tokens, 40.5s, 36.1 tok/s</summary>

```
Here is the implementation of the three binary search variants in Python. All functions adhere to $O(\log n)$ time complexity and include type hints.

```python
from typing import List, Optional

def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Returns the index of target in a sorted array, or -1 if not found.
    Handles empty arrays, single elements, and duplicates.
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
    Returns the FIRST index of target in a sorted array with duplicates.
    Returns -1 if target is not present. Complexity: O(log n).
    """
    low, high = 0, len(arr) - 1
    result = -1
    
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == target:
            result = mid
            high = mid - 1  # Keep searching left to find the first occurrence
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
            
    return result

def binary_search_closest(arr: List[int], target: int) -> int:
    """
    Returns the index of the element closest to the target.
    Handles targets outside the array range.
    """
    if not arr:
        return -1
    
    low, high ...
```
</details>

### CODING_MERGE_INTERVALS

<details><summary><b>gemma-4-26b-a4b-it-qat-mlx</b> — score: 10/10, 1296 tokens, 37.6s, 34.5 tok/s</summary>

```
```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merges all overlapping or touching intervals.
    
    Args:
        intervals: A list of tuples representing (start, end) intervals.
        
    Returns:
        A list of merged intervals sorted by start time.
    """
    # Requirement 4: Handle empty input
    if not intervals:
        return []

    # Requirement 1: Handle unsorted input by sorting by start time
    sorted_intervals = sorted(intervals, key=lambda x: x[0])

    merged = []
    
    # Requirement 5: Handle single interval (loop will execute once)
    for current in sorted_intervals:
        # If merged is empty or no overlap, append current interval
        # Requirement 3: Touching intervals (e.g., (1,3) and (3,5)) are merged
        if not merged or current[0] > merged[-1][1]:
            merged.append(current)
        else:
            # Requirement 2: Handle fully contained intervals
            # Update the end time of the last interval if the current one extends it
            new_end = max(merged[-1][1], current[1])
            merged[-1] = (merged[-1][0], new_end)

    # Requirement 6: Return merged intervals sorted by start (already guaranteed by logic)
    return merged

def find_free_slots(busy: List[Tuple[int, int]], day_start: int, day_end: int) -> List[Tuple[int, int]]:
    """
    Returns the free time slots in a day given a list of busy intervals.
    
    Ar...
```
</details>
