# LLM Quality + Latency Scorecard
**Date:** 2026-06-07

## Quality Scores (0-10 per test)

| Test | gemma-4-12b-it-qat-4bit |
|------|------|
| reasoning | **10** |
| strawberry | **10** |
| widgets | **10** |
| coding | **10** |
| haiku | **10** |
| bat_ball | **10** |
| truth_liar | **10** |
| sql_injection | 8 |
| coding_parser | **10** |
| coding_concurrent | **10** |
| coding_refactor | **10** |
| coding_lru_cache | **10** |
| coding_min_heap | **10** |
| coding_async_debug | 8 |
| coding_producer_consumer | **10** |
| coding_api_design | **10** |
| coding_middleware | **10** |
| coding_regex | **10** |
| coding_template_engine | **10** |
| coding_binary_search | **10** |
| coding_merge_intervals | **10** |
| **Total** | **206/210** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Type |
|-------|-----------|-----------------|------|
| gemma-4-12b-it-qat-4bit | 15.0 | 60.4 | Gemma 4 12B IT QAT (local, MLX 4-bit, mlx-vlm, MTP + TurboQuant) |

## Full Responses

### REASONING

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 135 tokens, 10.6s, 12.8 tok/s</summary>

```
You should **call in remotely.**

Here is the reasoning:

1.  **Time Constraint:** You only have 15 minutes before the meeting starts. A 10-minute walk leaves you with only 5 minutes to settle in, find your seat, and get your tech ready.
2.  **Risk of Delay:** Because it is raining heavily, you risk getting soaked, dealing with puddles, or being slowed down by the weather, which could make you late or arrive in an unprofessional state.
3.  **Professionalism:** Arriving drenched and stressed is less professional than joining a meeting promptly and dry from your current location.
```
</details>

### STRAWBERRY

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 130 tokens, 7.1s, 18.3 tok/s</summary>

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

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 130 tokens, 8.5s, 15.3 tok/s</summary>

```
It would take **5 minutes**.

Here is the step-by-step logic:

1.  **Analyze the initial rate:** If 5 machines make 5 widgets in 5 minutes, it means that **each individual machine takes 5 minutes to make 1 widget**.
2.  **Apply to the new scenario:** If you have 100 machines working simultaneously, each machine is still working at the same rate (1 widget per 5 minutes).
3.  **Conclusion:** In 5 minutes, 100 machines will each produce 1 widget, resulting in 100 widgets.
```
</details>

### CODING

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 709 tokens, 44.3s, 16.0 tok/s</summary>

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
        # If 'num - 1' exists, then 'num' is not the start.
        if (num - 1) not in num_set:
            current_num = num
            current_streak = 1

            # Incrementally check for the next numbers in the sequence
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
    
    # Verifica...
```
</details>

### HAIKU

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 22 tokens, 1.9s, 11.5 tok/s</summary>

```
Logic flows in lines,
Bugs hide in the silent code,
Screen glows in the night.
```
</details>

### BAT_BALL

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 139 tokens, 8.5s, 16.4 tok/s</summary>

```
The ball costs **$0.05** (5 cents).

Here is the breakdown:

1.  If the ball costs **$0.05** and the bat costs $1.00 more, the bat costs **$1.05**.
2.  Adding them together: $1.05 + $0.05 = **$1.10**.

**Common mistake:** Many people instinctively say the ball costs $0.10. However, if the ball were $0.10 and the bat were $1.00 more ($1.10), the total would be $1.20.
```
</details>

### TRUTH_LIAR

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 414 tokens, 26.2s, 15.8 tok/s</summary>

```
To solve this, we need to analyze the statement made by A based on the two possible scenarios.

### The Scenario
*   **Person A** says: *"B would tell you that I am the liar."*

---

### Step-by-Step Reasoning

**Scenario 1: Assume A is the Truth-Teller.**
1. If A is the truth-teller, then everything A says must be true.
2. Therefore, it must be **true** that B would call A a liar.
3. Since A is the truth-teller, B must be the **Liar**.
4. If B is the Liar, would B actually call A a liar? Yes, because B must lie about A's status (A is actually a truth-teller, so B would lie and say A is a liar).
5. **Conclusion:** This scenario is logically consistent.

**Scenario 2: Assume A is the Liar.**
1. If A is the liar, then everything A says must be a lie.
2. A says B would call A a liar. For this statement to be a **lie**, it must be false that B would call A a liar. This means B would actually say A is a truth-teller.
3. Since A is the liar, B must be the **Truth-Teller**.
4. If B is the truth-teller, would B call A a liar? Yes, because B must tell the truth about A's status (A is actually a liar).
5. **Contradiction:** We have a logical conflict. If B is the truth-teller, B *would* call A a liar. But if B calls A a liar, then A's statement ("B would tell you I am the liar") would be **true**. A liar cannot tell the truth.

---

### Final Answer
*   **A is the Truth-Teller.**
*   **B is the Liar.**
```
</details>

### SQL_INJECTION

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 8/10, 1209 tokens, 84.4s, 14.3 tok/s</summary>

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
from sqlalchemy import text

app = Flask(__name__)

# Configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Initialize Rate Limiter (Brute Force Protection)
# Limits each IP to 5 login attempts per minute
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
with app.a...
```
</details>

### CODING_PARSER

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 1054 tokens, 73.2s, 14.4 tok/s</summary>

```
To solve this problem without using the `csv` module, we need to implement a **Finite State Machine (FSM)** approach. A simple `.split()` will fail because it cannot distinguish between a delimiter inside a quoted string and a delimiter separating fields.

The logic follows these rules:
1.  **State Tracking**: We track whether we are currently "inside" a quoted block.
2.  **Quote Handling**: If we encounter a double quote (`"`), we check the next character. If it's another double quote, it's an escaped quote; otherwise, it's the end of the field.
3.  **Whitespace**: Whitespace outside of quotes is typically ignored or handled as part of the field, but whitespace inside quotes is preserved.

Here is the implementation:

```python
from typing import List

def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    """
    Parses a CSV line manually handling quotes, escaped quotes, 
    and delimiters within quotes.
    """
    result = []
    current_field = []
    in_quotes = False
    i = 0
    n = len(line)

    while i < n:
        char = line[i]

        if char == '"':
            # Check if this is an escaped quote (double double-quote "")
            if in_quotes and i + 1 < n and line[i + 1] == '"':
                current_field.append('"')
                i += 1  # Skip the second quote
            else:
                # Toggle the quote state
                in_quotes = not in_quotes
            i += 1
        elif char == delimiter and not in_quotes:
    ...
```
</details>

### CODING_CONCURRENT

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 1590 tokens, 107.6s, 14.8 tok/s</summary>

```
To implement a thread-safe, per-key rate limiter with automatic cleanup, we can use a **Sliding Window Log** algorithm. This approach tracks the timestamps of every request for a specific key and removes those that fall outside the current window $T$.

Here is the complete implementation using `threading.Lock` for concurrency and a background thread for cleanup.

```python
import time
import threading
from collections import defaultdict
from typing import Dict, List
from dataclasses import dataclass

@dataclass
class RateLimitConfig:
    max_requests: int
    window_seconds: float

class RateLimiter:
    """
    A thread-safe, per-key rate limiter using a sliding window log algorithm.
    
    Attributes:
        _history: A dictionary mapping keys to a list of request timestamps.
        _lock: A reentrant lock to ensure thread safety across operations.
        _config: The rate limit configuration (N requests per T seconds).
    """

    def __init__(self, max_requests: int, window_seconds: float):
        self.config = RateLimitConfig(max_requests, window_seconds)
        self._history: Dict[str, List[float]] = defaultdict(list)
        self._lock = threading.RLock()
        
        # Start a background thread to clean up expired keys periodically
        self._cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self._cleanup_thread.start()

    def is_allowed(self, key: str) -> bool:
        """
        Check if a request for a specific key ...
```
</details>

### CODING_REFACTOR

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 364 tokens, 24.2s, 15.0 tok/s</summary>

```
```python
def get_user_data(user_id, db):
    # FIX: Use parameterized queries to prevent SQL injection vulnerabilities
    query = "SELECT * FROM users WHERE id = %s"
    result = db.execute(query, (user_id,))
    if result:
        return result[0]
    return None

def calculate_discount(price, customer_type, is_holiday):
    # FIX: Use if-elif-else structure to prevent 'discount' from being undefined 
    # and to ensure logic flows correctly (previously 'premium' logic was overwritten by 'regular' logic)
    if customer_type == 'premium':
        discount = 0.2
    elif customer_type == 'regular':
        discount = 0.1
    else:
        discount = 0
    
    # FIX: Apply holiday bonus independently of the customer type logic
    if is_holiday:
        discount += 0.1
        
    return price - (price * discount)

def process_orders(orders):
    # FIX: Handle empty list case to prevent ZeroDivisionError
    if not orders:
        return {'total': 0, 'average': 0}
        
    total = 0
    # FIX: Use a counter for non-cancelled orders to calculate a meaningful average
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

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 1452 tokens, 91.4s, 15.9 tok/s</summary>

```
To achieve $O(1)$ time complexity for both `get` and `put` operations, we combine two data structures:
1.  **Hash Map (Dictionary):** Provides $O(1)$ access to any node given its key.
2.  **Doubly Linked List:** Allows $O(1)$ removal and insertion of nodes at the head (most recent) and tail (least recent).

### Implementation

```python
from typing import Any, Dict, Optional

class Node:
    """A node in the doubly linked list."""
    def __init__(self, key: Any, value: Any):
        self.key: Any = key
        self.value: Any = value
        self.prev: Optional[Node] = None
        self.next: Optional[Node] = None

class LRUCache:
    def __init__(self, capacity: int) -> None:
        """
        Initialize the LRU Cache.
        :param capacity: Maximum number of items allowed in the cache.
        """
        if capacity <= 0:
            raise ValueError("Capacity must be greater than 0")
            
        self.capacity: int = capacity
        self.cache: Dict[Any, Node] = {}
        
        # Dummy head and tail nodes to simplify edge cases (empty list/single node)
        # Head is 'Most Recently Used', Tail is 'Least Recently Used'
        self.head = Node(None, None)
        self.tail = Node(None, None)
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: Node) -> None:
        """Remove an existing node from the linked list."""
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_n...
```
</details>

### CODING_MIN_HEAP

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 1303 tokens, 81.1s, 16.1 tok/s</summary>

```
```python
from typing import List, Optional, Any

class MinHeap:
    def __init__(self) -> None:
        """Initialize an empty heap."""
        self._heap: List[Any] = []

    @property
    def size(self) -> int:
        """Return the number of elements in the heap."""
        return len(self._heap)

    def peek(self) -> Optional[Any]:
        """Return the minimum element without removing it. Raise IndexError if empty."""
        if self.is_empty():
            raise IndexError("peek from empty heap")
        return self._heap[0]

    def is_empty(self) -> bool:
        """Check if the heap is empty."""
        return len(self._heap) == 0

    def push(self, val: Any) -> None:
        """Insert a value into the heap and maintain heap property."""
        self._heap.append(val)
        self._sift_up(len(self._heap) - 1)

    def pop(self) -> Any:
        """Remove and return the minimum element. Raise IndexError if empty."""
        if self.is_empty():
            raise IndexError("pop from empty heap")
        
        # Swap root with the last element
        root = self._heap[0]
        last_val = self._heap.pop()
        
        if not self.is_empty():
            self._heap[0] = last_val
            self._sift_down(0)
            
        return root

    def heapify(self, nums: List[Any]) -> None:
        """Build a heap from an unsorted list in O(n) time."""
        self._heap = list(nums)
        # Start from the last non-leaf node and sift down
        for i in ra...
```
</details>

### CODING_ASYNC_DEBUG

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 8/10, 417 tokens, 29.5s, 14.1 tok/s</summary>

```
```python
import asyncio
import aiohttp  # Fix: Import aiohttp instead of using blocking requests

# Fix: Use aiohttp.ClientSession for async requests and gather tasks for concurrency
async def fetch_data(urls):
    async with aiohttp.ClientSession() as session:
        tasks = []
        for url in urls:
            tasks.append(session.get(url))
        responses = await asyncio.gather(*tasks)
        return [await response.json() for response in responses]

# Fix: Removed unnecessary Lock (locks are for shared state, not sequential processing)
# Fix: Added missing 'await' for the process_one call (assuming it's an async function)
async def process_items(items):
    for item in items:
        await process_one(item)

# Fix: Renamed fetch to fetch_data to match the defined function
async def retry_request(url, max_retries=3):
    for i in range(max_retries):
        try:
            # Fix: await the call to fetch_data (which now takes a list)
            return await fetch_data([url])
        except Exception:
            if i == max_retries - 1:
                raise
            continue

async def main():
    task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
    task2 = asyncio.create_task(fetch_data(['http://c.com']))
    # Fix: Use await to get results from tasks instead of .result()
    result1 = await task1
    result2 = await task2
    # Fix: Use list concatenation if results are lists, or handle types accordingly
    return result1 + result2

...
```
</details>

### CODING_PRODUCER_CONSUMER

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 1305 tokens, 86.8s, 15.0 tok/s</summary>

```
To implement a thread-safe bounded queue from scratch, we use a `threading.Lock` to protect the shared state (the list and the shutdown flag) and two `threading.Condition` objects to manage the blocking logic for "not full" and "not empty" states.

Here is the implementation:

```python
import threading
import time
import random
from typing import Any, List, Optional

class BoundedQueue:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer: List[Any] = []
        
        # The lock protects the buffer and the shutdown status
        self.lock = threading.Lock()
        
        # Condition variables associated with the lock
        # Notified when an item is removed (space becomes available)
        self.not_full = threading.Condition(self.lock)
        # Notified when an item is added (data becomes available)
        self.not_empty = threading.Condition(self.lock)
        
        self.is_shutdown = False

    def put(self, item: Any) -> None:
        """Adds an item to the queue. Blocks if full."""
        with self.not_full:
            # Use a while loop to handle spurious wakeups
            while len(self.buffer) == self.capacity and not self.is_shutdown:
                self.not_full.wait()
            
            if self.is_shutdown:
                raise RuntimeError("Queue is shut down")
            
            self.buffer.append(item)
            # Notify one waiting consumer that data is available
            self.not_empt...
```
</details>

### CODING_API_DESIGN

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 1670 tokens, 110.6s, 15.1 tok/s</summary>

```
This implementation uses **Flask**, **Pydantic** (for robust input validation), and a thread-safe in-memory storage system.

### Prerequisites
You will need to install the following:
```bash
pip install Flask pydantic
```

### The Python Application (`app.py`)

```python
from flask import Flask, request, jsonify
from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional
from uuid import uuid4
from datetime import datetime

app = Flask(__name__)

# --- Models ---

class TaskCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=100)
    description: str = Field(..., max_length=500)
    priority: str = Field(..., pattern="^(low|medium|high)$")

class TaskUpdate(BaseModel):
    title: Optional[str] = Field(None, max_length=100)
    description: Optional[str] = Field(None, max_length=500)
    priority: Optional[str] = Field(None, pattern="^(low|medium|high)$")
    status: Optional[str] = Field(None)

class Task(BaseModel):
    id: str
    title: str
    description: str
    priority: str
    status: str
    is_deleted: bool = False
    created_at: datetime

# --- In-Memory Storage ---

tasks_db: List[Task] = []

# --- Helper Functions ---

def error_response(message: str, status_code: int):
    return jsonify({"error": message, "status": status_code}), status_code

# --- Endpoints ---

@app.route('/tasks', methods=['POST'])
def create_task():
    try:
        data = request.get_json()
        task_data = TaskCreate(**data)
        
 ...
```
</details>

### CODING_MIDDLEWARE

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 1741 tokens, 114.8s, 15.2 tok/s</summary>

```
This implementation follows the **Chain of Responsibility** pattern. Each middleware receives a `Request` object and a `next_middleware` reference (or a chain runner) to pass the request forward.

### The Implementation

```python
import time
import logging
from typing import List, Dict, Callable, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict

# --- Models ---

@dataclass
class Request:
    method: str
    path: str
    headers: Dict[str, str]
    body: str = ""
    ip: str = "127.0.0.1"

@dataclass
class Response:
    status_code: int
    body: str
    headers: Dict[str, str] = field(default_factory=dict)

# --- Base Classes ---

class Middleware:
    """Base class for all middlewares."""
    def process_request(self, request: Request, chain: 'MiddlewareChain') -> Response:
        raise NotImplementedError("Subclasses must implement process_request")

class MiddlewareChain:
    def __init__(self, middlewares: List[Middleware]):
        self.middlewares = middlewares

    def handle(self, request: Request) -> Response:
        try:
            return self._execute_chain(request, 0)
        except Exception as e:
            logging.error(f"Internal Server Error: {e}")
            return Response(500, "Internal Server Error", {"Content-Type": "text/plain"})

    def _execute_chain(self, request: Request, index: int) -> Response:
        if index >= len(self.middlewares):
            # Final step: Default response if no middleware h...
```
</details>

### CODING_REGEX

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 1277 tokens, 95.7s, 13.3 tok/s</summary>

```
Here is the Python solution using the `re` module. 

I have used specific regex patterns to handle the various formatting requirements for phone numbers, dates, and currency.

```python
import re

def extract_structured_data(text: str) -> dict:
    """
    Extracts emails, phone numbers, URLs, dates, and dollar amounts 
    from unstructured text using regular expressions.
    """
    # 1. Email Regex
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    
    # 2. Phone Number Regex
    # Handles: 555-123-4567, (555) 123-4567, 555.123.4567, +1 555 123 4567
    phone_pattern = r'(\+?\d{1,2}\s?)?(\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}'
    
    # 3. URL Regex (http/https)
    url_pattern = r'https?://[^\s/$.?#].[^\s]*'
    
    # 4. Date Regex
    # YYYY-MM-DD, MM/DD/YYYY, Month DD, YYYY
    # Note: Month names are handled via a non-capturing group
    date_pattern = r'(\d{4}-\d{2}-\d{2})|(\d{1,2}/\d{1,2}/\d{4})|((?:January|February|March|April|May|June|July|August|September|October|November|December)\s\d{1,2},\s\d{4})'
    
    # 5. Dollar Amount Regex
    # Handles: $1,234.56, $100, $.99
    amount_pattern = r'\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?|\$\.\d{2}'

    data = {
        "emails": re.findall(email_pattern, text),
        "phones": re.findall(phone_pattern, text),
        "urls": re.findall(url_pattern, text),
        "dates": re.findall(date_pattern, text),
        "amounts": re.findall(amount_pattern, text)
    }

    # Clean up the date results (fi...
```
</details>

### CODING_TEMPLATE_ENGINE

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 1420 tokens, 98.4s, 14.4 tok/s</summary>

```
```python
import re
from typing import Any, Dict, List, Union

def render(template: str, context: Dict[str, Any]) -> str:
    """
    A simple template engine supporting variables, nested access, 
    conditionals, and loops.
    """
    
    def get_value(path: str, context: Dict[str, Any]) -> Any:
        """Helper to resolve nested keys like 'user.profile.name'."""
        parts = path.strip().split('.')
        current = context
        try:
            for part in parts:
                if isinstance(current, dict):
                    current = current[part]
                else:
                    return ""
            return current
        except (KeyError, TypeError, IndexError):
            return ""

    def parse_template(content: str, context: Dict[str, Any]) -> str:
        # 1. Handle For Loops: {% for item in items %}...{% endfor %}
        # Regex matches the loop structure and captures the body
        for_pattern = re.compile(r'{% for (\w+) in (\w+) %}(.*?){% endfor %}', re.DOTALL)
        
        def replace_for(match):
            item_name = match.group(1)
            list_name = match.group(2)
            body = match.group(3)
            
            items = get_value(list_name, context)
            if not isinstance(items, list):
                return ""
            
            result = []
            for item in items:
                # Create a local scope for the loop iteration
                local_context = context.copy()
                loc...
```
</details>

### CODING_BINARY_SEARCH

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 1349 tokens, 83.5s, 16.2 tok/s</summary>

```
```python
from typing import List

def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Returns the index of the target in a sorted array.
    Returns -1 if not found. Handles duplicates by returning any matching index.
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
    Returns the index of the FIRST occurrence of target in a sorted array.
    Returns -1 if not found.
    Time Complexity: O(log n)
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
    If there is a tie, returns the smaller index.
    Handles targets outside the array range.
    Time Complexity: O(log n)
    """
    if not arr:
        return -1
    
    low, high = 0, len(arr) - 1
    
    # If target is outside the bounds of the array...
```
</details>

### CODING_MERGE_INTERVALS

<details><summary><b>gemma-4-12b-it-qat-4bit</b> — score: 10/10, 1220 tokens, 79.3s, 15.4 tok/s</summary>

```
```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merges overlapping and touching intervals.
    
    Args:
        intervals: A list of tuples representing [start, end].
        
    Returns:
        A sorted list of merged intervals.
    """
    if not intervals:
        return []
    
    # Requirement (1): Handle unsorted input by sorting by start time
    # Requirement (6): Return merged intervals sorted by start
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    
    merged = []
    for current in sorted_intervals:
        # If merged list is empty or no overlap with the last merged interval
        # Note: Requirement (3) handles touching intervals (e.g., 3 == 3)
        if not merged or current[0] > merged[-1][1]:
            merged.append(current)
        else:
            # Requirement (2): Handle fully contained or overlapping intervals
            # Update the end time of the last interval to the maximum end time
            merged[-1] = (merged[-1][0], max(merged[-1][1], current[1]))
            
    return merged

def find_free_slots(busy: List[Tuple[int, int]], day_start: int, day_end: int) -> List[Tuple[int, int]]:
    """
    Finds free time slots in a day given a list of busy intervals.
    
    Args:
        busy: List of busy time intervals.
        day_start: The start of the day (inclusive).
        day_end: The end of the day (exclusive).
        
    Retur...
```
</details>
