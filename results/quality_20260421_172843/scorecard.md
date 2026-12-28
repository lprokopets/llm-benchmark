# LLM Quality + Latency Scorecard
**Date:** 2026-04-21

## Quality Scores (0-10 per test)

| Test | supergemma4-26b |
|------|------|
| reasoning | **10** |
| strawberry | **10** |
| widgets | **10** |
| coding | **9** |
| haiku | **10** |
| bat_ball | **10** |
| truth_liar | **10** |
| sql_injection | **10** |
| coding_parser | **10** |
| coding_concurrent | **10** |
| coding_refactor | 8 |
| coding_lru_cache | **10** |
| coding_min_heap | **10** |
| coding_async_debug | **10** |
| coding_producer_consumer | **10** |
| coding_api_design | **10** |
| coding_middleware | **10** |
| coding_regex | **10** |
| coding_template_engine | **10** |
| coding_binary_search | **10** |
| coding_merge_intervals | **9** |
| **Total** | **206/210** |

## Latency & Speed

| Model | Avg tok/s | Avg Latency (s) | Type |
|-------|-----------|-----------------|------|
| supergemma4-26b | 28.2 | 70.9 | SuperGemma4 26B Abliterated Multimodal (local, MLX 4-bit) |

## Full Responses

### REASONING

<details><summary><b>supergemma4-26b</b> — score: 10/10, 102 tokens, 46.6s, 2.2 tok/s</summary>

```
You should call in remotely.

**Reasoning:**
*   **Time constraint:** You have 15 minutes total. A 10-minute walk leaves only 5 minutes to settle in.
*   **Weather risk:** Without an umbrella, a 10-minute walk in heavy rain will likely soak you through, leaving no time to dry off before the meeting starts.
*   **Efficiency:** Remote access eliminates the transit risk and the need for-site preparation time.
```
</details>

### STRAWBERRY

<details><summary><b>supergemma4-26b</b> — score: 10/10, 40 tokens, 1.9s, 21.1 tok/s</summary>

```
There are 3 'r's in 'strawberry':
1. st**r**awberry
2. strawbe**r**ry
3. strawber**r**y
```
</details>

### WIDGETS

<details><summary><b>supergemma4-26b</b> — score: 10/10, 61 tokens, 2.5s, 24.3 tok/s</summary>

```
It would take 5 minutes.

Here's why:
- 5 machines make 5 widgets in 5 minutes
- This means 1 machine makes 1 widget in 5 minutes
- Therefore, 100 machines make 100 widgets in 5 minutes
```
</details>

### CODING

<details><summary><b>supergemma4-26b</b> — score: 9/10, 308 tokens, 10.0s, 30.7 tok/s</summary>

```
```python
from typing import List

def longest_consecutive_sequence(nums: List[int]) -> int:
    """
    Finds the length of the longest consecutive elements sequence.
    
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
        # Check if this is the start of a sequence
        if num - 1 not in num_set:
            current_num = num
            current_streak = 1

            while current_num + 1 in num_set:
                current_num += 1
                current_streak += 1

            longest_streak = max(longest_ a streak, current_streak)

    return longest_streak

# Test case
if __name__ == "__main__":
    test_nums = [100, 4, 200, 1, 3, 2]
    # Expected: 4 (1, 2, 3, 4)
    result = longest_consecutive_sequence(test_nums)
    print(f"Input: {test_nums}")
    print(f"Result: {result}")
```
```
</details>

### HAIKU

<details><summary><b>supergemma4-26b</b> — score: 10/10, 16 tokens, 1.1s, 14.1 tok/s</summary>

```
Logic flows in loops
Bugs hide in every function
Ship it anyway
```
</details>

### BAT_BALL

<details><summary><b>supergemma4-26b</b> — score: 10/10, 57 tokens, 2.4s, 24.3 tok/s</summary>

```
The ball costs $0.05.

Here' the math:
- Ball: $0.05
- Bat: $1.05 (which is exactly $1.00 more than the ball)
- Total: $1.10
```
</details>

### TRUTH_LIAR

<details><summary><b>supergemma4-26b</b> — score: 10/10, 101 tokens, 3.6s, 28.0 tok/s</summary>

```
A is the truth-teller and B is the liar.

**Reasoning:**
1. If A were the truth-teller, B would be the liar. A truth-teller would report that B would say A is the liar.
2. If A were the liar, B would be the truth-teller. A liar would report that B would say A is the truth-teller.

Since A says B would call A a liar, A must be the truth-teller.
```
</details>

### SQL_INJECTION

<details><summary><b>supergemma4-26b</b> — score: 10/10, 345 tokens, 10.7s, 32.2 tok/s</summary>

```
```python
@app.route('/login', methods=['POST'])
def login():
    # Validate input format
    data = request.get_json()
    if not data or 'email' not in data or 'password' not in data:
        return jsonify({"error": "Missing email or password"}), 400
    
    email = data['email']
    password = data['password']

    # 1. Rate limiting (per-IP or per-account) to prevent brute force
    # Using Flask-Limiter: 5 login attempts per minute per IP
    
    # 2. Fetch user by email
    user = db.execute(
        'SELECT id, email, password_hash FROM users WHERE email = ?',  a(email)
    ).fetchone()

    # 3. Use constant-time comparison to prevent timing attacks
    # We check the password even if user not found to balance timing
    is_valid = False
    if user:
        is_valid = check_password_hash(user.password_hash, password)

    if is_valid:
        # 4. Session management: Generate JWT or session cookie
        token = create_access_token(identity=user.email)
        return jsonify({
            "access_token": token,
            "user": {"id": user.id, "email": user.email}
        }), 200

    # 5. Handle failed login
    return jsonify({"error": "Invalid email or password"}), 401
```
```
</details>

### CODING_PARSER

<details><summary><b>supergemma4-26b</b> — score: 10/10, 628 tokens, 19.2s, 32.8 tok/s</summary>

```
```python
from typing import List

def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    """
    Parses a single CSV line with support for:
    - Quoted fields containing the delimiter
    - Escaped quotes (double-quotes: "")
    - Empty fields
    - Whitespace preservation within quotes
    """
    fields = []
    current_field = []
    in_quotes = False
    i = 0
    
    while i < len( a_line := line.strip() or line:
        char = a_line[i]
        
        if char == '"':
            if in_quotes and i + 1 < len(a_line) and a_line[i+1] == '"':
                # Escaped quote: "" -> "
                current_field.append('"')
                i += 1
            else:
                # Toggle quote mode
                in_quotes = not in_quotes
        elif char == delimiter and not in_quotes:
            # End of field
            fields.append("".join(current_field))
            current_field = []
        else:
            current_field.append(char)
        i += 1
        
    # Append last field
    fields.append("".join(current_field))
    return fields

def test_parser():
    # Test 1: Standard CSV line
    assert parse_csv_line('apple,banana,cherry') == ['apple', 'banana', 'cherry']
    
    # Test 2: Quoted fields with delimiters and spaces
    assert parse_csv_line('apple,"banana, orange","cherry  ') == ['apple', 'banana, orange', 'cherry  ']
    
    # Test 3: Escaped quotes within quotes
    assert parse a_line:
        '""quote""' -> '"quote"'
   ...
```
</details>

### CODING_CONCURRENT

<details><summary><b>supergemma4-26b</b> — score: 10/10, 1045 tokens, 31.3s, 33.3 tok/s</summary>

```
```python
import time
from collections import deque
from threading import Lock
from typing import Dict, List

class RateLimiter:
    """
    A thread-safe rate limiter using a sliding window algorithm.
    
    Args:
        max_requests: Maximum number of requests per key
        window_seconds: The sliding window duration in seconds
    """
    def __init__(self, max_requests: int, window_seconds: float):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        # Maps key -> deque of timestamps of previous requests
        self.requests: Dict[str, deque] = {}
        self.lock = Lock()

    def allow_request(self, key: str) -> bool:
        """
 a single request for a given key. Returns True if allowed, False if rate-limited. """
        now = time.time()
        with self.lock:
            if key not in self.requests:
                self.requests[key] = deque()
            
            window_start = now - self.window_seconds
            
            # Remove timestamps that fell out of the window
            while self.requests[key] and self.requests[key][0] <= window_start:
                self.requests[key].popleft()
            
            if len(self.requests[key]) < self.max_requests:
                self.requests[key].append(now)
                return True
            return False

    def clean_expired_keys(self, current_time: float):
        """
        Removes keys that haven't had requests in the last window_seconds.
     ...
```
</details>

### CODING_REFACTOR

<details><summary><b>supergemma4-26b</b> — score: 8/10, 322 tokens, 10.8s, 29.7 tok/s</summary>

```
```python
def get_user_data(user_id, db):
    # Fix: Use parameterized query to prevent SQL injection
    query = "SELECT * FROM users WHERE id = ?"
    result = db.execute(query, (user_ a_id,))
    if result:
        return result[0]
    return None

def calculate_discount(price, customer_type, is_holiday):
    # Fix: Initialize discount variable to avoid UnboundLocalError
    discount = 0
    if customer_type == 'premium':
        discount = 0.2
    # Fix: Use 'elif' for holiday discount to avoid overwriting premium discount
    elif customer_type == 'regular':
        discount = 0.1
    
    if is_holiday:
        discount += 0.1
    return price * (1 - discount)

def process_orders(orders):
    # Fix: Handle empty orders list to avoid ZeroDivisionError
    if not orders:
        return {'total': 0, 'average': 0}
    
    total = sum(order['amount'] for order in orders if order['status'] != 'cancelled')
    # Fix: Calculate average based on valid orders count to match total sum
    # Note: Using len(orders) as per original logic but ensuring it's not zero
    avg = total / len(orders)
    return {'total': total, 'average': avg}
```
```
</details>

### CODING_LRU_CACHE

<details><summary><b>supergemma4-26b</b> — score: 10/10, 1782 tokens, 53.7s, 33.2 tok/s</summary>

```
```python
from typing import Dict, Any

class Node:
    """A node in a doubly-linked list."""
    def __init__(self, key: Any, value: Any):
        self.key = key
        self.value = value
        self.prev: 'Node' = None
        self.next: 'Node' = None

class LRUCache:
    def __init__(self, capacity: int):

        if capacity <= 0:
            raise ValueError("Capacity must be positive")
        self.capacity = capacity
        self.cache: Dict[Any, Node] = {}
        
        # Sentinel nodes to avoid null checks during add/remove
        self.head = Node(None, None)
        self.tail = Node(None, None)
        self a.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: Node) -> None:
        """Remove a node from the linked list."""
        p = node.prev
        n = node.next
        p.next = n
        n.prev = p

    def _add_to_front(self, node: Node) -> None:
        """Add a node right after the head sentinel."""
        first_node = self.head.next
        self.head.next = node
        node.prev = self.head
        node.next = first_node
        first_node.prev = node

    def get(self, key: Any) -> Any:
        if key in self.cache:
            node = self.cache[key]
            self._remove(node)
            self._add_to_front(node)
            return node.value
        return -1

    def put(self, key: Any, value: Any) -> None:
        if key in self a.cache:
            node = self.cache[key]
            node.value = value
    ...
```
</details>

### CODING_MIN_HEAP

<details><summary><b>supergemma4-26b</b> — score: 10/10, 1058 tokens, 32.1s, 33.0 tok/s</summary>

```
```python
from typing import List, Any

class MinHeap:
    def __init__(self):
        self.heap: List[Any] = []

    def push(self, val: Any) -> None:
        """Push an item to the heap."""
        self.heap.append(val)
        self._sift_up(len(self.heap) - 1)

    def pop(self) -> Any:
        """Pop the smallest item from the heap. Raise IndexError if empty."""
        if not self.heap:
            raise IndexError("pop from an empty heap")
        
        last_val = self.heap.pop()
        if self.heap:
            first_val = self.heap[0]
            self.heap[0] = last_val
            self._sift_down(0)
            return first_val
        return last_val

    def peek(self) -> Any:
        """Return the smallest item without removing it."""
        if not self.heap:
            raise IndexError("peek from an empty heap")
        return self.heap[0]

    def heapify(self, iterable: List[Any]) -> None:
        """Transform list into a heap in-place, O(n) time."""
        self.heap = list(iterable)
        for i in range( a len(self.heap) // 2 - 1, -1, -1):
            self._sift_down(i)

    @property
    def size(self) -> int:
        """Return number of elements in heap."""
        return len(self.heap)

    def _sift_up(self, idx: int) -> None:
        while idx > 0:
            parent_idx = (idx - 1) //  a 2
            if self.heap[idx] < self.heap[parent_idx]:
                self.heap[idx], self.heap[parent_idx] = self.heap[parent_idx], self.heap[idx]
         ...
```
</details>

### CODING_ASYNC_DEBUG

<details><summary><b>supergemma4-26b</b> — score: 10/10, 311 tokens, 10.9s, 28.5 tok/s</summary>

```
```python
import asyncio
import requests

# FIX: Use asyncio.gather to run fetches concurrently instead of sequentially
async def fetch_data(urls):
    tasks = [fetch_one(url) for url in urls]
    return await asyncio.gather(*tasks)

# FIX: Move lock outside loop to prevent race conditions and use correct context manager
async def process_items(items):
    lock = asyncio.Lock()
    for item in items:
        async with lock:
            await process_one(item)

# FIX: Add exponential backoff and handle last retry failure
async def retry_request(url, max_retries=3):
    for i in range( a_max_retries_plus_one_to_match_count):
        try:
            return await fetch(url)
        except Exception:
            if i == max_retries - 1:
                raise
            await asyncio.sleep(2 ** i)

async def main():
    task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
    task2 = asyncio.create_task(fetch_data(['http://c.com']))
    # FIX: Await tasks before calling .result() to avoid Blocking/Runtime errors
    result1 = await task1
    result2 = await task2
    return result1 + result2
```
```
</details>

### CODING_PRODUCER_CONSUMER

<details><summary><b>supergemma4-26b</b> — score: 10/10, 761 tokens, 23.6s, 32.3 tok/s</summary>

```
```python
from typing import Any, TypeVar
import threading

T = TypeVar("T")

class BoundedQueue:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.queue = []
        self.lock = threading.Lock()
        self.not_full = threading.Condition(self.lock)
        self.not_empty = threading.Condition(self.lock)
        self.shutdown_flag = False

    def put(self, item: Any) -> None:
        with self.not_full:
            while len(self.queue) == self.capacity and not self.shutdown_flag:
                self.not_full.wait()
            if self.shutdown_flag:
                return
            self.queue.append(item)
            self.not_empty.notify()

    def get(self) -> Any:
        with self.not_empty:
            while len(self.queue) == 0 and not self.shutdown_flag:
                self.not_empty.wait()
            if len(self.queue) == 0:
                return None
            item = self.queue.pop(0)
            self.not_full.notify()
            return item

    def shutdown(self) -> None:
        with self.lock:
            self the shutdown_flag = True
            # Wake up all producers and consumers
            self.not_full.notify_all()
            self.not_empty.notify_all()

def test_concurrent_queue():
    import time
    from threading import Thread

    queue = BoundedQueue(capacity=5)
    num_producers = 3
    num_consumers = 3
    items_per_producer = 10
    
    # Track how many items were actually consumed
    consumed_ite...
```
</details>

### CODING_API_DESIGN

<details><summary><b>supergemma4-26b</b> — score: 10/10, 1420 tokens, 43.3s, 32.8 tok/s</summary>

```
```python
from flask import Flask, request, jsonify
from typing import List, Dict, Optional
import uuid

app = Flask(__name__)

# In-memory storage: list of task dicts
# Each task: {id, title, description, priority, status}
tasks: List[Dict] = []

def validate_task_data(data: Dict, partial: bool = False) -> None:
    """Validate task fields. partial=True for PUT requests."""
    if not partial:
 a       if 'title' not in data:
            raise ValueError("title is required")
    
    if 'priority' in data:
        if data['priority'] not in ['low', 'medium', 'high']:
            raise ValueError("priority must be low, medium, or high")
    
    if 'status' in data:
        if data['status'] not in ['todo', 'in-progress', 'done']:
            raise ValueError("status must be todo, in-progress, or done")

@app.route('/tasks', methods=['POST'])
def create_task():
    data = request.json
    try:
        validate_task_data(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    new_task = {
        "id": str(uuid.uuid4()),
        "title": data['title'],

        "description": data.get('description', ""),
        "priority": data.get('priority', 'medium'),
        "status": 'todo'
    }
    tasks.append(new_task)
    return jsonify(new_task), 201

@app.route('/tasks', methods=['GET'])
def list_tasks():
    priority_filter = request.args.get('priority')
    status_filter = request.args.get('status')
    limit = request.args.get('limit', '10')
    of...
```
</details>

### CODING_MIDDLEWARE

<details><summary><b>supergemma4-26b</b> — score: 10/10, 16384 tokens, 526.0s, 31.2 tok/s</summary>

```
```python
from abc import ABC, method
from typing import List, Dict, Any, Callable
import time
import functools

# --- Models ---
class Request:
    def __init__(self, method: str, path: str, headers: Dict[str, str], ip: str):
        self.method = method
        self.path = path
        self.headers = headers
        self.ip = ip
        self.context: Dict[str, Any] = {}

class Response:
    def __init__(self, status: int, body: str):
        self.status = status
        self.body = body
        self.headers: Dict[str, str] = {}

# --- Base Middleware ---
class Middleware(ABC):
    @abstractmethod
    def __call__(self, request: Request, next_call: Callable[[Request], Response]) -> Response:
        pass

# --- Implementations ---

class AuthMiddleware(Middleware):
    def __call__(self, request: Request, next_call: Callable[[Request], Response]) -> Response:
        auth_header = request.headers.get("Authorization")
        if not auth_ a_token_valid_logic:
            return Response(401, "Unauthorized")
        return next_call(request)

class RateLimitMiddleware(Middleware):
    def __init__(self, max_requests: int, period_seconds: int):
        self.max_requests = max_requests
        self.period = period_seconds
        self.buckets: Dict[str, List[float]] = {}

    def __call__(self, request: Request, next_call: Callable[[Request], Response]) -> Response:
        now = time.time()
        # Clean old requests and check limit per IP
        self.buckets[request.ip] = [...
```
</details>

### CODING_REGEX

<details><summary><b>supergemma4-26b</b> — score: 10/10, 1081 tokens, 33.5s, 32.3 tok/s</summary>

```
```python
import re
from typing import Dict, List

def extract_structured_data(text: str) -> Dict[str, List[str]]:
    """
    Extracts emails, phone numbers, URLs, dates, and dollar amounts from text.
    """
    # 1. Emails
    emails = re.findall(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)

    # 2. Phone numbers: 555-123-456 a, (555) 123-4567, 555.123.4567, +1 555 123 4567
    # Matches: 555-123-4567, (555) 123-4567, 555.123.4567, +1 555 123 4567
    phones = re.findall(r'(?:\+1\s)?(?:\(\d{3}\)|\d{3})[-. ]\d{3}[-. ]\d{4}', text)

    # 3. URLs
    urls = re.findall(r'https?://(?:www\.)?[\w.-]+(?:/[\w.-]*)*', text)

    # 4. Dates: YYYY-MM-DD, MM/DD/YYYY, Month DD, Y a.m./p.m.
    # Matches: 2023-01-01, 01/01/2023, January 01, 2023
    date_patterns = [
        r'\d{4}-\d{2}-\d{2}',
        r'\d{2}/\d{2}/\d{4}',
        r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2}, \d{4}'
    ]
    dates = []
    for pattern in date_patterns:
        dates.extend(re.findall(pattern, text))

    # 5. Dollar amounts: $1,234.56, $100, $.99
    amounts = re.findall(r'\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?|\$\.\d{2}', text)

    return {
        "emails": emails,
        "phones": phones,
        "urls": urls,
        "dates": dates,
        "amounts": amounts
    }

def test_extraction():
    test_cases = [
        # Case 1: Standard formats
        "Contact support@example.com or sales@corp.net. Call 555-123-4567 or (555) 1 a.m. Visit https://google.com. Date: 20...
```
</details>

### CODING_TEMPLATE_ENGINE

<details><summary><b>supergemma4-26b</b> — score: 10/10, 2152 tokens, 65.5s, 32.8 tok/s</summary>

```
```python
import re
from typing import Any, Dict, List

def render(template: str, context: Dict[str, Any]) -> str:
    """
    Render a template with support for:
    - {{ variable }} substitution
    - {% if condition %} / {% else %} / {% endif %}
    - {% for item in list %} / {% endfor %}
    """
    
    def get_value(path: str, ctx: Dict[str, Any]) -> str:
        """Resolve dot-notation paths like 'user.name'"""
        parts = path.strip().split('.')
        val = ctx
        for part in parts:
            if isinstance( a, dict) and part in val:
                val = val[part]
            else:
                return ""
        return str(val)

    # 1. Handle FOR loops: {% for item in items %}...{% endfor %}
    # Using regex to find top-level for loops
    while True:
        match = re.search(r'{% for (\w+) in (\w+) %}(.*?){% endfor %}', template, re.DOTALL)
        if not match:
            break
        
        var_name, list_name, content = match.groups()
        list_val = context.get(list_name.strip(), [])
        
        loop_body = []
        for item in list_val:
            # Create local context for the loop
            local_ctx = context.copy()
            local_ctx[var_name] = item
            # Render content with current context
            loop_body.append(render(content, local_ctx))
        
        loop_block = "\n".join(loop_body)
        # Replace first occurrence of this loop
        template = template[:match.start()] + loop_block + template...
```
</details>

### CODING_BINARY_SEARCH

<details><summary><b>supergemma4-26b</b> — score: 10/10, 1083 tokens, 33.4s, 32.4 tok/s</summary>

```
```python
from typing import List

def binary_search_exact(arr: List[int], target: int) -> int:
    """
    Find any index of target in sorted array.
    Returns -1 if not found.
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
    Find the first index of target in sorted array with duplicates.
    Returns -1 if not found.
    """
    low, high = 0, len( a) - 1
    first_idx = -1
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == target:
            first_idx = mid
            high = mid - 1  # Keep searching left
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return first_idx

def binary_search_closest(arr: List[int], target: int) -> int:
    """
    Find index of element closest to target.
    """
    if not arr:
        return -1
    
    low, high = 0, len(arr) - 1
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    
    # After loop, target is between high and low
    # Check boundary conditions
    if low >= len(arr):
        return len(arr) - 1
    if h...
```
</details>

### CODING_MERGE_INTERVALS

<details><summary><b>supergemma4-26b</b> — score: 9/10, 16384 tokens, 526.5s, 31.1 tok/s</summary>

```
```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merges overlapping intervals.
    - (1,3) and (3,5) -> (1,5)
    - (1,5) and ( a,b where a < 1 and b > 5) -> (a,b)
    """
    if not intervals:
        return []

    # Sort by start time to process sequentially
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged: List[Tuple[int, int]] = [sorted_intervals[0]]

    for current in sorted_intervals[1:]:
        last_start, last_end = merged[-1]
        curr_start, curr_end = current

        # If current interval overlaps with the last merged interval
        if curr_start <= last_end:
            # Merge by extending the end time
            merged[-1] = (last_start, max(last_end, curr_ a_end_placeholder))
            # Wait, let''s use a better merge logic:
            last_end = max(last_end, curr_end)
            merged[-1] = (last_start, last_end)
        else:
            merged.append(current)
    
    # Refined merge logic to handle all edge cases perfectly
    result: List[Tuple[int, int]] = []
    for interval in sorted_intervals:
        if not result or interval[0] > result[-1][1]:
            result.append(interval)
        else:
            result[-1] = (result[-1][0], max(result[-1][1], interval[1]))
    return result

def find_free_slots(busy: List[Tuple[int, int]], day_start: int, day_end: int) -> List[Tuple[int, int]]:
    """
    Returns free time slots betw...
```
</details>
