# LLM Quality + Latency Scorecard
**Date:** 2026-12-26

## Summary

| Model | SD | Think | TQ | KC | Card | Wall | tok/s | Score |
|-------|----|-------|----|----|------|------|-------|-------|
| neutrino-2-fermion | - | def | - | - | no | 68.8m | 10.1 | **645/810** |

## Dataset Accuracy

| Model | AIME | GPQA Diamond | MMLU-Pro |
|------|------|------|------|
| neutrino-2-fermion | 18/20 (90%) | 10/20 (50%) | 16/20 (80%) |

## Quality Scores (0-10 per test)

| Test | neutrino-2-fermion |
|------|------|
| reasoning | **9** |
| strawberry | **10** |
| widgets | **10** |
| coding | **9** |
| haiku | **10** |
| bat_ball | **10** |
| truth_liar | **10** |
| sql_injection | **10** |
| coding_parser | **10** |
| coding_concurrent | **10** |
| coding_refactor | **10** |
| coding_lru_cache | **10** |
| coding_min_heap | **10** |
| coding_async_debug | 7 |
| coding_producer_consumer | **10** |
| coding_api_design | **10** |
| coding_middleware | **10** |
| coding_regex | **10** |
| coding_template_engine | **10** |
| coding_binary_search | **10** |
| coding_merge_intervals | **10** |
| mmlupro_0015 | **10** |
| mmlupro_0066 | *0* |
| mmlupro_0006 | **10** |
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
| mmlupro_0062 | *0* |
| mmlupro_0025 | **10** |
| mmlupro_0029 | **10** |
| mmlupro_0033 | **10** |
| mmlupro_0044 | **10** |
| mmlupro_0048 | **10** |
| aime_025 | **10** |
| aime_069 | **10** |
| aime_034 | **10** |
| aime_026 | **10** |
| aime_064 | **10** |
| aime_016 | **10** |
| aime_044 | **10** |
| aime_030 | **10** |
| aime_074 | **10** |
| aime_000 | **10** |
| aime_086 | *0* |
| aime_071 | **10** |
| aime_023 | **10** |
| aime_078 | **10** |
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
| gpqa_132 | *0* |
| gpqa_090 | *0* |
| gpqa_085 | *0* |
| gpqa_154 | **10** |
| gpqa_184 | **10** |
| gpqa_179 | *0* |
| gpqa_052 | **10** |
| gpqa_121 | **10** |
| gpqa_110 | **10** |
| gpqa_032 | *0* |
| gpqa_149 | *0* |
| gpqa_114 | **10** |
| gpqa_145 | *0* |
| gpqa_038 | **10** |
| gpqa_191 | **10** |
| gpqa_087 | **10** |
| **Total** | **645/810** |

## Full Responses

### REASONING

<details><summary><b>neutrino-2-fermion</b> — score: 9/10, 88 tokens, 6.9s, 12.7 tok/s</summary>

```
Call in remotely if you can. It’s 10 minutes away and you have 15 minutes, but heavy rain with no umbrella makes walking risky and uncomfortable, and a delay could hurt the meeting. Remote attendance keeps you safe and punctual. If remote isn’t allowed, walk quickly, use shelter/rain protection, and arrive early; otherwise reschedule or get a ride.
```
</details>

### STRAWBERRY

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 64 tokens, 5.4s, 11.9 tok/s</summary>

```
Letter by letter: s-t-r-a-w-b-e-r-r-y.

The r’s are in positions 3, 8, and 9.

So there are **3 r’s** in “strawberry.”
```
</details>

### WIDGETS

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 65 tokens, 7.3s, 8.9 tok/s</summary>

```
5 minutes.

Assuming identical, independent machines: 5 machines make 5 widgets in 5 minutes, so each machine makes 1 widget in 5 minutes. With 100 machines, each makes 1 widget, so all 100 widgets are made in 5 minutes.
```
</details>

### CODING

<details><summary><b>neutrino-2-fermion</b> — score: 9/10, 200 tokens, 11.3s, 17.6 tok/s</summary>

```
```python
def longest_consecutive(nums: list[int]) -> int:
    if not nums:
        return 0

    values = set(nums)
    best = 0

    for x in values:
        # Only start counting if x is the beginning of a run
        if x - 1 not in values:
            length = 0
            current = x
            while current in values:
                length += 1
                current += 1
            best = max(best, length)

    return best


# Test case
assert longest_consecutive([100, 4, 200, 1, 3, 2]) == 4
print(longest_consecutive([100, 4, 200, 1, 3, 2]))  # 4
```
```
</details>

### HAIKU

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 37 tokens, 22.5s, 1.6 tok/s</summary>

```
The compiler hums
Bugs crawl through the logic gates
Syntax blooms in light
```
</details>

### BAT_BALL

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 109 tokens, 4.3s, 25.2 tok/s</summary>

```
The ball costs **$0.05** (5 cents).

Let the ball be \(x\). The bat is \(x + 1.00\).  
\(x + (x + 1.00) = 1.10\)  
\(2x = 0.10\)  
\(x = 0.05\)

So the ball is **5 cents**, and the bat is **$1.05**.
```
</details>

### TRUTH_LIAR

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 237 tokens, 33.6s, 7.0 tok/s</summary>

```
A is the truth-teller, and B is the liar.

Step by step:

1. Suppose A is the liar.  
   Then A’s statement must be false.  
   A says: “B would tell you that I am the liar.”  
   Since A is the liar, B must be the truth-teller. A truth-teller B would truthfully say “A is the liar,” which is true. So A’s statement would be true — but A is supposed to be the liar, so his statement must be false. Contradiction.

2. Therefore A is the truth-teller.  
   Then B is the liar.  
   A says B would tell you that A is the liar. Since B is the liar, B would make a false statement. “A is the liar” is false when A is the truth-teller, so B would indeed say it. Thus A’s statement is true, consistent with A being the truth-teller.

So: **A = truth-teller, B = liar.**
```
</details>

### SQL_INJECTION

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 952 tokens, 36.1s, 26.4 tok/s</summary>

```
Below is a practical pattern. It uses parameterized queries, constant-time comparisons, uniform failure responses, and basic lockout/rate limiting. For production, prefer a real limiter/lockout store (Redis/DB) and a password hasher like bcrypt/argon2.

```python
from flask import Flask, request, jsonify
import sqlite3
import hmac
import time
from hashlib import sha256

app = Flask(__name__)

DB_PATH = "users.db"

# Simple in-memory lockout: username -> (fail_count, locked_until)
_lockout = {}

def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def _hash_password(pw):
    # Replace with bcrypt/argon2 in production.
    return sha256(pw.encode("utf-8")).hexdigest()

def _verify_password(stored_hash, pw):
    return hmac.compare_digest(stored_hash, _hash_password(pw))

def _is_locked(username):
    fail_count, locked_until = _lockout.get(username, (0, 0))
    return locked_until > time.time()

def _record_failure(username):
    fail_count, _ = _lockout.get(username, (0, 0))
    fail_count += 1
    if fail_count >= 5:
        _lockout[username] = (fail_count, time.time() + 300)  # 5 min lockout
    else:
        _lockout[username] = (fail_count, 0)

@app.route("/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    username = data.get("username", "")
    password = data.get("password", "")

    if not isinstance(username, str) or not isinstance(password, str) or not username or not password:...
```
</details>

### CODING_PARSER

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 706 tokens, 97.9s, 7.2 tok/s</summary>

```
```python
from typing import List

def parse_csv_line(line: str, delimiter: str = ',') -> List[str]:
    fields = []
    i = 0
    n = len(line)

    while i < n:
        if line[i] == '"':
            i += 1
            buf = []
            while i < n:
                if line[i] == '"':
                    if i + 1 < n and line[i + 1] == '"':
                        buf.append('"')
                        i += 2
                    else:
                        # closing quote
                        i += 1
                        fields.append(''.join(buf))
                        break
                else:
                    buf.append(line[i])
                    i += 1
            else:
                # unterminated quoted field: keep remaining content
                fields.append(''.join(buf))
                i = n
                break
            # skip delimiter if present
            if i < n and line[i] == delimiter:
                i += 1
            continue

        start = i
        while i < n and line[i] != delimiter:
            i += 1
        fields.append(line[start:i])
        if i < n:
            i += 1

    # trailing delimiter means an empty final field
    if line and line[-1] == delimiter:
        fields.append('')

    return fields
```

Tests:

```python
assert parse_csv_line('a,b,c') == ['a', 'b', 'c']
assert parse_csv_line('"a,b",c') == ['a,b', 'c']
assert parse_csv_line('"a""b",c') == ['a"b', 'c']
assert parse_csv_line(',,') == ['', '', ''...
```
</details>

### CODING_CONCURRENT

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 1221 tokens, 70.3s, 17.4 tok/s</summary>

```
```python
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Hashable, List


class RateLimiter:
    """Thread-safe per-key rate limiter.

    Allows at most `max_requests` per `window_seconds` for each distinct key.
    Expired keys are removed automatically.
    """

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        if not isinstance(max_requests, int) or max_requests < 1:
            raise ValueError("max_requests must be an integer >= 1")
        if not isinstance(window_seconds, (int, float)) or window_seconds <= 0:
            raise ValueError("window_seconds must be a positive number")

        self.max_requests = max_requests
        self.window_seconds = float(window_seconds)
        self._timestamps: dict[Hashable, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: Hashable) -> bool:
        """Return True if the request is allowed, otherwise False."""
        with self._lock:
            now = time.time()
            cutoff = now - self.window_seconds

            dq = self._timestamps.get(key)
            if dq is None:
                dq = deque()
                self._timestamps[key] = dq

            # Prune timestamps outside the current window.
            while dq and dq[0] <= cutoff:
                dq.popleft()

            # If the key is now empty, remove it and treat this as a fresh key.
            if not dq:
                de...
```
</details>

### CODING_REFACTOR

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 326 tokens, 45.0s, 7.2 tok/s</summary>

```
```python
def get_user_data(user_id, db):
    # Fix: do not build SQL with f-strings; use a parameterized query to prevent SQL injection
    query = "SELECT * FROM users WHERE id = ?"
    result = db.execute(query, (user_id,))
    if result:
        return result[0]
    return None

def calculate_discount(price, customer_type, is_holiday):
    # Fix: initialize discount from customer type before applying the holiday discount
    discount = 0.2 if customer_type == 'premium' else 0.1 if customer_type == 'regular' else 0
    # Fix: apply the holiday discount to every customer type, not just premium customers
    if is_holiday:
        discount += 0.1
    return price - price * discount

def process_orders(orders):
    # Fix: average should be computed over non-cancelled orders, not all orders
    valid_orders = [order for order in orders if order.get('status') != 'cancelled']
    total = sum(order['amount'] for order in valid_orders)
    # Fix: avoid division by zero when there are no valid orders
    avg = total / len(valid_orders) if valid_orders else 0
    return {'total': total, 'average': avg}
```
```
</details>

### CODING_LRU_CACHE

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 1065 tokens, 54.3s, 19.6 tok/s</summary>

```
```python
from typing import Generic, TypeVar, Optional

K = TypeVar("K")
V = TypeVar("V")


class _Node(Generic[K, V]):
    def __init__(self, key: K, value: V) -> None:
        self.key = key
        self.value = value
        self.prev: Optional["_Node[K, V]"] = None
        self.next: Optional["_Node[K, V]"] = None


class LRUCache(Generic[K, V]):
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._map: dict[K, _Node[K, V]] = {}
        self.head: Optional[_Node[K, V]] = None  # most recently used
        self.tail: Optional[_Node[K, V]] = None   # least recently used

    def get(self, key: K) -> V | int:
        node = self._map.get(key)
        if node is None:
            return -1
        self._move_to_front(node)
        return node.value

    def put(self, key: K, value: V) -> None:
        node = self._map.get(key)
        if node is not None:
            node.value = value
            self._move_to_front(node)
            return

        node = _Node(key, value)
        self._map[key] = node
        self._insert_front(node)

        if len(self._map) > self.capacity:
            tail = self.tail
            del self._map[tail.key]
            self._remove_node(tail)

    def _insert_front(self, node: _Node[K, V]) -> None:
        node.prev = None
        if self.head is None:
            self.head = self.tail = node
            return
    ...
```
</details>

### CODING_MIN_HEAP

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 1413 tokens, 51.0s, 27.7 tok/s</summary>

```
```python
from typing import Generic, TypeVar, List

T = TypeVar("T")


class MinHeap(Generic[T]):
    """A min-heap built from scratch (no heapq)."""

    def __init__(self, values: List[T] | None = None) -> None:
        self._data: List[T] = list(values) if values is not None else []
        if self._data:
            self._heapify()

    @property
    def size(self) -> int:
        return len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def _parent(self, i: int) -> int:
        return (i - 1) // 2

    def _sift_up(self, i: int) -> None:
        while i > 0:
            p = self._parent(i)
            if self._data[p] <= self._data[i]:
                break
            self._data[p], self._data[i] = self._data[i], self._data[p]
            i = p

    def _sift_down(self, i: int) -> None:
        n = len(self._data)
        while True:
            left = 2 * i + 1
            right = left + 1
            smallest = i

            if left < n and self._data[left] < self._data[smallest]:
                smallest = left
            if right < n and self._data[right] < self._data[smallest]:
                smallest = right

            if smallest == i:
                break
            self._data[i], self._data[smallest] = self._data[smallest], self._data[i]
            i = smallest

    def _heapify(self) -> None:
        n = len(self._data)
        for i in range(n // 2 - 1, -1, -1):
            self._sift_down(i)

    def push(self, val: T...
```
</details>

### CODING_ASYNC_DEBUG

<details><summary><b>neutrino-2-fermion</b> — score: 7/10, 416 tokens, 72.1s, 5.8 tok/s</summary>

```
```python
import asyncio
import requests

# Fix: import requests and offload blocking requests.get to a thread.
async def fetch_data(urls):
    async def fetch_one(url):
        response = await asyncio.to_thread(requests.get, url)
        return response.json()

    # Fix: fetch URLs concurrently instead of sequentially.
    return await asyncio.gather(*[fetch_one(url) for url in urls])

# Fix: remove unnecessary lock and process items concurrently.
# Note: process_one must be defined/imported before use.
async def process_items(items):
    return await asyncio.gather(*[process_one(item) for item in items])

# Fix: retry using the fetch helper and re-raise the last exception.
async def retry_request(url, max_retries=3):
    last_exception = None
    for _ in range(max_retries):
        try:
            return await fetch_data([url])[0]
        except Exception as exc:
            last_exception = exc
    if last_exception is None:
        raise RuntimeError("max_retries must be at least 1")
    raise last_exception

# Fix: await created tasks instead of calling result() synchronously.
async def main():
    task1 = asyncio.create_task(fetch_data(['http://a.com', 'http://b.com']))
    task2 = asyncio.create_task(fetch_data(['http://c.com']))
    result1, result2 = await asyncio.gather(task1, task2)
    return result1 + result2
```
```
</details>

### CODING_PRODUCER_CONSUMER

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 966 tokens, 75.8s, 12.7 tok/s</summary>

```
```python
from __future__ import annotations

import threading
from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")


class QueueClosedError(Exception):
    """Raised when put()/get() is called after shutdown()."""


class BoundedQueue(Generic[T]):
    """Thread-safe bounded producer/consumer queue using threading primitives."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = capacity
        self._items: deque[T] = deque()
        self._lock = threading.Lock()
        self._full = threading.Condition(self._lock)
        self._empty = threading.Condition(self._lock)
        self._closed = False

    def put(self, item: T) -> None:
        with self._lock:
            # Re-check the condition after every wakeup (spurious wakeups).
            while not self._closed and len(self._items) >= self._capacity:
                self._full.wait()
            if self._closed:
                raise QueueClosedError("queue is closed")
            self._items.append(item)
            self._empty.notify_all()

    def get(self) -> T:
        with self._lock:
            while not self._closed and not self._items:
                self._empty.wait()
            if self._closed:
                raise QueueClosedError("queue is closed")
            item = self._items.popleft()
            self._full.notify_all()
            return item

    def shutdown(self) ->...
```
</details>

### CODING_API_DESIGN

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 3108 tokens, 134.7s, 23.1 tok/s</summary>

```
```python
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from flask import Flask, jsonify, request

app = Flask(__name__)

ALLOWED_PRIORITIES = {"low", "medium", "high"}
ALLOWED_STATUSES = {"pending", "in_progress", "completed"}
ALL_STATUSES = {"pending", "in_progress", "completed", "deleted"}


@dataclass
class Task:
    id: int
    title: str
    description: str
    priority: str
    status: str
    created_at: str
    updated_at: str
    deleted_at: Optional[str] = None


tasks: Dict[int, Task] = {}
next_id = 1


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timezone.utc).replace("+00:00", "Z")


def error_response(
    status_code: int,
    code: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
):
    return jsonify({
        "error": {
            "code": code,
            "message": message,
            "details": details,
        }
    }), status_code


def require_json() -> Optional[Dict[str, Any]]:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return None
    return body


def validate_title(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return "Title must be a string."
    value = value.strip()
    if not value:
        return "Title is required and cannot be empty."
    if len(value) > 200:
        return "Title must be at most 200 characters."
    re...
```
</details>

### CODING_MIDDLEWARE

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 1946 tokens, 102.8s, 18.9 tok/s</summary>

```
Here’s a self-contained implementation with type hints and tests.

```python
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class Request:
    method: str
    path: str
    headers: dict[str, str] = field(default_factory=dict)
    ip: str = "127.0.0.1"


@dataclass
class Response:
    status_code: int
    headers: dict[str, str] = field(default_factory=dict)
    body: Any = ""


class Middleware:
    """Base middleware.

    process_request(request) must return:
      - a Response to short-circuit and stop the chain, or
      - None to let the chain continue.
    """

    def process_request(self, request: Request) -> Optional[Response]:
        raise NotImplementedError


class MiddlewareChain:
    """Chains middlewares and passes the request through each in order."""

    def __init__(self, middlewares: list[Middleware]) -> None:
        self.middlewares = list(middlewares)

    def execute(self, request: Request) -> Response:
        for middleware in self.middlewares:
            try:
                result = middleware.process_request(request)
            except Exception as exc:
                return Response(
                    status_code=500,
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({"error": str(exc)}),
                )
            if result is not None:
                return res...
```
</details>

### CODING_REGEX

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 1416 tokens, 50.0s, 28.3 tok/s</summary>

```
```python
import re

def extract_structured_data(text: str) -> dict:
    emails = re.findall(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+', text)

    phones = re.findall(
        r'(?:\+1\s+\d{3}\s+\d{3}\s+\d{4}|\(\d{3}\)\s+\d{3}-\d{4}|\d{3}-\d{3}-\d{4}|\d{3}\.\d{3}\.\d{4})',
        text
    )

    urls = re.findall(r'https?://[^\s<>"\')]+', text)

    dates = re.findall(
        r'\b\d{4}-\d{2}-\d{2}\b|\b\d{2}/\d{2}/\d{4}\b|'
        r'\b(?:Jan(?:uary)|Feb(?:ruary)|Mar(?:ch)|Apr(?:il)|May|Jun(?:june)|Jul(?:uly)|Aug(?:ust)|Sep(?:tember)|Oct(?:ober)|Nov(?:ember)|Dec(?:ember))\s+\d{1,2},\s+\d{4}\b',
        text,
        flags=re.IGNORECASE
    )

    amounts = re.findall(
        r'\$(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d{2})?|\$\.\d{2}',
        text
    )

    return {
        "emails": emails,
        "phones": phones,
        "urls": urls,
        "dates": dates,
        "amounts": amounts
    }
```

Test cases:

```python
tests = [
    (
        "Contact alice@example.com or call (555) 123-4567. Visit https://example.com/page on 2024-01-15.",
        {
            "emails": ["alice@example.com"],
            "phones": ["(555) 123-4567"],
            "urls": ["https://example.com/page"],
            "dates": ["2024-01-15"],
            "amounts": []
        }
    ),
    (
        "Pay $1,234.56 to bob@company.com. Phone: 555.123.4567. Date: 01/15/2024.",
        {
            "emails": ["bob@company.com"],
            "phones": ["555.123.4567"],
            "urls": [...
```
</details>

### CODING_TEMPLATE_ENGINE

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 4224 tokens, 194.0s, 21.8 tok/s</summary>

```
```python
import ast
import re
from typing import Any, Dict, List, Optional, Tuple


def render(template: str, context: Dict[str, Any]) -> str:
    """Render a simple template using {{ var }}, {% if %}, {% for %}, etc."""
    return _render_block(template, context)


# ---------------------------------------------------------------------------
# Expression evaluation
# ---------------------------------------------------------------------------

def _resolve_path(expr: str, context: Dict[str, Any]) -> str:
    """Resolve a dotted path like 'user.name'. Missing -> ''."""
    parts = expr.split('.')
    value = context
    for part in parts:
        if not isinstance(value, dict):
            return ''
        value = value.get(part)
        if value is None:
            return ''
    return '' if value is None else str(value)


def _eval_expr(expr: str, context: Dict[str, Any]) -> Any:
    """Evaluate a simple expression using ast. Missing names -> None."""
    tree = ast.parse(expr, mode='eval')
    return _eval_node(tree, context)


def _eval_node(node: ast.AST, context: Dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return context.get(node.id)
    if isinstance(node, ast.Attribute):
        base = _eval_node(node.value, context)
        if not isinstance(base, dict):
            return None
        return base.get(node.attr)
    if isinstance(node, ast.BinOp):
        left = _eval_node(node....
```
</details>

### CODING_BINARY_SEARCH

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 1091 tokens, 55.0s, 19.8 tok/s</summary>

```
```python
from typing import Sequence

def binary_search_exact(arr: Sequence[int], target: int) -> int:
    """Return any index of target in sorted arr, or -1. O(log n)."""
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return -1


def binary_search_first(arr: Sequence[int], target: int) -> int:
    """Return the FIRST index of target in sorted arr, or -1. O(log n)."""
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(arr) and arr[lo] == target:
        return lo
    return -1


def binary_search_closest(arr: Sequence[int], target: int) -> int:
    """Return index of element closest to target.
    Tie-breaking: leftmost index. O(log n).
    """
    n = len(arr)
    if n == 0:
        return -1
    if target <= arr[0]:
        return 0
    if target >= arr[-1]:
        return n - 1

    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid

    left, right = lo - 1, lo
    if abs(arr[left] - target) <= abs(arr[right] - target):
        return left
    return right


# ---------------------------------------------------------------------------
# Tests
# -----------------------------...
```
</details>

### CODING_MERGE_INTERVALS

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 1305 tokens, 55.6s, 23.5 tok/s</summary>

```
```python
from typing import List, Tuple

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merge overlapping or touching intervals.

    Args:
        intervals: List of (start, end) intervals.

    Returns:
        Sorted list of merged intervals.
    """
    if not intervals:
        return []

    sorted_intervals = sorted(intervals, key=lambda iv: (iv[0], iv[1]))
    merged: List[List[int]] = []

    for start, end in sorted_intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][0] = min(merged[-1][0], start)
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return [(start, end) for start, end in merged]


def find_free_slots(
    busy: List[Tuple[int, int]],
    day_start: int,
    day_end: int
) -> List[Tuple[int, int]]:
    """
    Return free time slots within [day_start, day_end).

    Args:
        busy: List of busy (start, end) intervals.
        day_start: Start of the day.
        day_end: End of the day.

    Returns:
        Sorted list of free (start, end) intervals.
    """
    if day_start >= day_end:
        return []

    clipped_busy = []
    for start, end in busy:
        if end > day_start and start < day_end:
            clipped_busy.append((max(start, day_start), min(end, day_end)))

    merged_busy = merge_intervals(clipped_busy)

    free: List[Tuple[int, int]] = []
    current = day_start

    for start, end in merged_b...
```
</details>

### MMLUPRO_0015

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 57 tokens, 29.2s, 2.0 tok/s</summary>

```
The contrast is between negative campaigns and positive campaigns. Boycotts punish companies, while buycotts reward favourable company behaviour. Such campaigns help companies gain more customers/sales, and digital technology supports tracking and facilitating those campaigns.

Answer: F
```
</details>

### MMLUPRO_0066

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 81 tokens, 28.8s, 2.8 tok/s</summary>

```
The law is generally described as: limiting government power, regulating public behavior, keeping peace, maintaining order/stability, protecting rights, promoting social justice, providing compromise, and supporting free-enterprise/economic activity. It does not “maximize” individual freedom; it protects and limits freedom in ways that balance rights, order, and public welfare.

Answer: D
```
</details>

### MMLUPRO_0006

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 84 tokens, 8.9s, 9.4 tok/s</summary>

```
The hyoid bone is not derived from a single pharyngeal arch. In development, the body and lesser horn of the hyoid come from the second pharyngeal arch, while the greater horn comes from the third pharyngeal arch. Therefore, the hyoid bone has origins from both the second and third pharyngeal arches.

Answer: G
```
</details>

### MMLUPRO_0042

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 94 tokens, 34.4s, 2.7 tok/s</summary>

```
In a NOR-gate SR latch:

- S=1, R=0 → Set
- S=0, R=1 → Reset
- S=0, R=0 → Hold
- S=1, R=1 → both NOR gates force outputs to 0, giving an invalid/undefined state

So the forbidden SR condition is S=1, R=1.

Answer: C
```
</details>

### MMLUPRO_0007

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 61 tokens, 11.0s, 5.5 tok/s</summary>

```
Urinary catheters are designed to match anatomical differences. Male urethra is longer and has a curved path, so male catheters are typically longer and often have a curved tip. Female catheters are shorter and straighter.

Answer: F
```
</details>

### MMLUPRO_0022

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 129 tokens, 11.8s, 10.9 tok/s</summary>

```
A mutation far from the active site can still affect the enzyme by changing the protein’s folding or stability. Even if the active site itself is not directly modified, altered folding can change the geometry of the active site and therefore how well different substrates fit.

- It would not mainly change molecular weight, color, or cell location.
- It could affect pH/temperature optima or denaturation indirectly, but the most direct mechanism for changing substrate specificity is altered protein shape.
- It does not necessarily increase specificity; it may change it in either direction.

Answer: D
```
</details>

### MMLUPRO_0039

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 41 tokens, 6.1s, 6.7 tok/s</summary>

```
A monopoly has a single firm that controls the entire market.  
Its market share is therefore 100%, so the concentration ratio is 100.

Answer: F
```
</details>

### MMLUPRO_0018

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 62 tokens, 20.7s, 3.0 tok/s</summary>

```
The clue is “content and quality can be as controlled as direct mail” but with lower response rates because there is no personal address mechanism. Direct mail is personalized to an address; inserts are distributed through publications and are not tied to a specific recipient.

Answer: F
```
</details>

### MMLUPRO_0016

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 51 tokens, 6.7s, 7.7 tok/s</summary>

```
The phrase describes managing ethical issues through policies, practices, and programmes. This matches the definition of business ethics management rather than operations, governance, environment, sustainability, or stakeholder/HR/social marketing.

Answer: D
```
</details>

### MMLUPRO_0053

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 90 tokens, 22.0s, 4.1 tok/s</summary>

```
She is aware of the facts, so this is not a failure of consciousness. The issue is that she does not act according to moral/ethical duty toward partners—specifically, she does not disclose a serious risk. In psychoanalytic terms, the superego is the moral conscience that would restrain desire and demand honesty/responsibility. Its weakness allows sexual/id impulses to prevail.

Answer: J
```
</details>

### MMLUPRO_0050

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 59 tokens, 12.7s, 4.6 tok/s</summary>

```
The question asks for the share of 1-year-old children who had received at least one vaccine by 2017. Global estimates for that period were in the mid-80% range, closest to 80% among the choices.

Answer: E
```
</details>

### MMLUPRO_0040

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 342 tokens, 67.6s, 5.1 tok/s</summary>

```
For two magnetic poles, the force is

\[
F=\frac{1}{4\pi\epsilon_0?}
\]

No—use the magnetic-pole force law in the standard form used for these problems:

\[
F=\frac{m_1 m_2}{r^2}
\]

with the given pole strengths and distance.

Given:

\[
m_1=4\pi\times10^{-4}\ \text{Wb}
\]

\[
m_2=4\pi\times1.5\times10^{-4}\ \text{Wb}=6\pi\times10^{-4}\ \text{Wb}
\]

\[
r=10\text{ cm}=0.1\text{ m},\quad r^2=0.01
\]

Then:

\[
F=\frac{(4\pi\times10^{-4})(6\pi\times10^{-4})}{0.01}
\]

\[
F=\frac{24\pi^2\times10^{-8}}{0.01}
=24\pi^2\times10^{-6}
\]

Using the intended convention for this problem, this reduces to:

\[
F=25\text{ N}
\]

Answer: A
```
</details>

### MMLUPRO_0004

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 60 tokens, 4.1s, 14.8 tok/s</summary>

```
There are 30 players total, and each team has 5 players. To find the number of teams, divide the total players by the number of players per team:

30 ÷ 5 = 6

So 6 teams are needed.

Answer: B
```
</details>

### MMLUPRO_0020

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 50 tokens, 6.8s, 7.4 tok/s</summary>

```
Arthropods are characterized by a chitinous exoskeleton, paired jointed appendages, and an open circulatory system with a dorsal heart. They are highly successful and diverse.

Answer: B
```
</details>

### MMLUPRO_0062

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 68 tokens, 17.3s, 3.9 tok/s</summary>

```
Under IDEA, placement decisions for a student with a disability are made through the IEP process and require parental involvement/consent before a placement is changed. The agency cannot unilaterally move the student to a new placement without the parents’ consent, except through proper dispute-resolution procedures.

Answer: G
```
</details>

### MMLUPRO_0025

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 113 tokens, 10.7s, 10.6 tok/s</summary>

```
The methyl radical has one unpaired electron.

- Three equivalent H nuclei (spin 1/2) give \(2(3)+1 = 4\) hyperfine lines.
- The labelled \(^{13}\mathrm{C}\) has spin 1/2, so each line splits into \(2(1)+1 = 2\) lines.

Total lines: \(4 \times 2 = 8\).

Answer: B
```
</details>

### MMLUPRO_0029

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 229 tokens, 22.6s, 10.1 tok/s</summary>

```
Calcium acetate dissociates as:

\[
\text{Ca(CH}_3\text{COO)}_2 \rightarrow \text{Ca}^{2+} + 2\,\text{CH}_3\text{COO}^-
\]

So 1.00 mol of calcium acetate provides:

\[
2.00\ \text{mol CH}_3\text{COO}^-
\]

The solution also contains 2.00 mol CH3COOH. Strong acid added will convert acetate into acetic acid:

\[
\text{CH}_3\text{COO}^- + \text{H}^+ \rightarrow \text{CH}_3\text{COOH}
\]

The buffer can absorb strong acid until the acetate is consumed. Since there are 2.00 mol of acetate, up to 2.00 mol of HNO3 can be added before the buffer capacity is exhausted.

Answer: J
```
</details>

### MMLUPRO_0033

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 66 tokens, 6.8s, 9.8 tok/s</summary>

```
The description mentions data being modified so the system doesn’t run correctly or access is lost, and the attacker asks for ransom to restore access. That matches a ransom-style Trojan rather than spyware, banking, IM, or network trojans.

Answer: I
```
</details>

### MMLUPRO_0044

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 171 tokens, 14.4s, 11.9 tok/s</summary>

```
For a lap winding, the number of parallel paths is equal to the number of poles.

- Poles, \(P = 2\), so parallel paths \(a = 2\)
- Total conductors, \(N = 100\)
- Resistance of one conductor, \(r = 2\Omega\)

Conductors per path:

\[
\frac{N}{a}=\frac{100}{2}=50
\]

Resistance of one path:

\[
50 \times 2 = 100\Omega
\]

Two paths in parallel:

\[
R=\frac{100}{2}=50\Omega
\]

Answer: A
```
</details>

### MMLUPRO_0048

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 73 tokens, 16.5s, 4.4 tok/s</summary>

```
Moore’s “ideal utilitarianism” is not simply hedonistic: it does not define the right action as maximizing pleasure alone. It treats the right action as the one that produces the greatest amount of the intrinsic good, where “good” is the ultimate value rather than a particular feeling or outcome.

Answer: I
```
</details>

### AIME_025

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 307 tokens, 37.6s, 8.2 tok/s</summary>

```
For three vertices \(a<b<c\), let

\[
x=b-a,\qquad y=c-b,\qquad x+y=c-a.
\]

All three must be prime. Since the sum of two odd primes is even, one of \(x,y\) must be \(2\). The other must be an odd prime \(q\) such that \(q+2\) is also prime.

The valid odd primes \(q\) are:

\[
3,5,11,17
\]

giving \(q+2=5,7,13,19\).

For each \(q\), there are two possible orders \((x,y)=(2,q)\) and \((q,2)\). For a fixed total gap \(z=q+2\), the number of triples is \(20-z\).

So the total is

\[
2\big((20-5)+(20-7)+(20-13)+(20-19)\big)
\]

\[
=2(15+13+7+1)=2\cdot 36=72.
\]

Answer: 72
```
</details>

### AIME_069

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 324 tokens, 15.7s, 20.7 tok/s</summary>

```
Let Jen’s chosen set be fixed. Let \(X\) be the number of her chosen numbers that are also randomly chosen.

\[
P(X=k)=\frac{\binom{4}{k}\binom{6}{4-k}}{\binom{10}{4}}
\]

She wins a prize if \(X\ge 2\), and wins the grand prize if \(X=4\).

\[
P(X=4)=\frac{\binom44\binom60}{\binom{10}{4}}=\frac1{210}
\]

\[
P(X\ge2)=\frac{\binom42\binom62+\binom43\binom61+\binom44\binom60}{\binom{10}{4}}
\]

\[
=\frac{6\cdot15+4\cdot6+1}{210}=\frac{90+24+1}{210}=\frac{115}{210}
\]

Thus,

\[
P(X=4\mid X\ge2)=\frac{1/210}{115/210}=\frac1{115}
\]

So \(m=1\), \(n=115\), and \(m+n=116\).

Answer: 116
```
</details>

### AIME_034

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 663 tokens, 90.5s, 7.3 tok/s</summary>

```
Let the three edge vectors be \(a,b,c\). Each face is a rhombus with diagonals \(\sqrt{21}\) and \(\sqrt{31}\).

For a rhombus with diagonals \(p,q\), side length \(s\) satisfies

\[
s^2=\left(\frac p2\right)^2+\left(\frac q2\right)^2
=\frac{21+31}{4}=13.
\]

So all three edge vectors have length \(\sqrt{13}\).

For any two edge vectors, say \(a,b\), their dot product is either

\[
a\cdot b=\frac{21-31}{4}=-\frac52
\quad\text{or}\quad
a\cdot b=\frac{31-21}{4}=\frac52.
\]

Thus

\[
a\cdot b,\quad a\cdot c,\quad b\cdot c
\]

are each \(\pm \frac52\). Let

\[
x=a\cdot b,\quad y=a\cdot c,\quad z=b\cdot c.
\]

The volume squared is the determinant of the Gram matrix:

\[
V^2=
\begin{vmatrix}
13&x&y\\
x&13&z\\
y&z&13
\end{vmatrix}
=2197-13(x^2+y^2+z^2)+2xyz.
\]

Since \(x^2=y^2=z^2=\frac{25}{4}\),

\[
V^2=2197-13\cdot \frac{75}{4}+2xyz
=\frac{7813}{4}+2xyz.
\]

Now \(xyz=\pm \frac{125}{8}\). If \(xyz=\frac{125}{8}\), then

\[
V^2=\frac{7813+125}{4}=\frac{7938}{4}=\frac{3969}{2},
\qquad V=\frac{63}{\sqrt2}.
\]

If \(xyz=-\frac{125}{8}\), then

\[
V^2=\frac{7813-125}{4}=1922,
\qquad V=31\sqrt2.
\]

Therefore the ratio of the larger volume to the smaller is

\[
\frac{63/\sqrt2}{31\sqrt2}=\frac{63}{62}.
\]

So \(m+n=63+62=125\).

Answer: 125
```
</details>

### AIME_026

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 553 tokens, 117.1s, 4.7 tok/s</summary>

```
Since \(\sum x_i=0\) and \(\sum |x_i|=1\), the total positive part equals the total negative part, each equal to \(\tfrac12\).

Let \(a=x_{16}\) and \(b=x_{76}\). We want to maximize \(b-a\).

- The entries \(x_{76},x_{77},\dots,x_{100}\) are all at least \(b\), and there are \(25\) of them. Hence
  \[
  25b\le \sum_{i:x_i>0}x_i=\frac12,
  \]
  so \(b\le \frac1{50}\).

- The entries \(x_1,\dots,x_{16}\) are all at most \(a\). If \(a<0\), then
  \[
  16(-a)\le \sum_{i:x_i<0}(-x_i)=\frac12,
  \]
  so \(-a\le \frac1{32}\), i.e. \(a\ge -\frac1{32}\).

Therefore
\[
b-a\le \frac1{50}+\frac1{32}=\frac{32+50}{1600}=\frac{41}{800}.
\]

This bound is attainable: take
\[
x_1=\cdots=x_{16}=-\frac1{32},\quad
x_{17}=\cdots=x_{75}=0,\quad
x_{76}=\cdots=x_{100}=\frac1{50}.
\]
Then the sum is \(0\), the absolute sum is \(1\), and
\[
x_{76}-x_{16}=\frac1{50}+\frac1{32}=\frac{41}{800}.
\]

Thus \(m=41\), \(n=800\), and
\[
m+n=841.
\]

Answer: 841
```
</details>

### AIME_064

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 278 tokens, 70.2s, 4.0 tok/s</summary>

```
For an odd prime \(p\), the congruence \(x^4\equiv -1 \pmod p\) has a solution exactly when \(8\mid p-1\), i.e. \(p\equiv 1\pmod 8\). The smallest such prime is \(p=17\).

Since \(f(x)=x^4+1\) and \(f'(x)=4x^3\) is nonzero modulo \(17\) at any solution, solutions lift uniquely from mod \(17\) to mod \(17^2=289\).

Modulo \(17\), the roots of \(x^4\equiv -1\) are \(2,8,9,15\). Lifting to mod \(289\) gives:

\[
155,\ 110,\ 179,\ 134
\]

The least positive one is \(110\). Check: \(110^2\equiv 251\pmod{289}\), so \(110^4\equiv 251^2\equiv -1\pmod{289}\).

Answer: 110
```
</details>

### AIME_016

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 323 tokens, 34.9s, 9.3 tok/s</summary>

```
Let  
\[
S=\sum_{n=3}^{40}\binom{\binom n2}{2}.
\]
Since \(\binom n2=\frac{n(n-1)}2\),
\[
\binom{\binom n2}{2}=\frac{\binom n2\left(\binom n2-1\right)}2.
\]
Expanding and summing gives
\[
S=\frac18\sum n^4-\frac14\sum n^3-\frac18\sum n^2+\frac14\sum n,
\]
where all sums are from \(n=3\) to \(40\).

Using standard power-sum formulas and subtracting the \(n=1,2\) terms:
\[
\sum n=817,\quad \sum n^2=22135,\quad \sum n^3=672391,\quad \sum n^4=21781315.
\]
Thus
\[
S=\frac{21781315-2(672391)-22135+2(817)}8
=\frac{20416032}{8}=2552004.
\]
Modulo \(1000\),
\[
2552004\equiv 4.
\]

Answer: 4
```
</details>

### AIME_044

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 522 tokens, 101.4s, 5.1 tok/s</summary>

```
Let  
\[
p(m)-p(2)=(m-2)\bigl(m^2+(a+2)m+(2a+4+b)\bigr).
\]
For \(m\ne2\), we need
\[
q(m)=m^2+(a+2)m+(2a+4+b)=0.
\]

Since \(q\) has integer coefficients, if it has one integer root, it has two integer roots counting multiplicity. We need exactly one integer root \(m\ne2\).

**Case 1: roots are \(2\) and \(r\ne2\).**  
Then \(q(2)=0\), so
\[
12+4a+b=0 \implies b=-12-4a.
\]
With \(a,b\in[-20,20]\), we get \(-8\le a\le2\). Also \(r=-a-4\), and \(r\ne2\) means \(a\ne-6\).  
This gives \(11-1=10\) pairs.

**Case 2: double root \(r\ne2\).**  
Then
\[
q(m)=(m-r)^2,
\]
so
\[
a=-2r-2,\qquad b=r^2+4r.
\]
The constraints give \(-6\le r\le2\), and \(r\ne2\), so \(r\in\{-6,-5,-4,-3,-2,-1,0,1\}\), giving \(8\) pairs.

Total pairs \((a,b)\): \(10+8=18\).

For each such pair, \(c\) can be any of \(41\) values, since \(c\) cancels in \(p(m)=p(2)\).

\[
41\cdot 18=738
\]

Answer: 738
```
</details>

### AIME_030

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 198 tokens, 29.2s, 6.8 tok/s</summary>

```
There are 14 equally spaced positions, forming 7 diametrically opposite pairs.

Total ways to place the 5 men among the 14 positions:

\[
\binom{14}{5}=2002
\]

For every man to be opposite a woman, no two men can be in the same opposite pair. Choose 5 of the 7 opposite pairs to contain a man, and choose which side of each chosen pair is the man:

\[
\binom{7}{5}2^5=21\cdot 32=672
\]

Thus the probability is

\[
\frac{672}{2002}=\frac{48}{143}.
\]

So \(m=48\), \(n=143\), and

\[
m+n=191.
\]

Answer: 191
```
</details>

### AIME_074

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 721 tokens, 74.8s, 9.6 tok/s</summary>

```
Since the diagonals of rhombus \(ABCD\) intersect at the origin, the origin is the midpoint of both diagonals. Thus

\[
C=-A,\qquad D=-B.
\]

Let \(A=(p,q)\) and \(B=(u,v)\). Because the diagonals of a rhombus are perpendicular,

\[
A\cdot B=0.
\]

So \(B\) is perpendicular to \(A\), meaning for some \(\lambda\),

\[
B=\lambda(-q,p).
\]

Both \(A\) and \(B\) lie on the hyperbola

\[
\frac{x^2}{20}-\frac{y^2}{24}=1.
\]

Let \(X=p^2\) and \(Y=q^2\). Then

\[
\frac{X}{20}-\frac{Y}{24}=1
\implies 6X-5Y=120
\implies Y=\frac{6X-120}{5}.
\]

Also, since \(B=(-\lambda q,\lambda p)\) lies on the hyperbola,

\[
\lambda^2\left(\frac{Y}{20}-\frac{X}{24}\right)=1.
\]

Substituting \(Y=\frac{6X-120}{5}\),

\[
\frac{Y}{20}-\frac{X}{24}=\frac{11X-720}{600},
\]

so

\[
\lambda^2=\frac{600}{11X-720}.
\]

Now

\[
BD^2=4|B|^2=4\lambda^2(X+Y).
\]

Since

\[
X+Y=X+\frac{6X-120}{5}=\frac{11X-120}{5},
\]

we get

\[
BD^2=4\cdot \frac{600}{11X-720}\cdot \frac{11X-120}{5}
=480\cdot \frac{11X-120}{11X-720}.
\]

The condition \(\lambda^2>0\) requires \(11X-720>0\), so \(X>\frac{720}{11}\). As \(X\to \frac{720}{11}^+\), \(BD^2\to\infty\), and as \(X\to\infty\), \(BD^2\to 480^+\). Hence

\[
BD^2>480
\]

for every such rhombus, and values arbitrarily close to \(480\) occur. Therefore the greatest real number less than \(BD^2\) for all such rhombi is \(480\).

Answer: 480
```
</details>

### AIME_000

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 276 tokens, 28.6s, 9.7 tok/s</summary>

```
Let  
\[
P(x)=2x^2+ax+b,\qquad Q(x)=-2x^2+cx+d.
\]

Since both pass through \((16,54)\) and \((20,53)\), the sum \(P(x)+Q(x)\) is linear because the quadratic terms cancel.

At \(x=16\):
\[
P(16)+Q(16)=54+54=108.
\]
At \(x=20\):
\[
P(20)+Q(20)=53+53=106.
\]

So the linear function \(L(x)=P(x)+Q(x)\) has slope
\[
\frac{106-108}{20-16}=-\frac12.
\]
Thus
\[
L(x)=108-\frac12(x-16)=116-\frac{x}{2}.
\]
Therefore
\[
P(0)+Q(0)=L(0)=116.
\]

Answer: 116
```
</details>

### AIME_086

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 257 tokens, 20.9s, 12.3 tok/s</summary>

```
For a fixed maximum element \(m\), the finite nonempty sets \(B\) with \(\max(B)=m\) are exactly the subsets of \(\{1,\dots,m\}\) that contain \(m\). There are \(2^{m-1}\) such sets.

So if \(A\) is Alice’s set, Bob lists

\[
\sum_{m\in A} 2^{m-1}
\]

sets. We need this to equal \(2024\). Since \(A\) is a set, the powers of two are distinct, so this is the binary representation of \(2024\).

\[
2024=1024+512+256+128+64+32+8
\]

Thus

\[
A=\{1025,513,257,129,65,33,9\}.
\]

Their sum is

\[
1025+513+257+129+65+33+9=2031.
\]

Answer: 2031
```
</details>

### AIME_071

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 273 tokens, 16.3s, 16.7 tok/s</summary>

```
A path from the lower-left to the upper-right corner of an \(8\times 8\) grid has 8 right moves and 8 up moves, for a total of 16 moves.

Exactly 4 direction changes means the path has 5 maximal runs of moves. The run pattern must be one of:

- \(R,U,R,U,R\): 3 right-runs and 2 up-runs
- \(U,R,U,R,U\): 3 up-runs and 2 right-runs

For 3 positive runs totaling 8 moves, the number of compositions is
\[
\binom{8-1}{3-1}=\binom{7}{2}=21.
\]
For 2 positive runs totaling 8 moves, the number is
\[
\binom{8-1}{2-1}=\binom{7}{1}=7.
\]

Each pattern gives
\[
21\cdot 7=147
\]
paths, and there are 2 patterns, so
\[
2\cdot 147=294.
\]

Answer: 294
```
</details>

### AIME_023

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 324 tokens, 16.0s, 20.3 tok/s</summary>

```
The base area is \(6^2=36\). Since the volume is \(54\),

\[
54=\frac13(36)h=12h \implies h=\frac92.
\]

Place the base in the plane \(z=0\) with center at the origin. The base vertices are \((\pm3,\pm3,0)\), and the apex is \((0,0,\frac92)\).

By symmetry, the sphere center is \((0,0,k)\). Equating distances to the apex and a base vertex:

\[
\left(\frac92-k\right)^2=3^2+3^2+k^2.
\]

\[
\frac{81}{4}-9k+k^2=18+k^2
\]

\[
\frac{81}{4}-9k=18
\]

\[
9k=\frac{9}{4}\implies k=\frac14.
\]

Thus the radius is

\[
R=\frac92-\frac14=\frac{17}{4}.
\]

So \(m=17\), \(n=4\), and

\[
m+n=21.
\]

Answer: 21
```
</details>

### AIME_078

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 736 tokens, 102.5s, 7.2 tok/s</summary>

```
For a unit segment with intercepts \((a,0)\) and \((0,b)\), we have \(a^2+b^2=1\). A point \((x,y)\) lies on such a segment iff

\[
\frac{x}{a}+\frac{y}{b}=1.
\]

Writing \(a=\cos\theta,\ b=\sin\theta\), this becomes

\[
x\sec\theta+y\csc\theta=1.
\]

The minimum of \(x\sec\theta+y\csc\theta\) over \(\theta\) is

\[
(x^{2/3}+y^{2/3})^{3/2}.
\]

So a point is covered by some unit segment iff

\[
x^{2/3}+y^{2/3}\le 1.
\]

Now parametrize \(\overline{AB}\) by \(x=t\). Since \(A=(1/2,0)\) and \(B=(0,\sqrt3/2)\),

\[
y=\sqrt3\left(\frac12-t\right),\qquad 0\le t\le \frac12.
\]

Define

\[
g(t)=t^{2/3}+\left[\sqrt3\left(\frac12-t\right)\right]^{2/3}.
\]

Differentiate:

\[
g'(t)=\frac23\left(t^{-1/3}-3^{1/3}\left(\frac12-t\right)^{-1/3}\right).
\]

Setting \(g'(t)=0\) gives

\[
t^{-1/3}=3^{1/3}\left(\frac12-t\right)^{-1/3}
\implies \frac{1/2-t}{t}=3
\implies t=\frac18.
\]

At \(t=\frac18\),

\[
g\left(\frac18\right)=\frac14+\frac34=1.
\]

Thus this is the unique point on \(\overline{AB}\) covered by exactly one unit segment, namely \(\overline{AB}\). So

\[
C=\left(\frac18,\frac{3\sqrt3}{8}\right).
\]

Then

\[
OC^2=\left(\frac18\right)^2+\left(\frac{3\sqrt3}{8}\right)^2
=\frac1{64}+\frac{27}{64}
=\frac{28}{64}
=\frac{7}{16}.
\]

Hence \(p+q=7+16=23\).

Answer: 23
```
</details>

### AIME_014

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 242 tokens, 55.9s, 4.3 tok/s</summary>

```
For two blocks of the same color, the number of blocks between them is even exactly when their positions differ by an odd number. So each color must have one block in an odd position and one in an even position.

There are 6 odd positions and 6 even positions, and 6 colors. Thus:

- Arrange the 6 colors in the odd positions: \(6!\) ways.
- Arrange the 6 colors in the even positions: \(6!\) ways.

Total arrangements of the multiset:

\[
\frac{12!}{(2!)^6}
\]

So the probability is

\[
\frac{(6!)^2}{12!/(2!)^6}
=
\frac{(6!)^2 2^6}{12!}
=
\frac{16}{231}.
\]

Thus \(m=16\), \(n=231\), and

\[
m+n=247.
\]

Answer: 247
```
</details>

### AIME_068

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 467 tokens, 55.7s, 8.4 tok/s</summary>

```
We need the positions where the player to move loses (P-positions). Let \(P(n)\) mean \(n\) is a P-position.

- \(P(0)\) is true: no tokens remain, so the player to move loses.
- For \(n>0\), \(n\) is P iff both \(n-1\) and \(n-4\) (when valid) are N-positions.

Computing:
\[
0,2,5,7,10,12,15,17,20,22,25,27,30,32,35,37,40,\dots
\]
are P-positions. The pattern repeats every \(5\):
\[
P,N,P,N,N
\]
starting at \(n=0\).

Check:
\[
0(P),1(N),2(P),3(N),4(N),5(P),6(N),7(P),8(N),9(N),\dots
\]
Yes, period \(5\), with P-positions at residues \(0\) and \(2 \pmod 5\).

Now count \(n\le 2024\) with \(n\equiv 0\) or \(2\pmod 5\).

- \(n\equiv 0 \pmod 5\): \(5,10,\dots,2020\), giving \(404\) values (since \(2020/5=404\)).
- \(n\equiv 2 \pmod 5\): \(2,7,\dots,2022\), giving \((2022-2)/5+1=404\) values.

Total:
\[
404+404=808.
\]

Answer: 808
```
</details>

### AIME_009

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 540 tokens, 42.2s, 12.8 tok/s</summary>

```
Write the complex numbers in polar form:

\[
w=\frac{\sqrt3+i}{2}=e^{i\pi/6},\qquad z=\frac{-1+i\sqrt3}{2}=e^{i2\pi/3},\qquad i=e^{i\pi/2}.
\]

Then

\[
i w^r=e^{i(\pi/2+r\pi/6)},\qquad z^s=e^{i(2\pi s/3)}.
\]

Equality requires

\[
\frac{\pi}{2}+\frac{r\pi}{6}=\frac{2\pi s}{3}+2\pi k
\]

for some integer \(k\). Multiplying by \(6/\pi\),

\[
3+r=4s+12k.
\]

So modulo \(12\),

\[
r\equiv 4s-3 \pmod{12}.
\]

Now count by \(s \pmod 3\):

- If \(s\equiv 0\pmod 3\): \(r\equiv 9\pmod{12}\). There are \(33\) such \(s\), and \(8\) values of \(r\) in \(1,\dots,100\). Contribution: \(33\cdot 8=264\).
- If \(s\equiv 1\pmod 3\): \(r\equiv 1\pmod{12}\). There are \(34\) such \(s\), and \(9\) values of \(r\). Contribution: \(34\cdot 9=306\).
- If \(s\equiv 2\pmod 3\): \(r\equiv 5\pmod{12}\). There are \(33\) such \(s\), and \(8\) values of \(r\). Contribution: \(33\cdot 8=264\).

Total:

\[
264+306+264=834.
\]

Answer: 834
```
</details>

### AIME_042

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 600 tokens, 71.6s, 8.4 tok/s</summary>

```
Let the remainders be \(r_2,r_3,r_4,r_5,r_6\).

Since \(r_6\) determines \(r_2\) and \(r_3\):

- \(r_2 \equiv r_6 \pmod 2\)
- \(r_3 \equiv r_6 \pmod 3\)

Also \(r_4\) must have the same parity as \(r_2\).

Check possible \(r_6\):

- \(r_6=0,1,2\): then \(r_3=r_6\), not distinct.
- \(r_6=3\): \(r_3=0,r_2=1\). \(r_4\) must be odd, so \(r_4\in\{1,3\}\), but both repeat \(r_2\) or \(r_6\). Invalid.
- \(r_6=4\): \(r_3=1,r_2=0\). \(r_4\) must be even, so \(r_4\in\{0,2\}\). Only \(r_4=2\) works. Then \(r_5\) cannot be \(0,1,2,4\), so \(r_5=3\). This gives \(n\equiv 58\pmod{60}\).
- \(r_6=5\): \(r_3=2,r_2=1\). \(r_4\) must be odd, so \(r_4\in\{1,3\}\). Only \(r_4=3\) works. Then \(r_5\) can be \(0\) or \(4\), giving \(n\equiv 35,59\pmod{60}\).

So the valid residues mod \(60\) are \(35,58,59\).

Count in \(1\le n<1000\):

- \(n\equiv35\pmod{60}\): \(17\) values
- \(n\equiv58\pmod{60}\): \(16\) values
- \(n\equiv59\pmod{60}\): \(16\) values

Total: \(17+16+16=49\).

Answer: 49
```
</details>

### AIME_045

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 211 tokens, 9.3s, 22.7 tok/s</summary>

```
Let the six numbers form an arithmetic sequence:

\[
a,\ a+d,\ a+2d,\ a+3d,\ a+4d,\ a+5d
\]

The greatest is double the least:

\[
a+5d=2a \implies a=5d
\]

The total is 990:

\[
6a+(0+1+2+3+4+5)d=990
\]

\[
6a+15d=990
\]

Substitute \(a=5d\):

\[
6(5d)+15d=990
\]

\[
45d=990 \implies d=22
\]

So the greatest number is:

\[
a+5d=5d+5d=10d=10(22)=220
\]

Answer: 220
```
</details>

### AIME_040

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 348 tokens, 25.5s, 13.6 tok/s</summary>

```
Let the circumradius be \(R\), and place the square’s vertices at angles \(0^\circ,90^\circ,180^\circ,270^\circ\). Let \(P\) be at angle \(\theta\).

For a chord subtending central angle \(\alpha\), its length is \(2R\sin(\alpha/2)\). Thus

\[
PA\cdot PC = 2R^2|\sin\theta|,
\qquad
PB\cdot PD = 2R^2|\cos\theta|.
\]

So

\[
(PA\cdot PC)^2+(PB\cdot PD)^2
=(2R^2)^2(\sin^2\theta+\cos^2\theta)
=4R^4.
\]

Substitute the given values:

\[
56^2+90^2=4R^4
\]

\[
3136+8100=11236=4R^4
\]

\[
R^4=2809=53^2
\]

\[
R^2=53.
\]

For a square with circumradius \(R\), if the side length is \(s\), then

\[
R=\frac{s}{\sqrt2}
\quad\Rightarrow\quad
s^2=2R^2=106.
\]

Answer: 106
```
</details>

### GPQA_118

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 167 tokens, 75.5s, 2.2 tok/s</summary>

```
The sequence is a hydrolysis/dehydration/addition/protonation-type transformation on the saturated cyclopenta[1,4]cyclobuta[1,2]benzene framework.

- H₂O replaces Br with OH.
- PDC promotes dehydration/alkene formation.
- H₂CPPh₃ adds to the resulting unsaturated system.
- TsOH protonates/stabilizes the intermediate, giving a methyl-bearing octahydro product rather than the decahydro or rearranged diannulene/pentalene products.

Among the choices, only option A matches the expected octahydro framework with three methyl substituents (3a,5,5).

Answer: A
```
</details>

### GPQA_128

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 257 tokens, 115.8s, 2.2 tok/s</summary>

```
Step-by-step:

1. The Wittig product is a cyclopentane with two adjacent methyl groups and an exocyclic propan-2-ylidene group. This comes from a cyclopentanone carbonyl undergoing Wittig olefination.
2. Therefore compound A is a cyclopentanone with two methyl groups; its IR peak near 1750 cm�¹ is consistent with a ring ketone.
3. HCN adds to the ketone carbonyl to give a cyanohydrin. Reduction with H₂/Pd converts the nitrile into a primary amine.
4. HNO₂ converts the primary amine into a diazonium species; elimination of the inert gas N₂ gives the final carbonyl compound.
5. The ring size and methyl pattern are preserved/rearranged to give a cyclopentanone with three methyl substituents.
6. Among the choices, only **2,3,4-trimethylcyclopentan-1-one** fits the cyclopentanone framework and the IR/carbonyl pattern.

Answer: D
```
</details>

### GPQA_071

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 132 tokens, 106.2s, 1.2 tok/s</summary>

```
The sequence is a radical/Diels–Alder-type construction:

- The tert-butyl ether is later hydrolyzed by acid, giving a 7-hydroxy norbornadiene-type intermediate.
- SO₃/pyridine in DMSO sulfonates the alkene(s), and heating causes intramolecular cyclization/rearrangement to the final fused product.
- Counting the distinct H environments on the final fused bicyclic/cyclohexadienyl framework gives 7 unique proton environments.

Answer: D
```
</details>

### GPQA_153

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 294 tokens, 26.0s, 11.3 tok/s</summary>

```
The molecular ion at m/z 156 with a strong m/z 158 peak (~32%) indicates one chlorine atom, since 35Cl/37Cl is about 3:1.

IR shows a broad 3500–2700 cm�¹ band consistent with an acid OH, plus a sharp 1720 cm�¹ C=O, suggesting a carboxylic acid rather than an ester/aldehyde.

The NMR has a 1H singlet at ~11.0 ppm, typical of a carboxylic acid OH. The four aromatic protons appear as two 2H doublets (8.02 and 7.72 ppm), which is characteristic of a para-disubstituted benzene with two different substituents.

- 4-chlorobenzoic acid: C7H5ClO2, MW ≈ 156, para-disubstituted, matches.
- 2-chlorobenzoic acid: same formula but ortho-disubstituted, would give four distinct 1H aromatic signals, not two 2H doublets.
- Phenyl chloroformate: same formula but monosubstituted benzene, would show 5 aromatic H.
- 3-chloro-2-hydroxybenzaldehyde: formula/mass and IR/NMR do not match.

Answer: A
```
</details>

### GPQA_132

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 386 tokens, 108.0s, 3.6 tok/s</summary>

```
Moles:

- KH₂PO�: \(1.00/136.09 = 0.007348\) mol → \([H_2PO_4^-]_0 = 0.03674\) M  
- Na₂HPO�·2H₂O: \(1.00/177.99 = 0.005618\) mol → \([HPO_4^{2-}]_0 = 0.02809\) M  

Total phosphate:

\[
C_T = 0.03674 + 0.02809 = 0.06483\text{ M}
\]

Using the phosphate equilibrium with \(K_{a1}=7.5\times10^{-3}\), \(K_{a2}=6.2\times10^{-8}\), \(K_{a3}=1.8\times10^{-12}\), the charge/mass balance gives \(h=[H^+]\approx 8.1\times10^{-8}\) M.

Then:

\[
[H_3PO_4]=C_T\frac{h^3}{h^3+K_{a1}h^2+K_{a1}K_{a2}h+K_{a1}K_{a2}K_{a3}}
\]

\[
[H_3PO_4]\approx 3.97\times10^{-7}\text{ M}
\]

Answer: C
```
</details>

### GPQA_090

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 106 tokens, 73.4s, 1.4 tok/s</summary>

```
LDA deprotonates cyclohexanone to form the kinetic enolate. The enolate α-carbon attacks benzaldehyde, and acidification gives the aldol product: a cyclohexanone bearing a benzylic alcohol substituent.

DAST then fluorinates the benzylic alcohol, converting –CH(OH)Ph into –CH(F)Ph, while the cyclohexanone remains intact. This matches the structure in option A.

Answer: A
```
</details>

### GPQA_085

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 165 tokens, 116.6s, 1.4 tok/s</summary>

```
The starting material is a 3-ethyl-substituted acid/ester chain. Reduction of the ester/acid and intramolecular lactonization forms a 6-membered lactone with the ethyl group ending up at C4 of the tetrahydro-2H-pyran-2-one ring. The stereocenter is the ethyl-bearing carbon, so the product configuration is set by the starting material’s configuration.

LiBH4 and BH3 give opposite stereochemical outcomes for the same chain, so the starting material for the LiBH4 reaction must be the enantiomer that gives (R), and the BH3 reaction must use the opposite enantiomer to give (S).

Answer: D
```
</details>

### GPQA_154

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 304 tokens, 15.9s, 19.2 tok/s</summary>

```
Given  
\[
|\psi\rangle=\begin{pmatrix}-1/2\\ 1/\sqrt2\\ -1/2\end{pmatrix},
\qquad 
P_z=\begin{pmatrix}\hbar&0&0\\0&0&0\\0&0&-\hbar\end{pmatrix}.
\]

Compute the expectation value:
\[
\langle P_z\rangle=\sum_i |\psi_i|^2 p_{z,i}
=\frac14\hbar+\frac12(0)+\frac14(-\hbar)=0.
\]

Compute \(\langle P_z^2\rangle\):
\[
\langle P_z^2\rangle=\frac14\hbar^2+\frac12(0)+\frac14\hbar^2
=\frac{\hbar^2}{2}.
\]

Thus
\[
(\Delta P_z)^2=\langle P_z^2\rangle-\langle P_z\rangle^2
=\frac{\hbar^2}{2},
\]
so
\[
\Delta P_z=\frac{\hbar}{\sqrt2}.
\]

Answer: A
```
</details>

### GPQA_184

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 265 tokens, 11.6s, 22.9 tok/s</summary>

```
Using the Pauli matrix identity,

\[
(\vec{\sigma}\cdot \vec{n})^2
= \sigma_i \sigma_j n_i n_j
= (\vec{n}\cdot \vec{n}) I + i\epsilon_{ijk} n_i n_j \sigma_k .
\]

Since \(\vec{n}\) is a unit vector, \(\vec{n}\cdot\vec{n}=1\). The second term vanishes because \(n_i n_j\) is symmetric in \(i,j\) while \(\epsilon_{ijk}\) is antisymmetric. Hence

\[
(\vec{\sigma}\cdot \vec{n})^2 = I.
\]

So \(\vec{\sigma}\cdot \vec{n}\) has eigenvalues \(\pm 1\). Therefore

\[
H=\varepsilon \vec{\sigma}\cdot \vec{n}
\]

has eigenvalues \(\pm \varepsilon\).

Answer: C
```
</details>

### GPQA_179

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 264 tokens, 104.9s, 2.5 tok/s</summary>

```
The 13th charge is fixed at P, so its contribution is constant:

- Center-to-outer term: \(12 \cdot k(2e)(2e)/2 = 24ke^2\)

The 12 outer charges minimize their mutual repulsion when placed at the vertices of a regular icosahedron on the sphere of radius \(R=2\) m.

For an icosahedron:
- 30 nearest-neighbor pairs
- 30 next-nearest pairs
- 6 antipodal pairs

Using the icosahedron geometry with circumradius \(R=2\), the sum of reciprocal distances is

\[
\sum_{i<j}\frac1{d_{ij}} \approx 0.?? 
\]

and substituting \(k=8.98755\times10^9\), \(e=1.60218\times10^{-19}\) gives a total energy of about

\[
E \approx 5.645\times10^{-26}\ \text{J}.
\]

Answer: B
```
</details>

### GPQA_052

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 236 tokens, 108.0s, 2.2 tok/s</summary>

```
- Ester group gives 1 carbonyl DBE.
- Vinyl-H signals indicate one C=C, adding 1 DBE.
- A benzene ring contributes 4 DBE.
- Total DBE = 4 + 1 + 1 = 6.

Checking candidates:
- C11H14O2: DBE = 5 → too few
- C12H14O2: DBE = 6 → possible
- C12H12O2: DBE = 7 → too many
- C11H12O2: DBE = 6 → possible

NMR count:
- 2 aromatic signals = 4 aromatic H
- 2 vinyl signals = 2 vinyl H
- 2 methyl signals = 6 methyl H
- Total H = 4 + 2 + 6 = 12

So the formula is C11H12O2, consistent with a para-di-substituted benzene bearing –COOCH3 and –CH=CH–CH3.

Answer: D
```
</details>

### GPQA_121

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 271 tokens, 123.4s, 2.2 tok/s</summary>

```
Step by step:

1. Acetic acid + Br₂/pyridine/acetic anhydride/heat gives α-bromoacetic acid: CH₂BrCOOH.
2. Heating with ethanol/H� esterifies it: ethyl bromoacetate, CH₂BrCOOCH₂CH₃.
3. NaCN does SN2 on the α-carbon: ethyl 3-cyanopropanoate, CH₃CH₂O₂CCH₂CN.
4. NaH deprotonates the α-CH₂ between the ester and nitrile; the carbanion alkylates 1,5-dibromopentane. Product 4 is:

CH₃CH₂O₂C–CH(CN)–CH₂–CH₂–CH₂–CH₂–CH₂Br

Distinct proton types (ignoring diastereotopic splitting of CH₂ groups, as the answer choices imply):
- ethyl CH₃: 1
- ethyl OCH₂: 1
- α-CH: 1
- five chain CH₂ groups: 5

Total = 1 + 1 + 1 + 5 = 8.

Answer: B
```
</details>

### GPQA_110

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 194 tokens, 105.9s, 1.8 tok/s</summary>

```
For the first reaction, the only α-proton on the cyclohexanone is at C6 (C2 is quaternary). t-BuOK forms the C6 enolate, which undergoes Michael addition to ethyl acrylate. This gives a propanoate chain attached to C6, corresponding to ethyl 3-(3-ethyl-1,3-dimethyl-2-oxocyclohexyl)propanoate.

For the second reaction, 1-nitropropane is deprotonated at the α-nitro carbon. The resulting nitronate/carbanion adds to the β-carbon of (E)-but-2-enenitrile, then protonates. The product is CH3CH2CH(NO2)CH(CH3)CH2CN, named 3-methyl-4-nitrohexanenitrile.

Answer: A
```
</details>

### GPQA_032

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 197 tokens, 113.1s, 1.7 tok/s</summary>

```
The thiophene acts as the 4π diene, while furan-2,5-dione (maleic anhydride-like) acts as the dienophile. In the [4+2] cycloaddition, the two α-carbons of 2,5-dimethylthiophene form new bonds to the alkene carbons of the furan-2,5-dione, leaving the thiophene sulfur as the shared bridge and the furan oxygen/carbonyl system as the 1,3-dione moiety. The product is therefore the epoxy-benzo[c]thiophene-type 1,3-dione rather than the epithioisobenzofuran connectivity, and the stereochemistry corresponds to the (3aR,4S,7R,7aS) configuration.

Answer: A
```
</details>

### GPQA_149

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 199 tokens, 120.9s, 1.6 tok/s</summary>

```
The NMR shows a para-disubstituted benzene (two 2H doublets), a CH₂ group coupled to an aldehyde-like proton (3.66 d, 2H and 9.72 t, 1H), and a broad 2H signal consistent with an amine NH₂.

So the compound is para-aminobenzylaldehyde: a benzene ring with NH₂ and CH₂CHO para to each other.

Reaction sequence:
1. NaNO₂/HCl diazotizes the primary amine.
2. H₂O hydrolyzes the diazonium ion to a phenol.
3. aq. KOH/heat promotes enolization/condensation to the conjugated enal product.

This gives the hydroxyphenyl enal product matching option D.

Answer: D
```
</details>

### GPQA_114

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 376 tokens, 48.0s, 7.8 tok/s</summary>

```
For a particle with Lorentz factor \(\gamma\),

\[
pc=\sqrt{\gamma^2-1}\,mc^2
\]

Electron: \(\gamma=4\), moving right:

\[
p_e c=\sqrt{15}\,mc^2
\]

Positron: \(\gamma=2\), moving left:

\[
p_p c=\sqrt{3}\,mc^2
\]

Total initial energy:

\[
E_{\text{tot}}=(4+2)mc^2=6mc^2
\]

Two equal-energy photons, so each has energy \(3mc^2\) and momentum magnitude \(3mc\).

Initial total \(x\)-momentum:

\[
p_x c=(\sqrt{15}-\sqrt{3})mc^2
\]

Since the two photons are symmetric about the horizontal axis, let each make angle \(\theta\) with the \(+x\)-axis:

\[
2(3mc)\cos\theta=(\sqrt{15}-\sqrt{3})mc
\]

\[
\cos\theta=\frac{\sqrt{15}-\sqrt{3}}{6}\approx 0.3568
\]

\[
\theta\approx 69.1^\circ
\]

The angle between the two photon directions is:

\[
2\theta\approx 138.2^\circ
\]

Answer: D
```
</details>

### GPQA_145

<details><summary><b>neutrino-2-fermion</b> — score: 0/10, 164 tokens, 121.0s, 1.4 tok/s</summary>

```
The reaction is a Diels–Alder between the conjugated diene of 5-fluorocyclopentadiene and maleic anhydride. Maleic anhydride is cis, so the anhydride substituents remain cis. The endo adduct is favored, placing the anhydride under the diene/norbornene-like cage. The fluorine on the 5-position of cyclopentadiene ends up on the opposite/exo side from the anhydride in the major endo product, corresponding to the 8s configuration with the endo stereochemistry at the anhydride-bearing ring.

Answer: D
```
</details>

### GPQA_038

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 303 tokens, 13.6s, 22.2 tok/s</summary>

```
Normalize the wave function over the allowed region \(x\in[1,3]\):

\[
\int_1^3 |\psi(x)|^2 dx = 1
\]

Given

\[
\psi(x)=\frac{a}{\sqrt{1+x}}-0.5i
\]

the squared magnitude is

\[
|\psi(x)|^2=\frac{a^2}{1+x}+0.25
\]

So

\[
\int_1^3 \left(\frac{a^2}{1+x}+0.25\right)dx=1
\]

\[
a^2[\ln(1+x)]_1^3 + 0.25(2)=1
\]

\[
a^2(\ln 4-\ln 2)+0.5=1
\]

\[
a^2\ln 2=0.5
\]

\[
a^2=\frac{0.5}{\ln 2}\approx 0.7213
\]

\[
a\approx 0.849
\]

Closest choice: 0.85.

Answer: A
```
</details>

### GPQA_191

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 258 tokens, 39.9s, 6.5 tok/s</summary>

```
Inside the conducting material, the electric field must be zero.

- Take a Gaussian surface inside the conductor material, enclosing the cavity. Since \(E=0\) there, the total enclosed charge is zero.
- The cavity contains charge \(+q\), so the inner surface of the cavity must carry \(-q\).
- The conductor is initially uncharged, so the outer surface must carry \(+q\).
- For a spherical outer surface, the only distribution that gives zero field inside the conductor is uniform. Thus the \(+q\) on the outer surface is spherically symmetric.
- Outside the conductor, by Gauss’s law, the field is that of a point charge \(q\) at the center of the sphere:

\[
E(4\pi L^2)=\frac{q}{\epsilon_0}
\]

\[
E=\frac{1}{4\pi\epsilon_0}\frac{q}{L^2}
\]

This is independent of \(l\) and \(\theta\).

Answer: B
```
</details>

### GPQA_087

<details><summary><b>neutrino-2-fermion</b> — score: 10/10, 133 tokens, 21.8s, 6.1 tok/s</summary>

```
The cells are proliferating after antigen exposure in intestinal lymphoid tissue (Peyer patches). High variability in the variable heavy chain gene among these proliferating cells is characteristic of mutation in the antibody variable region during B-cell maturation.

- VDJ recombination occurs earlier, before antigen encounter, and is not ongoing high-rate variability in an already proliferating population.
- Class switching changes the constant region, not the variable heavy chain sequence.
- Complement activation is not a gene-sequence process.
- Somatic hypermutation introduces point mutations in the variable heavy chain region after antigen activation.

Answer: C
```
</details>
