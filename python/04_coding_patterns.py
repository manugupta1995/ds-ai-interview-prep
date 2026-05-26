"""
20 Python Coding Patterns for DS/ML Interviews
Run this file to verify all solutions: python 04_coding_patterns.py
"""

# ── 1. Deduplicate a list preserving order ───────────────────────────────────
def deduplicate(lst):
    seen = set()
    return [x for x in lst if not (x in seen or seen.add(x))]

assert deduplicate([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]


# ── 2. Flatten nested list ───────────────────────────────────────────────────
def flatten_list(nested):
    result = []
    for item in nested:
        if isinstance(item, list):
            result.extend(flatten_list(item))
        else:
            result.append(item)
    return result

assert flatten_list([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]


# ── 3. Chunk a list into batches ─────────────────────────────────────────────
def chunk(lst, size):
    return [lst[i:i+size] for i in range(0, len(lst), size)]

assert chunk([1,2,3,4,5], 2) == [[1,2],[3,4],[5]]


# ── 4. Most frequent element ─────────────────────────────────────────────────
from collections import Counter

def most_frequent(lst):
    return Counter(lst).most_common(1)[0][0]

assert most_frequent([1, 2, 2, 3, 3, 3]) == 3


# ── 5. Merge two sorted lists ────────────────────────────────────────────────
def merge_sorted(a, b):
    result, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            result.append(a[i]); i += 1
        else:
            result.append(b[j]); j += 1
    return result + a[i:] + b[j:]

assert merge_sorted([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]


# ── 6. Running average (streaming data) ─────────────────────────────────────
def running_average(values):
    avg, result = 0, []
    for i, v in enumerate(values, 1):
        avg += (v - avg) / i      # Welford's online algorithm
        result.append(round(avg, 4))
    return result

assert running_average([1, 2, 3, 4]) == [1.0, 1.5, 2.0, 2.5]


# ── 7. Transpose a matrix ────────────────────────────────────────────────────
def transpose(matrix):
    return [list(row) for row in zip(*matrix)]

assert transpose([[1,2,3],[4,5,6]]) == [[1,4],[2,5],[3,6]]


# ── 8. Count word frequency in text ─────────────────────────────────────────
def word_freq(text):
    return dict(Counter(text.lower().split()))

assert word_freq("the cat sat the mat")["the"] == 2


# ── 9. Rotate a list by k positions ─────────────────────────────────────────
def rotate(lst, k):
    k = k % len(lst)
    return lst[-k:] + lst[:-k]

assert rotate([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]


# ── 10. Find duplicates in a list ────────────────────────────────────────────
def find_duplicates(lst):
    seen, dups = set(), set()
    for x in lst:
        if x in seen:
            dups.add(x)
        seen.add(x)
    return list(dups)

assert set(find_duplicates([1, 2, 2, 3, 3, 4])) == {2, 3}


# ── 11. Memoization decorator ────────────────────────────────────────────────
def memoize(func):
    cache = {}
    def wrapper(*args):
        if args not in cache:
            cache[args] = func(*args)
        return cache[args]
    return wrapper

@memoize
def fib(n):
    return n if n < 2 else fib(n-1) + fib(n-2)

assert fib(10) == 55


# ── 12. Invert a dictionary ──────────────────────────────────────────────────
def invert_dict(d):
    return {v: k for k, v in d.items()}

assert invert_dict({"a": 1, "b": 2}) == {1: "a", 2: "b"}


# ── 13. Group by a key ───────────────────────────────────────────────────────
from collections import defaultdict

def group_by(records, key):
    groups = defaultdict(list)
    for r in records:
        groups[r[key]].append(r)
    return dict(groups)

data = [{"dept": "ML", "name": "Alice"}, {"dept": "Data", "name": "Bob"}, {"dept": "ML", "name": "Charlie"}]
assert len(group_by(data, "dept")["ML"]) == 2


# ── 14. Deep merge two dicts ─────────────────────────────────────────────────
def deep_merge(base, override):
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result

assert deep_merge({"a": {"x": 1}}, {"a": {"y": 2}}) == {"a": {"x": 1, "y": 2}}


# ── 15. Parse key=value config string ────────────────────────────────────────
def parse_config(config_str):
    return dict(pair.split("=") for pair in config_str.split(","))

assert parse_config("lr=0.01,epochs=100,model=xgb") == {"lr": "0.01", "epochs": "100", "model": "xgb"}


# ── 16. Retry decorator with backoff ─────────────────────────────────────────
import time, functools

def retry(max_attempts=3, delay=1.0):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_attempts - 1:
                        raise
                    time.sleep(delay * (2 ** attempt))  # exponential backoff
        return wrapper
    return decorator

# Usage: @retry(max_attempts=5, delay=0.5)


# ── 17. Windowed iterator ────────────────────────────────────────────────────
from collections import deque

def windowed(iterable, n):
    """Yield sliding windows of size n."""
    window = deque(maxlen=n)
    for item in iterable:
        window.append(item)
        if len(window) == n:
            yield tuple(window)

assert list(windowed([1,2,3,4,5], 3)) == [(1,2,3),(2,3,4),(3,4,5)]


# ── 18. Percentile without numpy ────────────────────────────────────────────
def percentile(data, p):
    sorted_data = sorted(data)
    idx = (len(sorted_data) - 1) * p / 100
    lo, hi = int(idx), min(int(idx) + 1, len(sorted_data) - 1)
    return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (idx - lo)

assert percentile([1, 2, 3, 4, 5], 50) == 3.0


# ── 19. Zip dicts (merge records by key) ────────────────────────────────────
def zip_dicts(*dicts):
    keys = set().union(*dicts)
    return {k: [d.get(k) for d in dicts] for k in keys}

result = zip_dicts({"a": 1, "b": 2}, {"a": 3, "c": 4})
assert result["a"] == [1, 3]


# ── 20. Pipeline / function chaining ─────────────────────────────────────────
from functools import reduce

def pipeline(*funcs):
    """Compose functions left to right: pipeline(f, g, h)(x) = h(g(f(x)))"""
    def apply(x):
        return reduce(lambda v, f: f(v), funcs, x)
    return apply

process = pipeline(str.strip, str.lower, lambda s: s.replace(" ", "_"))
assert process("  Hello World  ") == "hello_world"


# ── Run all ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("✅ All 20 patterns passed!")
