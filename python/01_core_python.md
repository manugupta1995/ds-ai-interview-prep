# Python — Core Concepts

---

## 1. Mutable vs Immutable

**Q: What is the difference between mutable and immutable objects? Why does it matter?**
> 🟢 Easy — asked in almost every Python screen

**Answer:**
- **Immutable:** Cannot be changed after creation. Examples: `int`, `float`, `str`, `tuple`, `frozenset`.
- **Mutable:** Can be changed in place. Examples: `list`, `dict`, `set`, custom objects.

Matters because:
1. Mutable objects passed to functions can be modified in place (side effects)
2. Only immutables can be dict keys or set elements (needs hashability)
3. Python interns small ints and strings — `is` vs `==` gotchas

```python
# Gotcha: mutable default argument
def append_item(item, lst=[]):   # BAD — lst persists across calls!
    lst.append(item)
    return lst

def append_item(item, lst=None): # GOOD
    if lst is None:
        lst = []
    lst.append(item)
    return lst
```

**Follow-ups:** What's the difference between `==` and `is`? Can a tuple be a dict key if it contains a list?

---

## 2. Generators vs Lists

**Q: What is a generator? When would you use it over a list?**
> 🟡 Medium — very common in DS interviews

**Answer:**
A generator is a lazy iterator — it produces values one at a time on demand instead of storing all values in memory.

```python
# List comprehension — stores all 1M items in memory
squares_list = [x**2 for x in range(1_000_000)]

# Generator expression — computes one item at a time
squares_gen = (x**2 for x in range(1_000_000))

# Generator function
def read_large_file(path):
    with open(path) as f:
        for line in f:
            yield line.strip()   # yields one line at a time
```

**Use generators when:**
- Processing large datasets that don't fit in memory (log files, streaming data)
- You only need to iterate once (no random access needed)
- Building pipelines (generator chaining)

**Follow-ups:** What happens when a generator is exhausted? What's `yield from`?

---

## 3. Decorators

**Q: What is a decorator? Write one from scratch.**
> 🟡 Medium — frequently tested

**Answer:**
A decorator is a function that takes a function, wraps it with additional behaviour, and returns the wrapped function.

```python
import time
import functools

def timer(func):
    @functools.wraps(func)   # preserves __name__, __doc__
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"{func.__name__} ran in {end - start:.4f}s")
        return result
    return wrapper

@timer
def train_model(epochs):
    time.sleep(0.1)
    return "done"

train_model(10)  # "train_model ran in 0.1001s"
```

**Decorator with arguments:**
```python
def retry(max_attempts=3):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_attempts - 1:
                        raise
                    print(f"Attempt {attempt+1} failed: {e}")
        return wrapper
    return decorator

@retry(max_attempts=5)
def call_api():
    ...
```

**Follow-ups:** How do you preserve the original function's metadata? What's `@classmethod` vs `@staticmethod`?

---

## 4. List, Dict, Set Comprehensions

**Q: Rewrite this using a comprehension. When would you NOT use one?**
> 🟢 Easy

```python
# Imperative
result = {}
for row in data:
    if row['active']:
        result[row['id']] = row['score'] * 1.1

# Comprehension
result = {row['id']: row['score'] * 1.1 for row in data if row['active']}
```

**Don't use comprehensions when:**
- Logic is complex enough to need multiple lines — readability suffers
- You need to handle exceptions inside the loop
- You need to debug intermediate values

---

## 5. `*args` and `**kwargs`

**Q: What do `*args` and `**kwargs` do? Give a real use case.**
> 🟢 Easy

```python
def log_event(event_name, *args, **kwargs):
    """Flexible logging function."""
    print(f"Event: {event_name}")
    print(f"Positional extras: {args}")
    print(f"Metadata: {kwargs}")

log_event("model_trained", "v1.2", epochs=10, accuracy=0.94)
# Event: model_trained
# Positional extras: ('v1.2',)
# Metadata: {'epochs': 10, 'accuracy': 0.94}

# Unpacking into function calls
params = {'n_estimators': 200, 'max_depth': 5}
model = RandomForestClassifier(**params)
```

---

## 6. Context Managers

**Q: What is a context manager? Write a custom one.**
> 🟡 Medium

**Answer:**
Guarantees setup and teardown around a block of code. Used for: file handles, DB connections, locks, timing.

```python
# Using __enter__ / __exit__
class ManagedDB:
    def __init__(self, dsn):
        self.dsn = dsn

    def __enter__(self):
        self.conn = connect(self.dsn)
        return self.conn

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.conn.close()
        return False  # don't suppress exceptions

with ManagedDB("postgresql://...") as conn:
    conn.execute("SELECT 1")

# Using contextlib.contextmanager (cleaner)
from contextlib import contextmanager

@contextmanager
def timer(label):
    start = time.perf_counter()
    yield
    print(f"{label}: {time.perf_counter() - start:.3f}s")

with timer("feature engineering"):
    df = engineer_features(df)
```

---

## 7. Lambda, `map`, `filter`, `zip`

**Q: When should you use lambda vs a named function?**
> 🟢 Easy

```python
# Lambda: use for short, throwaway functions
data.sort(key=lambda x: x['score'], reverse=True)
df['category'] = df['value'].apply(lambda x: 'high' if x > 100 else 'low')

# map / filter (prefer list comprehensions for readability)
scores = list(map(lambda x: x * 1.1, raw_scores))
passing = list(filter(lambda x: x >= 50, scores))

# zip — iterate multiple sequences together
for feature, importance in zip(feature_names, model.feature_importances_):
    print(f"{feature}: {importance:.4f}")

# zip for creating dicts
feature_dict = dict(zip(feature_names, importances))
```

---

## 8. Python Memory Model & GIL

**Q: What is the GIL? How does it affect ML workloads?**
> 🔴 Hard — asked at senior levels

**Answer:**
The **Global Interpreter Lock (GIL)** is a mutex in CPython that allows only one thread to execute Python bytecode at a time.

**Impact on ML:**
- **CPU-bound tasks** (numpy, sklearn): NOT limited by GIL — numpy releases it during C-level operations. Use `multiprocessing` not `threading`.
- **I/O-bound tasks** (API calls, file reads): `threading` works fine — GIL is released during I/O.

```python
# CPU-bound: use multiprocessing
from multiprocessing import Pool

def train_fold(fold_data):
    X_train, y_train, X_val, y_val = fold_data
    model = XGBClassifier()
    model.fit(X_train, y_train)
    return model.score(X_val, y_val)

with Pool(processes=5) as pool:
    cv_scores = pool.map(train_fold, fold_data_list)

# I/O-bound: threading is fine
import concurrent.futures

with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
    futures = [executor.submit(call_api, prompt) for prompt in prompts]
    results = [f.result() for f in futures]
```

---

## 9. Exception Handling Best Practices

**Q: What's wrong with `except Exception: pass`?**
> 🟡 Medium

```python
# BAD — swallows all errors silently
try:
    result = risky_operation()
except Exception:
    pass

# GOOD — catch specific exceptions, log, re-raise or handle
import logging

try:
    result = call_openai_api(prompt)
except openai.RateLimitError as e:
    logging.warning(f"Rate limit hit, retrying: {e}")
    time.sleep(60)
    result = call_openai_api(prompt)
except openai.APIError as e:
    logging.error(f"API error: {e}")
    raise
finally:
    log_api_call_metrics()
```

---

## 10. Type Hints & Dataclasses

**Q: Why use type hints in production DS code?**
> 🟡 Medium

```python
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class ModelConfig:
    model_name: str
    n_estimators: int = 200
    max_depth: Optional[int] = None
    features: list[str] = field(default_factory=list)

    def validate(self):
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be positive")

config = ModelConfig(model_name="xgboost_v1", n_estimators=300)
```

**Why type hints matter:**
- Catch bugs before runtime (mypy, pyright)
- Self-documenting code — critical in team ML projects
- Better IDE autocomplete and refactoring support
- Required for production ML codebases at top companies
