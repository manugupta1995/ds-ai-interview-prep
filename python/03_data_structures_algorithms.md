# Python — Data Structures & Algorithms

DS/ML interviews test algorithmic thinking, not competitive programming. Focus on: **complexity analysis, built-in structures, and when to use what**.

---

## Complexity Cheat Sheet

| Operation | list | dict/set | heapq | sorted() |
|---|---|---|---|---|
| Access by index | O(1) | — | — | — |
| Search | O(n) | O(1) avg | O(n) | O(log n) |
| Insert (end) | O(1) amortised | O(1) avg | O(log n) | — |
| Insert (middle) | O(n) | — | — | — |
| Delete | O(n) | O(1) avg | O(log n) | — |
| Sort | O(n log n) | — | — | O(n log n) |

---

## Q1: Find the top-K features by importance.

> 🟢 Easy — but "explain the complexity"

```python
import heapq

def top_k_features(importances: dict[str, float], k: int) -> list[tuple]:
    """
    Returns top-k (feature, importance) sorted descending.
    Time: O(n log k) — heap approach
    Space: O(k)
    """
    # heapq.nlargest is optimal for k << n
    return heapq.nlargest(k, importances.items(), key=lambda x: x[1])

# vs sorted() — O(n log n) time but simpler:
# sorted(importances.items(), key=lambda x: x[1], reverse=True)[:k]

importances = {"age": 0.3, "income": 0.5, "tenure": 0.2, "balance": 0.4}
print(top_k_features(importances, 2))
# [('income', 0.5), ('balance', 0.4)]
```

---

## Q2: Two Sum — find indices of two numbers that sum to target.

> 🟢 Easy — classic warm-up

```python
def two_sum(nums: list[int], target: int) -> list[int]:
    """
    O(n) time, O(n) space using a hash map.
    Naive O(n²) uses nested loops — always ask about constraints first.
    """
    seen = {}   # value → index
    for i, num in enumerate(nums):
        complement = target - num
        if complement in seen:
            return [seen[complement], i]
        seen[num] = i
    return []

print(two_sum([2, 7, 11, 15], 9))  # [0, 1]
```

---

## Q3: Sliding window — max average subarray of size k.

> 🟡 Medium — tests pattern recognition

```python
def max_avg_subarray(nums: list[float], k: int) -> float:
    """
    Sliding window: O(n) time, O(1) space.
    DS use case: rolling average of model loss over last k epochs.
    """
    window_sum = sum(nums[:k])
    max_sum = window_sum

    for i in range(k, len(nums)):
        window_sum += nums[i] - nums[i - k]
        max_sum = max(max_sum, window_sum)

    return max_sum / k

# Rolling average of training loss
losses = [0.9, 0.8, 0.75, 0.6, 0.55, 0.5, 0.48]
print(max_avg_subarray(losses, 3))
```

---

## Q4: Flatten a nested list (e.g. nested config / JSON).

> 🟡 Medium — very common in data engineering

```python
def flatten(nested, prefix=""):
    """
    Flatten nested dict to dot-notation keys.
    Use case: flattening model configs, JSON API responses.
    """
    result = {}
    for key, value in nested.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(flatten(value, full_key))
        else:
            result[full_key] = value
    return result

config = {
    "model": {"name": "xgb", "params": {"lr": 0.01, "depth": 5}},
    "data": {"path": "/data/train.csv"}
}
print(flatten(config))
# {'model.name': 'xgb', 'model.params.lr': 0.01, ...}
```

---

## Q5: LRU Cache — implement from scratch.

> 🔴 Hard — tests linked list + hash map

```python
from collections import OrderedDict

class LRUCache:
    """
    Real use case: caching LLM API responses to avoid re-calling for same prompt.
    O(1) get and put using OrderedDict (doubly-linked list + hash map).
    """
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = OrderedDict()

    def get(self, key: str) -> str | None:
        if key not in self.cache:
            return None
        self.cache.move_to_end(key)   # mark as recently used
        return self.cache[key]

    def put(self, key: str, value: str):
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)  # evict oldest

cache = LRUCache(capacity=3)
cache.put("prompt_1", "response_1")
cache.put("prompt_2", "response_2")
cache.put("prompt_3", "response_3")
cache.get("prompt_1")               # moves prompt_1 to end
cache.put("prompt_4", "response_4") # evicts prompt_2 (oldest)
```

---

## Q6: Group anagrams — group strings that are anagrams.

> 🟡 Medium — tests dict + sorting

```python
from collections import defaultdict

def group_anagrams(words: list[str]) -> list[list[str]]:
    """
    O(n * k log k) where k = max word length.
    Use case: grouping semantically equivalent feature names.
    """
    groups = defaultdict(list)
    for word in words:
        key = tuple(sorted(word))    # canonical form
        groups[key].append(word)
    return list(groups.values())

print(group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"]))
# [['eat', 'tea', 'ate'], ['tan', 'nat'], ['bat']]
```

---

## Q7: Binary search — find first occurrence of a value.

> 🟡 Medium — tests precise binary search

```python
def first_occurrence(arr: list[int], target: int) -> int:
    """
    O(log n). Important variant: find first occurrence, not just any.
    Use case: finding the first epoch where val_loss < threshold.
    """
    lo, hi = 0, len(arr) - 1
    result = -1

    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            result = mid
            hi = mid - 1    # keep searching left
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1

    return result

losses = [0.9, 0.8, 0.75, 0.6, 0.6, 0.6, 0.5]
print(first_occurrence(losses, 0.6))   # 3
```

---

## Key Python Data Structures for DS Roles

```python
from collections import Counter, defaultdict, deque
import heapq

# Counter — word/token frequency
word_freq = Counter("the cat sat on the mat".split())
print(word_freq.most_common(3))  # [('the', 2), ('cat', 1), ...]

# defaultdict — avoid KeyError in grouping operations
groups = defaultdict(list)
for item in data:
    groups[item['category']].append(item)

# deque — O(1) popleft (use for BFS, sliding windows)
from collections import deque
queue = deque([1, 2, 3])
queue.appendleft(0)  # O(1), vs list.insert(0, 0) which is O(n)
queue.popleft()      # O(1)

# heapq — min-heap for top-k problems
scores = [0.3, 0.9, 0.1, 0.7, 0.5]
heapq.heapify(scores)
smallest = heapq.heappop(scores)           # 0.1
top3 = heapq.nlargest(3, scores)           # [0.9, 0.7, 0.5]
```
