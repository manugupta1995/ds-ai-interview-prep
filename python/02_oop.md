# Python — OOP

---

## 1. Classes, `__init__`, `self`

**Q: Explain `self` in Python. Why is it explicit?**
> 🟢 Easy

`self` refers to the instance of the class. Python requires it explicitly (unlike Java's implicit `this`) to make method binding transparent.

```python
class Model:
    def __init__(self, name: str, version: int = 1):
        self.name = name
        self.version = version
        self._is_trained = False  # convention: _ = "private"

    def train(self, X, y):
        # ... training logic
        self._is_trained = True

    def predict(self, X):
        if not self._is_trained:
            raise RuntimeError("Call train() first")
        return X @ self.weights  # example
```

---

## 2. Inheritance & `super()`

**Q: What does `super()` do? When must you use it?**
> 🟡 Medium

```python
class BaseModel:
    def __init__(self, name):
        self.name = name
        self.metrics = {}

    def evaluate(self, X, y):
        raise NotImplementedError

class SklearnModel(BaseModel):
    def __init__(self, name, sklearn_estimator):
        super().__init__(name)          # calls BaseModel.__init__
        self.estimator = sklearn_estimator

    def train(self, X, y):
        self.estimator.fit(X, y)

    def evaluate(self, X, y):
        score = self.estimator.score(X, y)
        self.metrics['accuracy'] = score
        return score

class EnsembleModel(SklearnModel):
    def __init__(self, name, estimators):
        # Must call super() or BaseModel.__init__ is never called
        super().__init__(name, VotingClassifier(estimators))
        self.estimators = estimators
```

**MRO (Method Resolution Order):**
```python
class A: pass
class B(A): pass
class C(A): pass
class D(B, C): pass

print(D.__mro__)
# [D, B, C, A, object] — C3 linearisation
```

---

## 3. Dunder (Magic) Methods

**Q: What dunder methods would you implement for a custom Dataset class?**
> 🟡 Medium — very common in ML engineering interviews

```python
class Dataset:
    def __init__(self, data: list[dict]):
        self.data = data

    def __len__(self):
        return len(self.data)           # len(dataset)

    def __getitem__(self, idx):
        return self.data[idx]           # dataset[0], dataset[1:5]

    def __iter__(self):
        return iter(self.data)          # for item in dataset

    def __repr__(self):
        return f"Dataset(n={len(self)})" # developer-friendly repr

    def __str__(self):
        return f"Dataset with {len(self)} samples"  # print(dataset)

    def __contains__(self, item):
        return item in self.data        # item in dataset

    def __add__(self, other):           # dataset1 + dataset2
        return Dataset(self.data + other.data)

    def __eq__(self, other):
        return isinstance(other, Dataset) and self.data == other.data

# Usage
ds = Dataset([{"x": 1, "y": 0}, {"x": 2, "y": 1}])
print(len(ds))        # 2
print(ds[0])          # {'x': 1, 'y': 0}
print(ds)             # Dataset with 2 samples
```

---

## 4. Class Methods vs Static Methods vs Instance Methods

**Q: When do you use @classmethod vs @staticmethod?**
> 🟡 Medium

```python
class Tokenizer:
    _registry = {}          # class-level state

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size

    # Instance method — has access to self (instance state)
    def encode(self, text: str) -> list[int]:
        return [hash(word) % self.vocab_size for word in text.split()]

    # Class method — has access to cls (class state), not instance
    # Used for: alternative constructors, factory methods
    @classmethod
    def from_config(cls, config: dict) -> "Tokenizer":
        return cls(vocab_size=config["vocab_size"])

    @classmethod
    def register(cls, name: str, instance: "Tokenizer"):
        cls._registry[name] = instance

    # Static method — no access to self or cls
    # Used for: utility functions logically belonging to the class
    @staticmethod
    def clean_text(text: str) -> str:
        return text.lower().strip()

# Usage
t1 = Tokenizer(50000)
t2 = Tokenizer.from_config({"vocab_size": 30000})   # classmethod
clean = Tokenizer.clean_text("  Hello World  ")       # staticmethod
```

---

## 5. Properties

**Q: What is `@property` and when should you use it?**
> 🟡 Medium

```python
class MLPipeline:
    def __init__(self):
        self._threshold = 0.5
        self._model = None

    @property
    def threshold(self):
        return self._threshold

    @threshold.setter
    def threshold(self, value):
        if not 0 < value < 1:
            raise ValueError(f"Threshold must be in (0,1), got {value}")
        self._threshold = value

    @property
    def is_trained(self):
        """Read-only computed property."""
        return self._model is not None

pipeline = MLPipeline()
pipeline.threshold = 0.7    # calls setter
print(pipeline.threshold)   # 0.7
pipeline.threshold = 1.5    # raises ValueError
```

**Why `@property` over direct attributes:**
- Validation on set
- Computed values that look like attributes
- Backward compatible API changes (add logic without breaking callers)

---

## 6. Abstract Classes

**Q: Why use `ABC` instead of just raising `NotImplementedError`?**
> 🔴 Hard

```python
from abc import ABC, abstractmethod

class BaseEvaluator(ABC):
    """Forces subclasses to implement evaluate()."""

    @abstractmethod
    def evaluate(self, y_true, y_pred) -> dict:
        """Return dict of metric_name -> value."""
        ...

    @abstractmethod
    def plot(self, y_true, y_pred):
        ...

    def report(self, y_true, y_pred):
        """Concrete method using the abstract ones."""
        metrics = self.evaluate(y_true, y_pred)
        self.plot(y_true, y_pred)
        return metrics

class ClassificationEvaluator(BaseEvaluator):
    def evaluate(self, y_true, y_pred) -> dict:
        from sklearn.metrics import accuracy_score, f1_score
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, average="weighted")
        }

    def plot(self, y_true, y_pred):
        # plot confusion matrix
        ...

# This line raises TypeError at instantiation time — can't forget to implement:
# e = BaseEvaluator()  → TypeError: Can't instantiate abstract class
```

**ABC benefit:** Prevents instantiation of incomplete classes at class definition time — earlier and clearer error than `NotImplementedError` at runtime.

---

## 7. Dataclasses vs NamedTuples vs Dicts

**Q: You have a model config with 10 fields. Would you use a dict, dataclass, or NamedTuple?**
> 🟡 Medium

```python
# Dict — flexible but no type safety, no dot access hints
config = {"lr": 0.01, "epochs": 100}

# NamedTuple — immutable, lightweight, good for returns
from typing import NamedTuple
class TrainingResult(NamedTuple):
    epoch: int
    train_loss: float
    val_loss: float
    val_auc: float

result = TrainingResult(epoch=10, train_loss=0.2, val_loss=0.25, val_auc=0.88)
epoch, loss, val_loss, auc = result  # unpackable

# Dataclass — mutable, type hints, default values, methods
from dataclasses import dataclass, field
@dataclass
class TrainingConfig:
    model_name: str
    learning_rate: float = 0.001
    epochs: int = 100
    features: list[str] = field(default_factory=list)
    device: str = "cpu"

    def __post_init__(self):
        if self.learning_rate <= 0:
            raise ValueError("LR must be positive")

config = TrainingConfig(model_name="xgb", learning_rate=0.01)
```

**Rule of thumb:** `dict` for dynamic/unknown fields → `NamedTuple` for immutable return values → `dataclass` for mutable config/state objects.
