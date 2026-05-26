# Machine Learning — Fundamentals

---

## 1. Bias-Variance Tradeoff

**Q: Explain bias-variance tradeoff. How do you diagnose each?**
> 🟡 Medium — the single most important ML concept

**Answer:**

| | High Bias (Underfitting) | High Variance (Overfitting) |
|---|---|---|
| **Train error** | High | Low |
| **Val error** | High | High (much higher than train) |
| **Cause** | Model too simple | Model too complex |
| **Fix** | More features, complex model, less regularisation | More data, regularisation, dropout, simpler model |

```python
# Diagnosing with learning curves
from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt

train_sizes, train_scores, val_scores = learning_curve(
    model, X, y, cv=5, scoring='accuracy',
    train_sizes=np.linspace(0.1, 1.0, 10)
)

# High bias: both curves are low and converge at a low value
# High variance: large gap between train and val curves
```

**Follow-ups:**
- Can a model have both high bias and high variance? (Yes — e.g. weak learner on noisy data)
- How does regularisation address variance?

---

## 2. Cross-Validation

**Q: What is cross-validation? When would you NOT use k-fold?**
> 🟡 Medium

```python
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_val_score

# Standard k-fold — use for balanced, iid data
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')

# When NOT to use standard k-fold:
# 1. Time series data — use TimeSeriesSplit to prevent data leakage
cv_ts = TimeSeriesSplit(n_splits=5)

# 2. Imbalanced classes — use StratifiedKFold (preserves class ratio)
# 3. Group data (multiple rows per patient) — use GroupKFold
from sklearn.model_selection import GroupKFold
cv_group = GroupKFold(n_splits=5)
# Each patient's data stays entirely in train OR val, not both
```

**Key insight:** Using future data to predict the past (standard k-fold on time series) is data leakage — your model looks better than it will in production.

---

## 3. Evaluation Metrics — Classification

**Q: When do you use AUC-ROC vs Precision-Recall? What's F1-score?**
> 🟡 Medium — heavily tested

```python
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# Confusion matrix terms:
# TP: predicted positive, actually positive
# FP: predicted positive, actually negative (Type I error)
# FN: predicted negative, actually positive (Type II error)  ← often most costly
# TN: predicted negative, actually negative

# Precision = TP / (TP + FP) — of everything predicted positive, how many are?
# Recall    = TP / (TP + FN) — of everything actually positive, how many did we catch?
# F1        = 2 * P * R / (P + R) — harmonic mean

# When to use what:
# AUC-ROC: balanced classes, general ranking quality, insensitive to threshold
# PR-AUC:  imbalanced classes (e.g. fraud = 0.1% of data) — more informative
# Precision: when FP is costly (spam filter — don't block real emails)
# Recall:    when FN is costly (cancer detection — don't miss sick patients)
# F1:       when you want a single balanced metric
```

**Real scenario Q: "You're building a churn prediction model. Which metric do you optimize for?"**

> Recall — because missing a churning customer (FN) is more costly than incorrectly flagging a retained one (FP). Missing churners = lost revenue. False alarms = a wasted retention email.

---

## 4. Regularisation

**Q: What is L1 vs L2 regularisation? When do you use each?**
> 🟡 Medium

```
Loss = Original Loss + λ * Penalty

L1 (Lasso):  Penalty = Σ|w|      → drives some weights to exactly 0 → feature selection
L2 (Ridge):  Penalty = Σw²       → shrinks all weights, none to exactly 0 → handles multicollinearity
ElasticNet:  α*L1 + (1-α)*L2    → combines both
```

```python
from sklearn.linear_model import Lasso, Ridge, ElasticNet

# Use L1 when: you suspect many features are irrelevant (automatic feature selection)
lasso = Lasso(alpha=0.01)

# Use L2 when: features are correlated, or you want to keep all features but reduce magnitude
ridge = Ridge(alpha=1.0)

# Use ElasticNet when: many correlated features + you want some selection
en = ElasticNet(alpha=0.01, l1_ratio=0.5)
```

**Why does L1 produce sparsity?**
The L1 penalty creates a diamond-shaped constraint region — its corners align with the axes, where some weights = 0. The optimal solution tends to land on a corner.

---

## 5. Feature Engineering

**Q: Walk me through your feature engineering process.**
> 🔴 Hard — open-ended, tests experience

**Framework to answer:**

1. **Understand the data types:** numeric, categorical, text, datetime, geospatial
2. **Handle missing values** — not just impute; understand *why* they're missing
3. **Create domain features** — ratios, interactions, lag features

```python
import pandas as pd
import numpy as np

# Datetime features
df['day_of_week'] = df['date'].dt.dayofweek
df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
df['hour'] = df['timestamp'].dt.hour
df['days_since_last_purchase'] = (pd.Timestamp.now() - df['last_purchase_date']).dt.days

# Ratio features (very powerful)
df['revenue_per_session'] = df['revenue'] / df['sessions'].replace(0, np.nan)
df['avg_items_per_order'] = df['total_items'] / df['num_orders'].replace(0, np.nan)

# Binning (captures non-linearity for linear models)
df['age_group'] = pd.cut(df['age'], bins=[0, 25, 35, 50, 100],
                          labels=['young', 'adult', 'middle', 'senior'])

# Target encoding (for high-cardinality categoricals)
target_mean = df.groupby('city')['churn'].mean()
df['city_churn_rate'] = df['city'].map(target_mean)
# Use with caution: apply on train only, use CV-based encoding to avoid leakage
```

**Most common mistake: target leakage** — using features that encode the target variable, making the model look great in CV but fail in production.

---

## 6. Handling Imbalanced Data

**Q: Your dataset has 97% negatives and 3% positives. What do you do?**
> 🟡 Medium

```python
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline

# Option 1: Change the metric — don't use accuracy
# Use AUC-ROC, PR-AUC, or F1

# Option 2: Adjust class weights (simplest)
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(class_weight='balanced')  # or {0: 1, 1: 33}

# Option 3: SMOTE (Synthetic Minority Over-sampling)
smote = SMOTE(sampling_strategy=0.1, random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

# Option 4: Threshold tuning (often most practical)
y_proba = model.predict_proba(X_test)[:, 1]
# Plot precision-recall curve, pick threshold matching business requirement
threshold = 0.2  # lower threshold → higher recall
y_pred = (y_proba >= threshold).astype(int)
```

**Interview tip:** Say "I'd first ask the business: is a false negative or false positive more costly?" That anchors your approach.

---

## 7. Model Selection & Hyperparameter Tuning

**Q: GridSearch vs RandomSearch vs Bayesian Optimisation — when do you use each?**
> 🟡 Medium

```python
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from scipy.stats import uniform, randint

# GridSearch: exhaustive, good when parameter space is small
grid = {"max_depth": [3, 5, 7], "n_estimators": [100, 200]}
gs = GridSearchCV(model, grid, cv=5, scoring='roc_auc', n_jobs=-1)

# RandomSearch: sample random combinations — 
# "20 random iterations often beats full grid search" (Bergstra & Bengio, 2012)
param_dist = {"max_depth": randint(3, 10), "learning_rate": uniform(0.01, 0.3)}
rs = RandomizedSearchCV(model, param_dist, n_iter=50, cv=5, random_state=42)

# Bayesian Optimisation (optuna) — uses past results to inform next trials
# Best when: tuning is expensive (deep learning, large datasets)
import optuna

def objective(trial):
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    depth = trial.suggest_int("max_depth", 3, 10)
    model = XGBClassifier(learning_rate=lr, max_depth=depth)
    return cross_val_score(model, X, y, cv=3, scoring='roc_auc').mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100)
```
