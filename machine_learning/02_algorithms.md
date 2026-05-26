# Machine Learning — Algorithms

The key rule: **don't just explain what an algorithm does — explain when and why you'd choose it.**

---

## 1. Linear & Logistic Regression

**Q: What are the assumptions of linear regression? What happens if they're violated?**
> 🟡 Medium

**Five assumptions (LINE + H):**
1. **Linearity** — relationship between X and y is linear
2. **Independence** — observations are independent
3. **Normality** — residuals are normally distributed
4. **Equal variance (Homoscedasticity)** — constant residual variance
5. **No multicollinearity** — features aren't highly correlated

```python
# Diagnosing violations
import statsmodels.api as sm
import matplotlib.pyplot as plt

model = sm.OLS(y, sm.add_constant(X)).fit()

# Residual plot — should look like random noise
plt.scatter(model.fittedvalues, model.resid)
# Pattern → non-linearity or heteroscedasticity

# QQ plot — residuals should follow diagonal
sm.qqplot(model.resid, line='45')

# VIF — multicollinearity
from statsmodels.stats.outliers_influence import variance_inflation_factor
vif = pd.DataFrame({
    'Feature': X.columns,
    'VIF': [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
})
# VIF > 10 → serious multicollinearity → drop or combine features
```

**Logistic Regression — the sigmoid:**
```python
# Output = sigmoid(X @ w + b) = 1 / (1 + exp(-z))
# Optimised by maximising log-likelihood (not minimising MSE)
# Coefficients interpreted as: 1 unit increase in x → exp(coef) times the odds

coef = logreg.coef_[0]
odds_ratios = np.exp(coef)
# odds_ratio > 1 → increases probability of positive class
```

---

## 2. Decision Trees & Ensemble Methods

**Q: How does a decision tree decide where to split?**
> 🟢 Easy

**Gini Impurity** (default in sklearn): measures how often a random element would be misclassified
**Information Gain / Entropy**: reduction in entropy after split

```
Gini = 1 - Σ(p_i²)
Entropy = -Σ(p_i * log2(p_i))
Both = 0 for pure node, max at 0.5 (binary, equal split)
```

**Q: Random Forest vs XGBoost — when do you use each?**
> 🟡 Medium — the most important algo comparison

| | Random Forest | XGBoost |
|---|---|---|
| **Method** | Bagging (parallel trees) | Boosting (sequential) |
| **Speed** | Fast to train (parallel) | Slower (sequential) |
| **Overfitting** | Less prone | More prone, needs tuning |
| **Performance** | Good baseline | Usually better with tuning |
| **Noisy data** | More robust | Sensitive (memorises noise) |
| **Interpretability** | Feature importance | Feature importance + SHAP |
| **When to use** | Quick baseline, noisy data | Final model, Kaggle, production |

```python
from xgboost import XGBClassifier

xgb = XGBClassifier(
    n_estimators=500,
    max_depth=4,            # shallow trees → less overfitting
    learning_rate=0.05,     # lower lr = more robust, needs more trees
    subsample=0.8,          # row subsampling → variance reduction
    colsample_bytree=0.8,   # feature subsampling → variance reduction
    min_child_weight=5,     # regularisation → prevents overfitting on small groups
    early_stopping_rounds=50,
    eval_metric='auc'
)
xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)
```

---

## 3. Support Vector Machines

**Q: What is a kernel in SVM? When would you use an SVM over XGBoost?**
> 🟡 Medium

**Answer:**
SVM finds the hyperplane with the **maximum margin** between classes. The kernel trick maps data to a higher-dimensional space to find a linear separator.

```
Linear kernel:   K(x, y) = x·y              → linearly separable data
RBF kernel:      K(x, y) = exp(-γ||x-y||²)  → non-linear, most common
Polynomial:      K(x, y) = (x·y + c)^d      → moderate non-linearity
```

**When SVM over XGBoost:**
- High-dimensional sparse data (text classification, genomics)
- Small datasets (< 10K rows) — SVMs generalise well with small data
- When decision boundary needs to be a maximum-margin hyperplane

**SVM limitations:** Doesn't scale well to >100K rows; kernel choice sensitive.

---

## 4. K-Means Clustering

**Q: Walk me through K-Means. What are its limitations?**
> 🟡 Medium

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# 1. Choose k using the Elbow Method + Silhouette Score
inertias, sil_scores = [], []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

# Elbow = where inertia reduction sharply decreases
# Silhouette = closer to 1 is better (max = best k)

# 2. Fit final model
km = KMeans(n_clusters=4, random_state=42)
df['cluster'] = km.fit_predict(X_scaled)
```

**Limitations:**
- Assumes spherical clusters (bad for elongated or irregular shapes → use DBSCAN)
- Sensitive to outliers → use K-Medoids
- Must specify k in advance
- Different random initialisations give different results → use `n_init=10`

---

## 5. Neural Networks & Deep Learning (Fundamentals)

**Q: What is backpropagation? How does gradient descent work?**
> 🟡 Medium

```
Forward pass:  Input → [weights] → output → compute loss
Backward pass: Compute ∂Loss/∂weights via chain rule → propagate gradients backward
Update:        w = w - lr * ∂Loss/∂w
```

**Activation functions:**
```python
# ReLU: f(x) = max(0, x)   — most common, avoids vanishing gradient
# Sigmoid: 1/(1+e^-x)      — output in (0,1), use for final binary layer
# Softmax: exp(xi)/Σexp(xj) — multi-class final layer
# GELU: smooth ReLU         — used in Transformers (BERT, GPT)
```

**Batch Normalization:**
```python
# Normalises layer inputs to zero mean and unit variance
# Allows higher learning rates, reduces sensitivity to initialisation
# Applied: after linear layer, before activation
```

**Q: What is the vanishing gradient problem?**
> 🔴 Hard

In deep networks, gradients shrink as they propagate back through many sigmoid layers (sigmoid derivative max = 0.25 → multiplied many times → → 0). Solutions: ReLU activations, batch norm, residual connections (ResNet skip connections), gradient clipping.

---

## 6. Dimensionality Reduction

**Q: PCA vs t-SNE — when do you use each?**
> 🟡 Medium

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# PCA — linear, preserves global structure, good for features reduction
# Use for: feature compression before ML, remove multicollinearity
pca = PCA(n_components=0.95)  # keep 95% of variance
X_pca = pca.fit_transform(X_scaled)
print(pca.explained_variance_ratio_)

# t-SNE — non-linear, preserves LOCAL structure, good for visualisation ONLY
# Use for: visualising clusters in 2D, NOT for feature engineering
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_2d = tsne.fit_transform(X_scaled)

# Key point: t-SNE distances between clusters are NOT meaningful
# Cluster shapes and separations vary with perplexity parameter
# NEVER use t-SNE output as features for downstream ML
```

**When to use PCA:**
1. Many correlated features → reduce to orthogonal components
2. High-dimensional data (text, images) → speed up training
3. Visualise explained variance to understand data structure

**UMAP** (modern alternative to t-SNE): faster, better preserves global + local structure, can be used for feature engineering unlike t-SNE.
