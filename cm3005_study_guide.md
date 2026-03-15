# CM3005 Data Science – Complete Exam Preparation Guide
### Condensed Textbook for University of London BSc Computer Science

---

> **How to use this guide:** Read sequentially for a full revision, or jump to specific sections before an exam. All formulas, diagrams, and model answers are exam-ready.

---

# Table of Contents

1. Introduction to Data Science
2. Data Processing with NumPy and Pandas
3. Statistics Fundamentals
4. Data Visualization
5. Machine Learning Basics
6. Bias–Variance Tradeoff
7. Model Evaluation Metrics
8. Cross Validation
9. Feature Engineering
10. Natural Language Processing
11. Graphs and Network Analysis
12. Python Libraries Used in the Module
13. Exam Strategy
14. Most Common Exam Questions
15. One-Page Cheat Sheet

---

# 1. Introduction to Data Science

## 1.1 What is Data Science?

**Data Science** is an interdisciplinary field that uses scientific methods, algorithms, processes, and systems to extract knowledge and insights from structured and unstructured data. It sits at the intersection of:

- **Statistics** – for analysis and inference
- **Computer Science** – for computation and algorithms
- **Domain Knowledge** – to interpret results meaningfully

## 1.2 Data Science vs. Machine Learning vs. AI

| Concept | Definition | Scope |
|---|---|---|
| **Artificial Intelligence (AI)** | Machines simulating human intelligence | Broadest |
| **Machine Learning (ML)** | Algorithms that learn from data without being explicitly programmed | Subset of AI |
| **Data Science** | Extracting insights from data (includes stats, ML, visualisation) | Overlaps with ML/AI |
| **Deep Learning** | ML using multi-layer neural networks | Subset of ML |

> **Key insight:** All machine learning is AI, but not all AI is machine learning. Data science uses machine learning as a tool but is broader in scope.

```
          ┌─────────────────────────────────────┐
          │            Artificial Intelligence  │
          │   ┌─────────────────────────────┐   │
          │   │       Machine Learning      │   │
          │   │   ┌─────────────────────┐   │   │
          │   │   │    Deep Learning    │   │   │
          │   │   └─────────────────────┘   │   │
          │   └─────────────────────────────┘   │
          └─────────────────────────────────────┘
               ◄──────────────────────────────►
                          Data Science
                      (overlaps all three)
```

## 1.3 Structured vs. Unstructured Data

| Type | Definition | Examples |
|---|---|---|
| **Structured** | Organised into rows and columns; defined schema | CSV files, SQL tables, spreadsheets |
| **Semi-structured** | Some organisation, but not rigid schema | JSON, XML, HTML |
| **Unstructured** | No predefined format | Text documents, images, audio, video |

## 1.4 Datasets and Datapoints

- A **dataset** is a collection of related data records (rows).
- A **datapoint** (or **instance**) is a single record in a dataset.
- A **feature** (or **attribute**) is a measurable property of a datapoint (a column).
- A **label** (or **target**) is the output variable we are trying to predict.

**Example:** In a housing dataset, one house is a datapoint. Its features are `size`, `bedrooms`, `location`. Its label might be `price`.

## 1.5 Real-World Applications

| Domain | Application |
|---|---|
| Healthcare | Disease prediction, medical image analysis |
| Finance | Fraud detection, algorithmic trading |
| Retail | Recommendation engines, demand forecasting |
| Transport | Route optimisation, autonomous vehicles |
| Social Media | Sentiment analysis, content moderation |
| Science | Drug discovery, climate modelling |

## 1.6 The Data Science Lifecycle

```
Raw Data → Collection → Cleaning → Exploration → Feature Engineering → Modelling → Evaluation → Deployment → Monitoring
```

Each stage explained:

| Stage | Description |
|---|---|
| **Collection** | Gather data from databases, APIs, web scraping, sensors |
| **Cleaning** | Handle missing values, remove duplicates, fix types |
| **Exploration** | EDA – visualise distributions, correlations, outliers |
| **Feature Engineering** | Create and transform variables to improve model performance |
| **Modelling** | Train ML algorithms on the prepared data |
| **Evaluation** | Measure performance using appropriate metrics |
| **Deployment** | Integrate model into a product or pipeline |
| **Monitoring** | Track model performance over time; retrain as needed |

---

# 2. Data Processing with NumPy and Pandas

## 2.1 NumPy Arrays

**NumPy** provides efficient multi-dimensional array objects and mathematical operations.

```python
import numpy as np

# Create arrays
a = np.array([1, 2, 3, 4, 5])          # 1D array
b = np.array([[1, 2, 3], [4, 5, 6]])   # 2D array (matrix)

# Properties
print(a.shape)    # (5,)
print(b.shape)    # (2, 3)
print(b.dtype)    # int64

# Operations (vectorised — no loop needed)
print(a * 2)      # [2 4 6 8 10]
print(a + a)      # [2 4 6 8 10]
print(np.sqrt(a)) # [1. 1.41 1.73 2. 2.24]

# Indexing and slicing
print(a[0])       # 1 (first element)
print(a[1:4])     # [2 3 4] (slice)
print(b[0, :])    # [1 2 3] (first row)
print(b[:, 1])    # [2 5] (second column)
```

**Why vectorisation matters:** NumPy operations run at C speed, avoiding slow Python loops. Always prefer `np.sum(a)` over `sum(a)`.

## 2.2 Pandas DataFrames

**Pandas** provides two main structures:
- `Series` – a labelled 1D array
- `DataFrame` – a labelled 2D table (think spreadsheet in Python)

```python
import pandas as pd

# Load data
df = pd.read_csv("data.csv")

# Inspect
print(df.shape)         # (rows, columns)
print(df.head())        # first 5 rows
print(df.tail())        # last 5 rows
print(df.info())        # column types and null counts
print(df.describe())    # summary statistics for numeric columns
```

**`df.describe()` output explained:**

| Statistic | Meaning |
|---|---|
| `count` | Number of non-null values |
| `mean` | Arithmetic mean |
| `std` | Standard deviation |
| `min` / `max` | Minimum / Maximum value |
| `25%` / `50%` / `75%` | Quartiles (25th, 50th, 75th percentile) |

## 2.3 Indexing and Filtering

```python
# Select a column
df["age"]
df[["age", "salary"]]       # multiple columns

# Label-based indexing (loc)
df.loc[0, "age"]            # row 0, column "age"
df.loc[0:5, "age":"salary"] # rows 0–5, columns age to salary

# Position-based indexing (iloc)
df.iloc[0, 2]               # row 0, column index 2
df.iloc[:5, :3]             # first 5 rows, first 3 columns

# Boolean filtering
df[df["age"] > 30]
df[(df["age"] > 30) & (df["salary"] > 50000)]
```

## 2.4 Aggregation and GroupBy

```python
# Aggregation
df["salary"].mean()
df["salary"].sum()
df["salary"].max()

# GroupBy — split by category, apply function, combine results
df.groupby("department")["salary"].mean()
df.groupby("department").agg({"salary": "mean", "age": "max"})
```

## 2.5 Handling Missing Data

```python
df.isnull().sum()           # count missing per column
df.dropna()                 # drop rows with any missing value
df.fillna(0)                # fill missing with 0
df["age"].fillna(df["age"].mean())  # fill with column mean
```

## 2.6 Common Pandas Operations Reference

| Operation | Code | Description |
|---|---|---|
| Load CSV | `pd.read_csv("file.csv")` | Read tabular data |
| Shape | `df.shape` | Rows and columns count |
| Summary stats | `df.describe()` | Count, mean, std, quartiles |
| Select column | `df["col"]` | Returns a Series |
| Filter rows | `df[df["col"] > x]` | Boolean mask |
| Group & aggregate | `df.groupby("col").mean()` | Summary by group |
| Sort | `df.sort_values("col")` | Sort by column |
| Drop column | `df.drop("col", axis=1)` | Remove a column |
| Rename | `df.rename(columns={"old":"new"})` | Rename columns |
| Apply function | `df["col"].apply(func)` | Element-wise transformation |

---

# 3. Statistics Fundamentals

## 3.1 Measures of Central Tendency

### Mean
The arithmetic average.

**Formula:** mean = (x₁ + x₂ + ... + xₙ) / n

```
mean = (1/n) * Σ xᵢ
```

**Sensitive to outliers.** A single extreme value can greatly shift the mean.

### Median
The middle value when data is sorted.
- If n is odd: middle value
- If n is even: average of two middle values

**Robust to outliers.** Preferred when data is skewed.

### Mode
The most frequently occurring value. Can be used with categorical data.

## 3.2 Measures of Spread

### Variance
Measures how spread out values are from the mean.

**Population variance:**
```
σ² = (1/N) * Σ (xᵢ - μ)²
```

**Sample variance (unbiased):**
```
s² = (1/(n-1)) * Σ (xᵢ - x̄)²
```
> The `n-1` denominator (Bessel's correction) corrects for the fact that sample variance tends to underestimate population variance.

### Standard Deviation
Square root of variance. In the **same units** as the original data.

```
σ = √σ²    (population)
s = √s²    (sample)
```

**Interpretation:** About 68% of data falls within 1 standard deviation of the mean (for normal distribution).

## 3.3 Population vs. Sample

| | Population | Sample |
|---|---|---|
| Definition | Entire group of interest | Subset of population |
| Mean symbol | μ (mu) | x̄ (x-bar) |
| Variance symbol | σ² | s² |
| Size symbol | N | n |
| Denominator | N | n−1 |

## 3.4 Correlation

Measures the **linear relationship** between two variables.

**Pearson correlation coefficient:**
```
r = Σ[(xᵢ - x̄)(yᵢ - ȳ)] / √[Σ(xᵢ - x̄)² * Σ(yᵢ - ȳ)²]
```

| r value | Interpretation |
|---|---|
| +1.0 | Perfect positive linear correlation |
| +0.7 to +1.0 | Strong positive |
| +0.3 to +0.7 | Moderate positive |
| 0 | No linear correlation |
| −0.3 to −0.7 | Moderate negative |
| −1.0 | Perfect negative linear correlation |

> **Important:** Correlation ≠ Causation. Two variables can be correlated without one causing the other.

## 3.5 Distributions

### Normal (Gaussian) Distribution
The classic bell curve. Symmetrical around the mean.

```
         ██
        ████
       ██████
      ████████
     ██████████
    ████████████
   ██████████████
──────────────────
     μ-2σ  μ  μ+2σ
```

Properties:
- Mean = Median = Mode
- 68% of data within ±1σ
- 95% of data within ±2σ
- 99.7% of data within ±3σ

### Skewness

```
Positive (right) skew:          Negative (left) skew:
    █                                       █
    ██                                     ██
    ███                                   ███
    █████                               █████
    ████████████                ████████████
──────────────────          ──────────────────
Mean > Median > Mode        Mode > Median > Mean
"tail on the right"         "tail on the left"
```

Skewness formula:
```
skewness = (1/n) * Σ [(xᵢ - x̄)/s]³
```

### Kurtosis

Measures the **peakedness** of a distribution relative to a normal distribution.

| Type | Kurtosis | Shape | Description |
|---|---|---|---|
| **Mesokurtic** | ≈ 3 (excess = 0) | Normal bell curve | Standard normal distribution |
| **Leptokurtic** | > 3 (excess > 0) | Tall, narrow peak; heavy tails | More extreme outliers |
| **Platykurtic** | < 3 (excess < 0) | Flat, wide; light tails | Fewer extreme outliers |

```
Leptokurtic:         Mesokurtic:        Platykurtic:
      █                  ██                ████
      ██                ████              ██████
      ███              ██████            ████████
      ████            ████████          ██████████
─────────────      ─────────────      ─────────────
(tall & sharp)     (normal shape)     (flat & wide)
```

> **Exam tip:** "Lepto" = thin/narrow (think *lean*). "Platy" = flat (think *plateau*). "Meso" = middle.

## 3.6 The Interquartile Range (IQR)

```
IQR = Q3 − Q1
```

- Q1 = 25th percentile
- Q3 = 75th percentile
- Outliers are often defined as values outside: [Q1 − 1.5×IQR, Q3 + 1.5×IQR]

---

# 4. Data Visualization

## 4.1 Exploratory vs. Explanatory Visualization

| Type | Purpose | Audience | Style |
|---|---|---|---|
| **Exploratory** | Discover patterns for yourself | Analyst | Quick, rough, many plots |
| **Explanatory** | Communicate findings to others | General audience | Polished, single clear message |

## 4.2 Choosing the Right Chart

| Chart Type | Best Used For | Key Feature |
|---|---|---|
| **Histogram** | Distribution of a single continuous variable | Shows frequency/shape |
| **Scatter plot** | Relationship between two continuous variables | Reveals correlation |
| **Box plot** | Distribution summary; comparing groups; outliers | Shows IQR and outliers |
| **Bar chart** | Comparing categories (discrete) | Categorical comparison |
| **Line chart** | Trends over time or ordered sequence | Shows change over time |
| **Heatmap** | Correlation matrix; 2D density | Shows relationships in a grid |
| **Pie chart** | Part-to-whole proportions (max 5–6 categories) | Use sparingly |

## 4.3 Histogram

```
Frequency
   │
 8 │  ██
 6 │  ████
 4 │  ██████
 2 │  ████████
 0 └─────────────── Value
   10  20  30  40
```

- x-axis: value ranges (bins)
- y-axis: frequency or density
- Shape reveals: normal, skewed, bimodal distributions

## 4.4 Box Plot (Box-and-Whisker)

```
        ┌─────┬───────┐
        │     │       │
 ───────┤  Q1 │  Q3   ├───────
        │     │       │
        └─────┴───────┘
   ↑         ↑     ↑        ↑
 Min/        Median         Max/
whisker                   whisker
        ← IQR →
        ●                        ← outlier
```

- **Box:** Q1 to Q3 (IQR)
- **Line in box:** Median (Q2)
- **Whiskers:** Extend to min/max within 1.5×IQR
- **Points beyond whiskers:** Outliers

## 4.5 Scatter Plot Example

```
 y │          ●   ●
   │       ●    ●
   │     ●  ●
   │   ●  ●
   │  ●
   └──────────────── x
   Positive correlation shown
```

## 4.6 Common Visualization Mistakes

| Mistake | Problem | Fix |
|---|---|---|
| Truncated y-axis | Exaggerates differences | Start y-axis at 0 |
| 3D charts | Distorts perception | Use 2D charts |
| Too many colours | Confusing | Use consistent palette |
| Missing labels/titles | Ambiguous | Always label axes and add title |
| Pie chart with many slices | Unreadable | Use bar chart instead |
| Misleading bin widths | Changes histogram shape | Use uniform bins |
| Cherry-picking date ranges | Misleading trends | Show full time range |

## 4.7 Python Visualization Code

```python
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Histogram
plt.hist(df["age"], bins=20, edgecolor="black")
plt.title("Age Distribution")
plt.xlabel("Age"); plt.ylabel("Frequency")
plt.show()

# Scatter plot
plt.scatter(df["hours_studied"], df["exam_score"], alpha=0.5)
plt.title("Study Hours vs. Exam Score")
plt.xlabel("Hours"); plt.ylabel("Score")
plt.show()

# Box plot
df.boxplot(column="salary", by="department")
plt.show()

# Heatmap (correlation matrix)
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()
```

---

# 5. Machine Learning Basics

## 5.1 Types of Machine Learning

```
Machine Learning
├── Supervised Learning    (labelled data → predict label)
│   ├── Regression         (continuous output)
│   └── Classification     (discrete output)
├── Unsupervised Learning  (unlabelled data → find structure)
│   ├── Clustering
│   └── Dimensionality Reduction
└── Reinforcement Learning (agent learns via reward signals)
```

## 5.2 Supervised Learning

The model learns a **mapping from inputs to outputs** using labelled training data.

**Training:** Given (X, y) pairs, find function f such that f(X) ≈ y.

**Regression** – predict a **continuous** value:
- House price prediction
- Stock price forecasting
- Temperature prediction

**Classification** – predict a **category**:
- Email spam or not spam
- Disease diagnosis (positive/negative)
- Image recognition (cat, dog, bird)

## 5.3 Linear Regression

Fits a straight line through data to minimise the sum of squared errors.

**Model:**
```
ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
```

Where:
- `ŷ` = predicted value
- `β₀` = intercept
- `β₁...βₙ` = coefficients (weights)

**Cost function (Mean Squared Error):**
```
MSE = (1/n) * Σ (yᵢ − ŷᵢ)²
```

```python
from sklearn.linear_model import LinearRegression
import numpy as np

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 5, 4, 5])

model = LinearRegression()
model.fit(X, y)
print(f"Coefficient: {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")
predictions = model.predict([[6]])
```

## 5.4 Decision Trees

A tree-like model that makes decisions by splitting data based on feature thresholds.

```
         [Age > 30?]
        /           \
      Yes             No
  [Income > 50k?]   → Reject
  /         \
Yes           No
→ Approve   → Reject
```

**How it splits:** At each node, it selects the feature and threshold that best separates the classes. Common criteria:
- **Gini impurity** (classification) – measures disorder in a node
- **Information gain / Entropy** (classification)
- **MSE reduction** (regression)

**Gini impurity:**
```
Gini = 1 − Σ pᵢ²
```
where pᵢ is the proportion of class i. A pure node has Gini = 0.

**Advantages:**
- Easy to interpret
- Handles non-linear relationships
- Requires minimal data preprocessing

**Disadvantages:**
- Prone to overfitting (grows too deep)
- Unstable (small changes in data → different tree)
- Fixed with: pruning, Random Forest (ensemble of trees)

## 5.5 Unsupervised Learning

No labels provided. The model finds **hidden structure** in data.

## 5.6 K-Means Clustering

Groups data into **k clusters** by minimising intra-cluster distances.

**Algorithm:**
```
1. Randomly initialise k centroids
2. Assign each point to nearest centroid (Euclidean distance)
3. Recalculate centroids as mean of assigned points
4. Repeat steps 2–3 until centroids stop changing (convergence)
```

```python
from sklearn.cluster import KMeans
import numpy as np

X = np.array([[1,2],[1,4],[1,0],[10,2],[10,4],[10,0]])
kmeans = KMeans(n_clusters=2, random_state=0)
kmeans.fit(X)
print(kmeans.labels_)      # cluster assignment for each point
print(kmeans.cluster_centers_)  # centroid coordinates
```

**Choosing k:** Use the **elbow method** – plot inertia (within-cluster sum of squares) vs. k. The "elbow" point is the optimal k.

```
Inertia
   │ *
   │   *
   │     *
   │       *──────*─────
   └─────────────────── k
          ^ elbow (optimal k)
```

**Limitations of K-Means:**
- Must specify k in advance
- Sensitive to outliers (mean is pulled by extremes)
- Assumes spherical clusters of similar size
- May converge to local optima

---

# 6. Bias–Variance Tradeoff

## 6.1 Key Concepts

| Term | Definition |
|---|---|
| **Bias** | Error from wrong assumptions; model too simple. High bias = underfitting. |
| **Variance** | Error from sensitivity to small data fluctuations. High variance = overfitting. |
| **Noise** | Irreducible error inherent to the data |

**Total error:**
```
Total Error = Bias² + Variance + Irreducible Noise
```

## 6.2 Underfitting vs. Overfitting

| | Underfitting | Good Fit | Overfitting |
|---|---|---|---|
| **Bias** | High | Low | Low |
| **Variance** | Low | Low | High |
| **Training error** | High | Low | Very low |
| **Test error** | High | Low | High |
| **Complexity** | Too simple | Just right | Too complex |
| **Fix** | More complex model | — | Regularisation, more data |

## 6.3 The Bias–Variance Diagram

```
Error
   │
   │\              /
   │ \  Variance  /
   │  \          /
   │   \        /
   │    \  ●   /  ← optimal point (min total error)
   │  Bias\  /
   │      \/
   │
   └──────────────────────── Model Complexity →
     Simple                         Complex
   (underfitting)               (overfitting)
```

## 6.4 Training vs. Validation Error Curves

```
Error
   │
   │  Training error ─────────────────── (always decreases)
   │                     ●
   │                    / \
   │  Validation error /   \──────────── (U-shaped)
   │                  /
   └──────────────────────────────── Model Complexity
         Underfitting ↑ ↑ Overfitting
                   optimal
```

- **Left of optimal:** underfitting — both errors are high
- **Right of optimal:** overfitting — training error is low but validation error rises

## 6.5 Techniques to Reduce Overfitting

### Regularisation
Penalise large coefficients in the model to discourage complexity.

**Ridge regression (L2):** Adds `λΣβᵢ²` to cost function
**Lasso regression (L1):** Adds `λΣ|βᵢ|` to cost function (can zero out features)

| | L1 (Lasso) | L2 (Ridge) |
|---|---|---|
| Penalty | Sum of absolute weights | Sum of squared weights |
| Effect | Sparsity (some weights → 0) | All weights shrink, none zero |
| Use for | Feature selection | When all features matter |

### Other Techniques

| Technique | How it helps |
|---|---|
| **Cross-validation** | Better estimate of true generalisation error |
| **More training data** | Model sees more variation; harder to memorise |
| **Simpler model** | Fewer parameters = less capacity to overfit |
| **Dropout (Neural Nets)** | Randomly disable neurons during training |
| **Early stopping** | Stop training when validation error starts rising |
| **Data augmentation** | Artificially increase training set size |

---

# 7. Model Evaluation Metrics

## 7.1 Confusion Matrix

For binary classification, there are four possible outcomes:

|  | **Predicted Positive** | **Predicted Negative** |
|---|---|---|
| **Actual Positive** | True Positive (TP) | False Negative (FN) |
| **Actual Negative** | False Positive (FP) | True Negative (TN) |

- **TP:** Correctly predicted positive (e.g., correctly detected disease)
- **TN:** Correctly predicted negative (e.g., correctly cleared healthy patient)
- **FP (Type I Error):** Predicted positive, actually negative (e.g., healthy patient diagnosed with disease)
- **FN (Type II Error):** Predicted negative, actually positive (e.g., missed disease in sick patient)

## 7.2 Derived Metrics

### Accuracy
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```
**Proportion of all correct predictions.**

### Precision
```
Precision = TP / (TP + FP)
```
**Of all predicted positives, how many were actually positive?**
> Use when the cost of false positives is high (e.g., spam filter — don't want to mark real email as spam).

### Recall (Sensitivity / True Positive Rate)
```
Recall = TP / (TP + FN)
```
**Of all actual positives, how many did we correctly predict?**
> Use when the cost of false negatives is high (e.g., cancer screening — don't miss actual cases).

### F1 Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
**Harmonic mean of precision and recall.** Balances both.
> Use when you need a single metric that accounts for both FP and FN costs.

### Specificity (True Negative Rate)
```
Specificity = TN / (TN + FP)
```

## 7.3 Metric Selection Guide

| Situation | Best Metric |
|---|---|
| Balanced classes, symmetric costs | Accuracy |
| Imbalanced classes | F1, Precision, Recall |
| Minimise false positives | Precision |
| Minimise false negatives | Recall |
| Need both FP and FN control | F1 Score |
| Medical diagnosis | Recall (sensitivity) |
| Spam filtering | Precision |

## 7.4 Why Accuracy Can Be Misleading

**Example:** A dataset with 95% negative class and 5% positive class.

A model that **always predicts "negative"** achieves **95% accuracy** — but it is completely useless.

```
TP = 0, TN = 950, FP = 0, FN = 50
Accuracy = (0 + 950) / 1000 = 95%  ← looks good, but...
Recall = 0 / (0 + 50) = 0%         ← misses all real positives!
```

> **Always check class distribution and use appropriate metrics for imbalanced datasets.**

## 7.5 ROC Curve and AUC

The **ROC (Receiver Operating Characteristic) curve** plots True Positive Rate vs. False Positive Rate at various thresholds.

```
TPR │          ●●●●
    │       ●●●
    │     ●●
    │   ●●
    │ ●
    │●
    └─────────────── FPR
```

- **AUC (Area Under the Curve):** 1.0 = perfect classifier; 0.5 = random
- Useful for comparing models regardless of threshold

## 7.6 Regression Metrics

| Metric | Formula | Notes |
|---|---|---|
| **MAE** | (1/n) Σ |yᵢ − ŷᵢ| | Robust to outliers |
| **MSE** | (1/n) Σ (yᵢ − ŷᵢ)² | Penalises large errors more |
| **RMSE** | √MSE | Same units as y |
| **R²** | 1 − (SS_res/SS_tot) | Proportion of variance explained; 1 = perfect |

---

# 8. Cross Validation

## 8.1 Train/Test Split

The simplest evaluation approach: split data into two sets.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# 80% training, 20% testing
```

**Problem:** Single split can be misleading — results depend on which samples end up in train/test.

## 8.2 K-Fold Cross Validation

More reliable than a single train/test split.

**Procedure:**
```
1. Divide data into k equal folds
2. For each fold i from 1 to k:
     a. Use fold i as the validation set
     b. Train on all other (k−1) folds
     c. Record validation error
3. Final score = average of k validation errors
```

**Diagram (k=5):**
```
Fold 1: [Test ][Train][Train][Train][Train]
Fold 2: [Train][Test ][Train][Train][Train]
Fold 3: [Train][Train][Test ][Train][Train]
Fold 4: [Train][Train][Train][Test ][Train]
Fold 5: [Train][Train][Train][Train][Test ]
         ──────────────────────────────────
         Average of 5 validation scores
```

**Python implementation:**
```python
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

print(f"Scores: {scores}")
print(f"Mean: {scores.mean():.3f}")
print(f"Std:  {scores.std():.3f}")
```

## 8.3 Stratified K-Fold

For **classification** with imbalanced classes, use stratified folds to ensure each fold has the same proportion of classes as the full dataset.

```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5)
for train_idx, val_idx in skf.split(X, y):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
```

## 8.4 Leave-One-Out Cross Validation (LOOCV)

Special case where k = n (each fold has one sample as test). Very computationally expensive but uses maximum training data. Best for small datasets.

## 8.5 Why Cross Validation Is Better

| Aspect | Single Split | K-Fold CV |
|---|---|---|
| Estimate reliability | Low (depends on split) | High (averaged over k splits) |
| Data usage | One fixed partition | Every sample used for both training and testing |
| Overfitting detection | Limited | Better |
| Computational cost | Low | k times higher |

> **Key principle:** Cross validation gives a more honest estimate of how the model will perform on unseen data.

---

# 9. Feature Engineering

## 9.1 Why Feature Engineering Matters

> "Better features beat better models."

Even a simple model performs well when given informative features. Feature engineering transforms raw data into representations that help the model learn.

## 9.2 Feature Selection

Choose the **most relevant features** and discard irrelevant or redundant ones.

**Why it matters:**
- Reduces overfitting
- Speeds up training
- Improves interpretability

**Methods:**

| Method | Description |
|---|---|
| **Filter methods** | Score features individually (correlation, chi-square). Fast, ignores interactions. |
| **Wrapper methods** | Search over feature subsets using model performance (RFE — Recursive Feature Elimination). Slow but accurate. |
| **Embedded methods** | Feature selection built into the model (Lasso, tree importance). Balanced. |

```python
from sklearn.feature_selection import SelectKBest, f_classif

selector = SelectKBest(f_classif, k=10)  # select top 10 features
X_selected = selector.fit_transform(X, y)
```

## 9.3 Feature Extraction

Create **new features** from existing ones that capture meaningful information.

**Examples:**
```python
# Date decomposition
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

# Age from birthdate
df["age"] = 2024 - df["birth_year"]

# Interaction terms
df["area"] = df["length"] * df["width"]

# Ratio features
df["price_per_sqft"] = df["price"] / df["area"]
```

**Text features:**
```python
# TF-IDF vectorisation (converts text to numeric features)
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer(max_features=1000)
X_text = vectorizer.fit_transform(df["text"])
```

## 9.4 Feature Transformation

Modify feature distributions to make them more suitable for ML algorithms.

### Log Transformation
For **right-skewed** features (e.g., income, house prices):
```python
import numpy as np
df["log_price"] = np.log1p(df["price"])   # log(1 + x) handles zeros
```

### Standardisation (Z-score normalisation)
```
z = (x − μ) / σ
```
Transforms features to mean=0, std=1. Required for algorithms using distances (KNN, SVM, PCA).

```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Min-Max Normalisation
```
x_norm = (x − x_min) / (x_max − x_min)
```
Scales values to [0, 1]. Sensitive to outliers.

```python
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_norm = scaler.fit_transform(X)
```

### Encoding Categorical Variables

```python
# One-hot encoding (for nominal categories — no order)
pd.get_dummies(df["colour"])
# colour_red  colour_blue  colour_green
#     1           0             0

# Label encoding (for ordinal categories — has order)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df["size_encoded"] = le.fit_transform(df["size"])  # small=0, medium=1, large=2
```

---

# 10. Natural Language Processing

## 10.1 What is NLP?

**Natural Language Processing (NLP)** is the branch of AI/data science that deals with analysing, understanding, and generating human language (text and speech).

**Applications:** Sentiment analysis, machine translation, chatbots, search engines, named entity recognition, text summarisation.

## 10.2 Text Preprocessing Pipeline

```
Raw Text
   ↓
Lowercasing
   ↓
Tokenisation
   ↓
Stopword Removal
   ↓
Stemming / Lemmatisation
   ↓
Feature Representation (Bag of Words / TF-IDF)
   ↓
Model Input
```

## 10.3 Tokenisation

**Tokenisation** splits text into smaller units (tokens) — typically words or sentences.

```python
import nltk
nltk.download("punkt")
from nltk.tokenize import word_tokenize, sent_tokenize

text = "The quick brown fox jumps over the lazy dog."

# Word tokenisation
tokens = word_tokenize(text)
# ['The', 'quick', 'brown', 'fox', 'jumps', 'over', 'the', 'lazy', 'dog', '.']

# Sentence tokenisation
sentences = sent_tokenize("Hello world. How are you? I am fine.")
# ['Hello world.', 'How are you?', 'I am fine.']
```

**Challenges:**
- Contractions: "don't" → "do" + "n't" or "do not"?
- Hyphens: "well-known" → one or two tokens?
- Abbreviations: "Dr." — is the period part of the token or a sentence boundary?
- Emojis, URLs, hashtags in social media

## 10.4 Stopword Removal

**Stopwords** are common words that carry little meaningful information (e.g., "the", "is", "a", "and").

Removing them reduces noise and feature dimensionality.

```python
from nltk.corpus import stopwords
import nltk
nltk.download("stopwords")

stop_words = set(stopwords.words("english"))
filtered = [word for word in tokens if word.lower() not in stop_words]
# Result: ['quick', 'brown', 'fox', 'jumps', 'lazy', 'dog', '.']
```

**Caution:** Some applications (like sentiment analysis) may need stopwords. "Not good" becomes "good" if "not" is removed — wrong sentiment!

## 10.5 Stemming

**Stemming** reduces a word to its root form by removing suffixes — a heuristic, rule-based process.

```python
from nltk.stem import PorterStemmer
stemmer = PorterStemmer()

print(stemmer.stem("running"))    # run
print(stemmer.stem("studies"))    # studi  ← not a real word!
print(stemmer.stem("happily"))    # happili ← aggressive reduction
```

**Pros:** Fast, simple
**Cons:** Can produce non-words; over-aggressively strips suffixes

## 10.6 Lemmatisation

**Lemmatisation** reduces a word to its **lemma** (dictionary form) using vocabulary and morphological analysis.

```python
from nltk.stem import WordNetLemmatizer
import nltk
nltk.download("wordnet")

lemmatizer = WordNetLemmatizer()

print(lemmatizer.lemmatize("running", pos="v"))  # run
print(lemmatizer.lemmatize("studies", pos="v"))  # study  ← real word!
print(lemmatizer.lemmatize("better", pos="a"))   # good   ← adjective form
```

**Pros:** Produces valid words; context-aware
**Cons:** Slower than stemming; requires POS (Part-Of-Speech) tags for best results

| | Stemming | Lemmatisation |
|---|---|---|
| Speed | Fast | Slower |
| Output | May not be a real word | Always a valid word |
| Approach | Rule-based heuristic | Dictionary-based |
| Example | "studies" → "studi" | "studies" → "study" |

## 10.7 Named Entity Recognition (NER)

**NER** identifies and classifies named entities in text into categories such as person, organisation, location, date, money.

```
"Barack Obama was the 44th president of the United States."
      ↑                                         ↑
  PERSON                                     GPE (location)

"Apple announced the iPhone in Cupertino on January 9, 2007."
   ↑ ORG          ↑ PRODUCT  ↑ GPE            ↑ DATE
```

```python
import spacy
nlp = spacy.load("en_core_web_sm")

doc = nlp("Apple was founded by Steve Jobs in Cupertino.")
for ent in doc.ents:
    print(f"{ent.text} → {ent.label_}")
# Apple → ORG
# Steve Jobs → PERSON
# Cupertino → GPE
```

## 10.8 Bag of Words (BoW)

Represents text as a vector of word counts. Ignores grammar and word order.

```
Sentence 1: "the cat sat"    → [1, 1, 1, 0, 0]
Sentence 2: "the dog ran"    → [1, 0, 0, 1, 1]
Vocabulary:  the cat sat dog ran
```

## 10.9 TF-IDF

**Term Frequency–Inverse Document Frequency** weighs words by how important they are to a specific document relative to the whole corpus.

```
TF(t, d)  = (occurrences of term t in document d) / (total terms in d)
IDF(t)    = log(N / df(t))    where N = total docs, df(t) = docs containing t
TF-IDF    = TF × IDF
```

Common words (low IDF) get downweighted; rare informative words (high IDF) are emphasised.

---

# 11. Graphs and Network Analysis

## 11.1 Graph Fundamentals

A **graph** G = (V, E) consists of:
- **Vertices (nodes)** V: entities (people, web pages, cities)
- **Edges (links)** E: relationships between entities (friendships, hyperlinks, roads)

```
      A ──── B
      │ \    │
      │  \   │
      C    D ─ E
```

## 11.2 Types of Graphs

| Type | Description | Example |
|---|---|---|
| **Undirected** | Edges have no direction | Facebook friendships |
| **Directed (Digraph)** | Edges have direction (A→B ≠ B→A) | Twitter follows, web links |
| **Weighted** | Edges have numerical weights | Road distances, connection strength |
| **Unweighted** | All edges equal | Social connections |
| **Connected** | Path exists between every pair | Single-component network |
| **Bipartite** | Two disjoint sets, edges only cross between sets | Users and movies (ratings) |

## 11.3 Graph Representations

**Adjacency Matrix:** 
- Entry [i][j] = 1 if edge exists between node i and j
- Space: O(V²)

```
    A B C D
A [ 0 1 1 1 ]
B [ 1 0 0 0 ]
C [ 1 0 0 0 ]
D [ 1 0 0 1 ]
```

**Adjacency List:**
- Each node stores a list of its neighbours
- Space: O(V + E) — better for sparse graphs

```
A: [B, C, D]
B: [A]
C: [A]
D: [A, D]
```

## 11.4 Centrality Measures

Centrality measures identify the most **important** or **influential** nodes in a network.

| Measure | Definition | Best For | Formula |
|---|---|---|---|
| **Degree centrality** | Number of direct connections | Social hubs | degree(v) / (n−1) |
| **Betweenness centrality** | How often a node lies on shortest paths between others | Bridges/brokers | Σ σ(s,t|v) / σ(s,t) |
| **Closeness centrality** | Average distance to all other nodes | Efficient spreaders | (n−1) / Σ d(v,u) |
| **Eigenvector centrality** | Importance based on quality of connections | Influential nodes | PageRank uses this |
| **PageRank** | Recursive importance (used by Google) | Web ranking | Iterative computation |

**Intuition:**
- **Degree:** You know many people (but not necessarily influential ones)
- **Betweenness:** You are a bridge between communities
- **Closeness:** You can quickly reach anyone in the network
- **Eigenvector/PageRank:** You know important people

## 11.5 NetworkX Example

```python
import networkx as nx
import matplotlib.pyplot as plt

# Create graph
G = nx.Graph()
G.add_nodes_from(["Alice", "Bob", "Carol", "Dave"])
G.add_edges_from([("Alice","Bob"), ("Alice","Carol"), 
                  ("Bob","Dave"), ("Carol","Dave")])

# Basic properties
print(f"Nodes: {G.number_of_nodes()}")   # 4
print(f"Edges: {G.number_of_edges()}")   # 4

# Degree (number of connections per node)
print(dict(G.degree()))  # {'Alice': 2, 'Bob': 2, 'Carol': 2, 'Dave': 2}

# Centrality
print(nx.degree_centrality(G))
print(nx.betweenness_centrality(G))
print(nx.closeness_centrality(G))
print(nx.pagerank(G))

# Shortest path
path = nx.shortest_path(G, "Alice", "Dave")
print(f"Shortest path: {path}")  # ['Alice', 'Bob', 'Dave']

# Visualise
nx.draw(G, with_labels=True, node_color="lightblue", 
        node_size=1500, font_size=10)
plt.show()
```

## 11.6 Key Graph Metrics

| Metric | Definition |
|---|---|
| **Diameter** | Longest shortest path in the graph |
| **Average path length** | Mean of all shortest paths |
| **Clustering coefficient** | How connected a node's neighbours are to each other |
| **Density** | Ratio of actual edges to possible edges |
| **Connected components** | Number of separate subgraphs |

## 11.7 Real-World Network Applications

| Domain | Application |
|---|---|
| Social networks | Community detection, influence spreading |
| Web | PageRank for search, hyperlink analysis |
| Biology | Protein interaction networks, disease spreading |
| Transport | Route optimisation, traffic flow |
| Cybersecurity | Anomaly detection in network traffic |
| Finance | Systemic risk, contagion modelling |

---

# 12. Python Libraries Used in the Module

## 12.1 NumPy

**Purpose:** Efficient numerical computing; multi-dimensional arrays.

```python
import numpy as np
a = np.array([1, 2, 3])
print(np.mean(a))       # 2.0
print(np.std(a))        # 0.816
print(np.dot(a, a))     # 14 (dot product)
print(np.linalg.norm(a)) # 3.742 (Euclidean norm)
```

**Key features:** Vectorised ops, broadcasting, linear algebra, random number generation.

## 12.2 Pandas

**Purpose:** Data manipulation and analysis with labelled data structures.

```python
import pandas as pd
df = pd.DataFrame({"name":["Alice","Bob"], "score":[85, 92]})
df["grade"] = df["score"].apply(lambda x: "A" if x >= 90 else "B")
```

**Key features:** DataFrame, Series, groupby, merge/join, time series, I/O (CSV, Excel, SQL).

## 12.3 Matplotlib

**Purpose:** Static, animated, and interactive visualisations.

```python
import matplotlib.pyplot as plt
plt.plot([1,2,3], [4,5,6], marker="o", color="blue")
plt.title("Line Chart"); plt.xlabel("X"); plt.ylabel("Y")
plt.savefig("chart.png"); plt.show()
```

**Key features:** Line, bar, scatter, histogram, pie charts; full customisation; subplots.

## 12.4 Seaborn

**Purpose:** Statistical visualisations built on Matplotlib; prettier defaults.

```python
import seaborn as sns
sns.histplot(df["age"], kde=True)     # histogram with density curve
sns.boxplot(x="dept", y="salary", data=df)
sns.heatmap(df.corr(), annot=True)
```

## 12.5 scikit-learn

**Purpose:** Machine learning — preprocessing, models, evaluation, pipelines.

```python
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Full pipeline example
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)     # use same scaler!

model = LogisticRegression()
model.fit(X_train_s, y_train)
preds = model.predict(X_test_s)
print(classification_report(y_test, preds))
```

## 12.6 NLTK

**Purpose:** Natural language processing — tokenisation, stopwords, stemming, tagging, NER.

```python
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download(["punkt","stopwords","wordnet"])

text = "The students are studying data science enthusiastically."
tokens = word_tokenize(text.lower())
stop = set(stopwords.words("english"))
filtered = [t for t in tokens if t.isalpha() and t not in stop]
lemmatizer = WordNetLemmatizer()
lemmas = [lemmatizer.lemmatize(t, pos="v") for t in filtered]
print(lemmas)  # ['student', 'study', 'data', 'science', 'enthusiastically']
```

## 12.7 NetworkX

**Purpose:** Creation, manipulation, and study of complex networks and graphs.

```python
import networkx as nx
G = nx.karate_club_graph()   # built-in example graph
print(nx.info(G))
communities = nx.algorithms.community.greedy_modularity_communities(G)
```

---

# 13. Exam Strategy

## 13.1 How to Approach CM3005 Questions

**MCQ Questions (1–2 marks):**
- Eliminate wrong answers first
- Watch for: "always", "never", "all" — usually false
- Know definitions precisely

**Short Answer (3–5 marks):**
- Define → Explain → Example
- Use technical vocabulary
- Include relevant formula if applicable

**Extended Answer (6–10 marks):**
- Structure your answer: definition, explanation, example, evaluation
- Include diagrams if relevant (even ASCII)
- Address all parts of the question

## 13.2 Model Answer: Supervised vs. Unsupervised Learning (6 marks)

**Question:** Explain the difference between supervised and unsupervised learning. Give one example of each.

**Model Answer:**

*Supervised learning* is a machine learning paradigm in which a model is trained on a labelled dataset, where each input sample X is paired with a corresponding output label y. The model learns a mapping f(X) → y and can predict labels for unseen inputs. Examples include linear regression (predicting house prices) and logistic regression/decision trees (classifying email as spam or not spam).

*Unsupervised learning* involves training on data without labels. The algorithm discovers hidden structure or patterns in the data independently. Examples include K-Means clustering (grouping customers by purchasing behaviour) and PCA (reducing feature dimensionality for visualisation).

**Key difference:** Supervised learning requires labelled training data and produces a predictive model; unsupervised learning operates on unlabelled data and aims to find structure.

## 13.3 Model Answer: Bias–Variance Tradeoff (8 marks)

**Question:** Explain the bias–variance tradeoff and how it relates to model complexity.

**Model Answer:**

The **bias–variance tradeoff** describes the fundamental tension in machine learning between two sources of prediction error.

**Bias** is the error caused by overly simplistic assumptions in the model. A high-bias model fails to capture the true underlying patterns — this is called *underfitting*. For example, fitting a linear model to clearly non-linear data produces high bias.

**Variance** is the error caused by the model being too sensitive to small fluctuations in training data. A high-variance model memorises the training data and performs poorly on new data — this is called *overfitting*. A very deep decision tree with no pruning is a typical high-variance model.

The total error is:
```
Total Error = Bias² + Variance + Irreducible Noise
```

As model complexity increases, bias decreases (model becomes more expressive) but variance increases. The optimal model minimises total error at the point where the sum of bias² and variance is lowest.

To reduce overfitting: apply regularisation (L1/L2), collect more training data, use cross-validation for model selection, or use a simpler model. To reduce underfitting: use a more complex model, add more features, or train longer.

## 13.4 Model Answer: Cross Validation (5 marks)

**Question:** What is k-fold cross validation and why is it preferred over a single train/test split?

**Model Answer:**

**K-fold cross validation** is a technique for evaluating a model's generalisation performance. The dataset is divided into k equal-sized folds. In each of k iterations, one fold serves as the validation set while the remaining k−1 folds are used for training. The model is trained and evaluated k times, and the final performance metric is the average over all k iterations.

This is preferred over a single train/test split for several reasons:
1. **More reliable estimate:** The performance is averaged over k different data splits, reducing dependence on a single lucky or unlucky partition.
2. **Full data utilisation:** Every sample is used for validation exactly once and for training k−1 times.
3. **Better overfitting detection:** Multiple evaluations reveal whether good performance was coincidental.

Typical values: k = 5 or k = 10 balance computational cost with reliability.

## 13.5 Model Answer: Feature Engineering (5 marks)

**Question:** What is feature engineering and why is it important?

**Model Answer:**

**Feature engineering** is the process of using domain knowledge to transform raw data into informative representations (features) that improve the performance of machine learning models.

It encompasses three activities:
- **Feature selection:** Identifying and keeping only the most relevant features (e.g., removing redundant columns), which reduces overfitting and speeds up training.
- **Feature extraction:** Creating new features from existing ones (e.g., extracting `age` from `birth_year`, computing `price_per_sqft` from `price` and `area`).
- **Feature transformation:** Modifying distributions (e.g., log-transforming skewed features, standardising to zero mean and unit variance) so algorithms work more effectively.

Feature engineering is important because most ML algorithms are sensitive to the representation of input data. Even a simple model can outperform a complex one if given well-engineered features. It embeds human domain knowledge directly into the data representation.

---

# 14. Most Common Exam Questions

## Q1: Explain the confusion matrix and derive the main metrics

**Answer:**
A confusion matrix summarises the performance of a classification model by counting the four types of outcomes for binary classification:

| | Predicted Positive | Predicted Negative |
|---|---|---|
| Actual Positive | True Positive (TP) | False Negative (FN) |
| Actual Negative | False Positive (FP) | True Negative (TN) |

Derived metrics:
- **Accuracy** = (TP + TN) / (TP + TN + FP + FN) — overall correctness
- **Precision** = TP / (TP + FP) — of predicted positives, how many are correct
- **Recall** = TP / (TP + FN) — of actual positives, how many did we find
- **F1** = 2 × Precision × Recall / (Precision + Recall) — harmonic mean of both

**Numerical example:** TP=80, TN=70, FP=10, FN=20
- Accuracy = 150/180 = 83.3%
- Precision = 80/90 = 88.9%
- Recall = 80/100 = 80.0%
- F1 = 2 × 0.889 × 0.80 / (0.889 + 0.80) = 84.2%

---

## Q2: Compare regression models for house price prediction

**Answer:**
For house price prediction (continuous output), appropriate regression approaches include:

| Model | Strengths | Weaknesses |
|---|---|---|
| Linear Regression | Interpretable, fast | Assumes linearity; poor on non-linear data |
| Ridge Regression | Handles multicollinearity; reduces overfitting via L2 | Still linear |
| Decision Tree Regressor | Captures non-linearity; interpretable | Prone to overfitting |
| Random Forest | Handles non-linearity; robust; high accuracy | Less interpretable; slow |
| Gradient Boosting | Often best accuracy | Slow to train; many hyperparameters |

**Evaluation metrics:** MSE, RMSE, MAE, R². Choose based on whether outliers matter: use MAE if they do not; RMSE if large errors should be penalised more heavily.

---

## Q3: Explain tokenisation challenges in NLP

**Answer:**
Tokenisation is the process of splitting text into individual tokens (words or sentences). Key challenges include:

1. **Contractions:** "don't" — should this be one token or two ("do" + "n't")?
2. **Hyphenated words:** "well-known" — one or two tokens?
3. **Abbreviations and periods:** "Dr. Smith" vs. end of sentence.
4. **Numbers and punctuation:** "£1,000.00" — how to split?
5. **Multi-word expressions:** "New York" should be one entity, not two tokens.
6. **Social media:** Hashtags (#DataScience), mentions (@user), emojis, and URLs need special handling.
7. **Language-specific rules:** Agglutinative languages (e.g., German, Turkish) form very long compound words.

---

## Q4: Explain network centrality measures

**Answer:**
Centrality measures identify the most important or influential nodes in a network.

**Degree centrality** counts direct connections. A node with many friends in a social network has high degree centrality. Formula: degree(v) / (n−1).

**Betweenness centrality** measures how often a node appears on the shortest path between other pairs of nodes. High betweenness nodes act as bridges or brokers between communities. Removing them can fragment the network.

**Closeness centrality** measures how quickly a node can reach all others. Nodes with high closeness are efficient spreaders of information. Formula: (n−1) / sum of shortest path distances.

**Eigenvector centrality / PageRank** measures importance recursively — you are important if you are connected to important nodes. Used by Google's PageRank to rank web pages.

**Example:** In a company, the CEO might have high degree centrality; a key middle manager who connects departments might have high betweenness; an office assistant who knows everyone might have high closeness.

---

## Q5: Interpret training vs. validation curves

**Answer:**
When plotting model error vs. model complexity (or training epochs):

- If **both training and validation error are high** → underfitting (high bias). The model is too simple. Fix: increase complexity, add features.

- If **training error is low but validation error is high** → overfitting (high variance). The model has memorised training data. Fix: regularisation, more data, simpler model, cross-validation for selection.

- If **both errors decrease and converge to a similar low value** → good fit.

When plotting error vs. **training set size:**
- If training and validation error converge but are both high → more data won't help much; model complexity is the issue.
- If there's a large gap → more data should help close the gap.

---

## Q6: Explain why correlation does not imply causation

**Answer:**
Correlation measures a statistical association between two variables. Causation means one variable directly causes a change in another.

A correlation can arise from:
1. **Direct causation:** X does cause Y (rare to confirm without experiment)
2. **Reverse causation:** Y causes X, not the other way around
3. **Confounding variable:** A third variable Z causes both X and Y
4. **Coincidence/spurious correlation:** Statistical coincidence with no meaningful relationship

**Classic example:** Ice cream sales and drowning rates are positively correlated — but ice cream doesn't cause drowning. Hot weather (confounder) causes both.

To establish causation, controlled experiments (randomised controlled trials) or causal inference methods (instrumental variables, difference-in-differences) are needed.

---

# 15. One-Page Cheat Sheet

```
╔══════════════════════════════════════════════════════════════════════════════╗
║         CM3005 DATA SCIENCE — EXAM CHEAT SHEET                             ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  STATISTICS FORMULAS                                                        ║
║  Mean:       x̄ = (1/n) Σxᵢ                                                 ║
║  Variance:   s² = (1/(n-1)) Σ(xᵢ - x̄)²  [sample]                          ║
║  Std Dev:    s = √s²                                                        ║
║  Corr:       r = Σ[(xᵢ-x̄)(yᵢ-ȳ)] / √[Σ(xᵢ-x̄)² · Σ(yᵢ-ȳ)²]              ║
║  IQR:        Q3 - Q1     Outlier: < Q1-1.5×IQR or > Q3+1.5×IQR            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  DISTRIBUTIONS                                                              ║
║  Leptokurtic: tall/sharp peaks, heavy tails   (kurtosis > 3)               ║
║  Platykurtic: flat/wide                        (kurtosis < 3)               ║
║  Mesokurtic:  normal bell curve                (kurtosis ≈ 3)               ║
║  Right skew:  Mean > Median > Mode  |  Left skew: Mode > Median > Mean     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  CONFUSION MATRIX & METRICS                                                 ║
║  ┌──────────┬──────────┐    Accuracy  = (TP+TN)/(TP+TN+FP+FN)             ║
║  │    TP    │    FN    │    Precision = TP/(TP+FP)  ← minimise FP          ║
║  ├──────────┼──────────┤    Recall    = TP/(TP+FN)  ← minimise FN          ║
║  │    FP    │    TN    │    F1        = 2·P·R/(P+R)                        ║
║  └──────────┴──────────┘    R²        = 1 - SS_res/SS_tot                  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  BIAS-VARIANCE                                                              ║
║  Total Error = Bias² + Variance + Irreducible Noise                        ║
║  High bias → underfitting (too simple)                                      ║
║  High variance → overfitting (too complex)                                  ║
║  Fix overfitting: L1/L2 reg, more data, simpler model, cross-validation    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  ML ALGORITHMS                                                              ║
║  Linear Regression: ŷ = β₀ + β₁x₁ + ... + βₙxₙ    MSE = (1/n)Σ(y-ŷ)²   ║
║  K-Means: assign to nearest centroid, recalculate mean, repeat             ║
║  Decision Tree: split on best feature (min Gini / max info gain)           ║
║  Gini = 1 - Σpᵢ²   (0 = pure, 0.5 = max impurity for binary)             ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  K-FOLD CROSS VALIDATION                                                   ║
║  Split into k folds. Train on k-1, validate on 1. Repeat k times.         ║
║  Final score = average of k validation scores.                              ║
║  Stratified: ensures class balance in each fold.                            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  NLP PIPELINE                                                               ║
║  Raw Text → Lowercase → Tokenise → Remove Stopwords →                      ║
║  Stem/Lemmatise → BoW or TF-IDF → Model                                   ║
║  TF-IDF = TF × log(N/df)   Lemma > Stem (produces real words)             ║
║  NER: Person, ORG, GPE, DATE, MONEY extracted from text                    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  GRAPH/NETWORK                                                              ║
║  Degree centrality:      direct connections / (n-1)                        ║
║  Betweenness centrality: node on shortest paths between others             ║
║  Closeness centrality:   (n-1) / sum of shortest distances                 ║
║  PageRank:               importance from connections to important nodes     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  DATA SCIENCE PIPELINE                                                      ║
║  Collect → Clean → EDA → Feature Eng → Model → Evaluate → Deploy → Monitor║
╠══════════════════════════════════════════════════════════════════════════════╣
║  KEY PYTHON LIBRARIES                                                       ║
║  NumPy:       arrays, vectorised maths                                      ║
║  Pandas:      DataFrames, groupby, merge                                    ║
║  Matplotlib:  plots (hist, scatter, bar, line)                              ║
║  sklearn:     ML models, metrics, preprocessing, cross-validation           ║
║  NLTK:        tokenise, stopwords, stem, lemmatise, NER                    ║
║  NetworkX:    graphs, centrality, shortest paths                            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  EXAM ANSWER STRUCTURE                                                      ║
║  1. Define   2. Explain   3. Example   4. Formula/Diagram   5. Evaluate    ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

---

## Quick Reference: When to Use What

| Goal | Tool/Technique |
|---|---|
| Continuous prediction | Linear/Ridge/Lasso Regression |
| Binary classification | Logistic Regression, Decision Tree, SVM |
| Grouping unlabelled data | K-Means, DBSCAN |
| Reduce dimensionality | PCA |
| Avoid overfitting | Regularisation, Cross-validation |
| Imbalanced classes | F1 / Recall over Accuracy |
| Text preprocessing | Tokenise → Stopwords → Lemmatise → TF-IDF |
| Network analysis | NetworkX, Centrality measures |
| Large arrays efficiently | NumPy vectorisation |
| Tabular data manipulation | Pandas DataFrame |

---

*End of CM3005 Data Science Exam Preparation Guide*

*Produced for University of London BSc Computer Science — Good luck on the exam!*
