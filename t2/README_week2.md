# 🤖 Project 2 — Data Classification Using AI

> **DecodeLabs Industrial Training Kit | Batch 2026**
> **Week 2 | Artificial Intelligence Internship**

---

## 📌 Overview

This project implements a complete end-to-end **Supervised Machine Learning pipeline** for data classification. Using the classic Iris flower dataset, I built a K-Nearest Neighbors (KNN) classifier that achieves **96.67% accuracy** and an **F1 Score of 0.9666** — proving the model is genuinely intelligent, not just lucky.

---

## 🎯 Objective

Build a basic classification model using a small dataset by applying the full supervised learning pipeline: data loading → preprocessing → model training → evaluation.

---

## 📊 Dataset — The Iris Benchmark

| Property | Value |
|----------|-------|
| Total Samples | 150 (balanced) |
| Classes | 3 (Setosa, Versicolor, Virginica) |
| Features | 4 (Sepal Length, Sepal Width, Petal Length, Petal Width) |
| Source | `sklearn.datasets.load_iris()` |

---

## 🧰 Tech Stack

| Library | Purpose |
|---------|---------|
| Python 3.13 | Core language |
| Scikit-learn | KNN model, StandardScaler, train_test_split |
| Pandas | Data loading and exploration |
| NumPy | Numerical operations |
| Matplotlib | Visualization dashboard |
| Seaborn | Confusion matrix heatmap |

---

## ⚙️ Full Pipeline — IPO Framework

```
INPUT               PROCESS                  OUTPUT
─────────────────────────────────────────────────────
Iris Dataset   →   StandardScaler       →   Confusion Matrix
Feature Scale  →   80/20 Train-Test     →   F1 Score
               →   KNN (Elbow Method)   →   Accuracy Report
```

### Step-by-step breakdown:

**Step 1 — Load Dataset**
```python
from sklearn.datasets import load_iris
iris = load_iris()
X, y = iris.data, iris.target
```

**Step 2 — Feature Scaling**
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test  = scaler.transform(X_test_raw)   # Never fit on test!
```

**Step 3 — Train-Test Split (80/20)**
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42,
    shuffle=True, stratify=y
)
```

**Step 4 — Find Optimal K (Elbow Method)**
```python
error_rates = []
for k in range(1, 21):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    error_rates.append(1 - accuracy_score(y_test, knn.predict(X_test)))
optimal_k = k_range[np.argmin(error_rates)]  # → K=1
```

**Step 5 — Train & Predict**
```python
model = KNeighborsClassifier(n_neighbors=optimal_k)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

**Step 6 — Evaluate**
```python
from sklearn.metrics import confusion_matrix, f1_score
cm = confusion_matrix(y_test, predictions)
f1 = f1_score(y_test, predictions, average='weighted')
```

---

## 📈 Results

| Metric | Value |
|--------|-------|
| **Accuracy** | **96.67%** |
| **Weighted F1 Score** | **0.9666** |
| Optimal K | 1 |
| Train Samples | 120 (80%) |
| Test Samples | 30 (20%) |
| Misclassified | 1 out of 30 |

### Per-Class Performance

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Setosa | 1.00 | 1.00 | 1.00 ✅ |
| Versicolor | 0.91 | 1.00 | 0.95 ✅ |
| Virginica | 1.00 | 0.90 | 0.95 ⚠️ |

---

## 💡 Key Concepts Learned

**StandardScaler** — KNN uses distance to classify. Without scaling, features with larger numeric ranges dominate the distance calculation unfairly. Scaling makes every feature equal.

**Train-Test Split** — Testing on training data gives a false perfect score (like giving students the answer key). The test set must be data the model has never seen.

**Elbow Method** — A systematic way to find the best K value by plotting error rate against K and picking the "elbow" point.

**F1 Score vs Accuracy** — Accuracy can be misleading on imbalanced data (the "99% Accuracy Mirage"). F1 Score balances Precision and Recall, giving a more honest evaluation.

**Confusion Matrix** — Shows exactly which classes are being confused with each other. Much more informative than a single accuracy number.

---

## 🚀 How to Run

```bash
# Install dependencies
py -m pip install scikit-learn pandas numpy matplotlib seaborn

# Run the project
py iris_knn_project2.py
```

**Output files generated:**
- `project2_iris_knn.png` — Full 9-panel visualization dashboard

---

## 📁 Project Structure

```
project2/
│
├── iris_knn_project2.py       # Main script
├── project2_iris_knn.png      # Output dashboard
└── README.md                  # This file
```

---

## 🏢 About DecodeLabs

**DecodeLabs** | Greater Lucknow, India
🌐 [www.decodelabs.tech](http://www.decodelabs.tech) | 📧 decodelabs.tech@gmail.com

---

*"In imbalanced data, accuracy is a lie. We must look deeper."*
*— DecodeLabs Project 2*
