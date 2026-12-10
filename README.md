# 🌳 Iris Species Detection using Decision Tree

A machine learning classification project using the **Decision Tree (CART)** algorithm to predict Iris flower species (*Setosa*, *Versicolour*, *Virginica*) based on sepal and petal measurements.

---

## 🧠 How It Works
A **Decision Tree** works like a flowchart—asking a sequence of simple **If–Else** threshold questions to split data into pure groups until reaching a final prediction (**Leaf Node**).

* **Root Node:** Starting point containing the full dataset.
* **Decision Node:** Splits data based on the best feature threshold.
* **Leaf Node:** Final output class prediction.
* **Gini / Entropy:** Metrics used to measure node impurity and pick the best split.
* **`max_depth`:** Controls tree height to prevent **overfitting**.

---

## ⚙️ Workflow
1. **Load Data:** Scikit-learn Iris dataset (`150` samples × `4` features).
2. **Split Data:** 75% Training / 25% Testing (`random_state=0`).
3. **Train & Tune:** Fit `DecisionTreeClassifier` and find the optimal `max_depth`.
4. **Evaluate:** Predict on test data and check accuracy.

---

## ⚖️ Pros & Cons
* **Pros:** Easy to visualize and explain, handles mixed data types, requires no feature scaling.
* **Cons:** Prone to overfitting if unpruned, sensitive to small data changes.

---

## 🚀 Quick Start

```bash
pip install scikit-learn pandas matplotlib
```

```python
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load & split dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Train & evaluate
model = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=0)
model.fit(X_train, y_train)

print(f"Accuracy: {accuracy_score(y_test, model.predict(X_test)):.2%}")
```
