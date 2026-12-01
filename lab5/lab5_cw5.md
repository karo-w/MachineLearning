# lab5_cw5

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score,
    recall_score,
    f1_score,
    auc,
    roc_curve,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
```

```python
df = pd.read_csv("../pliki/iris.csv")
df
```

```
      Id  SepalLengthCm  SepalWidthCm  PetalLengthCm  PetalWidthCm  \
0      1            5.1           3.5            1.4           0.2   
1      2            4.9           3.0            1.4           0.2   
2      3            4.7           3.2            1.3           0.2   
3      4            4.6           3.1            1.5           0.2   
4      5            5.0           3.6            1.4           0.2   
..   ...            ...           ...            ...           ...   
145  146            6.7           3.0            5.2           2.3   
146  147            6.3           2.5            5.0           1.9   
147  148            6.5           3.0            5.2           2.0   
148  149            6.2           3.4            5.4           2.3   
149  150            5.9           3.0            5.1           1.8   

            Species  
0       Iris-setosa  
1       Iris-setosa  
2       Iris-setosa  
3       Iris-setosa  
4       Iris-setosa  
..              ...  
145  Iris-virginica  
146  Iris-virginica  
147  Iris-virginica  
148  Iris-virginica  
149  Iris-virginica  

[150 rows x 6 columns]
```

```python
X = df.drop(columns=["Species", "Id"])
y = df["Species"]
```

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

```python
df.info()
```

```
<class 'pandas.DataFrame'>
RangeIndex: 150 entries, 0 to 149
Data columns (total 6 columns):
 #   Column         Non-Null Count  Dtype  
---  ------         --------------  -----  
 0   Id             150 non-null    int64  
 1   SepalLengthCm  150 non-null    float64
 2   SepalWidthCm   150 non-null    float64
 3   PetalLengthCm  150 non-null    float64
 4   PetalWidthCm   150 non-null    float64
 5   Species        150 non-null    str    
dtypes: float64(4), int64(1), str(1)
memory usage: 7.2 KB
```

```python
df.isna().sum()
```

```
Id               0
SepalLengthCm    0
SepalWidthCm     0
PetalLengthCm    0
PetalWidthCm     0
Species          0
dtype: int64
```

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

```python
from sklearn.preprocessing import label_binarize

# 1. Definicja modeli z ręcznie dobranymi parametrami
models = {
    "Regresja logistyczna": LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=3, weights="distance", metric="euclidean"),
    "Drzewo decyzyjne": DecisionTreeClassifier(criterion="gini", max_depth=8, min_samples_split=5, random_state=42),
    "Las losowy": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=2, random_state=42),
    "SVM": SVC(C=4.0, kernel="rbf", gamma="scale", probability=True, random_state=42)
}

# Lista modeli wymagających przeskalowanych cech
scaled_models = ["Regresja logistyczna", "KNN", "SVM"]

results = []

for name, model in models.items():
    # Wybór odpowiedniego zbioru danych (przeskalowane vs surowe)
    if name in scaled_models:
        X_tr, X_te = X_train_scaled, X_test_scaled
    else:
        X_tr, X_te = X_train, X_test

    # Trening i predykcja
    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)
    
    # Obliczenie metryk
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    auc_val = roc_auc_score(y_test, y_prob, multi_class="ovr", labels=model.classes_)
    
    # Wykres ROC
    plt.figure(figsize=(7, 5))
    y_test_bin = label_binarize(y_test, classes=model.classes_)
    for i, cls in enumerate(model.classes_):
        if y_test_bin[:, i].sum() > 0:
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"Klasa {cls} (AUC = {roc_auc:.3f})")
            
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Klasyfikator losowy")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {name}")
    plt.legend()
    plt.grid()
    plt.show()
    
    # Macierz pomyłek
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
    disp.plot(cmap="Blues")
    plt.title(f"Macierz pomyłek - {name}")
    plt.xlabel("Przewidziana klasa")
    plt.ylabel("Rzeczywista klasa")
    plt.show()
    
    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC AUC": round(auc_val, 4)
    })

# Zbiorcze podsumowanie metryk
results_df = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False)
print(results_df.to_string(index=False))
```

![lab5_cw5_1.png](lab5_cw5_files/lab5_cw5_1.png)

![lab5_cw5_2.png](lab5_cw5_files/lab5_cw5_2.png)

![lab5_cw5_3.png](lab5_cw5_files/lab5_cw5_3.png)

![lab5_cw5_4.png](lab5_cw5_files/lab5_cw5_4.png)

![lab5_cw5_5.png](lab5_cw5_files/lab5_cw5_5.png)

![lab5_cw5_6.png](lab5_cw5_files/lab5_cw5_6.png)

![lab5_cw5_7.png](lab5_cw5_files/lab5_cw5_7.png)

![lab5_cw5_8.png](lab5_cw5_files/lab5_cw5_8.png)

```
/home/karolina/studia/Uczenie maszynowe/uczenie_maszynowe_lab/lab2/.venv/lib64/python3.14/site-packages/sklearn/svm/_base.py:236: FutureWarning: The `probability` parameter was deprecated in 1.9 and will be removed in version 1.11. Use `CalibratedClassifierCV(SVC(), ensemble=False)` instead of `SVC(probability=True)`
  warnings.warn(
```

![lab5_cw5_9.png](lab5_cw5_files/lab5_cw5_9.png)

![lab5_cw5_10.png](lab5_cw5_files/lab5_cw5_10.png)

```
               Model  Accuracy  Precision  Recall  F1-Score  ROC AUC
                 KNN    0.9667     0.9697  0.9667    0.9666   1.0000
                 SVM    0.9667     0.9697  0.9667    0.9666   0.9967
    Drzewo decyzyjne    0.9667     0.9697  0.9667    0.9666   0.9717
Regresja logistyczna    0.9333     0.9333  0.9333    0.9333   0.9967
          Las losowy    0.9000     0.9024  0.9000    0.8997   0.9867
```

### GridSearch dla lasu losowego (tu ma najwiecej do poprawy)

```python
from sklearn.model_selection import GridSearchCV

rf_model = RandomForestClassifier(random_state=42)

param_grid_rf = {
    "n_estimators": [100, 200],
    "max_depth": [None, 5, 10, 15],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}
grid_search_rf = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid_rf,
    cv=5,
    scoring="f1_weighted",
    n_jobs=-1
)

# Las losowy nie wymaga skalowania, więc używamy surowych X_train
grid_search_rf.fit(X_train, y_train)

print("Najlepsze parametry:")
print(grid_search_rf.best_params_)
print(f"Najlepszy F1 (CV): {grid_search_rf.best_score_:.4f}")

best_rf_model = grid_search_rf.best_estimator_
y_pred_rf_grid = best_rf_model.predict(X_test)
y_prob_rf_grid = best_rf_model.predict_proba(X_test)
```

```
Najlepsze parametry:
{'max_depth': 5, 'min_samples_leaf': 2, 'min_samples_split': 2, 'n_estimators': 100}
Najlepszy F1 (CV): 0.9499
```

```python
acc = accuracy_score(y_test, y_pred_rf_grid)
prec = precision_score(y_test, y_pred_rf_grid, average="weighted", zero_division=0)
rec = recall_score(y_test, y_pred_rf_grid, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred_rf_grid, average="weighted", zero_division=0)
auc_val = roc_auc_score(y_test, y_prob_rf_grid, multi_class="ovr", labels=best_rf_model.classes_)

comparison = pd.DataFrame([
    {"Model": "Las losowy (GridSearch)", "Accuracy": round(acc, 4), "Precision": round(prec, 4),
     "Recall": round(rec, 4), "F1-Score": round(f1, 4), "ROC AUC": round(auc_val, 4)},
])
print(comparison.to_string(index=False))

cm = confusion_matrix(y_test, y_pred_rf_grid, labels=best_rf_model.classes_)
ConfusionMatrixDisplay(cm, display_labels=best_rf_model.classes_).plot(cmap="Blues")
plt.title("Macierz pomyłek - Las losowy (GridSearch)")
plt.show()

plt.figure(figsize=(7, 5))
y_test_bin = label_binarize(y_test, classes=best_rf_model.classes_)
for i, cls in enumerate(best_rf_model.classes_):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob_rf_grid[:, i])
    plt.plot(fpr, tpr, label=f"Klasa {cls} (AUC = {auc(fpr, tpr):.3f})")
plt.plot([0, 1], [0, 1], "--", color="gray", label="Klasyfikator losowy")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Las losowy (GridSearch)")
plt.legend(); plt.grid(); plt.show()
```

```
                  Model  Accuracy  Precision  Recall  F1-Score  ROC AUC
Las losowy (GridSearch)    0.9667     0.9697  0.9667    0.9666   0.9883
```

![lab5_cw5_11.png](lab5_cw5_files/lab5_cw5_11.png)

![lab5_cw5_12.png](lab5_cw5_files/lab5_cw5_12.png)

### walidacja krzyżowa dla wszytskich modeli

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Te same parametry co w Ćw. 4 + Las losowy po GridSearch
cv_models = {
    "Regresja logistyczna": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000, random_state=42))
    ]),
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=3, weights="distance", metric="euclidean"))
    ]),
    "Drzewo decyzyjne": DecisionTreeClassifier(
        criterion="gini", max_depth=8, min_samples_split=5, random_state=42),
    "Las losowy": RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_split=2, random_state=42),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(C=4.0, kernel="rbf", gamma="scale", random_state=42))
    ]),
    "Las losowy (GridSearch)": RandomForestClassifier(
        **grid_search_rf.best_params_, random_state=42),
}

cv_results = []
for name, model in cv_models.items():
    scores = cross_val_score(model, X_train, y_train, cv=kfold, scoring="accuracy")
    print(name)
    print("  Accuracy dla każdej części:", np.round(scores, 4))
    print(f"  Średnia: {scores.mean():.4f} | Odchylenie std.: {scores.std():.4f}\n")
    cv_results.append({
        "Model": name,
        "CV Accuracy (średnia)": round(scores.mean(), 4),
        "CV Std": round(scores.std(), 4)
    })

cv_df = pd.DataFrame(cv_results).sort_values(by="CV Accuracy (średnia)", ascending=False)
print(cv_df.to_string(index=False))
```

```
Regresja logistyczna
  Accuracy dla każdej części: [0.9583 1.     0.9583 0.9583 0.9167]
  Średnia: 0.9583 | Odchylenie std.: 0.0264

KNN
  Accuracy dla każdej części: [0.9583 1.     0.9583 0.9583 0.9583]
  Średnia: 0.9667 | Odchylenie std.: 0.0167

Drzewo decyzyjne
  Accuracy dla każdej części: [0.9583 1.     0.9583 0.9583 0.9167]
  Średnia: 0.9583 | Odchylenie std.: 0.0264

Las losowy
  Accuracy dla każdej części: [0.9583 1.     0.9583 0.9167 0.9167]
  Średnia: 0.9500 | Odchylenie std.: 0.0312

SVM
  Accuracy dla każdej części: [0.9583 1.     0.9583 0.9583 0.9167]
  Średnia: 0.9583 | Odchylenie std.: 0.0264

Las losowy (GridSearch)
  Accuracy dla każdej części: [0.9583 1.     0.9583 1.     0.9167]
  Średnia: 0.9667 | Odchylenie std.: 0.0312

                  Model  CV Accuracy (średnia)  CV Std
                    KNN                 0.9667  0.0167
Las losowy (GridSearch)                 0.9667  0.0312
   Regresja logistyczna                 0.9583  0.0264
       Drzewo decyzyjne                 0.9583  0.0264
                    SVM                 0.9583  0.0264
             Las losowy                 0.9500  0.0312
```
