# knn_classification.py
import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

def main():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="target")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    k_values = range(1, 16)
    accuracies = []
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)
        accuracies.append(accuracy_score(y_test, y_pred))
    best_k = k_values[int(np.argmax(accuracies))]
    best_acc = max(accuracies)
    cm = confusion_matrix(y_test, KNeighborsClassifier(n_neighbors=best_k).fit(X_train,y_train).predict(X_test))
    metrics = dict(accuracies_by_k=dict(zip(map(str,k_values),map(float,accuracies))), best_k=best_k, best_accuracy=best_acc, confusion_matrix=cm.tolist())
    with open("metrics.json","w") as f: json.dump(metrics,f,indent=2)

if __name__ == "__main__":
    main()
