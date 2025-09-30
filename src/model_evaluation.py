import numpy as np
import pandas as pd

import pickle
import json
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score, recall_score, roc_auc_score


test_data = pd.read_csv('data/features/test_bow.csv')



X_test = test_data.iloc[:,0:-1]
y_test = test_data.iloc[:,-1]

with open('model.pkl', 'rb') as f:
    clf = pickle.load(f)

y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_pred))

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "roc_auc": roc_auc_score(y_test, y_pred)
}

with open('metrics.json', 'w') as f:
    json.dump(metrics, f)

