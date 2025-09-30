import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier

import pickle
# Read data from data/features folder
train_data = pd.read_csv('data/features/train_bow.csv')



X_train = train_data.iloc[:,0:-1]
y_train = train_data.iloc[:,-1]

clf = GradientBoostingClassifier(n_estimators=50)
clf.fit(X_train, y_train)

# save
with open('model.pkl', 'wb') as f:
    pickle.dump(clf, f)