import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier

import pickle
import yaml

with open('params.yaml','r') as f:
    params = yaml.safe_load(f)

    n_estimators = params['model_building']['n_estimators']
    learning_rate = params['model_building']['learning_rate']

# Read data from data/features folder
train_data = pd.read_csv('data/features/train_bow.csv')



X_train = train_data.iloc[:,0:-1]
y_train = train_data.iloc[:,-1]

clf = GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=learning_rate)
clf.fit(X_train, y_train)

# save
with open('model.pkl', 'wb') as f:
    pickle.dump(clf, f)