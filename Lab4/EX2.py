from scipy.io import loadmat
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import OneClassSVM
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

dicti = loadmat("cardio.mat")
x = dicti['X']
y = dicti['y']

x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.4, test_size=0.6)
contamination_rate = np.mean(y_train==1)

parameters = {
    "ocsvm__kernel":["linear", "poly", "rbf", "sigmoid"],
    "ocsvm__gamma":["scale", "auto"],
    "ocsvm__nu": [contamination_rate, 0.1, 0.7, 0.2, 0.5]
}

pipeline = Pipeline([("scaler", StandardScaler()), ("ocsvm", OneClassSVM())])
gridsearch = GridSearchCV(estimator=pipeline, param_grid=parameters, scoring="balanced_accuracy")

sklearny_train = 1- 2*y_train
sklearn_y_test = 1 - 2*y_test

gridsearch.fit(x_train, sklearny_train)
best_pred = gridsearch.predict(x_test)
scoretest = balanced_accuracy_score(sklearn_y_test, best_pred)

print("the best parameters discovered are: ", gridsearch.best_params_)
print("the BA obtained by the model is: ", scoretest)
