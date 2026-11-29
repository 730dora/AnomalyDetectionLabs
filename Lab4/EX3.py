from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from pyod.utils.utility import standardizer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

data = loadmat("shuttle.mat")
x = data['X']
y = data['y']

x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.5, test_size=0.5)
train_norm, test_norm = standardizer(x_train, x_test)

clf1 = OCSVM()
clf1.fit(train_norm)
y_pred = clf1.predict(test_norm)
y_scores = clf1.decision_function(test_norm)
ba = balanced_accuracy_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_scores)
print("ba for ocsvm is: ", ba, "and roc auc score is: ", roc, "\n")

#clf2 = DeepSVDD(n_features=x_train.shape[1])
#clf2 = DeepSVDD(n_features=x_train.shape[1], use_ae=True, output_activation='elu', hidden_neurons=[32, 8, 16])
#clf2 = DeepSVDD(n_features=x_train.shape[1], hidden_activation='elu', optimizer='sgd', hidden_neurons=[16, 32, 4], use_ae=True)
clf2 = DeepSVDD(n_features=x_train.shape[1], hidden_activation='elu', output_activation='linear', hidden_neurons=[128, 32], optimizer='sgd')
clf2.fit(train_norm)
y_pred = clf2.predict(test_norm)
y_scores = clf2.decision_function(test_norm)
ba = balanced_accuracy_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_scores)
print("ba for deepsvdd is: ", ba, "and roc auc score is: ", roc, "\n")


