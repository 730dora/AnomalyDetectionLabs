from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from pyod.utils.utility import standardizer
from pyod.models.pca import PCA
from pyod.models.kpca import KPCA
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score

data = loadmat("shuttle.mat")
x = data['X']
y = data['y']

x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.4, test_size=0.6)
train_norm, test_norm = standardizer(x_train, x_test)

clf = PCA(contamination=np.mean(y_train))
clf.fit(train_norm)

individual = clf.explained_variance_
cumulative = np.cumsum(individual)
components = np.arange(1, len(individual) + 1)

plt.figure(figsize=(8, 5))
plt.bar(components, individual, label='Individual Explained Variance')
plt.step(components, cumulative, color='red', label='Cumulative Explained Variance')
plt.legend()
plt.show()

BAtrain = balanced_accuracy_score(y_train, clf.predict(train_norm))
BAtest = balanced_accuracy_score(y_test, clf.predict(test_norm))

print(BAtrain, "\n", BAtest)
print("\n")

clf2 = KPCA(contamination=np.mean(y_train))
clf2.fit(train_norm)

BAtrain = balanced_accuracy_score(y_train, clf2.predict(train_norm))
BAtest = balanced_accuracy_score(y_test, clf2.predict(test_norm))

print(BAtrain, "\n", BAtest)



