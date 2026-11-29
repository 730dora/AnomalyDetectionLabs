from pyod.utils.data import generate_data
from pyod.models.deep_svdd import DeepSVDD
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import matplotlib.pyplot as plt

x_train, x_test, y_train, y_test = generate_data(n_train=300, n_test=200, contamination=0.15, n_features=3)
#clf = DeepSVDD(n_features = 3, contamination=0.15)
clf = DeepSVDD(n_features=3, contamination=0.15)
clf.fit(x_train)
train_pred = clf.predict(x_train)
test_pred = clf.predict(x_test)

ba_test = balanced_accuracy_score(y_test, test_pred)
test_auc = roc_auc_score(y_test, clf.decision_function(x_test))
print("ba test score: ", ba_test, "\n", "roc auc score: ", test_auc)


plt.figure(figsize=(18, 5))
plt.subplot(1, 4, 1, projection='3d')
plt.title("train ground truth")
plt.scatter(x_train[:, 0], x_train[:, 1], x_train[:, 2], c = y_train, cmap="PRGn")

plt.subplot(1, 4, 2, projection='3d')
plt.title("test ground truth")
plt.scatter(x_test[:, 0], x_test[:, 1], x_test[:, 2], c = y_test, cmap="PRGn")

plt.subplot(1, 4, 3, projection='3d')
plt.title("train predicted label")
plt.scatter(x_train[:, 0], x_train[:, 1], x_train[:, 2], c = train_pred, cmap="PRGn")

plt.subplot(1, 4, 4, projection="3d")
plt.title("test predicted label")
plt.scatter(x_test[:, 0], x_test[:, 1], x_test[:, 2], c = test_pred, cmap="PRGn")

plt.show()



