from scipy.io import loadmat
from sklearn.model_selection import train_test_split
import numpy as np
import tensorflow as tf
from keras import layers, Sequential
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score

data = loadmat("shuttle.mat")
x = data['X']
y = data['y']

x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.5, test_size=0.5)
x_min = np.min(x_train, axis=0)
x_max = np.max(x_train, axis=0)

x_train_norm = (x_train - x_min) / (x_max - x_min)
x_test_norm = (x_test - x_min) / (x_max - x_min)

class Autoencoder(tf.keras.Model):
    def __init__(self):
        super(Autoencoder, self).__init__()
        self.encoder = Sequential([
            layers.Dense(8, activation="relu"),
            layers.Dense(5, activation="relu"),
            layers.Dense(3, activation="relu")
        ])
        self.decoder = Sequential([
            layers.Dense(5, activation="relu"),
            layers.Dense(8, activation="relu"),
            layers.Dense(9, activation="sigmoid")
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))


model = Autoencoder()
model.compile(optimizer="adam", loss="mse")
history = model.fit(x_train_norm, x_train_norm, epochs=100, batch_size=1024, validation_data=(x_test_norm, x_test_norm))

plt.plot(history.history["loss"], label="training loss")
plt.plot(history.history["val_loss"], label="validation loss")
plt.legend()
plt.show()

train_reconstructed = model.predict(x_train_norm)
test_reconstructed = model.predict(x_test_norm)
train_scores = np.mean((x_train_norm - train_reconstructed) ** 2, axis=1)
test_scores = np.mean((x_test_norm - test_reconstructed) ** 2, axis=1)
contamination = np.mean(y_train)
threshold = np.quantile(train_scores, 1 - contamination)
y_train_pred = train_scores > threshold
y_test_pred = test_scores > threshold

trainBA = balanced_accuracy_score(y_train, y_train_pred)
testBA = balanced_accuracy_score(y_test, y_test_pred)
print(trainBA, "\n", testBA)

