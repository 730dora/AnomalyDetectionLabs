import tensorflow as tf
from keras import layers, Sequential
import numpy as np
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train / 255.0
x_test = x_test / 255.0

x_train_noisy = x_train + 0.35 * tf.random.normal(shape=x_train.shape)
x_test_noisy = x_test + 0.35 * tf.random.normal(shape=x_test.shape)
x_train_noisy = tf.clip_by_value(x_train_noisy, clip_value_min=0.0, clip_value_max=1.0)
x_test_noisy = tf.clip_by_value(x_test_noisy, clip_value_min=0.0, clip_value_max=1.0)

class ConvAutoencoder(tf.keras.Model):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()
        self.encoder = Sequential([
            layers.Conv2D(8, (3, 3), activation="relu", strides=2, padding="same"),
            layers.Conv2D(4, (3, 3), activation="relu", strides=2, padding="same")
        ])
        self.decoder = Sequential([
            layers.Conv2DTranspose(4, (3, 3), activation="relu", strides=2, padding="same"),
            layers.Conv2DTranspose(8, (3, 3), activation="relu", strides=2, padding="same"),
            layers.Conv2D(1, (3, 3), activation="sigmoid", padding="same")
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))


x_train = x_train[..., None]
x_test = x_test[..., None]
x_train_noisy = x_train_noisy[..., None]
x_test_noisy = x_test_noisy[..., None]
model = ConvAutoencoder()
model.compile(optimizer="adam", loss="mse")
model.fit(x_train_noisy, x_train, epochs=10, batch_size=64, validation_data=(x_test_noisy, x_test))

train_errors = np.mean((x_train - model.predict(x_train)) ** 2, axis=(1, 2, 3))
threshold = np.mean(train_errors) + np.std(train_errors)

test_errors = np.mean((x_test - model.predict(x_test)) ** 2, axis=(1, 2, 3))
noisy_errors = np.mean((x_test_noisy - model.predict(x_test_noisy)) ** 2, axis=(1, 2, 3))

print("Original test accuracy:", np.mean(test_errors <= threshold))
print("Noisy test accuracy:", np.mean(noisy_errors > threshold))



reconstructed_test = model.predict(x_test[:5])
reconstructed_noisy = model.predict(x_test_noisy[:5])
rows = [x_test[:5], x_test_noisy[:5], reconstructed_test, reconstructed_noisy]

plt.figure(figsize=(10, 8))
for r, imgs in enumerate(rows):
    for c in range(5):
        plt.subplot(4, 5, r * 5 + c + 1)
        plt.imshow(imgs[c], cmap="gray")
        plt.axis("off")

plt.show()

