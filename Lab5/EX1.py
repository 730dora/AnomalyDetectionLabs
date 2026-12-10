from numpy.random import multivariate_normal
import matplotlib.pyplot as plt
import numpy as np

dataset = multivariate_normal(mean=[5, 10, 2], cov= [[3, 2, 2], [2, 10, 1], [2, 1, 2]], size=500)

plt.subplot(projection='3d')
plt.scatter(dataset[:, 0], dataset[:, 1], dataset[:, 2])
plt.title("original dataset")
plt.show()

Xc = dataset - np.mean(dataset, axis=0) #center data: Xc=X−1µ⊤
E = (Xc.T @ Xc) / len(dataset) # cov matx: Σ= XTX/N
ev, p = np.linalg.eigh(E) #evd

evsort = ev[::-1]
cumulative_variance = np.cumsum(evsort)
plt.step([1, 2, 3], cumulative_variance, label = "Cumulative explained variances")
plt.bar([1, 2, 3], evsort, label = "individual variances")
plt.title("explained variace by principal component")
plt.show()

Psort = p[:, ::-1]
Xp = Xc @ Psort
for comp in [2, 1]:
    dev = np.abs(Xp[:, comp] - np.mean(Xp[:, comp]))
    labels = dev > np.quantile(dev, 0.9)
    plt.subplot(projection='3d')
    plt.scatter(dataset[:, 0], dataset[:, 1], dataset[:, 2], c=labels)
    plt.title(f'Outliers based on principal component {comp + 1}')
    plt.show()

xnorm = Xp / np.sqrt(evsort)
centroid = np.mean(xnorm, axis=0)
scores = np.sum((xnorm - centroid) ** 2, axis=1)
threshold = np.quantile(scores, 0.9)
labels = scores > threshold
plt.subplot(projection='3d')
plt.scatter(dataset[:, 0], dataset[:, 1], dataset[:, 2], c= labels)
plt.title("outliers based on normalized dstance on all principals components")
plt.show()