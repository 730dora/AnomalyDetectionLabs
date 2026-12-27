import numpy as np
import networkx as nx
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from sklearn.neighbors import LocalOutlierFactor

edges = np.loadtxt("ca-AstroPh.txt")
edges = edges[:1500]
G = nx.Graph()

for node1, node2 in edges:
    if node1 == node2:
        continue
    if G.has_edge(node1, node2):
        G[node1][node2]["weight"] += 1
    else:
        G.add_edge(node1, node2)
        G[node1][node2]["weight"] = 1

N = {}
E = {}
W = {}
l = {}

for node in G.nodes():
    egonet = nx.ego_graph(G, node)
    N[node] = egonet.number_of_nodes() - 1
    E[node] = egonet.size()
    W[node] = egonet.size(weight="weight")

    A = nx.to_numpy_array(egonet)
    l[node] = np.linalg.eigh(A)[0][-1]

nx.set_node_attributes(G, N, "N")
nx.set_node_attributes(G, E, "E")
nx.set_node_attributes(G, W, "W")
nx.set_node_attributes(G, l, "lambda")

x = []
y = []
for node in G.nodes():
    x.append(G.nodes[node]["N"])
    y.append(G.nodes[node]["E"])

x = np.array(x)
y = np.array(y)

model = LinearRegression()
model.fit(np.log(x).reshape(-1, 1), np.log(y))
theta = model.coef_[0]
C = np.exp(model.intercept_)
y_pred = C * (x ** theta)
scores = (np.maximum(y, y_pred) / np.minimum(y, y_pred)) * np.log(np.abs(y - y_pred) + 1)


nodes = list(G.nodes())
sorted_idx = np.argsort(scores)[::-1]

bigten = []
for i in sorted_idx[:10]:
    bigten.append(nodes[i])

colors = []
for node in G.nodes():
    if node in bigten:
        colors.append("magenta")
    else:
        colors.append("green")
nx.draw(G, node_color=colors)
plt.show()


features = []
for i in range(len(x)):
    features.append([x[i], y[i]])

lof = LocalOutlierFactor()
lof.fit(features)
lofscores = -lof.negative_outlier_factor_

norm_scores = scores / np.max(scores)
nscores = norm_scores + lofscores

sorted_idx = np.argsort(nscores)[::-1]

bigten = []
for i in sorted_idx[:10]:
    bigten.append(nodes[i])

colors = []
for node in G.nodes():
    if node in bigten:
        colors.append("lightblue")
    else:
        colors.append("darkorange")
nx.draw(G, node_color=colors)
plt.show()