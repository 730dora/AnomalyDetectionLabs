import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

G1 = nx.random_regular_graph(3, 100)
G2 = nx.connected_caveman_graph(10, 20)

G = nx.union(G1, G2, rename=("G", "H"))

#random edges until the graph is connected
nodes = list(G.nodes())
while not nx.is_connected(G):
    u = random.choice(nodes)
    v = random.choice(nodes)
    if u != v and not G.has_edge(u, v):
        G.add_edge(u, v)

#merged graph
nx.draw(G)
plt.show()

#Ni and Ei for each node
N = {}
E = {}

for node in G.nodes():
    egonet = nx.ego_graph(G, node)
    N[node] = egonet.number_of_nodes() - 1
    E[node] = egonet.size()

nx.set_node_attributes(G, N, "N")
nx.set_node_attributes(G, E, "E")

#OddBall on LinearRegr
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

#top ten nodes
sorted_idx = np.argsort(scores)[::-1]

bigten = []
for i in sorted_idx[:10]:
    bigten.append(nodes[i])

colors = []
for node in G.nodes():
    if node in bigten:
        colors.append("greenyellow")
    else:
        colors.append("indigo")

nx.draw(G, node_color=colors)
plt.show()

#part2
G1 = nx.random_regular_graph(3, 100)
G2 = nx.random_regular_graph(5, 100)

G = nx.union(G1, G2, rename=("G", "H"))

#weight 1 to every edge
for edge in G.edges():
    G.add_edge(edge[0], edge[1], weight=1)

#2 random nodes and 10 to all edge weights in their egonets
nodes = list(G.nodes())
random_nodes = random.sample(nodes, 2)

for node in random_nodes:
    egonet = nx.ego_graph(G, node)
    for node1, node2 in egonet.edges():
        G[node1][node2]["weight"] += 10

#extract Ei si Wi
E = []
W = []

for node in G.nodes():
    egonet = nx.ego_graph(G, node)
    E.append(egonet.size())
    W.append(egonet.size(weight="weight"))

E = np.array(E)
W = np.array(W)

#OddBall and anomaly scores
model = LinearRegression()
model.fit(np.log(E).reshape(-1, 1), np.log(W))
theta = model.coef_[0]
C = np.exp(model.intercept_)
W_pred = C * (E ** theta)
scores = (np.maximum(W, W_pred) / np.minimum(W, W_pred)) * np.log(np.abs(W - W_pred) + 1)

#top 4 nodes
sorted_idx = np.argsort(scores)[::-1]

top_4 = []
for i in sorted_idx[:4]:
    top_4.append(nodes[i])

colors = []
for node in G.nodes():
    if node in top_4:
        colors.append("crimson")
    else:
        colors.append("midnightblue")

nx.draw(G, node_color=colors)
plt.show()
