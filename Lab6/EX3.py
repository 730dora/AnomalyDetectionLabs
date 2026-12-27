import scipy.io
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils.convert import from_scipy_sparse_matrix
from sklearn.metrics import roc_auc_score

acm = scipy.io.loadmat("ACM.mat")

#grab node attributes, adjacency matrix, and ground-truth labels
#toarray() turns sparse matrices into normal grids so torch can use them
X = torch.tensor(acm["Attributes"].toarray(), dtype=torch.float)
net_sparse = acm["Network"]
A = torch.tensor(net_sparse.toarray(), dtype=torch.float)
lbls = acm["Label"].flatten()

#edges as a list of connected pairs instead of a big matrix for GCNConv
EdgeNR, _ = from_scipy_sparse_matrix(net_sparse)


#encoder
class Enc(nn.Module):
    def __init__(self, nr_feat):
        super().__init__()
        self.gcn1 = GCNConv(nr_feat, 128)
        self.gcn2 = GCNConv(128, 64)

    def forward(self, X, EdgeNR):
        h = F.relu(self.gcn1(X, EdgeNR))
        Z = F.relu(self.gcn2(h, EdgeNR))
        return Z


#attribute decoder
class AttrDec(nn.Module):
    def __init__(self, nr_feat):
        super().__init__()
        self.gcn1 = GCNConv(64, 128)
        self.gcn2 = GCNConv(128, nr_feat)

    def forward(self, Z, EdgeNR):
        h = F.relu(self.gcn1(Z, EdgeNR))
        X_hat = F.relu(self.gcn2(h, EdgeNR))
        return X_hat


#structure decoder
class StructDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.gcn1 = GCNConv(64, 64)

    def forward(self, Z, EdgeNR):
        Z = F.relu(self.gcn1(Z, EdgeNR))
        # Z @ Z.T compares every node with every other node to guess edges
        A_hat = Z @ Z.T
        return A_hat


#main autoencoder
class GraphAE(nn.Module):
    def __init__(self, nr_feat):
        super().__init__()
        self.enc = Enc(nr_feat)
        self.adec = AttrDec(nr_feat)
        self.sdec = StructDec()

    def forward(self, X, EdgeNR):
        Z = self.enc(X, EdgeNR)
        X_hat = self.adec(Z, EdgeNR)
        A_hat = self.sdec(Z, EdgeNR)
        return X_hat, A_hat


#checks how bad the reconstructions were overall
#80% attributes 20%structure
def gae_loss(X, X_hat, A, A_hat, alpha):
    err_attr = torch.sum((X - X_hat) ** 2)
    err_struct = torch.sum((A - A_hat) ** 2)
    return alpha * err_attr + (1 - alpha) * err_struct

gae = GraphAE(X.shape[1])
optimizer = torch.optim.Adam(gae.parameters(), lr=0.004)
alpha = 0.8

#50 epovhs
for ep in range(1, 51):
    #wipe old gradients so they don't pile up
    optimizer.zero_grad()

    # push the graph through and get the rebuilt attributes + adjacency matrix
    X_hat, A_hat = gae(X, EdgeNR)

    # see how wrong the guesses were, calculate gradients, update weights
    loss = gae_loss(X, X_hat, A, A_hat, alpha)
    loss.backward()
    optimizer.step()

    # every 5 epochs, check how well the errors actually catch the real anomalies
    if ep % 5 == 0:
        #harder to rebuild = more suspicious
        err_x = torch.sum((X - X_hat) ** 2, dim=1)
        err_a = torch.sum((A - A_hat) ** 2, dim=1)
        node_scores = alpha * err_x + (1 - alpha) * err_a

        auc = roc_auc_score(lbls, node_scores.detach().numpy())
        print("Epoch: ", ep, "Loss: ", loss.item(), "ROC AUC: ", auc)
