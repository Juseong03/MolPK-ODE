import torch
import torch.nn as nn
import torch.nn.functional as F

class GCNLayer(nn.Module):
    """Simple GCN layer implementation"""
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.W = nn.Linear(in_features, out_features)

    def forward(self, x, adj):
        # h = W * (A @ x)
        # adj is adjacency matrix (already has self-loops in our utils)
        support = torch.matmul(adj, x)
        output = self.W(support)
        return F.relu(output)

class SimpleGCN(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout=0.1):
        super(SimpleGCN, self).__init__()
        self.gc1 = GCNLayer(nfeat, nhid)
        self.gc2 = GCNLayer(nhid, nclass)
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc1(x, adj)
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc2(x, adj)
        return x # [N, nclass]

class GATLayer(nn.Module):
    """Simple GAT layer implementation in pure PyTorch"""
    def __init__(self, in_features, out_features, dropout=0.1, alpha=0.2):
        super(GATLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha

        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Linear(2 * out_features, 1, bias=False)
        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        Wh = self.W(h) # [N, out_features]
        N = Wh.size(0)

        # Optimized attention
        e = self._prepare_attentional_mechanism_input(Wh)
        
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        
        h_prime = torch.matmul(attention, Wh)
        return F.elu(h_prime)

    def _prepare_attentional_mechanism_input(self, Wh):
        N = Wh.size(0)
        # Wh: [N, out_features]
        # We want to compute scores for all pairs (i, j)
        # Wh_i: [N, 1, out_features], Wh_j: [1, N, out_features]
        # Instead of concat, we can do a_1 * Wh_i + a_2 * Wh_j
        # where self.a is [1, 2 * out_features]
        
        # Split self.a into two halves
        a1 = self.a.weight[:, :self.out_features] # [1, out_features]
        a2 = self.a.weight[:, self.out_features:] # [1, out_features]
        
        f1 = torch.matmul(Wh, a1.t()) # [N, 1]
        f2 = torch.matmul(Wh, a2.t()) # [N, 1]
        
        # broadcast add: [N, 1] + [1, N] -> [N, N]
        logits = f1 + f2.t()
        return self.leakyrelu(logits)

class SimpleGAT(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout=0.1, nheads=4):
        super(SimpleGAT, self).__init__()
        self.dropout = dropout
        self.attentions = nn.ModuleList([
            GATLayer(nfeat, nhid, dropout=dropout) for _ in range(nheads)
        ])
        self.out_att = GATLayer(nhid * nheads, nclass, dropout=dropout)

    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, training=self.training)
        x = torch.cat([att(x, adj) for att in self.attentions], dim=1)
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.out_att(x, adj)
        return x # Node-level embeddings [N, nclass]
