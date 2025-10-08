import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x, feature):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x-mean) / (std+self.eps) + self.b_2

class AdaptiveLayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super(AdaptiveLayerNorm, self).__init__()
        self.eps = eps
        self.gamma_net = nn.Sequential(
            nn.Linear(features, features),
            nn.ReLU(),
            nn.Linear(features, features)
        )
        self.beta_net = nn.Sequential(
            nn.Linear(features, features),
            nn.ReLU(),
            nn.Linear(features, features)
        )

    def forward(self, x, feature):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        gamma = self.gamma_net(feature)
        beta = self.beta_net(feature)
        x_normalized = (x-mean)/(std+self.eps)
        return gamma*x_normalized+beta


class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        # self.norm = LayerNorm(size)
        self.AdaLN = AdaptiveLayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer, feature):
        # the modified version by Harvard NLP
        # return x + self.dropout(sublayer(self.norm(x)))
        # the source version
        # return self.norm(x + self.dropout(sublayer(x)))
        return self.AdaLN(x + self.dropout(sublayer(x)), feature)
