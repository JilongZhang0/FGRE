import torch
import torch.nn as nn

from prefunc import clones
from layerconnect import LayerNorm, SublayerConnection, AdaptiveLayerNorm

"""
Decoder is made up of self_attn, src_attn, and feed forward
"""
class DecoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 1)

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask), x)
        return self.feed_forward(x)

class DecoderLayer2(nn.Module):
    def __init__(self, size, self_attn, feed_forward1, feed_forward2, dropout):
        super(DecoderLayer2, self).__init__()
        self.size = size
        self.self_attn = clones(self_attn, 2)
        self.feed_forward1 = feed_forward1
        self.feed_forward2 = feed_forward2
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn[0](x, x, x, mask))
        x = self.sublayer[1](x, self.feed_forward1)
        x = self.sublayer[2](x, lambda x: self.self_attn[1](x, x, x, mask))
        return self.feed_forward2(x)

class Decoder2(nn.Module):
    def __init__(self, layer):
        super(Decoder2, self).__init__()
        self.layer = layer

    def forward(self, x, mask):
        x = self.layer(x, mask)
        # x_len = mask.squeeze(dim=-2).sum(dim=-1)
        # result = []
        # x.squeeze(dim=-1)
        # for i in range(len(x_len)):
        #     result.append(torch.mean(x[i, :x_len[i]]).item())

        return torch.mean(x.squeeze(dim=-1), dim=-1)
        # return torch.tensor(result)



class Decoder(nn.Module):
    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)
        # self.AdaLN = AdaptiveLayerNorm(layer.size)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return torch.mean(x.squeeze(dim=-1), dim=-1)
        # return x.squeeze(dim=-1)[:, 0]