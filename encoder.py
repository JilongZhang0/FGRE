import torch.nn as nn
from prefunc import clones
from layerconnect import LayerNorm, SublayerConnection, AdaptiveLayerNorm

"""
Encoder is made up of self_attn(e.g., self attention) and feed forward
"""
class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size

    def forward(self, x, mask):
        en_input = x
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask), en_input)
        return self.sublayer[1](x, self.feed_forward, en_input)

"""
Core encoder is a stack of N layers
"""
class Encoder(nn.Module):
    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        # self.norm = LayerNorm(layer.size)
        self.AdaLN = AdaptiveLayerNorm(layer.size)

    def forward(self, x, mask):
        # pass the input and mask through each layer in turn
        en_input = x
        for layer in self.layers:
            x = layer(x, mask)
        return self.AdaLN(x, en_input)
