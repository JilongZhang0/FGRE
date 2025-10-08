import copy
import warnings

import torch
import torch.nn as nn

from multiheadattn import MultiHeadedAttention
from feedforward import PositionwiseFeedForward
from encoder import Encoder, EncoderLayer
from decoder import Decoder, DecoderLayer, Decoder2, DecoderLayer2


class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder):
        super(EncoderDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src, mask):
        return self.decode(self.encode(src, mask), mask)

    def encode(self, src, mask):
        return self.encoder(src, mask)

    def decode(self, memory, mask):
        return self.decoder(memory, mask)


def make_model(N=1, d_model=3, d_ff=24, h=3, dropout=0.1):
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff_en = PositionwiseFeedForward(d_model, d_ff, d_model, dropout)
    ff_de = PositionwiseFeedForward(d_model, d_ff, 1, dropout)

    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff_en), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(ff_de), dropout), N),
        # Decoder2(DecoderLayer2(d_model, c(attn), c(ff_en), c(ff_de), dropout)),
    )

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model


def load_from_file(file_path):
    checkpoint = torch.load(file_path)
    # para_dict = checkpoint['model_parameters']
    model = make_model(N=1, d_model=3, d_ff=24, h=3, dropout=0.1)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model


