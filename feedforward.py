import torch.nn as nn

"""
Implement FFN equation
"""
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, d_out, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_out)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))
        # return self.w_2(self.dropout(self.gelu(self.w_1(x))))