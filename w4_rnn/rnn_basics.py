import torch
from torch import nn

class MyRNNCell:
    def __init__(self, input_size, hidden_size):
        self.Wxh = torch.randn(input_size, hidden_size) * 0.1
        self.Whh = torch.randn(hidden_size, hidden_size) * 0.1
        self.bh  = torch.zeros(hidden_size)

    def forward(self, X, H):
        # X: (batch, input_size)  H: (batch, hidden_size)
        return torch.tanh(X @ self.Wxh + H @ self.Whh + self.bh)

cell = MyRNNCell(input_size=4, hidden_size=8)
X1, X2 = torch.rand(2, 4), torch.rand(2, 4)   # batch=2
H1 = cell.forward(X1, torch.zeros(2, 8))      # 第一步从零隐状态开始
H2 = cell.forward(X2, H1)                     # 第二步带着 H1 的记忆
print(H2.shape)                                # (2, 8)
