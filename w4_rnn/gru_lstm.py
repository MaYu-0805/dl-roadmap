import torch
from torch import nn
import matplotlib.pyplot as plt

def make_data(n=1500, window=50):
    t = torch.arange(n, dtype=torch.float32)
    y = torch.sin(t * 0.1)
    X, Y = [], []
    for i in range(n - window):
        X.append(y[i:i+window])
        Y.append(y[i+window])
    return torch.stack(X).unsqueeze(-1), torch.stack(Y), y

class SineNet(nn.Module):
    def __init__(self, cell_cls):
        super().__init__()
        self.rnn = cell_cls(1, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])

def train_model(cell_cls, X, Y, epochs=60, lr=0.01):
    net = SineNet(cell_cls)
    loss_fn = nn.MSELoss()
    updater = torch.optim.Adam(net.parameters(), lr=lr)
    losses = []
    for epoch in range(epochs):
        l = loss_fn(net(X).squeeze(-1), Y)
        updater.zero_grad(); l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        updater.step()
        losses.append(l.item())
    return net, losses

if __name__ == "__main__":
    X, Y, _ = make_data(window=50)
    configs = [
        ("RNN",  nn.RNN),
        ("GRU",  nn.GRU),
        ("LSTM", nn.LSTM),
    ]
    curves = {}
    for name, cls in configs:
        net, losses = train_model(cls, X, Y)
        curves[name] = losses
        print(f"{name}: 最终 MSE {losses[-1]:.5f}")

    plt.figure(figsize=(8, 4))
    for name, losses in curves.items():
        plt.plot(losses, label=name, alpha=0.8)
    plt.yscale("log")            # 对数轴：前期差异看得更清
    plt.legend(); plt.xlabel("epoch"); plt.ylabel("MSE (log)")
    plt.title("RNN vs GRU vs LSTM (window=50)")
    plt.savefig("w4_rnn/img/gating_compare.png", dpi=150)
    plt.show()
