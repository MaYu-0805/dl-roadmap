import matplotlib.pyplot as plt
import torch
from torch import nn

def make_data(n=1000):
    t = torch.arange(n, dtype=torch.float32)
    y = torch.sin(t * 0.1)
    X, Y = [], []
    for i in range(n - 10):
        X.append(y[i:i+10])
        Y.append(y[i+10])
    X = torch.stack(X).unsqueeze(-1)      # (N, 10, 1)  seq_len=10, feature=1
    Y = torch.stack(Y)                    # (N,)
    return X, Y, y

class SineRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(1, 32, batch_first=True)   
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.rnn(x)          # out: (N, 10, 32) 每个时间步的隐状态
        return self.head(out[:, -1])  # 只取最后一步 (N, 1)

if __name__ == "__main__":
    X, Y, y_true = make_data()
    net = SineRNN()
    loss_fn = nn.MSELoss()
    updater = torch.optim.Adam(net.parameters(), lr=0.01)

    for epoch in range(100):
        pred = net(X).squeeze(-1)
        l = loss_fn(pred, Y)
        updater.zero_grad(); l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)   # 梯度裁剪
        updater.step()
        if epoch % 20 == 0:
            print(f"epoch {epoch}: MSE {l.item():.5f}")

    print("最终 MSE:", l.item())

    with torch.no_grad():
        full = torch.cat([y_true[:10], net(X).squeeze(-1)])
    plt.plot(y_true, label="true")
    plt.plot(full.detach(), label="pred")
    plt.legend(); plt.savefig("w4_rnn/img/sine_pred.png", dpi=150); plt.show()
