import torch
from torch import nn

PAD, BOS, EOS = 10, 11, 12
VOCAB = 13          # 0~9 数字 + 三个特殊 token

def make_batch(batch_size=256, L=8):
    """随机数字序列，标签是反转序列"""
    src = torch.randint(0, 10, (batch_size, L))
    tgt = torch.flip(src, dims=[1])
    return src, tgt

class Encoder(nn.Module):
    def __init__(self, emb=32, hidden=128):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, emb)
        self.rnn = nn.GRU(emb, hidden, batch_first=True)

    def forward(self, src):
        x = self.embed(src)               # (B, L, emb)
        _, h = self.rnn(x)                # h: (1, B, hidden) 最后时间步的隐状态 = 上下文向量
        return h

class Decoder(nn.Module):
    def __init__(self, emb=32, hidden=128):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, emb)
        self.rnn = nn.GRU(emb, hidden, batch_first=True)
        self.head = nn.Linear(hidden, VOCAB)

    def forward(self, token_in, h):
        # token_in: (B, 1) 上一步的 token；h: 上下文
        x = self.embed(token_in)
        out, h = self.rnn(x, h)
        return self.head(out), h          # logits: (B, 1, VOCAB)

def train(L=8, steps=4000, lr=1e-3):
    enc, dec = Encoder(), Decoder()
    loss_fn = nn.CrossEntropyLoss()
    params = list(enc.parameters()) + list(dec.parameters())
    updater = torch.optim.Adam(params, lr=lr)

    for step in range(steps):
        src, tgt = make_batch(256, L)          # 每 step 新生成一批随机序列
        h = enc(src)

        bos_col = torch.full((src.size(0), 1), BOS)
        dec_in = torch.cat([bos_col, tgt[:, :-1]], dim=1)

        logits, _ = dec(dec_in, h)
        loss = loss_fn(logits.reshape(-1, VOCAB), tgt.reshape(-1))
        updater.zero_grad(); loss.backward()
        updater.step()

        if step % 200 == 0:                    # token 级准确率：比整序列准确率先涨，看得见进度
            tok_acc = (logits.argmax(-1) == tgt).float().mean().item()
            print(f"step {step}: loss {loss.item():.4f}  token acc {tok_acc:.1%}")
    return enc, dec

@torch.no_grad()
def evaluate(enc, dec, L=8, n_batches=20):
    """推理：没有真答案可喂，用自己的预测作为下一步输入（自回归）"""
    correct_seqs, total = 0, 0
    for _ in range(n_batches):
        src, tgt = make_batch(256, L)
        h = enc(src)
        token = torch.full((src.size(0), 1), BOS)
        preds = []
        for _ in range(L):                 # 逐步生成
            logits, h = dec(token, h)
            token = logits.argmax(-1)      # 自己的输出 = 下一步的输入 
            preds.append(token)
        pred = torch.cat(preds, dim=1)     # (B, L)
        correct_seqs += (pred == tgt).all(dim=1).sum().item()
        total += src.size(0)
    return correct_seqs / total

if __name__ == "__main__":
        for L in [8, 20]:
            enc, dec = train(L=L, steps=4000)
            acc = evaluate(enc, dec, L=L)
            print(f"L={L}: 序列完全反转准确率 {acc:.1%}")

