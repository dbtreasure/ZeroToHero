import torch
import torch.nn.functional as F

# --- Load data and build mappings ---
words = open("names.txt", "r").read().splitlines()

chars = sorted(list(set("".join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}

# =====================
# E02: Split dataset 80/10/10
# =====================
import random

random.seed(42)
random.shuffle(words)

n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))
train_words = words[:n1]
dev_words = words[n1:n2]
test_words = words[n2:]
print(f"Split: {len(train_words)} train, {len(dev_words)} dev, {len(test_words)} test")


# --- Helper: build bigram data from a word list ---
def build_bigram_data(word_list):
    xs, ys = [], []
    for w in word_list:
        chs = ["."] + list(w) + ["."]
        for ch1, ch2 in zip(chs, chs[1:]):
            xs.append(stoi[ch1])
            ys.append(stoi[ch2])
    return torch.tensor(xs), torch.tensor(ys)


# --- Helper: build trigram data from a word list ---
def build_trigram_data(word_list):
    xs, ys = [], []
    for w in word_list:
        chs = [".", "."] + list(w) + ["."]
        for i in range(len(chs) - 2):
            xs.append((stoi[chs[i]], stoi[chs[i + 1]]))
            ys.append(stoi[chs[i + 2]])
    return torch.tensor(xs), torch.tensor(ys)


# --- Helper: evaluate loss (no regularization, just NLL) ---
def eval_bigram_loss(W, xs, ys):
    with torch.no_grad():
        xenc = F.one_hot(xs, num_classes=27).float()
        logits = xenc @ W
        counts = logits.exp()
        probs = counts / counts.sum(1, keepdims=True)
        loss = -probs[torch.arange(len(ys)), ys].log().mean()
    return loss.item()


def eval_trigram_loss(W, xs, ys):
    with torch.no_grad():
        xenc1 = F.one_hot(xs[:, 0], num_classes=27).float()
        xenc2 = F.one_hot(xs[:, 1], num_classes=27).float()
        xenc = torch.cat([xenc1, xenc2], dim=1)
        logits = xenc @ W
        counts = logits.exp()
        probs = counts / counts.sum(1, keepdims=True)
        loss = -probs[torch.arange(len(ys)), ys].log().mean()
    return loss.item()


# Build datasets for all splits
xs_bi_train, ys_bi_train = build_bigram_data(train_words)
xs_bi_dev, ys_bi_dev = build_bigram_data(dev_words)
xs_bi_test, ys_bi_test = build_bigram_data(test_words)

xs_tri_train, ys_tri_train = build_trigram_data(train_words)
xs_tri_dev, ys_tri_dev = build_trigram_data(dev_words)
xs_tri_test, ys_tri_test = build_trigram_data(test_words)

# =====================
# Train bigram on train set only
# =====================
num_bi_train = xs_bi_train.nelement()
g = torch.Generator().manual_seed(2147483647)
W_bi = torch.randn((27, 27), generator=g, requires_grad=True)

for k in range(200):
    xenc = F.one_hot(xs_bi_train, num_classes=27).float()
    logits = xenc @ W_bi
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdims=True)
    loss = (
        -probs[torch.arange(num_bi_train), ys_bi_train].log().mean()
        + 0.01 * (W_bi**2).mean()
    )
    W_bi.grad = None
    loss.backward()
    W_bi.data += -50 * W_bi.grad

print("\n--- E02: Bigram ---")
print(f"  Train loss: {eval_bigram_loss(W_bi, xs_bi_train, ys_bi_train):.4f}")
print(f"  Dev loss:   {eval_bigram_loss(W_bi, xs_bi_dev, ys_bi_dev):.4f}")
print(f"  Test loss:  {eval_bigram_loss(W_bi, xs_bi_test, ys_bi_test):.4f}")

# =====================
# Train trigram on train set only
# =====================
num_tri_train = len(ys_tri_train)
g = torch.Generator().manual_seed(2147483647)
W_tri = torch.randn((54, 27), generator=g, requires_grad=True)

for k in range(200):
    xenc1 = F.one_hot(xs_tri_train[:, 0], num_classes=27).float()
    xenc2 = F.one_hot(xs_tri_train[:, 1], num_classes=27).float()
    xenc = torch.cat([xenc1, xenc2], dim=1)
    logits = xenc @ W_tri
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdims=True)
    loss = (
        -probs[torch.arange(num_tri_train), ys_tri_train].log().mean()
        + 0.01 * (W_tri**2).mean()
    )
    W_tri.grad = None
    loss.backward()
    W_tri.data += -50 * W_tri.grad

print("\n--- E02: Trigram ---")
print(f"  Train loss: {eval_trigram_loss(W_tri, xs_tri_train, ys_tri_train):.4f}")
print(f"  Dev loss:   {eval_trigram_loss(W_tri, xs_tri_dev, ys_tri_dev):.4f}")
print(f"  Test loss:  {eval_trigram_loss(W_tri, xs_tri_test, ys_tri_test):.4f}")

# =====================
# E03: Sweep regularization strength on trigram, tune via dev set
# =====================
reg_strengths = [0.0, 0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
best_dev_loss = float("inf")
best_reg = None
best_W = None

print("\n--- E03: Regularization sweep ---")
print(f"{'reg':>10}  {'train':>10}  {'dev':>10}")
for reg in reg_strengths:
    g = torch.Generator().manual_seed(2147483647)
    W = torch.randn((54, 27), generator=g, requires_grad=True)

    for k in range(200):
        xenc1 = F.one_hot(xs_tri_train[:, 0], num_classes=27).float()
        xenc2 = F.one_hot(xs_tri_train[:, 1], num_classes=27).float()
        xenc = torch.cat([xenc1, xenc2], dim=1)
        logits = xenc @ W
        counts = logits.exp()
        probs = counts / counts.sum(1, keepdims=True)
        loss = (
            -probs[torch.arange(num_tri_train), ys_tri_train].log().mean()
            + reg * (W**2).mean()
        )
        W.grad = None
        loss.backward()
        W.data += -50 * W.grad

    train_loss = eval_trigram_loss(W, xs_tri_train, ys_tri_train)
    dev_loss = eval_trigram_loss(W, xs_tri_dev, ys_tri_dev)
    print(f"{reg:>10}  {train_loss:>10.4f}  {dev_loss:>10.4f}")

    if dev_loss < best_dev_loss:
        best_dev_loss = dev_loss
        best_reg = reg
        best_W = W.clone().detach()

print(f"\nBest reg: {best_reg} (dev loss: {best_dev_loss:.4f})")
print(f"Final test loss: {eval_trigram_loss(best_W, xs_tri_test, ys_tri_test):.4f}")
