import torch
import torch.nn.functional as F
import random

# --- Load data and build mappings ---
words = open("names.txt", "r").read().splitlines()

chars = sorted(list(set("".join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}

# --- Split ---
random.seed(42)
random.shuffle(words)
n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))
train_words = words[:n1]
dev_words = words[n1:n2]
test_words = words[n2:]


# --- Build trigram data ---
def build_trigram_data(word_list):
    xs, ys = [], []
    for w in word_list:
        chs = [".", "."] + list(w) + ["."]
        for i in range(len(chs) - 2):
            xs.append((stoi[chs[i]], stoi[chs[i + 1]]))
            ys.append(stoi[chs[i + 2]])
    return torch.tensor(xs), torch.tensor(ys)


xs_train, ys_train = build_trigram_data(train_words)
xs_dev, ys_dev = build_trigram_data(dev_words)
xs_test, ys_test = build_trigram_data(test_words)
num_train = len(ys_train)

reg_strengths = [0.0, 0.0001, 0.001, 0.01, 0.1, 0.5, 1.0, 5.0]


# =====================================================================
# Experiment 1: 729-input one-hot (each pair is its own token)
# W: 729x27 = 19,683 parameters
# =====================================================================
def encode_729(xs):
    # Combine two chars into a single index: char1 * 27 + char2
    combined = xs[:, 0] * 27 + xs[:, 1]
    return F.one_hot(combined, num_classes=729).float()


def eval_729(W, xs, ys):
    with torch.no_grad():
        xenc = encode_729(xs)
        logits = xenc @ W
        counts = logits.exp()
        probs = counts / counts.sum(1, keepdims=True)
        return -probs[torch.arange(len(ys)), ys].log().mean().item()


print("=" * 60)
print("Experiment 1: 729-input one-hot (19,683 params)")
print("=" * 60)
print(f"{'reg':>10}  {'train':>10}  {'dev':>10}")

best_dev, best_reg, best_W = float("inf"), None, None
for reg in reg_strengths:
    g = torch.Generator().manual_seed(2147483647)
    W = torch.randn((729, 27), generator=g, requires_grad=True)

    for k in range(200):
        xenc = encode_729(xs_train)
        logits = xenc @ W
        counts = logits.exp()
        probs = counts / counts.sum(1, keepdims=True)
        loss = (
            -probs[torch.arange(num_train), ys_train].log().mean()
            + reg * (W**2).mean()
        )
        W.grad = None
        loss.backward()
        W.data += -50 * W.grad

    train_loss = eval_729(W, xs_train, ys_train)
    dev_loss = eval_729(W, xs_dev, ys_dev)
    print(f"{reg:>10}  {train_loss:>10.4f}  {dev_loss:>10.4f}")
    if dev_loss < best_dev:
        best_dev, best_reg, best_W = dev_loss, reg, W.clone().detach()

print(f"Best reg: {best_reg} (dev: {best_dev:.4f})")
print(f"Test loss: {eval_729(best_W, xs_test, ys_test):.4f}")


# =====================================================================
# Experiment 2: 54-input concat + hidden layer (tanh activation)
# W1: 54x128, W2: 128x27 = 6,912 + 3,456 = 10,368 parameters
# =====================================================================
HIDDEN = 128
LR_HIDDEN = 1.0
STEPS_HIDDEN = 500


def eval_hidden_54(W1, W2, xs, ys):
    with torch.no_grad():
        xenc1 = F.one_hot(xs[:, 0], num_classes=27).float()
        xenc2 = F.one_hot(xs[:, 1], num_classes=27).float()
        xenc = torch.cat([xenc1, xenc2], dim=1)
        h = (xenc @ W1).tanh()
        logits = h @ W2
        counts = logits.exp()
        probs = counts / counts.sum(1, keepdims=True)
        return -probs[torch.arange(len(ys)), ys].log().mean().item()


print()
print("=" * 60)
print(f"Experiment 2: 54-input + hidden layer ({HIDDEN} units, {54*HIDDEN + HIDDEN*27} params)")
print(f"  lr={LR_HIDDEN}, steps={STEPS_HIDDEN}")
print("=" * 60)
print(f"{'reg':>10}  {'train':>10}  {'dev':>10}")

best_dev, best_reg, best_W1, best_W2 = float("inf"), None, None, None
for reg in reg_strengths:
    g = torch.Generator().manual_seed(2147483647)
    W1 = (torch.randn((54, HIDDEN), generator=g) * 0.1).requires_grad_(True)
    W2 = (torch.randn((HIDDEN, 27), generator=g) * 0.1).requires_grad_(True)

    for k in range(STEPS_HIDDEN):
        xenc1 = F.one_hot(xs_train[:, 0], num_classes=27).float()
        xenc2 = F.one_hot(xs_train[:, 1], num_classes=27).float()
        xenc = torch.cat([xenc1, xenc2], dim=1)
        h = (xenc @ W1).tanh()
        logits = h @ W2
        counts = logits.exp()
        probs = counts / counts.sum(1, keepdims=True)
        loss = (
            -probs[torch.arange(num_train), ys_train].log().mean()
            + reg * ((W1**2).mean() + (W2**2).mean())
        )
        W1.grad = None
        W2.grad = None
        loss.backward()
        W1.data += -LR_HIDDEN * W1.grad
        W2.data += -LR_HIDDEN * W2.grad

    train_loss = eval_hidden_54(W1, W2, xs_train, ys_train)
    dev_loss = eval_hidden_54(W1, W2, xs_dev, ys_dev)
    print(f"{reg:>10}  {train_loss:>10.4f}  {dev_loss:>10.4f}")
    if dev_loss < best_dev:
        best_dev, best_reg = dev_loss, reg
        best_W1, best_W2 = W1.clone().detach(), W2.clone().detach()

print(f"Best reg: {best_reg} (dev: {best_dev:.4f})")
print(f"Test loss: {eval_hidden_54(best_W1, best_W2, xs_test, ys_test):.4f}")


# =====================================================================
# Experiment 3: 729-input + hidden layer
# W1: 729x128, W2: 128x27 = 93,312 + 3,456 = 96,768 parameters
# =====================================================================
print()
print("=" * 60)
print(f"Experiment 3: 729-input + hidden layer ({HIDDEN} units, {729*HIDDEN + HIDDEN*27} params)")
print(f"  lr={LR_HIDDEN}, steps={STEPS_HIDDEN}")
print("=" * 60)
print(f"{'reg':>10}  {'train':>10}  {'dev':>10}")


def eval_hidden_729(W1, W2, xs, ys):
    with torch.no_grad():
        xenc = encode_729(xs)
        h = (xenc @ W1).tanh()
        logits = h @ W2
        counts = logits.exp()
        probs = counts / counts.sum(1, keepdims=True)
        return -probs[torch.arange(len(ys)), ys].log().mean().item()


best_dev, best_reg, best_W1, best_W2 = float("inf"), None, None, None
for reg in reg_strengths:
    g = torch.Generator().manual_seed(2147483647)
    W1 = (torch.randn((729, HIDDEN), generator=g) * 0.1).requires_grad_(True)
    W2 = (torch.randn((HIDDEN, 27), generator=g) * 0.1).requires_grad_(True)

    for k in range(STEPS_HIDDEN):
        xenc = encode_729(xs_train)
        h = (xenc @ W1).tanh()
        logits = h @ W2
        counts = logits.exp()
        probs = counts / counts.sum(1, keepdims=True)
        loss = (
            -probs[torch.arange(num_train), ys_train].log().mean()
            + reg * ((W1**2).mean() + (W2**2).mean())
        )
        W1.grad = None
        W2.grad = None
        loss.backward()
        W1.data += -LR_HIDDEN * W1.grad
        W2.data += -LR_HIDDEN * W2.grad

    train_loss = eval_hidden_729(W1, W2, xs_train, ys_train)
    dev_loss = eval_hidden_729(W1, W2, xs_dev, ys_dev)
    print(f"{reg:>10}  {train_loss:>10.4f}  {dev_loss:>10.4f}")
    if dev_loss < best_dev:
        best_dev, best_reg = dev_loss, reg
        best_W1, best_W2 = W1.clone().detach(), W2.clone().detach()

print(f"Best reg: {best_reg} (dev: {best_dev:.4f})")
print(f"Test loss: {eval_hidden_729(best_W1, best_W2, xs_test, ys_test):.4f}")
