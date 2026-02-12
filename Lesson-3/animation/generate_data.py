"""Generate real training data for Lesson 3 MLP animations.

Faithfully reproduces the model from build_makemore_mlp.py with identical
seeds and hyperparameters. Produces data.py and training_snapshots.py.
"""

import random
import sys

import torch
import torch.nn.functional as F

# --- Load data ---
NAMES_PATH = "../names.txt"
words = open(NAMES_PATH, "r").read().splitlines()
print(f"Loaded {len(words)} words")

# Build vocabulary
chars = sorted(list(set("".join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}
print(f"Vocabulary: {len(stoi)} characters")

# Build dataset
block_size = 3


def build_dataset(words):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]
    X = torch.tensor(X)
    Y = torch.tensor(Y)
    return X, Y


# Train/dev/test split with same seed as original
random.seed(42)
random.shuffle(words)
n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))

Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xte, Yte = build_dataset(words[n2:])

print(f"Train: {Xtr.shape[0]}, Dev: {Xdev.shape[0]}, Test: {Xte.shape[0]}")

# --- Initialize model with same seed ---
g = torch.Generator().manual_seed(2147483647)
C = torch.randn((27, 10), generator=g)
W1 = torch.randn((30, 200), generator=g)
b1 = torch.randn(200, generator=g)
W2 = torch.randn((200, 27), generator=g)
b2 = torch.randn(27, generator=g)
parameters = [C, W1, b1, W2, b2]

num_params = sum(p.nelement() for p in parameters)
print(f"Total parameters: {num_params}")

for p in parameters:
    p.requires_grad = True

# --- Capture initial embedding state ---
SNAPSHOT_ITERS = [0, 1000, 5000, 10000, 50000, 100000, 150000, 199999]
embedding_snapshots = {}
embedding_2d = {}

# Save initial state (iter 0)
embedding_snapshots[0] = C.detach().clone().tolist()
embedding_2d[0] = C[:, 0:2].detach().clone().tolist()

# --- Loss curve sampling points ---
# Sample ~100 points across 200k iterations (more at start, fewer at end)
loss_sample_points = set(SNAPSHOT_ITERS)
# First 100 iters: every 10
for i in range(0, 100, 10):
    loss_sample_points.add(i)
# 100-1000: every 100
for i in range(100, 1000, 100):
    loss_sample_points.add(i)
# 1000-10000: every 500
for i in range(1000, 10000, 500):
    loss_sample_points.add(i)
# 10000-200000: every 2000
for i in range(10000, 200000, 2000):
    loss_sample_points.add(i)
loss_sample_points.add(199999)

loss_curve = {}

# --- Also capture forward pass example at random init ---
# Context (., ., e) predicting "m" in "emma"
context_example = [0, 0, 5]  # ., ., e
with torch.no_grad():
    emb_ex = C[torch.tensor([context_example])]
    h_ex = torch.tanh(emb_ex.view(1, -1) @ W1 + b1)
    logits_ex = h_ex @ W2 + b2
    probs_ex = F.softmax(logits_ex, dim=1)

random_init_forward = {
    "context": context_example,
    "context_chars": [".", ".", "e"],
    "target_char": "m",
    "target_idx": 13,
    "embedding_vectors": [C[idx].detach().tolist() for idx in context_example],
    "concat_30dim": emb_ex.view(-1, 30)[0].detach().tolist(),
    "hidden_200dim_sample": h_ex[0, :10].detach().tolist(),
    "logits_27": logits_ex[0].detach().tolist(),
    "probs_27": probs_ex[0].detach().tolist(),
    "target_prob": probs_ex[0, 13].item(),
    "target_loss": -torch.log(probs_ex[0, 13]).item(),
}

# Capture random init probs for key contexts
random_init_probs = {}
key_contexts = [
    ([0, 0, 0], "..."),   # start
    ([0, 0, 5], "..e"),   # start of emma
    ([0, 5, 13], ".em"),  # emma context
]
with torch.no_grad():
    for ctx, label in key_contexts:
        emb = C[torch.tensor([ctx])]
        h = torch.tanh(emb.view(1, -1) @ W1 + b1)
        logits = h @ W2 + b2
        probs = F.softmax(logits, dim=1)
        top_indices = probs[0].argsort(descending=True)[:10]
        random_init_probs[label] = [(itos[idx.item()], probs[0, idx].item()) for idx in top_indices]

# --- Training loop ---
print("Training 200,000 iterations...")
for i in range(200000):
    # Minibatch
    ix = torch.randint(0, Xtr.shape[0], (32,))

    # Forward pass
    emb = C[Xtr[ix]]
    h = torch.tanh(emb.view(-1, 30) @ W1 + b1)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, Ytr[ix])

    # Backward pass
    for p in parameters:
        p.grad = None
    loss.backward()

    # Update
    lr = 0.1 if i < 100000 else 0.01
    for p in parameters:
        p.data += -lr * p.grad

    # Track loss
    if i in loss_sample_points:
        loss_curve[i] = round(loss.log10().item(), 6)

    # Save snapshots
    if i in SNAPSHOT_ITERS and i != 0:
        embedding_snapshots[i] = C.detach().clone().tolist()
        embedding_2d[i] = C[:, 0:2].detach().clone().tolist()

    if i % 20000 == 0:
        print(f"  Step {i}: loss = {loss.item():.4f}")

print(f"  Step 199999: loss = {loss.item():.4f}")

# --- Evaluate final losses ---
with torch.no_grad():
    emb = C[Xtr]
    h = torch.tanh(emb.view(-1, 30) @ W1 + b1)
    logits = h @ W2 + b2
    train_loss = F.cross_entropy(logits, Ytr).item()

    emb = C[Xdev]
    h = torch.tanh(emb.view(-1, 30) @ W1 + b1)
    logits = h @ W2 + b2
    dev_loss = F.cross_entropy(logits, Ydev).item()

    emb = C[Xte]
    h = torch.tanh(emb.view(-1, 30) @ W1 + b1)
    logits = h @ W2 + b2
    test_loss = F.cross_entropy(logits, Yte).item()

print(f"\nFinal losses:")
print(f"  Train: {train_loss:.4f}")
print(f"  Dev:   {dev_loss:.4f}")
print(f"  Test:  {test_loss:.4f}")

# --- Get trained probabilities for key contexts ---
trained_probs = {}
key_contexts_trained = [
    ([0, 0, 0], "..."),
    ([0, 0, 5], "..e"),
    ([0, 5, 13], ".em"),
    ([5, 13, 13], "emm"),
    ([13, 13, 1], "mma"),
    ([0, 0, 3], "..c"),
    ([0, 3, 1], ".ca"),
    ([3, 1, 18], "car"),
]
with torch.no_grad():
    for ctx, label in key_contexts_trained:
        emb = C[torch.tensor([ctx])]
        h = torch.tanh(emb.view(1, -1) @ W1 + b1)
        logits = h @ W2 + b2
        probs = F.softmax(logits, dim=1)
        top_indices = probs[0].argsort(descending=True)[:10]
        trained_probs[label] = [(itos[idx.item()], round(probs[0, idx].item(), 6)) for idx in top_indices]

# --- Forward pass example with trained model ---
with torch.no_grad():
    emb_ex = C[torch.tensor([context_example])]
    h_ex = torch.tanh(emb_ex.view(1, -1) @ W1 + b1)
    logits_ex = h_ex @ W2 + b2
    probs_ex = F.softmax(logits_ex, dim=1)

trained_forward = {
    "context": context_example,
    "context_chars": [".", ".", "e"],
    "target_char": "m",
    "target_idx": 13,
    "embedding_vectors": [C[idx].detach().tolist() for idx in context_example],
    "concat_30dim": emb_ex.view(-1, 30)[0].detach().tolist(),
    "hidden_200dim_sample": h_ex[0, :10].detach().tolist(),
    "logits_27": logits_ex[0].detach().tolist(),
    "probs_27": probs_ex[0].detach().tolist(),
    "target_prob": probs_ex[0, 13].item(),
    "target_loss": -torch.log(probs_ex[0, 13]).item(),
}

# --- Sample names ---
g_sample = torch.Generator().manual_seed(2147483647 + 10)
sampled_names = []
with torch.no_grad():
    for _ in range(20):
        out = []
        context = [0] * block_size
        while True:
            emb = C[torch.tensor([context])]
            h = torch.tanh(emb.view(1, -1) @ W1 + b1)
            logits = h @ W2 + b2
            probs = F.softmax(logits, dim=1)
            ix = torch.multinomial(probs, num_samples=1, generator=g_sample).item()
            context = context[1:] + [ix]
            out.append(ix)
            if ix == 0:
                break
        name = "".join(itos[i] for i in out[:-1])
        sampled_names.append(name)

print(f"\nSampled names: {sampled_names}")

# --- Get first 10 dataset names (from shuffled order) ---
dataset_names = words[:10]

# --- Get Lesson 2 comparison names (from Lesson-2 data.py) ---
lesson2_names = [
    "anugeenvi", "smarbian", "dante", "na", "silayley",
    "kamah", "auman", "ea", "achaden", "dazi",
]

# --- W1 heatmap subset ---
w1_heatmap = W1[:15, :15].detach().tolist()

# ============================================================
# Write data.py
# ============================================================
print("\nWriting data.py...")

with open("data.py", "w") as f:
    f.write("# All values computed from running generate_data.py\n")
    f.write("# Faithfully reproduces build_makemore_mlp.py with identical seeds\n")
    f.write("# DO NOT EDIT MANUALLY — these are real model outputs\n\n")

    # STOI / ITOS
    f.write("STOI = {\n")
    f.write('    ".": 0,\n')
    line = "    "
    for ch in "abcdefghijklmnopqrstuvwxyz":
        line += f'"{ch}": {stoi[ch]}, '
        if stoi[ch] % 8 == 0:
            f.write(line.rstrip() + "\n")
            line = "    "
    if line.strip():
        f.write(line.rstrip() + "\n")
    f.write("}\n")
    f.write("ITOS = {v: k for k, v in STOI.items()}\n\n")

    # Dataset stats
    f.write(f"NUM_WORDS = {len(words)}\n")
    f.write(f"NUM_TRAIN = {Xtr.shape[0]}\n")
    f.write(f"NUM_DEV = {Xdev.shape[0]}\n")
    f.write(f"NUM_TEST = {Xte.shape[0]}\n\n")

    # Loss curve
    f.write("# Loss curve: {iteration: log10(loss)} sampled across 200k iterations\n")
    f.write("LOSS_CURVE = {\n")
    for k in sorted(loss_curve.keys()):
        f.write(f"    {k}: {loss_curve[k]},\n")
    f.write("}\n\n")

    # Final losses
    f.write(f"TRAIN_LOSS = {train_loss:.4f}\n")
    f.write(f"DEV_LOSS = {dev_loss:.4f}\n")
    f.write(f"TEST_LOSS = {test_loss:.4f}\n")
    f.write("LESSON2_LOSS = 2.4422\n\n")

    # Trained probs
    f.write("# Trained probability distributions: P(next | context) — top 10\n")
    f.write("TRAINED_PROBS = {\n")
    for ctx_label, probs_list in trained_probs.items():
        f.write(f'    "{ctx_label}": [\n')
        for char, prob in probs_list:
            f.write(f'        ("{char}", {prob}),\n')
        f.write("    ],\n")
    f.write("}\n\n")

    # Random init probs
    f.write("# Random-init probability distributions for comparison\n")
    f.write("RANDOM_INIT_PROBS = {\n")
    for ctx_label, probs_list in random_init_probs.items():
        f.write(f'    "{ctx_label}": [\n')
        for char, prob in probs_list:
            f.write(f'        ("{char}", {round(prob, 6)}),\n')
        f.write("    ],\n")
    f.write("}\n\n")

    # Forward pass example (trained)
    f.write("# Forward pass example: context (., ., e) → m (trained model)\n")
    f.write("FORWARD_PASS_EXAMPLE = {\n")
    f.write(f'    "context": {trained_forward["context"]},\n')
    f.write(f'    "context_chars": {trained_forward["context_chars"]},\n')
    f.write(f'    "target_char": "{trained_forward["target_char"]}",\n')
    f.write(f'    "target_idx": {trained_forward["target_idx"]},\n')
    f.write(f'    "embedding_vectors": [\n')
    for vec in trained_forward["embedding_vectors"]:
        f.write(f"        {[round(v, 6) for v in vec]},\n")
    f.write("    ],\n")
    f.write(f'    "concat_30dim": {[round(v, 6) for v in trained_forward["concat_30dim"]]},\n')
    f.write(f'    "hidden_sample": {[round(v, 6) for v in trained_forward["hidden_200dim_sample"]]},\n')
    f.write(f'    "target_prob": {round(trained_forward["target_prob"], 6)},\n')
    f.write(f'    "target_loss": {round(trained_forward["target_loss"], 6)},\n')
    f.write("}\n\n")

    # Forward pass example (random init)
    f.write("# Forward pass example at random init (for comparison)\n")
    f.write("FORWARD_PASS_RANDOM = {\n")
    f.write(f'    "target_prob": {round(random_init_forward["target_prob"], 6)},\n')
    f.write(f'    "target_loss": {round(random_init_forward["target_loss"], 6)},\n')
    f.write("}\n\n")

    # Sampled names
    f.write("SAMPLED_NAMES = [\n")
    for i in range(0, len(sampled_names), 5):
        batch = sampled_names[i : i + 5]
        f.write("    " + ", ".join(f'"{n}"' for n in batch) + ",\n")
    f.write("]\n\n")

    # Dataset names
    f.write("DATASET_NAMES = [\n")
    f.write("    " + ", ".join(f'"{n}"' for n in dataset_names) + ",\n")
    f.write("]\n\n")

    # Lesson 2 names
    f.write("LESSON2_NAMES = [\n")
    f.write("    " + ", ".join(f'"{n}"' for n in lesson2_names) + ",\n")
    f.write("]\n")

print("data.py written.")

# ============================================================
# Write training_snapshots.py
# ============================================================
print("Writing training_snapshots.py...")

with open("training_snapshots.py", "w") as f:
    f.write("# Embedding snapshots from MLP model training\n")
    f.write("# Generated by generate_data.py — same seeds as build_makemore_mlp.py\n")
    f.write("# DO NOT EDIT MANUALLY\n\n")

    # Full embedding snapshots (27x10)
    f.write("# Full C embedding matrix (27x10) at key training iterations\n")
    f.write("EMBEDDING_SNAPSHOTS = {\n")
    for iter_num in sorted(embedding_snapshots.keys()):
        f.write(f"    {iter_num}: [\n")
        for row in embedding_snapshots[iter_num]:
            f.write(f"        {[round(v, 6) for v in row]},\n")
        f.write("    ],\n")
    f.write("}\n\n")

    # 2D embedding snapshots (27x2) — first two dims
    f.write("# C[:,0:2] at key iterations (for scatter plot animation)\n")
    f.write("EMBEDDING_2D = {\n")
    for iter_num in sorted(embedding_2d.keys()):
        f.write(f"    {iter_num}: [\n")
        for row in embedding_2d[iter_num]:
            f.write(f"        [{round(row[0], 6)}, {round(row[1], 6)}],\n")
        f.write("    ],\n")
    f.write("}\n\n")

    # W1 heatmap
    f.write("# W1 subset (15x15) at final iteration for heatmap visualization\n")
    f.write("W1_HEATMAP = [\n")
    for row in w1_heatmap:
        f.write(f"    {[round(v, 6) for v in row]},\n")
    f.write("]\n")

print("training_snapshots.py written.")
print("\nDone! All data files generated.")
