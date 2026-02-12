"""
E01: Hyperparameter search to beat Karpathy's best validation loss of 2.2
using the MLP character-level language model from Lesson 3.

Uses Optuna for automated hyperparameter tuning.
Designed to run for ~6 hours.
"""

import random
import time

import optuna
import torch
import torch.nn.functional as F

# --- Load data and build mappings ---
words = open("names.txt", "r").read().splitlines()

chars = sorted(list(set("".join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}
vocab_size = 27

# --- Train/dev/test split (same as Karpathy) ---
random.seed(42)
random.shuffle(words)
n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))


def build_dataset(word_list, block_size):
    X, Y = [], []
    for w in word_list:
        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]
    return torch.tensor(X), torch.tensor(Y)


def train_and_evaluate(trial):
    # --- Hyperparameters to tune ---
    block_size = trial.suggest_int("block_size", 3, 8)
    embed_dim = trial.suggest_int("embed_dim", 2, 30)
    hidden_size = trial.suggest_int("hidden_size", 64, 512)
    n_hidden_layers = trial.suggest_int("n_hidden_layers", 1, 3)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256, 512])
    lr_start = trial.suggest_float("lr_start", 0.01, 1.0, log=True)
    lr_end = trial.suggest_float("lr_end", 0.0001, 0.1, log=True)
    total_steps = trial.suggest_int("total_steps", 50000, 300000, step=10000)
    lr_decay_frac = trial.suggest_float("lr_decay_frac", 0.3, 0.8)
    init_scale = trial.suggest_float("init_scale", 0.01, 0.5, log=True)

    # Ensure lr_end < lr_start
    if lr_end >= lr_start:
        lr_end = lr_start * 0.1

    # --- Build datasets with this block_size ---
    Xtr, Ytr = build_dataset(words[:n1], block_size)
    Xdev, Ydev = build_dataset(words[n1:n2], block_size)

    # --- Initialize network ---
    fan_in = block_size * embed_dim
    g = torch.Generator().manual_seed(2147483647)

    C = torch.randn((vocab_size, embed_dim), generator=g) * init_scale

    # Build hidden layers
    W_hidden = []
    b_hidden = []
    layer_input_size = fan_in
    for layer_idx in range(n_hidden_layers):
        W = torch.randn((layer_input_size, hidden_size), generator=g) * init_scale
        b = torch.randn(hidden_size, generator=g) * init_scale
        W_hidden.append(W)
        b_hidden.append(b)
        layer_input_size = hidden_size

    W_out = torch.randn((hidden_size, vocab_size), generator=g) * init_scale
    b_out = torch.randn(vocab_size, generator=g) * 0.0  # zero init output bias

    parameters = [C] + W_hidden + b_hidden + [W_out, b_out]
    for p in parameters:
        p.requires_grad = True

    n_params = sum(p.nelement() for p in parameters)
    trial.set_user_attr("n_params", n_params)

    # --- Training loop ---
    decay_step = int(total_steps * lr_decay_frac)

    for i in range(total_steps):
        # Mini-batch
        ix = torch.randint(0, Xtr.shape[0], (batch_size,))

        # Forward pass
        emb = C[Xtr[ix]]  # (batch, block_size, embed_dim)
        h = emb.view(-1, fan_in)
        for W, b in zip(W_hidden, b_hidden):
            h = torch.tanh(h @ W + b)
        logits = h @ W_out + b_out
        loss = F.cross_entropy(logits, Ytr[ix])

        # Backward pass
        for p in parameters:
            p.grad = None
        loss.backward()

        # Learning rate schedule
        lr = lr_start if i < decay_step else lr_end
        for p in parameters:
            p.data += -lr * p.grad

        # Pruning: report intermediate values every 10k steps
        if i > 0 and i % 10000 == 0:
            with torch.no_grad():
                emb = C[Xdev]
                h = emb.view(-1, fan_in)
                for W, b in zip(W_hidden, b_hidden):
                    h = torch.tanh(h @ W + b)
                logits = h @ W_out + b_out
                dev_loss = F.cross_entropy(logits, Ydev).item()
            trial.report(dev_loss, i)
            if trial.should_prune():
                raise optuna.TrialPruned()

    # --- Final evaluation ---
    with torch.no_grad():
        # Train loss
        emb = C[Xtr]
        h = emb.view(-1, fan_in)
        for W, b in zip(W_hidden, b_hidden):
            h = torch.tanh(h @ W + b)
        logits = h @ W_out + b_out
        train_loss = F.cross_entropy(logits, Ytr).item()

        # Dev loss
        emb = C[Xdev]
        h = emb.view(-1, fan_in)
        for W, b in zip(W_hidden, b_hidden):
            h = torch.tanh(h @ W + b)
        logits = h @ W_out + b_out
        dev_loss = F.cross_entropy(logits, Ydev).item()

    trial.set_user_attr("train_loss", train_loss)
    return dev_loss


if __name__ == "__main__":
    study = optuna.create_study(
        study_name="makemore_mlp_e01",
        direction="minimize",
        storage="sqlite:///e01_optuna.db",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=30000),
    )

    print("=" * 60)
    print("E01: Optuna hyperparameter search")
    print(f"Target: beat validation loss of 2.2")
    import os
    timeout_minutes = int(os.environ.get("TIMEOUT_MINUTES", "360"))
    timeout_seconds = timeout_minutes * 60
    print(f"Running for {timeout_minutes} minutes")
    print("=" * 60)

    start_time = time.time()

    study.optimize(
        train_and_evaluate,
        timeout=timeout_seconds,
        show_progress_bar=True,
    )

    elapsed = time.time() - start_time
    hours = elapsed / 3600

    print()
    print("=" * 60)
    print(f"Search complete after {hours:.1f} hours")
    print(f"Total trials: {len(study.trials)}")
    print(f"Best validation loss: {study.best_value:.4f}")
    print()
    print("Best hyperparameters:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    print(f"  n_params: {study.best_trial.user_attrs.get('n_params', 'N/A')}")
    print(f"  train_loss: {study.best_trial.user_attrs.get('train_loss', 'N/A')}")
    print("=" * 60)

    # Also print top 5 trials
    print()
    print("Top 5 trials:")
    trials = sorted(study.trials, key=lambda t: t.value if t.value is not None else float("inf"))
    for i, t in enumerate(trials[:5]):
        print(f"  #{i+1}: val_loss={t.value:.4f}, params={t.params}")
        print(f"        n_params={t.user_attrs.get('n_params', 'N/A')}, train_loss={t.user_attrs.get('train_loss', 'N/A'):.4f}")
