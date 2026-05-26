"""Benchmark: Needle vs PyTorch on a small MLP trained on MNIST.

Trains the same 2-layer MLP (784 → 256 → 128 → 10) for a fixed number of
steps and compares:
  - Seconds per epoch
  - Final test accuracy

Usage:
    # Download MNIST first, then:
    python benchmarks/benchmark_needle_vs_pytorch.py --data_dir data/

MNIST gzip files expected at data_dir/:
    train-images-idx3-ubyte.gz
    train-labels-idx1-ubyte.gz
    t10k-images-idx3-ubyte.gz
    t10k-labels-idx1-ubyte.gz
"""
import argparse
import time
import sys
import os

import numpy as np

# ── allow running from the repo root ──────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ─────────────────────────────────────────────────────────────────────────────
# Needle implementation
# ─────────────────────────────────────────────────────────────────────────────

def build_needle_model(hidden: int = 256):
    import needle.nn as nn
    return nn.Sequential(
        nn.Linear(784, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden // 2),
        nn.ReLU(),
        nn.Linear(hidden // 2, 10),
    )


def run_needle(data_dir: str, epochs: int, batch_size: int, hidden: int, lr: float):
    import needle as ndl
    import needle.nn as nn

    train_ds = ndl.data.MNISTDataset(
        f"{data_dir}/train-images-idx3-ubyte.gz",
        f"{data_dir}/train-labels-idx1-ubyte.gz",
    )
    test_ds = ndl.data.MNISTDataset(
        f"{data_dir}/t10k-images-idx3-ubyte.gz",
        f"{data_dir}/t10k-labels-idx1-ubyte.gz",
    )
    train_loader = ndl.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = ndl.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_needle_model(hidden)
    opt = ndl.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.SoftmaxLoss()

    epoch_times = []
    for _ in range(epochs):
        model.train()
        t0 = time.perf_counter()
        for batch in train_loader:
            X, y = batch[0].reshape((batch[0].shape[0], -1)), batch[1]
            logits = model(X)
            loss = loss_fn(logits, y)
            opt.reset_grad()
            loss.backward()
            opt.step()
        epoch_times.append(time.perf_counter() - t0)

    model.eval()
    correct, total = 0, 0
    for batch in test_loader:
        X, y = batch[0].reshape((batch[0].shape[0], -1)), batch[1]
        preds = np.argmax(model(X).detach().numpy(), axis=1)
        correct += np.sum(preds == y.numpy())
        total += y.shape[0]

    return np.mean(epoch_times), correct / total


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch implementation (same architecture)
# ─────────────────────────────────────────────────────────────────────────────

def run_pytorch(data_dir: str, epochs: int, batch_size: int, hidden: int, lr: float):
    try:
        import torch
        import torch.nn as nn
        import torchvision
        import torchvision.transforms as transforms
    except ImportError:
        return None, None

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(784, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden // 2),
                nn.ReLU(),
                nn.Linear(hidden // 2, 10),
            )

        def forward(self, x):
            return self.net(x)

    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = torchvision.datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_ds = torchvision.datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    epoch_times = []
    for _ in range(epochs):
        model.train()
        t0 = time.perf_counter()
        for X, y in train_loader:
            X = X.view(X.shape[0], -1)
            loss = loss_fn(model(X), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        epoch_times.append(time.perf_counter() - t0)

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in test_loader:
            preds = model(X.view(X.shape[0], -1)).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.shape[0]

    return np.mean(epoch_times), correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data", help="MNIST data directory")
    parser.add_argument("--epochs", type=int, default=3, help="Epochs to train")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=256, help="Hidden layer size")
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    print(f"Benchmark: Needle vs PyTorch — MLP on MNIST")
    print(f"  epochs={args.epochs}  batch_size={args.batch_size}  hidden={args.hidden}  lr={args.lr}\n")

    print("Running Needle...")
    ndl_time, ndl_acc = run_needle(args.data_dir, args.epochs, args.batch_size, args.hidden, args.lr)

    print("Running PyTorch...")
    pt_time, pt_acc = run_pytorch(args.data_dir, args.epochs, args.batch_size, args.hidden, args.lr)

    # ── results table ──────────────────────────────────────────────────────────
    col = 14
    print(f"\n{'':30} {'Needle':>{col}} {'PyTorch':>{col}}")
    print("─" * (30 + col * 2 + 2))
    print(f"{'Avg secs / epoch':<30} {ndl_time:>{col}.3f}", end="")
    if pt_time is not None:
        speedup = ndl_time / pt_time
        print(f" {pt_time:>{col}.3f}  (Needle {speedup:.1f}x slower)")
    else:
        print(f" {'N/A (no torch)':>{col}}")

    print(f"{'Test accuracy':<30} {ndl_acc:>{col}.4f}", end="")
    if pt_acc is not None:
        print(f" {pt_acc:>{col}.4f}")
    else:
        print(f" {'N/A':>{col}}")

    print()
    if pt_time is not None:
        print("Note: Needle uses a pure-numpy CPU backend; PyTorch uses optimized BLAS.")
        print("The accuracy gap (if any) reflects architecture parity, not correctness.")


if __name__ == "__main__":
    main()
