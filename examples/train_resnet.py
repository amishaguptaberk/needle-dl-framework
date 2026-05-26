"""MLP-ResNet training on MNIST.

Example usage:
    python examples/train_resnet.py
    python examples/train_resnet.py --data_dir /path/to/mnist --epochs 20
"""
import argparse
import needle as ndl
import needle.nn as nn
import numpy as np
import time

np.random.seed(0)


def ResidualBlock(
    dim: int,
    hidden_dim: int,
    norm: nn.Module = nn.BatchNorm1d,
    drop_prob: float = 0.1,
) -> nn.Module:
    """Build a residual block.

        x → Linear → Norm → ReLU → Dropout → Linear → Norm → (+x) → ReLU

    Args:
        dim: Input (and output) feature dimension.
        hidden_dim: Hidden dimension inside the block.
        norm: Normalization module class. Default: BatchNorm1d.
        drop_prob: Dropout probability. Default: 0.1.
    """
    return nn.Sequential(
        nn.Residual(
            nn.Sequential(
                nn.Linear(dim, hidden_dim),
                norm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(drop_prob),
                nn.Linear(hidden_dim, dim),
                norm(dim),
            )
        ),
        nn.ReLU(),
    )


def MLPResNet(
    dim: int,
    hidden_dim: int = 100,
    num_blocks: int = 3,
    num_classes: int = 10,
    norm: nn.Module = nn.BatchNorm1d,
    drop_prob: float = 0.1,
) -> nn.Module:
    """Build an MLP-ResNet classifier.

    Architecture:
        Linear(dim → hidden_dim) → ReLU →
        [ResidualBlock] × num_blocks →
        Linear(hidden_dim → num_classes)

    Args:
        dim: Input feature dimension (e.g. 784 for flattened MNIST).
        hidden_dim: Width of residual blocks.
        num_blocks: Number of residual blocks.
        num_classes: Output classes.
        norm: Normalization module class.
        drop_prob: Dropout probability inside residual blocks.
    """
    return nn.Sequential(
        nn.Linear(dim, hidden_dim),
        nn.ReLU(),
        *[ResidualBlock(hidden_dim, hidden_dim // 2, norm, drop_prob) for _ in range(num_blocks)],
        nn.Linear(hidden_dim, num_classes),
    )


def epoch(dataloader, model: nn.Module, opt=None) -> tuple:
    """Run one epoch of training or evaluation.

    Args:
        dataloader: DataLoader to iterate over.
        model: The classifier model.
        opt: Optimizer. If provided, runs in training mode; otherwise eval mode.

    Returns:
        (avg_error, avg_loss): 0/1 classification error and softmax loss averaged
            over all samples.
    """
    np.random.seed(4)
    loss_fn = nn.SoftmaxLoss()
    total_loss, total_err, total_samples = 0.0, 0.0, 0

    if opt:
        model.train()
    else:
        model.eval()

    for batch in dataloader:
        X, y = batch[0], batch[1]
        X = X.reshape((X.shape[0], -1))
        logits = model(X)
        loss = loss_fn(logits, y)

        if opt:
            opt.reset_grad()
            loss.backward()
            opt.step()

        preds = np.argmax(logits.detach().numpy(), axis=1)
        total_err += np.sum(preds != y.numpy())
        total_loss += loss.detach().numpy() * X.shape[0]
        total_samples += X.shape[0]

    return total_err / total_samples, total_loss / total_samples


def train_mnist(
    batch_size: int = 100,
    epochs: int = 10,
    optimizer=ndl.optim.Adam,
    lr: float = 0.001,
    weight_decay: float = 0.001,
    hidden_dim: int = 100,
    data_dir: str = "data",
) -> tuple:
    """Train an MLP-ResNet on MNIST and return final train/test metrics.

    Args:
        batch_size: Samples per training batch.
        epochs: Number of training epochs.
        optimizer: Optimizer class to use (default: Adam).
        lr: Learning rate.
        weight_decay: L2 regularization coefficient.
        hidden_dim: Hidden dimension of residual blocks.
        data_dir: Directory containing the MNIST gzip files.

    Returns:
        ((train_err, train_loss, test_err, test_loss), model)
    """
    np.random.seed(4)
    train_dataset = ndl.data.MNISTDataset(
        f"{data_dir}/train-images-idx3-ubyte.gz",
        f"{data_dir}/train-labels-idx1-ubyte.gz",
    )
    test_dataset = ndl.data.MNISTDataset(
        f"{data_dir}/t10k-images-idx3-ubyte.gz",
        f"{data_dir}/t10k-labels-idx1-ubyte.gz",
    )
    train_loader = ndl.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = ndl.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = MLPResNet(784, hidden_dim=hidden_dim, num_classes=10)
    opt = optimizer(model.parameters(), lr=lr, weight_decay=weight_decay)

    for ep in range(epochs):
        t0 = time.time()
        train_err, train_loss = epoch(train_loader, model, opt)
        print(f"Epoch {ep + 1}/{epochs}  train_err={train_err:.4f}  train_loss={train_loss:.4f}  ({time.time()-t0:.1f}s)")

    test_err, test_loss = epoch(test_loader, model)
    print(f"\nFinal  test_err={test_err:.4f}  test_loss={test_loss:.4f}")
    return (train_err, train_loss, test_err, test_loss), model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MLP-ResNet on MNIST")
    parser.add_argument("--data_dir", default="data", help="Directory with MNIST gzip files")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden_dim", type=int, default=100)
    args = parser.parse_args()

    train_mnist(
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        data_dir=args.data_dir,
    )
