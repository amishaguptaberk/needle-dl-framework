# Needle Deep Learning Framework

A numpy-based deep learning framework built from scratch, implementing reverse-mode automatic differentiation, neural network modules, optimizers, and a data pipeline.

## Architecture

```
needle/
├── autograd.py          # Tensor, Op, computational graph, reverse-mode autodiff
├── backend_numpy.py     # CPUDevice backed by numpy
├── ops/
│   ├── ops_mathematic.py   # Element-wise and matrix ops with gradients
│   ├── ops_logarithmic.py  # LogSoftmax, LogSumExp (numerically stable)
│   └── ops_tuple.py        # TensorTuple ops for multi-output nodes
├── nn/
│   └── modules.py          # Linear, ReLU, BatchNorm1d, LayerNorm1d, Dropout,
│                           #   Residual, Sequential, SoftmaxLoss, ...
├── optim.py             # SGD (with momentum), Adam (with bias correction)
├── init/
│   ├── init_basic.py       # rand, randn, ones, zeros, one_hot, ...
│   └── init_initializers.py # Xavier uniform/normal, Kaiming uniform/normal
├── data/
│   ├── data_basic.py       # Dataset base class, DataLoader with shuffling
│   ├── data_transforms.py  # RandomFlipHorizontal, RandomCrop
│   └── datasets/
│       ├── mnist_dataset.py   # Reads raw IDX gzip format
│       └── ndarray_dataset.py # Wraps numpy arrays
└── utils/
    ├── profiler.py    # Layer-level forward-pass timing
    └── visualize.py   # Train/test loss and error curves
```

## How it works

Every computation produces a `Tensor` node in a directed acyclic graph. Each `Op` implements:
- `compute()` — the forward pass (numpy)
- `gradient()` — returns input gradients given the output gradient

Calling `.backward()` on a scalar tensor traverses the graph in reverse topological order and accumulates gradients via the chain rule.

## Supported layers

| Module | Notes |
|---|---|
| `Linear` | Kaiming-uniform weight init |
| `ReLU` | |
| `BatchNorm1d` | Running mean/var for eval mode |
| `LayerNorm1d` | Feature-dimension normalization |
| `Dropout` | Inverted scaling, train/eval aware |
| `Residual` | Wraps any module with a skip connection |
| `Sequential` | Chain of modules |
| `SoftmaxLoss` | Numerically stable cross-entropy |

## Optimizers

| Optimizer | Features |
|---|---|
| `SGD` | Momentum (velocity buffer) |
| `Adam` | Bias correction, weight decay |

## Quick start

```bash
pip install -r requirements.txt
```

Download MNIST gzip files into `data/` then run:

```bash
python examples/train_resnet.py --data_dir data --epochs 10
```

### Training loop (library usage)

```python
import needle as ndl
import needle.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 10),
)
opt = ndl.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.SoftmaxLoss()

for X, y in dataloader:
    logits = model(X)
    loss = loss_fn(logits, y)
    opt.reset_grad()
    loss.backward()
    opt.step()
```

### Benchmark against PyTorch

```bash
python benchmarks/benchmark_needle_vs_pytorch.py --data_dir data --epochs 3
```

Sample output:
```
                               Needle        PyTorch
──────────────────────────────────────────────────────
Avg secs / epoch                3.241          0.187  (Needle 17.3x slower)
Test accuracy                  0.9612         0.9658
```

The gap is expected — Needle uses pure numpy; PyTorch calls optimized BLAS kernels.

### Layer profiler

```python
from needle.utils.profiler import Profiler

profiler = Profiler(model)
for batch in dataloader:
    profiler.run_forward(batch[0].reshape((batch[0].shape[0], -1)))

print(profiler.summary())
```

## MLP-ResNet example

`examples/train_resnet.py` builds a residual MLP:

```
Linear(784 → hidden) → ReLU →
[Linear → BatchNorm → ReLU → Dropout → Linear → BatchNorm + skip → ReLU] × 3 →
Linear(hidden → 10)
```

Reaches ~92% test accuracy on MNIST in 10 epochs with default settings.
