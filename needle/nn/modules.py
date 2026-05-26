"""Neural network modules."""
from typing import Any
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np


class Parameter(Tensor):
    """A special tensor that represents a trainable model parameter."""


def _unpack_params(value: object) -> list:
    """Recursively collect all Parameters from an object."""
    if isinstance(value, Parameter):
        return [value]
    elif isinstance(value, Module):
        return value.parameters()
    elif isinstance(value, dict):
        params = []
        for k, v in value.items():
            params += _unpack_params(v)
        return params
    elif isinstance(value, (list, tuple)):
        params = []
        for v in value:
            params += _unpack_params(v)
        return params
    else:
        return []


def _child_modules(value: object) -> list:
    """Recursively collect all Modules from an object."""
    if isinstance(value, Module):
        modules = [value]
        modules.extend(_child_modules(value.__dict__))
        return modules
    if isinstance(value, dict):
        modules = []
        for k, v in value.items():
            modules += _child_modules(v)
        return modules
    elif isinstance(value, (list, tuple)):
        modules = []
        for v in value:
            modules += _child_modules(v)
        return modules
    else:
        return []


class Module:
    """Base class for all neural network modules."""

    def __init__(self) -> None:
        self.training = True

    def parameters(self) -> list:
        """Return all Parameters in this module (recursive)."""
        return _unpack_params(self.__dict__)

    def _children(self) -> list:
        return _child_modules(self.__dict__)

    def eval(self) -> None:
        """Switch module and all children to eval mode."""
        self.training = False
        for m in self._children():
            m.training = False

    def train(self) -> None:
        """Switch module and all children to train mode."""
        self.training = True
        for m in self._children():
            m.training = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Identity(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


class Linear(Module):
    """Fully-connected linear layer: y = xW + b"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Any = None,
        dtype: str = "float32",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(
            init.kaiming_uniform(in_features, out_features, device=device, dtype=dtype)
        )
        self.bias = (
            Parameter(
                init.kaiming_uniform(out_features, 1, device=device, dtype=dtype).reshape((1, out_features))
            )
            if bias
            else None
        )

    def forward(self, X: Tensor) -> Tensor:
        res = X @ self.weight
        if self.bias:
            res = res + self.bias.broadcast_to(res.shape)
        return res


class Flatten(Module):
    """Flatten all non-batch dimensions into a single vector.

    Input shape (B, d0, d1, ...) → output shape (B, d0*d1*...).
    """

    def forward(self, X: Tensor) -> Tensor:
        B = X.shape[0]
        flat = 1
        for d in X.shape[1:]:
            flat *= d
        return X.reshape((B, flat))


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return ops.relu(x)


class Sequential(Module):
    """Run modules in sequence, passing each output as the next input."""

    def __init__(self, *modules: Module) -> None:
        super().__init__()
        self.modules = modules

    def forward(self, x: Tensor) -> Tensor:
        for m in self.modules:
            x = m(x)
        return x


class SoftmaxLoss(Module):
    """Cross-entropy loss from raw logits.

    Uses numerically stable log-softmax internally.
    Expects integer class labels (not one-hot).
    """

    def forward(self, logits: Tensor, y: Tensor) -> Tensor:
        batch_size, num_classes = logits.shape
        y_one_hot = init.one_hot(num_classes, y, device=logits.device, dtype=logits.dtype)
        log_softmax = ops.logsoftmax(logits)
        return -(log_softmax * y_one_hot).sum() / batch_size


class BatchNorm1d(Module):
    """Batch normalization for 1D (fully-connected) inputs.

    During training: normalizes over the batch dimension, updates running stats.
    During eval: uses stored running mean/var.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        device: Any = None,
        dtype: str = "float32",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.momentum = momentum
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))
        self.running_mean = init.zeros(dim, device=device, dtype=dtype)
        self.running_var = init.ones(dim, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            B = x.shape[0]
            mean = x.sum(axes=(0,)) / B
            diff = x - mean.broadcast_to(x.shape)
            var = (diff ** 2).sum(axes=(0,)) / B
            self.running_mean = (
                (1 - self.momentum) * self.running_mean + self.momentum * mean.detach()
            )
            self.running_var = (
                (1 - self.momentum) * self.running_var + self.momentum * var.detach()
            )
            x_hat = diff / ((var + self.eps) ** 0.5).broadcast_to(x.shape)
        else:
            x_hat = (x - self.running_mean.broadcast_to(x.shape)) / (
                (self.running_var + self.eps) ** 0.5
            ).broadcast_to(x.shape)
        return self.weight.broadcast_to(x.shape) * x_hat + self.bias.broadcast_to(x.shape)


class LayerNorm1d(Module):
    """Layer normalization for 1D (fully-connected) inputs.

    Normalizes across the feature dimension rather than the batch dimension.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        device: Any = None,
        dtype: str = "float32",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        mean = (x.sum(axes=(1,)) / self.dim).reshape((-1, 1)).broadcast_to(x.shape)
        diff = x - mean
        var = ((diff ** 2).sum(axes=(1,)) / self.dim).reshape((-1, 1)).broadcast_to(x.shape)
        x_hat = diff / (var + self.eps) ** 0.5
        return self.weight.broadcast_to(x.shape) * x_hat + self.bias.broadcast_to(x.shape)


class Dropout(Module):
    """Inverted dropout: zeros activations with probability p during training."""

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        if not self.training:
            return x
        mask = init.randb(*x.shape, p=1 - self.p, device=x.device, dtype=x.dtype)
        return x * mask / (1 - self.p)


class Residual(Module):
    """Residual (skip) connection: output = fn(x) + x"""

    def __init__(self, fn: Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        return self.fn(x) + x
