"""Logarithmic and softmax operators."""

from typing import Optional

from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp

from .ops_mathematic import *

import numpy as array_api


class LogSoftmax(TensorOp):
    """Numerically stable log-softmax along the last axis."""

    def compute(self, Z: NDArray) -> NDArray:
        max_Z = Z.max(axis=1, keepdims=True)
        shifted = Z - max_Z
        log_sum_exp = array_api.log(array_api.exp(shifted).sum(axis=1, keepdims=True))
        return shifted - log_sum_exp

    def gradient(self, out_grad: Tensor, node: Tensor):
        softmax = exp(node)
        sum_out_grad = out_grad.sum(axes=(1,)).reshape((-1, 1)).broadcast_to(out_grad.shape)
        return out_grad - softmax * sum_out_grad


def logsoftmax(a: Tensor) -> Tensor:
    return LogSoftmax()(a)


class LogSumExp(TensorOp):
    """Numerically stable log-sum-exp along given axes."""

    def __init__(self, axes: Optional[tuple] = None) -> None:
        self.axes = axes

    def compute(self, Z: NDArray) -> NDArray:
        max_Z = Z.max(axis=self.axes, keepdims=True)
        out = array_api.log(array_api.exp(Z - max_Z).sum(axis=self.axes)) + max_Z.squeeze(axis=self.axes)
        return out

    def gradient(self, out_grad: Tensor, node: Tensor):
        Z = node.inputs[0]
        shape = list(Z.shape)
        if self.axes is None:
            reduced_shape = [1] * len(shape)
        else:
            axes = (self.axes,) if isinstance(self.axes, int) else self.axes
            reduced_shape = [1 if i in axes else shape[i] for i in range(len(shape))]
        max_Z = Z.realize_cached_data().max(axis=self.axes, keepdims=True)
        max_Z_tensor = Tensor(max_Z, device=Z.device)
        shifted = Z - max_Z_tensor.broadcast_to(Z.shape)
        exp_Z = exp(shifted)
        softmax = exp_Z / exp_Z.sum(axes=self.axes).reshape(reduced_shape).broadcast_to(Z.shape)
        return out_grad.reshape(reduced_shape).broadcast_to(Z.shape) * softmax


def logsumexp(a: Tensor, axes: Optional[tuple] = None) -> Tensor:
    return LogSumExp(axes=axes)(a)
