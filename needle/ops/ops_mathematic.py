"""Operator implementations for mathematical operations."""

from numbers import Number
from typing import Optional, List, Tuple, Union

from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp
import numpy

import numpy as array_api


class EWiseAdd(TensorOp):
    """Element-wise addition: a + b"""

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        return a + b

    def gradient(self, out_grad: Tensor, node: Tensor) -> tuple:
        return out_grad, out_grad


def add(a, b):
    return EWiseAdd()(a, b)


class AddScalar(TensorOp):
    """Addition of a tensor with a scalar: a + scalar"""

    def __init__(self, scalar: float):
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        return a + self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        return out_grad


def add_scalar(a, scalar):
    return AddScalar(scalar)(a)


class EWiseMul(TensorOp):
    """Element-wise multiplication: a * b"""

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        return a * b

    def gradient(self, out_grad: Tensor, node: Tensor) -> tuple:
        lhs, rhs = node.inputs
        return out_grad * rhs, out_grad * lhs


def multiply(a, b):
    return EWiseMul()(a, b)


class MulScalar(TensorOp):
    """Multiply a tensor by a scalar: a * scalar"""

    def __init__(self, scalar: float):
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        return a * self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor) -> tuple:
        return (out_grad * self.scalar,)


def mul_scalar(a, scalar):
    return MulScalar(scalar)(a)


class EWisePow(TensorOp):
    """Element-wise power: a ** b"""

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        return array_api.power(a, b)

    def gradient(self, out_grad: Tensor, node: Tensor) -> tuple:
        a, b = node.inputs
        grad_a = out_grad * b * (a ** (b - 1))
        grad_b = out_grad * (a ** b) * log(a)
        return grad_a, grad_b


def power(a, b):
    return EWisePow()(a, b)


class PowerScalar(TensorOp):
    """Raise a tensor to a scalar power: a ** scalar"""

    def __init__(self, scalar: int):
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        return array_api.power(a, self.scalar)

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        a = node.inputs[0]
        return out_grad * self.scalar * array_api.power(a, self.scalar - 1)


def power_scalar(a, scalar):
    return PowerScalar(scalar)(a)


class EWiseDiv(TensorOp):
    """Element-wise division: a / b"""

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        return array_api.divide(a, b)

    def gradient(self, out_grad: Tensor, node: Tensor) -> tuple:
        a, b = node.inputs
        return out_grad / b, -out_grad * a / (b ** 2)


def divide(a, b):
    return EWiseDiv()(a, b)


class DivScalar(TensorOp):
    """Divide a tensor by a scalar: a / scalar"""

    def __init__(self, scalar: float):
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        return array_api.divide(a, self.scalar)

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        return out_grad / self.scalar


def divide_scalar(a, scalar):
    return DivScalar(scalar)(a)


class Transpose(TensorOp):
    """Swap two axes of a tensor (defaults to last two axes).

    Args:
        axes: (axis1, axis2) pair to swap. If None, swaps last two dims.
    """

    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a: NDArray) -> NDArray:
        axes = self.axes if self.axes is not None else (a.ndim - 2, a.ndim - 1)
        return array_api.swapaxes(a, axes[0], axes[1])

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        return transpose(out_grad, self.axes)


def transpose(a, axes=None):
    return Transpose(axes)(a)


class Reshape(TensorOp):
    """Reshape a tensor to a new shape (C-order)."""

    def __init__(self, shape: tuple):
        self.shape = shape

    def compute(self, a: NDArray) -> NDArray:
        return array_api.reshape(a, self.shape)

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        return reshape(out_grad, node.inputs[0].shape)


def reshape(a, shape):
    return Reshape(shape)(a)


class BroadcastTo(TensorOp):
    """Broadcast a tensor to a larger shape."""

    def __init__(self, shape: tuple):
        self.shape = shape

    def compute(self, a: NDArray) -> NDArray:
        return array_api.broadcast_to(a, self.shape)

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        input_shape = node.inputs[0].shape
        output_shape = self.shape

        axes = []
        for i in range(1, len(output_shape) + 1):
            if i > len(input_shape) or input_shape[-i] == 1:
                axes.append(len(output_shape) - i)

        return summation(out_grad, tuple(axes)).reshape(input_shape)


def broadcast_to(a, shape):
    return BroadcastTo(shape)(a)


class Summation(TensorOp):
    """Sum of array elements along given axes."""

    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a: NDArray) -> NDArray:
        return array_api.sum(a, axis=self.axes)

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        input_shape = node.inputs[0].shape
        if self.axes is None:
            axes = range(len(input_shape))
        elif isinstance(self.axes, int):
            axes = (self.axes,)
        else:
            axes = self.axes

        new_shape = list(input_shape)
        for ax in axes:
            new_shape[ax] = 1

        return out_grad.reshape(tuple(new_shape)).broadcast_to(input_shape)


def summation(a, axes=None):
    return Summation(axes)(a)


class MatMul(TensorOp):
    """Matrix multiplication with broadcast support: a @ b"""

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        return array_api.matmul(a, b)

    def gradient(self, out_grad: Tensor, node: Tensor) -> tuple:
        lhs, rhs = node.inputs

        grad_lhs = matmul(out_grad, transpose(rhs))
        grad_rhs = matmul(transpose(lhs), out_grad)

        if grad_lhs.shape != lhs.shape:
            axes_to_sum = tuple(range(len(grad_lhs.shape) - len(lhs.shape)))
            grad_lhs = grad_lhs.sum(axes_to_sum).reshape(lhs.shape)
        if grad_rhs.shape != rhs.shape:
            axes_to_sum = tuple(range(len(grad_rhs.shape) - len(rhs.shape)))
            grad_rhs = grad_rhs.sum(axes_to_sum).reshape(rhs.shape)

        return grad_lhs, grad_rhs


def matmul(a, b):
    return MatMul()(a, b)


class Negate(TensorOp):
    """Element-wise negation: -a"""

    def compute(self, a: NDArray) -> NDArray:
        return array_api.negative(a)

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        return -out_grad


def negate(a):
    return Negate()(a)


class Log(TensorOp):
    """Element-wise natural logarithm."""

    def compute(self, a: NDArray) -> NDArray:
        return array_api.log(a)

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        a = node.inputs[0]
        return out_grad / a


def log(a):
    return Log()(a)


class Exp(TensorOp):
    """Element-wise exponential: e^x"""

    def compute(self, a: NDArray) -> NDArray:
        return array_api.exp(a)

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        return out_grad * node


def exp(a):
    return Exp()(a)


class ReLU(TensorOp):
    """Rectified linear unit: max(0, x)"""

    def compute(self, a: NDArray) -> NDArray:
        return array_api.maximum(0, a)

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        input_data = node.inputs[0].realize_cached_data()
        mask = Tensor(input_data > 0)
        return out_grad * mask


def relu(a):
    return ReLU()(a)
