"""Weight initializers: Xavier and Kaiming."""
import math
from .init_basic import *
from typing import Any


def xavier_uniform(fan_in: int, fan_out: int, gain: float = 1.0, **kwargs: Any) -> "Tensor":
    """Xavier uniform initialization.

    Draws from Uniform(-a, a) where a = gain * sqrt(6 / (fan_in + fan_out)).
    """
    a = gain * math.sqrt(6 / (fan_in + fan_out))
    return rand(fan_in, fan_out, low=-a, high=a, **kwargs)


def xavier_normal(fan_in: int, fan_out: int, gain: float = 1.0, **kwargs: Any) -> "Tensor":
    """Xavier normal initialization.

    Draws from N(0, std^2) where std = gain * sqrt(2 / (fan_in + fan_out)).
    """
    std = gain * math.sqrt(2 / (fan_in + fan_out))
    return randn(fan_in, fan_out, mean=0, std=std, **kwargs)


def kaiming_uniform(fan_in: int, fan_out: int, nonlinearity: str = "relu", **kwargs: Any) -> "Tensor":
    """Kaiming uniform initialization for layers followed by ReLU.

    Draws from Uniform(-bound, bound) where bound = sqrt(2) * sqrt(3 / fan_in).
    """
    assert nonlinearity == "relu", "Only relu supported currently"
    gain = math.sqrt(2)
    bound = gain * math.sqrt(3 / fan_in)
    return rand(fan_in, fan_out, low=-bound, high=bound, **kwargs)


def kaiming_normal(fan_in: int, fan_out: int, nonlinearity: str = "relu", **kwargs: Any) -> "Tensor":
    """Kaiming normal initialization for layers followed by ReLU.

    Draws from N(0, std^2) where std = sqrt(2 / fan_in).
    """
    assert nonlinearity == "relu", "Only relu supported currently"
    std = math.sqrt(2 / fan_in)
    return randn(fan_in, fan_out, mean=0, std=std, **kwargs)
