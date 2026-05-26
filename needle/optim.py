"""Optimizers: SGD with momentum and Adam."""
import needle as ndl
import numpy as np


class Optimizer:
    def __init__(self, params: list):
        self.params = params

    def step(self):
        raise NotImplementedError()

    def reset_grad(self):
        for p in self.params:
            p.grad = None


class SGD(Optimizer):
    """Stochastic Gradient Descent with optional momentum and weight decay.

    Update rule (with momentum u, weight decay λ):
        u_t = β·u_{t-1} + (1-β)·(g_t + λ·w_t)
        w_t = w_{t-1} - lr·u_t
    """

    def __init__(
        self,
        params: list,
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.u = {}
        self.weight_decay = weight_decay

    def step(self):
        for p in self.params:
            grad = p.grad.detach() + self.weight_decay * p.detach()
            if id(p) not in self.u:
                self.u[id(p)] = ndl.init.zeros(*p.shape, device=p.device, dtype=p.dtype)
            self.u[id(p)] = self.momentum * self.u[id(p)] + (1 - self.momentum) * grad
            p.data = p.detach() - self.lr * self.u[id(p)]

    def clip_grad_norm(self, max_norm: float = 0.25):
        """Clip gradient norm of all parameters."""
        total_norm = np.sqrt(
            sum(
                np.sum(p.grad.detach().numpy() ** 2)
                for p in self.params
                if p.grad is not None
            )
        )
        if total_norm > max_norm:
            scale = max_norm / (total_norm + 1e-6)
            for p in self.params:
                if p.grad is not None:
                    p.grad = p.grad.detach() * scale


class Adam(Optimizer):
    """Adam optimizer with bias correction and optional weight decay.

    Update rule:
        m_t = β1·m_{t-1} + (1-β1)·(g_t + λ·w_t)
        v_t = β2·v_{t-1} + (1-β2)·(g_t + λ·w_t)²
        m̂_t = m_t / (1 - β1^t)
        v̂_t = v_t / (1 - β2^t)
        w_t = w_{t-1} - lr · m̂_t / (sqrt(v̂_t) + ε)
    """

    def __init__(
        self,
        params: list,
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        super().__init__(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = {}
        self.v = {}

    def step(self):
        self.t += 1
        for p in self.params:
            grad = p.grad.detach() + self.weight_decay * p.detach()
            if id(p) not in self.m:
                self.m[id(p)] = ndl.init.zeros(*p.shape, device=p.device, dtype=p.dtype)
                self.v[id(p)] = ndl.init.zeros(*p.shape, device=p.device, dtype=p.dtype)
            self.m[id(p)] = self.beta1 * self.m[id(p)] + (1 - self.beta1) * grad
            self.v[id(p)] = self.beta2 * self.v[id(p)] + (1 - self.beta2) * grad ** 2
            m_hat = self.m[id(p)] / (1 - self.beta1 ** self.t)
            v_hat = self.v[id(p)] / (1 - self.beta2 ** self.t)
            p.data = p.detach() - self.lr * m_hat / (v_hat ** 0.5 + self.eps)
