"""Layer-level timing profiler for Needle models."""
import time
import numpy as np
from typing import Optional


class LayerTimer:
    """Timing record for a single module."""

    def __init__(self, name: str):
        self.name = name
        self.forward_ms: list = []

    def avg_forward_ms(self) -> float:
        return float(np.mean(self.forward_ms)) if self.forward_ms else 0.0

    def num_calls(self) -> int:
        return len(self.forward_ms)


class Profiler:
    """Wraps a Needle Module to time each sub-module's forward pass.

    Usage::

        from needle.utils.profiler import Profiler
        import needle.nn as nn

        model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
        profiler = Profiler(model)

        for batch in dataloader:
            profiler.run_forward(batch[0].reshape((batch[0].shape[0], -1)))

        print(profiler.summary())
    """

    def __init__(self, model):
        self.model = model
        self.timers: dict = {}
        self._wrap_children(model, prefix="model")

    def _wrap_children(self, module, prefix: str):
        from needle.nn.modules import Module
        for attr_name, val in module.__dict__.items():
            if isinstance(val, Module):
                full_name = f"{prefix}.{attr_name}"
                self._wrap_one(val, full_name)
                self._wrap_children(val, full_name)
            elif isinstance(val, (list, tuple)):
                for i, item in enumerate(val):
                    if isinstance(item, Module):
                        full_name = f"{prefix}.{attr_name}[{i}]"
                        self._wrap_one(item, full_name)
                        self._wrap_children(item, full_name)

    def _wrap_one(self, module, name: str):
        timer = LayerTimer(name)
        self.timers[name] = timer
        orig_forward = module.forward

        def timed_forward(*args, **kwargs):
            t0 = time.perf_counter()
            result = orig_forward(*args, **kwargs)
            timer.forward_ms.append((time.perf_counter() - t0) * 1000.0)
            return result

        module.forward = timed_forward

    def run_forward(self, x):
        """Run a forward pass through the wrapped model and record timings."""
        return self.model(x)

    def reset(self):
        """Clear all recorded timings."""
        for t in self.timers.values():
            t.forward_ms.clear()

    def summary(self) -> str:
        """Return a formatted table of per-layer average forward times."""
        lines = [f"{'Layer':<35} {'Avg fwd (ms)':>14} {'Calls':>8}"]
        lines.append("-" * 60)
        for name, t in self.timers.items():
            if t.num_calls() > 0:
                lines.append(f"{name:<35} {t.avg_forward_ms():>14.3f} {t.num_calls():>8}")
        return "\n".join(lines)
