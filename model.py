from functools import lru_cache
from pathlib import Path
import math

import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load

    src = Path(__file__).resolve().parent / "csrc"
    return load("painting_renderer", [str(src / "bindings.cpp"), str(src / "renderer.cu")],
                extra_cflags=["-O3", "-std=c++17"],
                extra_cuda_cflags=["-O3", "-std=c++17", "-lineinfo"])


def reference(xy, frequencies, params):
    x, y = (xy[:, i:i + 1] * frequencies for i in range(2))
    values = torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=1)
    for i in range(0, 8, 2):
        values = F.linear(values, params[i], params[i + 1])
        if i < 6:
            values = values.relu()
    return values


class Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xy, frequencies, *params):
        ctx.save_for_backward(xy, frequencies, *params)
        return extension().render(xy, params, True)

    @staticmethod
    def backward(ctx, grad_rgb):
        # The kernel keeps no hidden layers. Rebuild them when training needs gradients.
        xy, frequencies, *params = ctx.saved_tensors
        with torch.enable_grad():
            inputs = [t.detach().requires_grad_(t.requires_grad) for t in [xy, *params]]
            rgb = reference(inputs[0], frequencies, inputs[1:])
            active = [t for t in inputs if t.requires_grad]
            found = iter(torch.autograd.grad(rgb, active, grad_rgb))
            grads = [next(found) if t.requires_grad else None for t in inputs]
        return grads[0], None, *grads[1:]


class Renderer(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (64, 128, 128, 128, 3)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths, widths[1:]))
        self.register_buffer("frequencies", torch.arange(1, 17, dtype=torch.float32) * math.tau,
                             persistent=False)

    def forward(self, xy, backend="torch"):
        params = tuple(self.layers.parameters())
        if backend == "torch":
            return reference(xy, self.frequencies, params)
        if backend == "fused":
            return Fused.apply(xy, self.frequencies, *params)
        raise ValueError(f"Unknown backend: {backend}")
