# Vendored verbatim from github.com/yinleung/Denoise-Ortho @ 7575682, nanogpt/src/optimizers/muon_flat.py (MIT License, see LICENSE.Denoise-Ortho).
"""MuonFlat (Polar-only): no momentum buffer, orthogonalize the raw gradient each step."""

import torch

from .muon import newton_schulz5


def muon_flat_update(grad, ns_steps):
    if grad.ndim == 4:
        grad_2d = grad.view(len(grad), -1)
    else:
        grad_2d = grad
    update = newton_schulz5(grad_2d, steps=ns_steps)
    update *= max(1, grad.size(-2) / grad.size(-1)) ** 0.5
    return update


class MuonFlat(torch.optim.Optimizer):
    """Polar-only pipeline: orthogonalize the per-step gradient, no momentum."""

    def __init__(self, params, lr=0.02, weight_decay=0.0, ns_steps=5):
        defaults = dict(lr=lr, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                update = muon_flat_update(p.grad, ns_steps=group["ns_steps"])
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update.reshape(p.shape), alpha=-group["lr"])

        return loss
