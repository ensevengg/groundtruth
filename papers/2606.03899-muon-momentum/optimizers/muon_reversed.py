# Vendored verbatim from github.com/yinleung/Denoise-Ortho @ 7575682, nanogpt/src/optimizers/muon_reversed.py (MIT License, see LICENSE.Denoise-Ortho).
"""MuonReversed (Post-polar): orthogonalize each step's gradient first, then EMA."""

import torch

from .muon import newton_schulz5


def muon_reversed_update(grad, momentum, beta, ns_steps, nesterov):
    if grad.ndim == 4:
        grad_2d = grad.view(len(grad), -1)
    else:
        grad_2d = grad
    ortho_grad = newton_schulz5(grad_2d, steps=ns_steps).to(grad.dtype)
    ortho_grad = ortho_grad.reshape(grad.shape)
    ortho_grad *= max(1, grad.size(-2) / grad.size(-1)) ** 0.5

    momentum.lerp_(ortho_grad, 1 - beta)
    if nesterov:
        update = torch.lerp(ortho_grad, momentum, beta)
    else:
        update = momentum
    return update


class MuonReversed(torch.optim.Optimizer):
    """Post-polar pipeline: orthogonalize then accumulate momentum.

    The momentum buffer accumulates orthogonalized gradients but is not
    itself re-orthogonalized, so the update direction is generally not on
    the Stiefel manifold.
    """

    def __init__(self, params, lr=0.02, weight_decay=0.0, momentum=0.95, ns_steps=5, nesterov=True):
        defaults = dict(
            lr=lr, weight_decay=weight_decay, momentum=momentum,
            ns_steps=ns_steps, nesterov=nesterov,
        )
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
                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(p)
                update = muon_reversed_update(
                    p.grad, state["momentum_buffer"],
                    beta=group["momentum"], ns_steps=group["ns_steps"], nesterov=group["nesterov"],
                )
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update.reshape(p.shape), alpha=-group["lr"])

        return loss
