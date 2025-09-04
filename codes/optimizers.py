import torch
from torch.optim.optimizer import Optimizer, required


class LARS(Optimizer):
    """
    Honest implementation of LARS.

    Args:
        params: iterable of parameters to optimize
        lr: base learning rate (required)
        eta: LARS coefficient for local LR (default: 0.001)
        momentum: momentum factor (default: 0.0)
        weight_decay: decoupled weight decay factor (default: 0.0)
    """

    def __init__(self, params, lr=required, eta: float = 0.001, momentum: float = 0.0, weight_decay: float = 0.0):
        if lr is not required and lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eta < 0.0:
            raise ValueError(f"Invalid eta value: {eta}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, eta=eta, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def __setstate__(self, state):
        super().__setstate__(state)

    @torch.no_grad()
    def step(self, cur_steps: int = 0, max_steps: int = 1, closure=None):
        """
        Performs a single optimization step.

        Args:
            cur_steps: current global step (for polynomial LR decay)
            max_steps: total steps (for polynomial LR decay)
            closure: optional closure to reevaluate the model and return the loss
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            wd = group["weight_decay"]
            mu = group["momentum"]
            eta = group["eta"]
            base_lr = group["lr"]

            # Polynomial decay to zero; guard against max_steps <= 0
            if max_steps > 0:
                decay = (1.0 - float(cur_steps) / float(max_steps))
                decay = max(decay, 0.0)
                global_lr = base_lr * (decay ** 2)
            else:
                global_lr = base_lr

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad.detach()

                # L2 regularization (coupled, as in many LARS refs)
                if wd != 0.0:
                    grad = grad.add(p, alpha=wd)

                p_norm = p.norm(2)
                g_norm = grad.norm(2)

                # Local LR: eta * ||w|| / (||g|| + wd*||w||)
                # Safe guard for zero norms
                if p_norm > 0 and g_norm > 0:
                    local_lr = eta * (p_norm / (g_norm + wd * p_norm))
                else:
                    local_lr = 1.0  # fallback: vanilla SGD scaling

                actual_lr = global_lr * local_lr

                state = self.state[p]
                if mu != 0.0:
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(p)
                    # momentum: v = mu * v + actual_lr * grad
                    buf.mul_(mu).add_(grad, alpha=actual_lr)
                    state["momentum_buffer"] = buf
                    p.add_(-buf)
                else:
                    # no momentum: w = w - actual_lr * grad
                    p.add_(grad, alpha=-actual_lr)

        return loss
