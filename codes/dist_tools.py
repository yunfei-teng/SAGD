import torch
import torch.distributed as dist
import torch.utils.data as udata
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from typing import Optional


# ------------------------------ Dist Utilities ------------------------------ #

def _dist_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()

def _safe_rank(default: int = 0) -> int:
    return dist.get_rank() if _dist_is_initialized() else default

def set_global_rank(args, cur_worker: int) -> int:
    """
    Return global rank based on the current group's index and local worker index.
    """
    # assuming num_gpus is per-group world size
    return int(cur_worker) + int(args.cur_group) * int(args.num_gpus)

def dist_print(args, text2print: str) -> None:
    """
    Print only from the first rank in each group (rank % num_gpus == 0).
    """
    rank = _safe_rank()
    if args.num_gpus == 0 or rank % args.num_gpus == 0:
        print(text2print)

def dist_dumb_barrier(args, device: Optional[torch.device] = None) -> None:
    """
    Lightweight barrier using all_reduce on a single scalar.
    Replaces deprecated all_reduce_multigpu.
    """
    if not _dist_is_initialized():
        return
    world = dist.get_world_size()
    t = torch.ones((), dtype=torch.float32, device=device or torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    assert int(t.item()) == world, "NCCL/Process group was not initialized properly"


# ------------------------------ Vectorization ------------------------------- #

def _vectorize_params(model: nn.Module, grads: bool, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Flatten parameters (or their .grad) into a 1-D tensor.
    """
    if grads:
        grads_list = []
        for p in model.parameters():
            if p.grad is None:
                raise RuntimeError("Parameter has no .grad; call backward() first.")
            grads_list.append(p.grad.detach())
        flat = torch.cat([g.reshape(-1) for g in grads_list]) if grads_list else torch.empty(0)
    else:
        flat = parameters_to_vector([p.detach() for p in model.parameters()])
    return flat.to(device) if device is not None else flat

def _vectorize_buffers(model: nn.Module, device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
    """
    Flatten buffers (non-grad) into a 1-D tensor. Returns None if no buffers.
    """
    bufs = [b.detach() for b in model.buffers()]
    if not bufs:
        return None
    flat = torch.cat([b.reshape(-1) for b in bufs])
    return flat.to(device) if device is not None else flat


# ---------------------------- Public Ravel Helpers -------------------------- #
# (kept names for drop-in use; behavior made safer/consistent)

def ravel_model_params(model: nn.Module, is_grad: bool, device: Optional[torch.device] = None) -> torch.Tensor:
    """Flatten model parameters or parameter grads into a 1-D tensor."""
    return _vectorize_params(model, grads=is_grad, device=device)

def ravel_model_buffers(model: nn.Module, is_grad: bool, device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
    """
    Flatten model buffers into a 1-D tensor.
    NOTE: buffers do not carry .grad; if is_grad=True, this raises.
    """
    if is_grad:
        raise ValueError("Buffers do not have gradients.")
    return _vectorize_buffers(model, device=device)


# ------------------------------ Copy / Mix Ops ------------------------------ #

@torch.no_grad()
def mix_model_params(model: nn.Module, flat_tensor: torch.Tensor, tensor_weight: float = 1.0) -> None:
    """
    In-place: p := tensor_weight * p + (1 - tensor_weight) * flat_tensor
    """
    assert 0.0 <= tensor_weight <= 1.0, "tensor_weight must be in [0,1]"
    # Read current params as a vector, then mix and write back.
    cur = parameters_to_vector([p.data for p in model.parameters()])
    mixed = tensor_weight * cur + (1.0 - tensor_weight) * flat_tensor.to(cur)
    vector_to_parameters(mixed, list(model.parameters()))

@torch.no_grad()
def copy_model_params(flat_tensor: torch.Tensor, model: nn.Module) -> None:
    """Copy flat params into the model parameters."""
    vector_to_parameters(flat_tensor.to(next(model.parameters()).device), list(model.parameters()))

@torch.no_grad()
def copy_model_grads(flat_tensor: torch.Tensor, model: nn.Module) -> None:
    """Copy a flat gradient vector back into parameter .grad tensors."""
    idx = 0
    for p in model.parameters():
        if p.grad is None:
            raise RuntimeError("Parameter has no .grad; call backward() first.")
        n = p.numel()
        p.grad.copy_(flat_tensor[idx:idx + n].view_as(p))
        idx += n

@torch.no_grad()
def copy_model_buffers(flat_tensor: torch.Tensor, model: nn.Module) -> None:
    """Copy a flat buffer vector back into buffers."""
    idx = 0
    for b in model.buffers():
        n = b.numel()
        b.copy_(flat_tensor[idx:idx + n].view_as(b))
        idx += n

@torch.no_grad()
def add_model_grads(flat_tensor: torch.Tensor, model: nn.Module) -> None:
    """Accumulate grads from model into flat_tensor (flat_tensor += grad)."""
    idx = 0
    for p in model.parameters():
        if p.grad is None:
            raise RuntimeError("Parameter has no .grad; call backward() first.")
        n = p.grad.numel()
        flat_tensor[idx:idx + n].add_(p.grad.view(-1))
        idx += n

@torch.no_grad()
def change_model_grads(p: torch.Tensor, flat_tensor: torch.Tensor, model: nn.Module) -> None:
    """
    Modify grads: grad += p ⊙ (param - flat_tensor)
    """
    idx = 0
    for param in model.parameters():
        if param.grad is None:
            raise RuntimeError("Parameter has no .grad; call backward() first.")
        n = param.numel()
        diff = param.data - flat_tensor[idx:idx + n].view_as(param)
        param.grad.add_(p[idx:idx + n].view_as(param) * diff)
        idx += n

@torch.no_grad()
def update_model_grads(scale: float, flat_tensor: torch.Tensor, model: nn.Module) -> None:
    """
    Modify grads: grad += scale * (param - flat_tensor)
    (renamed first arg to 'scale' to clarify it's a scalar, not a tensor)
    """
    idx = 0
    for param in model.parameters():
        if param.grad is None:
            raise RuntimeError("Parameter has no .grad; call backward() first.")
        n = param.numel()
        diff = param.data - flat_tensor[idx:idx + n].view_as(param)
        param.grad.add_(diff, alpha=scale)
        idx += n

@torch.no_grad()
def decoupled_weight_decay(model: nn.Module, weight_decay: float) -> None:
    """Apply multiplicative (decoupled) weight decay in-place: p *= (1 - wd)."""
    for p in model.parameters():
        p.mul_(1.0 - weight_decay)

@torch.no_grad()
def pull_model_params(model: nn.Module, flat_tensor: torch.Tensor, pulling_strength: float) -> None:
    """
    Grad update: grad += pulling_strength * (param - flat_tensor)
    """
    idx = 0
    for p in model.parameters():
        if p.grad is None:
            raise RuntimeError("Parameter has no .grad; call backward() first.")
        n = p.numel()
        diff = p.data - flat_tensor[idx:idx + n].view_as(p)
        p.grad.add_(diff, alpha=pulling_strength)
        idx += n


# -------------------------- Unravel (apply vector) -------------------------- #

@torch.no_grad()
def unravel_model_params(model: nn.Module, flat_tensor: torch.Tensor, is_grad: bool, operation: str, model_weight: float = 1.0) -> None:
    """
    Assign/apply flat tensor to model's parameters or parameter grads.

    operation: 'add' | 'mix' | 'copy'
    - add: target += flat
    - mix: target = model_weight * target + (1 - model_weight) * flat
    - copy: target = flat
    """
    assert 0.0 <= model_weight <= 1.0, "model_weight must be in [0,1]"
    idx = 0
    if is_grad:
        for p in model.parameters():
            if p.grad is None:
                raise RuntimeError("Parameter has no .grad; call backward() first.")
            n = p.grad.numel()
            view = flat_tensor[idx:idx + n].view_as(p.grad)
            if operation == "add":
                p.grad.add_(view)
            elif operation == "mix":
                p.grad.mul_(model_weight).add_(view, alpha=(1.0 - model_weight))
            elif operation == "copy":
                p.grad.copy_(view)
            else:
                raise ValueError("Unknown operation")
            idx += n
    else:
        for p in model.parameters():
            n = p.numel()
            view = flat_tensor[idx:idx + n].view_as(p)
            if operation == "add":
                p.add_(view)
            elif operation == "mix":
                p.mul_(model_weight).add_(view, alpha=(1.0 - model_weight))
            elif operation == "copy":
                p.copy_(view)
            else:
                raise ValueError("Unknown operation")
            idx += n

@torch.no_grad()
def unravel_model_buffers(model: nn.Module, flat_tensor: torch.Tensor, is_grad: bool, operation: str, model_weight: float = 1.0) -> None:
    """
    Assign/apply flat tensor to model's buffers (non-grad).
    is_grad must be False; buffers do not have gradients.
    """
    if is_grad:
        raise ValueError("Buffers do not have gradients.")
    assert 0.0 <= model_weight <= 1.0, "model_weight must be in [0,1]"
    idx = 0
    for b in model.buffers():
        n = b.numel()
        view = flat_tensor[idx:idx + n].view_as(b)
        if operation == "add":
            b.add_(view)
        elif operation == "mix":
            b.mul_(model_weight).add_(view, alpha=(1.0 - model_weight))
        elif operation == "copy":
            b.copy_(view)
        else:
            raise ValueError("Unknown operation")
        idx += n


# ------------------------------ Reweight / Scale ---------------------------- #

@torch.no_grad()
def reweight_model_params(model: nn.Module, flat_tensor: torch.Tensor, model_weight: torch.Tensor) -> None:
    """
    Per-parameter-element interpolation:
      p[:] = model_weight[:] * p[:] + (1 - model_weight[:]) * flat_tensor[:]
    model_weight must be a flat tensor aligned with parameters_to_vector order.
    """
    cur = parameters_to_vector([p.data for p in model.parameters()])
    if model_weight.numel() != cur.numel() or flat_tensor.numel() != cur.numel():
        raise ValueError("model_weight and flat_tensor must have same numel as parameters")
    updated = model_weight.to(cur) * cur + (1.0 - model_weight.to(cur)) * flat_tensor.to(cur)
    vector_to_parameters(updated, list(model.parameters()))

@torch.no_grad()
def rescale_model_params(model: nn.Module, flat_tensor: torch.Tensor, model_weight: torch.Tensor) -> None:
    """
    Per-parameter-element rescale toward flat_tensor:
      p := flat + (p - flat) / model_weight
    """
    cur = parameters_to_vector([p.data for p in model.parameters()])
    if model_weight.numel() != cur.numel() or flat_tensor.numel() != cur.numel():
        raise ValueError("model_weight and flat_tensor must have same numel as parameters")
    updated = flat_tensor.to(cur) + (cur - flat_tensor.to(cur)) / model_weight.to(cur)
    vector_to_parameters(updated, list(model.parameters()))


# ---------------------------- Distributed Loader ---------------------------- #

def to_dist_train_loader(args, train_loader: udata.DataLoader) -> udata.DataLoader:
    """
    Wrap an existing train loader's dataset with a DistributedSampler.
    """
    sampler = udata.distributed.DistributedSampler(
        train_loader.dataset,
        num_replicas=getattr(args, "world_size", None),
        rank=_safe_rank(),
        shuffle=True,
        drop_last=train_loader.drop_last,
    )
    # persistent_workers must be False if num_workers == 0
    pw = bool(train_loader.persistent_workers and train_loader.num_workers > 0)
    return udata.DataLoader(
        dataset=train_loader.dataset,
        batch_size=train_loader.batch_size,
        num_workers=train_loader.num_workers,
        pin_memory=train_loader.pin_memory,
        persistent_workers=pw,
        drop_last=train_loader.drop_last,
        sampler=sampler,
    )
