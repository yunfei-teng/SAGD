import time
import warnings
from typing import List

import torch
import torch.multiprocessing as mp
import torchvision.datasets as dsets

from server import LocalServer, GlobalServer
from options import Options
from trainer_dist import Trainer


# --------------------------- Distributed entrypoint --------------------------- #

def dist_run(cur_worker: int,
             args,
             shared_tensor: torch.Tensor,
             shared_lock: mp.Lock,
             shared_queue_r: mp.Queue,
             shared_queue_a: List[mp.Queue],
             role: str) -> None:
    """
    Launch a role-specific distributed object and run it.

    role: 'global_server' | 'local_server' | 'each_worker'
    """
    if role == "global_server":
        dist_obj = GlobalServer(args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a)
    elif role == "local_server":
        dist_obj = LocalServer(args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a)
    elif role == "each_worker":
        dist_obj = Trainer(args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a)
    else:
        raise ValueError(f"Undefined distributed role: {role!r}")
    dist_obj.run()


# ------------------------------------ Main ----------------------------------- #

if __name__ == "__main__":
    # Parse CLI and calm deprecation noise
    args = Options().parse()
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    # Use 'spawn' (recommended by PyTorch for CUDA & safety across platforms)
    try:
        mp.set_start_method("spawn", force=False)
    except RuntimeError:
        # already set by a parent process; that's fine
        pass

    # Normalize common dataset ids so the launcher is forgiving
    ds_key = args.dataset.replace("-", "").replace("_", "").replace(" ", "").lower()
    if ds_key in {"svhn"}:
        # Ensure SVHN is present
        dsets.SVHN(root=args.datadir, split="train", download=True)
        dsets.SVHN(root=args.datadir, split="test", download=True)
    elif ds_key in {"cifar10", "cifar"}:
        dsets.CIFAR10(root=args.datadir, train=True, download=True)
        dsets.CIFAR10(root=args.datadir, train=False, download=True)
        args.dataset = "cifar10"
    elif ds_key == "cifar100":
        dsets.CIFAR100(root=args.datadir, train=True, download=True)
        dsets.CIFAR100(root=args.datadir, train=False, download=True)
        args.dataset = "cifar100"
    elif ds_key in {"imagenet", "imagenet1k", "imagenet1000"}:
        # For ImageNet we just trust the directory structure exists:
        #   <datadir>/imagenet/train, <datadir>/imagenet/val
        # (No download via torchvision for ImageNet.)
        args.dataset = "imagenet"
    else:
        # Fallback: try to instantiate by name via torchvision
        try:
            cls = dsets.__dict__[args.dataset]
        except KeyError as e:
            raise ValueError(f"Unsupported dataset: {args.dataset!r}") from e
        cls(root=args.datadir, train=True, download=True)
        cls(root=args.datadir, train=False, download=True)

    # Group/rank sanity
    assert args.cur_group < args.num_groups, "cur_group index exceeds num_groups"
    args.world_size = args.num_groups * args.num_gpus

    # Build TCP endpoints (legal port range: 1024–65535)
    # Use separate ports for meta (msr) and worker (wrk) groups
    args.dist_url_msr = f"tcp://{args.dist_ip}:{args.dist_port}0"
    args.dist_url_wrk = f"tcp://{args.dist_ip}:{args.dist_port}5"

    # Multiprocessing context & shared resources
    mp_ctx = mp.get_context("spawn")

    # Shared lock (intra-node)
    shared_lock = mp_ctx.Lock()

    # Shared tensor (intra-node)
    # Layout:
    #   [0]: wall-clock (or misc)
    #   [1]: #iterations for current devbox
    #   Then 4 slots per-GPU for metrics: train_loss, train_err, test_loss, test_err
    shared_tensor = torch.zeros(2 + 4 * args.num_gpus)
    shared_tensor.share_memory_()

    # Queues (inter-node style flow)
    #   shared_queue_r: workers -> local server (requests)
    #   shared_queue_a: local server -> each worker (answers)
    shared_queue_r = mp_ctx.Queue()
    shared_queue_a = [mp_ctx.Queue() for _ in range(args.num_gpus)]

    # Seed processes deterministically (optional)
    torch.manual_seed(args.world_size)

    # Spawn processes
    main_program_start = time.time()
    process_contexts: List[mp.spawn] = []

    # Global server (only group 0)
    if args.cur_group == 0:
        process_contexts.append(
            mp.spawn(
                fn=dist_run,
                args=(args, shared_tensor, shared_lock, shared_queue_r, shared_queue_a, "global_server"),
                nprocs=1,
                join=False,
            )
        )

    # Local server (one per group)
    process_contexts.append(
        mp.spawn(
            fn=dist_run,
            args=(args, shared_tensor, shared_lock, shared_queue_r, shared_queue_a, "local_server"),
            nprocs=1,
            join=False,
        )
    )

    # Workers (n = GPUs per group)
    process_contexts.append(
        mp.spawn(
            fn=dist_run,
            args=(args, shared_tensor, shared_lock, shared_queue_r, shared_queue_a, "each_worker"),
            nprocs=args.num_gpus,
            join=False,
        )
    )

    # Join all ProcessContext objects (blocking)
    for ctx in process_contexts:
        # torch.multiprocessing.spawn.ProcessContext.join() has no timeout; it raises on child error
        ctx.join()

    # Report total runtime
    elapsed = time.time() - main_program_start
    print(f"\nThe PROGRAM: [{elapsed:.3f} seconds]")
