import os
from typing import Iterable, List, Sequence, Tuple

import torch
import torch.multiprocessing as mp
import torch.utils.data as udata
import torchvision.datasets as dsets
import torchvision.models as tv_models
import torchvision.transforms as T

from models import (
    cnn5,
    easgd7l,
    vgg16,
    resnet18,
    resnet20,
    resnet34,
    wrn16x10,
    wrn28x10,
    wrn40x10,
)


# ----------------------------- Multiprocessing ----------------------------- #

class DistSpawnProcess:
    """
    Thin wrapper around torch.multiprocessing.spawn with sane defaults.

    Usage:
        dsp = DistSpawnProcess(daemon=False, join=True)
        dsp.add_spawn_process(train_fn, args=(arg1, arg2), nprocs=4)
        dsp.spawn()  # blocks if join=True
    """

    def __init__(self, daemon: bool = False, join: bool = True):
        self._jobs: List[Tuple] = []
        self.daemon = daemon
        self.join = join
        # On some setups it's safer to explicitly use 'spawn'
        mp.set_start_method("spawn", force=True)

    def add_spawn_process(self, fn, args: Sequence = (), nprocs: int = 1):
        self._jobs.append((fn, tuple(args), int(nprocs)))

    def spawn(self):
        """
        Spawn all queued jobs. Each job spawns its own nprocs group.
        """
        for fn, args, nprocs in self._jobs:
            # torch.multiprocessing.spawn returns a ProcessContext;
            # no need to import internal types.
            ctx = mp.spawn(fn, args=args, nprocs=nprocs, join=self.join, daemon=self.daemon)
            if self.join:
                # If join=True, mp.spawn already waited and raised on errors.
                continue
            else:
                # If join=False, provide the context back to caller if needed.
                return ctx


# ------------------------------ Model Factory ------------------------------ #

def _infer_num_classes(dataset: str) -> int:
    ds = dataset.lower()
    if ds == "cifar100":
        return 100
    if ds == "imagenet":
        return 1000
    # svhn / cifar10 / default
    return 10


def get_model(args):
    """
    Return a pre-defined model matching args.model.
    Respects dataset's class count (e.g., ImageNet=1000, CIFAR10/SVHN=10, CIFAR100=100).
    """
    num_classes = _infer_num_classes(getattr(args, "dataset", "cifar10"))

    name = getattr(args, "model", "").lower()
    if name == "cnn7":
        return easgd7l(num_classes)
    if name == "cnn5":
        return cnn5(num_classes)
    if name == "resnet20":
        return resnet20(num_classes)
    if name == "resnet34":
        return resnet34(num_classes)
    if name == "vgg16":
        return vgg16(num_classes)
    if name == "wrn16x10":
        return wrn16x10(num_classes)
    if name == "wrn28x10":
        return wrn28x10(num_classes)
    if name == "wrn40x10":
        return wrn40x10(num_classes)
    if name == "resnet18":
        return resnet18(num_classes)
    if name == "resnet50":
        # torchvision supports overriding num_classes directly
        return tv_models.resnet50(weights=None, num_classes=num_classes)

    raise ValueError(f"Unknown model name: {args.model!r}")


# ------------------------------ Data Loaders ------------------------------- #

def _svhn_transforms() -> Tuple[T.Compose, T.Compose]:
    # SVHN is 32x32. These are reasonable defaults for small images.
    mean = (0.4377, 0.4438, 0.4728)
    std = (0.1980, 0.2010, 0.1970)
    normalize = T.Normalize(mean=mean, std=std)

    train_tf = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            normalize,
        ]
    )
    test_tf = T.Compose(
        [
            T.ToTensor(),
            normalize,
        ]
    )
    return train_tf, test_tf


def _cifar_transforms() -> Tuple[T.Compose, T.Compose]:
    # CIFAR* is 32x32.
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)
    normalize = T.Normalize(mean=mean, std=std)

    train_tf = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            normalize,
        ]
    )
    test_tf = T.Compose(
        [
            T.ToTensor(),
            normalize,
        ]
    )
    return train_tf, test_tf


def _imagenet_transforms() -> Tuple[T.Compose, T.Compose]:
    normalize = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    train_tf = T.Compose(
        [
            T.RandomResizedCrop(224),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            normalize,
        ]
    )
    test_tf = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            normalize,
        ]
    )
    return train_tf, test_tf


def get_data_loader(args):
    """
    Return train/test datasets and loaders based on args.dataset.
    Supports: 'svhn', 'cifar10', 'cifar100', 'imagenet' (case-insensitive).

    Expects args to define:
      - dataset (str)
      - datadir (str)
      - batch_size (int)
      - test_batch_size (int)
    """
    dataset_key = getattr(args, "dataset", "cifar10").lower()
    datadir = getattr(args, "datadir", "./dataset")

    num_workers = 4
    pin_memory = True
    persistent_workers = num_workers > 0

    if dataset_key == "svhn":
        tr_tf, te_tf = _svhn_transforms()
        train_dataset = dsets.SVHN(root=datadir, split="train", transform=tr_tf, download=False)
        test_dataset = dsets.SVHN(root=datadir, split="test", transform=te_tf, download=False)

    elif dataset_key in {"cifar10", "cifar100"}:
        tr_tf, te_tf = _cifar_transforms()
        ds_cls = dsets.CIFAR10 if dataset_key == "cifar10" else dsets.CIFAR100
        train_dataset = ds_cls(root=datadir, train=True, transform=tr_tf, download=False)
        test_dataset = ds_cls(root=datadir, train=False, transform=te_tf, download=False)

    elif dataset_key == "imagenet":
        traindir = os.path.join(datadir, "imagenet", "train")
        valdir = os.path.join(datadir, "imagenet", "val")
        tr_tf, te_tf = _imagenet_transforms()
        train_dataset = dsets.ImageFolder(traindir, tr_tf)
        test_dataset = dsets.ImageFolder(valdir, te_tf)

    else:
        raise ValueError(f"Unsupported dataset: {args.dataset!r}. Use svhn, cifar10, cifar100, imagenet.")

    train_loader = udata.DataLoader(
        dataset=train_dataset,
        batch_size=getattr(args, "batch_size", 128),
        num_workers=num_workers,
        shuffle=True,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=True,
    )

    test_loader = udata.DataLoader(
        dataset=test_dataset,
        batch_size=getattr(args, "test_batch_size", 256),
        num_workers=num_workers,
        shuffle=False,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    return train_dataset, train_loader, test_dataset, test_loader


# ------------------------------- Utilities -------------------------------- #

def make_directories(paths: Iterable[str] | str, clean: bool = False) -> None:
    """
    Create one or many directories.
    If clean=True, remove existing directories first (careful!).

    Args:
        paths: path or list of paths
        clean: whether to delete existing directories before creating
    """
    import shutil

    if isinstance(paths, str):
        paths_iter = [paths]
    else:
        paths_iter = list(paths)

    for p in paths_iter:
        if clean and os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
        os.makedirs(p, exist_ok=True)


class AverageMeter:
    """Computes and stores the running window average (unweighted)."""

    def __init__(self, running_size: int = 10):
        self.running_size = int(running_size)
        self.running_vec = torch.zeros(self.running_size, dtype=torch.float32)
        self.reset()

    def reset(self) -> None:
        self.running_index = 0
        self.running_vec.zero_()
        self.running_avg = 0.0

    def update(self, val: float, n: int = 1) -> None:  # n is kept for API compat
        self.running_vec[self.running_index % self.running_size] = float(val)
        self.running_index += 1
        # Use only the filled portion until we've wrapped around
        count = min(self.running_index, self.running_size)
        self.running_avg = self.running_vec[:count].mean().item()
