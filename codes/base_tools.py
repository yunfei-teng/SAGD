import os
import torch
import torchvision.models
import torch.utils.data as udata
import torchvision.datasets as dsets
import torchvision.transforms as transforms

import torch.multiprocessing as mp
from torch.multiprocessing.spawn import _wrap
from torch.multiprocessing.spawn import ProcessContext
from models import cnn5, easgd7l, vgg16
from models import resnet18, resnet20, resnet34
from models import wrn16x10, wrn28x10, wrn40x10

class DistSpawnProcess:
    def __init__(self, daemon=False, join=True):
        self.error_queues = []; self.processes = []; self.p_counter = 0
        self.daemon = daemon; self.join = join

    def add_spawn_process(self, fn, args=(), nprocs=1):
        for _ in range(nprocs):
            error_queue = mp.SimpleQueue()
            process = mp.get_context('spawn').Process(
                target=_wrap, daemon=self.daemon,
                args=(fn, self.p_counter, args, error_queue))
            process.start()
            self.error_queues.append(error_queue)
            self.processes.append(process)
            self.p_counter += 1

    def context_spawn_process(self):
        if self.daemon:
            import atexit
            for p in self.processes: atexit.register(DistSpawnProcess._clean_up_process, p)
        context = ProcessContext(self.processes, self.error_queues)
        if not self.join: return context
        while not context.join(): pass

    @staticmethod
    def _clean_up_process(each_process):
        try: each_process.join(timeout=1)
        finally: # always cleaning up
            if each_process.is_alive(): each_process.terminate()

def get_model(args):
    '''return pre-*defined* model'''
    num_classes = 100 if '100' in args.dataset else 10
    if args.model == 'cnn7':
        return easgd7l(num_classes)
    elif args.model == 'cnn5':
        return cnn5(num_classes)
    elif args.model == 'resnet20':
        return resnet20(num_classes)
    elif args.model == 'resnet34':
        return resnet34(num_classes)
    elif args.model == 'vgg16':
        return vgg16(num_classes)
    elif args.model == 'wrn16x10':
        return wrn16x10(num_classes)
    elif args.model == 'wrn28x10':
        return wrn28x10(num_classes)
    elif args.model == 'wrn40x10':
        return wrn40x10(num_classes)
    elif args.model == 'resnet18':
        return resnet18(num_classes)
    elif args.model == 'resnet50':
        return torchvision.models.resnet50(weights=None)
    else:
        raise ValueError("wrong model name!")

def get_data_loader(args):
    '''return train and test dataloader'''
    normalize   = None
    is_pin_mem  = True

    num_loaders = 4
    persistent_workers = num_loaders > 0

    if 'SVHN' in args.dataset:
        normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406),
                                          std=(0.229, 0.224, 0.225))

        # [transformation]
        transformTR = transforms.Compose([
                        transforms.RandomHorizontalFlip(),
                        transforms.RandomCrop(28),
                        transforms.ToTensor(),
                        normalize,
                    ])
        transformTE = transforms.Compose([
                        transforms.CenterCrop(28),
                        transforms.ToTensor(),
                        normalize,
                    ])

        # [dataset]
        train_dataset = dsets.__dict__[args.dataset](root=args.datadir,
                                                    split='train',
                                                    transform=transformTR,
                                                    download=False)
        test_dataset = dsets.__dict__[args.dataset](root=args.datadir,
                                                    split='test',
                                                    transform=transformTE,
                                                    download=False)

    elif 'CIFAR' in args.dataset:
        # https://github.com/kuangliu/pytorch-cifar/blob/master/main.py
        normalize = transforms.Normalize(mean=(0.4914, 0.4822, 0.4465),
                                          std=(0.2023, 0.1994, 0.2010))

        # [transformation]
        transformTR = transforms.Compose([
                        transforms.RandomHorizontalFlip(),
                        transforms.RandomCrop(28),
                        transforms.ToTensor(),
                        normalize,
                    ])
        transformTE = transforms.Compose([
                        transforms.CenterCrop(28),
                        transforms.ToTensor(),
                        normalize,
                    ])

        # [dataset]
        train_dataset = dsets.__dict__[args.dataset](root=args.datadir,
                                                    train=True,
                                                    transform=transformTR,
                                                    download=False)
        test_dataset = dsets.__dict__[args.dataset](root=args.datadir,
                                                    train=False,
                                                    transform=transformTE,
                                                    download=False)

    elif args.dataset == 'ImageNet':
        traindir = os.path.join(args.datadir, 'imagenet/train')
        valdir = os.path.join(args.datadir, 'imagenet/val')

        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                          std=[0.229, 0.224, 0.225])

        # [dataset]
        train_dataset = dsets.ImageFolder(
            traindir,
            transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
        ]))
        test_dataset = dsets.ImageFolder(
            valdir,
            transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
        ]))

    # [data loader]
    train_loader = udata.DataLoader(dataset=train_dataset,
                                    batch_size=args.batch_size,
                                    num_workers=num_loaders,
                                    shuffle=True,
                                    pin_memory=is_pin_mem,
                                    persistent_workers=persistent_workers,
                                    drop_last=True)

    test_loader  = udata.DataLoader(dataset=test_dataset,
                                    batch_size=args.test_batch_size,
                                    num_workers=num_loaders,
                                    shuffle=False,
                                    pin_memory=is_pin_mem,
                                    persistent_workers=persistent_workers)

    # print('=========== The dataset is loaded ===========')
    return train_dataset, train_loader, test_dataset, test_loader

def make_directories(paths):
    def make_directory(path):
        if not os.path.exists(path): os.makedirs(path)
    def remove_directories(paths):
        if os.path.exists(paths):
            for file in os.listdir(paths): 
                file_path = os.path.join(paths, file)
                if os.path.isfile(file_path): os.remove(file_path)
            os.rmdir(paths)  
    remove_directories(paths)
    if isinstance(paths, list) and not isinstance(paths, str):
        for path in paths:
            make_directory(path)
    else:
        make_directory(paths)

class AverageMeter(object):
    '''computes and stores the average and current value'''
    def __init__(self, running_size=10):
        self.running_avg = 0
        self.running_size = running_size
        self.running_vec = torch.zeros(running_size)
        self.reset()

    def reset(self):
        self.running_index = 0
        self.running_vec.zero_()
        self.running_avg = 0

    def update(self, val, n=1):
        if self.running_index >= self.running_size:
            self.running_index = 0
        self.running_vec[self.running_index] = val
        self.running_index += 1
        self.running_avg = self.running_vec.mean().item()