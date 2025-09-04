import datetime
import threading
import time
from queue import Queue

import torch
import torch.distributed as dist

from base_tools import *
from dist_tools import *


class ServerBase:
    """Base class for servers used in distributed training."""

    def __init__(self, args, cur_worker, shared_lock, shared_tensor, shared_queue_r, shared_queue_a):
        self.args = args
        self.shared_lock = shared_lock
        self.shared_tensor = shared_tensor
        self.shared_queue_r = shared_queue_r
        self.shared_queue_a = shared_queue_a


class LocalServer(ServerBase):
    """Behavior of the local (per-group) coordination server."""

    def __init__(self, args, cur_worker, shared_lock, shared_tensor, shared_queue_r, shared_queue_a):
        timeout = datetime.timedelta(seconds=7200)
        dist.init_process_group(
            rank=args.cur_group + 1,
            world_size=args.num_groups + 1,
            backend="gloo",
            timeout=timeout,
            init_method=args.dist_url_msr,
        )
        super().__init__(args, cur_worker, shared_lock, shared_tensor, shared_queue_r, shared_queue_a)

    def run(self):
        print(f"== [Local Server {self.args.cur_group}:] is running ==")

        request = torch.zeros(2, dtype=torch.float32)  # [train_time, epoch]
        answer = torch.zeros(1, dtype=torch.uint8)     # {0: local, 1: dist, 2: terminate}

        is_terminating = False
        while not is_terminating:
            tr_time, epoch, rank = self.shared_queue_r.get()
            request[0] = float(tr_time)
            request[1] = int(epoch)

            dist.send(request, dst=0)
            dist.recv(answer, src=0)

            code = int(answer.item())
            self.shared_queue_a[rank].put(code)

            if code == 2:
                # broadcast termination to all workers in this group
                for i in range(self.args.num_gpus):
                    self.shared_queue_a[i].put(code)
                is_terminating = True

        time.sleep(3)  # allow GPU workers to terminate cleanly
        dist.barrier()


def listen(use_epochs, recv_rank, world_comm, world_size, max_epochs, total_time, end_signal, counter_queue: Queue):
    """
    Thread routine for the global server:
    receive a request from a local server (recv_rank),
    decide action (local/dist/terminate), and send the answer back.
    """
    request = torch.zeros(2, dtype=torch.float32)
    answer = torch.zeros(1, dtype=torch.uint8)

    is_terminating = False
    while not is_terminating:
        # (1) read message
        dist.recv(request, src=recv_rank)
        iter_counter = counter_queue.get()

        # (2) solve message
        if int(end_signal[0].item()) == 1:
            answer[0] = 2
            is_terminating = True

        elif iter_counter >= world_comm + world_size:
            # termination condition at the boundary
            terminate_now = (
                request[1].item() > max_epochs if use_epochs else request[0].item() > total_time
            )
            if terminate_now and iter_counter == world_comm + world_size:
                end_signal[0] = 1
                answer[0] = 2
                is_terminating = True
            else:
                iter_counter = 0
                answer[0] = 0  # reset → local step

        elif iter_counter >= world_comm:
            answer[0] = 1  # distributed step

        else:
            answer[0] = 0  # local step

        # (3) answer message
        counter_queue.put(iter_counter + 1)
        dist.send(answer, dst=recv_rank)

    time.sleep(3)  # allow GPU workers to terminate cleanly


class GlobalServer(ServerBase):
    """Behavior of the global coordination server."""

    def __init__(self, args, cur_worker, shared_lock, shared_tensor, shared_queue_r, shared_queue_a):
        timeout = datetime.timedelta(seconds=7200)
        dist.init_process_group(
            rank=0,
            world_size=args.num_groups + 1,
            backend="gloo",
            timeout=timeout,
            init_method=args.dist_url_msr,
        )
        super().__init__(args, cur_worker, shared_lock, shared_tensor, shared_queue_r, shared_queue_a)

    def run(self):
        print("== [Global Server] is running ==")

        use_epochs = self.args.use_epochs
        world_comm = self.args.num_groups * self.args.num_gpus * self.args.l_comm
        world_size = self.args.num_groups * self.args.num_gpus
        max_epochs = self.args.epochs
        total_time = self.args.minutes * 60 + self.args.hours * 3600

        end_signal = torch.zeros(1, dtype=torch.uint8)  # shared across threads
        counter_queue: Queue = Queue()
        counter_queue.put(0)

        # Start one listener thread per local server (ranks 1..N)
        threads = []
        for recv_rank in range(1, dist.get_world_size()):
            t = threading.Thread(
                target=listen,
                args=(use_epochs, recv_rank, world_comm, world_size, max_epochs, total_time, end_signal, counter_queue),
                daemon=True,
            )
            threads.append(t)

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        dist.barrier()
        print("== [Global Server] is terminating ==")