import time
import datetime

import threading
from queue import Queue

import torch
import torch.distributed as dist

from base_tools import *
from dist_tools import *

class ServerBase():
    def __init__(self, args, cur_worker, shared_lock, shared_tensor, shared_queue_r, shared_queue_a):
        ''' the base class for the server in distributed training ''' 
        # assign class variables
        self.args = args
        self.shared_lock    = shared_lock
        self.shared_tensor  = shared_tensor
        self.shared_queue_r = shared_queue_r
        self.shared_queue_a = shared_queue_a

class LocalServer(ServerBase):
    def __init__(self, args, cur_worker, shared_lock, shared_tensor, shared_queue_r, shared_queue_a):
        ''' This class defines the behavior of local server '''
        timeout = datetime.timedelta(seconds=7200)
        dist.init_process_group(rank=args.cur_group+1, world_size=args.num_groups+1, backend='gloo', timeout=timeout, init_method=args.dist_url_msr)
        super().__init__(args, cur_worker, shared_lock, shared_tensor, shared_queue_r, shared_queue_a)

    def run(self):
        print("== [Local Server %d:] is running =="%(self.args.cur_group))
        request = torch.FloatTensor([0,0])
        answer  = torch.CharTensor([0])
        is_terminiating = False
        while not is_terminiating:            
            tr_time, epoch, rank = self.shared_queue_r.get()
            request[0] = tr_time; request[1] = epoch; 
            dist.send(request, dst = 0); dist.recv(answer,  src = 0)
            self.shared_queue_a[rank].put(answer.item())
            if answer.item() == 2:
                for i in range(self.args.num_gpus):
                    self.shared_queue_a[i].put(answer.item())
                is_terminiating = True

        time.sleep(3) # wait 3 seconds for GPU processors to ternimate
        dist.barrier()

def listen(use_epochs, recv_rank, world_comm, world_size, max_epochs, total_time, end_signal, counter_queue):
    ''' This function defines how the global server receives and answers requests from local servers '''
    request = torch.FloatTensor([0, 0])
    answer  = torch.CharTensor([0])
    is_terminiating = False
    while not is_terminiating:
        ''' (1) read message '''
        dist.recv(request, src = recv_rank)
        iter_counter = counter_queue.get()

        ''' (2) solve message '''
        # case 1: already set to termination.
        if end_signal[0].item() == 1:
            answer[0] = 2; is_terminiating = True

        # case 2: current total number of iterations is greater or equal to world_comm + world_size
        elif iter_counter >= world_comm + world_size:
            # case 2.1: need to terminate training process
            terminating_condition = request[1].item() > max_epochs if use_epochs else request[0].item() > total_time
            if  terminating_condition and iter_counter == world_comm + world_size:
                end_signal[0] = 1; answer[0] = 2; is_terminiating = True
            # case 2.2: reset total number of iterations to 0
            else:
                iter_counter = 0; answer[0] = 0

        # case 3: distributed training signal
        elif iter_counter >= world_comm:
            answer[0] = 1

        # case 4: local training signal
        #   -- e.g. consider workers=4 and l_comm=1
        #   -- then 8-L->1-L->2-L->3-L->4-D->5-D->6-D->7-D->8
        #   -- where L and D represent "local training" and "distributed training" respectively   
        else:
            answer[0] = 0

        ''' (3) answer message '''
        counter_queue.put(iter_counter+1)
        dist.send(answer, dst = recv_rank)

    time.sleep(3) # wait 3 seconds for GPU processors to ternimate

class GlobalServer(ServerBase):
    def __init__(self, args, cur_worker, shared_lock, shared_tensor, shared_queue_r, shared_queue_a):
        ''' This class defines the behavior of global server '''
        timeout = datetime.timedelta(seconds=7200)
        dist.init_process_group(rank=0, world_size=args.num_groups+1, backend='gloo', timeout=timeout, init_method=args.dist_url_msr)
        super().__init__(args, cur_worker, shared_lock, shared_tensor, shared_queue_r, shared_queue_a)

    def run(self):
        print("== [Global Server] is running ==")
        use_epochs    = self.args.use_epochs
        world_comm    = self.args.num_groups* self.args.num_gpus* self.args.l_comm
        world_size    = self.args.num_groups* self.args.num_gpus
        max_epochs    = self.args.epochs
        total_time    = self.args.minutes* 60 + self.args.hours* 3600
        end_signal    = torch.CharTensor([0]) # terminating signal (will be shared by all threads)
        counter_queue = Queue(); counter_queue.put(0)

        # each thread listens to a corresponding group
        listener_threads = []
        for recv_rank in range(1, dist.get_world_size()):
            p = threading.Thread(target=listen, args=(use_epochs, recv_rank, world_comm, world_size, \
                                                      max_epochs, total_time, end_signal, counter_queue) )
            listener_threads.append(p)
        for p in listener_threads: p.start()
        for p in listener_threads: p.join()
        dist.barrier()