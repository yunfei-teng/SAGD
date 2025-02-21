import time
from base_tools import *
from dist_tools import *
from worker_comm import WorkerComm
from worker_optim import WorkerDistOptim

class Trainer(WorkerComm, WorkerDistOptim):
    def __init__(self, args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a):
        super().__init__(args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a)
        ''' This class defined the behavior of Sub-worker '''
        self.epoch = 0
        self.local_cur_lr = self.cur_lr
        
    def run(self):
        # summary
        self.write_summary_head()
        m_batch_num = 0
        train_begin = time.time()
        comm_iters  = self.args.num_groups* self.args.num_gpus* self.args.l_comm
        is_terminiating = False
        
        # set up traininig sampler for current epoch
        if isinstance(self.train_loader.sampler, udata.distributed.DistributedSampler):
            self.train_loader.sampler.set_epoch(self.epoch)
        train_iterator     = iter(self.train_loader)
        train_iterator_len = len(self.train_loader)
        
        while not is_terminiating:
            batch_begin = time.time()
            self.wait_time    += time.time() - batch_begin
            self.wait_counter += 1
            
            # the model will either do local trainig or distributed training
            worker_recv = self.worker_request()
            if worker_recv == 'local_train':
                m_batch_num %= train_iterator_len + 1; m_batch_num += 1
                try:
                    data, target = next(train_iterator)
                except StopIteration:
                    self.epoch     = self.epoch + 1
                    train_iterator = iter(self.train_loader)
                    data, target   = next(train_iterator)
                self.comm_local_train(data, target, batch_begin)

            elif worker_recv == 'dist_train':
                self.comm_dist_train(m_batch_num, batch_begin)
                test_gap = len(self.train_loader.dataset) // (self.args.batch_size * self.args.g_comm)
                if test_gap == 0 or self.dist_train_num_iter % test_gap == 0:
                    self.comm_dist_test(comm_iters)

            elif worker_recv == 'terminating':
                self.comm_dist_test(comm_iters); is_terminiating = True
                del self.train_loader; del self.test_loader; del train_iterator; 

            else:
                raise ValueError('undefined server message!')

            # update total training time
            self.raw_time = time.time() - train_begin - self.test_time

        # summarization
        self.write_summary_tail()