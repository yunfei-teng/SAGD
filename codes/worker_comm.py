import time
import torch

from base_tools import *
from dist_tools import *
from worker_base import WorkerBase

class WorkerComm(WorkerBase):
    def __init__(self, args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a):
        super().__init__(args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a)
        ''' This class defined the behavior of Sub-worker '''
        self.wait_time, self.wait_counter   = 0, 1 # time for sending request and waiting answer 
        self.read_time, self.read_counter   = 0, 1 # time for reading data
        self.local_time, self.local_counter = 0, 1 # time for local training
        self.dist_time, self.dist_counter   = 0, 1 # time for distributed training
        self.cur_train_num_iters = 0

        self.local_train_num_iters = 0
        self.dist_train_num_iter = 0
        self.last_saved_epoch = 0
        
        self.head_params   = ravel_model_params(self.model, False, self.device)
        self.tail_params   = ravel_model_params(self.model, False, self.device)
        self.vanilla_grads = torch.zeros_like(self.head_params)
        self.running_grads = torch.zeros_like(self.head_params)

    def comm_local_train(self, data, target, batch_begin):
        dist.barrier()
        self.cur_train_num_iters   += 1
        self.local_train_num_iters += 1

        self.read_time += time.time() - batch_begin 
        self.read_counter += 1
        
        # local training
        self.local_counter += 1
        copy_model_params(self.head_params, self.model)
        if not 'SAM' in self.args.dist_optimizer:
            batch_loss, batch_error = self.local_sgd_train(data, target)
        else:
            batch_loss, batch_error = self.local_sam_train(data, target)
        self.avg_loss_meter.update(batch_loss)
        self.avg_err_meter.update(100. * batch_error)

        self.local_dist_train()
        copy_model_params(self.tail_params, self.model)
        copy_model_grads(self.vanilla_grads, self.model)
        self.running_grads.mul_(0.9).add_(self.vanilla_grads.square(), alpha=0.1)
        delta_loss = (self.vanilla_grads * (self.tail_params - self.head_params)).sum().item()
        self.delta_loss_meter.update(delta_loss)

        self.local_delta_loss  = self.delta_loss_meter.running_avg
        self.local_train_loss  = self.avg_loss_meter.running_avg
        self.local_train_error = self.avg_err_meter.running_avg

        self.local_time += time.time() - batch_begin
        self.train_time += time.time() - batch_begin

    def comm_dist_train(self, batch_idx, batch_begin):
        self.dist_train()
        if batch_idx % (16 // self.args.g_comm) == 0 and self.my_rank == self.world_best_worker:
            ten_iteration_time1 = 10* self.raw_time/ self.local_train_num_iters
            ten_iteration_time2 = 10* self.train_time/ self.local_train_num_iters
            info_to_print = '\n[Epoch: {} | {}/{} ({:.1f}%)] [Loss: {:.2f}] [Error: {:.2f}%] [Alpha: {:.3f}] [Beta: {:.3f}]'.format(
                            self.epoch, batch_idx * self.args.batch_size, len(self.train_loader.dataset),
                            100. * batch_idx * self.args.batch_size /len(self.train_loader.dataset), 
                            self.local_train_loss, self.local_train_error, 
                            sum(self.m_alphas)/len(self.m_alphas), sum(self.m_betas)/len(self.m_betas) )
            info_to_print += '\n\t --- Current passes time: %.3f / %.3f'%(self.raw_time, self.train_time)
            info_to_print += '\n\t --- Average 10 iterations time: %.3f / %.3f'%(ten_iteration_time1, ten_iteration_time2)
            print(info_to_print)

        self.dist_counter += 1
        self.dist_train_num_iter += 1
        self.dist_time  += time.time() - batch_begin
        self.train_time += time.time() - batch_begin

    def comm_dist_test(self, comm_iters):
        test_begin = time.time()
        test_loss, test_error = self.dist_test()

        # write current status to a csv file
        # the recorded training time is slightly shorter than its actual value 
        # since the time of last distributed training is not counted in
        message_file = open(self.file_name, "a")
        _text = "\n%d,%d,%.3f,%.3f,%d,%d,%d,%.3f,%.3f,%.3f,%.5f,%.5f,%.5f,%.5f,"\
        %(self.dist_epoch, self.my_rank, self.raw_time, self.train_time, self.world_best_worker, \
            self.local_train_num_iters, comm_iters* self.dist_train_num_iter,self.local_cur_lr, self.cur_lr, \
            self.dist_params_tensor_msr.norm().item(), self.local_train_loss, self.local_train_error, test_loss, test_error,)
        if 'BBV' in self.args.dist_optimizer:
            _text += "(%.3f,%.3f,%.3f,%.3f),"%(self.space_prop, self.time_prop, sum(self.m_alphas)/len(self.m_alphas), sum(self.m_betas)/len(self.m_betas) )
        elif 'SAGD' in self.args.dist_optimizer:
            _text += "(%.3f,%.3f,%.3f,%.3f),"%(self.space_prop, self.time_prop, sum(self.m_alphas)/len(self.m_alphas), sum(self.m_betas)/len(self.m_betas) )
        elif 'LSAM' in self.args.dist_optimizer:
            _text += "(%.3f,%.3f,%.3f,%.3f),"%(self.space_prop, self.time_prop, sum(self.m_alphas)/len(self.m_alphas), sum(self.m_betas)/len(self.m_betas) )
        message_file.write(_text)
        message_file.close()
        self.save_checkpoint(comm_iters)

        # statistics for local and distributed training
        if self.my_rank % self.args.num_gpus == 0:
            total_time = (self.dist_time+self.local_time) / 100
            print('  --waiting takes (%.3f/%.3f) [%.3f%%]'%(self.wait_time, self.wait_time/self.wait_counter, self.wait_time/total_time))
            print('  --reading data takes (%.3f/%.3f) [%.3f%%]'%(self.read_time, self.read_time/self.read_counter, self.read_time/total_time))
            print('  --local training takes (%.3f/%.3f) [%.3f%%]'%(self.local_time, self.local_time/self.local_counter, self.local_time/total_time))
            print('  --distributed training takes (%.3f/%.3f) [%.3f%%]'%(self.dist_time, self.dist_time/self.dist_counter, self.dist_time/total_time))

        # test time
        dist_dumb_barrier(self.args, self.device)
        self.test_time += time.time() - test_begin

    def write_summary_head(self):
        dist_dumb_barrier(self.args, self.device) 
        print("== [Group %d: GPU %d] is running =="%(self.args.cur_group, self.cur_worker))
        exp_dir = os.path.join(self.args.checkpoints_dir, self.args.exp_name)
        self.file_name = os.path.join(exp_dir, 'messages.csv')
        csv_fields =  "epoch,rank,raw_time,train_time,best_worker,local_iters,world_iters,"
        csv_fields += "local_lr,dist_lr,model_norm,train_loss,train_error,test_loss,test_error,"
        if 'BBV' in self.args.dist_optimizer:
            csv_fields += "space,time,alpha,beta"
        elif 'SAGD' in self.args.dist_optimizer:
            csv_fields += "space,time,alpha,beta"
        elif 'LSAM' in self.args.dist_optimizer:
            csv_fields += "space,time,alpha,beta"
        message_file = open(self.file_name, "w")
        message_file.write(csv_fields)
        message_file.close()

    def write_summary_tail(self):
        summary_text  = '\n[WORKER: %d: Distributed Training Summarization]'%self.my_rank
        summary_text += "\n--total training time is %.8f"%(self.raw_time)
        summary_text += "\n--stochstic optimization time is %.8f"%(self.local_time)
        summary_text += "\n--distributed optimization time is %.8f"%(self.dist_time)
        summary_text += "\n--number of iterations is %d"%self.local_train_num_iters
        summary_text += "\n--total number of distributed optimization is %d"%self.dist_train_num_iter
        print(summary_text)

        expr_dir = os.path.join(self.args.checkpoints_dir, self.args.exp_name)
        self.file_name = os.path.join(expr_dir, 'args.txt')
        with open(self.file_name, 'a') as args_file:
            args_file.write(summary_text)
            args_file.write('\n')

    def save_checkpoint(self, comm_iters):
        dist_num_epochs = self.dist_epoch.item() // self.args.world_size + 1
        if not dist_num_epochs % self.args.check_point_epochs == 0:
            return
        if  self.last_saved_epoch != dist_num_epochs:
            return
        self.last_saved_epoch = dist_num_epochs
        expr_dir = os.path.join(self.args.checkpoints_dir, self.args.exp_name)
        state = {
            'time': self.train_time,
            'epoch': self.epoch,
            'dist_epoch': dist_num_epochs,
            'exp_name': self.args.exp_name,
            'worker': '%d/%d'%(self.my_rank, self.args.world_size),
            'leader': self.dist_params_tensor,
            'iters': self.dist_train_num_iter* comm_iters,
            'state_dict': self.model.state_dict(),
            'optimizer': self.local_optimizer.state_dict()
        }
        torch.save(state, os.path.join(expr_dir,'checkpoint-w%d-e%d.pt'%(self.my_rank, dist_num_epochs)))