import torch
import torch.distributed as dist

from base_tools import *
from dist_tools import *
from worker_base import WorkerBase

class WorkerOptimizer(WorkerBase):
    def __init__(self, args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a):
        '''class for distribured optimization'''
        super().__init__(args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a)
        self.answer_dict = {0:'local_train', 1:'dist_train', 2:'terminating'}
        self.optimizer_num = 0
        self.step_counter  = []

        self.raw_time    = 0 # raw_time = total_time - test_time
        self.train_time  = self.test_time  = 0
        self.dist_epoch  = torch.zeros(1, device=self.device)
        self.dist_factor = torch.zeros(1, device=self.device)

        self.cur_worker_grad = None

    def add_local_optimizer(self, local_optimizer):
        for group in local_optimizer.param_groups:
            counter = 0
            for param in group['params']:
                counter += param.numel()
        self.optimizer_num += 1
        self.step_counter  += [0]

    def local_dist_train(self):
        if 'ESAM' in self.args.dist_optimizer:
            if self.cur_worker_grad is not None:
                self.acc_worker_params.add_(self.cur_worker_param)
                self.acc_worker_grads.add_(self.cur_worker_grad)
            p2 = self.args.p2 / self.args.g_comm
            unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation='mix', model_weight=1-p2)

        elif 'SAGD' in self.args.dist_optimizer:
            if self.cur_worker_grad is not None:
                self.acc_worker_params.add_(self.cur_worker_param)
                self.acc_worker_grads.add_(self.cur_worker_grad)
            p2 = self.args.p2 / self.args.g_comm
            unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation='mix', model_weight=1-p2)

        elif 'BBV' in self.args.dist_optimizer:
            p2 = self.args.p2 / self.args.g_comm
            unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation='mix', model_weight=1-p2)

        elif 'LSGD' in self.args.dist_optimizer:
            p1 = self.args.p1 / self.args.l_comm
            p2 = self.args.p2 / self.args.g_comm
            unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation='mix', model_weight=1-p2)
            if self.args.is_lcomm:
                unravel_model_params(self.model, self.dist_group_params_tensor, is_grad=False, operation='mix', model_weight=1-p1)        

    def worker_request(self):
        self.shared_queue_r.put((self.raw_time, self.dist_epoch.item(), self.my_gpu))
        return  self.answer_dict[self.shared_queue_a[self.my_gpu].get()]


class WorkerDistOptim(WorkerOptimizer):
    def __init__(self, args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a):
        '''class for distribured optimization'''
        super().__init__(args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a)
        # create groups
        if cur_worker % args.num_gpus == 0:
            print("\n=== Setting up distribution training environment ===")
        dist.init_process_group(rank=self.my_rank, world_size=args.world_size, 
                                backend=args.dist_backend, init_method=args.dist_url_wrk)

        if args.dist_sampler:
            self.train_loader = to_dist_train_loader(args, self.train_loader)

        if 'DataParallel' in args.dist_optimizer:
            self.model = torch.nn.parallel.DistributedDataParallel(self.model, device_ids=[self.my_gpu], output_device=self.my_gpu)
            
        # barrier test
        dist_print(args, "--[Barrier] Now entering barrier test!!")
        dist_dumb_barrier(args, self.device)

        # dataset and dataloader 
        dist_print(args, "--[Loader] Preparing data sets and data loaders")

        # distributed tensors
        dist_print(args, "--[Variables] Initilizing distribution variables")
        self.dist_params_tensor = ravel_model_params(self.model, is_grad=False, device=self.device)
        self.dist_params_req = dist.broadcast_multigpu([self.dist_params_tensor], src=0, async_op=False)
        self.dist_group_params_tensor = self.dist_params_tensor.clone()

        # same model initialization
        self.average_buffers(); self.get_division(); self.print_information()
        self.dist_params_tensor_msr = self.dist_params_tensor.clone()
        unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation='copy', model_weight=0.0)

        # define other necessary counters
        self.l_comm_counter = self.g_comm_counter = 0
        self.dist_error_loss = torch.zeros(args.world_size, 2, device=self.device)

        self.cur_worker_param  = self.dist_params_tensor.clone()
        self.acc_worker_params = torch.zeros_like(self.dist_params_tensor)
        self.cur_worker_grad   = torch.zeros_like(self.dist_params_tensor)
        self.acc_worker_grads  = torch.zeros_like(self.dist_params_tensor)

        if 'LSGD' in self.args.dist_optimizer:
            self.group_dict = {}
            for i in range(args.num_groups):
                _group = [j for j in range(self.args.cur_group * self.args.num_gpus, (self.args.cur_group+1) * self.args.num_gpus)]
                self.group_dict[i] = torch.distributed.new_group(_group)
            message_size = 3
            self.dist_message_tensor = torch.zeros(message_size, device=self.device) #| rank | loss | LR |
            self.dist_message_list = [torch.zeros(message_size, device=self.device) for i in range(args.world_size)]

        elif 'BBV' in self.args.dist_optimizer:
            self.last_worker_param = None
            self.newton_point      = self.dist_params_tensor.clone()
            self.newton_point_grad = self.dist_params_tensor.clone()
            self.last_newton_point = self.last_newton_point_grad = None
            self.iimatrix = torch.eye(2, device=self.device)
            self.iwmatrix = torch.eye(2 if '+' in self.args.dist_optimizer else self.args.world_size, device=self.device)
            self.dist_all_params = [torch.zeros_like(self.dist_params_tensor) for _ in range(self.args.world_size)]
            self.dist_all_grads  = [torch.zeros_like(self.dist_params_tensor) for _ in range(self.args.world_size)]
            # self.dist_all_params = torch.zeros(self.args.world_size, len(self.dist_params_tensor), device=self.device)
            # self.dist_all_grads  = torch.zeros(self.args.world_size, len(self.dist_params_tensor), device=self.device)             
            self.space_prop = self.time_prop = 0

        elif 'SAGD' in self.args.dist_optimizer:
            self.momentum_point    = self.dist_params_tensor.clone()
            self.newton_point      = self.dist_params_tensor.clone()
            self.newton_point_grad = self.dist_params_tensor.clone()
            self.last_newton_point = self.dist_params_tensor + torch.randn_like(self.dist_params_tensor)
            self.last_newton_point_grad = self.last_newton_point - self.dist_params_tensor
            self.last_pred_point = None
            self.last_pred_point_grad = None

            self.space_prop = self.time_prop = 0.0
            self.iimatrix = torch.eye(2, device=self.device)

        elif 'ESAM' in self.args.dist_optimizer:
            self.momentum_point    = self.dist_params_tensor.clone()
            self.newton_point      = self.dist_params_tensor.clone()
            self.newton_point_grad = self.dist_params_tensor.clone()
            self.last_newton_point = self.dist_params_tensor + torch.randn_like(self.dist_params_tensor)
            self.last_newton_point_grad = self.last_newton_point - self.dist_params_tensor
            self.last_pred_point = None
            self.last_pred_point_grad = None
            self.space_prop = self.time_prop = 0.0

    def dist_lsgd_train(self):
        # 1. update messages
        self.l_comm_counter += 1  
        self.dist_message_tensor[0] = self.my_rank
        self.dist_message_tensor[1] = self.cur_lr
        self.dist_message_tensor[2] = self.local_delta_loss if self.args.dist_optimizer == 'LSGD+' else self.local_train_loss
        self.dist_params_req = dist.all_gather_multigpu([self.dist_message_list], [self.dist_message_tensor], async_op=False)

        # 2.1 update parameters and buffers locally
        if self.args.is_lcomm:
            cur_group_message = self.dist_message_list[self.args.cur_group* self.args.num_gpus: (self.args.cur_group+1)* self.args.num_gpus]
            l_leader = min(cur_group_message, key = lambda x: x[2].item())
            l_leader_rank = int(l_leader[0].item())
            assert self.args.cur_group* self.args.num_gpus <= l_leader_rank and l_leader_rank < (self.args.cur_group+1)* self.args.num_gpus
            self.world_best_worker = l_leader_rank
            if self.my_rank == l_leader_rank:
                copy_model_params(self.dist_group_params_tensor, self.model)
            self.dist_params_req = dist.broadcast_multigpu([self.dist_group_params_tensor], src = l_leader_rank, group = self.group_dict[self.args.cur_group], async_op=False)
            unravel_model_params(self.model, self.dist_group_params_tensor, is_grad=False, operation='mix', model_weight=1-self.args.c1)

            # copy_model_buffers(self.dist_buffers_tensor, self.model)
            # self.dist_buffers_req = dist.reduce_multigpu([self.dist_buffers_tensor], dst = self.args.cur_group* self.args.num_gpus, group = self.group_dict[self.args.cur_group], async_op=False)
            # if self.my_rank == 0:
            #     self.dist_buffers_tensor.div_(self.args.num_gpus)
            # self.dist_buffers_req = dist.broadcast_multigpu([self.dist_buffers_tensor], src = self.args.cur_group* self.args.num_gpus, group = self.group_dict[self.args.cur_group], async_op=False)
            # unravel_model_buffers(self.model, self.dist_buffers_tensor, is_grad=False, operation='copy')

        # 3. update parameters and buffers globally
        gl_prop = int(max(self.args.g_comm//self.args.l_comm, 1))
        if self.l_comm_counter % gl_prop == 0:
            self.g_comm_counter += 1
            g_leader = min(self.dist_message_list, key = lambda x: x[2].item())
            g_leader_rank = int(g_leader[0].item())
            assert 0 <= g_leader_rank and  g_leader_rank < self.args.num_groups* self.args.num_gpus
            self.world_best_worker = g_leader_rank
            if self.my_rank == g_leader_rank:
                copy_model_params(self.dist_params_tensor, self.model)
            self.dist_params_req = dist.broadcast_multigpu([self.dist_params_tensor], src = g_leader_rank, async_op=False)
            unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation='mix', model_weight=1-self.args.c2) 

            # copy_model_buffers(self.dist_buffers_tensor, self.model)
            # self.dist_buffers_req = dist.reduce_multigpu([self.dist_buffers_tensor], dst = 0, async_op=False)
            # if self.my_rank == 0:
            #     self.dist_buffers_tensor.div_(self.args.world_size)
            # self.dist_buffers_req = dist.broadcast_multigpu([self.dist_buffers_tensor], src = 0, async_op=False)
            # unravel_model_buffers(self.model, self.dist_buffers_tensor, is_grad=False, operation='copy')

    def dist_lsgd_test(self):
        if self.args.is_lcomm:
            copy_model_params(self.dist_params_tensor, self.model)
            self.dist_params_req = dist.all_reduce_multigpu([self.dist_params_tensor], group = self.group_dict[self.args.cur_group], async_op=False)
            self.dist_params_tensor.div_(self.args.num_gpus)
            unravel_model_params(self.model_center, self.dist_params_tensor, is_grad=False, operation='copy')
            # unravel_model_buffers(self.model_center, self.dist_buffers_tensor, is_grad=False, operation='copy')
            test_loss, test_error = self.local_center_test()
        else:
            copy_model_params(self.dist_params_tensor, self.model)
            self.dist_params_req = dist.all_reduce_multigpu([self.dist_params_tensor], async_op=False)
            self.dist_params_tensor.div_(self.args.world_size)
            unravel_model_params(self.model_center, self.dist_params_tensor, is_grad=False, operation='copy')
            # unravel_model_buffers(self.model_center, self.dist_buffers_tensor, is_grad=False, operation='copy')
            test_loss, test_error = self.local_center_test()
        return test_loss, test_error

    def dist_easgd_train(self):
        # [easgd] step 1: master gather current information from all workers step 2: master broadcast its parameters from last communication period
        # The tricky part for EASGD is that: the update of master involves workers x_t instrad of x_{t+1}
        self.dist_params_tensor = ravel_model_params(self.model, False, self.device)
        if self.args.dist_optimizer == 'EASGD+':
            dist_running_grads = self.running_grads + 1e-8
            self.dist_params_tensor.mul_(dist_running_grads)
            dist.all_reduce_multigpu([dist_running_grads], op=torch.distributed.ReduceOp.SUM, async_op=False)
            dist.all_reduce_multigpu([self.dist_params_tensor], op=torch.distributed.ReduceOp.SUM, async_op=False)
            self.dist_params_tensor.div_(dist_running_grads)
        else:
            dist.all_reduce_multigpu([self.dist_params_tensor], op=torch.distributed.ReduceOp.AVG, async_op=False)

        # [easgd] master and workers will be pulled to each other: (a) workers pull to master (b) master pulls to workers
        # The update comes from easgd paper equations (5) and (6)
        alpha = self.args.c2 / self.args.world_size            
        unravel_model_params(self.model, self.dist_params_tensor_msr, is_grad=False, operation='mix', model_weight=1-alpha)
        self.dist_params_tensor_msr.mul_(1-self.args.c2).add_(self.dist_params_tensor, alpha=self.args.c2)

    def dist_easgd_test(self):
        # self.dist_buffers_tensor = ravel_model_buffers(self.model, is_grad=False, device=self.device)
        # self.dist_buffers_req = dist.all_reduce_multigpu([self.dist_buffers_tensor], op=torch.distributed.ReduceOp.AVG, async_op=False)
        # unravel_model_buffers(self.model_center, self.dist_buffers_tensor, is_grad=False, operation='copy')

        unravel_model_params(self.model_center, self.dist_params_tensor_msr, is_grad=False, operation='copy')
        test_loss, test_error = self.local_center_test()
        return test_loss, test_error

    def dist_esam_train(self):
        # communication
        center_worker_param  = self.acc_worker_params.clone() - self.local_cur_lr * self.acc_worker_grads
        center_worker_param /= self.args.g_comm
        # center_worker_param  = self.cur_worker_param.clone()
        dist.all_reduce_multigpu([center_worker_param], op=torch.distributed.ReduceOp.AVG, async_op=False)
        self.dist_params_tensor_msr.mul_(0.5).add_(center_worker_param, alpha=0.5)

        # calculate newton
        self.newton_point = self.dist_params_tensor.clone()
        self.newton_point_grad = (self.dist_params_tensor - center_worker_param) / self.local_cur_lr

        _last_newton_point = self.newton_point.clone()
        _last_newton_point_grad = self.newton_point_grad.clone()
        uncorrected_step_norm  = (self.newton_point - self.last_newton_point).norm() + 1e-16

        # update newton
        for i in range(len(self.division_indices)-1):
            self.nesterov_acceleration(i, self.division_indices[i], self.division_indices[i+1], None, None, None, None)

        corrected_step_norm = (self.newton_point - self.last_newton_point).norm()
        self.time_prop = (corrected_step_norm / uncorrected_step_norm).item()
        self.last_newton_point = _last_newton_point
        self.last_newton_point_grad = _last_newton_point_grad
        self.last_pred_point = self.newton_point.clone()
        self.last_pred_point_grad = self.newton_point_grad.clone()

        # update each model's parameters
        self.dist_params_tensor = self.newton_point - self.newton_point_grad * self.local_cur_lr
        weight_drop_gap = len(self.train_loader.dataset) // (self.args.batch_size * self.args.g_comm)
        if weight_drop_gap == 0 or (self.dist_counter + 1) % weight_drop_gap == 0:
            self.dist_params_tensor = self.dist_params_tensor * (1 - self.args.sp * self.local_cur_lr / self.cur_lr)

        # pulling each model's parameters
        copy_model_params(self.cur_worker_param, self.model)
        for i in range(len(self.division_indices)-1):
            pulling_strength = self.args.c2
            head, tail = self.division_indices[i], self.division_indices[i+1]
            self.cur_worker_param[head:tail].mul_(1 - pulling_strength).add_(self.dist_params_tensor[head:tail], alpha = pulling_strength)
        unravel_model_params(self.model, self.cur_worker_param, is_grad=False, operation='copy')

        self.cur_train_num_iters = 0
        self.acc_worker_params.zero_()
        self.acc_worker_grads.zero_()

    # def dist_esam_train(self):
    #     # =============== COMMUNICATION PHASE =============== 
    #     # Compute worker parameters after local gradient step
    #     use_last_x = False
    #     if use_last_x:
    #         center_worker_param  = self.cur_worker_param.clone()
    #     else:
    #         center_worker_param  = self.acc_worker_params - self.local_cur_lr * self.acc_worker_grads
    #         center_worker_param /= self.args.g_comm  # Scale by communication group size

    #     # Global parameter averaging (synchronous)
    #     dist.all_reduce_multigpu([center_worker_param], op=torch.distributed.ReduceOp.AVG, async_op=False)

    #     # Update momentum-based parameter tracker (EMA)
    #     self.dist_params_tensor_msr.mul_(0.5).add_(center_worker_param, alpha=0.5)

    #     # ============= NEWTON POINT CALCULATION =============
    #     self.newton_point = self.dist_params_tensor.clone()
    #     self.newton_point_grad = (self.dist_params_tensor - center_worker_param) / self.local_cur_lr

    #     # Cache current state for later comparison
    #     previous_newton_point = self.newton_point.clone()
    #     previous_newton_grad = self.newton_point_grad.clone()
    #     base_step_norm = (self.newton_point - self.last_newton_point).norm() + 1e-16

    #     # ============= NESTEROV ACCELERATION UPDATE =============
    #     # Apply acceleration to parameter segments
    #     for segment_idx in range(len(self.division_indices)-1):
    #         start_idx = self.division_indices[segment_idx]
    #         end_idx = self.division_indices[segment_idx+1]
    #         self.nesterov_acceleration(segment_idx, start_idx, end_idx, None, None, None, None)

    #     # Compute corrected step magnitude
    #     accelerated_step_norm = (self.newton_point - self.last_newton_point).norm()
    #     self.time_prop = accelerated_step_norm / base_step_norm
        
    #     # Update historical references
    #     self.last_newton_point = previous_newton_point
    #     self.last_newton_point_grad = previous_newton_grad
    #     self.last_pred_point = self.newton_point.clone()
    #     self.last_pred_point_grad = self.newton_point_grad.clone()

    #     # ============= PARAMETER SYNCHRONIZATION =============
    #     # Apply gradient step to distributed parameters
    #     self.dist_params_tensor = self.newton_point - self.newton_point_grad * self.local_cur_lr
        
    #     # Periodic weight decay application
    #     weight_decay_interval = len(self.train_loader.dataset) // (self.args.batch_size * self.args.g_comm)
    #     apply_weight_decay = (
    #         weight_decay_interval > 0 and 
    #         (self.dist_counter + 1) % weight_decay_interval == 0
    #     )
    #     if apply_weight_decay:
    #         decay_factor = 1 - self.args.sp * self.local_cur_lr / self.cur_lr
    #         self.dist_params_tensor *= decay_factor

    #     # ============= MODEL PARAMETER UPDATE =============
    #     # Transfer parameters to model
    #     copy_model_params(self.cur_worker_param, self.model)
        
    #     # Apply parameter mixing (local + distributed parameters)
    #     pulling_strength = self.args.c2
    #     for segment_idx in range(len(self.division_indices)-1):
    #         start_idx = self.division_indices[segment_idx]
    #         end_idx = self.division_indices[segment_idx+1]
            
    #         # Linear interpolation: (1 - α)*local + α*global
    #         self.cur_worker_param[start_idx:end_idx].mul_(1 - pulling_strength)
    #         self.cur_worker_param[start_idx:end_idx].add_(
    #             self.dist_params_tensor[start_idx:end_idx], 
    #             alpha=pulling_strength
    #         )
        
    #     # Update model with synchronized parameters
    #     unravel_model_params(self.model, self.cur_worker_param, is_grad=False, operation='copy')

    #     # ============= RESET ACCUMULATORS =============
    #     self.cur_train_num_iters = 0
    #     self.acc_worker_params.zero_()
    #     self.acc_worker_grads.zero_()

    def dist_sagd_train(self):
        # communication
        center_worker_param  = self.acc_worker_params.clone() - self.local_cur_lr * self.acc_worker_grads
        center_worker_param /= self.args.g_comm
        # center_worker_param  = self.cur_worker_param.clone()
        dist.all_reduce_multigpu([center_worker_param], op=torch.distributed.ReduceOp.AVG, async_op=False)
        self.dist_params_tensor_msr.mul_(0.5).add_(center_worker_param, alpha=0.5)

        # calculate newton
        self.newton_point = self.dist_params_tensor.clone()
        self.newton_point_grad = self.dist_params_tensor - center_worker_param

        _last_newton_point = self.newton_point.clone()
        _last_newton_point_grad = self.newton_point_grad.clone()
        uncorrected_step_norm  = (self.newton_point - self.last_newton_point).norm() + 1e-16

        # update newton
        if '++' in self.args.dist_optimizer:
            for i in range(len(self.division_indices)-1):
                # self.time_quasi_newton(i, self.division_indices[i], self.division_indices[i+1], None, None, None, None)
                # self.wolfe_acceleration(i, self.division_indices[i], self.division_indices[i+1], None, None, None, None)
                self.auto_momentum(i, self.division_indices[i], self.division_indices[i+1], None, None, None, None)
        elif '+' in self.args.dist_optimizer:
            for i in range(len(self.division_indices)-1):
                self.bfgs_acceleration(i, self.division_indices[i], self.division_indices[i+1], None, None, None, None)
        else:
            for i in range(len(self.division_indices)-1):
                self.nesterov_acceleration(i, self.division_indices[i], self.division_indices[i+1], None, None, None, None)

        corrected_step_norm = (self.newton_point - self.last_newton_point).norm()
        self.time_prop = (corrected_step_norm / uncorrected_step_norm).item()
        self.last_newton_point = _last_newton_point
        self.last_newton_point_grad = _last_newton_point_grad
        self.last_pred_point = self.newton_point.clone()
        self.last_pred_point_grad = self.newton_point_grad.clone()

        # update each model's parameters
        self.dist_params_tensor = self.newton_point - self.newton_point_grad
        weight_drop_gap = len(self.train_loader.dataset) // (self.args.batch_size * self.args.g_comm)
        if weight_drop_gap == 0 or (self.dist_counter + 1) % weight_drop_gap == 0:
            self.dist_params_tensor = self.dist_params_tensor * (1 - self.args.sp * self.local_cur_lr / self.cur_lr)

        # pulling each model's parameters
        copy_model_params(self.cur_worker_param, self.model)
        for i in range(len(self.division_indices)-1):
            pulling_strength = self.args.c2
            head, tail = self.division_indices[i], self.division_indices[i+1]
            self.cur_worker_param[head:tail].mul_(1 - pulling_strength).add_(self.dist_params_tensor[head:tail], alpha = pulling_strength)
        unravel_model_params(self.model, self.cur_worker_param, is_grad=False, operation='copy')

        self.cur_train_num_iters = 0
        self.acc_worker_params.zero_()
        self.acc_worker_grads.zero_()

    def dist_bbv_train(self):
        copy_model_params(self.dist_params_tensor, self.model)
        cur_worker_param = self.dist_params_tensor.clone()
        dist.all_reduce_multigpu([self.dist_params_tensor], op=torch.distributed.ReduceOp.AVG, async_op=False)
        self.dist_params_tensor_msr.mul_(0.5).add_(self.dist_params_tensor, alpha=0.5)

        if self.last_worker_param is None:
            unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation='mix', model_weight=1-self.args.c2)
            self.last_worker_param = ravel_model_params(self.model, is_grad=False, device=self.device)
            self.cur_train_num_iters = 0; return

        if self.cur_train_num_iters == 0:
            cur_worker_param = self.last_newton_point
            cur_worker_grad  = self.last_newton_point_grad
        else:
            cur_worker_grad = (self.last_worker_param - cur_worker_param) / (self.cur_train_num_iters * self.local_cur_lr)

        if not '+' in self.args.dist_optimizer:
            dist.all_gather_multigpu([self.dist_all_params], [self.last_worker_param], async_op=False)
            dist.all_gather_multigpu([ self.dist_all_grads], [cur_worker_grad], async_op=False)
            all_worker_params = torch.stack(self.dist_all_params)
            all_worker_grads  = torch.stack(self.dist_all_grads)
            center_variable_param = all_worker_params.mean(dim=0)
            center_variable_grad  = all_worker_grads.mean(dim=0)
            for i in range(len(self.division_indices)-1):
                self.space_quasi_newton(i, self.division_indices[i], self.division_indices[i+1], 
                                center_variable_param, center_variable_grad, all_worker_params, all_worker_grads)
            max_center_norm = (center_variable_param - all_worker_params).norm(dim=1).max()
            self.space_prop = ((center_variable_param - self.newton_point).norm() / max_center_norm).item()
            if self.last_newton_point is not None:
                step_norm  = (self.newton_point - self.last_newton_point).norm()
            for i in range(len(self.division_indices)-1):
                self.time_quasi_newton(i, self.division_indices[i], self.division_indices[i+1], 
                                center_variable_param, center_variable_grad, all_worker_params, all_worker_grads)
            self.time_prop = 0
            if self.last_newton_point is not None:
                newton_step_norm = (self.newton_point - self.last_newton_point).norm()
                self.time_prop   = (newton_step_norm / step_norm).item()

        else:
            center_variable_param = self.last_worker_param.clone()
            center_variable_grad  = cur_worker_grad.clone()
            dist.all_reduce_multigpu([center_variable_param], op=torch.distributed.ReduceOp.AVG, async_op=False)
            dist.all_reduce_multigpu([center_variable_grad], op=torch.distributed.ReduceOp.AVG, async_op=False)
            all_worker_params = torch.stack((2 * center_variable_param - self.last_worker_param, self.last_worker_param))
            all_worker_grads  = torch.stack((2 *  center_variable_grad - cur_worker_grad, cur_worker_grad))
            for i in range(len(self.division_indices)-1):
                self.space_quasi_newton(i, self.division_indices[i], self.division_indices[i+1], 
                                center_variable_param, center_variable_grad, all_worker_params, all_worker_grads)
            dist.all_reduce_multigpu([self.newton_point], op=torch.distributed.ReduceOp.AVG, async_op=False)
            dist.all_reduce_multigpu([self.newton_point_grad], op=torch.distributed.ReduceOp.AVG, async_op=False)
            max_center_norm = (center_variable_param - all_worker_params).norm(dim=1).max()
            self.space_prop = ((center_variable_param - self.newton_point).norm() / max_center_norm).item()
            if self.last_newton_point is not None:
                step_norm  = (self.newton_point - self.last_newton_point).norm()
            for i in range(len(self.division_indices)-1):
                self.time_quasi_newton(i, self.division_indices[i], self.division_indices[i+1], 
                                center_variable_param, center_variable_grad, all_worker_params, all_worker_grads)
            if self.last_newton_point is not None:
                newton_step_norm  = (self.newton_point - self.last_newton_point).norm()
                self.time_prop    = (newton_step_norm / step_norm).item()
            else:
                self.time_prop    = 0

        # (1/2) bias update
        cur_optimal_point = self.newton_point - self.local_cur_lr * self.args.g_comm * self.newton_point_grad
        weight_drop_gap   = len(self.train_loader.dataset) // (self.args.batch_size * self.args.g_comm)
        if weight_drop_gap == 0 or (self.dist_counter + 1) % weight_drop_gap == 0:
            cur_optimal_point = cur_optimal_point * (1 - self.args.sp * self.local_cur_lr / self.cur_lr)
        bias_update_step = cur_optimal_point - self.dist_params_tensor
        cur_param_update = bias_update_step + cur_worker_param

        # (2/2) variance update
        if self.args.comm_reinit:
            random_noise = torch.randn_like(cur_param_update) * (cur_param_update - cur_optimal_point)
            cur_param_update = cur_optimal_point + random_noise

        for i in range(len(self.division_indices)-1):
            if '++' in self.args.dist_optimizer:
                pulling_strength = self.args.c2 * (1 + self.args.alpha_bound - self.m_alphas[i])
            else:
                pulling_strength = self.args.c2
            head, tail = self.division_indices[i], self.division_indices[i+1]
            cur_param_update[head:tail].mul_(1 - pulling_strength).add_(cur_optimal_point[head:tail], alpha = pulling_strength)
        unravel_model_params(self.model, cur_param_update, is_grad=False, operation='copy')

        self.last_worker_param  = cur_param_update
        self.dist_params_tensor = cur_optimal_point
        if self.last_newton_point is None:
            self.last_newton_point = self.newton_point.clone()
            self.last_newton_point_grad = self.newton_point_grad.clone()
        else:
            self.last_newton_point.copy_(self.newton_point)
            self.last_newton_point_grad.copy_(self.newton_point_grad)
        self.cur_train_num_iters = 0

    def dist_dataparallel_test(self):
        self.model_center.load_state_dict(self.model.module.state_dict())
        test_loss, test_error = self.local_center_test()
        return test_loss, test_error

    def local_center_test(self):
        ''' test center variable (model) with testing dataset '''
        # # === MODIFYING START ===
        # self.model.train()
        # from torch.func import functional_call, hessian
        # import torch.nn.functional as F

        # # Detach & clone so they aren’t shared with the original module state
        # params  = {k: v.detach().clone().requires_grad_(True)
        #         for k, v in self.model.named_parameters()} 
        # buffers = dict(self.model.named_buffers())     # probably {}

        # def loss_fn(p, b, xb, yb):
        #     logits = functional_call(self.model, (p, b), (xb,))
        #     return F.cross_entropy(logits, yb)                 # scalar !
        
        # for xb, yb in self.test_loader:
        #     xb, yb = xb[:2].to(self.device), yb[:2].to(self.device)
        #     print(xb.shape, y.shape, flush=True)
        #     H = hessian(loss_fn)(params, buffers, xb, yb)      # PyTree

        #     trace_H = sum(b.diagonal().square().sum() for r in H.values() for b in r.values())
        #     print("trace =", trace_H.item())
        #     break                                            # remove break ⇡ if you really want every batch
        # # === MODIFYING END ===

        self.model_center.eval()
        with torch.no_grad():
            # re-run train loader to update statistics information in batch norm layers
            if any([m in self.args.model for m in ('wrn', 'resnet', 'vgg')]):
                self.model_center.train()
                for data, target in self.train_loader:
                    data = data.to(self.device, non_blocking=True)
                    output = self.model_center(data)

            loss, correct = 0, 0
            for data, target in self.test_loader:
                data = data.to(self.device, non_blocking=True)
                target = target.to(self.device, non_blocking=True)
                output = self.model_center(data)
                loss  += self.criterion(output, target).item()
                _, predicted = torch.max(output.data, 1)
                correct += (predicted.to(self.device) == target).sum().item()

        loss = loss/ len(self.test_loader.dataset)
        error = (1 - correct/ self.test_dataset_size)* 100
        return loss, error

    def dist_bbv_test(self):
        # self.dist_buffers_tensor = ravel_model_buffers(self.model, is_grad=False, device=self.device)
        # self.dist_buffers_req = dist.all_reduce_multigpu([self.dist_buffers_tensor], op=torch.distributed.ReduceOp.AVG, async_op=False)
        # unravel_model_buffers(self.model_center, self.dist_buffers_tensor, is_grad=False, operation='copy')

        step_each_worker = self.my_rank + 1 - self.args.world_size // 2
        test_each_worker = self.dist_params_tensor_msr * step_each_worker + self.dist_params_tensor * (1 - step_each_worker)
        unravel_model_params(self.model_center, test_each_worker.view(-1), is_grad=False, operation='copy')
        test_loss, test_error = self.local_center_test()
        return test_loss, test_error

    def dist_sagd_test(self):
        # self.dist_buffers_tensor = ravel_model_buffers(self.model, is_grad=False, device=self.device)
        # self.dist_buffers_req = dist.all_reduce_multigpu([self.dist_buffers_tensor], op=torch.distributed.ReduceOp.AVG, async_op=False)
        # unravel_model_buffers(self.model_center, self.dist_buffers_tensor, is_grad=False, operation='copy')

        unravel_model_params(self.model_center, self.dist_params_tensor_msr, is_grad=False, operation='copy')
        test_loss, test_error = self.local_center_test()
        return test_loss, test_error

    def dist_esam_test(self):
        # self.dist_buffers_tensor = ravel_model_buffers(self.model, is_grad=False, device=self.device)
        # self.dist_buffers_req = dist.all_reduce_multigpu([self.dist_buffers_tensor], op=torch.distributed.ReduceOp.AVG, async_op=False)
        # unravel_model_buffers(self.model_center, self.dist_buffers_tensor, is_grad=False, operation='copy')

        unravel_model_params(self.model_center, self.dist_params_tensor_msr, is_grad=False, operation='copy')
        test_loss, test_error = self.local_center_test()
        return test_loss, test_error

    def dist_train(self):
        ''' distributed training '''
        dist_op = torch.distributed.ReduceOp.AVG if self.args.dist_sampler else torch.distributed.ReduceOp.SUM
        self.dist_epoch.copy_(self.epoch); dist.all_reduce_multigpu([self.dist_epoch], op=dist_op, async_op=False)

        if 'LSGD' in self.args.dist_optimizer:
            self.dist_lsgd_train()
            
        elif 'EASGD' in self.args.dist_optimizer:
            self.dist_easgd_train()

        elif 'BBV' in self.args.dist_optimizer:
            self.dist_bbv_train()

        elif 'SAGD' in self.args.dist_optimizer:
            self.dist_sagd_train()

        elif 'ESAM' in self.args.dist_optimizer:
            self.dist_esam_train()
        
        # if 'CIFAR' in self.args.dataset or 'SVHN' in self.args.dataset:
        #     if self.args.model == 'cnn7':
        #         lr_drops_epochs = 100
        #     elif self.args.model == 'vgg16':
        #         lr_drops_epochs = 100
        #     elif 'resnet' in self.args.model:
        #         lr_drops_epochs = 100
        #     elif 'wrn' in self.args.model:
        #         lr_drops_epochs = 100

        if 'ImageNet' in self.args.dataset:
            lr_drops_epochs = 30
        else:
            lr_drops_epochs = 100
            # lr_drops_epochs = 100 * int(self.args.batch_size) // 128

        self.local_cur_lr = self.cur_lr * (0.1 ** (self.dist_epoch.item() // lr_drops_epochs))
        for param_group in self.local_optimizer.param_groups:
            param_group['lr'] = self.local_cur_lr

    def dist_test(self):
        # distributed testing
        try:
            self.dist_buffers_tensor = ravel_model_buffers(self.model, is_grad=False, device=self.device)
            self.dist_buffers_req = dist.all_reduce_multigpu([self.dist_buffers_tensor], op=torch.distributed.ReduceOp.AVG, async_op=False)
            unravel_model_buffers(self.model_center, self.dist_buffers_tensor, is_grad=False, operation='copy')
        except:
            pass
        
        try:
            if 'LSGD' in self.args.dist_optimizer:
                test_loss, test_error = self.dist_lsgd_test()

            elif 'EASGD' in self.args.dist_optimizer:
                test_loss, test_error = self.dist_easgd_test()

            elif 'BBV' in self.args.dist_optimizer:
                test_loss, test_error = self.dist_bbv_test()

            elif 'SAGD' in self.args.dist_optimizer:
                test_loss, test_error = self.dist_sagd_test()

            elif 'ESAM' in self.args.dist_optimizer:
                test_loss, test_error = self.dist_esam_test()

            elif  'DataParallel' in self.args.dist_optimizer:
                test_loss, test_error = self.dist_dataparallel_test()
        except:
            print('The optimizer is not well-defined.')

        # collect results
        self.dist_error_loss.zero_()
        self.dist_error_loss[self.my_rank][0].copy_(test_loss)
        self.dist_error_loss[self.my_rank][1].copy_(test_error)
        dist.all_reduce_multigpu([self.dist_error_loss], op=torch.distributed.ReduceOp.SUM, async_op=False)
        if self.my_rank % self.args.num_gpus == 0:
            print('\n[epoch: %d | time: %.1fs] (wa: %.1fs) (re: %.1fs) (tr: %.1fs) (di: %.1fs)'\
                %(self.dist_epoch, self.raw_time, self.wait_time, self.read_time, self.local_time, self.dist_time), flush=True)
            if 'BBV' in self.args.dist_optimizer:
                print('  -- M : (sapce:%.1f%%) (time:%.1f%%) (norm:%.1f)'\
                    %(100.*self.space_prop, 100.*self.time_prop, self.dist_params_tensor.norm().item()) )
            elif 'SAGD' in self.args.dist_optimizer:
                print('  -- M : (sapce:%.1f%%) (time:%.1f%%) (norm:%.1f)'\
                    %(100.*self.space_prop, 100.*self.time_prop, self.dist_params_tensor.norm().item()) )
            elif 'ESAM' in self.args.dist_optimizer:
                print('  -- M : (sapce:%.1f%%) (time:%.1f%%) (norm:%.1f)'\
                    %(100.*self.space_prop, 100.*self.time_prop, self.dist_params_tensor.norm().item()) )
            for rank in range(self.args.world_size):
                _test_loss, _test_error = self.dist_error_loss[rank][0].item(), self.dist_error_loss[rank][1].item()
                print('  --', rank, ": [ERROR: {err:.2f}%] | loss: {loss:.3f}".format(loss=_test_loss, err=_test_error))

        return test_loss, test_error