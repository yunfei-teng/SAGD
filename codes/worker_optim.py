import torch
import torch.distributed as dist

from base_tools import *
from dist_tools import *
from worker_base import WorkerBase


class WorkerOptimizer(WorkerBase):
    """Base class for distributed optimization utilities."""

    def __init__(self, args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a):
        super().__init__(args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a)

        self.answer_dict = {0: "local_train", 1: "dist_train", 2: "terminating"}
        self.optimizer_num = 0
        self.step_counter = []

        # timing / counters
        self.raw_time = 0.0  # raw_time = total_time - test_time
        self.train_time = 0.0
        self.test_time = 0.0

        # distributed scalars
        self.dist_epoch = torch.zeros(1, device=self.device)
        self.dist_factor = torch.zeros(1, device=self.device)

        # gradient cache
        self.cur_worker_grad = None

    def add_local_optimizer(self, local_optimizer):
        # tracks parameter count per param-group (not used downstream, preserved for parity)
        for group in local_optimizer.param_groups:
            _ = sum(p.numel() for p in group["params"])
        self.optimizer_num += 1
        self.step_counter += [0]

    def local_dist_train(self):
        """Local mixing step before any global communication."""
        if "LSAM" in self.args.dist_optimizer:
            if self.cur_worker_grad is not None:
                self.acc_worker_params.add_(self.cur_worker_param)
                self.acc_worker_grads.add_(self.cur_worker_grad)
            p2 = self.args.p2 / self.args.g_comm
            unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation="mix", model_weight=1 - p2)

        elif "SAGD" in self.args.dist_optimizer:
            if self.cur_worker_grad is not None:
                self.acc_worker_params.add_(self.cur_worker_param)
                self.acc_worker_grads.add_(self.cur_worker_grad)
            p2 = self.args.p2 / self.args.g_comm
            unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation="mix", model_weight=1 - p2)

        elif "BBV" in self.args.dist_optimizer:
            p2 = self.args.p2 / self.args.g_comm
            unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation="mix", model_weight=1 - p2)

        elif "LSGD" in self.args.dist_optimizer:
            p1 = self.args.p1 / self.args.l_comm
            p2 = self.args.p2 / self.args.g_comm
            unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation="mix", model_weight=1 - p2)
            if self.args.is_lcomm:
                unravel_model_params(self.model, self.dist_group_params_tensor, is_grad=False, operation="mix", model_weight=1 - p1)

    def worker_request(self):
        """Ask the (local/global) server for next action."""
        self.shared_queue_r.put((self.raw_time, self.dist_epoch.item(), self.my_gpu))
        return self.answer_dict[self.shared_queue_a[self.my_gpu].get()]


class WorkerDistOptim(WorkerOptimizer):
    """Implements specific distributed optimizers and testing helpers."""

    def __init__(self, args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a):
        super().__init__(args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a)

        if cur_worker % args.num_gpus == 0:
            print("\n=== Setting up distributed training environment ===")

        dist.init_process_group(
            rank=self.my_rank,
            world_size=args.world_size,
            backend=args.dist_backend,
            init_method=args.dist_url_wrk,
        )

        if args.dist_sampler:
            self.train_loader = to_dist_train_loader(args, self.train_loader)

        if "DataParallel" in args.dist_optimizer:
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model, device_ids=[self.my_gpu], output_device=self.my_gpu
            )

        # barrier test
        dist_print(args, "--[Barrier] Entering barrier test...")
        dist_dumb_barrier(args, self.device)

        # distributed tensors
        dist_print(args, "--[Variables] Initializing distributed variables")
        self.dist_params_tensor = ravel_model_params(self.model, is_grad=False, device=self.device)
        self.dist_params_req = dist.broadcast_multigpu([self.dist_params_tensor], src=0, async_op=False)
        self.dist_group_params_tensor = self.dist_params_tensor.clone()

        # same model initialization
        self.average_buffers()
        self.get_division()
        self.print_information()

        self.dist_params_tensor_msr = self.dist_params_tensor.clone()
        unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation="copy", model_weight=0.0)

        # counters and buffers
        self.l_comm_counter = 0
        self.g_comm_counter = 0
        self.dist_error_loss = torch.zeros(args.world_size, 2, device=self.device)

        self.cur_worker_param = self.dist_params_tensor.clone()
        self.acc_worker_params = torch.zeros_like(self.dist_params_tensor)
        self.cur_worker_grad = torch.zeros_like(self.dist_params_tensor)
        self.acc_worker_grads = torch.zeros_like(self.dist_params_tensor)

        # group setup and optimizer-specific state
        if "LSGD" in self.args.dist_optimizer:
            self.group_dict = {}
            for i in range(args.num_groups):
                group_ranks = [
                    j for j in range(self.args.cur_group * self.args.num_gpus, (self.args.cur_group + 1) * self.args.num_gpus)
                ]
                self.group_dict[i] = torch.distributed.new_group(group_ranks)

            message_size = 3
            # | rank | lr | metric(loss or delta_loss) |
            self.dist_message_tensor = torch.zeros(message_size, device=self.device)
            self.dist_message_list = [torch.zeros(message_size, device=self.device) for _ in range(args.world_size)]

        elif "BBV" in self.args.dist_optimizer:
            self.last_worker_param = None
            self.newton_point = self.dist_params_tensor.clone()
            self.newton_point_grad = self.dist_params_tensor.clone()
            self.last_newton_point = None
            self.last_newton_point_grad = None
            self.iimatrix = torch.eye(2, device=self.device)
            self.iwmatrix = torch.eye(2 if "+" in self.args.dist_optimizer else self.args.world_size, device=self.device)
            self.dist_all_params = [torch.zeros_like(self.dist_params_tensor) for _ in range(self.args.world_size)]
            self.dist_all_grads = [torch.zeros_like(self.dist_params_tensor) for _ in range(self.args.world_size)]
            self.space_prop = 0.0
            self.time_prop = 0.0

        elif "SAGD" in self.args.dist_optimizer:
            self.momentum_point = self.dist_params_tensor.clone()
            self.newton_point = self.dist_params_tensor.clone()
            self.newton_point_grad = self.dist_params_tensor.clone()
            self.last_newton_point = self.dist_params_tensor + torch.randn_like(self.dist_params_tensor)
            self.last_newton_point_grad = self.last_newton_point - self.dist_params_tensor
            self.last_pred_point = None
            self.last_pred_point_grad = None
            self.space_prop = 0.0
            self.time_prop = 0.0
            self.iimatrix = torch.eye(2, device=self.device)

        elif "LSAM" in self.args.dist_optimizer:
            self.momentum_point = self.dist_params_tensor.clone()
            self.newton_point = self.dist_params_tensor.clone()
            self.newton_point_grad = self.dist_params_tensor.clone()
            self.last_newton_point = self.dist_params_tensor + torch.randn_like(self.dist_params_tensor)
            self.last_newton_point_grad = self.last_newton_point - self.dist_params_tensor
            self.last_pred_point = None
            self.last_pred_point_grad = None
            self.space_prop = 0.0
            self.time_prop = 0.0

    # ------------------------------------------------------------------ #
    #                          LSGD optimizer                             #
    # ------------------------------------------------------------------ #
    def dist_lsgd_train(self):
        # 1) update messages
        self.l_comm_counter += 1
        self.dist_message_tensor[0] = self.my_rank
        self.dist_message_tensor[1] = self.cur_lr
        metric = self.local_delta_loss if self.args.dist_optimizer == "LSGD+" else self.local_train_loss
        self.dist_message_tensor[2] = metric
        self.dist_params_req = dist.all_gather_multigpu([self.dist_message_list], [self.dist_message_tensor], async_op=False)

        # 2) local-group mixing
        if self.args.is_lcomm:
            cur_group_slice = slice(self.args.cur_group * self.args.num_gpus, (self.args.cur_group + 1) * self.args.num_gpus)
            cur_group_message = self.dist_message_list[cur_group_slice]
            l_leader = min(cur_group_message, key=lambda x: x[2].item())
            l_leader_rank = int(l_leader[0].item())
            assert self.args.cur_group * self.args.num_gpus <= l_leader_rank < (self.args.cur_group + 1) * self.args.num_gpus
            self.world_best_worker = l_leader_rank

            if self.my_rank == l_leader_rank:
                copy_model_params(self.dist_group_params_tensor, self.model)

            self.dist_params_req = dist.broadcast_multigpu(
                [self.dist_group_params_tensor],
                src=l_leader_rank,
                group=self.group_dict[self.args.cur_group],
                async_op=False,
            )
            unravel_model_params(self.model, self.dist_group_params_tensor, is_grad=False, operation="mix", model_weight=1 - self.args.c1)

        # 3) global mixing
        gl_prop = int(max(self.args.g_comm // self.args.l_comm, 1))
        if self.l_comm_counter % gl_prop == 0:
            self.g_comm_counter += 1
            g_leader = min(self.dist_message_list, key=lambda x: x[2].item())
            g_leader_rank = int(g_leader[0].item())
            assert 0 <= g_leader_rank < self.args.num_groups * self.args.num_gpus
            self.world_best_worker = g_leader_rank

            if self.my_rank == g_leader_rank:
                copy_model_params(self.dist_params_tensor, self.model)

            self.dist_params_req = dist.broadcast_multigpu([self.dist_params_tensor], src=g_leader_rank, async_op=False)
            unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation="mix", model_weight=1 - self.args.c2)

    def dist_lsgd_test(self):
        if self.args.is_lcomm:
            copy_model_params(self.dist_params_tensor, self.model)
            self.dist_params_req = dist.all_reduce_multigpu(
                [self.dist_params_tensor], group=self.group_dict[self.args.cur_group], async_op=False
            )
            self.dist_params_tensor.div_(self.args.num_gpus)
            unravel_model_params(self.model_center, self.dist_params_tensor, is_grad=False, operation="copy")
            test_loss, test_error = self.local_center_test()
        else:
            copy_model_params(self.dist_params_tensor, self.model)
            self.dist_params_req = dist.all_reduce_multigpu([self.dist_params_tensor], async_op=False)
            self.dist_params_tensor.div_(self.args.world_size)
            unravel_model_params(self.model_center, self.dist_params_tensor, is_grad=False, operation="copy")
            test_loss, test_error = self.local_center_test()
        return test_loss, test_error

    # ------------------------------------------------------------------ #
    #                          EASGD optimizer                            #
    # ------------------------------------------------------------------ #
    def dist_easgd_train(self):
        # step 1: gather params (optionally weighted by running grads)
        self.dist_params_tensor = ravel_model_params(self.model, False, self.device)

        if self.args.dist_optimizer == "ESGD+":
            dist_running_grads = self.running_grads + 1e-8
            self.dist_params_tensor.mul_(dist_running_grads)
            dist.all_reduce_multigpu([dist_running_grads], op=dist.ReduceOp.SUM, async_op=False)
            dist.all_reduce_multigpu([self.dist_params_tensor], op=dist.ReduceOp.SUM, async_op=False)
            self.dist_params_tensor.div_(dist_running_grads)
        else:
            dist.all_reduce_multigpu([self.dist_params_tensor], op=dist.ReduceOp.AVG, async_op=False)

        # step 2: bidirectional pull between master & workers (EASGD eq. (5), (6))
        alpha = self.args.c2 / self.args.world_size
        unravel_model_params(self.model, self.dist_params_tensor_msr, is_grad=False, operation="mix", model_weight=1 - alpha)
        self.dist_params_tensor_msr.mul_(1 - self.args.c2).add_(self.dist_params_tensor, alpha=self.args.c2)

    def dist_easgd_test(self):
        unravel_model_params(self.model_center, self.dist_params_tensor_msr, is_grad=False, operation="copy")
        return self.local_center_test()

    # ------------------------------------------------------------------ #
    #                           ESAM optimizer                            #
    # ------------------------------------------------------------------ #
    def dist_esam_train(self):
        # communication
        center_worker_param = self.acc_worker_params.clone() - self.local_cur_lr * self.acc_worker_grads
        center_worker_param /= self.args.g_comm
        dist.all_reduce_multigpu([center_worker_param], op=dist.ReduceOp.AVG, async_op=False)
        self.dist_params_tensor_msr.mul_(0.5).add_(center_worker_param, alpha=0.5)

        # Newton point & grad
        self.newton_point = self.dist_params_tensor.clone()
        self.newton_point_grad = (self.dist_params_tensor - center_worker_param) / self.local_cur_lr

        _last_newton_point = self.newton_point.clone()
        _last_newton_point_grad = self.newton_point_grad.clone()
        uncorrected_step_norm = (self.newton_point - self.last_newton_point).norm() + 1e-16

        # acceleration
        for i in range(len(self.division_indices) - 1):
            self.nesterov_acceleration(i, self.division_indices[i], self.division_indices[i + 1], None, None, None, None)

        corrected_step_norm = (self.newton_point - self.last_newton_point).norm()
        self.time_prop = (corrected_step_norm / uncorrected_step_norm).item()
        self.last_newton_point = _last_newton_point
        self.last_newton_point_grad = _last_newton_point_grad
        self.last_pred_point = self.newton_point.clone()
        self.last_pred_point_grad = self.newton_point_grad.clone()

        # parameter update
        self.dist_params_tensor = self.newton_point - self.newton_point_grad * self.local_cur_lr
        weight_drop_gap = len(self.train_loader.dataset) // (self.args.batch_size * self.args.g_comm)
        if weight_drop_gap == 0 or (self.dist_counter + 1) % weight_drop_gap == 0:
            self.dist_params_tensor = self.dist_params_tensor * (1 - self.args.sp * self.local_cur_lr / self.cur_lr)

        # pull towards distributed parameters
        copy_model_params(self.cur_worker_param, self.model)
        for i in range(len(self.division_indices) - 1):
            head, tail = self.division_indices[i], self.division_indices[i + 1]
            pulling_strength = self.args.c2
            self.cur_worker_param[head:tail].mul_(1 - pulling_strength).add_(
                self.dist_params_tensor[head:tail], alpha=pulling_strength
            )
        unravel_model_params(self.model, self.cur_worker_param, is_grad=False, operation="copy")

        # reset accumulators
        self.cur_train_num_iters = 0
        self.acc_worker_params.zero_()
        self.acc_worker_grads.zero_()

    # ------------------------------------------------------------------ #
    #                           SAGD optimizer                            #
    # ------------------------------------------------------------------ #
    def dist_sagd_train(self):
        # communication
        center_worker_param = self.acc_worker_params.clone() - self.local_cur_lr * self.acc_worker_grads
        center_worker_param /= self.args.g_comm
        dist.all_reduce_multigpu([center_worker_param], op=dist.ReduceOp.AVG, async_op=False)
        self.dist_params_tensor_msr.mul_(0.5).add_(center_worker_param, alpha=0.5)

        # Newton point & grad
        self.newton_point = self.dist_params_tensor.clone()
        self.newton_point_grad = self.dist_params_tensor - center_worker_param

        _last_newton_point = self.newton_point.clone()
        _last_newton_point_grad = self.newton_point_grad.clone()
        uncorrected_step_norm = (self.newton_point - self.last_newton_point).norm() + 1e-16

        # acceleration variants
        if "++" in self.args.dist_optimizer:
            for i in range(len(self.division_indices) - 1):
                self.auto_momentum(i, self.division_indices[i], self.division_indices[i + 1], None, None, None, None)
        elif "+" in self.args.dist_optimizer:
            for i in range(len(self.division_indices) - 1):
                self.bfgs_acceleration(i, self.division_indices[i], self.division_indices[i + 1], None, None, None, None)
        else:
            for i in range(len(self.division_indices) - 1):
                self.nesterov_acceleration(i, self.division_indices[i], self.division_indices[i + 1], None, None, None, None)

        corrected_step_norm = (self.newton_point - self.last_newton_point).norm()
        self.time_prop = (corrected_step_norm / uncorrected_step_norm).item()
        self.last_newton_point = _last_newton_point
        self.last_newton_point_grad = _last_newton_point_grad
        self.last_pred_point = self.newton_point.clone()
        self.last_pred_point_grad = self.newton_point_grad.clone()

        # parameter update
        self.dist_params_tensor = self.newton_point - self.newton_point_grad
        weight_drop_gap = len(self.train_loader.dataset) // (self.args.batch_size * self.args.g_comm)
        if weight_drop_gap == 0 or (self.dist_counter + 1) % weight_drop_gap == 0:
            self.dist_params_tensor = self.dist_params_tensor * (1 - self.args.sp * self.local_cur_lr / self.cur_lr)

        # pull towards global
        copy_model_params(self.cur_worker_param, self.model)
        for i in range(len(self.division_indices) - 1):
            head, tail = self.division_indices[i], self.division_indices[i + 1]
            pulling_strength = self.args.c2
            self.cur_worker_param[head:tail].mul_(1 - pulling_strength).add_(
                self.dist_params_tensor[head:tail], alpha=pulling_strength
            )
        unravel_model_params(self.model, self.cur_worker_param, is_grad=False, operation="copy")

        # reset accumulators
        self.cur_train_num_iters = 0
        self.acc_worker_params.zero_()
        self.acc_worker_grads.zero_()

    # ------------------------------------------------------------------ #
    #                           BBV optimizer                             #
    # ------------------------------------------------------------------ #
    def dist_bbv_train(self):
        copy_model_params(self.dist_params_tensor, self.model)
        cur_worker_param = self.dist_params_tensor.clone()
        dist.all_reduce_multigpu([self.dist_params_tensor], op=dist.ReduceOp.AVG, async_op=False)
        self.dist_params_tensor_msr.mul_(0.5).add_(self.dist_params_tensor, alpha=0.5)

        if self.last_worker_param is None:
            unravel_model_params(self.model, self.dist_params_tensor, is_grad=False, operation="mix", model_weight=1 - self.args.c2)
            self.last_worker_param = ravel_model_params(self.model, is_grad=False, device=self.device)
            self.cur_train_num_iters = 0
            return

        if self.cur_train_num_iters == 0:
            cur_worker_param = self.last_newton_point
            cur_worker_grad = self.last_newton_point_grad
        else:
            cur_worker_grad = (self.last_worker_param - cur_worker_param) / (self.cur_train_num_iters * self.local_cur_lr)

        if "+" not in self.args.dist_optimizer:
            dist.all_gather_multigpu([self.dist_all_params], [self.last_worker_param], async_op=False)
            dist.all_gather_multigpu([self.dist_all_grads], [cur_worker_grad], async_op=False)
            all_worker_params = torch.stack(self.dist_all_params)
            all_worker_grads = torch.stack(self.dist_all_grads)

            center_variable_param = all_worker_params.mean(dim=0)
            center_variable_grad = all_worker_grads.mean(dim=0)

            for i in range(len(self.division_indices) - 1):
                self.space_quasi_newton(
                    i,
                    self.division_indices[i],
                    self.division_indices[i + 1],
                    center_variable_param,
                    center_variable_grad,
                    all_worker_params,
                    all_worker_grads,
                )

            max_center_norm = (center_variable_param - all_worker_params).norm(dim=1).max()
            self.space_prop = ((center_variable_param - self.newton_point).norm() / max_center_norm).item()

            if self.last_newton_point is not None:
                step_norm = (self.newton_point - self.last_newton_point).norm()

            for i in range(len(self.division_indices) - 1):
                self.time_quasi_newton(
                    i,
                    self.division_indices[i],
                    self.division_indices[i + 1],
                    center_variable_param,
                    center_variable_grad,
                    all_worker_params,
                    all_worker_grads,
                )

            self.time_prop = 0.0
            if self.last_newton_point is not None:
                newton_step_norm = (self.newton_point - self.last_newton_point).norm()
                self.time_prop = (newton_step_norm / step_norm).item()

        else:
            center_variable_param = self.last_worker_param.clone()
            center_variable_grad = cur_worker_grad.clone()
            dist.all_reduce_multigpu([center_variable_param], op=dist.ReduceOp.AVG, async_op=False)
            dist.all_reduce_multigpu([center_variable_grad], op=dist.ReduceOp.AVG, async_op=False)

            all_worker_params = torch.stack((2 * center_variable_param - self.last_worker_param, self.last_worker_param))
            all_worker_grads = torch.stack((2 * center_variable_grad - cur_worker_grad, cur_worker_grad))

            for i in range(len(self.division_indices) - 1):
                self.space_quasi_newton(
                    i,
                    self.division_indices[i],
                    self.division_indices[i + 1],
                    center_variable_param,
                    center_variable_grad,
                    all_worker_params,
                    all_worker_grads,
                )

            dist.all_reduce_multigpu([self.newton_point], op=dist.ReduceOp.AVG, async_op=False)
            dist.all_reduce_multigpu([self.newton_point_grad], op=dist.ReduceOp.AVG, async_op=False)

            max_center_norm = (center_variable_param - all_worker_params).norm(dim=1).max()
            self.space_prop = ((center_variable_param - self.newton_point).norm() / max_center_norm).item()

            if self.last_newton_point is not None:
                step_norm = (self.newton_point - self.last_newton_point).norm()

            for i in range(len(self.division_indices) - 1):
                self.time_quasi_newton(
                    i,
                    self.division_indices[i],
                    self.division_indices[i + 1],
                    center_variable_param,
                    center_variable_grad,
                    all_worker_params,
                    all_worker_grads,
                )

            if self.last_newton_point is not None:
                newton_step_norm = (self.newton_point - self.last_newton_point).norm()
                self.time_prop = (newton_step_norm / step_norm).item()
            else:
                self.time_prop = 0.0

        # (1/2) bias update towards optimum
        cur_optimal_point = self.newton_point - self.local_cur_lr * self.args.g_comm * self.newton_point_grad
        weight_drop_gap = len(self.train_loader.dataset) // (self.args.batch_size * self.args.g_comm)
        if weight_drop_gap == 0 or (self.dist_counter + 1) % weight_drop_gap == 0:
            cur_optimal_point = cur_optimal_point * (1 - self.args.sp * self.local_cur_lr / self.cur_lr)

        bias_update_step = cur_optimal_point - self.dist_params_tensor
        cur_param_update = bias_update_step + cur_worker_param

        # (2/2) variance update (optional reinit)
        if self.args.comm_reinit:
            random_noise = torch.randn_like(cur_param_update) * (cur_param_update - cur_optimal_point)
            cur_param_update = cur_optimal_point + random_noise

        # pull each segment
        for i in range(len(self.division_indices) - 1):
            head, tail = self.division_indices[i], self.division_indices[i + 1]
            pulling_strength = self.args.c2 if "++" not in self.args.dist_optimizer else self.args.c2 * (
                1 + self.args.alpha_bound - self.m_alphas[i]
            )
            cur_param_update[head:tail].mul_(1 - pulling_strength).add_(cur_optimal_point[head:tail], alpha=pulling_strength)

        unravel_model_params(self.model, cur_param_update, is_grad=False, operation="copy")

        # state tracking
        self.last_worker_param = cur_param_update
        self.dist_params_tensor = cur_optimal_point
        if self.last_newton_point is None:
            self.last_newton_point = self.newton_point.clone()
            self.last_newton_point_grad = self.newton_point_grad.clone()
        else:
            self.last_newton_point.copy_(self.newton_point)
            self.last_newton_point_grad.copy_(self.newton_point_grad)
        self.cur_train_num_iters = 0

    # ------------------------------------------------------------------ #
    #                             Testing                                 #
    # ------------------------------------------------------------------ #
    def dist_dataparallel_test(self):
        self.model_center.load_state_dict(self.model.module.state_dict())
        return self.local_center_test()

    def local_center_test(self):
        """Evaluate the center model on the test set (BN stats warmed)."""
        self.model_center.eval()
        with torch.no_grad():
            # warm BatchNorm stats for certain architectures
            if any(m in self.args.model for m in ("wrn", "resnet", "vgg")):
                self.model_center.train()
                for data, _ in self.train_loader:
                    data = data.to(self.device, non_blocking=True)
                    _ = self.model_center(data)

            loss, correct = 0.0, 0
            for data, target in self.test_loader:
                data = data.to(self.device, non_blocking=True)
                target = target.to(self.device, non_blocking=True)
                output = self.model_center(data)
                loss += self.criterion(output, target).item()
                _, pred = torch.max(output.data, 1)
                correct += (pred == target).sum().item()

        loss = loss / len(self.test_loader.dataset)
        error = (1 - correct / self.test_dataset_size) * 100.0
        return loss, error

    def dist_bbv_test(self):
        step_each_worker = self.my_rank + 1 - self.args.world_size // 2
        test_each_worker = self.dist_params_tensor_msr * step_each_worker + self.dist_params_tensor * (1 - step_each_worker)
        unravel_model_params(self.model_center, test_each_worker.view(-1), is_grad=False, operation="copy")
        return self.local_center_test()

    def dist_sagd_test(self):
        unravel_model_params(self.model_center, self.dist_params_tensor_msr, is_grad=False, operation="copy")
        return self.local_center_test()

    def dist_esam_test(self):
        unravel_model_params(self.model_center, self.dist_params_tensor_msr, is_grad=False, operation="copy")
        return self.local_center_test()

    # ------------------------------------------------------------------ #
    #                  Top-level train/test orchestration                 #
    # ------------------------------------------------------------------ #
    def dist_train(self):
        """One distributed training step (route to chosen optimizer)."""
        op = dist.ReduceOp.AVG if self.args.dist_sampler else dist.ReduceOp.SUM
        self.dist_epoch.copy_(self.epoch)
        dist.all_reduce_multigpu([self.dist_epoch], op=op, async_op=False)

        if "LSGD" in self.args.dist_optimizer:
            self.dist_lsgd_train()
        elif "ESGD" in self.args.dist_optimizer:
            self.dist_easgd_train()
        elif "BBV" in self.args.dist_optimizer:
            self.dist_bbv_train()
        elif "SAGD" in self.args.dist_optimizer:
            self.dist_sagd_train()
        elif "LSAM" in self.args.dist_optimizer:
            self.dist_esam_train()

        # LR schedule
        lr_drops_epochs = 30 if "ImageNet" in self.args.dataset else 100
        self.local_cur_lr = self.cur_lr * (0.1 ** (self.dist_epoch.item() // lr_drops_epochs))
        for g in self.local_optimizer.param_groups:
            g["lr"] = self.local_cur_lr

    def dist_test(self):
        """Distributed testing and pretty-print per-rank metrics."""
        # try to sync buffers if available
        try:
            self.dist_buffers_tensor = ravel_model_buffers(self.model, is_grad=False, device=self.device)
            self.dist_buffers_req = dist.all_reduce_multigpu(
                [self.dist_buffers_tensor], op=dist.ReduceOp.AVG, async_op=False
            )
            unravel_model_buffers(self.model_center, self.dist_buffers_tensor, is_grad=False, operation="copy")
        except Exception:
            pass

        # choose test path
        try:
            if "LSGD" in self.args.dist_optimizer:
                test_loss, test_error = self.dist_lsgd_test()
            elif "ESGD" in self.args.dist_optimizer:
                test_loss, test_error = self.dist_easgd_test()
            elif "BBV" in self.args.dist_optimizer:
                test_loss, test_error = self.dist_bbv_test()
            elif "SAGD" in self.args.dist_optimizer:
                test_loss, test_error = self.dist_sagd_test()
            elif "LSAM" in self.args.dist_optimizer:
                test_loss, test_error = self.dist_esam_test()
            elif "DataParallel" in self.args.dist_optimizer:
                test_loss, test_error = self.dist_dataparallel_test()
        except Exception:
            print("The optimizer is not well-defined.")
            raise

        # collect results
        self.dist_error_loss.zero_()
        self.dist_error_loss[self.my_rank][0].copy_(test_loss)
        self.dist_error_loss[self.my_rank][1].copy_(test_error)
        dist.all_reduce_multigpu([self.dist_error_loss], op=dist.ReduceOp.SUM, async_op=False)

        if self.my_rank % self.args.num_gpus == 0:
            print(
                "\n[epoch: %d | time: %.1fs] (wa: %.1fs) (re: %.1fs) (tr: %.1fs) (di: %.1fs)"
                % (self.dist_epoch, self.raw_time, self.wait_time, self.read_time, self.local_time, self.dist_time),
                flush=True,
            )
            if any(k in self.args.dist_optimizer for k in ("BBV", "SAGD", "LSAM")):
                print(
                    "  -- M : (space: %.1f%%) (time: %.1f%%) (norm: %.1f)"
                    % (100.0 * self.space_prop, 100.0 * self.time_prop, self.dist_params_tensor.norm().item())
                )
            for rank in range(self.args.world_size):
                _loss = self.dist_error_loss[rank][0].item()
                _err = self.dist_error_loss[rank][1].item()
                print("  --", rank, ": [ERROR: %.2f%%] | loss: %.3f" % (_err, _loss))

        return test_loss, test_error
