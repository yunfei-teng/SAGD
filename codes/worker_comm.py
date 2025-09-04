import os
import time

import torch
import torch.distributed as dist

from base_tools import *
from dist_tools import *
from worker_base import WorkerBase


class WorkerComm(WorkerBase):
    """Sub-worker communication and bookkeeping."""

    def __init__(self, args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a):
        super().__init__(args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a)

        # time accounting
        self.wait_time, self.wait_counter = 0.0, 1  # request/response wait
        self.read_time, self.read_counter = 0.0, 1  # data loading
        self.local_time, self.local_counter = 0.0, 1  # local training
        self.dist_time, self.dist_counter = 0.0, 1  # distributed training
        self.cur_train_num_iters = 0
        self.local_train_num_iters = 0
        self.dist_train_num_iter = 0
        self.last_saved_epoch = 0

        # scratch tensors
        self.head_params = ravel_model_params(self.model, False, self.device)
        self.tail_params = ravel_model_params(self.model, False, self.device)
        self.vanilla_grads = torch.zeros_like(self.head_params)
        self.running_grads = torch.zeros_like(self.head_params)

    # ------------------------------------------------------------------ #
    #                         Local training step                         #
    # ------------------------------------------------------------------ #
    def comm_local_train(self, data, target, batch_begin):
        dist.barrier()

        self.cur_train_num_iters += 1
        self.local_train_num_iters += 1

        self.read_time += time.time() - batch_begin
        self.read_counter += 1

        # local training
        self.local_counter += 1
        copy_model_params(self.head_params, self.model)

        if "SAM" not in self.args.dist_optimizer:
            batch_loss, batch_error = self.local_sgd_train(data, target)
        else:
            batch_loss, batch_error = self.local_sam_train(data, target)

        self.avg_loss_meter.update(batch_loss)
        self.avg_err_meter.update(100.0 * batch_error)

        self.local_dist_train()

        copy_model_params(self.tail_params, self.model)
        copy_model_grads(self.vanilla_grads, self.model)
        self.running_grads.mul_(0.9).add_(self.vanilla_grads.square(), alpha=0.1)

        delta_loss = (self.vanilla_grads * (self.tail_params - self.head_params)).sum().item()
        self.delta_loss_meter.update(delta_loss)

        self.local_delta_loss = self.delta_loss_meter.running_avg
        self.local_train_loss = self.avg_loss_meter.running_avg
        self.local_train_error = self.avg_err_meter.running_avg

        self.local_time += time.time() - batch_begin
        self.train_time += time.time() - batch_begin

    # ------------------------------------------------------------------ #
    #                      Distributed training step                      #
    # ------------------------------------------------------------------ #
    def comm_dist_train(self, batch_idx, batch_begin):
        self.dist_train()

        denom = max(1, self.local_train_num_iters)
        if batch_idx % max(1, (16 // max(1, self.args.g_comm))) == 0 and self.my_rank == self.world_best_worker:
            ten_iteration_time1 = 10 * self.raw_time / denom
            ten_iteration_time2 = 10 * self.train_time / denom

            info = (
                f"\n[Epoch: {self.epoch} | {batch_idx * self.args.batch_size}/"
                f"{len(self.train_loader.dataset)} "
                f"({100.0 * batch_idx * self.args.batch_size / len(self.train_loader.dataset):.1f}%)] "
                f"[Loss: {self.local_train_loss:.2f}] [Error: {self.local_train_error:.2f}%] "
                f"[Alpha: {sum(self.m_alphas)/len(self.m_alphas):.3f}] "
                f"[Beta: {sum(self.m_betas)/len(self.m_betas):.3f}]"
            )
            info += f"\n\t --- Current elapsed time: {self.raw_time:.3f} / {self.train_time:.3f}"
            info += f"\n\t --- Avg 10 iters time: {ten_iteration_time1:.3f} / {ten_iteration_time2:.3f}"
            print(info)

        self.dist_counter += 1
        self.dist_train_num_iter += 1
        self.dist_time += time.time() - batch_begin
        self.train_time += time.time() - batch_begin

    # ------------------------------------------------------------------ #
    #                                Test                                #
    # ------------------------------------------------------------------ #
    def comm_dist_test(self, comm_iters):
        test_begin = time.time()
        test_loss, test_error = self.dist_test()

        # append current status to CSV
        # (train_time is slightly shorter than actual because the last dist step's time isn't yet included)
        with open(self.file_name, "a") as f:
            _text = (
                f"\n{self.dist_epoch},{self.my_rank},{self.raw_time:.3f},{self.train_time:.3f},"
                f"{self.world_best_worker},{self.local_train_num_iters},"
                f"{comm_iters * self.dist_train_num_iter},{self.local_cur_lr:.3f},{self.cur_lr:.3f},"
                f"{self.dist_params_tensor_msr.norm().item():.3f},{self.local_train_loss:.5f},"
                f"{self.local_train_error:.5f},{test_loss:.5f},{test_error:.5f},"
            )

            if any(k in self.args.dist_optimizer for k in ("BBV", "SAGD", "LSAM")):
                _text += (
                    f"({self.space_prop:.3f},{self.time_prop:.3f},"
                    f"{sum(self.m_alphas)/len(self.m_alphas):.3f},"
                    f"{sum(self.m_betas)/len(self.m_betas):.3f}),"
                )

            f.write(_text)

        self.save_checkpoint(comm_iters)

        # statistics for local and distributed training (rank-0 per group)
        if self.my_rank % self.args.num_gpus == 0:
            total_time = (self.dist_time + self.local_time) / 100.0
            print(
                "  --waiting takes ({:.3f}/{:.3f}) [{:.3f}%]".format(
                    self.wait_time, self.wait_time / self.wait_counter, self.wait_time / total_time
                )
            )
            print(
                "  --reading data takes ({:.3f}/{:.3f}) [{:.3f}%]".format(
                    self.read_time, self.read_time / self.read_counter, self.read_time / total_time
                )
            )
            print(
                "  --local training takes ({:.3f}/{:.3f}) [{:.3f}%]".format(
                    self.local_time, self.local_time / self.local_counter, self.local_time / total_time
                )
            )
            print(
                "  --distributed training takes ({:.3f}/{:.3f}) [{:.3f}%]".format(
                    self.dist_time, self.dist_time / self.dist_counter, self.dist_time / total_time
                )
            )

        # add test time
        dist_dumb_barrier(self.args, self.device)
        self.test_time += time.time() - test_begin

    # ------------------------------------------------------------------ #
    #                            Summaries                                #
    # ------------------------------------------------------------------ #
    def write_summary_head(self):
        dist_dumb_barrier(self.args, self.device)
        print(f"== [Group {self.args.cur_group}: GPU {self.cur_worker}] is running ==")

        exp_dir = os.path.join(self.args.checkpoints_dir, self.args.exp_name)
        self.file_name = os.path.join(exp_dir, "messages.csv")

        csv_fields = (
            "epoch,rank,raw_time,train_time,best_worker,local_iters,world_iters,"
            "local_lr,dist_lr,model_norm,train_loss,train_error,test_loss,test_error,"
        )
        if any(k in self.args.dist_optimizer for k in ("BBV", "SAGD", "LSAM")):
            csv_fields += "space,time,alpha,beta"

        with open(self.file_name, "w") as f:
            f.write(csv_fields)

    def write_summary_tail(self):
        summary = []
        summary.append(f"\n[WORKER: {self.my_rank}: Distributed Training Summary]")
        summary.append(f"\n--total training time: {self.raw_time:.8f}")
        summary.append(f"\n--stochastic optimization time: {self.local_time:.8f}")
        summary.append(f"\n--distributed optimization time: {self.dist_time:.8f}")
        summary.append(f"\n--number of iterations: {self.local_train_num_iters}")
        summary.append(f"\n--total number of distributed optimizations: {self.dist_train_num_iter}")

        summary_text = "".join(summary)
        print(summary_text)

        expr_dir = os.path.join(self.args.checkpoints_dir, self.args.exp_name)
        with open(os.path.join(expr_dir, "args.txt"), "a") as f:
            f.write(summary_text + "\n")

    # ------------------------------------------------------------------ #
    #                           Checkpointing                             #
    # ------------------------------------------------------------------ #
    def save_checkpoint(self, comm_iters):
        dist_num_epochs = self.dist_epoch.item() // self.args.world_size + 1

        # only save on multiples of checkpoint interval
        if dist_num_epochs % self.args.check_point_epochs != 0:
            return
        # avoid duplicate saves for the same epoch
        if self.last_saved_epoch == dist_num_epochs:
            return

        self.last_saved_epoch = dist_num_epochs

        expr_dir = os.path.join(self.args.checkpoints_dir, self.args.exp_name)
        state = {
            "time": self.train_time,
            "epoch": self.epoch,
            "dist_epoch": dist_num_epochs,
            "exp_name": self.args.exp_name,
            "worker": f"{self.my_rank}/{self.args.world_size}",
            "leader": self.dist_params_tensor,
            "iters": self.dist_train_num_iter * comm_iters,
            "state_dict": self.model.state_dict(),
            "optimizer": self.local_optimizer.state_dict(),
        }
        torch.save(state, os.path.join(expr_dir, f"checkpoint-w{self.my_rank}-e{dist_num_epochs}.pt"))
        print(f"== saved checkpoint to {expr_dir} ==")