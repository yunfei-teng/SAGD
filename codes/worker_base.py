import copy
from itertools import accumulate

import torch

from trainee_local import Trainee
from base_tools import *
from dist_tools import *


class WorkerBase(Trainee):
    """Base class for master/worker processes in distributed training."""

    def __init__(self, args, cur_worker, shared_tensor, shared_lock, shared_queue_r, shared_queue_a):
        super().__init__(args)

        # --- environment checks ---
        assert torch.cuda.is_available(), "distributed training requires GPU on all machines"

        # --- shared resources ---
        self.shared_lock = shared_lock
        self.shared_tensor = shared_tensor
        self.shared_queue_r = shared_queue_r
        self.shared_queue_a = shared_queue_a

        # --- identity / ranks ---
        self.my_gpu = cur_worker
        self.my_rank = set_global_rank(args, cur_worker)
        self.cur_worker = cur_worker
        self.world_best_worker = 0
        self.group_best_worker = 0

        # --- device & models ---
        self.device = torch.device(f"cuda:{cur_worker % torch.cuda.device_count()}")
        self.device_name = torch.cuda.get_device_name(self.device)
        self.model = self.model.to(self.device).train()
        self.model_center = copy.deepcopy(self.model).to(self.device).eval()

    # --------------------------------------------------------------------- #
    #                            Introspection                               #
    # --------------------------------------------------------------------- #
    def print_information(self):
        if self.my_rank % self.args.num_gpus == 0:
            print("\n=== Proceeding to main subprocess ===\n")
            print("-- The model has the following params --")
            for name, child in self.model.named_children():
                print(name, child)
            print(
                "The parameter tensor has length of [{:.2e}] and size of [{:.2f}] MB".format(
                    len(self.dist_params_tensor), 32 * (1.25e-7) * len(self.dist_params_tensor)
                )
            )
            print(
                "The number of separations is {}: {}".format(
                    len(self.division_indices) - 1, self.division_indices
                )
            )

    # --------------------------------------------------------------------- #
    #                             Partitioning                               #
    # --------------------------------------------------------------------- #
    def get_division(self):
        """Compute indices for partitioning parameters."""
        self.division_indices = [0]

        if self.args.division == "params":
            self.division_indices += [p.numel() for p in self.model.parameters()]
        elif self.args.division == "children":
            for child in self.model.children():
                self.division_indices += [sum(p.numel() for p in child.parameters())]
        else:  # default: whole model as one chunk
            self.division_indices += [sum(p.numel() for p in self.model.parameters())]

        self.division_indices = sorted(list(accumulate(self.division_indices)))
        self.m_alphas = [0.5 for _ in range(len(self.division_indices) - 1)]
        self.m_betas = [1.0 for _ in range(len(self.division_indices) - 1)]

    # --------------------------------------------------------------------- #
    #                           Buffer Averaging                             #
    # --------------------------------------------------------------------- #
    def average_buffers(self):
        """Average model buffers across ranks (no-grad, safe if no buffers)."""
        try:
            self.dist_buffers_tensor = ravel_model_buffers(self.model, is_grad=False, device=self.device)
            if self.dist_buffers_tensor is None:
                return
            # Reduce in place (AVG) then write back
            import torch.distributed as dist

            dist.all_reduce(self.dist_buffers_tensor, op=dist.ReduceOp.AVG)
            unravel_model_buffers(self.model, self.dist_buffers_tensor, is_grad=False, operation="copy")
        except Exception:
            return

    # --------------------------------------------------------------------- #
    #                         Space Quasi-Newton                             #
    # --------------------------------------------------------------------- #
    def space_quasi_newton(
        self, i, head, tail, center_variable_param, center_variable_grad, all_worker_params, all_worker_grads
    ):
        # (a) space-wise quasi newton
        center_layer_params = center_variable_param[head:tail]
        center_layer_grad = center_variable_grad[head:tail]
        worker_layer_params = all_worker_params[:, head:tail]
        worker_layer_grads = all_worker_grads[:, head:tail]

        layer_oneleft_smooth = worker_layer_grads - center_layer_grad
        layer_oneleft_distance = worker_layer_params - center_layer_params
        proximal_hessian = layer_oneleft_distance.mm(layer_oneleft_distance.t())
        max_center_norm = (worker_layer_params - center_layer_params).norm(dim=1).max() + 1e-16

        grad_scalars = (center_layer_grad * layer_oneleft_distance).sum(dim=1, keepdim=True)
        hessian_scalars = layer_oneleft_distance.mm(layer_oneleft_smooth.t())
        hessian_scalars = 0.5 * (hessian_scalars + hessian_scalars.t()) + 1e-16 * self.iwmatrix

        e_values, e_vectors = torch.linalg.eigh(hessian_scalars)
        hessian_scalars = e_vectors @ torch.diag(e_values.clamp(min=1e-16)) @ e_vectors.T
        hessian_scalars = hessian_scalars + self.args.space_mu * proximal_hessian + self.args.space_la * self.iwmatrix

        layer_newton_step = hessian_scalars.inverse().mm(grad_scalars).t().mm(layer_oneleft_distance)
        self.m_alphas[i] = (layer_newton_step.norm() / max_center_norm).clamp(max=1.0 + self.args.alpha_bound)
        layer_newton_step = (self.m_alphas[i] * max_center_norm) * (
            layer_newton_step / (layer_newton_step.norm() + 1e-16)
        )

        newton_point_layer = (center_layer_params - layer_newton_step).view(-1)
        space_of_workers = worker_layer_params.mm(worker_layer_params.t())
        inv_space_of_workers = (space_of_workers + self.args.space_la * self.iwmatrix).inverse()
        newton_point_coef = inv_space_of_workers.mm(worker_layer_params.mm(newton_point_layer.view(-1, 1)))
        newton_point_coef = newton_point_coef / newton_point_coef.sum()
        newton_point_layer_grad = worker_layer_grads.t().mm(newton_point_coef).view(-1)

        self.newton_point[head:tail].copy_(newton_point_layer)
        self.newton_point_grad[head:tail].copy_(newton_point_layer_grad)

    # --------------------------------------------------------------------- #
    #                          Time Quasi-Newton                             #
    # --------------------------------------------------------------------- #
    def time_quasi_newton(
        self, i, head, tail, center_variable_param, center_variable_grad, all_worker_params, all_worker_grads
    ):
        # (b) time-wise quasi newton
        if self.last_newton_point is None:
            return

        newton_point_layer = self.newton_point[head:tail]
        newton_point_layer_grad = self.newton_point_grad[head:tail]
        last_newton_point_layer = self.last_newton_point[head:tail]
        last_newton_point_layer_grad = self.last_newton_point_grad[head:tail]

        time_newton_point = self.m_betas[i] * newton_point_layer + (1 - self.m_betas[i]) * last_newton_point_layer
        time_newton_point_grad = self.m_betas[i] * newton_point_layer_grad + (1 - self.m_betas[i]) * last_newton_point_layer_grad

        newton_point_step = time_newton_point - last_newton_point_layer
        newton_point_delta = time_newton_point_grad - last_newton_point_layer_grad
        newton_point_step_norm = newton_point_step.norm() + 1e-16

        time_hessian = (newton_point_step * newton_point_delta).sum().clamp(min=0.0)
        time_hessian = time_hessian + self.args.time_mu * newton_point_step_norm.square() + self.args.time_la
        time_gradient = (time_newton_point_grad * newton_point_step).sum()

        layer_time_step = time_gradient / time_hessian * newton_point_step
        time_step_limit = (layer_time_step.norm() / newton_point_step_norm).clamp(max=1.0)
        layer_time_step = (time_step_limit * newton_point_step_norm) * (
            layer_time_step / (layer_time_step.norm() + 1e-16)
        )

        m_beta_scale = (newton_point_step - layer_time_step).norm() / newton_point_step_norm
        self.m_betas[i] = (self.m_betas[i] * m_beta_scale.clamp(min=1 - self.args.beta_bound, max=1 + self.args.beta_bound)).clamp(
            min=0.5, max=2.0
        )

        updated_newton_point = time_newton_point - layer_time_step

        point_stack = torch.stack([newton_point_layer, self.last_newton_point[head:tail]])
        grad_stack = torch.stack([newton_point_layer_grad, self.last_newton_point_grad[head:tail]])
        inv_of_time_space = (point_stack.mm(point_stack.t()) + self.args.time_la * self.iimatrix).inverse()
        time_newton_vect = point_stack.mm(updated_newton_point.view(-1, 1))
        newton_point_coef = inv_of_time_space.mm(time_newton_vect)
        newton_point_coef = newton_point_coef / newton_point_coef.sum()
        updated_newton_point_grad = (grad_stack.t()).mm(newton_point_coef).view(-1)

        self.newton_point[head:tail].copy_(updated_newton_point)
        self.newton_point_grad[head:tail].copy_(updated_newton_point_grad)

    # --------------------------------------------------------------------- #
    #                         BFGS-like Acceleration                         #
    # --------------------------------------------------------------------- #
    def bfgs_acceleration(
        self, i, head, tail, center_variable_param, center_variable_grad, all_worker_params, all_worker_grads
    ):
        if self.last_newton_point is None:
            return

        current_x = self.newton_point[head:tail]
        current_g = self.newton_point_grad[head:tail]
        previous_x = self.last_newton_point[head:tail]
        previous_g = self.last_newton_point_grad[head:tail]

        predicted_x = self.m_betas[i] * current_x + (1 - self.m_betas[i]) * previous_x
        predicted_g = self.m_betas[i] * current_g + (1 - self.m_betas[i]) * previous_g

        predicted_s = predicted_x - previous_x
        predicted_y = predicted_g - previous_g
        norm_predicted_s = predicted_s.norm() + 1e-8
        norm_predicted_y = predicted_y.norm() + 1e-8

        inverse_hessian = (predicted_s * predicted_y).sum() / (norm_predicted_y**2 + 1e-4)
        inverse_hessian = inverse_hessian.clamp(min=0.0).item()
        time_gradient = (predicted_g * (predicted_s / norm_predicted_s)).sum().item()
        momentum_lr = self.args.time_mu * inverse_hessian * time_gradient
        layer_update = -momentum_lr * (predicted_s / norm_predicted_s)

        beta_scale = (predicted_x - previous_x + layer_update).norm() / norm_predicted_s
        self.m_betas[i] = (self.m_betas[i] * beta_scale).clamp(min=1.0, max=1.99).item()

        corrected_x = self.m_betas[i] * current_x + (1 - self.m_betas[i]) * previous_x
        corrected_g = self.m_betas[i] * current_g + (1 - self.m_betas[i]) * previous_g
        self.newton_point[head:tail].copy_(corrected_x)
        self.newton_point_grad[head:tail].copy_(corrected_g)

    # --------------------------------------------------------------------- #
    #                        Nesterov-like Accelerations                     #
    # --------------------------------------------------------------------- #
    def nesterov_acceleration(
        self, i, head, tail, center_variable_param, center_variable_grad, all_worker_params, all_worker_grads
    ):
        if self.last_pred_point_grad is None:
            return

        self.m_betas[i] = 1.9
        current_x = self.newton_point[head:tail]
        current_g = self.newton_point_grad[head:tail]
        previous_x = self.last_newton_point[head:tail]
        previous_g = self.last_newton_point_grad[head:tail]

        corrected_x = self.m_betas[i] * current_x + (1 - self.m_betas[i]) * previous_x
        corrected_g = self.m_betas[i] * current_g + (1 - self.m_betas[i]) * previous_g

        self.newton_point[head:tail].copy_(corrected_x)
        self.newton_point_grad[head:tail].copy_(corrected_g)

    def origin_nesterov_acceleration(
        self, i, head, tail, center_variable_param, center_variable_grad, all_worker_params, all_worker_grads
    ):
        if self.last_newton_point is None:
            return  # Skip if there's no previously stored Newton point

        self.m_betas[i] = 0.9  # self.args.time_mu
        newton_point_layer = self.newton_point[head:tail]
        newton_point_layer_grad = self.newton_point_grad[head:tail]
        last_newton_point_layer = self.last_newton_point[head:tail]
        last_newton_point_layer_grad = self.last_newton_point_grad[head:tail]

        newton_point_step = newton_point_layer - last_newton_point_layer
        newton_point_delta = newton_point_layer_grad - last_newton_point_layer_grad

        updated_newton_point = last_newton_point_layer + (1 + self.m_betas[i]) * newton_point_step
        updated_newton_point_grad = last_newton_point_layer_grad + (1 + self.m_betas[i]) * newton_point_delta

        self.newton_point[head:tail].copy_(updated_newton_point)
        self.newton_point_grad[head:tail].copy_(updated_newton_point_grad)

    # --------------------------------------------------------------------- #
    #                           Auto Momentum                                #
    # --------------------------------------------------------------------- #
    def auto_momentum(
        self, i, head, tail, center_variable_param, center_variable_grad, all_worker_params, all_worker_grads
    ):
        if self.last_pred_point_grad is None:
            return

        def update_beta_scale(damping_mu, predicted_x, previous_x, predicted_g, previous_g, is_reverse=False):
            predicted_s = predicted_x - previous_x
            predicted_y = predicted_g - previous_g
            norm_predicted_s = predicted_s.norm() + 1e-4
            norm_predicted_y = predicted_y.norm() + 1e-4

            inverse_hessian = (predicted_s * predicted_y).sum() / (norm_predicted_y**2 + 1e-4)
            inverse_hessian = inverse_hessian.clamp(min=0.0).item()
            time_gradient = (predicted_g * (predicted_s / norm_predicted_s)).sum().item()
            momentum_lr = damping_mu * inverse_hessian * time_gradient
            diff_update = -momentum_lr * (predicted_s / norm_predicted_s)

            if not is_reverse:
                beta_scale = (predicted_s + diff_update).norm() / norm_predicted_s
            else:
                beta_scale = (predicted_s - 0.1 * diff_update).norm() / norm_predicted_s
            return beta_scale

        # (A) update learning-rate-like scale
        previous_x = self.last_pred_point[head:tail]
        previous_g = self.last_pred_point_grad[head:tail]
        predicted_x = self.newton_point[head:tail]
        predicted_g = self.newton_point_grad[head:tail]

        beta_scale1 = update_beta_scale(self.args.time_mu, predicted_x, previous_x, predicted_g, previous_g, True)
        self.m_betas[i] = self.m_betas[i] * beta_scale1

        # (B) update momentum
        current_x = self.newton_point[head:tail]
        current_g = self.newton_point_grad[head:tail]
        previous_x = self.last_newton_point[head:tail]
        previous_g = self.last_newton_point_grad[head:tail]

        predicted_x = self.m_betas[i] * current_x + (1 - self.m_betas[i]) * previous_x
        predicted_g = self.m_betas[i] * current_g + (1 - self.m_betas[i]) * previous_g

        beta_scale2 = update_beta_scale(self.args.time_mu, predicted_x, previous_x, predicted_g, previous_g, False)
        self.m_betas[i] = self.m_betas[i] * beta_scale2

        # Clamp & apply
        self.m_betas[i] = self.m_betas[i].clamp(min=0.1, max=1.0).item()
        if self.args.time_mu == 0:
            self.m_betas[i] = 1.9

        corrected_x = self.m_betas[i] * current_x + (1 - self.m_betas[i]) * previous_x
        corrected_g = self.m_betas[i] * current_g + (1 - self.m_betas[i]) * previous_g
        self.newton_point[head:tail].copy_(corrected_x)
        self.newton_point_grad[head:tail].copy_(corrected_g)

    # --------------------------------------------------------------------- #
    #                           Wolfe Acceleration                           #
    # --------------------------------------------------------------------- #
    def wolfe_acceleration(
        self, i, head, tail, center_variable_param, center_variable_grad, all_worker_params, all_worker_grads
    ):
        if self.last_newton_point is None:
            return

        newton_point_layer = self.newton_point[head:tail]
        newton_point_layer_grad = self.newton_point_grad[head:tail]
        last_newton_point_layer = self.last_newton_point[head:tail]
        last_newton_point_layer_grad = self.last_newton_point_grad[head:tail]

        time_newton_point = newton_point_layer.clone()
        time_newton_point_grad = newton_point_layer_grad.clone()

        newton_point_step = time_newton_point - last_newton_point_layer
        newton_point_delta = time_newton_point_grad - last_newton_point_layer_grad
        newton_point_step_norm = newton_point_step.norm() + 1e-16

        time_hessian = (newton_point_step * newton_point_delta).sum().clamp(min=0.0)
        time_gradient = (time_newton_point_grad * newton_point_step).sum()

        layer_time_step = (time_gradient.item() / (time_hessian + 1e-16)) * newton_point_step
        time_step_limit = (layer_time_step.norm() / newton_point_step_norm).clamp(max=1.0)
        layer_time_step = (time_step_limit * newton_point_step_norm) * (
            layer_time_step / (layer_time_step.norm() + 1e-16)
        )

        smooth_factor = self.args.time_la
        m_beta_scale = (time_newton_point - layer_time_step - last_newton_point_layer).norm() / newton_point_step_norm
        self.m_betas[i] = (smooth_factor * self.m_betas[i] + (1 - smooth_factor) * m_beta_scale).clamp(min=0.5, max=1.5).item()

        updated_newton_point = last_newton_point_layer + self.m_betas[i] * newton_point_step
        updated_newton_point_grad = last_newton_point_layer_grad + self.m_betas[i] * newton_point_delta

        self.newton_point[head:tail].copy_(updated_newton_point)
        self.newton_point_grad[head:tail].copy_(updated_newton_point_grad)
