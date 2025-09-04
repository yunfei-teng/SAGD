import torch
import torch.optim as optim

from base_tools import *
from dist_tools import *


class Trainee:
    """Class for local training and testing."""

    def __init__(self, args):
        # dataset
        self.args = args
        self.cur_lr = args.lr
        (
            self.train_dataset,
            self.train_loader,
            self.test_dataset,
            self.test_loader,
        ) = get_data_loader(args)

        self.train_dataset_size = len(self.train_dataset)
        self.train_loader_size = len(self.train_loader)
        self.test_dataset_size = len(self.test_dataset)
        self.test_loader_size = len(self.test_loader)

        # create model and optimizer
        self.model = get_model(args)
        self.model.train()
        for params in self.model.parameters():
            params.grad = torch.zeros_like(params.data)

        self.criterion = torch.nn.CrossEntropyLoss(reduction="sum")
        self.local_optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.cur_lr,
            weight_decay=args.wd,
            momentum=args.mom,
            nesterov=args.mom > 0,
        )

        self.delta_meter = AverageMeter(running_size=args.avg_size)
        self.delta_loss_meter = AverageMeter(running_size=args.avg_size)
        self.avg_loss_meter = AverageMeter(running_size=args.avg_size)
        self.avg_err_meter = AverageMeter(running_size=args.avg_size)

        self.local_delta_loss = float("inf")
        self.local_train_loss = float("inf")
        self.local_train_error = float("inf")

    def local_sgd_train(self, data, target):
        """Train with mini-batches of training data points."""
        self.local_optimizer.zero_grad()
        m_index = 0
        batch_loss = 0.0
        batch_error = 0.0

        while m_index < self.args.batch_size:
            n_index = m_index + self.args.train_batch_size
            m_data = data[m_index:n_index].to(self.device, non_blocking=True)
            m_target = target[m_index:n_index].to(self.device, non_blocking=True)

            m_output = self.model(m_data)
            m_error = (
                (torch.argmax(m_output.data, dim=1) != m_target).sum()
                / self.args.batch_size
            )
            m_loss = self.criterion(m_output, m_target) / self.args.batch_size
            m_loss.backward()

            with torch.no_grad():
                batch_loss += m_loss.item()
                batch_error += m_error.item()

            m_index = n_index

        copy_model_params(self.cur_worker_param, self.model)
        copy_model_grads(self.cur_worker_grad, self.model)
        # self.cur_worker_grad = self.cur_worker_grad / (self.cur_worker_grad.norm() + 1e-8)

        self.local_optimizer.step()
        return batch_loss, batch_error

    def local_sam_train(self, data, target, rho=0.1):
        """Train with SAM on training data points."""
        self.local_optimizer.zero_grad()
        m_index = 0
        batch_loss = 0.0
        batch_error = 0.0

        while m_index < self.args.batch_size:
            n_index = m_index + self.args.train_batch_size
            m_data = data[m_index:n_index].to(self.device, non_blocking=True)
            m_target = target[m_index:n_index].to(self.device, non_blocking=True)

            m_output = self.model(m_data)
            m_error = (
                (torch.argmax(m_output.data, dim=1) != m_target).sum()
                / self.args.batch_size
            )
            m_loss = self.criterion(m_output, m_target) / self.args.batch_size

            if "DataParallel" in self.args.dist_optimizer:
                with self.model.no_sync():
                    m_loss.backward()
            else:
                m_loss.backward()

            with torch.no_grad():
                batch_loss += m_loss.item()
                batch_error += m_error.item()

            m_index = n_index

        copy_model_params(self.cur_worker_param, self.model)
        copy_model_grads(self.cur_worker_grad, self.model)

        adv_model_params = (
            self.cur_worker_param
            + rho * self.cur_worker_grad / (self.cur_worker_grad.norm() + 1e-8)
        )
        unravel_model_params(
            self.model, adv_model_params, is_grad=False, operation="copy"
        )

        self.local_optimizer.zero_grad()
        m_index = 0
        batch_loss = 0.0
        batch_error = 0.0

        while m_index < self.args.batch_size:
            n_index = m_index + self.args.train_batch_size
            m_data = data[m_index:n_index].to(self.device, non_blocking=True)
            m_target = target[m_index:n_index].to(self.device, non_blocking=True)

            m_output = self.model(m_data)
            m_error = (
                (torch.argmax(m_output.data, dim=1) != m_target).sum()
                / self.args.batch_size
            )
            m_loss = self.criterion(m_output, m_target) / self.args.batch_size
            m_loss.backward()

            with torch.no_grad():
                batch_loss += m_loss.item()
                batch_error += m_error.item()

            m_index = n_index

        unravel_model_params(
            self.model, self.cur_worker_param, is_grad=False, operation="copy"
        )
        self.local_optimizer.step()
        return batch_loss, batch_error

    def local_minimax_train(self, data, target, rho_max=0.1, rho_min=0.0):
        """Train with mini-max training data points."""
        self.local_optimizer.zero_grad()
        m_index = 0
        batch_loss = 0.0
        batch_error = 0.0

        while m_index < self.args.batch_size:
            n_index = m_index + self.args.train_batch_size
            m_data = data[m_index:n_index].to(self.device, non_blocking=True)
            m_target = target[m_index:n_index].to(self.device, non_blocking=True)

            m_output = self.model(m_data)
            m_error = (
                (torch.argmax(m_output.data, dim=1) != m_target).sum()
                / self.args.batch_size
            )
            m_loss = self.criterion(m_output, m_target) / self.args.batch_size
            m_loss.backward()

            with torch.no_grad():
                batch_loss += m_loss.item()
                batch_error += m_error.item()

            m_index = n_index

        copy_model_params(self.cur_worker_param, self.model)
        copy_model_grads(self.cur_worker_grad, self.model)

        adv_model_params = (
            self.cur_worker_param
            + rho_max * self.cur_worker_grad / (self.cur_worker_grad.norm() + 1e-8)
        )
        unravel_model_params(
            self.model, adv_model_params, is_grad=False, operation="copy"
        )

        self.local_optimizer.zero_grad()
        m_index = 0
        batch_loss = 0.0
        batch_error = 0.0

        while m_index < self.args.batch_size:
            n_index = m_index + self.args.train_batch_size
            m_data = data[m_index:n_index].to(self.device, non_blocking=True)
            m_target = target[m_index:n_index].to(self.device, non_blocking=True)

            m_output = self.model(m_data)
            m_error = (
                (torch.argmax(m_output.data, dim=1) != m_target).sum()
                / self.args.batch_size
            )
            m_loss = self.criterion(m_output, m_target) / self.args.batch_size
            m_loss.backward()

            with torch.no_grad():
                batch_loss += m_loss.item()
                batch_error += m_error.item()

            m_index = n_index

        adv_worker_grad = self.cur_worker_grad.clone()
        copy_model_grads(adv_worker_grad, self.model)
        unravel_model_params(
            self.model, self.cur_worker_param, is_grad=False, operation="copy"
        )
        self.local_optimizer.step()

        # Hessian update
        s = adv_model_params - self.cur_worker_param
        y = adv_worker_grad - self.cur_worker_grad
        line_hessian = (s * y).sum() / (s.norm() ** 2 + 1e-8)

        if line_hessian > 1e-4:
            pred_step = self.cur_worker_grad / line_hessian
            step_size = min(rho_min, pred_step.norm().item())
        else:
            pred_step = self.cur_worker_grad
            step_size = rho_min

        pred_mom = step_size / rho_max
        pre_point = (1 + pred_mom) * self.cur_worker_param - pred_mom * adv_model_params
        pre_grad = (1 + pred_mom) * self.cur_worker_grad - pred_mom * adv_worker_grad

        self.cur_worker_param.copy_(pre_point)
        self.cur_worker_grad.copy_(pre_grad)

        return batch_loss, batch_error
