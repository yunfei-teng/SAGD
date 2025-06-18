import torch
import torch.optim as optim

from base_tools import *
from dist_tools import *

class Trainee:
    def __init__(self, args):
        ''' the class for local training and testing '''
        # dataset
        self.args = args
        self.cur_lr = args.lr
        self.train_dataset, self.train_loader, \
            self.test_dataset, self.test_loader = get_data_loader(args)
        self.train_dataset_size = len(self.train_dataset)
        self.train_loader_size  = len(self.train_loader)
        self.test_dataset_size  = len(self.test_dataset)
        self.test_loader_size   = len(self.test_loader)

        # create model and optimizer
        self.model = get_model(args); self.model.train()
        for params in self.model.parameters():
            params.grad = torch.zeros_like(params.data)
        self.criterion = torch.nn.CrossEntropyLoss(reduction='sum')
        self.local_optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.cur_lr,
            weight_decay=args.wd,
            momentum=args.mom,
            nesterov=args.mom > 0
        )

        self.delta_meter      = AverageMeter(running_size=args.avg_size)
        self.delta_loss_meter = AverageMeter(running_size=args.avg_size)
        self.avg_loss_meter   = AverageMeter(running_size=args.avg_size)
        self.avg_err_meter    = AverageMeter(running_size=args.avg_size)
        self.local_delta_loss, self.local_train_loss, self.local_train_error = float('inf'), float('inf'), float('inf')

    def local_batch_train(self, data, target):
        ''' train with mini-batches of training data points '''
        self.local_optimizer.zero_grad()
        m_index = batch_loss = batch_error = 0

        while m_index < self.args.batch_size:
            n_index  = m_index + self.args.train_batch_size
            m_data   = data[m_index:n_index].to(self.device, non_blocking=True)
            m_target = target[m_index:n_index].to(self.device, non_blocking=True)
            m_output = self.model(m_data)
            m_error  = (torch.argmax(m_output.data, dim = 1) != m_target).sum() / self.args.batch_size
            m_loss   = self.criterion(m_output, m_target) / self.args.batch_size
            m_loss.backward()
            with torch.no_grad():
                batch_loss    += m_loss.item()
                batch_error   += m_error.item()
            m_index  = n_index

        copy_model_params(self.cur_worker_param, self.model)
        copy_model_grads(self.cur_worker_grad, self.model)
        # self.cur_worker_grad = self.cur_worker_grad / (self.cur_worker_grad.norm() + 1e-8)

        self.local_optimizer.step()
        return batch_loss, batch_error

    def local_sam_train(self, data, target, rho = 0.1):
        ''' train with sam of training data points '''
        self.local_optimizer.zero_grad()
        m_index = batch_loss = batch_error = 0
        while m_index < self.args.batch_size:
            n_index  = m_index + self.args.train_batch_size
            m_data   = data[m_index:n_index].to(self.device, non_blocking=True)
            m_target = target[m_index:n_index].to(self.device, non_blocking=True)
            m_output = self.model(m_data)
            m_error  = (torch.argmax(m_output.data, dim = 1) != m_target).sum() / self.args.batch_size
            m_loss   = self.criterion(m_output, m_target) / self.args.batch_size
            m_loss.backward()
            with torch.no_grad():
                batch_loss  += m_loss.item()
                batch_error += m_error.item()
            m_index  = n_index

        copy_model_params(self.cur_worker_param, self.model)
        copy_model_grads(self.cur_worker_grad, self.model)
        _scale = 1. / (self.cur_worker_grad.abs() + 1e-4)
        _scale = _scale / (_scale.norm() + 1e-4)

        adv_model_params = self.cur_worker_param + rho * self.cur_worker_grad / (self.cur_worker_grad.norm() + 1e-8)
        unravel_model_params(self.model, adv_model_params, is_grad=False, operation='copy')

        self.local_optimizer.zero_grad()
        m_index = batch_loss = batch_error = 0
        while m_index < self.args.batch_size:
            n_index  = m_index + self.args.train_batch_size
            m_data   = data[m_index:n_index].to(self.device, non_blocking=True)
            m_target = target[m_index:n_index].to(self.device, non_blocking=True)
            m_output = self.model(m_data)
            m_error  = (torch.argmax(m_output.data, dim = 1) != m_target).sum() / self.args.batch_size
            m_loss   = self.criterion(m_output, m_target) / self.args.batch_size
            m_loss.backward()
            with torch.no_grad():
                batch_loss  += m_loss.item()
                batch_error += m_error.item()
            m_index  = n_index
        unravel_model_params(self.model, self.cur_worker_param, is_grad=False, operation='copy')
        self.local_optimizer.step()
        return batch_loss, batch_error