import os
import torch
import torch.nn as nn
import copy
from lds import weighted_mse_loss
from model_analysis import make_model, load_from_file
from transformer_learner import inner_loop, inner_config
from torch.optim.lr_scheduler import LambdaLR
from train_pre_ana import rate
from meta_optim import meta_optim
import matplotlib.pyplot as plt

class meta_trainer():
    def __init__(self):
        super().__init__()
        self.alpha = 0.01
        self.beta = 0.01
        self.meta_loss = []
        self.train_set = ['ResNet18', 'ViT', 'LeNet', 'CNN']
        self.test_set = ['RNN']
        self.criterion = weighted_mse_loss
        self.meta_epoch = 0
        self.save_path = './'
        self.weights = []

    def get_model(self, device, epoch):
        if epoch == 0:
            model = make_model(N=1, d_model=3, d_ff=24, h=3, dropout=0.1)
        else:
            file_name = os.path.join(self.save_path, f'meta_checkpoints/meta_model_{epoch}.pt')
            model = load_from_file(file_path=file_name)

        model.to(device)
        return model

    def save(self, model, optim, epoch):
        save_dict = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optim.save_state_dict(),
        }

        file_name = os.path.join(self.save_path, f'meta_checkpoints/meta_model_{epoch}.pt')
        torch.save(save_dict, file_name)

    def train(self):
        device = 1
        torch.cuda.set_device(device)
        model = self.get_model(device, self.meta_epoch)
        self.weights = list(model.parameters())
        if self.meta_epoch == 0:
            meta_optimizer = meta_optim(model_size=3, factor=1.0, warmup=outer_config["warmup"], optimizer=torch.optim.Adam(self.weights, lr=outer_config["base_lr"], betas=(0.9, 0.98), eps=1e-9))
        else:
            file_name = os.path.join(self.save_path, f'meta_checkpoints/meta_model_{self.meta_epoch}.pt')
            checkpoint = torch.load(file_name)
            optim_dict = checkpoint['optimizer_state_dict']
            meta_optimizer = meta_optim(model_size=3, factor=1.0, warmup=outer_config["warmup"], optimizer=torch.optim.Adam(self.weights, lr=outer_config["base_lr"], betas=(0.9, 0.98), eps=1e-9))
            meta_optimizer.load_state_dict(optim_dict)

        for epoch in range(outer_config["num_epochs"]):
            total_meta_loss = torch.tensor(0.0)
            for task in self.train_set:
                inner_model = copy.copy(model)
                meta_loss = inner_loop(device, inner_model, task, inner_config, isplt=False)
                total_meta_loss += meta_loss
            total_meta_loss.requires_grad_(True)
            meta_grads = torch.autograd.grad(total_meta_loss, self.weights, allow_unused=True)
            for w, g in zip(self.weights, meta_grads):
                w.grad = g
            meta_optimizer.step()
            print("meta_epoch: ", self.meta_epoch)
            print("meta_loss: ", total_meta_loss)

            self.save(model, meta_optimizer, self.meta_epoch)
            self.meta_loss.append(total_meta_loss)
            self.meta_epoch += 1

        print("meta_loss: ", self.meta_loss)
        loss = []
        for i in range(len(self.meta_loss)):
            loss.append(self.meta_loss[i].detach().numpy())
        x = list(range(outer_config['num_epochs']))
        plt.plot(x, loss)
        plt.xlabel('epoches')
        plt.ylabel('meta_loss')
        plt.title('Meta Loss Function Training')
        plt.savefig(f'./fig/meta_loss.png', bbox_inches="tight")
        plt.show()

        min_epoch = self.meta_loss.index(min(self.meta_loss))
        min_model = copy.copy(self.get_model(device, min_epoch))
        inner_loop(device, min_model, self.test_set[0], outer_config, isplt=True)

outer_config = {
        "batch_size": 32,
        "distributed": False,
        "num_epochs": 20,
        "accum_iter": 1,
        "base_lr": 1.0,
        "max_padding": 72,
        "warmup": 1000,
    }

meta_trainer = meta_trainer()
meta_trainer.train()
