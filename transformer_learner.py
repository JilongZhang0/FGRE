import os
import GPUtil
import torch
import torch.nn as nn
from model_analysis import EncoderDecoder, make_model, load_from_file
from train_pre_ana import Batch_Ana_Lds, accuracy_compute, rate, SimpleLossCompute_Ana_Lds
from lds import weighted_mse_loss, prepare_weights
from torch.optim.lr_scheduler import LambdaLR
from load_data import load_batch_data, load_label_data
from prefunc import DummyOptimizer, DummyScheduler
import matplotlib.pyplot as plt


class transformer_trainer():
    def __init__(self):
        super().__init__()
        self.training_epoch = 0
        self.save_path = './'

    def get_model(self, device):
        if self.training_epoch == 0:
            model = make_model(N=1, d_model=3, d_ff=24, h=3, dropout=0.1)
        else:
            file_name = os.path.join(self.save_path, f'checkpoints/model_{self.training_epoch}.pt')
            model = load_from_file(file_path=file_name)

        model.to(device)
        return model

    def _initialize_optimizer(self, model):
        optim = torch.optim.Adam(
            model.parameters(), lr=inner_config["base_lr"], betas=(0.9, 0.98), eps=1e-9
        )
        return optim

    def _load_optimizer_from_epoch(self, model, file_name):
        checkpoint = torch.load(file_name)
        optim_dict = checkpoint['optimizer_state_dict']
        optim = optim = torch.optim.Adam(
            model.parameters(), lr=inner_config["base_lr"], betas=(0.9, 0.98), eps=1e-9
        )
        optim.load_state_dict(optim_dict)
        return optim

    def get_optimizer(self, model):
        if self.training_epoch == 0:
            optim = self._initialize_optimizer(model)
        else:
            file_name = os.path.join(self.save_path, f'checkpoints/model_{self.training_epoch}.pt')
            optim = self._load_optimizer_from_epoch(model, file_name)
        return optim

    def train_epoch(self, data_iter, model, loss_compute, optimizer, scheduler, mode='train', accum_iter=1, nbatches=10):
        total_loss = 0
        total_err_range = 0

        for i, batch in enumerate(data_iter):
            out = model.forward(batch.src, batch.src_mask)
            loss = loss_compute(out, batch.lab, batch.weights)
            err_range = accuracy_compute(out, batch.lab)

            if mode == 'train':
                loss.backward()
                if i % accum_iter == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            total_loss += loss
            total_err_range += err_range
            '''
            if i % 4 == 1 and mode == 'train':
                lr = optimizer.param_groups[0]['lr']
                print(
                    (
                        "Epoch Step: %6d | Loss: %6.2f | Error_Range: %6.2f "
                        + "| Learning Rate: %6.1e"
                    )
                    % (i, loss, err_range, lr)
                )
            '''

            del loss
            del err_range

        print("loss_epoch: ", (total_loss/nbatches).item())
        print("err_range_epoch: ", (total_err_range/nbatches).item())
        return total_loss/nbatches, total_err_range/nbatches

    def save(self, model, optim, epoch):
        save_dict = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optim.save_state_dict(),
        }

        file_name = os.path.join(self.save_path, f'checkpoints/model_{epoch}.pt')
        torch.save(save_dict, file_name)

    def train(self, device, model, nn_type, config, isplt=False):
        print(f"Train worker process using GPU: {device} for training", flush=True)
        torch.cuda.set_device(device)

        label_path = f'../datasets/{nn_type}/5w_error_samples_index.csv'
        data_path = f'../datasets/{nn_type}/5w_error_index.csv'
        label_set = load_label_data(label_path)  # label_set ~ (batch_size) = (10000)
        data_set = load_batch_data(data_path)  # data_set ~ (batch_size, seq_len, 3) = (10000, 100, 3)

        label_set = label_set.cuda(device)
        data_set = data_set.cuda(device)
        # weights_set = prepare_weights(label_set, re_weight='inverse', lds=True)

        """
        Generate Train dataset and Validation dataset
        """
        train_src_set = data_set[:4000]  # train_src_set ~ (8000, 100, 3)
        valid_src_set = data_set[4000:]  # valid_src_set ~ (2000, 100, 3)
        train_lab_set = label_set[:4000]  # train_lab_set ~ (8000)
        valid_lab_set = label_set[4000:]  # valid_lab_set ~ (2000)

        tra_weights = prepare_weights(train_lab_set, re_weight='sqrt_inv', lds=True)
        val_weights = prepare_weights(valid_lab_set, re_weight='sqrt_inv', lds=True)
        tra_weights = tra_weights.cuda(device)
        val_weights = val_weights.cuda(device)
        # tra_weights = weights_set[:8000]
        # val_weights = weights_set[8000:]

        train_src_iter = train_src_set.unsqueeze(0).view(20, -1, 100, 3)  # train_src_iter ~ (nbatches, batch_size, seq_len, d_model)
        valid_src_iter = valid_src_set.unsqueeze(0).view(5, -1, 100, 3)  # valid_src_iter ~ (10, 200, 100, 3)
        train_lab_iter = train_lab_set.unsqueeze(0).view(20, -1)  # train_lab_iter ~ (40, 200) = (nbatches, batch_size)
        valid_lab_iter = valid_lab_set.unsqueeze(0).view(5, -1)  # valid_lab_iter ~ (10, 200) = (nbatches, batch_size)

        tra_weights_iter = tra_weights.unsqueeze(0).view(20, -1)  # train_lab_iter ~ (40, 200)
        val_weights_iter = val_weights.unsqueeze(0).view(5, -1)

        criterion = weighted_mse_loss
        # criterion.cuda(device)
        d_model = 3
        # model = self.get_model(device)
        optim = self.get_optimizer(model)
        lr_scheduler = LambdaLR(
            optimizer=optim,
            lr_lambda=lambda step: rate(
                step, d_model, factor=1, warmup=config["warmup"]
            ),
        )

        loss_epoch_tra = []
        err_range_epoch_tra = []
        loss_epoch_val = []
        err_range_epoch_val = []

        for epoch in range(config["num_epochs"]):
            model.train()
            print(f"[GPU{device}] Epoch {epoch} Training ====", flush=True)
            loss_tra, err_range_tra = self.train_epoch(
                (Batch_Ana_Lds(src=src, lab=lab, weights=weights, pad=0) for src, lab, weights in zip(train_src_iter, train_lab_iter, tra_weights_iter)),
                model,
                SimpleLossCompute_Ana_Lds(criterion),
                optim,
                lr_scheduler,
                mode="train",
                accum_iter=config["accum_iter"],
                nbatches=train_src_iter.size(0)
            )
            loss_epoch_tra.append(loss_tra.item())
            err_range_epoch_tra.append(err_range_tra.item())

            GPUtil.showUtilization()
            torch.cuda.empty_cache()

            print(f"[GPU{device}] Epoch {epoch} Validation ====", flush=True)
            model.eval()
            loss_val, err_range_val = self.train_epoch(
                (Batch_Ana_Lds(src=src, lab=lab, weights=None, pad=0) for src, lab in zip(valid_src_iter, valid_lab_iter)),
                model,
                SimpleLossCompute_Ana_Lds(criterion),
                DummyOptimizer(),
                DummyScheduler(),
                mode="eval",
                nbatches=valid_src_iter.size(0)
            )
            loss_epoch_val.append(loss_val.item())
            err_range_epoch_val.append(err_range_val.item())
            print('loss_val: ', loss_val.item())
            print('err_range_val: ', err_range_val.item())
            torch.cuda.empty_cache()

        test_src = valid_src_set[:30]
        test_lab = valid_lab_set[:30]
        model.eval()
        test_out = model.forward(test_src, (test_src[:, :, 0]!=0).unsqueeze(-2))
        print('test_lab: ', test_lab)
        print('test_out: ', test_out)

        if isplt:
            x = list(range(config['num_epochs']))
            plt.plot(x, loss_epoch_tra)
            plt.xlabel('epoches')
            plt.ylabel('loss')
            plt.title('Loss Function Training')
            plt.savefig(f'./fig/loss_epoch_tra_{nn_type}.png', bbox_inches="tight")
            plt.show()

            # print train err_range to epoch
            plt.plot(x, err_range_epoch_tra)
            plt.xlabel('epoches')
            plt.ylabel('err_range')
            plt.title('Error Range Function Training')
            plt.savefig(f'./fig/err_range_epoch_tra_{nn_type}.png', bbox_inches="tight")
            plt.show()

            # print validation loss to epoch
            plt.plot(x, loss_epoch_val)
            plt.xlabel('epoches')
            plt.ylabel('loss')
            plt.title('Loss Function Validation')
            plt.savefig(f'./fig/loss_epoch_val_{nn_type}.png', bbox_inches="tight")
            plt.show()

            # print validation err_range to epoch
            plt.plot(x, err_range_epoch_val)
            plt.xlabel('epoches')
            plt.ylabel('err_range')
            plt.title('Error Range Function Validation')
            plt.savefig(f'./fig/err_range_epoch_val_{nn_type}.png', bbox_inches="tight")
            plt.show()

            print('epoches:', x)
            print('loss_train:', loss_epoch_tra)
            print('error_range_train:', err_range_epoch_tra)
            print('loss_validation:', loss_epoch_val)
            print('error_range_validation:', err_range_epoch_val)
            print('loss_train_min:', min(loss_epoch_tra), 'loss_train_min_index:',
                  loss_epoch_tra.index(min(loss_epoch_tra)))
            print('loss_val_min:', min(loss_epoch_val), 'loss_val_min_index:',
                  loss_epoch_val.index(min(loss_epoch_val)))
            print('error_range_train_min:', min(err_range_epoch_tra), 'error_range_train_index:',
                  err_range_epoch_tra.index(min(err_range_epoch_tra)))
            print('error_range_val_min:', min(err_range_epoch_val), 'error_range_val_index:',
                  err_range_epoch_val.index(min(err_range_epoch_val)))
        return loss_epoch_tra[-1]


inner_config = {
        "batch_size": 32,
        "distributed": False,
        "num_epochs": 25,
        "accum_iter": 1,
        "base_lr": 1.0,
        "max_padding": 72,
        "warmup": 1000,
        "file_prefix": "analysis_test_",
    }


def inner_loop(device, model, nn_type, config, isplt):
    inner_trainer = transformer_trainer()
    loss = inner_trainer.train(device, model, nn_type, config, isplt=isplt)
    return loss


model = make_model().cuda(1)
inner_loop(1, model, "RNN", inner_config, isplt=True)