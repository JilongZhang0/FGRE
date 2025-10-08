import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

import time

"""
Batches and Masks
"""

class Batch_Ana:
    def __init__(self, src, lab, pad):
        # src: source sequence, src~(batch_size, src_seq_len, d_model)
        # lab: label sequence, lab~(batch_size)
        # pad: position filling
        self.src = src # src~(batch_size, src_seq_len, d_model)
        self.src_mask = (src[:, :, 0] != pad).unsqueeze(-2) # src_mask~(batch_size, 1, src_seq_len)
        self.lab = lab # lab~(batch_size)

class Batch_Ana_Lds:
    def __init__(self, src, lab, weights, pad):
        # src: source sequence, src~(batch_size, src_seq_len, d_model)
        # lab: label sequence, lab~(batch_size)
        # pad: position filling
        self.src = src # src~(batch_size, src_seq_len, d_model)
        self.src_mask = (src[:, :, 0] != pad).unsqueeze(-2) # src_mask~(batch_size, 1, src_seq_len)
        self.weights = weights
        self.lab = lab # lab~(batch_size)


"""
Optimizer
"""

def rate(step, model_size, factor, warmup):
    if step == 0:
        step = 1
    return factor * (
        model_size ** (-0.5) * min(step ** (-0.5), step * warmup ** (-1.5))
    )

"""
Loss
"""

def l1_loss(pres, labs):
    loss = abs(pres - labs)
    loss = torch.mean(loss)
    return loss

"""
Training Loop
"""

class SimpleLossCompute_Ana:
    def __init__(self, criterion):
        self.criterion = criterion

    def __call__(self, pre, lab):
        # sloss = self.criterion(torch.log(pre), torch.log(lab)) # sloss = MSELoss(log)
        sloss = self.criterion(pre, lab).cuda()
        # sloss = self.criterion(pre/lab, torch.ones(pre.size()).cuda())
        return sloss

class SimpleLossCompute_Ana_Lds:
    def __init__(self, criterion):
        self.criterion = criterion

    def __call__(self, pre, lab, weights):
        # sloss = self.criterion(torch.log(pre), torch.log(lab)) # sloss = MSELoss(log)
        sloss = self.criterion(pre, lab, weights).cuda()
        # sloss = self.criterion(pre/lab, torch.ones(pre.size()).cuda())
        return sloss

def accuracy_compute(pre, lab):
    # pre, lab ~ (batch_size)
    # err_range = torch.mean((abs(pre-lab))/lab) # relative
    err_range = torch.mean(abs(pre-lab))  # absolute
    return err_range

class TrainState:
    step: int = 0 # Steps in the current epoch
    accum_step: int = 0 # Number of gradient accumulation steps
    samples: int = 0 # total of example used
    tokens: int = 0 # total of tokens processed

def run_epoch_ana(
        data_iter,
        model,
        loss_compute,
        optimizer,
        scheduler,
        mode = 'train',
        accum_iter = 1,
        train_state = TrainState(),
        nbatches = 10,
):
    start = time.time()
    n_accum = 0
    total_loss = 0
    total_err_range = 0

    for i, batch in enumerate(data_iter):
        out = model.forward(batch.src, batch.src_mask)
        loss = loss_compute(out, batch.lab)
        err_range = accuracy_compute(out, batch.lab)

        if mode == 'train':
            loss.backward()
            train_state.step += 1
            train_state.samples += batch.src.shape[0]
            if i % accum_iter == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                n_accum += 1
                train_state.accum_step += 1
            scheduler.step()

        total_loss += loss
        total_err_range += err_range

        if i % 4 == 1 and (mode=='train' or mode == 'train+log'):
            lr = optimizer.param_groups[0]['lr']
            elapsed = time.time() - start
            print(
                (
                    "Epoch Step: %6d | Accumulation Step: %3d | Loss: %6.2f | Error_Range: %6.2f "
                    + "| Sec: %7.1f | Learning Rate: %6.1e"
                )
                % (i, n_accum, loss, err_range, elapsed, lr)
            )
            start = time.time()

        del loss
        del err_range
    print("loss_epoch:", (total_loss/nbatches).item())
    print("err_range_epoch:", (total_err_range/nbatches).item())
    return total_loss / nbatches, total_err_range / nbatches, train_state

def run_epoch_ana_lds(
        data_iter,
        model,
        loss_compute,
        optimizer,
        scheduler,
        mode = 'train',
        accum_iter = 1,
        train_state = TrainState(),
        nbatches = 10,
):
    start = time.time()
    n_accum = 0
    total_loss = 0
    total_err_range = 0

    for i, batch in enumerate(data_iter):
        out = model.forward(batch.src, batch.src_mask)
        loss = loss_compute(out, batch.lab, batch.weights)
        err_range = accuracy_compute(out, batch.lab)

        if mode == 'train':
            loss.backward()
            train_state.step += 1
            train_state.samples += batch.src.shape[0]
            if i % accum_iter == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                n_accum += 1
                train_state.accum_step += 1
            scheduler.step()

        total_loss += loss
        total_err_range += err_range

        if i % 4 == 1 and (mode=='train' or mode == 'train+log'):
            lr = optimizer.param_groups[0]['lr']
            elapsed = time.time() - start
            print(
                (
                    "Epoch Step: %6d | Accumulation Step: %3d | Loss: %6.2f | Error_Range: %6.2f "
                    + "| Sec: %7.1f | Learning Rate: %6.1e"
                )
                % (i, n_accum, loss, err_range, elapsed, lr)
            )
            start = time.time()

        del loss
        del err_range
    print("loss_epoch:", (total_loss/nbatches).item())
    print("err_range_epoch:", (total_err_range/nbatches).item())
    return total_loss / nbatches, total_err_range / nbatches, train_state


def run_epoch_ana_fds(
        data_iter,
        model,
        loss_compute,
        optimizer,
        scheduler,
        mode = 'train',
        accum_iter = 1,
        train_state = TrainState(),
        nbatches = 10,
        epoch = 10,
        config=None,
        data_iter_fds=None
):
    start = time.time()
    n_accum = 0
    total_loss = 0
    total_err_range = 0

    torch.autograd.set_detect_anomaly(True) # open grad check

    for i, batch in enumerate(data_iter):
        if config["fds"] and mode=='train':
            out, _ = model.forward(batch.src, batch.src_mask, batch.lab, epoch)
        else:
            out = model.forward(batch.src, batch.src_mask, batch.lab, epoch)
        loss = loss_compute(out, batch.lab)
        err_range = accuracy_compute(out, batch.lab)

        if mode == 'train':
            loss.backward(retain_graph=True)
            train_state.step += 1
            train_state.samples += batch.src.shape[0]
            if i % accum_iter == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                n_accum += 1
                train_state.accum_step += 1
            scheduler.step()

        total_loss += loss
        total_err_range += err_range

        if i % 4 == 1 and (mode=='train' or mode == 'train+log'):
            lr = optimizer.param_groups[0]['lr']
            elapsed = time.time() - start
            print(
                (
                    "Epoch Step: %6d | Accumulation Step: %3d | Loss: %6.2f | Error_Range: %6.2f "
                    + "| Sec: %7.1f | Learning Rate: %6.1e"
                )
                % (i, n_accum, loss, err_range, elapsed, lr)
            )
            start = time.time()

        del loss
        del err_range

    if mode == 'train' and config["fds"] and epoch >= config["start_update"]:
        print("Create Epoch [{epoch}] features of all training data...")
        # encoding, labels = [], []
        encoding = torch.randn(1, 100, 24).cuda(1)
        labels = torch.randn((1)).cuda(1)
        with torch.no_grad():
            # print(1)
            for batch in tqdm(data_iter_fds):
                print(2)
                outputs, feature = model.forward(batch.src, batch.src_mask, batch.lab, epoch)
                # print(feature)
                # encoding.extend(feature.data.squeeze().cpu().numpy())
                # labels.extend(batch.lab.data.squeeze().cpu().numpy())
                encoding = torch.cat((encoding, feature), dim=0)
                labels = torch.cat((labels, batch.lab), dim=0)
        # print('outputs', outputs)
        # print('feature', feature)
        # print('encoding', encoding)
        # print('labels', labels)
        encoding = encoding[1:, :, :]
        labels = labels[1:]
        # encoding, labels = torch.from_numpy(np.vstack(encoding)).cuda(), torch.from_numpy(np.hstack(labels)).cuda()
        model.FDS.update_last_epoch_stats(epoch)
        print('encoding_size', encoding.size())
        print('labels_size', labels.size())
        model.FDS.update_running_stats(encoding, labels, epoch)

    print("loss_epoch:", (total_loss/nbatches).item())
    print("err_range_epoch:", (total_err_range/nbatches).item())
    return total_loss / nbatches, total_err_range / nbatches, train_state