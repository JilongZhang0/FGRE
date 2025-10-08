import os
from os.path import exists
import matplotlib.pyplot as plt
import GPUtil

from prefunc import DummyOptimizer, DummyScheduler
from model_analysis import make_model
from train_pre_ana import rate, TrainState, run_epoch_ana, SimpleLossCompute_Ana, Batch_Ana, Batch_Ana_Lds, run_epoch_ana_lds, SimpleLossCompute_Ana_Lds
from load_data import load_batch_data, load_label_data
from lds import weighted_mse_loss, prepare_weights

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR


"""
Data Set Loading
"""
label_set = load_label_data() # label_set ~ (batch_size) = (10000)
data_set = load_batch_data() # data_set ~ (batch_size, seq_len, 3) = (10000, 100, 3)

label_set = label_set.cuda(1)
data_set = data_set.cuda(1)
# weights_set = prepare_weights(label_set, re_weight='inverse', lds=True)

"""
Generate Train dataset and Validation dataset
"""
train_src_set = data_set[:4000] # train_src_set ~ (8000, 100, 3)
valid_src_set = data_set[4000:] # valid_src_set ~ (2000, 100, 3)
train_lab_set = label_set[:4000] # train_lab_set ~ (8000)
valid_lab_set = label_set[4000:] # valid_lab_set ~ (2000)

tra_weights = prepare_weights(train_lab_set, re_weight='sqrt_inv', lds=True)
val_weights = prepare_weights(valid_lab_set, re_weight='sqrt_inv', lds=True)
print(valid_lab_set)
print(val_weights)
tra_weights = tra_weights.cuda(1)
val_weights = val_weights.cuda(1)
# tra_weights = weights_set[:8000]
# val_weights = weights_set[8000:]

train_src_iter = train_src_set.unsqueeze(0).view(20, -1, 100, 3) # train_src_iter ~ (nbatches, batch_size, seq_len, d_model)
valid_src_iter = valid_src_set.unsqueeze(0).view(5, -1, 100, 3) # valid_src_iter ~ (10, 200, 100, 3)
train_lab_iter = train_lab_set.unsqueeze(0).view(20, -1) # train_lab_iter ~ (40, 200) = (nbatches, batch_size)
valid_lab_iter = valid_lab_set.unsqueeze(0).view(5, -1) # valid_lab_iter ~ (10, 200) = (nbatches, batch_size)

tra_weights_iter = tra_weights.unsqueeze(0).view(20, -1) # train_lab_iter ~ (40, 200)
val_weights_iter = val_weights.unsqueeze(0).view(5, -1)

# train_src_iter = train_src_iter.cuda(1)
# valid_src_iter = valid_src_iter.cuda(1)
# train_lab_iter = train_lab_iter.cuda(1)
# valid_lab_iter = valid_lab_iter.cuda(1)

"""
Training System
"""
def train_worker(
    gpu,
    ngpus_per_node,
    config,
):
    print(f"Train worker process using GPU: {gpu} for training", flush=True)
    torch.cuda.set_device(gpu)

    # pad_idx = vocab_tgt["<blank>"]
    d_model = 3
    model = make_model(N=1, d_model=3, h=3)
    model.cuda(gpu)
    module = model
    is_main_process = True
    criterion =  weighted_mse_loss# (\Sigma(pre-lab)^2)/n
    # criterion = nn.MSELoss() # (\Sigma(pre-lab)^2)/n
    # criterion = LabelSmoothing(size=len(vocab_tgt), padding_idx=pad_idx, smoothing=0.1)
    # criterion.cuda(gpu)

    '''Optimize and lr auto-update'''
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["base_lr"], betas=(0.9, 0.98), eps=1e-9
    )
    lr_scheduler = LambdaLR(
        optimizer=optimizer,
        lr_lambda=lambda step: rate(
            step, d_model, factor=1, warmup=config["warmup"]
        ),
    )
    train_state = TrainState()

    loss_epoch_tra = []
    err_range_epoch_tra = []
    loss_epoch_val = []
    err_range_epoch_val = []

    for epoch in range(config["num_epochs"]):
        model.train()
        print(f"[GPU{gpu}] Epoch {epoch} Training ====", flush=True)
        _, __, train_state = run_epoch_ana_lds(
            (Batch_Ana_Lds(src=src, lab=lab, weights=weights, pad=0) for src, lab, weights in zip(train_src_iter, train_lab_iter, tra_weights_iter)),
            model,
            SimpleLossCompute_Ana_Lds(criterion),
            optimizer,
            lr_scheduler,
            mode="train",
            accum_iter=config["accum_iter"],
            train_state=train_state,
            nbatches=train_src_iter.size(0)
        )

        loss_epoch_tra.append(_.item())
        err_range_epoch_tra.append(__.item())

        GPUtil.showUtilization()
        # if is_main_process:
        #     file_path = "%s%.2d.pth" % (config["file_prefix"], epoch)
        #     torch.save(module.state_dict(), file_path)
        torch.cuda.empty_cache()

        print(f"[GPU{gpu}] Epoch {epoch} Validation ====", flush=True)
        model.eval()
        sloss, err_range, _ = run_epoch_ana_lds(
            (Batch_Ana_Lds(src=src, lab=lab, weights=None, pad=0) for src, lab in zip(valid_src_iter, valid_lab_iter)),
            model,
            SimpleLossCompute_Ana_Lds(criterion),
            DummyOptimizer(),
            DummyScheduler(),
            mode="eval",
            nbatches=valid_src_iter.size(0)
        )
        loss_epoch_val.append(sloss.item())
        err_range_epoch_val.append(err_range.item())
        print('sloss:', sloss.item())
        print('err_ange:', err_range.item())
        torch.cuda.empty_cache()

    test_src = valid_src_set[:30]
    test_lab = valid_lab_set[:30]
    model.eval()
    test_out = model.forward(test_src, (test_src[:, :, 0]!=0).unsqueeze(-2))
    print('test_lab:', test_lab)
    print('test_out:', test_out)


    # print train loss to epoch
    x = list(range(config['num_epochs']))
    plt.plot(x, loss_epoch_tra)
    plt.xlabel('epoches')
    plt.ylabel('loss')
    plt.title('Loss Function Training')
    plt.show()

    # print train err_range to epoch
    plt.plot(x, err_range_epoch_tra)
    plt.xlabel('epoches')
    plt.ylabel('err_range')
    plt.title('Error Range Function Training')
    plt.show()

    # print validation loss to epoch
    plt.plot(x, loss_epoch_val)
    plt.xlabel('epoches')
    plt.ylabel('loss')
    plt.title('Loss Function Validation')
    plt.show()

    # print validation err_range to epoch
    plt.plot(x, err_range_epoch_val)
    plt.xlabel('epoches')
    plt.ylabel('err_range')
    plt.title('Error Range Function Validation')
    plt.show()

    print('epoches:', x)
    print('loss_train:', loss_epoch_tra)
    print('error_range_train:', err_range_epoch_tra)
    print('loss_validation:', loss_epoch_val)
    print('error_range_validation:', err_range_epoch_val)
    print('loss_train_min:', min(loss_epoch_tra), 'loss_train_min_index:', loss_epoch_tra.index(min(loss_epoch_tra)))
    print('loss_val_min:', min(loss_epoch_val), 'loss_val_min_index:', loss_epoch_val.index(min(loss_epoch_val)))
    print('error_range_train_min:', min(err_range_epoch_tra), 'error_range_train_index:', err_range_epoch_tra.index(min(err_range_epoch_tra)))
    print('error_range_val_min:', min(err_range_epoch_val), 'error_range_val_index:', err_range_epoch_val.index(min(err_range_epoch_val)))



    # if is_main_process:
    #     file_path = "%sfinal.pt" % config["file_prefix"]
    #     torch.save(module.state_dict(), file_path)


def train_model(config):
    train_worker(1, 1, config)


# """Train and Load Model"""
# def load_trained_model():
#     config = {
#         "batch_size": 32,
#         "distributed": False,
#         "num_epochs": 8,
#         "accum_iter": 2,
#         "base_lr": 1.0,
#         "max_padding": 72,
#         "warmup": 3000,
#         "file_prefix": "analysis_test_",
#     }
#     model_path = "analysis_test_final.pth"
#     if not exists(model_path):
#         train_model(config)
#
#     model = make_model(N=1, d_model=3, h=1)
#     model.load_state_dict(torch.load("analysis_test_final.pth"))
#     return model
#
#
# model = load_trained_model()
#
# # if is_interactive_notebook():
# #     model = load_trained_model()

"""Train Model Only"""
config = {
        "batch_size": 32,
        "distributed": False,
        "num_epochs": 1000,
        "accum_iter": 2,
        "base_lr": 1.0,
        "max_padding": 72,
        "warmup": 1000,
        "file_prefix": "analysis_test_",
    }

train_model(config)


# """Test Model Only"""
#
# model = make_model(N=1, d_model=3, h=1)
# model.load_state_dict(torch.load("analysis_test_final.pth"))