from collections import Counter

import numpy as np
from scipy.ndimage import convolve1d
from utils import get_lds_kernel_window
from load_data import load_label_data

import torch

def prepare_weights(labs, re_weight, max_tgt=100, lds=False, lds_kernel='gaussian', lds_ks=5, lds_sigma=2):
    value_dict = {x: 0 for x in range(max_tgt)}
    for lab in labs:
        value_dict[min(max_tgt-1, int(lab))] += 1
    if re_weight == 'sqrt_inv':
        value_dict = {k: np.sqrt(v) for k, v in value_dict.items()}
    elif re_weight == 'inverse':
        value_dict = {k: np.clip(v, 0, 50000) for k, v in value_dict.items()}
    num_per_lab = [value_dict[min(max_tgt - 1, int(lab))] for lab in labs]
    if not len(num_per_lab) or re_weight == 'none':
        return None
    print('Using re_weight')

    if lds:
        lds_kernel_window = get_lds_kernel_window(lds_kernel, lds_ks, lds_sigma)
        # convolution operation
        smoothed_value = convolve1d(np.asarray([v for _, v in value_dict.items()]), weights=lds_kernel_window, mode='constant')
        num_per_lab = [smoothed_value[min(max_tgt-1, int(lab))] for lab in labs]

    weights = [np.float32(1/x) for x in num_per_lab]
    scaling = len(weights) / np.sum(weights)
    weights = [scaling * x for x in weights]
    weights = torch.tensor(weights)
    return weights



def weighted_mse_loss(pres, labs, weights=None):
    # loss = abs(pres - labs)
    loss = (pres-labs)**2
    # loss = abs(pres-labs)/labs
    # loss = ((pres-labs)/labs)**2
    if weights != None:
        loss *= weights.expand_as(loss)
    loss = torch.mean(loss)
    return loss



# label_set = load_label_data()
# label_set = label_set.cuda(1)
# train_lab_set = label_set[:8000]
#
# tra_weight = prepare_weights(train_lab_set, re_weight='sqrt_inv', lds=True)
# print(tra_weight)


# loss = weighted_mse_loss(pres, labs, weights=weights)


