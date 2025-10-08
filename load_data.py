import pandas as pd
import torch

def load_batch_data(file_path):
    file = pd.read_csv(file_path)
    file_data = file['features']

    data = []


    for sample in file_data:
        sample_str = sample.replace('[', '').replace(']', '').replace('(', '').replace(')', '')
        sample_list = sample_str.split(', ')
        data += sample_list

    # print(data)
    for i in range(len(data)):
        data[i] = float(data[i])
    # print(data)

    data = torch.tensor(data).reshape(-1, 3)
    data_mean = data.mean(dim=0)
    data_std = data.std(dim=0)
    batch_tensor = torch.randn(1, 100, 3)

    for sample in file_data:
        sample_str = sample.replace('[', '').replace(']', '').replace('(', '').replace(')', '')
        sample_list = sample_str.split(', ')

        for i in range(len(sample_list)):
            sample_list[i] = float(sample_list[i])

        sample_tensor = torch.tensor(sample_list).reshape(-1, 3)

        sample_tensor = (sample_tensor - data_mean) / data_std

        sample_tensor_fill = torch.zeros((100-sample_tensor.size(0), 3))
        sample_tensor = torch.cat((sample_tensor, sample_tensor_fill), dim=0).unsqueeze(dim=0)
        batch_tensor = torch.cat((batch_tensor, sample_tensor), dim=0).float()
    # print(batch_tensor.size())
    # print(batch_tensor[1:, :, :])
    # print(batch_tensor[1:, :, :].size())

    return batch_tensor[1:, :, :]



def load_label_data(file_path):
    file = pd.read_csv(file_path)
    file_data = file['accuracy']

    label = []
    for c in file_data:
        label.append(float(c)*100) # label = 100 * accuracy

    label = torch.tensor(label)
    # print(label)

    return label

# load_batch_data()
# load_label_data()