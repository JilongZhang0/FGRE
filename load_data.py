import pandas as pd
import torch

"""
Load batch data
"""
# # without nomalization
# def load_batch_data(file_path=r'../pygcn/error_index.csv'):
#     file = pd.read_csv(file_path)
#     file_data = file['features']
#     # file = file_data[:3]
#     batch_data = []
#
#     for sample in file_data:
#         data_str = sample.replace('[', '').replace(']', '').replace('(', '').replace(')', '')
#         data_list = data_str.split(', ')
#         data = []
#         i = 0
#         while i < len(data_list):
#             data.append([int(data_list[i]), int(data_list[i+1]), int(data_list[i+2])])
#             i += 3
#         # data = torch.tensor(data)
#         # data = (data - data.mean(dim=0))/data.std(dim=0)
#         # data = data.tolist()
#         # print(torch.tensor(data).size())
#         for j in range(100-len(data)):
#             data.append([0, 0, 0])
#         batch_data.append(data)
#
#     # is not 100, not equal
#     # print(torch.tensor(batch_data[0]))
#     # print(torch.tensor(batch_data[-1]).size())
#     # print(torch.tensor(batch_data).size())
#     batch_data = torch.tensor(batch_data).float() #batch_data~(batch_size, seq_len, 3)
#     # print(batch_data)
#     return batch_data

# with normalization
def load_batch_data(file_path=r'../datasets/GCN/5w_error_index.csv'):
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
    # print('data_mean:', data_mean, 'data_std:', data_std)
    # print(batch_tensor)

    for sample in file_data:
        sample_str = sample.replace('[', '').replace(']', '').replace('(', '').replace(')', '')
        sample_list = sample_str.split(', ')

        for i in range(len(sample_list)):
            sample_list[i] = float(sample_list[i])

        sample_tensor = torch.tensor(sample_list).reshape(-1, 3)

        # sort sample begin
        sample_list = sample_tensor.tolist()
        sample_list.sort()
        sample_tensor = torch.tensor(sample_list)
        # print(sample_tensor)
        # sort sample end

        sample_tensor = (sample_tensor - data_mean) / data_std

        sample_tensor_fill = torch.zeros((100-sample_tensor.size(0), 3))
        sample_tensor = torch.cat((sample_tensor, sample_tensor_fill), dim=0).unsqueeze(dim=0)
        batch_tensor = torch.cat((batch_tensor, sample_tensor), dim=0).float()
    # print(batch_tensor.size())
    # print(batch_tensor[1:, :, :])
    # print(batch_tensor[1:, :, :].size())

    return batch_tensor[1:, :, :]


"""
Load Accuracy Data, e.g., Load Label Data
"""
def load_label_data(file_path = '../datasets/GCN/5w_error_samples_index.csv'):
    file = pd.read_csv(file_path)
    file_data = file['accuracy']

    label = []
    for c in file_data:
        label.append(float(c)*100) # label = 100 * accuracy

    # print(label[0])
    # print(label[-1])
    # print(len(label))

    label = torch.tensor(label)
    # print(label)

    return label

# load_batch_data()
# load_label_data()