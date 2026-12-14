import os
import torch
from tqdm import tqdm
import random


RAW_DATA_DIR = "../Dataset/Raw_Data/"
SAVE_DIR = "../Dataset/VeReMi/Splited_Dataset/"
os.makedirs(SAVE_DIR, exist_ok=True)

classes = list(range(20))
train_data = []
train_labels = []
test_data = []
test_labels = []

# 8:2拆分
for cls in tqdm(classes):
    files = os.listdir(RAW_DATA_DIR)
    target_file = None
    for f in files:
        if f.startswith(f"{cls}_") and f.endswith(".pt"):
            target_file = f
            break
    if target_file is None:
        continue

    dataset = torch.load(os.path.join(RAW_DATA_DIR, target_file), map_location="cpu")

    data = dataset.tensors[0]  # 特征 [N, 200, 10]
    label = dataset.tensors[3]  # 标签 [N, 3]

    indices = list(range(len(data)))
    random.shuffle(indices)
    split = int(len(indices) * 0.8)
    train_idx = indices[:split]
    test_idx = indices[split:]

    train_data.append(data[train_idx])
    train_labels.append(label[train_idx])
    test_data.append(data[test_idx])
    test_labels.append(label[test_idx])

train_data = torch.cat(train_data, dim=0)
train_labels = torch.cat(train_labels, dim=0)
test_data = torch.cat(test_data, dim=0)
test_labels = torch.cat(test_labels, dim=0)


train_data_list = train_data.numpy().tolist()  # [N, 200, 10] -> List
train_labels_list = train_labels.numpy().tolist()  # [N, 3] -> List


test_data_list = test_data.numpy().tolist()
test_labels_list = test_labels.numpy().tolist()

# 保存为 .pt 文件
torch.save(train_data_list, os.path.join(SAVE_DIR, "train_data.pt"))
torch.save(train_labels_list, os.path.join(SAVE_DIR, "train_label.pt"))
torch.save(test_data_list, os.path.join(SAVE_DIR, "test_data.pt"))
torch.save(test_labels_list, os.path.join(SAVE_DIR, "test_label.pt"))

print("训练集数量:", len(train_data_list))
print("测试集数量:", len(test_data_list))