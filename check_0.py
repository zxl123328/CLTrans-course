import torch
import os

# 定义需要检查的20个文件名称列表
file_names = [
    "0_Genuine_dataset.pt",
    "16_GridSybil_dataset.pt",
    "4_RandomPosOffset_dataset.pt",
    "10_Disruptive_dataset.pt",
    "17_DataReplaySybil_dataset.pt",
    "5_ConstSpeed_dataset.pt",
    "11_DataReplay_dataset.pt",
    "18_DoSRandomSybil_dataset.pt",
    "6_ConstSpeedOffset_dataset.pt",
    "12_DelayedMessages_dataset.pt",
    "19_DoSDisruptiveSybil_dataset.pt",
    "7_RandomSpeed_dataset.pt",
    "13_DoS_dataset.pt",
    "1_ConstPos_dataset.pt",
    "8_RandomSpeedOffset_dataset.pt",
    "14_DoSRandom_dataset.pt",
    "2_ConstPosOffset_dataset.pt",
    "9_EventualStop_dataset.pt",
    "15_DoSDisruptive_dataset.pt",
    "3_RandomPos_dataset.pt"
]

# 文件所在的基础路径（根据实际情况调整）
base_path = "./Dataset/Raw_Data/"

# 打印整体标题
print("=" * 80)
print("📊 批量检查20个数据集文件信息")
print("=" * 80)

# 遍历每个文件进行检查
for file_name in file_names:
    file_path = os.path.join(base_path, file_name)

    print(f"\n🔍 检查文件：{file_name}")
    print("-" * 50)

    if not os.path.exists(file_path):
        print("❌ 文件不存在！")
        continue

    # 加载数据集
    ds = torch.load(file_path, map_location="cpu")

    # 输出核心信息
    print(f"总样本数量：{len(ds)}")
    print(f" 样本特征形状：{ds.tensors[0].shape}")
    print(f"Mask 张量形状：{ds.tensors[1].shape}")
    print(f" 序列长度张量形状：{ds.tensors[2].shape}")
    print(f" 标签张量形状：{ds.tensors[3].shape}")

    # 可选：输出单个样本预览（如果需要可以取消注释）
    # if len(ds) > 0:
    #     feat, mask, length, label = ds[0]
    #     print(f"   单个特征 shape：{feat.shape}")
    #     print(f"   单个 mask shape：{mask.shape}")
    #     print(f"   序列长度：{length.item()}")
    #     print(f"   标签内容：{label.tolist()}")

print("\n" + "=" * 80)
print(" 所有文件检查完成")
print("=" * 80)