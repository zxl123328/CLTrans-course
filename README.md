# CLTransformer 车联网异常行为检测

本研究基于车辆基本安全消息（BSM）序列的异常行为分类。模型使用 Transformer 编码车辆消息序列，并通过困难样本的预测一致性约束辅助训练。分类任务包含正常行为和 19 类异常行为。


## 数据来源与运行准备

数据来自 [VeReMi Extension](https://veremi-dataset.github.io/veremi-extension) 公开仿真数据集。下载后，根据原始数据的目录结构选择预处理脚本，并将脚本中的 `path0` 改为实际数据路径。两个预处理脚本应根据各自适用的输入结构选择使用。仓库提供源码，数据、训练产物和模型权重需在本地准备。

在项目根目录执行以下命令安装依赖。训练时需准备与本机环境兼容的 PyTorch 和 CUDA。

```powershell
python -m pip install -r requirements.txt
```

从项目根目录运行选定的预处理脚本之前，先创建 `Dataset/Raw_Data/`，并将各类别的预处理产物放入该目录。然后进入 `CLTransformer/` 运行 `python split_train_test.py`。主训练脚本默认读取项目根目录下的 `Dataset/VeReMi/Splited_Dataset/`，其中应包含 `train_data.pt`、`train_label.pt`、`test_data.pt`、`test_label.pt` 和由 `CLTransformer/AckType.txt` 复制的同名标签文件。

准备好数据后，在内层 `CLTransformer/` 中启动源码所提供的主训练入口。以下为 PowerShell 示例，起始位置是项目根目录。

```powershell
$env:PYTHONPATH = (Get-Location).Path
Set-Location .\CLTransformer
python CL_main.py
```
