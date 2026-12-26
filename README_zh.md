# 知识蒸馏 · PyTorch

[English](README.md) · **简体中文**

在 CIFAR-10 上用 DenseNet 教师网络指导 CNN 学生网络，对比 FitNet 特征迁移和带温度的软目标蒸馏。

[教师模型](model/DenseNet.py)　·　[学生模型与损失](model/CNN.py)　·　[数据读取](data.py)　·　[评估](eval.py)

## 运行对比实验

先检查 [main.py](main.py)。安装匹配的 PyTorch 和 torchvision 后执行 `python -m pip install -r requirements.txt`。默认使用可用的 `cuda:0` 或 CPU，设置 `KD_DEVICE` 可指定设备。CIFAR-10 数据位于 `./data`，各实验读取 [experiments/](experiments/) 相应目录中的 `params.json`。

```bash
python3 main.py --model_dir experiments/base_densenet
python3 main.py --model_dir experiments/base_cnn
python3 main.py --model_dir experiments/cnn_distill
```

蒸馏需要 `experiments/base_densenet/best.pth.tar`。[学生模型默认配置](experiments/cnn_distill/params.json)中的温度为 4。

## 实验准确率

| 时间 | 学生 | 教师 | 蒸馏后 | 方法 | 轮次 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| 2021.3.8.11 | 0.7511 | 0.8194 | 0.7511 | FitNet | 30 | 初始版本 |
| 2021.3.8.13 | 0.8412 | 0.9273 | 0.8600 | FitNet | 30 | 常规版本，教师过拟合 |
| 2021.3.9.09 | 0.8412 | 0.9470 | 0.8667 | FitNet | 30 | 常规 DenseNet |
| 2021.3.9.10 | 0.8412 | 0.9470 | 0.8831 | Softmax-T | 100 | 温度软化输出 |
| 2021.3.9.15 | 0.8412 | 0.9470 | 0.8805 | FitNet | 100 | 增加轮次 |
| 2021.3.9.17 | 0.8650 | 0.9470 | **0.8841** | FitNet | 100 | 改善 CNN 准确率 |
| 2021.3.9.18 | 0.8650 | 0.9470 | 0.8754 | FitNet | 100 | 温度从 20 调整到 4 |

参考 [knowledge-distillation-pytorch](https://github.com/peterliht/knowledge-distillation-pytorch)。[许可协议](LICENSE)
