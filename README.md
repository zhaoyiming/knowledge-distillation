# Knowledge distillation · PyTorch

**English** · [简体中文](README_zh.md)

A DenseNet teacher and a CNN student on CIFAR-10. Compare FitNet feature transfer with temperature-scaled soft targets in PyTorch.

[Teacher](model/DenseNet.py)　·　[Student and losses](model/CNN.py)　·　[Data](data.py)　·　[Evaluation](eval.py)

## Run the comparison

Review [main.py](main.py) before training. Install a matching PyTorch and torchvision pair and run `python -m pip install -r requirements.txt`. The default is `cuda:0` when available or CPU. Set `KD_DEVICE` to override it. The loader uses `./data` for CIFAR-10. Each run reads its own `params.json` under [experiments/](experiments/).

```bash
python3 main.py --model_dir experiments/base_densenet
python3 main.py --model_dir experiments/base_cnn
python3 main.py --model_dir experiments/cnn_distill
```

Distillation expects `experiments/base_densenet/best.pth.tar`. The default [student configuration](experiments/cnn_distill/params.json) sets the temperature to 4.

## Recorded accuracies

| Run | Student | Teacher | Distilled | Loss | Epochs | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| 2021.3.8.11 | 0.7511 | 0.8194 | 0.7511 | FitNet | 30 | Initial run |
| 2021.3.8.13 | 0.8412 | 0.9273 | 0.8600 | FitNet | 30 | Overfitted teacher |
| 2021.3.9.09 | 0.8412 | 0.9470 | 0.8667 | FitNet | 30 | DenseNet baseline |
| 2021.3.9.10 | 0.8412 | 0.9470 | 0.8831 | Softmax-T | 100 | Soft targets |
| 2021.3.9.15 | 0.8412 | 0.9470 | 0.8805 | FitNet | 100 | Longer training |
| 2021.3.9.17 | 0.8650 | 0.9470 | **0.8841** | FitNet | 100 | Stronger student baseline |
| 2021.3.9.18 | 0.8650 | 0.9470 | 0.8754 | FitNet | 100 | Temperature reduced from 20 to 4 |

Inspired by [knowledge-distillation-pytorch](https://github.com/peterliht/knowledge-distillation-pytorch). [License](LICENSE)
