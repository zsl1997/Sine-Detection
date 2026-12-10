# Sine Detection

Code for **Exposing Lattice-Consistent Generative Traces via Sine-Based Nonlinear Embedding** (AAAI 2027). The detector applies a channel-wise sine embedding to RGB intensities, selects a local crop by structural energy, and classifies it with ResNet-50.

## Environment

- Python 3.11 or 3.12
- **PyTorch > 2.5** and its matching TorchVision version
- An NVIDIA GPU is recommended for training; evaluation can also run on CPU.

Install a matched pair from the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/). For example, the following commands use PyTorch 2.8.0 and TorchVision 0.23.0 with CUDA 12.6:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python sine_detection.py --help
```


## Data preparation

Obtain [GenImage](https://github.com/GenImage-Dataset/GenImage) separately. The commands below use example local paths. Each input directory contains only one class, `nature` (real, label 0) or `ai` (generated, label 1). Nested folders and JPEG, PNG, BMP, and TIFF images are supported. An unreadable image produces an error with its path rather than substituting a different sample.

```text
data/genimage/
  sd14/train/{nature,ai}/      # Stable Diffusion v1.4 training set
  sd14/val/{nature,ai}/        # held-out checkpoint-selection set
  biggan/val/{nature,ai}/      # example test subset
```


## Training

```bash
python sine_detection.py --mode train --model resnet50 \
  --train_real_folder data/genimage/sd14/train/nature \
  --train_fake_folder data/genimage/sd14/train/ai \
  --eval_real_folder data/genimage/sd14/val/nature \
  --eval_fake_folder data/genimage/sd14/val/ai \
  --epochs 30 --batch_size 64 --learning_rate 0.0001 \
  --output_dir runs/genimage
```

Training uses ImageNet initialization, Adam, and binary cross-entropy with logits. The script saves `best.pth` (selected by validation accuracy), `last.pth`, validation metrics, a training-history plot, and a confusion matrix.

## Checkpoints

Download the official weights from [Hugging Face](https://huggingface.co/zsl1997/Sine-Detection/tree/fed77567d72b25caa05567124e590dbb6070e51e). An alternative is the [Baidu Netdisk share](https://pan.baidu.com/s/1B0a9BwvQ7KU3d2OD-K16Wg?pwd=7rmz) (access code: `7rmz`); open `Sine-Detection-GitHub/ckpt` to find the three weights.

Place the downloaded `.pth` files in your local `ckpt/` directory without renaming them. The Hugging Face links below are pinned to the release commit. Use the SHA-256 checksums to verify files from either source.

| Checkpoint | File | Download | SHA-256 |
| --- | --- | --- | --- |
| GenImage | `runs_sine_8_max_patch64_genimage_best.pth` | [Download](https://huggingface.co/zsl1997/Sine-Detection/resolve/fed77567d72b25caa05567124e590dbb6070e51e/runs_sine_8_max_patch64_genimage_best.pth) | `4b86f4961af7fe2417a2a09fceb30433b0c15f1d29ea67cb3abff2e74f461faf` |
| Synthbuster | `runs_sine_8_max_patch64_syn_best.pth` | [Download](https://huggingface.co/zsl1997/Sine-Detection/resolve/fed77567d72b25caa05567124e590dbb6070e51e/runs_sine_8_max_patch64_syn_best.pth) | `b4fec10fe8a0e0898165128f153ff900f5bb568ab3ab5e73dcfca25d16f0462a` |
| WildRF | `runs_sine_8_max_patch64_wildrf_best.pth` | [Download](https://huggingface.co/zsl1997/Sine-Detection/resolve/fed77567d72b25caa05567124e590dbb6070e51e/runs_sine_8_max_patch64_wildrf_best.pth) | `2ff2df280c2bbf2049386ab177286073ef7bf4e1241e0608d031007dfe09e269` |

## Inference and evaluation

```bash
python sine_detection.py --mode eval \
  --model_path ckpt/runs_sine_8_max_patch64_genimage_best.pth \
  --eval_real_folder data/genimage/biggan/val/nature \
  --eval_fake_folder data/genimage/biggan/val/ai \
  --batch_size 64 --output_file runs/eval/biggan.csv
```

Evaluation loads only the supplied checkpoint and does not download ImageNet weights. The command prints accuracy, AP, ROC AUC, and other metrics as JSON. The optional CSV contains the image path, true label, fake probability, and prediction. An image is predicted as generated when its fake probability is strictly greater than 0.5.
