# UMLF

## A Unified Multitemporal Learning Framework for Semantic Change Detection in Remote Sensing Images

[![Paper](https://img.shields.io/badge/IEEE%20TGRS-Paper-00629B.svg)](https://ieeexplore.ieee.org/document/11602115)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13.0-EE4C2C.svg)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB.svg)](https://www.python.org/)

This repository contains the official PyTorch implementation of **“A Unified Multitemporal Learning Framework for Semantic Change Detection in Remote Sensing Images,”** published in *IEEE Transactions on Geoscience and Remote Sensing* (TGRS), 2026.

**Paper:** [IEEE Xplore](https://ieeexplore.ieee.org/document/11602115) · [DOI: 10.1109/TGRS.2026.3711874](https://doi.org/10.1109/TGRS.2026.3711874)

[**Installation**](#installation) · [**Data and Weights**](#datasets-and-model-weights) · [**Training**](#model-training) · [**Inference**](#inference) · [**Citation**](#citation)

## Repository Structure

```text
UMLF/
├── Vmamba/
│   ├── changedetection/
│   │   ├── configs/                 # VMamba model configurations
│   │   ├── datasets/                # Three- and six-temporal data loaders
│   │   ├── models/                  # UMLF modules for three temporal phases
│   │   ├── six_models/              # UMLF modules for six temporal phases
│   │   ├── script/                  # Training and inference entry points
│   │   └── utils_func/              # Losses, metrics, and evaluation utilities
│   ├── classification/              # VMamba backbone implementation
│   ├── kernels/selective_scan/      # CUDA selective-scan operators
│   ├── pretrained_weight/           # Place VMamba encoder weights here
│   └── results/                     # Default inference output directory
├── modelcard.sh                     # Reference VMamba environment commands
├── README.md
└── requirements.txt
```

The main code for this project is under [`Vmamba/changedetection`](Vmamba/changedetection).

## Installation

The code is intended for **Linux with an NVIDIA GPU**. It has not been tested on other operating systems. The bundled selective-scan extension requires a CUDA toolkit with `nvcc`, and its build script requires CUDA 11.6 or newer.

The following environment follows the VMamba setup used by this project and the installation procedures documented by ChangeMamba and `pytorch_wavelets`.

### Step 1: Get the code

Clone or download this repository, then enter its root directory:

```bash
cd UMLF
```

### Step 2: Create the environment

```bash
conda create -n umlf python=3.10 -y
conda activate umlf

pip install torch==1.13.0 torchvision==0.14.0 torchaudio==0.13.0 \
  --extra-index-url https://download.pytorch.org/whl/cu117
```

### Step 3: Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install `pytorch_wavelets` from source

Following the installation method recommended in the [`pytorch_wavelets` README](https://github.com/fbcotter/pytorch_wavelets#installation), clone the repository and install it with `pip`:

```bash
mkdir -p third_party
git clone https://github.com/fbcotter/pytorch_wavelets.git third_party/pytorch_wavelets
pip install ./third_party/pytorch_wavelets
```

The upstream CPU test suite can be run optionally:

```bash
pip install -r third_party/pytorch_wavelets/tests/requirements.txt
pytest third_party/pytorch_wavelets/tests/
```

UMLF uses `DWTForward` and `DWTInverse` with a one-level Daubechies-3 transform (`J=1`, `wave='db3'`, and `mode='zero'`). The DWT high-pass tensor stores the LH, HL, and HH subbands in an additional dimension.

### Step 5: Build the selective-scan CUDA extension

From the repository root, run:

```bash
cd Vmamba/kernels/selective_scan
pip install .
cd ../../..
```


## Datasets and Model Weights

The prepared datasets, VMamba encoder weights, and trained UMLF checkpoints will be released together through a cloud drive.

> **Cloud drive:** To be released.
>
> <!-- Add the cloud-drive URL here. -->

### VMamba encoder weights

The main weights for this project is under [`Vmamba/changedetection`](Vmamba/changedetection).

### Trained UMLF checkpoints

These are complete task-model state dictionaries and are passed through `--resume` during inference.

|     Dataset     | Temporal phases |   Model    | Checkpoint                                         |
| :-------------: | :-------------: | :--------: | :------------------------------------------------- |
|   Hi-UCD mini   |        3        | UMLF-Small | `HiUCD/MambaMCD_Small_V3/best_model.pth`           |
|      WUSU       |        3        | UMLF-Small | `WUSU/MambaMCD_Small_V3/bset_model.pth`            |
| DynamicEarthNet |        6        | UMLF-Small | `DynamicEarthNet/MambaMCD_Small_V3/best_model.pth` |

The cloud-drive package is organized as follows:

```text
download/
├── Datasets/
│   ├── Hi-UCD-256/
│   ├── WUSU-256/
├── pretrained_weight/
│   ├── vssm_tiny_0230_ckpt_epoch_262.pth
│   ├── vssm_small_0229_ckpt_epoch_222.pth
│   └── vssm_base_0229_ckpt_epoch_237.pth
└── saved_models/
    ├── HiUCD/MambaMCD_Small_V3/best_model.pth
    ├── WUSU/MambaMCD_Small_V3/best_model.pth
    └── DynamicEarthNet/MambaMCD_Small_V3/best_model.pth
```

Copy `pretrained_weight/` to `Vmamba/pretrained_weight/`. Copy the contents of `saved_models/` to `Vmamba/changedetection/saved_models/`, or pass an absolute checkpoint path to `--resume`. The datasets can be stored anywhere because their locations are supplied through command-line arguments.

### Hi-UCD mini

```text
Hi-UCD-256/
├── 2017/
├── 2018/
├── 2019/
├── mask_2017/
├── mask_2018/
├── mask_2019/
├── mask_BCD/
├── train_list.txt
└── test_list.txt
```

Each line in `train_list.txt` or `test_list.txt` is a sample filename shared by the image and label directories. Our val_list.txt was randomly sampled from the training set.

### WUSU

```text
WUSU-256/
├── train/
│   ├── Rgb_15/
│   ├── Rgb_16/
│   ├── Rgb_18/
│   ├── mask_15/
│   ├── mask_16/
│   ├── mask_18/
│   ├── mask_BCD/
│   └── train_list.txt
└── test/
    ├── Rgb_15/
    ├── Rgb_16/
    ├── Rgb_18/
    ├── mask_15/
    ├── mask_16/
    ├── mask_18/
    ├── mask_BCD/
    ├── val_list.txt
    └── test_list.txt
```

### DynamicEarthNet

The six-temporal loader expects the same directory names in each split:

```text
DynamicEarthNet/
├── train/
│   ├── im1/ ... im6/
│   ├── mask_im1/ ... mask_im6/
│   ├── mask_BCD/
│   └── train_list.txt
├── val/
│   ├── im1/ ... im6/
│   ├── mask_im1/ ... mask_im6/
│   ├── mask_BCD/
│   └── val_list.txt
└── test/
    ├── im1/ ... im6/
    ├── mask_im1/ ... mask_im6/
    ├── mask_BCD/
    └── test_list.txt
```
The download link for this dataset is [`DynamicEarthNet`](https://github.com/liuxuanguang/GSTM-SCD).
For all datasets, each list file contains one sample filename per line. Image and label files belonging to the same sample must share the same stem. Semantic masks must contain class indices rather than visualization colors, and `mask_BCD` must contain binary change masks encoded as 0 (unchanged) and 255 (changed).

## Model Training

The following are the project’s official usage commands. Set the paths for your machine and expose `Vmamba/` on `PYTHONPATH` first:

```bash
export PROJECT_ROOT=/path/to/UMLF
export DATA_ROOT=/path/to/Datasets
export PYTHONPATH="${PROJECT_ROOT}/Vmamba:${PYTHONPATH}"

cd "${PROJECT_ROOT}/Vmamba/changedetection"
```

### Hi-UCD mini training

Train UMLF with the VMamba-Small encoder:

```bash
python script/train_MambaMCD.py \
  --dataset 'HiUCD' \
  --batch_size 2 \
  --n_class 10 \
  --crop_size 256 \
  --epochs 50 \
  --model_type 'MambaMCD_Small' \
  --model_param_path "${PROJECT_ROOT}/Vmamba/changedetection/saved_models" \
  --train_dataset_path "${DATA_ROOT}/Hi-UCD-256" \
  --train_data_list_path "${DATA_ROOT}/Hi-UCD-256/train_list.txt" \
  --test_dataset_path "${DATA_ROOT}/Hi-UCD-256" \
  --test_data_list_path "${DATA_ROOT}/Hi-UCD-256/val_list.txt" \
  --cfg "${PROJECT_ROOT}/Vmamba/changedetection/configs/vssm1/vssm_small_224.yaml" \
  --pretrained_weight_path "${PROJECT_ROOT}/Vmamba/pretrained_weight/vssm_small_0229_ckpt_epoch_222.pth"
```

### WUSU training

Train UMLF with the VMamba-Small encoder:

```bash
python script/train_MambaMCD.py \
  --dataset 'WUSU' \
  --batch_size 2 \
  --n_class 13 \
  --crop_size 256 \
  --epochs 50 \
  --model_type 'MambaMCD_Small' \
  --model_param_path "${PROJECT_ROOT}/Vmamba/changedetection/saved_models" \
  --train_dataset_path "${DATA_ROOT}/WUSU-256/train" \
  --train_data_list_path "${DATA_ROOT}/WUSU-256/train/train_list.txt" \
  --test_dataset_path "${DATA_ROOT}/WUSU-256/test" \
  --test_data_list_path "${DATA_ROOT}/WUSU-256/test/val_list.txt" \
  --cfg "${PROJECT_ROOT}/Vmamba/changedetection/configs/vssm1/vssm_small_224.yaml" \
  --pretrained_weight_path "${PROJECT_ROOT}/Vmamba/pretrained_weight/vssm_small_0229_ckpt_epoch_222.pth"
```

## Inference

Before inference, use the same working directory and environment variables:

```bash
export PROJECT_ROOT=/path/to/UMLF
export DATA_ROOT=/path/to/Datasets
export PYTHONPATH="${PROJECT_ROOT}/Vmamba:${PYTHONPATH}"

cd "${PROJECT_ROOT}/Vmamba/changedetection"
```

### Hi-UCD mini inference

```bash
python script/infer_MambaMCD.py \
  --dataset 'HiUCD' \
  --n_class 10 \
  --model_type 'MambaSCD_Small' \
  --test_dataset_path "${DATA_ROOT}/Hi-UCD-256" \
  --test_data_list_path "${DATA_ROOT}/Hi-UCD-256/test_list.txt" \
  --cfg "${PROJECT_ROOT}/Vmamba/changedetection/configs/vssm1/vssm_small_224.yaml" \
  --resume "${PROJECT_ROOT}/Vmamba/changedetection/saved_models/HiUCD/MambaMCD_Small/XXX_model.pth"
```

### WUSU inference

```bash
python script/infer_MambaMCD.py \
  --dataset 'WUSU' \
  --n_class 13 \
  --model_type 'MambaSCD_Small' \
  --test_dataset_path "${DATA_ROOT}/WUSU-256/test" \
  --test_data_list_path "${DATA_ROOT}/WUSU-256/test/test_list.txt" \
  --cfg "${PROJECT_ROOT}/Vmamba/changedetection/configs/vssm1/vssm_small_224.yaml" \
  --resume "${PROJECT_ROOT}/Vmamba/changedetection/saved_models/WUSU/MambaMCD_Small/XXX_model.pth"
```

The three-temporal inference script writes its predictions to:

```text
<result_saved_path>/<dataset>/<model_type>/
├── change_map/       # Binary change maps
├── change_map_T1/    # Semantic change maps at T1
├── change_map_T2/    # Semantic change maps at T2
└── change_map_T3/    # Semantic change maps at T3
```

### DynamicEarthNet

The six-temporal research implementation used for the DynamicEarthNet generalization experiment is provided through:

```text
Vmamba/changedetection/script/train_MambaMCD_Six.py
Vmamba/changedetection/script/infer_MambaMCD_Six.py
Vmamba/changedetection/datasets/six_dataset/
Vmamba/changedetection/six_models/
```

The corresponding checkpoint is `DynamicEarthNet/MambaMCD_Small_V3/best_model.pth`. The six-temporal scripts require explicit train/test paths so that the training-set normalization statistics can be computed or reused. Their outputs additionally include six full semantic maps and six change-masked semantic maps.

## Citation

If this work is useful in your research, please cite:

```bibtex
@article{zhang2026unified,
  author  = {Yuhang Zhang and Yang Zhao and Wuxia Zhang and Lei Chen},
  title   = {A Unified Multitemporal Learning Framework for Semantic Change Detection in Remote Sensing Images},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  volume  = {64},
  pages   = {1--15},
  doi     = {10.1109/TGRS.2026.3711874}
}
```

## Acknowledgments

This project is built upon [VMamba](https://github.com/MzeroMiko/VMamba) ([paper](https://arxiv.org/abs/2401.10166)) and was developed with reference to [ChangeMamba](https://github.com/ChenHongruixuan/ChangeMamba) ([paper](https://doi.org/10.1109/TGRS.2024.3417253)). The WSFB implementation uses differentiable DWT/IDWT operators from [pytorch_wavelets](https://github.com/fbcotter/pytorch_wavelets) ([documentation](https://pytorch-wavelets.readthedocs.io/)).
