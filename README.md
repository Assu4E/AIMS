# AIMS_HGRN

Implementation for **AIMS: An autonomous intelligent mosquito sentinel for field-deployed surveillance**

## Paper

This repository is an implementation for paper **AIMS: An autonomous intelligent mosquito sentinel for field-deployed surveillance** that has been submitted comms.eng.

![Operational workflow of AIMS](./figures/Fig1.png "Operational workflow of AIMS")

## Requirements

- Python 3.6+
- Pytorch 1.2+
- Torchvision 0.4+
- networkx 2.5
- CUDA 10.2

## Models

- **HGRN** — Hybrid Gated Recognition Network (species + sex classification)

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### HGRN

```bash
python Blood_sucking_gender/main.py --dataset Insect --epoch 300 --batch 32 --backbone mobilenet_v2 --pretrained --seed 42
```

> `--pretrained` is **required**.

## Arguments

| Arg              | Default      | Description                                                          |
| ---------------- | ------------ | -------------------------------------------------------------------- |
| `--epoch`      | `50`       | Training epochs                                                      |
| `--batch`      | `32`       | Batch size                                                           |
| `--backbone`   | `resnet50` | `resnet50` / `resnet18` / `mobilenet_v2` / `efficientnet_b0` |
| `--pretrained` | off          | Use ImageNet weights                                                 |
| `--seed`       | `0`        | Random seed                                                          |
| `--proportion` | `1.0`      | Proportion of species labels used                                    |
| `--lr_adjt`    | `Cos`      | LR schedule:`Cos` or `Step`                                      |
| `--device`     | `0`        | GPU id(s), e.g.`--device 0 1`                                      |

## Dataset

```
Datasets/Blood_sucking_insect
├── [Species name]/
├── test.txt
```


Each line in label files: `image_path species_id genus_id family_id gender_id`

## Weights
Trained weight can be downloaded here: [model_best_Insect_300_448_p1.0_bz32_shufflenet_v2_with_gender.pth](https://github.com/Assu4E/AIMS/releases/download/v1.0/model_best_Insect_300_448_p1.0_bz32_shufflenet_v2_with_gender.pth)

## Credits

- [HRN](https://github.com/MonsterZhZh/HRN)
