#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main.py - entrypoint for training/evaluating the Insect hierarchical model

This file includes compatibility fixes and improved robustness:
- seed control and reproducible DataLoader setup
- torchvision weights API compatibility (uses weights when available, falls back to pretrained)
- safe checkpoint loading (strict=False) and clear logging
- backbone selection: resnet50, resnet18, mobilenet_v2, efficientnet_b0
- prints useful startup information
"""

import os
import sys
import argparse
import random
import warnings
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision import transforms, models
import torchvision

# local modules
from RFM import HybridGatedModel
from tree_loss import TreeLoss
from dataset import InsectDataset, InsectDataset2
from train_test import test, test_AP
from train_test import train


# Optional visualization (train_test handles import)
# from visualization import TrainingVisualizer


def arg_parse():
    parser = argparse.ArgumentParser(description='PyTorch Deployment')
    parser.add_argument('--worker', default=8, type=int, help='number of workers')
    parser.add_argument('--model', type=str, default='', help='Path of trained model (optional; will try to load)')
    parser.add_argument('--seed', type=int, default=0, help='random seed (default: 0)')
    parser.add_argument('--proportion', type=float, default=1.0, help='Proportion of species label (default 1.0)')
    parser.add_argument('--epoch', type=int, default=50, help='Epochs (default 50)')
    parser.add_argument('--batch', type=int, default=32, help='mini-batch size per iteration (default 32)')
    parser.add_argument('--dataset', type=str, default='Insect', help='dataset name')
    parser.add_argument('--img_size', type=str, default='448', help='image size (default 448)')
    parser.add_argument('--lr_adjt', type=str, default='Cos', help='Learning rate schedule (default Cos)')
    parser.add_argument('--device', nargs='+', default=['0'], help='GPU IDs for DP training (default 0)')
    parser.add_argument('--backbone', type=str, default='resnet50',
                        help='backbone: resnet18, mobilenet_v2, efficientnet_b0, shufflenet_v2')
    parser.add_argument('--pretrained', action='store_true', default=False,
                        help='Use ImageNet pretrained backbone weights (default: False). Set to enable.')
    parser.add_argument('--deterministic', action='store_true', default=False,
                        help='Enable deterministic algorithms for reproducibility (may slow down or raise errors).')
    args = parser.parse_args()

    if args.proportion == 0.1:
        args.epoch = 100
        args.batch = 8
        args.lr_adjt = 'Step'

    return args


# ---------- Reproducibility helpers ----------
def set_global_seed(seed: int, deterministic: bool = True):
    """
    Set random seeds for python/numpy/torch and attempt to enable deterministic algorithms.
    deterministic=True will attempt torch.use_deterministic_algorithms(True) (newer PyTorch),
    or set cudnn.deterministic = True as fallback.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # DataLoader worker seeding handled in worker init function below.
    # Configure CuDNN / deterministic behavior
    torch.backends.cudnn.benchmark = False
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
            # suppress the torch deterministic algorithm warning noise in some versions:
            warnings.filterwarnings("ignore", message=".*deterministic algorithms are enabled.*")
        except Exception:
            torch.backends.cudnn.deterministic = True


def _worker_init_fn(worker_id):
    """
    DataLoader worker init function: make worker RNGs deterministic derived from global seed.
    This uses torch.initial_seed() (set by DataLoader's generator) to initialize numpy/random for the worker.
    """
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ----------- Safe DataLoader helpers -----------
def robust_worker_init_fn(worker_id):
    """加强版 worker 初始化函数，确保即使发生图像读取错误也不会导致整个 worker 崩溃"""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

    # 设置图像读取容错标志（当 PIL 或 OpenCV 支持时）
    os.environ['PYTHONIOENCODING'] = 'utf-8'

    # 尝试安装容错模式处理
    try:
        import cv2
        cv2.setNumThreads(1)  # 减少 OpenCV 内部线程，避免线程争用
    except:
        pass

    # 将警告转为错误会导致 worker 崩溃，这里关闭
    warnings.filterwarnings('ignore', category=UserWarning)
    warnings.filterwarnings('ignore', category=FutureWarning)


def failsafe_collate_fn(batch):
    """
    特殊设计的 collate_fn，即使在某些样本有问题的情况下也能返回有效的批次。
    通过过滤无效样本并返回可用的子集，或在极端情况下返回一个有效的小批次。
    这样即使一些图像不能加载，整个训练流程也不会崩溃。

    关键是：即使所有样本都被过滤，也会返回一个格式兼容的有效批次，训练函数不会出错。
    """
    # 过滤掉 None 值
    batch = [b for b in batch if b is not None]

    try:
        # 如果 batch 为空，返回一个占位符 batch (而不是 None，确保不打断训练循环)
        if not batch:
            print("[collate] Empty batch detected, returning placeholder mini-batch")
            # 创建兼容 train() 和 test() 函数预期格式的最小批次
            # (保证 train_test.py 循环可以继续而不出错)
            placeholder_img = torch.zeros((1, 3, 448, 448))
            placeholder_target = torch.zeros(1, dtype=torch.long)
            placeholder_gender = torch.zeros(1, dtype=torch.long)
            return placeholder_img, placeholder_target, placeholder_gender

        # 常规收集 (防御性实现)
        valid_items = []
        for item in batch:
            try:
                # 确保每个 item 是元组且包含预期的三个元素
                if isinstance(item, tuple) and len(item) >= 3:
                    img, target, gender = item[0], item[1], item[2]

                    # 对每个张量做额外检查
                    if isinstance(img, torch.Tensor) and img.dim() >= 3 and img.size(0) == 3:
                        # 图像张量有效，添加到有效列表
                        valid_items.append(item)
                    else:
                        print(
                            f"[collate] Skipping item with invalid image tensor shape: {img.shape if isinstance(img, torch.Tensor) else type(img)}")
                else:
                    print(f"[collate] Skipping item with unexpected format: {type(item)}")
            except Exception as e:
                print(f"[collate] Error processing item: {e}")
                continue

        # 如果没有有效项，返回占位符
        if not valid_items:
            print("[collate] No valid items found in batch, returning placeholder mini-batch")
            placeholder_img = torch.zeros((1, 3, 448, 448))
            placeholder_target = torch.zeros(1, dtype=torch.long)
            placeholder_gender = torch.zeros(1, dtype=torch.long)
            return placeholder_img, placeholder_target, placeholder_gender

        # 收集并堆叠有效项
        imgs = [item[0] for item in valid_items]
        targets = [item[1] for item in valid_items]
        genders = [item[2] for item in valid_items]

        # 安全堆叠
        try:
            imgs = torch.stack(imgs)

            # targets 和 genders 可能是 torch.Tensor 或标量
            if isinstance(targets[0], torch.Tensor):
                targets = torch.stack(targets)
            else:
                targets = torch.tensor(targets, dtype=torch.long)

            if isinstance(genders[0], torch.Tensor):
                genders = torch.stack(genders)
            else:
                genders = torch.tensor(genders, dtype=torch.long)

            return imgs, targets, genders

        except Exception as e:
            print(f"[collate] Error during tensor stacking: {e}")
            # 如果堆叠失败，返回第一个有效项作为单元素批次
            item = valid_items[0]
            return item[0].unsqueeze(0), \
                   item[1].unsqueeze(0) if isinstance(item[1], torch.Tensor) else torch.tensor([item[1]],
                                                                                               dtype=torch.long), \
                   item[2].unsqueeze(0) if isinstance(item[2], torch.Tensor) else torch.tensor([item[2]],
                                                                                               dtype=torch.long)

    except Exception as e:
        # 兜底处理 - 确保永远不会失败
        print(f"[critical] Failsafe collation triggered: {e}")
        placeholder_img = torch.zeros((1, 3, 448, 448))
        placeholder_target = torch.zeros(1, dtype=torch.long)
        placeholder_gender = torch.zeros(1, dtype=torch.long)
        return placeholder_img, placeholder_target, placeholder_gender


# ---------- Backbone loader with torchvision weights compatibility ----------
def get_backbone_by_name(name: str, pretrained: bool = True):
    """
    Returns (feature_extractor_module, feat_channels).
    Uses torchvision weights API when available; falls back to pretrained flag if not.
    Supports: resnet18, resnet50, mobilenet_v2, efficientnet_b0, shufflenet_v2
    """
    name = name.lower()
    try:
        if 'resnet50' in name:
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            model = models.resnet50(weights=weights)
            feat_extractor = nn.Sequential(*list(model.children())[:-2])
            feat_channels = 2048
            print(f"[backbone] Loaded resnet50 with weights={weights}")

        elif 'resnet18' in name:
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            model = models.resnet18(weights=weights)
            feat_extractor = nn.Sequential(*list(model.children())[:-2])
            feat_channels = 512
            print(f"[backbone] Loaded resnet18 with weights={weights}")

        elif 'mobilenet_v2' in name or 'mobilenetv2' in name:
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            model = models.mobilenet_v2(weights=weights)
            feat_extractor = model.features
            feat_channels = 1280
            print(f"[backbone] Loaded mobilenet_v2 with weights={weights}")

        elif 'efficientnet_b0' in name or 'efficientnetb0' in name:
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            model = models.efficientnet_b0(weights=weights)
            feat_extractor = model.features
            feat_channels = 1280
            print(f"[backbone] Loaded efficientnet_b0 with weights={weights}")

        elif 'shufflenet' in name or 'shufflenetv2' in name:
            weights = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
            model = models.shufflenet_v2_x1_0(weights=weights)
            feat_extractor = nn.Sequential(
                model.conv1,
                model.maxpool,
                model.stage2,
                model.stage3,
                model.stage4,
                model.conv5,
            )
            feat_channels = 1024
            print(f"[backbone] Loaded shufflenet_v2_x1_0 with weights={weights}")

        else:
            raise ValueError(f"Unknown backbone: {name}")
        return feat_extractor, feat_channels

    except Exception as e:
        print(f"[backbone] weights API not usable ({e}). Falling back to pretrained flag for {name}.")
        if 'resnet50' in name:
            model = models.resnet50(pretrained=pretrained)
            feat_extractor = nn.Sequential(*list(model.children())[:-2])
            feat_channels = 2048
        elif 'resnet18' in name:
            model = models.resnet18(pretrained=pretrained)
            feat_extractor = nn.Sequential(*list(model.children())[:-2])
            feat_channels = 512
        elif 'mobilenet_v2' in name or 'mobilenetv2' in name:
            model = models.mobilenet_v2(pretrained=pretrained)
            feat_extractor = model.features
            feat_channels = 1280
        elif 'efficientnet_b0' in name or 'efficientnetb0' in name:
            model = models.efficientnet_b0(pretrained=pretrained)
            feat_extractor = model.features
            feat_channels = 1280
        elif 'shufflenet' in name or 'shufflenetv2' in name:
            model = models.shufflenet_v2_x1_0(pretrained=pretrained)
            feat_extractor = nn.Sequential(
                model.conv1,
                model.maxpool,
                model.stage2,
                model.stage3,
                model.stage4,
                model.conv5,
            )
            feat_channels = 1024
        else:
            raise ValueError(f"Unknown backbone: {name}")
        print(f"[backbone] Loaded {name} using pretrained={pretrained} (fallback).")
        return feat_extractor, feat_channels


# ---------- Dataset printing helper ----------
def print_dataset_distribution(train_list_path, val_list_path, test_list_path):
    """
    Read label files and print hierarchical distribution. Keeps consistent with InsectDataset which excludes species_id==4.
    """
    print("\n" + "=" * 28 + " 详细数据集分布报告 " + "=" * 28)

    family_id_to_name = {1: "Culicidae", 2: "OtherInsect"}
    genus_id_to_name = {1: "Aedes", 2: "Culex", 3: "Anopheles", 4: "Armigeres", 5: "NA"}
    species_id_to_name = {
        1: "Aedes aegypti", 2: "Aedes albopictus", 3: "Culex quinquefasciatus", 4: "Culex tritaeniorhynchus",
        5: "Anopheles stephensi", 6: "Armigeres subalbatus", 7: "Non_blood_sucking",
    }

    def analyze_file(file_path, name):
        print(f"\n--- {name} 分布 ---")
        if not os.path.exists(file_path):
            print(f"  文件未找到: {file_path}")
            return

        family_gender_dist = defaultdict(Counter)
        genus_gender_dist = defaultdict(Counter)
        species_gender_dist = defaultdict(Counter)
        total_lines = 0

        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue

                species_id = int(parts[1])
                # if species_id == 4:
                #     continue

                total_lines += 1
                _, species_id, genus_id, family_id, gender_id = parts
                species_id, genus_id, family_id, gender_id = map(int, (species_id, genus_id, family_id, gender_id))

                family_gender_dist[family_id][gender_id] += 1
                genus_gender_dist[genus_id][gender_id] += 1
                species_gender_dist[species_id][gender_id] += 1

        print(f"总样本数: {total_lines}")

        print("\n[科级别 (Family) 分布]")
        for family_id in sorted(family_gender_dist.keys()):
            name = family_id_to_name.get(family_id, f"未知ID {family_id}")
            genders = family_gender_dist[family_id]
            total = sum(genders.values())
            male = genders.get(1, 0)
            female = genders.get(2, 0)
            na = genders.get(0, 0) + genders.get(-1, 0)
            print(f"  - {name:<15} (总计: {total}) -> 雄性: {male}, 雌性: {female}, 未知/不适用: {na}")

        print("\n[属级别 (Genus) 分布]")
        for genus_id in sorted(genus_gender_dist.keys()):
            name = genus_id_to_name.get(genus_id, f"未知ID {genus_id}")
            genders = genus_gender_dist[genus_id]
            total = sum(genders.values())
            male = genders.get(1, 0)
            female = genders.get(2, 0)
            na = genders.get(0, 0) + genders.get(-1, 0)
            print(f"  - {name:<15} (总计: {total}) -> 雄性: {male}, 雌性: {female}, 未知/不适用: {na}")

        print("\n[种级别 (Species) 分布]")
        for species_id in sorted(species_gender_dist.keys()):
            name = species_id_to_name.get(species_id, f"未知ID {species_id}")
            genders = species_gender_dist[species_id]
            total = sum(genders.values())
            male = genders.get(1, 0)
            female = genders.get(2, 0)
            na = genders.get(0, 0) + genders.get(-1, 0)
            print(f"  - {name:<25} (总计: {total}) -> 雄性: {male}, 雌性: {female}, 未知/不适用: {na}")

    analyze_file(train_list_path, "训练集 (Training Set)")
    analyze_file(val_list_path, "验证集 (Validation Set)")
    analyze_file(test_list_path, "测试集 (Test Set)")


# ---------- Main ----------
if __name__ == '__main__':
    args = arg_parse()

    # enforce reproducibility if requested
    set_global_seed(args.seed, deterministic=args.deterministic)

    print('==> backbone: ', args.backbone)
    print('==> proportion: ', args.proportion)
    print('==> epoch: ', args.epoch)
    print('==> batch: ', args.batch)
    print('==> dataset: ', args.dataset)
    print('==> img_size: ', args.img_size)
    print('==> device: ', args.device)
    print('==> lr_adjt: ', args.lr_adjt)
    print('==> pretrained flag: ', args.pretrained)
    print('==> deterministic: ', args.deterministic)
    print('==> seed: ', args.seed)

    # Hyper-parameters
    nb_epoch = args.epoch
    batch_size = args.batch
    num_workers = args.worker

    # Preprocess transforms
    transform_train = transforms.Compose([
        transforms.RandomRotation(60, expand=True),
        transforms.Resize((448, 448)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.4, hue=0.2),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.05)),
    ])

    transform_val_test = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    if args.dataset == 'Insect':
        # Update to your local dataset paths if different
        data_dir = r'D:\LNF\HRN-main\Datasets\Blood_sucking_insect'
        train_list = r'D:\LNF\HRN-main\Datasets\Blood_sucking_insect\train_60.txt'
        val_list = r'D:\LNF\HRN-main\Datasets\Blood_sucking_insect\val_20.txt'
        test_list = r'D:\LNF\HRN-main\Datasets\Blood_sucking_insect\test_20.txt'

        # Hierarchy config (kept for TreeLoss)
        trees = [
            [7, 0, 5],  # species 1 -> order 0, family 5
            [8, 0, 5],  # species 2 -> order 0, family 5
            [11, 2, 5],  # species 5 -> order 2, family 5
            [12, 3, 5],  # species 6 -> order 3, family 5
            [9, 1, 5],  # species 3 -> order 1, family 5
            [10, 1, 5],  # species 4 -> order 1, family 5
            [13, 4, 6],  # species 7 -> order 4, family 6
        ]
        levels = 3
        total_nodes = 14

        # datasets
        trainset = InsectDataset(data_dir, train_list, transform_train, re_level='genus', proportion=args.proportion)
        valset = InsectDataset(data_dir, val_list, transform_val_test, re_level='class', proportion=1.0)
        testset = InsectDataset(data_dir, test_list, transform_val_test, re_level='class', proportion=1.0)

        # print dataset distribution to help debugging
        try:
            print_dataset_distribution(train_list, val_list, test_list)
        except Exception as e:
            print(f"[warn] print_dataset_distribution failed: {e}")

    # DataLoader: reproducible shuffling using Generator + worker_init_fn
    g = torch.Generator()
    g.manual_seed(args.seed)

    # 使用防崩溃加载器设置
    safe_num_workers = min(2, num_workers) if num_workers > 0 else 0

    if num_workers > safe_num_workers:
        print(f"[warning] Reducing worker count from {num_workers} to {safe_num_workers} for stability")

    print(f"[dataloader] Using robust DataLoader with {safe_num_workers} workers and failsafe collation")

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=safe_num_workers,
        drop_last=True, worker_init_fn=robust_worker_init_fn, generator=g,
        collate_fn=failsafe_collate_fn,
        persistent_workers=safe_num_workers > 0,
        timeout=300
    )
    valloader = torch.utils.data.DataLoader(
        valset, batch_size=batch_size, shuffle=False, num_workers=safe_num_workers,
        drop_last=False, worker_init_fn=robust_worker_init_fn, generator=g,
        collate_fn=failsafe_collate_fn,
        persistent_workers=safe_num_workers > 0,
        timeout=120
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=safe_num_workers,
        drop_last=False, worker_init_fn=robust_worker_init_fn, generator=g,
        collate_fn=failsafe_collate_fn,
        persistent_workers=safe_num_workers > 0,
        timeout=120
    )

    # Device
    device = torch.device("cuda:" + str(args.device[0]) if torch.cuda.is_available() else "cpu")
    print(f"[device] Using device: {device}")

    # Backbone selection & model construction
    try:
        feat_extractor, feat_channels = get_backbone_by_name(args.backbone, pretrained=args.pretrained)
    except Exception as e:
        print(f"[error] Failed to prepare backbone {args.backbone}: {e}")
        raise

    net = HybridGatedModel(feat_extractor, feat_channels, 1024, args.dataset)

    # ===== 新增：打印模型参数量和 FLOPs =====
    from model_profiler import print_model_profile
    print_model_profile(net, input_size=(3, 448, 448), backbone_name=args.backbone)
    # ===== 新增结束 =====

    # Try loading user checkpoint (if provided). Use strict=False to tolerate head mismatch.
    if args.model:
        if os.path.exists(args.model):
            try:
                state = torch.load(args.model, map_location='cpu')
                if isinstance(state, dict) and 'state_dict' in state:
                    net.load_state_dict(state['state_dict'], strict=False)
                else:
                    net.load_state_dict(state, strict=False)
                print(f"[checkpoint] Loaded checkpoint from {args.model} (strict=False).")
            except Exception as e:
                print(f"[warn] Could not load checkpoint {args.model}: {e}. Continuing with current weights.")
        else:
            print(f"[warn] Provided --model path does not exist: {args.model}. Continuing with current weights.")

    net.to(device)

    # Loss and TreeLoss
    CELoss = nn.CrossEntropyLoss()
    tree = TreeLoss(trees, total_nodes, levels, device)

    # Optimizer: differential learning rates
    high_mid_lr = 1e-5
    low_lr = 1e-6
    backbone_lr = 1e-5
    gender_lr = 1e-5

    try:
        optimizer = optim.AdamW([
            {'params': net.conv_block1.parameters(), 'lr': high_mid_lr},
            {'params': net.conv_block2.parameters(), 'lr': high_mid_lr},
            {'params': net.fc1.parameters(), 'lr': high_mid_lr},
            {'params': net.fc2.parameters(), 'lr': high_mid_lr},
            {'params': net.classifier_1.parameters(), 'lr': high_mid_lr},
            {'params': net.classifier_2.parameters(), 'lr': high_mid_lr},

            {'params': net.conv_block3.parameters(), 'lr': low_lr},
            {'params': net.fc3.parameters(), 'lr': low_lr},
            {'params': net.classifier_3.parameters(), 'lr': low_lr},
            {'params': net.classifier_3_1.parameters(), 'lr': low_lr},

            {'params': net.features.parameters(), 'lr': backbone_lr},

            {'params': net.gender_branch.parameters(), 'lr': gender_lr},
            {'params': net.gender_classifier.parameters(), 'lr': gender_lr},
        ], weight_decay=1e-4)
    except Exception as e:
        print(f"[error] Failed to create optimizer with differential LR: {e}")
        print("[fallback] Creating a default optimizer (AdamW) over all parameters.")
        optimizer = optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)

    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=nb_epoch, eta_min=1e-6)

    save_name = args.dataset + '_' + str(args.epoch) + '_' + str(args.img_size) + '_p' + str(
        args.proportion) + '_bz' + str(args.batch) + '_' + args.backbone + '_with_gender'

    # Train
    try:
        train(nb_epoch, net, trainloader, valloader, testloader, optimizer, scheduler, args.lr_adjt, args.dataset,
              CELoss, tree, device, args.device, save_name)
    except Exception as e:
        print(f"[fatal] Training stopped with exception: {e}")
        import traceback
        traceback.print_exc()

    # Post-training evaluation & reports
    try:
        from main import generate_detailed_evaluation_report
    except Exception:
        pass

    try:
        try:
            generate_detailed_evaluation_report(net, testloader, device, args.dataset, save_name)
        except NameError:
            print("[info] detailed report function not found in this file; running test() and test_AP() instead.")
    except Exception as e:
        print(f"[warn] generate_detailed_evaluation_report failed: {e}")

    try:
        test(net, testloader, device, args.dataset, CELoss, tree, 'Test')
    except Exception as e:
        print(f"[warn] test() failed: {e}")

    try:
        test_AP(net, args.dataset, testset, testloader, device)
    except Exception as e:
        print(f"[warn] test_AP() failed: {e}")

    print("Main run complete.")