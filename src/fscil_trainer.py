#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fscil_trainer.py - FACT-based Few-Shot Class-Incremental Learning 训练器

实现 FACT (Forward Compatible Training) 机制:
  - 基础阶段 (Base Session): 在充足标注数据上训练，加入前向兼容性损失，预留新类空间
  - 增量阶段 (Incremental Session): 冻结 backbone，仅用 few-shot 支持集计算新类原型
  - 统一评估: 使用 NCM (Nearest Class Mean) 分类器评估所有已见类别

典型用法:
  # 1. 基础阶段训练 (带 FACT 损失)
  python fscil_trainer.py --mode base --backbone resnet18 --epoch 300 --pretrained --enable_fact

  # 2. 增量阶段 (加载 base 模型 + few-shot 数据)
  python fscil_trainer.py --mode incremental --backbone resnet18 --base_model ./models_fscil/best_base.pth \
      --novel_data_dir ./novel_data --novel_list ./novel_list.txt --num_shots 5

  # 3. 仅评估 (NCM)
  python fscil_trainer.py --mode eval --backbone resnet18 --base_model ./models_fscil/best_base.pth \
      --prototype_path ./models_fscil/prototypes.pth
"""

import os
import sys
import csv
import argparse
import random
import warnings
import time
import copy
import logging
import traceback
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim import lr_scheduler
from torchvision import transforms, models

# 本地模块
from RFM import HybridGatedModel, PrototypeManager, EnhancedPrototypeManager
from tree_loss import TreeLoss
from dataset import InsectDataset, InsectDataset2
from utils import get_order_family_target


# ========================= 工具函数 =========================

def set_global_seed(seed, deterministic=False):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            torch.backends.cudnn.deterministic = True


def get_backbone_by_name(name, pretrained=True):
    """加载 backbone (与 main.py 相同)"""
    name = name.lower()
    try:
        if 'resnet50' in name:
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            model = models.resnet50(weights=weights)
            return nn.Sequential(*list(model.children())[:-2]), 2048
        elif 'resnet18' in name:
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            model = models.resnet18(weights=weights)
            return nn.Sequential(*list(model.children())[:-2]), 512
        elif 'mobilenet_v2' in name or 'mobilenetv2' in name:
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            model = models.mobilenet_v2(weights=weights)
            return model.features, 1280
        elif 'efficientnet_b0' in name or 'efficientnetb0' in name:
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            model = models.efficientnet_b0(weights=weights)
            return model.features, 1280
        elif 'shufflenet' in name:
            weights = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
            model = models.shufflenet_v2_x1_0(weights=weights)
            return nn.Sequential(model.conv1, model.maxpool, model.stage2, model.stage3, model.stage4, model.conv5), 1024
        else:
            raise ValueError(f"Unknown backbone: {name}")
    except Exception:
        if 'resnet18' in name:
            model = models.resnet18(pretrained=pretrained)
            return nn.Sequential(*list(model.children())[:-2]), 512
        elif 'resnet50' in name:
            model = models.resnet50(pretrained=pretrained)
            return nn.Sequential(*list(model.children())[:-2]), 2048
        elif 'mobilenet_v2' in name:
            model = models.mobilenet_v2(pretrained=pretrained)
            return model.features, 1280
        elif 'efficientnet_b0' in name:
            model = models.efficientnet_b0(pretrained=pretrained)
            return model.features, 1280
        elif 'shufflenet' in name:
            model = models.shufflenet_v2_x1_0(pretrained=pretrained)
            return nn.Sequential(model.conv1, model.maxpool, model.stage2, model.stage3, model.stage4, model.conv5), 1024
        raise


# ========================= Few-Shot 采样工具 =========================

def few_shot_subset(dataset, num_shots, seed=42):
    """
    从数据集中为每个类别仅保留 num_shots 个样本，构成真正的 few-shot 支持集。
    Args:
        dataset: InsectDataset 实例
        num_shots: 每个类别保留的样本数
        seed: 随机种子 (保证可复现)
    Returns:
        torch.utils.data.Subset: 仅包含采样样本的子集
    """
    rng = random.Random(seed)
    class_indices = defaultdict(list)
    for idx in range(len(dataset)):
        label = dataset.labels[idx]  # 原始标签 (未经 -1 偏移)
        class_indices[label].append(idx)

    selected_indices = []
    for cid in sorted(class_indices.keys()):
        indices = class_indices[cid]
        if len(indices) <= num_shots:
            selected_indices.extend(indices)
        else:
            selected_indices.extend(rng.sample(indices, num_shots))

    print(f"[few-shot] 从 {len(dataset)} 样本中采样 {len(selected_indices)} 样本 "
          f"({len(class_indices)} 类, 每类最多 {num_shots} shot)")
    return torch.utils.data.Subset(dataset, selected_indices)


# ========================= 基础阶段训练 =========================

class FSCILBaseTrainer:
    """
    FSCIL 基础阶段训练器:
    在原有层级分类损失基础上，加入 FACT 的前向兼容性损失，
    使特征空间为后续新类别预留位置。
    """

    def __init__(self, model, trainloader, valloader, testloader,
                 optimizer, scheduler, device, dataset, CELoss, tree,
                 save_dir, save_name, fact_weight=0.5,
                 proto_update_freq=5, lr_adjt='Cos'):
        self.model = model
        self.trainloader = trainloader
        self.valloader = valloader
        self.testloader = testloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.dataset = dataset
        self.CELoss = CELoss
        self.tree = tree
        self.save_dir = save_dir
        self.save_name = save_name
        self.fact_weight = fact_weight
        self.proto_update_freq = proto_update_freq
        self.lr_adjt = lr_adjt

        os.makedirs(save_dir, exist_ok=True)
        self.best_model_path = os.path.join(save_dir, f'best_base_{save_name}.pth')
        self.prototype_path = os.path.join(save_dir, f'prototypes_{save_name}.pth')

    def train(self, num_epochs, patience=100):
        """基础阶段完整训练流程"""
        best_val_loss = float('inf')
        best_epoch = 0
        patience_counter = 0

        history = {
            'epoch': [], 'train_loss': [], 'val_loss': [],
            'train_species_acc': [], 'val_species_acc': [],
            'train_gender_acc': [], 'val_gender_acc': [],
            'fact_loss': [],
        }

        print(f"\n{'='*60}")
        print(f"  FSCIL 基础阶段训练 (FACT 启用: {self.model.enable_fact})")
        print(f"  Epochs: {num_epochs}, FACT 权重: {self.fact_weight}")
        print(f"  原型更新频率: 每 {self.proto_update_freq} 个 epoch")
        print(f"{'='*60}\n")

        for epoch in range(num_epochs):
            start_time = time.time()

            # 定期更新缓存的原型 (用于 FACT 损失计算)
            if self.model.enable_fact and epoch % self.proto_update_freq == 0:
                print(f"[epoch {epoch}] 更新缓存原型...")
                self.model.update_cached_prototypes(self.trainloader, self.device, self.dataset)

            # 训练一个 epoch
            train_metrics = self._train_one_epoch(epoch)

            # 验证
            val_metrics = self._evaluate(self.valloader, "验证集")

            # 记录历史
            history['epoch'].append(epoch)
            history['train_loss'].append(train_metrics['total_loss'])
            history['val_loss'].append(val_metrics['loss'])
            history['train_species_acc'].append(train_metrics['species_acc'])
            history['val_species_acc'].append(val_metrics['species_acc'])
            history['train_gender_acc'].append(train_metrics['gender_acc'])
            history['val_gender_acc'].append(val_metrics['gender_acc'])
            history['fact_loss'].append(train_metrics.get('fact_loss', 0.0))

            elapsed = time.time() - start_time
            print(f"Epoch {epoch}/{num_epochs-1} [{elapsed:.1f}s] "
                  f"| 训练损失: {train_metrics['total_loss']:.4f} "
                  f"(FACT: {train_metrics.get('fact_loss', 0):.4f}) "
                  f"| 种准确率: 训练={train_metrics['species_acc']:.2f}% 验证={val_metrics['species_acc']:.2f}%"
                  f"| 性别准确率: 训练={train_metrics['gender_acc']:.2f}% 验证={val_metrics['gender_acc']:.2f}%")

            # 保存最佳模型
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                best_epoch = epoch
                torch.save(self.model.state_dict(), self.best_model_path)
                patience_counter = 0
                print(f"  -> 保存最佳模型 (val_loss: {best_val_loss:.4f})")
            else:
                patience_counter += 1

            # 学习率调整
            if self.lr_adjt == 'Cos':
                self.scheduler.step()
            elif self.lr_adjt == 'Step':
                if epoch % 30 == 0 and epoch != 0:
                    for pg in self.optimizer.param_groups:
                        pg['lr'] *= 0.1

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

        # 训练结束后，加载最佳模型并提取+保存原型
        print(f"\n最佳模型在 epoch {best_epoch} (val_loss: {best_val_loss:.4f})")
        self.model.load_state_dict(torch.load(self.best_model_path, map_location='cpu', weights_only=False))
        self.model.to(self.device)

        # 提取并保存原型 (使用增强版，含多级原型 + 分布统计量)
        if self.model.enable_fact:
            print("提取并保存基础类别原型 (含 order/family/species 多级原型 + 分布统计量)...")
            proto_mgr = EnhancedPrototypeManager(feat_dim=512, device=self.device)
            proto_mgr.extract_prototypes_from_loader(self.model, self.trainloader, self.device, self.dataset)
            proto_mgr.save(self.prototype_path)

        # 最终测试
        print("\n--- 基础阶段最终测试 ---")
        test_metrics = self._evaluate(self.testloader, "测试集")

        # 保存训练历史
        self._save_history(history)

        return history

    def _train_one_epoch(self, epoch):
        """训练单个 epoch"""
        self.model.train()
        total_loss = 0.0
        total_fact_loss = 0.0
        num_batches = 0
        species_correct, species_total = 0, 0
        gender_correct, gender_total = 0, 0
        MOSQUITO_FAMILY_IDX = 0

        for batch_idx, (inputs, targets, gender_targets) in enumerate(self.trainloader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            gender_targets = gender_targets.to(self.device)

            self.optimizer.zero_grad()

            # 获取层级标签
            family_gt, genus_gt, target_list_sig = get_order_family_target(targets, self.device, self.dataset)
            species_mask = targets > 6
            species_gt = (targets[species_mask] - 7).clamp(0, 6) if species_mask.sum() > 0 else \
                torch.tensor([], dtype=torch.long, device=self.device)

            # 前向传播
            xc1_sig, xc2_sig, xc3_sof, xc3_sig, aux_order_pred, aux_family_pred, y_gender = self.model(inputs)

            # === 标准层级分类损失 ===
            order_weight, family_weight, aux_weight, species_weight, gender_weight = 7.0, 5.0, 3.0, 1.5, 2.5

            batch_tree_loss = self.tree(
                torch.cat([xc1_sig, xc2_sig, xc3_sig], 1), target_list_sig, self.device
            )

            # 科 (family) 级别损失
            order_mask = family_gt != -1
            loss_order_total = torch.tensor(0.0, device=self.device)
            if order_mask.sum() > 0:
                loss_order = self.CELoss(xc1_sig[order_mask], family_gt[order_mask])
                loss_aux_order = self.CELoss(aux_order_pred[order_mask], family_gt[order_mask])
                loss_order_total = order_weight * (loss_order + aux_weight * loss_aux_order)

            # 属 (genus) 级别损失
            genus_mask = genus_gt != -1
            loss_genus_total = torch.tensor(0.0, device=self.device)
            if genus_mask.sum() > 0:
                loss_genus = self.CELoss(xc2_sig[genus_mask], genus_gt[genus_mask])
                loss_aux_genus = self.CELoss(aux_family_pred[genus_mask], genus_gt[genus_mask])
                loss_genus_total = family_weight * (loss_genus + aux_weight * loss_aux_genus)

            # 种 (species) 级别损失
            loss_species_total = torch.tensor(0.0, device=self.device)
            if species_mask.sum() > 0:
                loss_species_total = species_weight * self.CELoss(xc3_sof[species_mask], species_gt)

            # 性别损失
            gender_mask = gender_targets > 0
            loss_gender_total = torch.tensor(0.0, device=self.device)
            if gender_mask.sum() > 0:
                loss_gender_total = gender_weight * self.CELoss(
                    y_gender[gender_mask], gender_targets[gender_mask] - 1
                )

            base_loss = loss_order_total + loss_genus_total + loss_species_total + batch_tree_loss + loss_gender_total

            # === FACT 前向兼容性损失 ===
            fact_loss = torch.tensor(0.0, device=self.device)
            if self.model.enable_fact and species_mask.sum() > 0:
                # 提取种级别的融合特征
                feat_dict = self.model.extract_features(inputs)
                species_feats = feat_dict['species_feat'][species_mask]
                fact_loss = self.model.compute_fact_loss(species_feats, species_gt)

            batch_total_loss = base_loss + self.fact_weight * fact_loss

            # NaN 检查
            if torch.isnan(batch_total_loss) or torch.isinf(batch_total_loss):
                print(f"[warning] NaN/Inf loss at batch {batch_idx}, skipping")
                continue

            batch_total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            total_loss += batch_total_loss.item()
            total_fact_loss += fact_loss.item()
            num_batches += 1

            # 准确率统计
            if species_mask.sum() > 0:
                _, species_preds = torch.max(xc3_sof[species_mask], 1)
                species_total += species_mask.sum().item()
                species_correct += species_preds.eq(species_gt).sum().item()

            _, batch_family_preds = torch.max(xc1_sig, 1)
            is_mosquito = (batch_family_preds == MOSQUITO_FAMILY_IDX)
            has_gender = (gender_targets > 0)
            eval_gender_mask = is_mosquito & has_gender
            if eval_gender_mask.sum() > 0:
                _, gender_preds = torch.max(y_gender[eval_gender_mask], 1)
                gender_gt = gender_targets[eval_gender_mask] - 1
                gender_total += eval_gender_mask.sum().item()
                gender_correct += gender_preds.eq(gender_gt).sum().item()

        return {
            'total_loss': total_loss / max(1, num_batches),
            'fact_loss': total_fact_loss / max(1, num_batches),
            'species_acc': 100. * species_correct / max(1, species_total),
            'gender_acc': 100. * gender_correct / max(1, gender_total),
        }

    @torch.no_grad()
    def _evaluate(self, dataloader, name="验证集"):
        """评估模型"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        family_correct, family_total = 0, 0
        genus_correct, genus_total = 0, 0
        species_correct, species_total = 0, 0
        gender_correct, gender_total = 0, 0
        MOSQUITO_FAMILY_IDX = 0

        for inputs, targets, gender_targets in dataloader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            gender_targets = gender_targets.to(self.device)

            family_gt, genus_gt, target_list_sig = get_order_family_target(targets, self.device, self.dataset)
            species_mask = targets > 6
            species_gt = (targets[species_mask] - 7).clamp(0, 6) if species_mask.sum() > 0 else \
                torch.tensor([], dtype=torch.long, device=self.device)

            xc1_sig, xc2_sig, xc3_sof, xc3_sig, aux_order_pred, aux_family_pred, y_gender = self.model(inputs)

            # 科级别
            family_mask = family_gt != -1
            if family_mask.sum() > 0:
                _, family_preds = torch.max(xc1_sig[family_mask], 1)
                family_total += family_mask.sum().item()
                family_correct += family_preds.eq(family_gt[family_mask]).sum().item()

            # 属级别
            genus_mask = genus_gt != -1
            if genus_mask.sum() > 0:
                _, genus_preds = torch.max(xc2_sig[genus_mask], 1)
                genus_total += genus_mask.sum().item()
                genus_correct += genus_preds.eq(genus_gt[genus_mask]).sum().item()

            # 种级别
            if species_mask.sum() > 0:
                _, species_preds = torch.max(xc3_sof[species_mask], 1)
                species_total += species_mask.sum().item()
                species_correct += species_preds.eq(species_gt).sum().item()

            # 性别
            _, batch_family_preds = torch.max(xc1_sig, 1)
            is_mosquito = (batch_family_preds == MOSQUITO_FAMILY_IDX)
            has_gender = (gender_targets > 0)
            eval_gender_mask = is_mosquito & has_gender
            if eval_gender_mask.sum() > 0:
                _, gender_preds = torch.max(y_gender[eval_gender_mask], 1)
                gender_gt = gender_targets[eval_gender_mask] - 1
                gender_total += eval_gender_mask.sum().item()
                gender_correct += gender_preds.eq(gender_gt).sum().item()

            # 损失
            if species_mask.sum() > 0:
                batch_loss = self.CELoss(xc3_sof[species_mask], species_gt)
                total_loss += batch_loss.item()
                num_batches += 1

        metrics = {
            'loss': total_loss / max(1, num_batches),
            'family_acc': 100. * family_correct / max(1, family_total),
            'genus_acc': 100. * genus_correct / max(1, genus_total),
            'species_acc': 100. * species_correct / max(1, species_total),
            'gender_acc': 100. * gender_correct / max(1, gender_total),
        }
        print(f"  [{name}] 科: {metrics['family_acc']:.2f}%, 属: {metrics['genus_acc']:.2f}%, "
              f"种: {metrics['species_acc']:.2f}%, 性别: {metrics['gender_acc']:.2f}%, "
              f"损失: {metrics['loss']:.4f}")
        self.model.train()
        return metrics

    def _save_history(self, history):
        path = os.path.join(self.save_dir, f'fscil_base_history_{self.save_name}.txt')
        headers = list(history.keys())
        num_epochs = len(history.get('epoch', []))
        with open(path, 'w') as f:
            f.write(",".join(headers) + "\n")
            for i in range(num_epochs):
                row = [str(history[h][i] if i < len(history[h]) else 'N/A') for h in headers]
                f.write(",".join(row) + "\n")
        print(f"训练历史已保存至: {path}")


# ========================= 增量阶段 =========================

class FSCILIncrementalSession:
    """
    FSCIL 增量阶段:
    冻结模型 backbone，使用 few-shot 支持集计算新类原型，
    通过 NCM 分类器完成所有类别 (旧 + 新) 的推理。
    """

    def __init__(self, model, device, prototype_manager=None, ncm_mode='hierarchical'):
        self.model = model
        self.device = device
        self.proto_mgr = prototype_manager or EnhancedPrototypeManager(feat_dim=512, device=device)
        self.session_id = 0
        self.session_class_ranges = {}  # {session_id: [class_id_list]}
        self.ncm_mode = ncm_mode  # 'single', 'hierarchical', 'multi_proto'

    def load_base_prototypes(self, prototype_path):
        """加载基础阶段的原型"""
        self.proto_mgr.load(prototype_path, device=self.device)
        base_classes = sorted(self.proto_mgr.prototypes.keys())
        self.session_class_ranges[0] = base_classes
        print(f"[Session 0] 基础类别: {base_classes}")

    def add_incremental_session(self, support_loader_or_list, new_class_offset=None):
        """
        添加一个增量学习 session。
        Args:
            support_loader_or_list: few-shot 支持集 (DataLoader 或 list of (tensor, class_id))
            new_class_offset: 新类别 ID 偏移 (默认自动接续)
        Returns:
            本次 session 新增的类别 ID 列表
        """
        self.session_id += 1

        if new_class_offset is None:
            existing_max = max(self.proto_mgr.prototypes.keys()) if self.proto_mgr.prototypes else -1
            new_class_offset = existing_max + 1

        # 冻结模型
        self.model.freeze_backbone()

        # 为新类别计算原型
        new_class_ids = self.proto_mgr.update_prototypes_few_shot(
            self.model, support_loader_or_list, self.device, new_class_offset=0
        )

        self.session_class_ranges[self.session_id] = new_class_ids
        print(f"[Session {self.session_id}] 新增类别: {new_class_ids}")
        return new_class_ids

    @torch.no_grad()
    def evaluate_ncm(self, dataloader, dataset='Insect', metric='cosine', split_name='Test'):
        """
        使用 NCM 分类器在所有可见类别上评估。
        支持三种 NCM 模式:
          - 'single': 传统单级别 species 特征 NCM
          - 'hierarchical': 融合 order/family/species 三级特征 NCM
          - 'multi_proto': 多子原型 NCM (取最近子原型距离)
        Args:
            dataloader: 数据加载器 (验证集或测试集)
            dataset: 数据集名称
            metric: 距离度量 ('cosine' or 'euclidean')
            split_name: 数据分割名称 ('Validation' 或 'Test')，用于区分输出
        Returns:
            evaluation_results: dict
        """
        self.model.eval()
        all_preds = []
        all_labels = []
        all_gender_preds = []
        all_gender_labels = []

        use_enhanced = isinstance(self.proto_mgr, EnhancedPrototypeManager)

        for inputs, targets, gender_targets in dataloader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            gender_targets = gender_targets.to(self.device)

            # 提取特征
            feat_dict = self.model.extract_features(inputs)
            species_feats = feat_dict['species_feat']

            # species 级别 NCM 分类
            species_mask = targets > 6
            if species_mask.sum() > 0:
                species_gt = (targets[species_mask] - 7).clamp(0, 999)

                if use_enhanced and self.ncm_mode == 'hierarchical':
                    # 层次化 NCM: 融合 order/family/species 三级相似度
                    masked_feat_dict = {
                        'order_feat': feat_dict['order_feat'][species_mask],
                        'family_feat': feat_dict['family_feat'][species_mask],
                        'species_feat': feat_dict['species_feat'][species_mask],
                    }
                    predictions, similarities = self.proto_mgr.hierarchical_ncm_classify(
                        masked_feat_dict, metric=metric
                    )
                elif use_enhanced and self.ncm_mode == 'multi_proto':
                    # 多子原型 NCM
                    query_feats = species_feats[species_mask]
                    predictions, similarities = self.proto_mgr.multi_proto_ncm_classify(
                        query_feats, metric=metric
                    )
                else:
                    # 传统单级别 NCM
                    query_feats = species_feats[species_mask]
                    predictions, similarities = self.proto_mgr.ncm_classify(query_feats, metric=metric)

                all_preds.extend(predictions.cpu().tolist())
                all_labels.extend(species_gt.cpu().tolist())

            # 性别评估 (使用原有分类头)
            xc1_sig = self.model.classifier_1(feat_dict['order_feat'])
            _, family_preds = torch.max(xc1_sig, 1)
            MOSQUITO_FAMILY_IDX = 0
            is_mosquito = (family_preds == MOSQUITO_FAMILY_IDX)
            has_gender = (gender_targets > 0)
            eval_gender_mask = is_mosquito & has_gender
            if eval_gender_mask.sum() > 0:
                y_gender = self.model.gender_classifier(feat_dict['gender_feat'])
                _, gender_preds = torch.max(y_gender[eval_gender_mask], 1)
                gender_gt = gender_targets[eval_gender_mask] - 1
                all_gender_preds.extend(gender_preds.cpu().tolist())
                all_gender_labels.extend(gender_gt.cpu().tolist())

        # 计算指标
        all_preds_t = torch.tensor(all_preds)
        all_labels_t = torch.tensor(all_labels)

        total = len(all_preds_t)
        correct = (all_preds_t == all_labels_t).sum().item() if total > 0 else 0
        species_acc = 100.0 * correct / max(1, total)

        gender_total = len(all_gender_preds)
        gender_preds_t = torch.tensor(all_gender_preds) if gender_total > 0 else torch.tensor([])
        gender_labels_t = torch.tensor(all_gender_labels) if gender_total > 0 else torch.tensor([])
        gender_correct = (gender_preds_t == gender_labels_t).sum().item() if gender_total > 0 else 0
        gender_acc = 100.0 * gender_correct / max(1, gender_total)

        # 按 session 细分准确率
        session_accs = {}
        for sid, class_ids in self.session_class_ranges.items():
            mask = torch.tensor([l in class_ids for l in all_labels])
            if mask.sum() > 0:
                session_correct = (all_preds_t[mask] == all_labels_t[mask]).sum().item()
                session_accs[sid] = 100.0 * session_correct / mask.sum().item()
            else:
                session_accs[sid] = 0.0

        # 按类别细分准确率 (per-class accuracy)
        per_class_acc = {}
        unique_labels = sorted(set(all_labels))
        for cid in unique_labels:
            mask = (all_labels_t == cid)
            if mask.sum() > 0:
                cls_correct = (all_preds_t[mask] == all_labels_t[mask]).sum().item()
                per_class_acc[cid] = {
                    'acc': 100.0 * cls_correct / mask.sum().item(),
                    'correct': cls_correct,
                    'total': mask.sum().item(),
                }

        results = {
            'split': split_name,
            'overall_species_acc': species_acc,
            'gender_acc': gender_acc,
            'total_samples': total,
            'correct': correct,
            'session_accs': session_accs,
            'per_class_acc': per_class_acc,
            'num_classes': len(self.proto_mgr.prototypes),
        }

        print(f"\n{'='*55}")
        print(f"  NCM {split_name} 评估结果 (度量: {metric})")
        print(f"  总类别数: {results['num_classes']}")
        print(f"  种级别准确率: {species_acc:.2f}% ({correct}/{total})")
        print(f"  性别准确率: {gender_acc:.2f}% ({gender_correct}/{gender_total})")
        for sid, acc in session_accs.items():
            label = "基础" if sid == 0 else f"增量-{sid}"
            print(f"  Session {sid} ({label}) 准确率: {acc:.2f}%")
        if per_class_acc:
            print(f"  --- 各类别准确率 ---")
            for cid in sorted(per_class_acc.keys()):
                info = per_class_acc[cid]
                print(f"    类别 {cid}: {info['acc']:.2f}% ({info['correct']}/{info['total']})")
        print(f"{'='*55}\n")

        return results

    def evaluate_val_and_test(self, valloader, testloader, dataset='Insect', metric='cosine'):
        """
        同时在验证集和测试集上进行 NCM 评估，输出对比报告。
        Args:
            valloader: 验证集 DataLoader
            testloader: 测试集 DataLoader
            dataset: 数据集名称
            metric: NCM 距离度量
        Returns:
            (val_results, test_results): 分别为验证集和测试集的评估结果 dict
        """
        print(f"\n{'#'*60}")
        print(f"#  增量阶段评估: Session {self.session_id}  (度量: {metric})")
        print(f"#  已注册类别数: {len(self.proto_mgr.prototypes)}")
        print(f"{'#'*60}")

        print("\n>>> 验证集评估:")
        val_results = self.evaluate_ncm(valloader, dataset=dataset, metric=metric, split_name='Validation')

        print(">>> 测试集评估:")
        test_results = self.evaluate_ncm(testloader, dataset=dataset, metric=metric, split_name='Test')

        # 对比汇总
        print(f"\n{'='*55}")
        print(f"  验证集 vs 测试集 对比汇总 (Session {self.session_id})")
        print(f"  {'指标':<20} {'验证集':>12} {'测试集':>12}")
        print(f"  {'-'*44}")
        print(f"  {'种级别准确率':<20} {val_results['overall_species_acc']:>11.2f}% {test_results['overall_species_acc']:>11.2f}%")
        print(f"  {'性别准确率':<20} {val_results['gender_acc']:>11.2f}% {test_results['gender_acc']:>11.2f}%")
        for sid in sorted(set(list(val_results['session_accs'].keys()) + list(test_results['session_accs'].keys()))):
            label = "基础" if sid == 0 else f"增量-{sid}"
            v_acc = val_results['session_accs'].get(sid, 0.0)
            t_acc = test_results['session_accs'].get(sid, 0.0)
            print(f"  {f'Session {sid} ({label})':<20} {v_acc:>11.2f}% {t_acc:>11.2f}%")
        print(f"{'='*55}\n")

        return val_results, test_results

    def save_session_state(self, path):
        """保存增量 session 状态"""
        state = {
            'session_id': self.session_id,
            'session_class_ranges': self.session_class_ranges,
        }
        self.proto_mgr.save(path)
        meta_path = path.replace('.pth', '_meta.pth')
        torch.save(state, meta_path)
        print(f"[FSCIL] Session 状态已保存至 {path} 和 {meta_path}")

    def load_session_state(self, path):
        """加载增量 session 状态"""
        self.proto_mgr.load(path, device=self.device)
        meta_path = path.replace('.pth', '_meta.pth')
        if os.path.exists(meta_path):
            state = torch.load(meta_path, map_location='cpu', weights_only=False)
            self.session_id = state['session_id']
            self.session_class_ranges = state['session_class_ranges']
        print(f"[FSCIL] 已恢复至 Session {self.session_id}")


# ========================= 命令行入口 =========================

def parse_args():
    parser = argparse.ArgumentParser(description='FSCIL with FACT for Insect Classification')
    parser.add_argument('--mode', type=str, default='base', choices=['base', 'incremental', 'eval'],
                        help='运行模式: base=基础训练, incremental=增量学习, eval=NCM评估')
    parser.add_argument('--backbone', type=str, default='resnet18',
                        help='backbone: resnet18, resnet50, mobilenet_v2, efficientnet_b0, shufflenet_v2')
    parser.add_argument('--pretrained', action='store_true', default=False,
                        help='使用 ImageNet 预训练权重')
    parser.add_argument('--dataset', type=str, default='Insect')
    parser.add_argument('--epoch', type=int, default=300, help='基础训练轮次')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--img_size', type=int, default=448)
    parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--worker', type=int, default=2)

    # FACT 相关
    parser.add_argument('--enable_fact', action='store_true', default=True,
                        help='启用 FACT 前向兼容性训练')
    parser.add_argument('--fact_weight', type=float, default=1,
                        help='FACT 损失权重')
    parser.add_argument('--num_virtual', type=int, default=5,
                        help='每个真实原型生成的虚拟原型数量')
    parser.add_argument('--fact_temperature', type=float, default=0.1,
                        help='FACT 对比学习温度')
    parser.add_argument('--proto_update_freq', type=int, default=5,
                        help='原型更新频率 (每 N 个 epoch)')

    # 增量阶段
    parser.add_argument('--base_model', type=str, default='',
                        help='基础阶段训练好的模型路径')
    parser.add_argument('--prototype_path', type=str, default='',
                        help='基础原型文件路径')
    parser.add_argument('--novel_data_dir', type=str, default='',
                        help='新类别数据目录')
    parser.add_argument('--novel_list', type=str, default=r'D:\LNF\HRN-main - fork\Datasets\Blood_sucking_insect\train_60_novel_1.txt',
                        help='新类别标注文件 (few-shot 支持集，用于计算新类原型)')
    parser.add_argument('--novel_val_list', type=str, default=r'D:\LNF\HRN-main - fork\Datasets\Blood_sucking_insect\val_20_novel_1.txt',
                        help='新类别验证集标注文件 (合并基础+新类验证数据评估)')
    parser.add_argument('--novel_test_list', type=str, default=r'D:\LNF\HRN-main - fork\Datasets\Blood_sucking_insect\test_20_novel_1.txt',
                        help='新类别测试集标注文件 (合并基础+新类测试数据评估)')
    parser.add_argument('--num_shots', type=int, default=5,
                        help='每个新类别的 few-shot 数量')
    parser.add_argument('--ncm_metric', type=str, default='cosine',
                        choices=['cosine', 'euclidean'], help='NCM 分类器距离度量')

    # 增强型 NCM 参数
    parser.add_argument('--ncm_mode', type=str, default='hierarchical',
                        choices=['single', 'hierarchical', 'multi_proto'],
                        help='NCM 模式: single=单级别, hierarchical=层次化融合, multi_proto=多子原型')
    parser.add_argument('--dc_num_sampled', type=int, default=750,
                        help='分布校准时生成的幻觉样本数量')
    parser.add_argument('--dc_alpha', type=float, default=0.21,
                        help='Tukey 变换 alpha 参数 (越小变换越强)')
    parser.add_argument('--num_sub_prototypes', type=int, default=1,
                        help='每个类别存储的子原型数量 (1=单原型, >1=多原型)')
    parser.add_argument('--level_weight_order', type=float, default=0.1,
                        help='层次化 NCM 中 order 级权重')
    parser.add_argument('--level_weight_family', type=float, default=0.2,
                        help='层次化 NCM 中 family 级权重')
    parser.add_argument('--level_weight_species', type=float, default=0.7,
                        help='层次化 NCM 中 species 级权重')
    parser.add_argument('--use_enhanced_proto', action='store_true', default=True,
                        help='使用增强型原型管理器 (分布校准 + 层次化 NCM)')

    # Multi-trial & CSV 输出
    parser.add_argument('--multi_trial', type=int, default=1,
                        help='对 few-shot 支持集进行多次随机采样试验 (≥2 时报告 mean±std)')
    parser.add_argument('--save_csv', type=str, default='',
                        help='将评估结果 append 到指定 CSV 文件 (如 fscil_results.csv)')

    return parser.parse_args()


def _save_incremental_report(path, session_id, val_results, test_results, metric):
    """保存增量阶段评估报告到文件"""
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"{'='*60}\n")
        f.write(f"  增量学习评估报告  Session {session_id}  (度量: {metric})\n")
        f.write(f"{'='*60}\n\n")

        for split_name, results in [('验证集 (Validation)', val_results), ('测试集 (Test)', test_results)]:
            f.write(f"--- {split_name} ---\n")
            f.write(f"  总类别数: {results['num_classes']}\n")
            f.write(f"  种级别准确率: {results['overall_species_acc']:.2f}% ({results['correct']}/{results['total_samples']})\n")
            f.write(f"  性别准确率: {results['gender_acc']:.2f}%\n")
            for sid, acc in results['session_accs'].items():
                label = "基础" if sid == 0 else f"增量-{sid}"
                f.write(f"  Session {sid} ({label}) 准确率: {acc:.2f}%\n")
            if results.get('per_class_acc'):
                f.write(f"  各类别准确率:\n")
                for cid in sorted(results['per_class_acc'].keys()):
                    info = results['per_class_acc'][cid]
                    f.write(f"    类别 {cid}: {info['acc']:.2f}% ({info['correct']}/{info['total']})\n")
            f.write("\n")

        f.write(f"--- 验证集 vs 测试集 对比 ---\n")
        f.write(f"  {'指标':<20} {'验证集':>12} {'测试集':>12}\n")
        f.write(f"  {'-'*44}\n")
        f.write(f"  {'种级别准确率':<20} {val_results['overall_species_acc']:>11.2f}% {test_results['overall_species_acc']:>11.2f}%\n")
        f.write(f"  {'性别准确率':<20} {val_results['gender_acc']:>11.2f}% {test_results['gender_acc']:>11.2f}%\n")
    print(f"[report] 增量评估报告已保存: {path}")


def main():
    args = parse_args()
    set_global_seed(args.seed)

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    print(f"[mode] {args.mode}")
    print(f"[backbone] {args.backbone}")

    # === 数据变换 ===
    transform_train = transforms.Compose([
        transforms.RandomRotation(60, expand=True),
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.4, hue=0.2),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.05)),
    ])
    transform_val_test = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # === 数据集配置 ===
    if args.dataset == 'Insect-base':
        data_dir = r'D:\LNF\HRN-main\Datasets\Blood_sucking_insect'
        train_list = r'D:\LNF\HRN-main\Datasets\Blood_sucking_insect\train_60.txt'
        val_list = r'D:\LNF\HRN-main\Datasets\Blood_sucking_insect\val_20.txt'
        test_list = r'D:\LNF\HRN-main\Datasets\Blood_sucking_insect\test_20.txt'

        trees = [
            [7, 0, 5], [8, 0, 5], [11, 2, 5], [12, 3, 5],
            [9, 1, 5], [10, 1, 5], [13, 4, 6],
        ]
        levels = 3
        total_nodes = 14
        num_base_classes = 7

    if args.dataset == 'Insect':
        data_dir = r'D:\LNF\HRN-main\Datasets\Blood_sucking_insect'
        train_list = r'D:\LNF\HRN-main\Datasets\Blood_sucking_insect\train_60_base.txt'
        val_list = r'D:\LNF\HRN-main\Datasets\Blood_sucking_insect\val_20_base.txt'
        test_list = r'D:\LNF\HRN-main\Datasets\Blood_sucking_insect\test_20_base.txt'

        trees = [
            [7, 0, 5], [8, 0, 5], [11, 2, 5], [12, 3, 5],
            [9, 1, 5], [10, 1, 5], [13, 4, 6],
        ]
        levels = 3
        total_nodes = 14
        num_base_classes = 7
    # === 构建模型 ===
    feat_extractor, feat_channels = get_backbone_by_name(args.backbone, pretrained=args.pretrained)

    # 模型架构始终使用 'Insect' (分类头结构相同，与 base/novel 拆分无关)
    model_dataset = 'Insect'
    net = HybridGatedModel(
        feat_extractor, feat_channels, 1024, model_dataset,
        enable_fact=args.enable_fact,
        num_base_classes=num_base_classes,
        num_virtual_per_class=args.num_virtual,
        fact_temperature=args.fact_temperature,
        fact_lambda=0.5,
    )
    net.to(device)

    save_dir = f'./models_fscil_{args.dataset}'
    save_name = f'{args.dataset}_{args.epoch}_{args.img_size}_{args.backbone}_fscil'

    # =====================
    # 基础阶段训练
    # =====================
    if args.mode == 'base':
        trainset = InsectDataset(data_dir, train_list, transform_train, re_level='genus', proportion=1.0)
        valset = InsectDataset(data_dir, val_list, transform_val_test, re_level='class', proportion=1.0)
        testset = InsectDataset(data_dir, test_list, transform_val_test, re_level='class', proportion=1.0)

        g = torch.Generator()
        g.manual_seed(args.seed)

        trainloader = torch.utils.data.DataLoader(
            trainset, batch_size=args.batch, shuffle=True, num_workers=args.worker,
            drop_last=True, generator=g
        )
        valloader = torch.utils.data.DataLoader(
            valset, batch_size=args.batch, shuffle=False, num_workers=args.worker
        )
        testloader = torch.utils.data.DataLoader(
            testset, batch_size=args.batch, shuffle=False, num_workers=args.worker
        )

        CELoss = nn.CrossEntropyLoss()
        tree = TreeLoss(trees, total_nodes, levels, device)

        # 加载预训练模型 (如果提供)
        if args.base_model and os.path.exists(args.base_model):
            state = torch.load(args.base_model, map_location='cpu', weights_only=False)
            net.load_state_dict(state, strict=False)
            print(f"[checkpoint] 从 {args.base_model} 加载 (strict=False)")

        # 优化器 (包括 FACT 虚拟原型生成器参数)
        param_groups = [
            {'params': net.conv_block1.parameters(), 'lr': 1e-5},
            {'params': net.conv_block2.parameters(), 'lr': 1e-5},
            {'params': net.fc1.parameters(), 'lr': 1e-5},
            {'params': net.fc2.parameters(), 'lr': 1e-5},
            {'params': net.classifier_1.parameters(), 'lr': 1e-5},
            {'params': net.classifier_2.parameters(), 'lr': 1e-5},
            {'params': net.conv_block3.parameters(), 'lr': 1e-6},
            {'params': net.fc3.parameters(), 'lr': 1e-6},
            {'params': net.classifier_3.parameters(), 'lr': 1e-6},
            {'params': net.classifier_3_1.parameters(), 'lr': 1e-6},
            {'params': net.features.parameters(), 'lr': 1e-5},
            {'params': net.gender_branch.parameters(), 'lr': 1e-5},
            {'params': net.gender_classifier.parameters(), 'lr': 1e-5},
        ]
        if args.enable_fact:
            param_groups.append(
                {'params': net.virtual_proto_generator.parameters(), 'lr': 1e-4}
            )

        optimizer = optim.AdamW(param_groups, weight_decay=1e-4)
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch, eta_min=1e-6)

        trainer = FSCILBaseTrainer(
            model=net, trainloader=trainloader, valloader=valloader, testloader=testloader,
            optimizer=optimizer, scheduler=scheduler, device=device, dataset=args.dataset,
            CELoss=CELoss, tree=tree, save_dir=save_dir, save_name=save_name,
            fact_weight=args.fact_weight, proto_update_freq=args.proto_update_freq,
        )

        trainer.train(num_epochs=args.epoch)

    # =====================
    # 增量阶段
    # =====================
    elif args.mode == 'incremental':
        if not args.base_model or not os.path.exists(args.base_model):
            print("[error] 增量模式需要 --base_model 指向基础阶段训练好的模型")
            sys.exit(1)

        # 加载基础模型 —— 自动检测文件类型（模型权重 vs 原型文件）
        state = torch.load(args.base_model, map_location='cpu', weights_only=False)
        explicit_proto_path = None  # 如果 --base_model 实际是原型文件，记录下来

        if isinstance(state, dict) and 'prototypes' in state:
            # --base_model 指向的是原型文件，而非模型权重
            print(f"[warning] --base_model 指向的是原型文件: {args.base_model}")
            print("[info] 尝试自动查找对应的模型权重文件...")
            explicit_proto_path = args.base_model  # 把这个文件当作原型用

            # 依次尝试以下位置
            best_base_path = os.path.join(save_dir, f'best_base_{save_name}.pth')
            hybrid_model_path = os.path.join(
                f'./models_hybrid_gated_{args.dataset}',
                f'model_best_{args.dataset}_{args.epoch}_{args.img_size}_p1.0_bz{args.batch}_{args.backbone}_with_gender.pth'
            )

            model_loaded = False
            for candidate in [best_base_path, hybrid_model_path]:
                if os.path.exists(candidate):
                    state = torch.load(candidate, map_location='cpu', weights_only=False)
                    load_result = net.load_state_dict(state, strict=False)
                    matched = len(net.state_dict()) - len(load_result.missing_keys)
                    print(f"[checkpoint] 从 {candidate} 加载模型权重 ({matched}/{len(net.state_dict())} 参数匹配)")
                    model_loaded = True
                    break

            if not model_loaded:
                print(f"[error] 无法找到模型权重文件! 尝试过:")
                print(f"  {best_base_path}")
                print(f"  {hybrid_model_path}")
                print("请使用 --base_model 指定模型权重 (.pth state_dict) 路径")
                sys.exit(1)
        else:
            # 正常的模型权重文件
            load_result = net.load_state_dict(state, strict=False)
            matched = len(net.state_dict()) - len(load_result.missing_keys)
            print(f"[checkpoint] 基础模型已加载: {args.base_model} ({matched}/{len(net.state_dict())} 参数匹配)")
            if matched == 0:
                print(f"[error] 模型权重完全不匹配! 请检查 --base_model 文件是否正确")
                sys.exit(1)

        net.to(device)

        # 初始化增强型原型管理器
        if args.use_enhanced_proto:
            proto_mgr = EnhancedPrototypeManager(
                feat_dim=512, device=device,
                num_sub_prototypes=args.num_sub_prototypes,
                dc_num_sampled=args.dc_num_sampled,
                dc_alpha=args.dc_alpha,
            )
            proto_mgr.level_weights = {
                'order': args.level_weight_order,
                'family': args.level_weight_family,
                'species': args.level_weight_species,
            }
            print(f"[proto] 使用增强型原型管理器 (DC={args.dc_num_sampled}, alpha={args.dc_alpha}, "
                  f"sub_proto={args.num_sub_prototypes}, mode={args.ncm_mode})")
            print(f"[proto] 层次权重: order={args.level_weight_order}, "
                  f"family={args.level_weight_family}, species={args.level_weight_species}")
        else:
            proto_mgr = PrototypeManager(feat_dim=512, device=device)

        fscil_session = FSCILIncrementalSession(net, device,
                                                 prototype_manager=proto_mgr,
                                                 ncm_mode=args.ncm_mode)

        # 加载基础原型 (优先使用显式原型路径，其次 --prototype_path，最后自动推断)
        proto_path = explicit_proto_path or args.prototype_path or os.path.join(save_dir, f'prototypes_{save_name}.pth')
        need_reextract = False
        if os.path.exists(proto_path):
            fscil_session.load_base_prototypes(proto_path)
            # ★ 检查: 如果增强原型管理器缺少分布统计量或多级原型，需要重新提取
            if args.use_enhanced_proto and isinstance(fscil_session.proto_mgr, EnhancedPrototypeManager):
                epm = fscil_session.proto_mgr
                if not epm.is_base_stats_ready:
                    print(f"[warning] 原型文件缺少分布统计量 (旧格式)，将从训练数据重新提取...")
                    need_reextract = True
                elif not epm.level_prototypes.get('order') or not epm.level_prototypes.get('family'):
                    print(f"[warning] 原型文件缺少 order/family 层次原型，将从训练数据重新提取...")
                    need_reextract = True
        else:
            print(f"[warning] 基础原型文件不存在: {proto_path}")
            need_reextract = True

        if need_reextract:
            print("[info] 从训练数据重新提取基础原型 (含多级原型 + 分布统计量)...")
            trainset = InsectDataset(data_dir, train_list, transform_val_test, re_level='class', proportion=1.0)
            tmploader = torch.utils.data.DataLoader(trainset, batch_size=args.batch, shuffle=False, num_workers=args.worker)
            fscil_session.proto_mgr.extract_prototypes_from_loader(net, tmploader, device, args.dataset)
            fscil_session.session_class_ranges[0] = sorted(fscil_session.proto_mgr.prototypes.keys())
            # 保存新格式原型文件以便下次直接加载
            enhanced_proto_path = proto_path.replace('.pth', '_enhanced.pth')
            fscil_session.proto_mgr.save(enhanced_proto_path)
            print(f"[info] 增强原型已保存至 {enhanced_proto_path} (下次可直接使用)")

        # --- 构建验证集 DataLoader (仅建一次，所有 trial 共用) ---
        base_valset = InsectDataset(data_dir, val_list, transform_val_test, re_level='class', proportion=1.0)
        if args.novel_val_list and os.path.exists(args.novel_val_list):
            novel_valset = InsectDataset(
                args.novel_data_dir or data_dir, args.novel_val_list,
                transform_val_test, re_level='class', proportion=1.0
            )
            combined_valset = torch.utils.data.ConcatDataset([base_valset, novel_valset])
            print(f"[data] 验证集: 基础 {len(base_valset)} + 新类 {len(novel_valset)} = {len(combined_valset)} 样本")
        else:
            combined_valset = base_valset
            print(f"[data] 验证集: 基础 {len(base_valset)} 样本 (未提供新类验证数据)")
        valloader = torch.utils.data.DataLoader(
            combined_valset, batch_size=args.batch, shuffle=False, num_workers=args.worker
        )

        # --- 构建测试集 DataLoader ---
        base_testset = InsectDataset(data_dir, test_list, transform_val_test, re_level='class', proportion=1.0)
        if args.novel_test_list and os.path.exists(args.novel_test_list):
            novel_testset = InsectDataset(
                args.novel_data_dir or data_dir, args.novel_test_list,
                transform_val_test, re_level='class', proportion=1.0
            )
            combined_testset = torch.utils.data.ConcatDataset([base_testset, novel_testset])
            print(f"[data] 测试集: 基础 {len(base_testset)} + 新类 {len(novel_testset)} = {len(combined_testset)} 样本")
        else:
            combined_testset = base_testset
            print(f"[data] 测试集: 基础 {len(base_testset)} 样本 (未提供新类测试数据)")
        testloader = torch.utils.data.DataLoader(
            combined_testset, batch_size=args.batch, shuffle=False, num_workers=args.worker
        )

        # --- 加载 novel 全集 (用于后续每轮 trial 采样) ---
        novel_dataset_full = None
        if args.novel_list and os.path.exists(args.novel_list):
            novel_dataset_full = InsectDataset(
                args.novel_data_dir or data_dir, args.novel_list,
                transform_val_test, re_level='class', proportion=1.0
            )
        else:
            print("[info] 未提供 --novel_list，仅评估已有基础类别")

        # ========== Multi-trial 循环 ==========
        num_trials = max(1, args.multi_trial)
        # 保存基础原型状态以便每轮 trial 前重置
        base_proto_state = copy.deepcopy(fscil_session.proto_mgr)
        base_session_ranges = copy.deepcopy(fscil_session.session_class_ranges)
        base_session_id = fscil_session.session_id

        trial_metrics = []  # 每轮的 (val_species_acc, test_species_acc, val_gender_acc, test_gender_acc, val_base_acc, test_base_acc, val_novel_acc, test_novel_acc)

        for trial_idx in range(num_trials):
            trial_seed = args.seed + trial_idx
            if num_trials > 1:
                print(f"\n{'*'*60}")
                print(f"*  Trial {trial_idx+1}/{num_trials}  (seed={trial_seed})")
                print(f"{'*'*60}")

            # 每轮 trial 复位原型到 base 状态
            fscil_session.proto_mgr = copy.deepcopy(base_proto_state)
            fscil_session.session_class_ranges = copy.deepcopy(base_session_ranges)
            fscil_session.session_id = base_session_id

            # 加载新类别 few-shot 支持集
            if novel_dataset_full is not None:
                novel_subset = few_shot_subset(novel_dataset_full, num_shots=args.num_shots, seed=trial_seed)
                novel_loader = torch.utils.data.DataLoader(
                    novel_subset, batch_size=args.batch, shuffle=False, num_workers=0
                )
                fscil_session.add_incremental_session(novel_loader)

            # 评估
            val_results, test_results = fscil_session.evaluate_val_and_test(
                valloader, testloader, dataset=args.dataset, metric=args.ncm_metric
            )

            # 收集指标
            val_base_acc = val_results['session_accs'].get(0, 0.0)
            test_base_acc = test_results['session_accs'].get(0, 0.0)
            # novel acc = 所有非 session-0 的加权平均
            val_novel_accs = [v for k, v in val_results['session_accs'].items() if k > 0]
            test_novel_accs = [v for k, v in test_results['session_accs'].items() if k > 0]
            val_novel_acc = np.mean(val_novel_accs) if val_novel_accs else 0.0
            test_novel_acc = np.mean(test_novel_accs) if test_novel_accs else 0.0

            trial_metrics.append({
                'val_species_acc': val_results['overall_species_acc'],
                'test_species_acc': test_results['overall_species_acc'],
                'val_gender_acc': val_results['gender_acc'],
                'test_gender_acc': test_results['gender_acc'],
                'val_base_acc': val_base_acc,
                'test_base_acc': test_base_acc,
                'val_novel_acc': val_novel_acc,
                'test_novel_acc': test_novel_acc,
            })

        # ========== Multi-trial 汇总 ==========
        metric_keys = list(trial_metrics[0].keys())
        means = {k: np.mean([m[k] for m in trial_metrics]) for k in metric_keys}
        stds  = {k: np.std([m[k] for m in trial_metrics])  for k in metric_keys}

        if num_trials > 1:
            print(f"\n{'='*65}")
            print(f"  Multi-trial 汇总 ({num_trials} trials, num_shots={args.num_shots})")
            print(f"  {'指标':<25} {'Mean':>10} {'± Std':>10}")
            print(f"  {'-'*50}")
            display_names = {
                'val_species_acc': '验证-种准确率',
                'test_species_acc': '测试-种准确率',
                'val_gender_acc': '验证-性别准确率',
                'test_gender_acc': '测试-性别准确率',
                'val_base_acc': '验证-基础类准确率',
                'test_base_acc': '测试-基础类准确率',
                'val_novel_acc': '验证-新类准确率',
                'test_novel_acc': '测试-新类准确率',
            }
            for k in metric_keys:
                print(f"  {display_names.get(k, k):<25} {means[k]:>9.2f}% {stds[k]:>9.2f}%")
            print(f"{'='*65}")

        # --- 保存 CSV ---
        if args.save_csv:
            csv_path = args.save_csv
            file_exists = os.path.exists(csv_path)
            with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if not file_exists or os.path.getsize(csv_path) == 0:
                    header = ['num_shots', 'num_trials', 'backbone', 'ncm_mode', 'seed',
                              'test_species_acc_mean', 'test_species_acc_std',
                              'val_species_acc_mean', 'val_species_acc_std',
                              'test_base_acc_mean', 'test_base_acc_std',
                              'test_novel_acc_mean', 'test_novel_acc_std',
                              'test_gender_acc_mean', 'test_gender_acc_std']
                    writer.writerow(header)
                row = [
                    args.num_shots, num_trials, args.backbone, args.ncm_mode, args.seed,
                    f"{means['test_species_acc']:.2f}", f"{stds['test_species_acc']:.2f}",
                    f"{means['val_species_acc']:.2f}", f"{stds['val_species_acc']:.2f}",
                    f"{means['test_base_acc']:.2f}", f"{stds['test_base_acc']:.2f}",
                    f"{means['test_novel_acc']:.2f}", f"{stds['test_novel_acc']:.2f}",
                    f"{means['test_gender_acc']:.2f}", f"{stds['test_gender_acc']:.2f}",
                ]
                writer.writerow(row)
            print(f"[csv] 结果已 append 至 {csv_path}")

        # 保存最后一轮 trial 的 session 状态和报告
        os.makedirs(save_dir, exist_ok=True)
        session_save_path = os.path.join(save_dir, f'session_{fscil_session.session_id}_prototypes.pth')
        fscil_session.save_session_state(session_save_path)

        report_path = os.path.join(save_dir, f'incremental_session_{fscil_session.session_id}_report_{save_name}.txt')
        _save_incremental_report(report_path, fscil_session.session_id, val_results, test_results, args.ncm_metric)

    # =====================
    # 仅评估 (NCM)
    # =====================
    elif args.mode == 'eval':
        if not args.base_model or not os.path.exists(args.base_model):
            print("[error] 评估模式需要 --base_model")
            sys.exit(1)

        state = torch.load(args.base_model, map_location='cpu', weights_only=False)
        # 同样检测是否是原型文件
        if isinstance(state, dict) and 'prototypes' in state:
            print(f"[warning] --base_model 指向原型文件: {args.base_model}")
            best_base_path = os.path.join(save_dir, f'best_base_{save_name}.pth')
            hybrid_model_path = os.path.join(
                f'./models_hybrid_gated_{args.dataset}',
                f'model_best_{args.dataset}_{args.epoch}_{args.img_size}_p1.0_bz{args.batch}_{args.backbone}_with_gender.pth'
            )
            model_loaded = False
            for candidate in [best_base_path, hybrid_model_path]:
                if os.path.exists(candidate):
                    state = torch.load(candidate, map_location='cpu', weights_only=False)
                    net.load_state_dict(state, strict=False)
                    print(f"[checkpoint] 模型权重加载自: {candidate}")
                    model_loaded = True
                    break
            if not model_loaded:
                print("[error] 无法找到模型权重文件")
                sys.exit(1)
        else:
            net.load_state_dict(state, strict=False)
        net.to(device)

        # 初始化增强型原型管理器
        if args.use_enhanced_proto:
            proto_mgr = EnhancedPrototypeManager(
                feat_dim=512, device=device,
                num_sub_prototypes=args.num_sub_prototypes,
                dc_num_sampled=args.dc_num_sampled,
                dc_alpha=args.dc_alpha,
            )
            proto_mgr.level_weights = {
                'order': args.level_weight_order,
                'family': args.level_weight_family,
                'species': args.level_weight_species,
            }
        else:
            proto_mgr = PrototypeManager(feat_dim=512, device=device)

        fscil_session = FSCILIncrementalSession(net, device,
                                                 prototype_manager=proto_mgr,
                                                 ncm_mode=args.ncm_mode)

        proto_path = args.prototype_path or os.path.join(save_dir, f'prototypes_{save_name}.pth')
        need_reextract = False
        if os.path.exists(proto_path):
            fscil_session.load_session_state(proto_path)
            # 检查是否缺少分布统计量或多级原型
            if args.use_enhanced_proto and isinstance(fscil_session.proto_mgr, EnhancedPrototypeManager):
                epm = fscil_session.proto_mgr
                if not epm.is_base_stats_ready or not epm.level_prototypes.get('order') or not epm.level_prototypes.get('family'):
                    print(f"[warning] 原型文件缺少多级/分布信息，将从训练数据重新提取...")
                    need_reextract = True
        else:
            need_reextract = True

        if need_reextract:
            trainset = InsectDataset(data_dir, train_list, transform_val_test, re_level='class', proportion=1.0)
            tmploader = torch.utils.data.DataLoader(trainset, batch_size=args.batch, shuffle=False, num_workers=args.worker)
            fscil_session.proto_mgr.extract_prototypes_from_loader(net, tmploader, device, args.dataset)
            fscil_session.session_class_ranges[0] = sorted(fscil_session.proto_mgr.prototypes.keys())

        # 验证集
        valset = InsectDataset(data_dir, val_list, transform_val_test, re_level='class', proportion=1.0)
        valloader = torch.utils.data.DataLoader(
            valset, batch_size=args.batch, shuffle=False, num_workers=args.worker
        )
        # 测试集
        testset = InsectDataset(data_dir, test_list, transform_val_test, re_level='class', proportion=1.0)
        testloader = torch.utils.data.DataLoader(
            testset, batch_size=args.batch, shuffle=False, num_workers=args.worker
        )

        # 在验证集和测试集上同时评估
        val_results, test_results = fscil_session.evaluate_val_and_test(
            valloader, testloader, dataset=args.dataset, metric=args.ncm_metric
        )


if __name__ == '__main__':
    main()
