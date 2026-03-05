import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np
import math


class BasicConv(nn.Module):

    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True,
                 bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size,
                              stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5,
                                 momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


# ========================= FACT 相关模块 =========================

class VirtualPrototypeGenerator(nn.Module):
    """
    虚拟原型生成器 (FACT 核心组件)
    在基础训练阶段生成虚拟原型，为未来新类别预留特征空间。
    通过将真实类原型进行旋转变换来生成虚拟原型。
    """

    def __init__(self, feat_dim=512, num_virtual=10):
        """
        Args:
            feat_dim: 特征维度
            num_virtual: 每个真实原型生成的虚拟原型数量
        """
        super(VirtualPrototypeGenerator, self).__init__()
        self.feat_dim = feat_dim
        self.num_virtual = num_virtual

        # 可学习的旋转基底矩阵，用于将真实原型旋转到虚拟原型位置
        self.rotation_bases = nn.Parameter(
            torch.randn(num_virtual, feat_dim, feat_dim) * 0.01
        )

    def forward(self, real_prototypes):
        """
        从真实类原型生成虚拟原型。
        Args:
            real_prototypes: [num_base_classes, feat_dim] 真实类别的原型特征
        Returns:
            virtual_prototypes: [num_base_classes * num_virtual, feat_dim] 虚拟原型
        """
        batch_vps = []
        for i in range(self.num_virtual):
            # 构造旋转矩阵 (通过 Cayley 变换保证正交性)
            A = self.rotation_bases[i]
            skew = A - A.T  # 反对称矩阵
            I = torch.eye(self.feat_dim, device=A.device)
            # Cayley 变换: R = (I - S)(I + S)^{-1}
            rotation = torch.linalg.solve(I + skew, I - skew)
            # 应用旋转变换到每个真实原型
            vp = torch.mm(real_prototypes, rotation.T)
            batch_vps.append(vp)

        virtual_prototypes = torch.cat(batch_vps, dim=0)  # [num_base * num_virtual, feat_dim]
        return virtual_prototypes


class ForwardCompatibilityLoss(nn.Module):
    """
    前向兼容性损失 (FACT)
    确保虚拟原型与真实原型在特征空间中保持适当分离，
    同时虚拟原型之间也要分散，为新类别留出空间。
    """

    def __init__(self, temperature=0.1, lambda_vp=1.0):
        """
        Args:
            temperature: 对比学习温度系数
            lambda_vp: 虚拟原型损失的权重
        """
        super(ForwardCompatibilityLoss, self).__init__()
        self.temperature = temperature
        self.lambda_vp = lambda_vp

    def forward(self, features, labels, real_prototypes, virtual_prototypes):
        """
        计算前向兼容性损失。
        Args:
            features: [batch_size, feat_dim] 当前批次的特征
            labels: [batch_size] 当前批次的类别标签
            real_prototypes: [num_base_classes, feat_dim] 真实类别原型
            virtual_prototypes: [num_virtual_total, feat_dim] 虚拟原型
        Returns:
            loss: 前向兼容性损失
        """
        # 1. 归一化所有特征和原型
        features_norm = F.normalize(features, dim=1)
        real_proto_norm = F.normalize(real_prototypes, dim=1)
        virtual_proto_norm = F.normalize(virtual_prototypes, dim=1)

        # 2. 所有原型 (真实 + 虚拟)
        all_prototypes = torch.cat([real_proto_norm, virtual_proto_norm], dim=0)
        num_real = real_proto_norm.size(0)

        # 3. 计算样本到所有原型的相似度
        sim = torch.mm(features_norm, all_prototypes.T) / self.temperature  # [B, num_real + num_virtual]

        # 4. 前向兼容性对比损失
        # 样本应该接近自己的真实原型，远离虚拟原型
        loss_fc = torch.tensor(0.0, device=features.device)
        valid_count = 0

        for i in range(features_norm.size(0)):
            label = labels[i].item()
            if label < 0 or label >= num_real:
                continue
            # 正样本: 该样本对应的真实原型
            pos_sim = sim[i, label]
            # 负样本: 所有虚拟原型
            neg_sim = sim[i, num_real:]  # [num_virtual_total]

            # InfoNCE-style loss
            logits = torch.cat([pos_sim.unsqueeze(0), neg_sim], dim=0)
            target = torch.zeros(1, dtype=torch.long, device=features.device)
            loss_fc += F.cross_entropy(logits.unsqueeze(0), target)
            valid_count += 1

        if valid_count > 0:
            loss_fc = loss_fc / valid_count

        # 5. 虚拟原型分散损失: 鼓励虚拟原型之间相互远离
        if virtual_proto_norm.size(0) > 1:
            vp_sim = torch.mm(virtual_proto_norm, virtual_proto_norm.T)
            # 去除对角线
            mask = ~torch.eye(vp_sim.size(0), dtype=torch.bool, device=vp_sim.device)
            vp_sim_offdiag = vp_sim[mask]
            # 最小化虚拟原型之间的相似度
            loss_disperse = torch.mean(torch.clamp(vp_sim_offdiag, min=0.0))
        else:
            loss_disperse = torch.tensor(0.0, device=features.device)

        total_loss = loss_fc + self.lambda_vp * loss_disperse
        return total_loss


class PrototypeManager:
    """
    原型管理器：
    - 在基础阶段训练后提取类原型 (类特征均值)
    - 在增量阶段管理新类别原型的添加
    - 实现 NCM (Nearest Class Mean) 分类
    """

    def __init__(self, feat_dim=512, device='cpu'):
        self.feat_dim = feat_dim
        self.device = device
        self.prototypes = {}         # {class_id: prototype_vector}
        self.prototype_counts = {}   # {class_id: sample_count} 用于在线更新

    def extract_prototypes_from_loader(self, model, dataloader, device, dataset='Insect'):
        """
        从数据加载器中提取各类别的原型特征 (类均值)。
        使用 species 级别的融合特征。
        """
        model.eval()
        class_features = {}
        class_counts = {}

        with torch.no_grad():
            for inputs, targets, gender_targets in dataloader:
                inputs = inputs.to(device)
                targets = targets.to(device)

                # 提取特征
                feat_dict = model.extract_features(inputs)
                species_feats = feat_dict['species_feat']  # [B, 512]

                # 按 species 级别的标签分组
                species_mask = targets > 6
                if species_mask.sum() == 0:
                    continue

                species_gt = (targets[species_mask] - 7).clamp(0, 6)
                species_features = species_feats[species_mask]

                for i in range(species_gt.size(0)):
                    cid = species_gt[i].item()
                    feat = species_features[i].cpu()
                    if cid not in class_features:
                        class_features[cid] = feat.unsqueeze(0)
                        class_counts[cid] = 1
                    else:
                        class_features[cid] = torch.cat([class_features[cid], feat.unsqueeze(0)], dim=0)
                        class_counts[cid] += 1

        # 计算类均值作为原型
        for cid in class_features:
            self.prototypes[cid] = class_features[cid].mean(dim=0).to(self.device)
            self.prototype_counts[cid] = class_counts[cid]

        print(f"[PrototypeManager] 共提取 {len(self.prototypes)} 个类别的原型")
        return self.prototypes

 

    def ncm_classify(self, features, metric='cosine'):
        """
        最近类均值 (NCM) 分类器。
        Args:
            features: [B, feat_dim] 待分类特征
            metric: 距离度量方式 ('cosine' or 'euclidean')
        Returns:
            predictions: [B] 预测的类别 ID
            similarities: [B, num_classes] 相似度矩阵
        """
        if not self.prototypes:
            raise RuntimeError("原型集为空，请先调用 extract_prototypes_from_loader 或 update_prototypes_few_shot")

        class_ids = sorted(self.prototypes.keys())
        proto_matrix = torch.stack([self.prototypes[cid] for cid in class_ids], dim=0).to(features.device)
        # proto_matrix: [num_classes, feat_dim]

        if metric == 'cosine':
            features_norm = F.normalize(features, dim=1)
            proto_norm = F.normalize(proto_matrix, dim=1)
            similarities = torch.mm(features_norm, proto_norm.T)  # [B, num_classes]
        elif metric == 'euclidean':
            # 负欧氏距离作为相似度
            dists = torch.cdist(features, proto_matrix, p=2)  # [B, num_classes]
            similarities = -dists
        else:
            raise ValueError(f"未知度量方式: {metric}")

        pred_indices = similarities.argmax(dim=1)  # [B]
        predictions = torch.tensor([class_ids[idx] for idx in pred_indices.cpu()],
                                   device=features.device, dtype=torch.long)
        return predictions, similarities

    def get_prototype_tensor(self):
        """返回所有原型组成的张量 [num_classes, feat_dim]，按类别 ID 排序"""
        if not self.prototypes:
            return None
        class_ids = sorted(self.prototypes.keys())
        return torch.stack([self.prototypes[cid] for cid in class_ids], dim=0)

    def save(self, path):
        """保存原型到文件"""
        torch.save({
            'prototypes': self.prototypes,
            'prototype_counts': self.prototype_counts,
            'feat_dim': self.feat_dim,
        }, path)
        print(f"[PrototypeManager] 原型已保存至 {path}")

    def load(self, path, device=None):
        """从文件加载原型"""
        data = torch.load(path, map_location='cpu', weights_only=False)
        self.prototypes = data['prototypes']
        self.prototype_counts = data['prototype_counts']
        self.feat_dim = data['feat_dim']
        if device:
            self.device = device
            for cid in self.prototypes:
                self.prototypes[cid] = self.prototypes[cid].to(device)
        print(f"[PrototypeManager] 从 {path} 加载了 {len(self.prototypes)} 个原型")


class EnhancedPrototypeManager:
    """
    增强版原型管理器 (针对 fine-grained FSCIL 优化):
    1. 分布校准 (Distribution Calibration): 利用基础类统计量校准 few-shot 新类原型
    2. 多级层次化原型: 存储 order/family/species 三个级别的原型
    3. 层次化 NCM: 融合多级相似度进行推理
    4. 多原型表示: 为每个类存储多个子原型以捕捉类内变异
    """

    def __init__(self, feat_dim=512, device='cpu', num_sub_prototypes=1,
                 dc_num_sampled=750, dc_alpha=0.21):
        """
        Args:
            feat_dim: 特征维度
            device: 计算设备
            num_sub_prototypes: 每个类别存储的子原型数量 (1=传统单原型, >1=多原型)
            dc_num_sampled: 分布校准时生成幻觉样本的数量
            dc_alpha: Tukey 变换的 alpha 参数 (越小变换越强)
        """
        self.feat_dim = feat_dim
        self.device = device
        self.num_sub_prototypes = num_sub_prototypes
        self.dc_num_sampled = dc_num_sampled
        self.dc_alpha = dc_alpha

        # --- 单级原型 (兼容旧接口) ---
        self.prototypes = {}           # {class_id: prototype_vector [feat_dim]}
        self.prototype_counts = {}     # {class_id: sample_count}

        # --- 多级层次化原型 ---
        self.level_prototypes = {
            'order': {},     # {class_id: [feat_dim]}  科级特征原型
            'family': {},    # {class_id: [feat_dim]}  属级特征原型
            'species': {},   # {class_id: [feat_dim]}  种级特征原型 (= self.prototypes)
        }

        # --- 分布校准所需的基础类统计量 ---
        self.base_class_means = {}     # {class_id: mean [feat_dim]}
        self.base_class_covs = {}      # {class_id: covariance [feat_dim, feat_dim]}
        self.base_class_features = {}  # {class_id: all_features [N, feat_dim]}  临时存储
        self.global_cov = None         # 所有基础类的全局协方差
        self.is_base_stats_ready = False

        # --- 多原型 ---
        self.sub_prototypes = {}       # {class_id: [num_sub, feat_dim]}

        # --- 层次化 NCM 权重 ---
        self.level_weights = {'order': 0.1, 'family': 0.2, 'species': 0.7}

    def extract_prototypes_from_loader(self, model, dataloader, device, dataset='Insect'):
        """
        从数据加载器中提取各级别的原型特征与分布统计量。
        """
        model.eval()
        class_features = {
            'order': {}, 'family': {}, 'species': {}
        }
        class_counts = {}

        with torch.no_grad():
            for inputs, targets, gender_targets in dataloader:
                inputs = inputs.to(device)
                targets = targets.to(device)

                feat_dict = model.extract_features(inputs)
                species_feats = feat_dict['species_feat']
                order_feats = feat_dict['order_feat']
                family_feats = feat_dict['family_feat']

                species_mask = targets > 6
                if species_mask.sum() == 0:
                    continue

                species_gt = (targets[species_mask] - 7).clamp(0, 999)
                sp_f = species_feats[species_mask]
                od_f = order_feats[species_mask]
                fm_f = family_feats[species_mask]

                for i in range(species_gt.size(0)):
                    cid = species_gt[i].item()
                    for level_name, feat_tensor in [('species', sp_f[i]),
                                                     ('order', od_f[i]),
                                                     ('family', fm_f[i])]:
                        feat = feat_tensor.cpu()
                        if cid not in class_features[level_name]:
                            class_features[level_name][cid] = [feat]
                        else:
                            class_features[level_name][cid].append(feat)
                    class_counts[cid] = class_counts.get(cid, 0) + 1

        # 计算各级原型 + 分布统计量
        for level_name in ['order', 'family', 'species']:
            for cid, feats_list in class_features[level_name].items():
                feat_stack = torch.stack(feats_list, dim=0)
                proto = feat_stack.mean(dim=0).to(self.device)
                self.level_prototypes[level_name][cid] = proto

                if level_name == 'species':
                    self.prototypes[cid] = proto
                    self.prototype_counts[cid] = class_counts.get(cid, len(feats_list))
                    self.base_class_features[cid] = feat_stack
                    self.base_class_means[cid] = feat_stack.mean(dim=0)
                    if feat_stack.size(0) > 1:
                        centered = feat_stack - feat_stack.mean(dim=0, keepdim=True)
                        self.base_class_covs[cid] = (centered.T @ centered) / (feat_stack.size(0) - 1)
                    else:
                        self.base_class_covs[cid] = torch.eye(self.feat_dim) * 0.01

        # 全局协方差 (用于 few-shot 分布校准)
        all_feats = []
        for cid, feats in self.base_class_features.items():
            all_feats.append(feats - feats.mean(dim=0, keepdim=True))
        if all_feats:
            all_centered = torch.cat(all_feats, dim=0)
            self.global_cov = (all_centered.T @ all_centered) / max(1, all_centered.size(0) - 1)
        else:
            self.global_cov = torch.eye(self.feat_dim) * 0.01
        self.is_base_stats_ready = True

        # 多原型 via K-Means (如果 num_sub_prototypes > 1)
        if self.num_sub_prototypes > 1:
            for cid, feats_list in class_features['species'].items():
                feat_stack = torch.stack(feats_list, dim=0)
                self.sub_prototypes[cid] = self._kmeans_sub_prototypes(
                    feat_stack, self.num_sub_prototypes
                ).to(self.device)
        else:
            for cid in self.prototypes:
                self.sub_prototypes[cid] = self.prototypes[cid].unsqueeze(0)

        print(f"[EnhancedProtoMgr] 提取 {len(self.prototypes)} 个类 (分布统计已就绪)")
        return self.prototypes

    def _kmeans_sub_prototypes(self, features, k, max_iter=20):
        """简单 K-Means 聚类生成 k 个子原型"""
        n = features.size(0)
        if n <= k:
            # 样本不够多，直接返回填充
            padded = features.clone()
            while padded.size(0) < k:
                padded = torch.cat([padded, features[:1]], dim=0)
            return padded[:k]

        # 随机初始化
        indices = torch.randperm(n)[:k]
        centroids = features[indices].clone()

        for _ in range(max_iter):
            # 分配
            dists = torch.cdist(features, centroids)
            assignments = dists.argmin(dim=1)
            # 更新
            new_centroids = torch.zeros_like(centroids)
            for j in range(k):
                members = features[assignments == j]
                if members.size(0) > 0:
                    new_centroids[j] = members.mean(dim=0)
                else:
                    new_centroids[j] = centroids[j]
            if torch.allclose(centroids, new_centroids, atol=1e-6):
                break
            centroids = new_centroids

        return centroids

    def _tukey_transform(self, x, alpha):
        """Tukey's Ladder of Powers 变换"""
        if abs(alpha) < 1e-8:
            return torch.log(torch.clamp(x, min=1e-8))
        else:
            return (torch.sign(x) * torch.abs(x).pow(alpha) - 1.0) / alpha

    def _inverse_tukey(self, y, alpha):
        """Tukey 逆变换"""
        if abs(alpha) < 1e-8:
            return torch.exp(y)
        else:
            inner = y * alpha + 1.0
            return torch.sign(inner) * torch.abs(inner).pow(1.0 / alpha)

    def _distribution_calibration(self, few_shot_features, alpha=None, num_sampled=None):
        """
        分布校准 (Distribution Calibration):
        利用基础类的分布统计量来校准 few-shot 新类的原型。
        基于: Yang et al., "Free Lunch for Few-shot Learning: Distribution Calibration" (ICLR 2021)

        核心思想: 新类别样本太少 → 均值/协方差估计不准 →
                  使用基础类的协方差作为先验来补偿新类的分布。

        Args:
            few_shot_features: [n_shot, feat_dim] 新类的 few-shot 特征
            alpha: Tukey 变换参数 (None 则使用默认)
            num_sampled: 生成幻觉样本的数量
        Returns:
            calibrated_prototype: [feat_dim] 校准后的原型
        """
        if alpha is None:
            alpha = self.dc_alpha
        if num_sampled is None:
            num_sampled = self.dc_num_sampled

        n_shot = few_shot_features.size(0)

        if not self.is_base_stats_ready or n_shot == 0:
            return few_shot_features.mean(dim=0)

        # 确保所有张量在 CPU 上计算 (避免 device 不一致)
        few_shot_features = few_shot_features.cpu()

        # 1. Tukey 变换 few-shot 特征
        fs_transformed = self._tukey_transform(few_shot_features, alpha)

        # 2. 计算 few-shot 的均值
        fs_mean = fs_transformed.mean(dim=0)

        # 3. 校准协方差: 使用基础类协方差的加权平均 + few-shot 自身协方差
        # 寻找与 few-shot 均值最近的 k 个基础类，用其协方差参数化
        fs_mean_raw = few_shot_features.mean(dim=0)
        base_dists = {}
        for cid, b_mean in self.base_class_means.items():
            dist = torch.norm(fs_mean_raw - b_mean.cpu()).item()
            base_dists[cid] = dist

        # 取最近 k=min(3, num_base) 个基础类
        k_nearest = min(3, len(base_dists))
        nearest_ids = sorted(base_dists.keys(), key=lambda c: base_dists[c])[:k_nearest]

        # 加权平均协方差 (距离越近权重越大)
        total_w = 0.0
        calibrated_cov = torch.zeros(self.feat_dim, self.feat_dim)
        for cid in nearest_ids:
            w = 1.0 / (base_dists[cid] + 1e-6)
            calibrated_cov += w * self.base_class_covs[cid].cpu()
            total_w += w
        calibrated_cov = calibrated_cov / max(total_w, 1e-8)

        # 混合: few-shot 自身协方差 (如果 n>1) + 基础类校准协方差
        if n_shot > 1:
            centered = fs_transformed - fs_mean.unsqueeze(0)
            fs_cov = (centered.T @ centered) / (n_shot - 1)
            # 越多 shot 越相信自身，越少 shot 越相信基础类先验
            lam = n_shot / (n_shot + k_nearest)
            calibrated_cov = lam * fs_cov + (1 - lam) * self._tukey_transform(calibrated_cov, alpha)
        else:
            calibrated_cov = self._tukey_transform(calibrated_cov.clamp(min=0), alpha)

        # 4. 添加正则化确保正定
        calibrated_cov = calibrated_cov + torch.eye(self.feat_dim) * 1e-4

        # 5. 从校准分布采样幻觉样本 (在 Tukey 空间)
        try:
            L = torch.linalg.cholesky(calibrated_cov)
            z = torch.randn(num_sampled, self.feat_dim)
            hallucinated_transformed = fs_mean.unsqueeze(0) + z @ L.T
        except RuntimeError:
            # cholesky 失败 → 回退到对角协方差
            diag_var = torch.diag(calibrated_cov).clamp(min=1e-6)
            z = torch.randn(num_sampled, self.feat_dim)
            hallucinated_transformed = fs_mean.unsqueeze(0) + z * diag_var.sqrt().unsqueeze(0)

        # 6. 逆 Tukey 变换回原始特征空间
        hallucinated = self._inverse_tukey(hallucinated_transformed, alpha)

        # 7. 合并原始 few-shot 特征 + 幻觉样本，计算校准后原型
        all_features = torch.cat([few_shot_features, hallucinated], dim=0)
        calibrated_prototype = all_features.mean(dim=0)

        return calibrated_prototype

    def update_prototypes_few_shot(self, model, support_set, device, new_class_offset=0):
        """
        使用 few-shot 支持集更新/添加新类别的原型 (含分布校准)。
        """
        model.eval()
        new_class_features = {'order': {}, 'family': {}, 'species': {}}

        with torch.no_grad():
            if isinstance(support_set, torch.utils.data.DataLoader):
                for inputs, targets, gender_targets in support_set:
                    inputs = inputs.to(device)
                    targets = targets.to(device)
                    feat_dict = model.extract_features(inputs)

                    species_mask = targets > 6
                    if species_mask.sum() == 0:
                        continue
                    species_gt = (targets[species_mask] - 7)

                    for level_name, feat_key in [('species', 'species_feat'),
                                                   ('order', 'order_feat'),
                                                   ('family', 'family_feat')]:
                        level_feats = feat_dict[feat_key][species_mask]
                        for i in range(species_gt.size(0)):
                            cid = species_gt[i].item() + new_class_offset
                            feat = level_feats[i].cpu()
                            if cid not in new_class_features[level_name]:
                                new_class_features[level_name][cid] = [feat]
                            else:
                                new_class_features[level_name][cid].append(feat)
            else:
                for img_tensor, cid in support_set:
                    img_tensor = img_tensor.unsqueeze(0).to(device) if img_tensor.dim() == 3 else img_tensor.to(device)
                    feat_dict = model.extract_features(img_tensor)
                    cid = cid + new_class_offset
                    for level_name, feat_key in [('species', 'species_feat'),
                                                   ('order', 'order_feat'),
                                                   ('family', 'family_feat')]:
                        feat = feat_dict[feat_key][0].cpu()
                        if cid not in new_class_features[level_name]:
                            new_class_features[level_name][cid] = [feat]
                        else:
                            new_class_features[level_name][cid].append(feat)

        new_class_ids = []
        for cid, feats_list in new_class_features['species'].items():
            feat_stack = torch.stack(feats_list, dim=0)
            n_shot = feat_stack.size(0)

            # ★ 分布校准: 当 shot 少时利用基础类统计量校准原型
            if self.is_base_stats_ready and n_shot <= 20:
                calibrated_proto = self._distribution_calibration(feat_stack)
                self.prototypes[cid] = calibrated_proto.to(self.device)
                print(f"    类别 {cid}: {n_shot}-shot → 分布校准原型 "
                      f"(生成 {self.dc_num_sampled} 幻觉样本)")
            else:
                self.prototypes[cid] = feat_stack.mean(dim=0).to(self.device)

            self.prototype_counts[cid] = n_shot
            self.level_prototypes['species'][cid] = self.prototypes[cid]

            # 多原型
            if self.num_sub_prototypes > 1 and n_shot >= self.num_sub_prototypes:
                self.sub_prototypes[cid] = self._kmeans_sub_prototypes(
                    feat_stack, self.num_sub_prototypes
                ).to(self.device)
            else:
                self.sub_prototypes[cid] = self.prototypes[cid].unsqueeze(0)

            new_class_ids.append(cid)

        # 更新非 species 级别原型
        for level_name in ['order', 'family']:
            for cid, feats_list in new_class_features[level_name].items():
                feat_stack = torch.stack(feats_list, dim=0)
                self.level_prototypes[level_name][cid] = feat_stack.mean(dim=0).to(self.device)

        print(f"[EnhancedProtoMgr] 新增 {len(new_class_ids)} 类 (分布校准), 总计 {len(self.prototypes)} 类")
        return new_class_ids

    def ncm_classify(self, features, metric='cosine'):
        """单级 NCM 分类 (兼容旧接口)"""
        return self._ncm_single_level(features, self.prototypes, metric)

    def hierarchical_ncm_classify(self, feat_dict, metric='cosine', weights=None):
        """
        层次化 NCM 分类: 融合 order/family/species 三级相似度。
        Args:
            feat_dict: dict 包含 'order_feat', 'family_feat', 'species_feat' (各为 [B, 512])
            metric: 距离度量
            weights: dict 如 {'order': 0.1, 'family': 0.2, 'species': 0.7}
        Returns:
            predictions: [B] 预测类别 ID
            combined_similarities: [B, num_classes] 加权融合相似度
        """
        if weights is None:
            weights = self.level_weights

        level_map = {
            'order': ('order_feat', self.level_prototypes['order']),
            'family': ('family_feat', self.level_prototypes['family']),
            'species': ('species_feat', self.level_prototypes['species']),
        }

        class_ids = sorted(self.prototypes.keys())
        B = feat_dict['species_feat'].size(0)
        combined_sim = torch.zeros(B, len(class_ids), device=feat_dict['species_feat'].device)

        for level_name, (feat_key, level_protos) in level_map.items():
            if not level_protos:
                continue
            feats = feat_dict[feat_key]
            w = weights.get(level_name, 0.0)
            if w <= 0:
                continue

            # 构建该级别的原型矩阵 (按 class_ids 顺序)
            # 如果该级别某些类缺少原型，fallback 到 species 级原型 (或零向量)
            proto_list = []
            species_fallback = self.level_prototypes.get('species', self.prototypes)
            for cid in class_ids:
                if cid in level_protos:
                    proto_list.append(level_protos[cid])
                elif cid in species_fallback:
                    # 该级别缺失此类 → 用 species 原型代替
                    proto_list.append(species_fallback[cid])
                elif cid in self.prototypes:
                    proto_list.append(self.prototypes[cid])
                else:
                    # 完全没有该类原型 → 零向量
                    proto_list.append(torch.zeros(self.feat_dim, device=feats.device))

            proto_matrix = torch.stack(proto_list, dim=0).to(feats.device)
            if metric == 'cosine':
                feats_n = F.normalize(feats, dim=1)
                proto_n = F.normalize(proto_matrix, dim=1)
                sim = torch.mm(feats_n, proto_n.T)
            else:
                sim = -torch.cdist(feats, proto_matrix, p=2)

            combined_sim += w * sim

        pred_indices = combined_sim.argmax(dim=1)
        predictions = torch.tensor([class_ids[idx] for idx in pred_indices.cpu()],
                                   device=combined_sim.device, dtype=torch.long)
        return predictions, combined_sim

    def multi_proto_ncm_classify(self, features, metric='cosine'):
        """
        多原型 NCM 分类: 对每个类取所有子原型的最大相似度。
        """
        if not self.sub_prototypes:
            return self.ncm_classify(features, metric)

        class_ids = sorted(self.sub_prototypes.keys())
        B = features.size(0)
        max_sims = torch.full((B, len(class_ids)), -1e9, device=features.device)

        features_norm = F.normalize(features, dim=1) if metric == 'cosine' else features

        for j, cid in enumerate(class_ids):
            sub_protos = self.sub_prototypes[cid]  # [num_sub, feat_dim]
            if metric == 'cosine':
                sub_norm = F.normalize(sub_protos, dim=1)
                sim = torch.mm(features_norm, sub_norm.T)  # [B, num_sub]
            else:
                sim = -torch.cdist(features, sub_protos, p=2)
            max_sims[:, j] = sim.max(dim=1).values

        pred_indices = max_sims.argmax(dim=1)
        predictions = torch.tensor([class_ids[idx] for idx in pred_indices.cpu()],
                                   device=features.device, dtype=torch.long)
        return predictions, max_sims

    def _ncm_single_level(self, features, proto_dict, metric='cosine'):
        """单级别 NCM 分类 (内部方法)"""
        if not proto_dict:
            raise RuntimeError("原型集为空")
        class_ids = sorted(proto_dict.keys())
        proto_matrix = torch.stack([proto_dict[cid] for cid in class_ids], dim=0).to(features.device)

        if metric == 'cosine':
            features_norm = F.normalize(features, dim=1)
            proto_norm = F.normalize(proto_matrix, dim=1)
            similarities = torch.mm(features_norm, proto_norm.T)
        elif metric == 'euclidean':
            similarities = -torch.cdist(features, proto_matrix, p=2)
        else:
            raise ValueError(f"未知度量: {metric}")

        pred_indices = similarities.argmax(dim=1)
        predictions = torch.tensor([class_ids[idx] for idx in pred_indices.cpu()],
                                   device=features.device, dtype=torch.long)
        return predictions, similarities

    def get_prototype_tensor(self):
        """返回所有原型张量 [num_classes, feat_dim]"""
        if not self.prototypes:
            return None
        class_ids = sorted(self.prototypes.keys())
        return torch.stack([self.prototypes[cid] for cid in class_ids], dim=0)

    def save(self, path):
        """保存增强原型管理器"""
        save_data = {
            'prototypes': self.prototypes,
            'prototype_counts': self.prototype_counts,
            'feat_dim': self.feat_dim,
            'level_prototypes': self.level_prototypes,
            'base_class_means': self.base_class_means,
            'base_class_covs': self.base_class_covs,
            'global_cov': self.global_cov,
            'is_base_stats_ready': self.is_base_stats_ready,
            'sub_prototypes': self.sub_prototypes,
            'level_weights': self.level_weights,
        }
        torch.save(save_data, path)
        print(f"[EnhancedProtoMgr] 已保存至 {path}")

    def load(self, path, device=None):
        """从文件加载 (兼容旧格式 PrototypeManager 的存档)"""
        data = torch.load(path, map_location='cpu', weights_only=False)
        self.prototypes = data['prototypes']
        self.prototype_counts = data['prototype_counts']
        self.feat_dim = data.get('feat_dim', self.feat_dim)
        self.level_prototypes = data.get('level_prototypes', self.level_prototypes)
        self.base_class_means = data.get('base_class_means', {})
        self.base_class_covs = data.get('base_class_covs', {})
        self.global_cov = data.get('global_cov', None)
        self.is_base_stats_ready = data.get('is_base_stats_ready', False)
        self.sub_prototypes = data.get('sub_prototypes', {})
        self.level_weights = data.get('level_weights', self.level_weights)

        # ★ 兼容旧格式: 如果 level_prototypes['species'] 为空但 prototypes 有值，
        #   则从 prototypes 同步到 level_prototypes['species']
        if not self.level_prototypes.get('species') and self.prototypes:
            print(f"[EnhancedProtoMgr] 旧格式兼容: 从 prototypes 同步 {len(self.prototypes)} 个 species 级原型")
            for cid, proto in self.prototypes.items():
                self.level_prototypes['species'][cid] = proto.clone()

        # ★ 如果 sub_prototypes 为空，从 prototypes 初始化单原型
        if not self.sub_prototypes and self.prototypes:
            for cid, proto in self.prototypes.items():
                self.sub_prototypes[cid] = proto.unsqueeze(0)

        if device:
            self.device = device
            for cid in self.prototypes:
                self.prototypes[cid] = self.prototypes[cid].to(device)
            for level in self.level_prototypes:
                for cid in self.level_prototypes[level]:
                    self.level_prototypes[level][cid] = self.level_prototypes[level][cid].to(device)
            for cid in self.sub_prototypes:
                self.sub_prototypes[cid] = self.sub_prototypes[cid].to(device)
            for cid in self.base_class_means:
                self.base_class_means[cid] = self.base_class_means[cid].to(device)
            for cid in self.base_class_covs:
                self.base_class_covs[cid] = self.base_class_covs[cid].to(device)
            if self.global_cov is not None:
                self.global_cov = self.global_cov.to(device)
        print(f"[EnhancedProtoMgr] 从 {path} 加载 {len(self.prototypes)} 类 "
              f"(分布统计: {'就绪' if self.is_base_stats_ready else '无'}, "
              f"层次原型: order={len(self.level_prototypes.get('order', {}))}, "
              f"family={len(self.level_prototypes.get('family', {}))}, "
              f"species={len(self.level_prototypes.get('species', {}))})")


# ========================= 主模型 =========================

class HybridGatedModel(nn.Module):

    def __init__(self, feature_extractor, feat_channels, feature_size, dataset,
                 enable_fact=False, num_base_classes=7, num_virtual_per_class=10,
                 fact_temperature=0.1, fact_lambda=1.0):
        """
        Args:
            feature_extractor: backbone 特征提取器
            feat_channels: backbone 输出通道数
            feature_size: 中间卷积块的通道数
            dataset: 数据集名称
            enable_fact: 是否启用 FACT (前向兼容训练) 机制
            num_base_classes: 基础训练阶段的种类数
            num_virtual_per_class: 每个真实原型生成的虚拟原型数量
            fact_temperature: FACT 对比学习温度
            fact_lambda: 虚拟原型分散损失权重
        """
        super(HybridGatedModel, self).__init__()

        self.features = feature_extractor
        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.relu = nn.ReLU()

        self.num_ftrs = int(feat_channels)
        self.enable_fact = enable_fact
        self.num_base_classes = num_base_classes
        self.fscil_mode = False  # 增量学习模式标志 (NCM 推理)


        self.conv_block1 = nn.Sequential(
            BasicConv(self.num_ftrs, feature_size, kernel_size=1, stride=1, padding=0, relu=True),
            BasicConv(feature_size, self.num_ftrs, kernel_size=3, stride=1, padding=1, relu=True)
        )
        self.conv_block2 = nn.Sequential(
            BasicConv(self.num_ftrs, feature_size, kernel_size=1, stride=1, padding=0, relu=True),
            BasicConv(feature_size, self.num_ftrs, kernel_size=3, stride=1, padding=1, relu=True)
        )
        self.conv_block3 = nn.Sequential(
            BasicConv(self.num_ftrs, feature_size, kernel_size=1, stride=1, padding=0, relu=True),
            BasicConv(feature_size, self.num_ftrs, kernel_size=3, stride=1, padding=1, relu=True)
        )
        self.fc1 = nn.Sequential(
            nn.BatchNorm1d(self.num_ftrs), nn.Linear(self.num_ftrs, 512), nn.ELU(inplace=True)
        )
        self.fc2 = nn.Sequential(
            nn.BatchNorm1d(self.num_ftrs), nn.Linear(self.num_ftrs, 512), nn.ELU(inplace=True)
        )
        self.fc3 = nn.Sequential(
            nn.BatchNorm1d(self.num_ftrs), nn.Linear(self.num_ftrs, 512), nn.ELU(inplace=True)
        )


        if dataset == 'Insect':
            self.classifier_1 = nn.Sequential(nn.Linear(512, 2), nn.Sigmoid())
            self.classifier_2 = nn.Sequential(nn.Linear(512, 5), nn.Sigmoid())
            self.classifier_3 = nn.Sequential(nn.Linear(512, 7), nn.Sigmoid())
            self.classifier_3_1 = nn.Sequential(nn.Linear(512, 7))
        else:
            pass

        self.gender_branch = nn.Sequential(
            nn.BatchNorm1d(self.num_ftrs),
            nn.Linear(self.num_ftrs, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        self.gender_classifier = nn.Linear(512, 2)

        # ===== FACT 模块 =====
        if self.enable_fact:
            self.virtual_proto_generator = VirtualPrototypeGenerator(
                feat_dim=512,
                num_virtual=num_virtual_per_class
            )
            self.fc_loss = ForwardCompatibilityLoss(
                temperature=fact_temperature,
                lambda_vp=fact_lambda
            )
            # 原型管理器 (非 nn.Module，手动管理)
            self.prototype_manager = PrototypeManager(feat_dim=512)
            # 注册 buffer 保存已计算的原型 (用于训练中的 forward compatibility loss)
            self.register_buffer('cached_prototypes', torch.zeros(num_base_classes, 512))
            self.register_buffer('prototypes_initialized', torch.tensor(False))

    def extract_features(self, x):
        """
        提取各层级的特征 (用于 FSCIL 原型提取和 NCM 分类)。
        Returns:
            dict 包含:
                'backbone_feat': backbone 输出特征图
                'global_vec': 全局平均池化后的向量
                'order_feat': 科 (family) 级别特征 [B, 512]
                'family_feat': 属 (genus) 级别特征 [B, 512]
                'species_feat': 种 (species) 级别融合特征 [B, 512]
                'gender_feat': 性别分支特征 [B, 512]
        """
        x = self.features(x)
        x_global_map = x
        x_global_vec = self.pooling(x).view(x.size(0), -1)

        x_order = self.conv_block1(x_global_map)
        x_family = self.conv_block2(x_global_map)
        x_species = self.conv_block3(x_global_map)

        x_order_fc = self.fc1(self.pooling(x_order).view(x_order.size(0), -1))
        x_family_fc = self.fc2(self.pooling(x_family).view(x_family.size(0), -1))
        x_species_fc = self.fc3(self.pooling(x_species).view(x_species.size(0), -1))

        species_feat_fused = self.relu(x_species_fc + x_family_fc + x_order_fc)
        gender_features = self.gender_branch(x_global_vec)

        return {
            'backbone_feat': x_global_map,
            'global_vec': x_global_vec,
            'order_feat': self.relu(x_order_fc),
            'family_feat': self.relu(x_family_fc + x_order_fc),
            'species_feat': species_feat_fused,
            'gender_feat': gender_features,
        }

    def update_cached_prototypes(self, dataloader, device, dataset='Insect'):
        """
        使用当前模型从训练数据中抽取各 species 类别原型并缓存。
        在每个 epoch 或若干 epoch 后调用。
        """
        if not self.enable_fact:
            return

        self.eval()
        class_features = {}

        with torch.no_grad():
            for inputs, targets, gender_targets in dataloader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                feat_dict = self.extract_features(inputs)
                species_feats = feat_dict['species_feat']

                species_mask = targets > 6
                if species_mask.sum() == 0:
                    continue
                species_gt = (targets[species_mask] - 7).clamp(0, self.num_base_classes - 1)
                valid_feats = species_feats[species_mask]

                for i in range(species_gt.size(0)):
                    cid = species_gt[i].item()
                    if cid not in class_features:
                        class_features[cid] = []
                    class_features[cid].append(valid_feats[i])

        # 计算类均值并缓存
        new_protos = torch.zeros(self.num_base_classes, 512, device=device)
        for cid, feats_list in class_features.items():
            if cid < self.num_base_classes:
                feat_stack = torch.stack(feats_list, dim=0)
                new_protos[cid] = feat_stack.mean(dim=0)

        self.cached_prototypes.copy_(new_protos)
        self.prototypes_initialized.fill_(True)
        self.train()

    def compute_fact_loss(self, species_features, species_labels):
        """
        计算 FACT 前向兼容性损失。
        Args:
            species_features: [B, 512] 种级别融合特征
            species_labels: [B] 种级别标签 (0-based)
        Returns:
            fact_loss: 前向兼容性损失标量
        """
        if not self.enable_fact or not self.prototypes_initialized:
            return torch.tensor(0.0, device=species_features.device)

        real_prototypes = self.cached_prototypes.detach()  # [num_base_classes, 512]

        # 生成虚拟原型
        virtual_prototypes = self.virtual_proto_generator(real_prototypes)

        # 计算前向兼容性损失
        fact_loss = self.fc_loss(species_features, species_labels,
                                 real_prototypes, virtual_prototypes)
        return fact_loss

    def freeze_backbone(self):
        """冻结 backbone 和所有训练参数 (增量阶段使用)"""
        for param in self.parameters():
            param.requires_grad = False
        self.eval()
        self.fscil_mode = True
        print("[FSCIL] 模型已冻结，切换到增量学习模式 (NCM 推理)")

    def unfreeze_backbone(self):
        """解冻所有参数 (恢复训练)"""
        for param in self.parameters():
            param.requires_grad = True
        self.train()
        self.fscil_mode = False
        print("[FSCIL] 模型已解冻，切换到正常训练模式")

    def forward(self, x):

        x = self.features(x)
        x_global_map = x
        x_global_vec = self.pooling(x).view(x.size(0), -1)


        x_order = self.conv_block1(x_global_map)
        x_family = self.conv_block2(x_global_map)
        x_species = self.conv_block3(x_global_map)

        x_order_fc = self.fc1(self.pooling(x_order).view(x_order.size(0), -1))
        x_family_fc = self.fc2(self.pooling(x_family).view(x_family.size(0), -1))
        x_species_fc = self.fc3(self.pooling(x_species).view(x_species.size(0), -1))

        y_order_sig = self.classifier_1(self.relu(x_order_fc))
        y_family_sig = self.classifier_2(self.relu(x_family_fc + x_order_fc))

        species_feat_fused = self.relu(x_species_fc + x_family_fc + x_order_fc)
        y_species_sig = self.classifier_3(species_feat_fused)
        y_species_sof = self.classifier_3_1(species_feat_fused)

        gender_features = self.gender_branch(x_global_vec)
        y_gender = self.gender_classifier(gender_features)

        dummy_aux_order = torch.zeros_like(y_order_sig)
        dummy_aux_family = torch.zeros_like(y_family_sig)

        return y_order_sig, y_family_sig, y_species_sof, y_species_sig, dummy_aux_order, dummy_aux_family, y_gender