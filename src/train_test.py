import torch
from torch.nn.modules.activation import Softmax
from utils import *
import copy
import time
import matplotlib.pyplot as plt
import os
import traceback
import numpy as np
from sklearn.metrics import confusion_matrix, average_precision_score

try:
    from visualization import TrainingVisualizer

    VISUALIZATION_AVAILABLE = True
except ImportError:
    print("警告: 可视化模块不可用，请检查 visualization.py 文件是否存在")
    VISUALIZATION_AVAILABLE = False


def save_history_to_txt(history, filepath):
    headers = list(history.keys())
    num_epochs = len(history.get('epoch', []))
    if num_epochs == 0:
        return
    with open(filepath, 'w') as f:
        f.write(",".join(headers) + "\n")
        for i in range(num_epochs):
            row_data = []
            for h in headers:
                value = history[h][i] if i < len(history[h]) else 'N/A'
                if isinstance(value, dict):
                    value = str(value)
                row_data.append(str(value))
            f.write(",".join(row_data) + "\n")


def generate_final_report(history, save_dir, save_name, dataset):
    report_path = os.path.join(save_dir, f'final_report_{save_name}.txt')
    with open(report_path, 'w') as f:
        f.write("===== Insect Classification System Training Report =====\n\n")
        best_epoch = np.argmin(history['val_loss'])
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Best Validation Loss: {history['val_loss'][best_epoch]:.6f}\n")
        f.write(f"Corresponding Species Accuracy: {history['val_species_acc'][best_epoch]:.4f}%\n")
        f.write(f"Corresponding Gender Accuracy: {history['val_gender_acc'][best_epoch]:.4f}%\n\n")
        f.write("Hierarchical Classification Performance:\n")
        f.write(f"  Family Accuracy: {history['val_family_acc'][best_epoch]:.4f}%\n")
        f.write(f"  Genus Accuracy: {history['val_genus_acc'][best_epoch]:.4f}%\n")
        f.write(f"  Species Accuracy: {history['val_species_acc'][best_epoch]:.4f}%\n\n")
        f.write("Gender Classification Performance:\n")
        f.write(f"  Overall Accuracy: {history['val_gender_acc'][best_epoch]:.4f}%\n")
        f.write("\n===== End of Report =====\n")
    print(f"最终报告已保存至: {report_path}")


def generate_class_specific_report(stats, save_dir, save_name):
    """
    生成详细的、按类别划分的性能报告，并将其保存为 .txt 和 .png 表格。
    此版本使用0-based ID映射到1-based名称，与训练开始的分布报告一致。
    同时添加了总样本数量统计和缺失标签样本的详细预测信息。
    """
    # --- 1. 定义ID到名称的映射，使用0-based ID映射到1-based名称 ---
    family_id_to_name = {0: "Culicidae", 1: "OtherInsect"}
    genus_id_to_name = {0: "Aedes", 1: "Culex", 2: "Anopheles", 3: "Armigeres", 4: "NA"}
    species_id_to_name = {
        0: "Aedes aegypti", 1: "Aedes albopictus", 2: "Culex quinquefasciatus", 3: "Culex tritaeniorhynchus",
        4: "Anopheles stephensi", 5: "Armigeres subalbatus", 6: "Non_blood_sucking",
    }
    gender_id_to_name = {0: "雄性", 1: "雌性"}

    report_path = os.path.join(save_dir, f'class_specific_report_{save_name}.txt')
    print(f"正在生成详细分类报告至: {report_path}")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("===== 测试集各类别详细性能报告 =====\n\n")

        # --- 2. 科级别统计 ---
        if stats.get('family_stats'):
            f.write("科级别统计 (Family-Level Statistics):\n")
            f.write(f"{'Family':<15} | {'总准确率 (%)':<20} | {'雄性准确率 (%)':<18} | {'雌性准确率 (%)':<18}\n")
            f.write("-" * 80 + "\n")
            for family_id, data in sorted(stats['family_stats'].items(), key=lambda x: x[0] + 1):
                name = family_id_to_name.get(family_id, f"ID {family_id}")
                # 添加总准确率的样本数量
                total_acc_str = f"{data['total_acc']:.2f} ({data['correct']}/{data['total']})"
                male_acc_str = f"{data['male_acc']:.2f} ({data['male_correct']}/{data.get('male_total', 0)})" if data.get(
                    'male_correct', 0) > 0 else "N/A"
                female_acc_str = f"{data['female_acc']:.2f} ({data['female_correct']}/{data.get('female_total', 0)})" if data.get(
                    'female_correct', 0) > 0 else "N/A"
                f.write(f"{name:<15} | {total_acc_str:<20} | {male_acc_str:<18} | {female_acc_str:<18}\n")

        # --- 3. 属级别统计 ---
        if stats.get('genus_stats'):
            f.write("\n属级别统计 (Genus-Level Statistics):\n")
            f.write(f"{'Genus':<15} | {'总准确率 (%)':<20} | {'雄性准确率 (%)':<18} | {'雌性准确率 (%)':<18}\n")
            f.write("-" * 80 + "\n")
            for genus_id, data in sorted(stats['genus_stats'].items(), key=lambda x: x[0] + 1):
                name = genus_id_to_name.get(genus_id, f"ID {genus_id}")
                # 添加总准确率的样本数量
                total_acc_str = f"{data['total_acc']:.2f} ({data['correct']}/{data['total']})"
                male_acc_str = f"{data['male_acc']:.2f} ({data['male_correct']}/{data.get('male_total', 0)})" if data.get(
                    'male_correct', 0) > 0 else "N/A"
                female_acc_str = f"{data['female_acc']:.2f} ({data['female_correct']}/{data.get('female_total', 0)})" if data.get(
                    'female_correct', 0) > 0 else "N/A"
                f.write(f"{name:<15} | {total_acc_str:<20} | {male_acc_str:<18} | {female_acc_str:<18}\n")

        # --- 4. 种级别统计 ---
        if stats.get('species_stats'):
            f.write("\n种级别统计 (Species-Level Statistics):\n")
            f.write(f"{'Species':<25} | {'总准确率 (%)':<20} | {'雄性准确率 (%)':<18} | {'雌性准确率 (%)':<18}\n")
            f.write("-" * 80 + "\n")
            for species_id, data in sorted(stats['species_stats'].items(), key=lambda x: x[0] + 1):
                name = species_id_to_name.get(species_id, f"ID {species_id}")
                # 添加总准确率的样本数量
                total_acc_str = f"{data['total_acc']:.2f} ({data['correct']}/{data['total']})"
                male_acc_str = f"{data['male_acc']:.2f} ({data['male_correct']}/{data.get('male_total', 0)})" if data.get(
                    'male_correct', 0) > 0 else "N/A"
                female_acc_str = f"{data['female_acc']:.2f} ({data['female_correct']}/{data.get('female_total', 0)})" if data.get(
                    'female_correct', 0) > 0 else "N/A"
                f.write(f"{name:<25} | {total_acc_str:<20} | {male_acc_str:<18} | {female_acc_str:<18}\n")

        # --- 5. 缺失标签样本的详细预测结果 ---
        if stats.get('missing_label_details'):
            f.write("\n===== 缺失标签样本的预测详情 =====\n\n")

            # 科级别缺失标签样本详情
            family_details = stats['missing_label_details'].get('family', [])
            if family_details:
                f.write("缺失科级别标签的样本预测结果:\n")
                f.write(f"{'文件路径':<40} | {'预测科':<15} | {'置信度':<10}\n")
                f.write("-" * 70 + "\n")
                for file_path, pred_id, confidence in family_details:
                    name = family_id_to_name.get(pred_id, f"未知ID {pred_id}")
                    f.write(f"{file_path:<40} | {name:<15} | {confidence:.4f}\n")
                f.write("\n")

            # 属级别缺失标签样本详情
            genus_details = stats['missing_label_details'].get('genus', [])
            if genus_details:
                f.write("缺失属级别标签的样本预测结果:\n")
                f.write(f"{'文件路径':<40} | {'预测属':<15} | {'置信度':<10}\n")
                f.write("-" * 70 + "\n")
                for file_path, pred_id, confidence in genus_details:
                    name = genus_id_to_name.get(pred_id, f"未知ID {pred_id}")
                    f.write(f"{file_path:<40} | {name:<15} | {confidence:.4f}\n")
                f.write("\n")

            # 种级别缺失标签样本详情
            species_details = stats['missing_label_details'].get('species', [])
            if species_details:
                f.write("缺失种级别标签的样本预测结果:\n")
                f.write(f"{'文件路径':<40} | {'预测种':<25} | {'置信度':<10}\n")
                f.write("-" * 80 + "\n")
                for file_path, pred_id, confidence in species_details:
                    name = species_id_to_name.get(pred_id, f"未知ID {pred_id}")
                    f.write(f"{file_path:<40} | {name:<25} | {confidence:.4f}\n")
                f.write("\n")

            # 性别缺失标签样本详情
            gender_details = stats['missing_label_details'].get('gender', [])
            if gender_details:
                f.write("缺失性别标签的样本预测结果:\n")
                f.write(f"{'文件路径':<40} | {'预测性别':<15} | {'置信度':<10}\n")
                f.write("-" * 70 + "\n")
                for file_path, pred_id, confidence in gender_details:
                    name = gender_id_to_name.get(pred_id, f"未知ID {pred_id}")
                    f.write(f"{file_path:<40} | {name:<15} | {confidence:.4f}\n")

        f.write("\n===== 报告结束 =====\n")

    # --- 6. 生成 .png 表格 (使用matplotlib) ---
    def create_table_figure(title, headers, rows, filename):
        if not rows:
            return  # 如果没有数据则不创建图片
        fig, ax = plt.subplots(figsize=(10, len(rows) * 0.4 + 1.2))
        ax.axis('tight')
        ax.axis('off')
        table = ax.table(cellText=rows, colLabels=headers, cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)  # 修正为 set_fontsize
        ax.set_title(title, weight='bold', size=12)
        plt.savefig(os.path.join(save_dir, filename), bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)

    # 仅为有效的完整标签样本创建可视化表格
    if stats.get('genus_stats'):
        genus_data = []
        for genus_id in sorted(genus_id_to_name.keys()):
            name = genus_id_to_name.get(genus_id, f"ID {genus_id}")
            data = stats['genus_stats'].get(genus_id,
                                            {'total_acc': 0, 'male_acc': 0, 'female_acc': 0, 'correct': 0, 'total': 0})
            acc_str = f"{data['total_acc']:.2f} ({data.get('correct', 0)}/{data.get('total', 0)})"
            male_acc = f"{data['male_acc']:.2f}" if data.get('male_correct', 0) > 0 else "N/A"
            female_acc = f"{data['female_acc']:.2f}" if data.get('female_correct', 0) > 0 else "N/A"
            genus_data.append([name, acc_str, male_acc, female_acc])

        create_table_figure("Genus-Level Statistics", ['Genus', 'Overall Acc (%)', 'Male Acc (%)', 'Female Acc (%)'],
                            genus_data, f'genus_level_{save_name}.png')

    if stats.get('species_stats'):
        species_data = []
        for species_id in sorted(species_id_to_name.keys()):
            name = species_id_to_name.get(species_id, f"ID {species_id}")
            data = stats['species_stats'].get(species_id, {'total_acc': 0, 'male_acc': 0, 'female_acc': 0, 'correct': 0,
                                                           'total': 0})
            acc_str = f"{data['total_acc']:.2f} ({data.get('correct', 0)}/{data.get('total', 0)})"
            male_acc = f"{data['male_acc']:.2f}" if data.get('male_correct', 0) > 0 else "N/A"
            female_acc = f"{data['female_acc']:.2f}" if data.get('female_correct', 0) > 0 else "N/A"
            species_data.append([name, acc_str, male_acc, female_acc])

        create_table_figure("Species-Level Statistics",
                            ['Species', 'Overall Acc (%)', 'Male Acc (%)', 'Female Acc (%)'], species_data,
                            f'species_level_{save_name}.png')

def test(net, testloader, device, dataset, CELoss=None, tree=None, data_split_name='Validation'):
    """测试函数 - 计算科、属、种、性别的准确率，并细分到性别，记录缺失标签样本的预测情况"""
    net.eval()
    # 初始化计数器
    family_correct, family_total = 0, 0
    genus_correct, genus_total = 0, 0
    species_correct, species_total = 0, 0
    gender_correct, gender_total = 0, 0
    total_loss = 0.0
    num_batches = 0
    MOSQUITO_FAMILY_IDX = 0  # 假设蚊科为ID 0

    # Class-specific stats (only for 'Test' split)
    compute_class_stats = (data_split_name == 'Test')
    if compute_class_stats:
        family_stats = {}  # family_id: {'correct':0, 'total':0, 'male_correct':0, 'male_total':0, 'female_correct':0, 'female_total':0}
        genus_stats = {}  # genus_id: {...}
        species_stats = {}  # species_id: {...}

    # 添加缺失标签样本的详细预测信息
    missing_label_details = {
        'family': [],  # 格式: [文件路径, 预测ID, 置信度]
        'genus': [],  # 格式: [文件路径, 预测ID, 置信度]
        'species': [],  # 格式: [文件路径, 预测ID, 置信度]
        'gender': []  # 格式: [文件路径, 预测ID, 置信度]
    }

    with torch.no_grad():
        try:
            for batch_idx, (inputs, targets, gender_targets) in enumerate(testloader):
                try:
                    inputs, targets, gender_targets = inputs.to(device), targets.to(device), gender_targets.to(device)

                    # 获取文件路径
                    file_paths = []
                    start_idx = batch_idx * testloader.batch_size
                    if hasattr(testloader.dataset, 'image_filenames'):
                        # 获取当前批次对应的文件路径
                        indices = list(range(len(testloader.dataset)))
                        if hasattr(testloader.dataset, 'indices') and testloader.dataset.indices is not None:
                            indices = testloader.dataset.indices
                        batch_start = batch_idx * testloader.batch_size
                        batch_end = min((batch_idx + 1) * testloader.batch_size, len(indices))
                        batch_indices = indices[batch_start:batch_end]
                        file_paths = [testloader.dataset.image_filenames[i] for i in batch_indices]
                    else:
                        # 如果无法获取文件路径，则使用序号
                        file_paths = [f"sample_{start_idx + i}" for i in range(inputs.size(0))]

                    # 获取层级标签
                    family_gt, genus_gt, target_list_sig = get_order_family_target(targets, device, dataset)
                    species_mask = targets > 6
                    species_gt = (targets[species_mask] - 7).clamp(0, 6) if species_mask.sum() > 0 else torch.tensor([],
                                                                                                                     dtype=torch.long,
                                                                                                                     device=device)

                    # 前向传播
                    xc1_sig, xc2_sig, xc3_sof, xc3_sig, aux_order_pred, aux_family_pred, y_gender = net(inputs)

                    # 获取预测结果和置信度
                    family_probs, family_preds = torch.max(xc1_sig, 1)
                    genus_probs, genus_preds = torch.max(xc2_sig, 1)
                    species_probs, species_preds = torch.max(torch.softmax(xc3_sof, dim=1), 1)
                    gender_probs, gender_preds = torch.max(torch.softmax(y_gender, dim=1), 1)

                    # 记录缺失科级别标签的样本
                    missing_family_mask = (family_gt == -1)
                    for i in range(missing_family_mask.size(0)):
                        if missing_family_mask[i]:
                            file_path = file_paths[i] if i < len(file_paths) else f"sample_{start_idx + i}"
                            pred_id = family_preds[i].item()
                            confidence = family_probs[i].item()
                            missing_label_details['family'].append([file_path, pred_id, confidence])

                    # 记录缺失属级别标签的样本
                    missing_genus_mask = (genus_gt == -1)
                    for i in range(missing_genus_mask.size(0)):
                        if missing_genus_mask[i]:
                            file_path = file_paths[i] if i < len(file_paths) else f"sample_{start_idx + i}"
                            pred_id = genus_preds[i].item()
                            confidence = genus_probs[i].item()
                            missing_label_details['genus'].append([file_path, pred_id, confidence])

                    # 记录缺失种级别标签的样本
                    missing_species_mask = ~species_mask
                    for i in range(missing_species_mask.size(0)):
                        if missing_species_mask[i]:
                            file_path = file_paths[i] if i < len(file_paths) else f"sample_{start_idx + i}"
                            pred_id = species_preds[i].item()
                            confidence = species_probs[i].item()
                            missing_label_details['species'].append([file_path, pred_id, confidence])

                    # 记录缺失性别标签的样本
                    missing_gender_mask = (gender_targets == 0)
                    for i in range(missing_gender_mask.size(0)):
                        if missing_gender_mask[i]:
                            file_path = file_paths[i] if i < len(file_paths) else f"sample_{start_idx + i}"
                            pred_id = gender_preds[i].item()
                            confidence = gender_probs[i].item()
                            missing_label_details['gender'].append([file_path, pred_id, confidence])

                    # 计算损失
                    if CELoss is not None and tree is not None:
                        order_weight, family_weight, aux_weight, species_weight, gender_weight = 7.0, 5.0, 3.0, 1.5, 2.5
                        batch_tree_loss = tree(torch.cat([xc1_sig, xc2_sig, xc3_sig], 1), target_list_sig, device)
                        order_mask = family_gt != -1
                        loss_order_total = torch.tensor(0.0).to(device)
                        if order_mask.sum() > 0:
                            loss_order = CELoss(xc1_sig[order_mask], family_gt[order_mask])
                            loss_aux_order = CELoss(aux_order_pred[order_mask], family_gt[order_mask])
                            loss_order_total = order_weight * (loss_order + aux_weight * loss_aux_order)
                        genus_mask = genus_gt != -1
                        loss_genus_total = torch.tensor(0.0).to(device)
                        if genus_mask.sum() > 0:
                            loss_genus = CELoss(xc2_sig[genus_mask], genus_gt[genus_mask])
                            loss_aux_genus = CELoss(aux_family_pred[genus_mask], genus_gt[genus_mask])
                            loss_genus_total = family_weight * (loss_genus + aux_weight * loss_aux_genus)
                        loss_species_total = torch.tensor(0.0).to(device)
                        if species_mask.sum() > 0:
                            loss_species_total = species_weight * CELoss(xc3_sof[species_mask], species_gt)
                        gender_mask = gender_targets > 0
                        loss_gender_total = torch.tensor(0.0).to(device)
                        if gender_mask.sum() > 0:
                            loss_gender_total = gender_weight * CELoss(y_gender[gender_mask],
                                                                       gender_targets[gender_mask] - 1)
                        batch_total_loss = loss_order_total + loss_genus_total + loss_species_total + batch_tree_loss + loss_gender_total
                        total_loss += batch_total_loss.item()
                        num_batches += 1

                    # 层次化准确率计算
                    family_mask = family_gt != -1
                    if family_mask.sum() > 0:
                        _, family_preds = torch.max(xc1_sig[family_mask], 1)
                        family_total += family_mask.sum().item()
                        family_correct += family_preds.eq(family_gt[family_mask]).sum().item()
                        if compute_class_stats:
                            for i in range(family_mask.sum().item()):
                                fid = family_gt[family_mask][i].item()
                                if fid not in family_stats:
                                    family_stats[fid] = {'correct': 0, 'total': 0, 'male_correct': 0, 'male_total': 0,
                                                         'female_correct': 0, 'female_total': 0}
                                family_stats[fid]['total'] += 1
                                if family_preds[i] == family_gt[family_mask][i]:
                                    family_stats[fid]['correct'] += 1
                                gender = gender_targets[family_mask][i].item()
                                if gender == 1:
                                    family_stats[fid]['male_total'] += 1
                                    if family_preds[i] == family_gt[family_mask][i]:
                                        family_stats[fid]['male_correct'] += 1
                                elif gender == 2:
                                    family_stats[fid]['female_total'] += 1
                                    if family_preds[i] == family_gt[family_mask][i]:
                                        family_stats[fid]['female_correct'] += 1

                    genus_mask = genus_gt != -1
                    if genus_mask.sum() > 0:
                        _, genus_preds = torch.max(xc2_sig[genus_mask], 1)
                        genus_total += genus_mask.sum().item()
                        genus_correct += genus_preds.eq(genus_gt[genus_mask]).sum().item()
                        if compute_class_stats:
                            for i in range(genus_mask.sum().item()):
                                gid = genus_gt[genus_mask][i].item()
                                if gid not in genus_stats:
                                    genus_stats[gid] = {'correct': 0, 'total': 0, 'male_correct': 0, 'male_total': 0,
                                                        'female_correct': 0, 'female_total': 0}
                                genus_stats[gid]['total'] += 1
                                if genus_preds[i] == genus_gt[genus_mask][i]:
                                    genus_stats[gid]['correct'] += 1
                                gender = gender_targets[genus_mask][i].item()
                                if gender == 1:
                                    genus_stats[gid]['male_total'] += 1
                                    if genus_preds[i] == genus_gt[genus_mask][i]:
                                        genus_stats[gid]['male_correct'] += 1
                                elif gender == 2:
                                    genus_stats[gid]['female_total'] += 1
                                    if genus_preds[i] == genus_gt[genus_mask][i]:
                                        genus_stats[gid]['female_correct'] += 1

                    if species_mask.sum() > 0:
                        _, species_preds = torch.max(xc3_sof[species_mask], 1)
                        species_total += species_mask.sum().item()
                        species_correct += species_preds.eq(species_gt).sum().item()
                        if compute_class_stats:
                            for i in range(species_mask.sum().item()):
                                sid = species_gt[i].item()
                                if sid not in species_stats:
                                    species_stats[sid] = {'correct': 0, 'total': 0, 'male_correct': 0, 'male_total': 0,
                                                          'female_correct': 0, 'female_total': 0}
                                species_stats[sid]['total'] += 1
                                if species_preds[i] == species_gt[i]:
                                    species_stats[sid]['correct'] += 1
                                gender = gender_targets[species_mask][i].item()
                                if gender == 1:
                                    species_stats[sid]['male_total'] += 1
                                    if species_preds[i] == species_gt[i]:
                                        species_stats[sid]['male_correct'] += 1
                                elif gender == 2:
                                    species_stats[sid]['female_total'] += 1
                                    if species_preds[i] == species_gt[i]:
                                        species_stats[sid]['female_correct'] += 1

                    # 性别门控逻辑
                    _, batch_family_preds = torch.max(xc1_sig, 1)
                    is_predicted_as_mosquito_mask = (batch_family_preds == MOSQUITO_FAMILY_IDX)
                    has_valid_gender_gt_mask = (gender_targets > 0)
                    eval_gender_mask = is_predicted_as_mosquito_mask & has_valid_gender_gt_mask
                    if eval_gender_mask.sum() > 0:
                        _, gender_preds = torch.max(y_gender[eval_gender_mask], 1)
                        gender_gt_gated = gender_targets[eval_gender_mask] - 1
                        gender_total += eval_gender_mask.sum().item()
                        gender_correct += gender_preds.eq(gender_gt_gated).sum().item()

                except Exception as e:
                    logging.error(f"Batch {batch_idx} processing error: {e}")
                    continue

        except Exception as e:
            logging.error(f"Test loop failed: {e}")
            raise

    avg_loss = total_loss / max(1, num_batches) if CELoss is not None and tree is not None else 0
    family_acc = 100. * family_correct / max(1, family_total)
    genus_acc = 100. * genus_correct / max(1, genus_total)
    species_acc = 100. * species_correct / max(1, species_total)
    gender_acc = 100. * gender_correct / max(1, gender_total)

    results = {
        'family_acc': family_acc,
        'genus_acc': genus_acc,
        'species_acc': species_acc,
        'gender_acc': gender_acc,
        'loss': avg_loss,
    }

    if compute_class_stats:
        # Compute accuracies for stats
        for fid in family_stats:
            data = family_stats[fid]
            data['total_acc'] = 100. * data['correct'] / max(1, data['total'])
            data['male_acc'] = 100. * data['male_correct'] / max(1, data['male_total']) if data['male_total'] > 0 else 0
            data['female_acc'] = 100. * data['female_correct'] / max(1, data['female_total']) if data[
                                                                                                     'female_total'] > 0 else 0
        for gid in genus_stats:
            data = genus_stats[gid]
            data['total_acc'] = 100. * data['correct'] / max(1, data['total'])
            data['male_acc'] = 100. * data['male_correct'] / max(1, data['male_total']) if data['male_total'] > 0 else 0
            data['female_acc'] = 100. * data['female_correct'] / max(1, data['female_total']) if data[
                                                                                                     'female_total'] > 0 else 0
        for sid in species_stats:
            data = species_stats[sid]
            data['total_acc'] = 100. * data['correct'] / max(1, data['total'])
            data['male_acc'] = 100. * data['male_correct'] / max(1, data['male_total']) if data['male_total'] > 0 else 0
            data['female_acc'] = 100. * data['female_correct'] / max(1, data['female_total']) if data[
                                                                                                     'female_total'] > 0 else 0
        results['family_stats'] = family_stats
        results['genus_stats'] = genus_stats
        results['species_stats'] = species_stats

    # 添加缺失标签详情到结果中
    results['missing_label_details'] = missing_label_details

    print(f"{data_split_name} Accuracy -> Family: {results['family_acc']:.2f}%, Genus: {results['genus_acc']:.2f}%, "
          f"Species: {results['species_acc']:.2f}%, Gated Gender: {results['gender_acc']:.2f}%")
    print(f"{data_split_name} Loss: {results['loss']:.6f}")
    return results


import torch
import logging
import traceback
import time
import os


def train(epoches, net, trainloader, valloader, true_testloader, optimizer, scheduler, lr_adjt, dataset, CELoss, tree,
          device, devices, save_name):
    # 确保日志目录存在
    log_dir = './logs'
    os.makedirs(log_dir, exist_ok=True)

    # 配置日志文件，保存详细异常信息
    logging.basicConfig(filename=os.path.join(log_dir, f'train_{save_name}.log'), level=logging.WARNING,
                        format='%(asctime)s - %(levelname)s - %(message)s')

    best_val_loss = float('inf')
    best_epoch = 0
    best_species_acc_at_best_loss = 0.0
    save_dir = './models_hybrid_gated_' + dataset
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    visualizer = TrainingVisualizer(save_dir, save_name, dataset, with_gender=True) if VISUALIZATION_AVAILABLE else None

    history = {
        'epoch': [],
        'train_loss': [], 'val_loss': [], 'final_test_loss': [],
        'train_family_acc': [], 'val_family_acc': [], 'final_test_family_acc': [],
        'train_genus_acc': [], 'val_genus_acc': [], 'final_test_genus_acc': [],
        'train_species_acc': [], 'val_species_acc': [], 'final_test_species_acc': [],
        'train_gender_acc': [], 'val_gender_acc': [], 'final_test_gender_acc': [],
    }

    patience = 100
    patience_counter = 0
    best_model_path = os.path.join(save_dir, f'model_best_{save_name}.pth')

    # 启用PyTorch异常检测
    torch.autograd.set_detect_anomaly(True)

    try:
        for epoch in range(epoches):
            start_time = time.time()
            net.train()
            total_loss = 0.0
            num_batches = 0
            family_correct, family_total = 0, 0
            genus_correct, genus_total = 0, 0
            species_correct, species_total = 0, 0
            gender_correct, gender_total = 0, 0
            MOSQUITO_FAMILY_IDX = 0

            for batch_idx, (inputs, targets, gender_targets) in enumerate(trainloader):
                inputs, targets, gender_targets = inputs.to(device), targets.to(device), gender_targets.to(device)
                optimizer.zero_grad()
                family_gt, genus_gt, target_list_sig = get_order_family_target(targets, device, dataset)
                species_mask = targets > 6
                species_gt = (targets[species_mask] - 7).clamp(0, 6) if species_mask.sum() > 0 else torch.tensor([],
                                                                                                                 dtype=torch.long,
                                                                                                                 device=device)

                xc1_sig, xc2_sig, xc3_sof, xc3_sig, aux_order_pred, aux_family_pred, y_gender = net(inputs)

                order_weight, family_weight, aux_weight, species_weight, gender_weight = 7.0, 5.0, 3.0, 1.5, 2.5
                batch_tree_loss = tree(torch.cat([xc1_sig, xc2_sig, xc3_sig], 1), target_list_sig, device)
                order_mask = family_gt != -1
                loss_order_total = torch.tensor(0.0).to(device)
                if order_mask.sum() > 0:
                    loss_order = CELoss(xc1_sig[order_mask], family_gt[order_mask])
                    loss_aux_order = CELoss(aux_order_pred[order_mask], family_gt[order_mask])
                    loss_order_total = order_weight * (loss_order + aux_weight * loss_aux_order)
                genus_mask = genus_gt != -1
                loss_genus_total = torch.tensor(0.0).to(device)
                if genus_mask.sum() > 0:
                    loss_genus = CELoss(xc2_sig[genus_mask], genus_gt[genus_mask])
                    loss_aux_genus = CELoss(aux_family_pred[genus_mask], genus_gt[genus_mask])
                    loss_genus_total = family_weight * (loss_genus + aux_weight * loss_aux_genus)
                loss_species_total = torch.tensor(0.0).to(device)
                if species_mask.sum() > 0:
                    loss_species_total = species_weight * CELoss(xc3_sof[species_mask], species_gt)
                gender_mask = gender_targets > 0
                loss_gender_total = torch.tensor(0.0).to(device)
                if gender_mask.sum() > 0:
                    loss_gender_total = gender_weight * CELoss(y_gender[gender_mask], gender_targets[gender_mask] - 1)
                batch_total_loss = loss_order_total + loss_genus_total + loss_species_total + batch_tree_loss + loss_gender_total

                # 条件日志：仅在异常时记录详细报告
                def log_detailed_info(batch_idx, inputs, targets, gender_targets, family_gt, genus_gt, target_list_sig,
                                      xc1_sig, xc3_sof, batch_tree_loss, batch_total_loss):
                    logging.warning(f"Issue detected in Epoch {epoch}, Batch {batch_idx}:")
                    logging.warning(
                        f"  Inputs min/max: {inputs.min().item():.6f}/{inputs.max().item():.6f}, NaN: {torch.isnan(inputs).any()}")
                    logging.warning(f"  Targets: {targets.cpu().numpy()}, NaN: {torch.isnan(targets).any()}")
                    logging.warning(
                        f"  Gender Targets: {gender_targets.cpu().numpy()}, NaN: {torch.isnan(gender_targets).any()}")
                    logging.warning(
                        f"  Family GT: {family_gt.cpu().numpy()}, Genus GT: {genus_gt.cpu().numpy()}, Sig Targets: {target_list_sig.cpu().numpy()}")
                    logging.warning(
                        f"  Model Outputs - xc1_sig: {xc1_sig.min().item():.6f}/{xc1_sig.max().item():.6f}, NaN: {torch.isnan(xc1_sig).any()}")
                    logging.warning(
                        f"  xc3_sof: {xc3_sof.min().item():.6f}/{xc3_sof.max().item():.6f}, NaN: {torch.isnan(xc3_sof).any()}")
                    logging.warning(
                        f"  Losses - Order: {loss_order_total.item():.6f}, Genus: {loss_genus_total.item():.6f}, "
                        f"Species: {loss_species_total.item():.6f}, Tree: {batch_tree_loss.item():.6f}, "
                        f"Gender: {loss_gender_total.item():.6f}, Total: {batch_total_loss.item():.6f}")

                # 检查NaN/Inf或异常高损失
                if torch.isnan(batch_total_loss) or torch.isinf(batch_total_loss) or batch_total_loss.item() > 100:
                    log_detailed_info(batch_idx, inputs, targets, gender_targets, family_gt, genus_gt, target_list_sig,
                                      xc1_sig, xc3_sof, batch_tree_loss, batch_total_loss)
                    if torch.isnan(batch_total_loss) or torch.isinf(batch_total_loss):
                        raise ValueError(f"NaN/Inf detected in total loss at Epoch {epoch}, Batch {batch_idx}")

                batch_total_loss.backward()
                # 检查梯度
                for name, param in net.named_parameters():
                    if param.grad is not None and torch.isnan(param.grad).any():
                        log_detailed_info(batch_idx, inputs, targets, gender_targets, family_gt, genus_gt,
                                          target_list_sig,
                                          xc1_sig, xc3_sof, batch_tree_loss, batch_total_loss)
                        raise ValueError(f"NaN in gradient of {name} at Epoch {epoch}, Batch {batch_idx}")

                optimizer.step()
                total_loss += batch_total_loss.item()
                num_batches += 1

                family_mask = family_gt != -1
                if family_mask.sum() > 0:
                    _, family_preds = torch.max(xc1_sig[family_mask], 1)
                    family_total += family_mask.sum().item()
                    family_correct += family_preds.eq(family_gt[family_mask]).sum().item()

                genus_mask = genus_gt != -1
                if genus_mask.sum() > 0:
                    _, genus_preds = torch.max(xc2_sig[genus_mask], 1)
                    genus_total += genus_mask.sum().item()
                    genus_correct += genus_preds.eq(genus_gt[genus_mask]).sum().item()

                if species_mask.sum() > 0:
                    _, species_preds = torch.max(xc3_sof[species_mask], 1)
                    species_total += species_mask.sum().item()
                    species_correct += species_preds.eq(species_gt).sum().item()

                _, batch_family_preds = torch.max(xc1_sig, 1)
                is_predicted_as_mosquito_mask = (batch_family_preds == MOSQUITO_FAMILY_IDX)
                has_valid_gender_gt_mask = (gender_targets > 0)
                eval_gender_mask = is_predicted_as_mosquito_mask & has_valid_gender_gt_mask
                if eval_gender_mask.sum() > 0:
                    _, gender_preds = torch.max(y_gender[eval_gender_mask], 1)
                    gender_gt_gated = gender_targets[eval_gender_mask] - 1
                    gender_total += eval_gender_mask.sum().item()
                    gender_correct += gender_preds.eq(gender_gt_gated).sum().item()

            avg_loss = total_loss / max(1, num_batches)
            family_acc = 100. * family_correct / max(1, family_total)
            genus_acc = 100. * genus_correct / max(1, genus_total)
            species_acc = 100. * species_correct / max(1, species_total)
            gender_acc = 100. * gender_correct / max(1, gender_total)

            print(f"轮次: {epoch}/{epoches - 1}")
            print(f"训练损失: {avg_loss:.6f}, 用时: {time.time() - start_time:.1f}s")
            print(
                f"训练准确率 -> 科: {family_acc:.2f}%, 属: {genus_acc:.2f}%, 种: {species_acc:.2f}%, 性别: {gender_acc:.2f}%")

            test_results = test(net, valloader, device, dataset, CELoss, tree, 'Validation')
            final_test_results = test(net, true_testloader, device, dataset, CELoss, tree, 'Test')

            history['epoch'].append(epoch)
            history['train_loss'].append(avg_loss)
            history['val_loss'].append(test_results['loss'])
            history['final_test_loss'].append(final_test_results['loss'])
            history['train_family_acc'].append(family_acc)
            history['val_family_acc'].append(test_results['family_acc'])
            history['final_test_family_acc'].append(final_test_results['family_acc'])
            history['train_genus_acc'].append(genus_acc)
            history['val_genus_acc'].append(test_results['genus_acc'])
            history['final_test_genus_acc'].append(final_test_results['genus_acc'])
            history['train_species_acc'].append(species_acc)
            history['val_species_acc'].append(test_results['species_acc'])
            history['final_test_species_acc'].append(final_test_results['species_acc'])
            history['train_gender_acc'].append(gender_acc)
            history['val_gender_acc'].append(test_results['gender_acc'])
            history['final_test_gender_acc'].append(final_test_results['gender_acc'])

            if visualizer:
                visualizer.update_plots(history, epoch)
                if epoch == epoches - 1:
                    visualizer.update_plots_with_final_test(history, epoch)

            save_history_to_txt(history, os.path.join(save_dir, f'history_{save_name}.txt'))

            if test_results['loss'] < best_val_loss:
                best_val_loss = test_results['loss']
                best_epoch = epoch
                best_species_acc_at_best_loss = test_results['species_acc']
                torch.save(net.state_dict(), best_model_path)
                patience_counter = 0
            else:
                patience_counter += 1

            if lr_adjt == 'Cos':
                scheduler.step()
            elif lr_adjt == 'Step':
                if epoch % 30 == 0 and epoch != 0:
                    for param_group in optimizer.param_groups:
                        param_group['lr'] *= 0.1

            if patience_counter >= patience:
                print(f"f stopping at epoch {epoch}")
                break

    except Exception as e:
        print(f"Training stopped with exception: {e}")
        traceback.print_exc()
        logging.error(f"Training stopped with exception: {e}\n{traceback.format_exc()}")
        log_detailed_info(batch_idx, inputs, targets, gender_targets, family_gt, genus_gt, target_list_sig,
                          xc1_sig, xc3_sof, batch_tree_loss, batch_total_loss)
    finally:
        print("Training terminated, saving history...")
        save_history_to_txt(history, os.path.join(save_dir, f'history_{save_name}.txt'))

    print(f"最佳验证损失: {best_val_loss:.6f} at epoch {best_epoch}")
    print(f"对应物种准确率: {best_species_acc_at_best_loss:.4f}%")
    generate_final_report(history, save_dir, save_name, dataset)

    class_test_results = test(net, true_testloader, device, dataset, CELoss, tree, 'Test')
    if 'family_stats' in class_test_results:
        generate_class_specific_report(class_test_results, save_dir, save_name)

    return history

###test_ap报错
def test_AP(model, dataset, test_set, test_data_loader, device):
    """
    Compute average precision (micro) and overall binary-match accuracy for the model outputs.
    Backward-compatible with:
      - test_set that provides multi-hot labels (InsectDataset2 with test_set.to_eval)
      - single-label datasets (InsectDataset) where labels are scalar indices
    """
    from sklearn.metrics import average_precision_score

    total = 0.0
    correct = 0.0
    collected_probs = None
    collected_labels = None

    model.eval()
    with torch.no_grad():
        for j, (images, labels, gender_labels) in enumerate(test_data_loader):
            try:
                images = images.to(device)

                # Forward
                if dataset == 'Insect':
                    y_order_sig, y_family_sig, y_species_sof, y_species_sig, _, _, y_gender = model(images)
                    batch_pMargin = torch.cat([y_order_sig, y_family_sig, torch.softmax(y_species_sof, dim=1)], dim=1).data
                else:
                    # fallback for other datasets (original code's other branch)
                    y_order_sig, y_species_sof, y_species_sig = model(images)
                    batch_pMargin = torch.cat([y_order_sig, torch.softmax(y_species_sof, dim=1)], dim=1).data

                # Ensure labels on same device for constructing select_labels
                labels = labels.to(batch_pMargin.device)

                # Build select_labels (multi-hot) compatible with batch_pMargin:
                # Case A: labels is already multi-hot 2D -> use mask if provided by test_set
                # Case B: labels is single-index 1D or shape (N,1) -> convert to one-hot aligned to batch_pMargin width
                if labels.dim() == 1 or (labels.dim() == 2 and labels.size(1) == 1):
                    # single scalar label per sample: create one-hot over batch_pMargin width
                    bsz = batch_pMargin.size(0)
                    width = batch_pMargin.size(1)
                    select_labels = torch.zeros((bsz, width), dtype=batch_pMargin.dtype, device=batch_pMargin.device)
                    idx = labels.view(-1).long()
                    # clamp to valid range to avoid indexing errors
                    idx_clamped = torch.clamp(idx, 0, width - 1)
                    select_labels[torch.arange(bsz, device=batch_pMargin.device), idx_clamped] = 1.0
                else:
                    # assume labels is multi-hot (N x M). If test_set has to_eval mask, select columns.
                    if hasattr(test_set, 'to_eval') and test_set.to_eval is not None:
                        mask = torch.tensor(test_set.to_eval, dtype=torch.bool, device=batch_pMargin.device)
                        # If labels is on CPU, move to device first
                        if labels.device != batch_pMargin.device:
                            labels = labels.to(batch_pMargin.device)
                        select_labels = labels[:, mask].to(dtype=batch_pMargin.dtype)
                    else:
                        # No mask available; assume labels already match pMargin shape
                        select_labels = labels.to(dtype=batch_pMargin.dtype, device=batch_pMargin.device)

                # Predicted binary (threshold 0.5)
                predicted = (batch_pMargin > 0.5)

                # Accumulate total/correct (binary matching)
                total += float(select_labels.numel())
                correct += float((predicted.to(torch.float64) == select_labels.to(torch.float64)).sum().item())

                # Collect for AP (move to cpu numpy)
                cpu_batch_pMargin = batch_pMargin.to('cpu').numpy()
                cpu_select_labels = select_labels.to('cpu').numpy()

                if j == 0:
                    collected_probs = cpu_batch_pMargin
                    collected_labels = cpu_select_labels
                else:
                    collected_probs = np.concatenate((collected_probs, cpu_batch_pMargin), axis=0)
                    collected_labels = np.concatenate((collected_labels, cpu_select_labels), axis=0)

            except Exception as e:
                print(f"[test_AP] Batch {j} processing error: {e}")
                continue

    if collected_probs is None or collected_labels is None or collected_labels.size == 0:
        print("[test_AP] No valid samples collected, returning 0s.")
        return 0.0, 0.0

    try:
        score = average_precision_score(collected_labels, collected_probs, average='micro')
        acc = float(correct) / float(total) if total > 0 else 0.0
        print(f"[test_AP] Accuracy: {acc:.6f}, AP (micro): {score:.6f}")
        return score, acc
    except Exception as e:
        print(f"[test_AP] Error computing AP: {e}")
        return 0.0, float(correct) / float(max(1.0, total))