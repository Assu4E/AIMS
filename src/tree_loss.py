from numpy.core.fromnumeric import shape
import torch
import torch.nn as nn


class TreeLoss(nn.Module):
    def __init__(self, hierarchy, total_nodes, levels, device):
        super(TreeLoss, self).__init__()
        self.stateSpace = self.generateStateSpace(hierarchy, total_nodes, levels).to(device)

    def forward(self, fs, labels, device):
        # 初始检查
        if torch.isnan(fs).any() or torch.isinf(fs).any():
            print(
                f"TreeLoss Input Issue: fs min/max: {fs.min().item():.6f}/{fs.max().item():.6f}, NaN: {torch.isnan(fs).any()}")
            raise ValueError("NaN or Inf detected in fs input")

        index = torch.mm(self.stateSpace, fs.T)
        joint = torch.exp(index)
        z = torch.sum(joint, dim=0)
        loss = torch.zeros(fs.shape[0], dtype=torch.float64).to(device)

        for i in range(len(labels)):
            select_indices = torch.where(self.stateSpace[:, labels[i]] > 0)[0]
            marginal = torch.sum(torch.index_select(joint[:, i], 0, select_indices))

            # 异常检测
            if marginal == 0 or z[i] == 0 or torch.isnan(marginal) or torch.isinf(marginal):
                print(f"TreeLoss Issue at sample {i}:")
                print(f"  Label: {labels[i].item()}, Selected indices: {select_indices.cpu().numpy()}")
                print(f"  Marginal: {marginal.item():.6f}, Z: {z[i].item():.6f}")
                print(f"  Joint min/max: {joint.min().item():.6f}/{joint.max().item():.6f}")
                print(f"  Index min/max: {index.min().item():.6f}/{index.max().item():.6f}")
                raise ValueError(f"Invalid marginal or z in TreeLoss for sample {i}")

            loss[i] = -torch.log(marginal / z[i] + 1e-12)  # epsilon防止log(0)

        if torch.isnan(loss).any() or torch.isinf(loss).any():
            print(f"TreeLoss Output Issue: Loss min/max: {loss.min().item():.6f}/{loss.max().item():.6f}")
            raise ValueError("NaN or Inf detected in TreeLoss output")

        return torch.mean(loss)

    def inference(self, fs, device):
        with torch.no_grad():
            index = torch.mm(self.stateSpace, fs.T)
            joint = torch.exp(index)
            z = torch.sum(joint, dim=0)
            pMargin = torch.zeros((fs.shape[0], fs.shape[1]), dtype=torch.float64).to(device)
            for i in range(fs.shape[0]):
                for j in range(fs.shape[1]):
                    pMargin[i, j] = torch.sum(
                        torch.index_select(joint[:, i], 0, torch.where(self.stateSpace[:, j] > 0)[0]))
            return pMargin

    def generateStateSpace(self, hierarchy, total_nodes, levels):
        stateSpace = torch.zeros(total_nodes + 1, total_nodes)
        recorded = torch.zeros(total_nodes)
        i = 1

        if levels == 2:
            for path in hierarchy:
                if recorded[path[1]] == 0:
                    stateSpace[i, path[1]] = 1
                    recorded[path[1]] = 1
                    i += 1
                stateSpace[i, path[1]] = 1
                stateSpace[i, path[0]] = 1
                i += 1

        elif levels == 3:
            for path in hierarchy:
                if recorded[path[1]] == 0:
                    stateSpace[i, path[1]] = 1
                    recorded[path[1]] = 1
                    i += 1
                if recorded[path[2]] == 0:
                    stateSpace[i, path[1]] = 1
                    stateSpace[i, path[2]] = 1
                    recorded[path[2]] = 1
                    i += 1
                stateSpace[i, path[1]] = 1
                stateSpace[i, path[2]] = 1
                stateSpace[i, path[0]] = 1
                i += 1

        if i == total_nodes + 1:
            return stateSpace
        else:
            print('Invalid StateSpace!!!')