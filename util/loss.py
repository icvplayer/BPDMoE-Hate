import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self,
                 alpha: float = 1.0,
                 gamma: float = 2.0,
                 pos_weight = None,
                 reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(self, inputs, targets):
        # 计算 BCE with logits，支持 pos_weight
        bce = F.binary_cross_entropy_with_logits(
            inputs, targets, pos_weight=self.pos_weight, reduction='none')

        # 先 sigmoid 得到概率，再算 pt
        p = torch.sigmoid(inputs)
        pt = torch.where(targets == 1, p, 1 - p)   # 正样本用 p，负样本用 1-p

        # Focal weight
        focal_weight = self.alpha * (1 - pt) ** self.gamma

        loss = focal_weight * bce

        if self.reduction == 'mean':
            return loss.mean() * 5.0
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
        
def load_balance_loss(gate_val, alpha=1e-2):
    """
    gate_val: [B, n_exp]  softmax 后的权重
    alpha:  损失缩放系数，经验 1e-2 ~ 1e-3
    return: 标量
    """
    n_exp = gate_val.size(1)
    # 1) 每个专家在本 batch 上被激活的总权重
    expert_weights = gate_val.sum(0)          # [n_exp]

    # 2) 每个专家在本 batch 上被“硬”选中的次数（top-2 里只要出现就算 1 次）
    #    这里用“只要概率>0 就算 1 次”的软版本，实现简单
    expert_counts  = (gate_val > 0).float().sum(0)  # [n_exp]

    # 3) 理想情况下，每个专家应该承担 1/n_exp 的比例
    avg_weight = expert_weights.mean()
    avg_count  = expert_counts.mean()

    # 4) 方差形式的负载均衡损失
    balance_weight = ((expert_weights - avg_weight) ** 2).sum() / n_exp
    balance_count  = ((expert_counts - avg_count)  ** 2).sum() / n_exp

    return alpha * (balance_weight + balance_count)


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (SupCon)
    输入:
        features: (B, D)  l2 已归一化
        labels:   (B,)    0/1 标签（任意类别）
        temperature: 默认 0.07
    输出:
        scalar loss
    """
    def __init__(self, temperature=0.07):
        super(SupConLoss, self).__init__()
        self.t = temperature

    def forward(self, features, labels):
        device = features.device
        batch_size = features.shape[0]
        # 去掉维度为 1 的轴，确保 (B,)
        if labels.dim() == 2:
            labels = labels.view(-1)
        # 归一化（若已归一化可省）
        features = F.normalize(features, dim=1)      # (B, D)

        # 计算余弦相似度矩阵 (B, B)
        similarity = torch.matmul(features, features.T) / self.t  # (B, B)

        # 同标签 mask（对角线置 0，去掉自身）
        labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)    # (B, B)
        eye = torch.eye(batch_size, device=device, dtype=torch.bool)
        pos_mask = labels_eq & (~eye)          # 正样本 mask
        neg_mask = ~labels_eq                  # 负样本 mask

        # 计算 log(sum(exp(正))) 和 log(sum(exp(负)))
        # 防止数值溢出：减去每行最大值
        logits_max, _ = torch.max(similarity, dim=1, keepdim=True)
        logits = similarity - logits_max.detach()

        # 分母 = 正 + 负
        exp_logits = torch.exp(logits)
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

        # 每行正样本平均
        mean_log_prob_pos = (log_prob * pos_mask).sum(1) / (pos_mask.sum(1) + 1e-8)

        # 最终损失
        loss = -mean_log_prob_pos
        return loss.mean()