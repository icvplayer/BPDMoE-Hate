import torch
import torch.distributed as dist
import torch.nn.functional as F

def info_nce_loss(feat, label, temperature=0.1):
    """
    feat : [B, D]  已 L2-normed
    label: [B]     0/1 标签（任意离散值均可）
    return 标量 loss
    """
    # 1. 跨卡收集，保留梯度
    if dist.is_initialized():
        ws = dist.get_world_size()
        rk = dist.get_rank()
        # feat
        buf = [torch.zeros_like(feat) for _ in range(ws)]
        dist.all_gather(buf, feat)
        buf[rk] = feat          # 保留梯度
        feat = torch.cat(buf)   # [B*ws, D]
        # label
        buf = [torch.zeros_like(label) for _ in range(ws)]
        dist.all_gather(buf, label)
        label = torch.cat(buf)  # [B*ws]
    feat = F.normalize(feat, dim=1, p=2)
    # 2. 相似度矩阵
    sim = torch.matmul(feat, feat.T) / temperature   # [N, N]

    # 3. 构造 target：每一行正样本位置为 1，其余为 0
    N = sim.size(0)
    eye = torch.arange(N, device=sim.device)
    pos_mask = label.unsqueeze(0) == label.unsqueeze(1)   # [N, N]
    pos_mask[eye, eye] = False                            # 去掉自己

    # 4. 构造 label 向量给 CrossEntropyLoss
    #    需要“每一行只有一个 1”作为 target，我们把所有正样本平均即可
    target = pos_mask.float()                               # [N, N]
    target = target / target.sum(dim=1, keepdim=True).clamp_min(1)

    # 5. InfoNCE = cross-entropy(logits=sim, target=target)
    return F.cross_entropy(sim, target)