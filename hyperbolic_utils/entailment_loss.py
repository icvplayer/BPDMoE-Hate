import torch
import math
import sys
from pathlib import Path

# 将当前工作目录添加到 sys.path 开头，使 Python 优先在此目录中查找模块
sys.path.insert(0, str(Path(__file__).parent.parent))
from hyperbolic_utils.math_utils import artanh  # 假设已实现双曲反正切函数

def poincare_oxy_angle(x, y, c, eps=1e-8):
    """
    基于 MERU 论文逻辑：计算庞加莱球中文本点 x 处的外部角 ext(x,y) = π - ∠Oxy
    x: 文本特征 (B, D) → 点 X
    y: 图像特征 (B, D) → 点 Y
    c: 曲率参数
    返回：外部角 ext(x,y)（弧度），用于蕴含锥损失计算
    """
    sqrt_c = torch.sqrt(c)
    batch_size = x.shape[0]
    
    # 1. 计算三个关键双曲距离（庞加莱球公式）
    # d_Ox: 原点 O 到文本 x 的双曲距离
    x_norm = torch.norm(x, dim=-1, keepdim=False).clamp_min(eps)
    d_Ox = 2 * artanh(sqrt_c * x_norm) / sqrt_c
    # d_Oy: 原点 O 到图像 y 的双曲距离
    y_norm = torch.norm(y, dim=-1, keepdim=False).clamp_min(eps)
    d_Oy = 2 * artanh(sqrt_c * y_norm) / sqrt_c
    # d_xy: 文本 x 到图像 y 的双曲距离（Möbius 减法）
    mobius_diff = poincare_mobius_add(-x, y, c)  # 双曲减法：y -_h x
    diff_norm = torch.norm(mobius_diff, dim=-1, keepdim=False).clamp_min(eps)
    d_xy = 2 * artanh(sqrt_c * diff_norm) / sqrt_c
    
    # 2. 用双曲余弦定理求内角 ∠Oxy 的余弦值
    numerator = torch.cosh(sqrt_c * d_Ox) * torch.cosh(sqrt_c * d_xy) - torch.cosh(sqrt_c * d_Oy)
    denominator = torch.sinh(sqrt_c * d_Ox) * torch.sinh(sqrt_c * d_xy) + eps
    cos_inner_angle = numerator / denominator  # cos(∠Oxy)
    cos_inner_angle = torch.clamp(cos_inner_angle, -1 + eps, 1 - eps)
    
    # 3. 计算内角 ∠Oxy，再求外部角 ext(x,y) = π - ∠Oxy
    inner_angle = torch.acos(cos_inner_angle)  # 内角 ∠Oxy
    ext_angle = torch.pi - inner_angle        # 外部角，匹配论文定义
    
    return ext_angle

def poincare_half_aperture(x, c, min_radius=0.1, eps=1e-8):
    """
    计算庞加莱球中以x为顶点的蕴含锥半顶角
    x: 文本特征 (B, D)
    c: 曲率参数
    min_radius: 最小半径（控制锥的大小）
    """
    sqrt_c = torch.sqrt(c)
    x_norm = torch.norm(x, dim=-1, keepdim=False).clamp_min(eps)
    
    # 计算x到原点的双曲距离
    dist_ox = 2 * artanh(sqrt_c * x_norm) / sqrt_c
    
    # 半顶角计算（基于测地线发散特性）
    tanh_term = torch.tanh(sqrt_c * dist_ox / 2)
    asin_input = (min_radius * sqrt_c) / (tanh_term + eps)
    asin_input = torch.clamp(asin_input, -1 + eps, 1 - eps)
    return torch.asin(asin_input)

def poincare_mobius_add(x, y, c, dim=-1):
    """庞加莱球中的加法运算（来自提供的代码）"""
    x2 = x.pow(2).sum(dim=dim, keepdim=True)
    y2 = y.pow(2).sum(dim=dim, keepdim=True)
    xy = (x * y).sum(dim=dim, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = 1 + 2 * c * xy + c ** 2 * x2 * y2
    return (num / denom.clamp_min(1e-15)).squeeze(dim)

def compute_entailment_loss(text_hyp, image_hyp, c, min_radius=0.1):
    if len(text_hyp.shape) == 3:
        text_hyp = text_hyp.mean(dim=0)
        image_hyp  = image_hyp.mean(dim=0)
    _angle = poincare_oxy_angle(text_hyp, image_hyp, c)
    _aperture = poincare_half_aperture(text_hyp, c)
    # 计算蕴含损失
    entailment_loss = torch.clamp(_angle - _aperture, min=0).mean()
    return entailment_loss

def compute_entailment_loss_destroy(text_hyp, image_hyp, c, min_radius=0.1):
    if len(text_hyp.shape) == 3:
        text_hyp = text_hyp.mean(dim=0)
        image_hyp  = image_hyp.mean(dim=0)
    text_hyp = text_hyp.norm(dim=-1)
    image_hyp = image_hyp.norm(dim=-1)

    diff = torch.abs(text_hyp - image_hyp)
    entailment_loss = diff.mean()

    return entailment_loss

# 测试代码
if __name__ == "__main__":
    torch.manual_seed(42)
    L, B, D = 10, 4, 3
    text_feats = torch.randn(L, B, D)  # 文本特征（欧式空间）
    image_feats = torch.randn(L, B, D)  # 图像特征（欧式空间）
    
    # 初始化庞加莱球流形
    from models.hyperbolic_v2 import PoincareBall
    manifold = PoincareBall()
    c = torch.tensor([1.0])  # 曲率参数
    
    # 将欧式特征映射到庞加莱球
    text_hyp = manifold.expmap0(text_feats, c)
    image_hyp = manifold.expmap0(image_feats, c)
    
    # 计算庞加莱空间中的角度和半顶角
    # _angle = poincare_oxy_angle(text_hyp, image_hyp, c)
    # _aperture = poincare_half_aperture(text_hyp, c)
    
    # # 计算蕴含损失
    # entailment_loss = torch.clamp(_angle - _aperture, min=0).mean()

    # 计算 entailment loss
    entailment_loss = compute_entailment_loss(text_hyp, image_hyp, c)
    
    # print(f"角度 (_angle): {_angle}")
    # print(f"半顶角 (_aperture): {_aperture}")
    print(f"蕴含损失 (entailment_loss): {entailment_loss}")