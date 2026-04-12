import torch.nn as nn
from torch.nn import functional as F
import torch
from einops import rearrange
import math
from torch import Tensor
import logging

# ② 新建一个专门写 radius 的 logger
radius_logger = logging.getLogger('radius')
radius_logger.setLevel(logging.INFO)
radius_handler = logging.FileHandler('radius.log', mode='a')   # 追加写
radius_handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
radius_logger.addHandler(radius_handler)

class Artanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.clamp(-1 + 1e-5, 1 - 1e-5)
        ctx.save_for_backward(x)
        res = (torch.log_(1 + x).sub_(torch.log_(1 - x))).mul_(0.5)
        return res

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        return grad_output / (1 - input ** 2)


def artanh(x):
    return Artanh.apply(x)


class BlockDiagonalLinear_text(nn.Module):
    def __init__(self, block_size, in_features, out_features, curvature: float = 0.01):
        super(BlockDiagonalLinear_text, self).__init__()
        self.block_size = block_size
        self.r = int(out_features / block_size)  # 分为多少个块
        self.in_features = in_features
        self.out_features = out_features
        self.curvature = curvature
        # 创建对角分块矩阵的权重
        self.weights = nn.Parameter(torch.stack([
            torch.diag(torch.ones(block_size)) for _ in range(self.r)
        ]))
        self.out_features = out_features

    def block_diagonal(self, R):
        if len(R.shape) == 2:
            # Create a list of R repeated block_count times
            blocks = [R] * self.r
        else:
            # Create a list of R slices along the third dimension
            blocks = [R[i, ...] for i in range(self.r)]

        # Use torch.block_diag to create the block diagonal matrix
        A = torch.block_diag(*blocks)  # 沿对角线拼成大的矩阵

        return A

    def exp_map0(self, x: Tensor, eps: float = 1e-8) -> Tensor:
        """
        Exponential map: map points from the tangent space at the vertex
        to the hyperboloid using the exponential map of Lorentz model.
        """
        #if torch.norm(x) < eps:
        #    return torch.zeros_like(x)
        rc_xnorm = self.curvature ** 0.5 * torch.norm(x, dim=-1, keepdim=True)
        sinh_input = torch.clamp(rc_xnorm, min=eps, max=math.asinh(2 ** 15))
        _output = torch.sinh(sinh_input) * x / rc_xnorm
        return _output
    def expmap0(self, u):
        """
        Exponential map: map points from the tangent space at the vertex
        to the hyperboloid using the exponential map of poincare ball model.
        """
        #sqrt_c = self.curvature ** 0.5
        u_norm = torch.clamp_min(u.norm(dim=-1, p=2, keepdim=True), 1e-5)  # 计算u的2范数
        gamma_1 = self.tanh(self.curvature ** 0.5 * u_norm) * u / (self.curvature ** 0.5 * u_norm)  # 庞加莱球曲率映射
        return gamma_1

    def log_map0(self, x: Tensor, eps: float = 1e-8) -> Tensor:
        """
        Logarithmic map: map points from the hyperboloid to the tangent space
        at the vertex using the logarithmic map of Lorentz model.
        """
        #if torch.norm(x) < eps:
        #    return torch.zeros_like(x)
        rc_x_time = torch.sqrt(1 + self.curvature * torch.sum(x ** 2, dim=-1, keepdim=True))
        _distance0 = torch.acosh(torch.clamp(rc_x_time, min=1 + eps))
        rc_xnorm = self.curvature ** 0.5 * torch.norm(x, dim=-1, keepdim=True)
        _output = _distance0 * x / torch.clamp(rc_xnorm, min=eps)
        return _output

    def logmap0(self, y):
        """
        Logarithmic map: map points from the hyperboloid to the tangent space
        at the vertex using the logarithmic map of poincare ball model.
        Logarithmic map for :math:`y` from :math:`0` on the manifold.
        """
        sqrt_c = self.curvature ** 0.5
        y_norm = torch.clamp_min(y.norm(dim=-1, p=2, keepdim=True), 1e-5)
        return y / y_norm / sqrt_c * artanh(sqrt_c * y_norm)

    def mobius_matvec(self, m, x):
        r"""
        Generalization for matrix-vector multiplication to hyperbolic space defined as
        .. math::
            M \otimes_c x = (1/\sqrt{c}) \tanh\left(
                \frac{\|Mx\|_2}{\|x\|_2}\tanh^{-1}(\sqrt{c}\|x\|_2)
            \right)\frac{Mx}{\|Mx\|_2}
        Parameters
        ----------
        m : tensor
            matrix for multiplication
        x : tensor
            point on poincare ball
        c : float|tensor
            negative ball curvature
        Returns
        -------
        tensor
            Mobius matvec result
        """
        #c = torch.as_tensor(c).type_as(x)
        return self._mobius_matvec(m, x)


    def _mobius_matvec(self, m, x):
        x_norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), 1e-5)
        sqrt_c = self.curvature ** 0.5
        mx = x @ m.transpose(-1, -2)
        mx_norm = mx.norm(dim=-1, keepdim=True, p=2)
        res_c = self.tanh(mx_norm / x_norm * artanh(sqrt_c * x_norm)) * mx / (mx_norm * sqrt_c)  # 双曲空间向量乘积
        cond = (mx == 0).prod(-1, keepdim=True, dtype=torch.uint8)
        res_0 = torch.zeros(1, dtype=res_c.dtype).to(res_c.device)
        res = torch.where(cond.bool(), res_0, res_c)
        return self._project(res)  # 拉回到球内
    
    def _project(self, x, curvature=None):
        if curvature is None:
            curvature = self.curvature
        norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), 1e-5)
        maxnorm = (1 - 1e-3) / (curvature ** 0.5)
        cond = norm > maxnorm
        projected = x / norm * maxnorm
        return torch.where(cond, projected, x)
    def mobius_add(self, x, y):
        x2 = x.pow(2).sum(dim=-1, keepdim=True)
        y2 = y.pow(2).sum(dim=-1, keepdim=True)
        xy = (x * y).sum(dim=-1, keepdim=True)
        num = (1 + 2 * self.curvature * xy + self.curvature * y2) * x + (1 - self.curvature * x2) * y
        denom = 1 + 2 * self.curvature * xy + self.curvature ** 2 * x2 * y2
        return num / (denom + 1e-5)
    

    def mobius_inner(self, x, y, c=None):
        """
        双曲内积：⟨x,y⟩_c = ⟨x,y⟩ / (1-c‖x‖²)^{1/2} / (1-c‖y‖²)^{1/2}
        若 c 为 None 则使用 self.curvature（已改名为 self.c）
        """
        if c is None:
            c = self.curvature
        x_norm2 = x.pow(2).sum(dim=-1, keepdim=True)   # [B,1]
        y_norm2 = y.pow(2).sum(dim=-1, keepdim=True)   # [B,1]
        denom = (1 - c * x_norm2).clamp_min(1e-5).sqrt() * \
                (1 - c * y_norm2).clamp_min(1e-5).sqrt()
        return (x * y).sum(dim=-1, keepdim=True) / denom  # [B,1]

    def tanh(self, x, clamp=15):
        return x.clamp(-clamp, clamp).tanh()
    
    def get_poincare_ball(self, x):
        """把 x 映进庞加莱球后返回，供外部计算距离"""
        return self.expmap0(x)
    
    # ------------- 距离函数 -------------
    def dist(self, x, y, curvature=0.1):
        """庞加莱球距离，x/y 已在球内"""
        sqrt_c = curvature ** 0.5
        mob = self.mobius_add(-x, y)          # -x ⊕ y
        norm = mob.norm(dim=-1, p=2).clamp_min(1e-5)
        return 2 / sqrt_c * artanh(sqrt_c * norm)

    # ------------- 外部快速入口 -------------
    def get_poincare_ball_normal(self, x, curvature=0.1):
        """先归一化 → 缩放 → expmap0 → project"""
        x = F.normalize(x, dim=-1) * 0.9 / (curvature ** 0.5)
        return self._project(self.expmap0(x), curvature=curvature)
    
    def forward(self, x, visual=False):
        # 确保输入形状为 (batch_size, 512, 512)
        # 计算双曲空间映射 exp_map0
        output_hyperbolic = self.expmap0(x)  # 映射到双曲空间
        fix_filt = output_hyperbolic.data
        orig_dtype = fix_filt.dtype
        block_diagonal_weight = self.block_diagonal(self.weights)  # 乘一个可学习的对角矩阵
        output_hyperbolic_filt = self.mobius_matvec(block_diagonal_weight.to(orig_dtype), fix_filt)
        output_euclidean = self.logmap0(output_hyperbolic_filt)  # 映射回欧式空间
        # >>> 写 radius.log <<<
        with torch.no_grad():
            r_in  = x.norm(dim=-1).mean().item()
            r_out = output_euclidean.norm(dim=-1).mean().item()
        radius_logger.info('%s  radius  in=%.4f  out=%.4f',
                           'visual' if visual else 'text', r_in, r_out)
        return output_euclidean




class BlockDiagonalLinear(nn.Module):
    def __init__(self, block_size, in_features, out_features, curvature: float = 2.5):
        super(BlockDiagonalLinear, self).__init__()
        self.block_size = block_size
        self.r = int(out_features / block_size)
        self.in_features = in_features
        self.out_features = out_features
        self.curvature = curvature #nn.Parameter(torch.tensor(curvature), requires_grad=True)
        # 创建对角分块矩阵的权重
        self.weights = nn.Parameter(torch.stack([
            torch.diag(torch.ones(block_size)) for _ in range(self.r)
        ]))

    def block_diagonal(self, R):
        if len(R.shape) == 2:
            # Create a list of R repeated block_count times
            blocks = [R] * self.r
        else:
            # Create a list of R slices along the third dimension
            blocks = [R[i, ...] for i in range(self.r)]

        # Use torch.block_diag to create the block diagonal matrix
        A = torch.block_diag(*blocks)

        return A

    def exp_map0(self, x: Tensor, eps: float = 1e-8) -> Tensor:
        """
        Exponential map: map points from the tangent space at the vertex
        to the hyperboloid using the exponential map of Lorentz model.
        """
        rc_xnorm = self.curvature ** 0.5 * torch.norm(x, dim=-1, keepdim=True)
        sinh_input = torch.clamp(rc_xnorm, min=eps, max=math.asinh(2 ** 15))
        _output = torch.sinh(sinh_input) * x / rc_xnorm
        return _output

    def expmap0(self, u):
        """
        Exponential map: map points from the tangent space at the vertex
        to the hyperboloid using the exponential map of poincare ball model.
        """
        u_norm = torch.clamp_min(u.norm(dim=-1, p=2, keepdim=True), 1e-5)
        gamma_1 = self.tanh(self.curvature ** 0.5 * u_norm) * u / (self.curvature ** 0.5 * u_norm)
        return gamma_1

    def log_map0(self, x: Tensor, eps: float = 1e-8) -> Tensor:
        """
        Logarithmic map: map points from the hyperboloid to the tangent space
        at the vertex using the logarithmic map of Lorentz model.
        """
        rc_x_time = torch.sqrt(1 + self.curvature * torch.sum(x ** 2, dim=-1, keepdim=True))
        _distance0 = torch.acosh(torch.clamp(rc_x_time, min=1 + eps))
        rc_xnorm = self.curvature ** 0.5 * torch.norm(x, dim=-1, keepdim=True)
        _output = _distance0 * x / torch.clamp(rc_xnorm, min=eps)
        return _output

    def logmap0(self, y):
        """
        Logarithmic map: map points from the hyperboloid to the tangent space
        at the vertex using the logarithmic map of poincare ball model.
        Logarithmic map for :math:`y` from :math:`0` on the manifold.
        """
        sqrt_c = self.curvature ** 0.5
        y_norm = torch.clamp_min(y.norm(dim=-1, p=2, keepdim=True), 1e-5)
        return y / y_norm / sqrt_c * artanh(sqrt_c * y_norm)

    def tanh(self, x, clamp=15):
        return x.clamp(-clamp, clamp).tanh()
    
    def get_poincare_ball(self, x):
        return self.expmap0(x)
    
    def dist(self, x, y):
        """庞加莱球距离，x/y 已在球内"""
        sqrt_c = self.curvature ** 0.5
        mob = self.mobius_add(-x, y)          # -x ⊕ y
        norm = mob.norm(dim=-1, p=2).clamp_min(1e-5)
        return 2 / sqrt_c * artanh(sqrt_c * norm)

    # ------------- 外部快速入口 -------------
    def get_poincare_ball_normal(self, x):
        """先归一化 → 缩放 → expmap0 → project"""
        x = F.normalize(x, dim=-1) * 0.9 / (self.curvature ** 0.5)
        return self._project(self.expmap0(x))    
       
    def mobius_matvec(self, m, x):
        r"""
        Generalization for matrix-vector multiplication to hyperbolic space defined as
        .. math::
            M \otimes_c x = (1/\sqrt{c}) \tanh\left(
                \frac{\|Mx\|_2}{\|x\|_2}\tanh^{-1}(\sqrt{c}\|x\|_2)
            \right)\frac{Mx}{\|Mx\|_2}
        Parameters
        ----------
        m : tensor
            matrix for multiplication
        x : tensor
            point on poincare ball
        c : float|tensor
            negative ball curvature
        Returns
        -------
        tensor
            Mobius matvec result
        """
        #c = torch.as_tensor(c).type_as(x)
        return self._mobius_matvec(m, x)


    def _mobius_matvec(self, m, x):
        x_norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), 1e-5)
        sqrt_c = self.curvature ** 0.5
        mx = x @ m.transpose(-1, -2)
        mx_norm = mx.norm(dim=-1, keepdim=True, p=2)
        res_c = self.tanh(mx_norm / x_norm * artanh(sqrt_c * x_norm)) * mx / (mx_norm * sqrt_c)
        cond = (mx == 0).prod(-1, keepdim=True, dtype=torch.uint8)
        res_0 = torch.zeros(1, dtype=res_c.dtype).to(res_c.device)
        res = torch.where(cond.bool(), res_0, res_c)
        return self._project(res)

    def mobius_add(self, x, y):
        x2 = x.pow(2).sum(dim=-1, keepdim=True)
        y2 = y.pow(2).sum(dim=-1, keepdim=True)
        xy = (x * y).sum(dim=-1, keepdim=True)
        num = (1 + 2 * self.curvature * xy + self.curvature * y2) * x + (1 - self.curvature * x2) * y
        denom = 1 + 2 * self.curvature * xy + self.curvature ** 2 * x2 * y2
        return num / (denom + 1e-5)
    
    def mobius_inner(self, x, y, c=None):
        """
        双曲内积：⟨x,y⟩_c = ⟨x,y⟩ / (1-c‖x‖²)^{1/2} / (1-c‖y‖²)^{1/2}
        若 c 为 None 则使用 self.curvature（已改名为 self.c）
        """
        if c is None:
            c = self.curvature
        x_norm2 = x.pow(2).sum(dim=-1, keepdim=True)   # [B,1]
        y_norm2 = y.pow(2).sum(dim=-1, keepdim=True)   # [B,1]
        denom = (1 - c * x_norm2).clamp_min(1e-5).sqrt() * \
                (1 - c * y_norm2).clamp_min(1e-5).sqrt()
        return (x * y).sum(dim=-1, keepdim=True) / denom  # [B,1]
    
    def _project(self, x):
        norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), 1e-5)
        maxnorm = (1 - 1e-3) / (self.curvature ** 0.5)
        cond = norm > maxnorm
        projected = x / norm * maxnorm
        return torch.where(cond, projected, x)

    def tanh(self, x, clamp=15):
        return x.clamp(-clamp, clamp).tanh()
    

    def forward(self, x, visual=False):
        output_hyperbolic = self.expmap0(x)
        fix_filt = output_hyperbolic.data
        orig_dtype = fix_filt.dtype
        block_diagonal_weight = self.block_diagonal(self.weights)
        output_hyperbolic_filt_stretch = self.mobius_matvec(block_diagonal_weight.to(orig_dtype), fix_filt)
        output_euclidean = self.logmap0(output_hyperbolic_filt_stretch)
        # >>> 写 radius.log <<<
        with torch.no_grad():
            r_in  = x.norm(dim=-1).mean().item()
            r_out = output_euclidean.norm(dim=-1).mean().item()
        radius_logger.info('%s  radius  in=%.4f  out=%.4f',
                           'visual' if visual else 'text', r_in, r_out)
        return output_euclidean


def forward_attn_init(self, x):
    B, N, C = x.shape
    res_x = x
    # 1. 构造 (3C, C) 权重：把原来的 (C, C) 复制三份
    w = self.attn.proj.weight                      # (C, C)
    in_proj_weight = torch.cat([w, w, w], dim=0)   # (3C, C)
    in_proj_bias   = torch.cat([self.attn.proj.bias] * 3, dim=0) if self.attn.proj.bias is not None else None

    # 2. 双曲映射
    in_proj_weight_new = self.hyperbolic_attn(in_proj_weight, visual=False)

    # 3. 一次性线性映射
    qkv = F.linear(self.norm1(x), weight=in_proj_weight_new, bias=in_proj_bias)
    qkv = qkv.reshape(B, N, 3, self.attn.num_heads, C // self.attn.num_heads)\
             .permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]

    attn = (q @ k.transpose(-2, -1)) * (float(C // self.attn.num_heads) ** -0.5)
    # self.attn_mask 不存在，删除下面一行
    # attn = attn + self.attn_mask.unsqueeze(0).unsqueeze(1).to(dtype=x.dtype, device=x.device)
    attn = attn.softmax(dim=-1)
    out = (attn @ v).transpose(1, 2).reshape(B, N, C)
    out = self.attn.proj(out)
    out = self.dp(out)
    final = res_x + out
    final = final + self.mlp(self.norm2(final))   # <-- 改这里
    return final


def oft_forward_vision_init(self, x):
    B, N, C = x.shape
    res_x = x
    # 1. 构造 (3C, C) 权重
    w = self.attn.proj.weight
    in_proj_weight = torch.cat([w, w, w], dim=0)
    in_proj_bias   = torch.cat([self.attn.proj.bias] * 3, dim=0) if self.attn.proj.bias is not None else None

    # 2. 双曲映射
    in_proj_weight_new = self.hyperbolic_attn(in_proj_weight, visual=True)

    # 3. 一次性线性映射
    qkv = F.linear(self.norm1(x), weight=in_proj_weight_new, bias=in_proj_bias)
    qkv = qkv.reshape(B, N, 3, self.attn.num_heads, C // self.attn.num_heads)\
             .permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]

    attn = (q @ k.transpose(-2, -1)) * (float(C // self.attn.num_heads) ** -0.5)
    attn = attn.softmax(dim=-1)
    out = (attn @ v).transpose(1, 2).reshape(B, N, C)
    out = self.attn.proj(out)          # <-- 改这里
    out = self.dp(out)
    final = res_x + out
    final = final + self.mlp(self.norm2(final))   # <-- 改这里
    return final



class Adapter_init(nn.Module):
    def __init__(self, hidden_size, dim, curvature_ratio=1.0):
        super().__init__()
        self.hidden_size = hidden_size
        # 三个独立的分块映射
        self.adapter_q = BlockDiagonalLinear(block_size=dim,
                                             in_features=hidden_size,
                                             out_features=hidden_size,
                                             curvature=curvature_ratio)
        self.adapter_k = BlockDiagonalLinear(block_size=dim,
                                             in_features=hidden_size,
                                             out_features=hidden_size,
                                             curvature=curvature_ratio)
        self.adapter_v = BlockDiagonalLinear(block_size=dim,
                                             in_features=hidden_size,
                                             out_features=hidden_size,
                                             curvature=curvature_ratio)
        # 用于缓存最新一次 forward 的权重
        self.register_buffer('in_proj_weight', torch.empty(0), persistent=False)

    def hyperbolic_align_loss(self, other_adapter, split_id=0, layer_weight=1.0):
            """
            可导的逐层双曲对齐损失，只算 Q/K，返回标量 tensor
            split_id: 0->Q, 1->K, 2->V
            """
            self_w  = self.in_proj_weight.chunk(3, dim=0)[split_id].view(-1)
            other_w = other_adapter.in_proj_weight.chunk(3, dim=0)[split_id].view(-1)

            h_self  = self.adapter_q.get_poincare_ball(self_w)
            h_other = other_adapter.adapter_q.get_poincare_ball(other_w)

            cos_sim = F.cosine_similarity(h_self, h_other, dim=0)
            return cos_sim          # 标量

    # 恢复单 tensor 输入，内部拆
    def forward(self, in_proj_weight, visual=False):
        """
        in_proj_weight: (3*D, D)  –  先拆成 Q/K/V 再分别映射，最后拼回
        """
        self.in_proj_weight = in_proj_weight
        D = self.hidden_size
        q_w, k_w, v_w = in_proj_weight.chunk(3, dim=0)   # 每份 (D, D)
        orig_dtype = in_proj_weight.dtype
        q_new = self.adapter_q(q_w, visual=visual)
        k_new = self.adapter_k(k_w, visual=visual)
        v_new = self.adapter_v(v_w, visual=visual)
        return torch.cat([q_new, k_new, v_new], dim=0).to(orig_dtype)


class Adapter_init_text(nn.Module):
    def __init__(self, hidden_size, dim, curvature_ratio=1.0):
        super().__init__()
        # 统一属性名，与 Adapter_init 保持一致
        self.adapter_q = BlockDiagonalLinear_text(block_size=dim, in_features=hidden_size, out_features=hidden_size, curvature=curvature_ratio)
        self.adapter_k = BlockDiagonalLinear_text(block_size=dim, in_features=hidden_size, out_features=hidden_size, curvature=curvature_ratio)
        self.adapter_v = BlockDiagonalLinear_text(block_size=dim, in_features=hidden_size, out_features=hidden_size, curvature=curvature_ratio)

        self.dim = dim
        self.register_buffer('in_proj_weight', torch.empty(0), persistent=False)

    def hyperbolic_align_loss(self, other_adapter, split_id=0, layer_weight=1.0):
        self_w  = self.in_proj_weight.chunk(3, dim=0)[split_id].view(-1)
        other_w = other_adapter.in_proj_weight.chunk(3, dim=0)[split_id].view(-1)

        h_self  = self.adapter_q.get_poincare_ball(self_w)
        h_other = other_adapter.adapter_q.get_poincare_ball(other_w)

        cos_sim = F.cosine_similarity(h_self, h_other, dim=0)
        return cos_sim

    def forward(self, attn, visual=False):
        self.in_proj_weight = attn
        orig_dtype = attn.dtype

        fix_filt = attn.data
        q_proj_weight, k_proj_weight, v_proj_weight = fix_filt.chunk(3, dim=0)

        filt_q = self.adapter_q(q_proj_weight, visual=visual)
        filt_k = self.adapter_k(k_proj_weight, visual=visual) 
        filt_v = self.adapter_v(v_proj_weight, visual=visual)

        filt  = torch.cat([filt_q, filt_k, filt_v], dim=0)
        return filt.to(orig_dtype)


# ----------------  适配 TransformerBlock（图像） ----------------# ...

def set_adapter_image_experts(model, dim=32, hidden_size=768, curvature=0.01):
    from .models_mae import Block          # ① 恢复
    count = 0
    expert = model[-1]
    for blk in expert:
        if type(blk) == Block:         # ③ 只认 Block
            blk.hyperbolic_attn = Adapter_init(hidden_size, dim, curvature)
            blk.dp = nn.Dropout(blk.attn.dropout.p if hasattr(blk.attn, 'dropout') else 0.1)
            blk.count = 11
            bound = oft_forward_vision_init.__get__(blk, blk.__class__)
            setattr(blk, 'forward', bound)
            count += 1
    print(f'[hyperbolic] image_experts 注入完成，共 {count} 个 Block')


def set_adapter_text_experts(model, dim=32, hidden_size=768, curvature=1.0):
    from .models_mae import Block
    count = 0
    expert = model[-1]
    for blk in expert:
        if type(blk) == Block:
            blk.hyperbolic_attn = Adapter_init_text(hidden_size, dim, curvature)
            blk.dp = nn.Dropout(blk.attn.dropout.p if hasattr(blk.attn, 'dropout') else 0.1)
            blk.count = 0
            bound = forward_attn_init.__get__(blk, blk.__class__)
            setattr(blk, 'forward', bound)
            count += 1
    print(f'[hyperbolic] text_experts 注入完成，共 {count} 个 Block')


class BlockDiagonalLinear_mm(nn.Module):
    """专为 mm_experts 单独建一份权重，结构与 BlockDiagonalLinear_text 完全一致"""
    def __init__(self, block_size, in_features, out_features, curvature: float = 0.5):
        super().__init__()
        self.block_size = block_size
        self.r = int(out_features / block_size)
        self.in_features = in_features
        self.out_features = out_features
        self.curvature = curvature
        # 独立权重
        self.weights = nn.Parameter(torch.stack([
            torch.diag(torch.ones(block_size)) for _ in range(self.r)
        ]))

    def block_diagonal(self, R):
        if len(R.shape) == 2:
            blocks = [R] * self.r
        else:
            blocks = [R[i, ...] for i in range(self.r)]
        return torch.block_diag(*blocks)

    # 以下方法直接抄 BlockDiagonalLinear_text，保持完全一致
    def expmap0(self, u):
        u_norm = torch.clamp_min(u.norm(dim=-1, p=2, keepdim=True), 1e-5)
        return self.tanh(self.curvature ** 0.5 * u_norm) * u / (self.curvature ** 0.5 * u_norm)

    def logmap0(self, y):
        sqrt_c = self.curvature ** 0.5
        y_norm = torch.clamp_min(y.norm(dim=-1, p=2, keepdim=True), 1e-5)
        return y / y_norm / sqrt_c * artanh(sqrt_c * y_norm)

    def _mobius_matvec(self, m, x):
        x_norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), 1e-5)
        sqrt_c = self.curvature ** 0.5
        mx = x @ m.transpose(-1, -2)
        mx_norm = mx.norm(dim=-1, keepdim=True, p=2)
        res_c = self.tanh(mx_norm / x_norm * artanh(sqrt_c * x_norm)) * mx / (mx_norm * sqrt_c)
        cond = (mx == 0).prod(-1, keepdim=True, dtype=torch.uint8)
        res_0 = torch.zeros(1, dtype=res_c.dtype).to(res_c.device)
        res = torch.where(cond.bool(), res_0, res_c)
        return self._project(res)

    def mobius_add(self, x, y):
        x2 = x.pow(2).sum(dim=-1, keepdim=True)
        y2 = y.pow(2).sum(dim=-1, keepdim=True)
        xy = (x * y).sum(dim=-1, keepdim=True)
        num = (1 + 2 * self.curvature * xy + self.curvature * y2) * x + (1 - self.curvature * x2) * y
        denom = 1 + 2 * self.curvature * xy + self.curvature ** 2 * x2 * y2
        return num / (denom + 1e-5)

    def _project(self, x):
        norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), 1e-5)
        maxnorm = (1 - 1e-3) / (self.curvature ** 0.5)
        cond = norm > maxnorm
        projected = x / norm * maxnorm
        return torch.where(cond, projected, x)

    def tanh(self, x, clamp=15):
        return x.clamp(-clamp, clamp).tanh()

    def forward(self, x, visual=False):
        # 与 BlockDiagonalLinear_text 完全一致
        output_hyperbolic = self.expmap0(x)
        fix_filt = output_hyperbolic.data
        orig_dtype = fix_filt.dtype
        block_diagonal_weight = self.block_diagonal(self.weights)
        output_hyperbolic_filt = self._mobius_matvec(block_diagonal_weight.to(orig_dtype), fix_filt)
        output_euclidean = self.logmap0(output_hyperbolic_filt)
        with torch.no_grad():
            r_in  = x.norm(dim=-1).mean().item()
            r_out = output_euclidean.norm(dim=-1).mean().item()
        radius_logger.info('%s  radius  in=%.4f  out=%.4f', 'mm', r_in, r_out)
        return output_euclidean

# ... existing code ...
class Adapter_init_mm(nn.Module):
    """专为 mm_experts 再建一份独立参数"""
    def __init__(self, hidden_size, dim, curvature_ratio=0.5):
        super().__init__()
        self.adapter_q = BlockDiagonalLinear_mm(block_size=dim,
                                                in_features=hidden_size,
                                                out_features=hidden_size,
                                                curvature=curvature_ratio)
        self.adapter_k = BlockDiagonalLinear_mm(block_size=dim,
                                                in_features=hidden_size,
                                                out_features=hidden_size,
                                                curvature=curvature_ratio)
        self.adapter_v = BlockDiagonalLinear_mm(block_size=dim,
                                                in_features=hidden_size,
                                                out_features=hidden_size,
                                                curvature=curvature_ratio)
        self.register_buffer('in_proj_weight', torch.empty(0), persistent=False)

    def forward(self, attn, visual=False):
        self.in_proj_weight = attn
        orig_dtype = attn.dtype
        q, k, v = attn.chunk(3, dim=0)
        q = self.adapter_q(q, visual=visual)
        k = self.adapter_k(k, visual=visual)
        v = self.adapter_v(v, visual=visual)
        return torch.cat([q, k, v], dim=0).to(orig_dtype)


def set_adapter_mm_experts(model, dim=32, hidden_size=768, curvature=0.5):
    from .models_mae import Block
    count = 0
    expert = model[-1]          # model 是 nn.ModuleList
    for blk in expert:
        if type(blk) == Block:
            blk.hyperbolic_attn = Adapter_init_mm(hidden_size, dim, curvature)
            blk.dp = nn.Dropout(blk.attn.dropout.p if hasattr(blk.attn, 'dropout') else 0.1)
            blk.count = 0
            bound = forward_attn_init.__get__(blk, blk.__class__)
            setattr(blk, 'forward', bound)
            count += 1
    print(f'[hyperbolic] mm_experts 注入完成，共 {count} 个 Block')