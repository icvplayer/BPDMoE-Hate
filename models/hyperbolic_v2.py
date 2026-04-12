"""Poincare ball manifold."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.transformer_block import TransformerEncoder
from manifolds.base import Manifold
from hyperbolic_utils.math_utils import artanh, tanh
from hyperbolic_utils.entailment_loss import compute_entailment_loss, compute_entailment_loss_destroy

class PoincareBall(Manifold):
    """
    PoicareBall Manifold class.

    We use the following convention: x0^2 + x1^2 + ... + xd^2 < 1 / c

    Note that 1/sqrt(c) is the Poincare ball radius.

    """

    def __init__(self, ):
        super(PoincareBall, self).__init__()
        self.name = 'PoincareBall'
        self.min_norm = 1e-15
        self.eps = {torch.float32: 4e-3, torch.float64: 1e-5}

    def sqdist(self, p1, p2, c):
        sqrt_c = c ** 0.5
        dist_c = artanh(
            sqrt_c * self.mobius_add(-p1, p2, c, dim=-1).norm(dim=-1, p=2, keepdim=False)
        )
        dist = dist_c * 2 / sqrt_c
        return dist ** 2

    def _lambda_x(self, x, c):
        x_sqnorm = torch.sum(x.data.pow(2), dim=-1, keepdim=True)
        return 2 / (1. - c * x_sqnorm).clamp_min(self.min_norm)

    def egrad2rgrad(self, p, dp, c):
        lambda_p = self._lambda_x(p, c)
        dp /= lambda_p.pow(2)
        return dp

    def proj(self, x, c):
        norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), self.min_norm)
        maxnorm = (1 - self.eps[x.dtype]) / (c ** 0.5)
        cond = norm > maxnorm
        projected = x / norm * maxnorm
        return torch.where(cond, projected, x)

    def proj_tan(self, u, p, c):
        return u

    def proj_tan0(self, u, c):
        return u

    def expmap(self, u, p, c):
        sqrt_c = c ** 0.5
        u_norm = u.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        second_term = (
                tanh(sqrt_c / 2 * self._lambda_x(p, c) * u_norm)
                * u
                / (sqrt_c * u_norm)
        )
        gamma_1 = self.mobius_add(p, second_term, c)
        return gamma_1

    def logmap(self, p1, p2, c):
        sub = self.mobius_add(-p1, p2, c)
        sub_norm = sub.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        lam = self._lambda_x(p1, c)
        sqrt_c = c ** 0.5
        return 2 / sqrt_c / lam * artanh(sqrt_c * sub_norm) * sub / sub_norm

    def expmap0(self, u, c):
        sqrt_c = c ** 0.5
        u_norm = torch.clamp_min(u.norm(dim=-1, p=2, keepdim=True), self.min_norm)
        gamma_1 = tanh(sqrt_c * u_norm) * u / (sqrt_c * u_norm)
        return gamma_1

    def logmap0(self, p, c):
        sqrt_c = c ** 0.5
        p_norm = p.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        # p_norm = p / 150
        p_norm_act = torch.sigmoid(p_norm)
        scale = 1. / sqrt_c * artanh(sqrt_c * p_norm_act) / p_norm_act
        return scale * p

    def mobius_add(self, x, y, c, dim=-1):
        x2 = x.pow(2).sum(dim=dim, keepdim=True)
        y2 = y.pow(2).sum(dim=dim, keepdim=True)
        xy = (x * y).sum(dim=dim, keepdim=True)
        num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
        denom = 1 + 2 * c * xy + c ** 2 * x2 * y2
        return num / denom.clamp_min(self.min_norm)

    def mobius_matvec(self, m, x, c):
        sqrt_c = c ** 0.5
        x_norm = x.norm(dim=-1, keepdim=True, p=2).clamp_min(self.min_norm)
        mx = x @ m.transpose(-1, -2)
        mx_norm = mx.norm(dim=-1, keepdim=True, p=2).clamp_min(self.min_norm)
        res_c = tanh(mx_norm / x_norm * artanh(sqrt_c * x_norm)) * mx / (mx_norm * sqrt_c)
        cond = (mx == 0).prod(-1, keepdim=True, dtype=torch.uint8)
        res_0 = torch.zeros(1, dtype=res_c.dtype, device=res_c.device)
        res = torch.where(cond, res_0, res_c)
        return res

    def init_weights(self, w, c, irange=1e-5):
        w.data.uniform_(-irange, irange)
        return w

    def _gyration(self, u, v, w, c, dim: int = -1):
        u2 = u.pow(2).sum(dim=dim, keepdim=True)
        v2 = v.pow(2).sum(dim=dim, keepdim=True)
        uv = (u * v).sum(dim=dim, keepdim=True)
        uw = (u * w).sum(dim=dim, keepdim=True)
        vw = (v * w).sum(dim=dim, keepdim=True)
        c2 = c ** 2
        a = -c2 * uw * v2 + c * vw + 2 * c2 * uv * vw
        b = -c2 * vw * u2 - c * uw
        d = 1 + 2 * c * uv + c2 * u2 * v2
        return w + 2 * (a * u + b * v) / d.clamp_min(self.min_norm)

    def inner(self, x, c, u, v=None, keepdim=False):
        if v is None:
            v = u
        lambda_x = self._lambda_x(x, c)
        return lambda_x ** 2 * (u * v).sum(dim=-1, keepdim=keepdim)

    def ptransp(self, x, y, u, c):
        lambda_x = self._lambda_x(x, c)
        lambda_y = self._lambda_x(y, c)
        return self._gyration(y, -x, u, c) * lambda_x / lambda_y

    def ptransp_(self, x, y, u, c):
        lambda_x = self._lambda_x(x, c)
        lambda_y = self._lambda_x(y, c)
        return self._gyration(y, -x, u, c) * lambda_x / lambda_y

    def ptransp0(self, x, u, c):
        lambda_x = self._lambda_x(x, c)
        return 2 * u / lambda_x.clamp_min(self.min_norm)

    def to_hyperboloid(self, x, c):
        K = 1./ c
        sqrtK = K ** 0.5
        sqnorm = torch.norm(x, p=2, dim=1, keepdim=True) ** 2
        return sqrtK * torch.cat([K + sqnorm, 2 * sqrtK * x], dim=1) / (K - sqnorm)
    
num_heads = 2

class HyperbolicCoAttention(nn.Module):
    def __init__(self, manifold, curvature, n_hidden):
        super(HyperbolicCoAttention, self).__init__()
        self.manifold = manifold
        self.curvature = curvature
        self.n_hidden = n_hidden
        self.kq_coatt = TransformerEncoder(  # 标准的transformer编码器
            embed_dim=self.n_hidden,
            num_heads=num_heads,                # 4
            layers=1,                  # 1
            attn_dropout=0,       # 0
            relu_dropout=0,         # 0
            res_dropout=0,           # 0
            embed_dropout=0,         # 0
            attn_mask=True,  # True
            fc_hid_coeff=4,  # 4
        )
        self.qk_coatt = TransformerEncoder(
            embed_dim=self.n_hidden,
            num_heads=num_heads,                # 4
            layers=1,                  # 2
            attn_dropout=0,       # 0
            relu_dropout=0,         # 0
            res_dropout=0,           # 0
            embed_dropout=0,         # 0
            attn_mask=True,
            fc_hid_coeff=4,
        )

    def forward(self, hypblc_img, hypblc_txt):
        curvature = self.curvature.to(hypblc_img.device)
        img_size = hypblc_img.size()
        txt_size = hypblc_txt.size()
        # H to E
        if len(img_size) > 2 and len(txt_size) > 2:
            hypblc_img = hypblc_img.contiguous().view(-1, img_size[-1])
            hypblc_txt = hypblc_txt.contiguous().view(-1, txt_size[-1])
            tangent_img = self.manifold.logmap0(hypblc_img, curvature)
            tangent_txt = self.manifold.logmap0(hypblc_txt, curvature)
            tangent_img = tangent_img.view(img_size[0], img_size[1], img_size[2])
            tangent_txt = tangent_txt.view(txt_size[0], txt_size[1], txt_size[2])
        else:
            tangent_img = self.manifold.logmap0(hypblc_img, curvature)
            tangent_txt = self.manifold.logmap0(hypblc_txt, curvature)
        # co_att
        it_coatt = self.kq_coatt(tangent_img, tangent_txt, tangent_txt)  # 映射到欧式空间做交叉注意力，transformer编码器
        ti_coatt = self.qk_coatt(tangent_txt, tangent_img, tangent_img)
        # E to H
        if len(img_size) > 2 and len(txt_size) > 2:
            it_coatt = it_coatt.contiguous().view(-1, img_size[-1])
            ti_coatt = ti_coatt.contiguous().view(-1, txt_size[-1]) 
            hypblc_it_coatt = self.manifold.proj(self.manifold.expmap0(it_coatt, c=curvature), c=curvature)
            hypblc_ti_coatt = self.manifold.proj(self.manifold.expmap0(ti_coatt, c=curvature), c=curvature)
            hypblc_it_coatt = hypblc_it_coatt.view(img_size[0], img_size[1], img_size[2])
            hypblc_ti_coatt = hypblc_ti_coatt.view(txt_size[0], txt_size[1], txt_size[2])
        else:
            hypblc_it_coatt = self.manifold.proj(self.manifold.expmap0(it_coatt, c=curvature), c=curvature)
            hypblc_ti_coatt = self.manifold.proj(self.manifold.expmap0(ti_coatt, c=curvature), c=curvature)

        return hypblc_it_coatt, hypblc_ti_coatt

class HyperbolicSelfAttention(nn.Module):
    def __init__(self, manifold, curvature, n_hidden):
        super(HyperbolicSelfAttention, self).__init__()
        self.manifold = manifold
        self.curvature = curvature
        self.n_hidden = n_hidden
        self.Linear = nn.Linear(self.n_hidden, self.n_hidden)
        self.LayerNorm = nn.LayerNorm(self.n_hidden)
        self.attn = TransformerEncoder(
            embed_dim=self.n_hidden,
            num_heads=num_heads,                # 4
            layers=1,                  # 2
            attn_dropout=0,       # 0
            relu_dropout=0,         # 0
            res_dropout=0,           # 0
            embed_dropout=0,         # 0
            attn_mask=True,
            fc_hid_coeff=4,
        )
    def forward(self, hypblc_it, hypblc_ti):
        curvature = self.curvature.to(hypblc_it.device)
        no_cat = False
        if hypblc_it.shape == hypblc_ti.shape:
            if torch.equal(hypblc_it, hypblc_ti):
                no_cat = True

        it_size = hypblc_it.size()
        ti_size = hypblc_ti.size()
        # H to E
        if len(it_size) > 2 and len(ti_size) > 2:
            hypblc_it = hypblc_it.contiguous().view(-1, it_size[-1])
            hypblc_ti = hypblc_ti.contiguous().view(-1, ti_size[-1])
            tangent_it = self.manifold.logmap0(hypblc_it, curvature)
            tangent_ti = self.manifold.logmap0(hypblc_ti, curvature)
            tangent_it = tangent_it.view(it_size[0], it_size[1], it_size[2])  # L*b*256
            tangent_ti = tangent_ti.view(ti_size[0], ti_size[1], ti_size[2])  # 197*b*256
        else:
            tangent_it = self.manifold.logmap0(hypblc_it, curvature)
            tangent_ti = self.manifold.logmap0(hypblc_ti, curvature)

        # 转换为 b * L * 256 再拼接
        tangent_it_batch_first = tangent_it.permute(1, 0, 2)  # b * L1 * 256
        tangent_ti_batch_first = tangent_ti.permute(1, 0, 2)  # b * L2 * 256

        # 拼接为 b * (L1+L2) * 256
        if no_cat:
            tangent_confuse = tangent_it_batch_first
        else:
            tangent_confuse = torch.cat([tangent_it_batch_first, tangent_ti_batch_first], dim=1)
        tangent_confuse = tangent_confuse.permute(1, 0, 2)  # (L1+L2) * b * 256
        # co_att
        attn_confuse = self.attn(tangent_confuse,tangent_confuse,tangent_confuse)
        attn_confuse = attn_confuse + tangent_confuse
        attn_confuse = self.Linear(attn_confuse)
        attn_confuse = self.LayerNorm(attn_confuse)

        confuse_size = tangent_confuse.size()
        # E to H
        if len(attn_confuse) > 2:
            attn_confuse = attn_confuse.contiguous().view(-1, confuse_size[-1])
            hypblc_fuse_satt = self.manifold.proj(self.manifold.expmap0(attn_confuse, c=curvature), c=curvature)
            hypblc_fuse_satt = hypblc_fuse_satt.view(confuse_size[0], confuse_size[1], confuse_size[2])
        else:
            hypblc_fuse_satt = self.manifold.proj(self.manifold.expmap0(attn_confuse, c=curvature), c=curvature)

        return hypblc_fuse_satt


class HyperbolicActivate(nn.Module):
    def __init__(self, manifold, c_in, c_out):
        super(HyperbolicActivate, self).__init__()
        self.manifold = manifold
        self.c_in = c_in
        self.c_out = c_out
    def forward(self, x):
        c_in = self.c_in.to(x.device)
        c_out = self.c_out.to(x.device)
        x_size = x.size()
        if len(x_size) > 2:
            x = x.contiguous().view(-1, x_size[-1])
            tangent_x = self.manifold.logmap0(x, c=c_in)
            tangent_x = tangent_x.view(x_size[0], x_size[1], x_size[2])
            activated_x = F.silu(tangent_x)
            activated_x = activated_x.contiguous().view(-1, x_size[-1])
            hypblc_activated_x = self.manifold.proj_tan0(activated_x, c=c_out)
            hypblc_activated_x = self.manifold.proj(self.manifold.expmap0(hypblc_activated_x, c=c_out), c=c_out)
            return hypblc_activated_x.view(x_size[0], x_size[1], x_size[2])
        else:
            xt = F.silu(self.manifold.logmap0(x, c=c_in))
            xt = self.manifold.proj_tan0(xt, c=c_out)
            return self.manifold.proj(self.manifold.expmap0(xt, c=c_out), c=c_out)


class HyperbolicAttentionNetwork(nn.Module):
    def __init__(self, manifold, c_in, c_out, n_hidden=256):
        super(HyperbolicAttentionNetwork, self).__init__()
        self.manifold = manifold
        self.n_hidden = n_hidden
        self.hyp_co_att = HyperbolicCoAttention(manifold, c_in, self.n_hidden)
        self.hyp_self_att = HyperbolicSelfAttention(manifold, c_in, self.n_hidden)

        self.hyp_activate = HyperbolicActivate(manifold, c_in, c_out)
    def forward(self, input):
        if isinstance(input, tuple):
            text, img = input
            hypblc_it_coatt, hypblc_ti_coatt = self.hyp_co_att.forward(img, text)  # 现在返回的就是双曲空间向量
            hypblc_fuse_satt = self.hyp_self_att.forward(hypblc_it_coatt, hypblc_ti_coatt)
            hypblc_fuse_act = self.hyp_activate.forward(hypblc_fuse_satt)
        else:
            hypblc_fuse_satt = self.hyp_self_att.forward(input, input)
            hypblc_fuse_act = self.hyp_activate.forward(hypblc_fuse_satt)

        return hypblc_fuse_act
    
import math
class HyperExpert(nn.Module):
    def __init__(self, uni_dim, depth, down_dim=256, logit_scale_init=math.log(1/0.07)):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor([logit_scale_init]))
        self.uni_dim = uni_dim
        self.depth = depth

        self.curvatures = nn.ParameterList([
            nn.Parameter(torch.Tensor([1.0])) for _ in range(3)
        ])
        self.manifold = PoincareBall()
        self.down_dim = down_dim
        self.down_txt = nn.Linear(self.uni_dim, self.down_dim)
        self.down_img = nn.Linear(self.uni_dim, self.down_dim)

        att_layers = []
        for i in range(self.depth):
            c_in, c_out = self.curvatures[i],self.curvatures[i+1]
            att_layers.append(HyperbolicAttentionNetwork(self.manifold, c_in, c_out))
        self.layers = nn.Sequential(*att_layers)

    def hyperbolic_emb(self, Euclidean_feat):

        # x_tan = self.manifold.proj_tan0(Euclidean_feat, self.curvatures[0])
        # x_hyp = self.manifold.expmap0(x_tan, c=self.curvatures[0])
        # x_hyp = self.manifold.proj(x_hyp, c=self.curvatures[0])
        curvatures_0 = self.curvatures[0].to(Euclidean_feat.device)
        x_tan = self.manifold.proj_tan0(Euclidean_feat, curvatures_0)  # 传入欧式空间的特征和曲率
        x_hyp = self.manifold.expmap0(x_tan, c=curvatures_0)
        x_hyp = self.manifold.proj(x_hyp, c=curvatures_0)
        return x_hyp

    def compute_poincare_contrastive_loss(self, text_hyper, img_hyper, c):
        from hyperbolic_utils.math_utils import artanh
        """
        基于 desai23a.pdf 第 3.1 节，计算庞加莱球对比损失：
        1. 对长度维度（text_hyper第0维L、img_hyper第0维197）取均值，降维为 B*256
        2. 计算庞加莱双曲距离，用负距离作为相似度 logit
        3. 交叉熵损失区分正负样本（同批次 img-text 为正）
        """
        # 1. 特征降维：长度维度取均值（论文第 5-17 段多尺度特征融合）
        # text_hyper: L*B*256 → B*256（对第0维L取均值）
        text_feats = text_hyper.mean(dim=0)
        # img_hyper: 197*B*256 → B*256（对第0维197取均值）
        img_feats = img_hyper.mean(dim=0)
        B = text_feats.shape[0]  # 批次大小

        # 2. 准备全批次特征（负样本来源：批次内所有其他样本，论文第 5-62 段）
        # 单GPU场景：全批次=当前批次；多GPU场景需用 torch.distributed.all_gather 收集跨设备特征
        all_text_feats = text_feats
        all_img_feats = img_feats
        total_B = all_text_feats.shape[0]

        # 3. 计算庞加莱双曲距离（论文附录 A 公式，第 5-278 至 5-283 段）
        sqrt_c = torch.sqrt(c)
        min_norm = self.manifold.min_norm  # 避免数值错误（如 1e-15）

        # 3.1 图像→文本的距离：img_feats 到所有 all_text_feats 的双曲距离
        img_expand = img_feats.unsqueeze(1)  # B*1*256
        text_expand = all_text_feats.unsqueeze(0)  # 1*total_B*256
        # 庞加莱减法：mobius_add(-img, text, c)（论文附录 A 双曲运算）
        mobius_diff_img_text = self.manifold.mobius_add(-img_expand, text_expand, c=c, dim=-1)
        # 双曲距离公式：d = (2/sqrt(c)) * artanh(sqrt(c) * ||diff||)
        diff_norm_img = mobius_diff_img_text.norm(dim=-1, p=2).clamp_min(min_norm)
        hyper_dist_img_text = (2 / sqrt_c) * artanh(sqrt_c * diff_norm_img)
        image_logits = -hyper_dist_img_text  # 负距离=相似度（论文第 5-63 段）

        # 3.2 文本→图像的距离：text_feats 到所有 all_img_feats 的双曲距离
        text_expand = text_feats.unsqueeze(1)  # B*1*256
        img_expand = all_img_feats.unsqueeze(0)  # 1*total_B*256
        mobius_diff_text_img = self.manifold.mobius_add(-text_expand, img_expand, c=c, dim=-1)
        diff_norm_text = mobius_diff_text_img.norm(dim=-1, p=2).clamp_min(min_norm)
        hyper_dist_text_img = (2 / sqrt_c) * artanh(sqrt_c * diff_norm_text)
        text_logits = -hyper_dist_text_img

        # 4. 交叉熵损失（论文第 3.1 节，第 5-63 段）
        # 正样本索引：多GPU场景需偏移（当前设备样本在全批次中的位置）
        targets = torch.arange(B, device=text_feats.device)
        # targets = targets + B * self.rank

        # 温度系数 clamp：避免 logits 过大（论文第 5-81 段：max=ln(100)≈4.6052）
        logit_scale_clamped = torch.clamp(self.logit_scale.data, max=4.6052)
        _scale = logit_scale_clamped.exp()

        # 计算交叉熵（图像→文本 + 文本→图像，平均后为对比损失）
        loss_img = F.cross_entropy(_scale * image_logits, targets)
        loss_text = F.cross_entropy(_scale * text_logits, targets)
        contrastive_loss = 0.5 * (loss_img + loss_text)

        return contrastive_loss

    def forward(self, text_input, img_input, is_last_epoch=False):

        text_input = torch.where(torch.isnan(text_input), torch.full_like(text_input, 0), text_input)
        img_input = torch.where(torch.isnan(img_input), torch.full_like(img_input, 0), img_input)

        text_input_ = self.down_txt(text_input)  # b*L*256
        img_input_ = self.down_img(img_input)  # b*197*256
        text_hyper = self.hyperbolic_emb(text_input_.view(-1, self.down_dim))
        img_hyper = self.hyperbolic_emb(img_input_.view(-1, self.down_dim))

        # 转化成len*b*256
        text_hyper = text_hyper.view(-1, text_input_.size(1), self.down_dim).permute(1, 0, 2)  # L*b*256
        img_hyper = img_hyper.view(-1, img_input_.size(1), self.down_dim).permute(1, 0, 2)  # 197*b*256

        input = (text_hyper, img_hyper)
        output = self.layers(input)
        output_size = output.size()
        output = output.view(-1, output_size[-1])
        c = self.curvatures[self.depth].to(text_input.device)
        final_out = self.manifold.proj_tan0(self.manifold.logmap0(output, c=c),
                                            c=c)
        
        # 先恢复成 (L, B, 256)
        final_out = final_out.view(output_size[0], output_size[1], output_size[2])
        # 再 permute 成 (B, L, 256)
        final_out = final_out.permute(1, 0, 2).contiguous()

        # ========== 新增：验证阶段缓存范数 加入“双曲距离层级差的t检验”==========
        if not self.training and is_last_epoch:
            # print("当前的曲率：", self.curvatures[0])
            from util.norm_plot import cache_hyperbolic_norms, cache_hyperbolic_distances
            # final_out 是融合后，但我们想看“纯双曲”文本/图像，所以用输入
            cache_hyperbolic_norms(text_hyper, img_hyper,
                                   split="test",
                                   out_dir="cache_norm")
            
            # 计算到原点的双曲距离
            text_norm = text_hyper.mean(dim=0)
            img_norm  = img_hyper.mean(dim=0)
            text_dist = self.manifold.sqdist(text_norm, torch.zeros_like(text_norm), self.curvatures[0]).view(-1)
            img_dist = self.manifold.sqdist(img_norm, torch.zeros_like(img_norm), self.curvatures[0]).view(-1)
            # 缓存距离数据（假设根节点用img_dist，边节点用text_dist，根据实际情况调整）
            cache_hyperbolic_distances(
                root_dist=img_dist.cpu().detach().numpy(),  # 根节点到原点的平均距离
                edge_dist=text_dist.cpu().detach().numpy(),  # 边节点到原点的平均距离
                split="test",
                out_dir="cache_distances"
            )
        # ============================================

        # poincare_contrastive_loss = self.compute_poincare_contrastive_loss(text_hyper, img_hyper, c)
        entailment_loss = compute_entailment_loss(img_hyper, text_hyper, c)
        hyper_loss = entailment_loss
        return final_out, hyper_loss
        



        



