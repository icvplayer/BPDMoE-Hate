import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (BertModel, BertTokenizer, AutoModel, 
                          RobertaModel, FlavaImageProcessor, 
                          FlavaImageModel, FlavaModel)
import clip
from transformers import (
    ChineseCLIPModel,
    CLIPModel,
)

from models import models_mae
import pickle as pickle
from timm.models.vision_transformer import Block
from positional_encodings.torch_encodings import (
    PositionalEncoding1D,
)
from models.adaptive_gatting import AdaptiveGate
import random
import copy
from models.hyperbolic import (
        set_adapter_image_experts,
        set_adapter_text_experts,
        set_adapter_mm_experts,
        )

class FlavaMultimodalWrapper(nn.Module):
    def __init__(self, flava):
        super().__init__()
        self.flava = flava          # FlavaModel

    def forward_ying(self, pixel_values, input_ids, attention_mask):
        """
        pixel_values: (B,3,224,224)  已走 FlavaImageProcessor
        input_ids   : (B,L)          已走 FlavaProcessor(text=...)
        attention_mask: (B,L)
        return      : (B,197,768)    融合后图像 token 部分
        """
        out = self.flava(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            return_dict=True
        )
        # multimodal_embeddings: (B, 197+L, 768)
        # 前 197 位对应图像 token（含 cls）
        return out.multimodal_embeddings

class FlavaViTWrapper(nn.Module):# 只能处理图像
    def __init__(self, flava_vis):
        super().__init__()
        self.flava_vis = flava_vis

    def forward_ying(self, pixel_values):
        # pixel_values 已走 FlavaImageProcessor
        outputs = self.flava_vis(pixel_values)
        return outputs.last_hidden_state      # (B, 197, 768)


class JSD(nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, p, q):
        """
        p, q: [B, K] 已归一化的概率向量（和为1）
        return: [B] 逐样本 JSD
        """
        # 防止 0 做 log
        p = p.clamp_min(self.eps)
        q = q.clamp_min(self.eps)

        m = 0.5 * (p + q)
        kl_pm = (p * (p / m).log()).sum(-1)
        kl_qm = (q * (q / m).log()).sum(-1)
        jsd = 0.5 * (kl_pm + kl_qm)
        return jsd          # [B]


class OneExpert(nn.Module):
    def __init__(self, unified_dim, depth=1, width=2):
        super().__init__()
        self.unified_dim = unified_dim
        self.depth = depth
        self.fusing_expert = []
        self.fusing_expert_width = []
        self.width = width
        self.width_atten = TokenAttention(self.unified_dim)
        self.width_gate = nn.Sequential(
                            nn.Linear(self.unified_dim, self.unified_dim),
                            nn.SiLU(),
                            nn.Linear(self.unified_dim, self.width))
        
        for i in range(self.width):
            fusing_expert = []
            for j in range(self.depth):
                fusing_expert.append(Block(dim=self.unified_dim, num_heads=4))
            fusing_expert = nn.ModuleList(fusing_expert)
            self.fusing_expert_width.append(fusing_expert)
        self.fusing_expert_width = nn.ModuleList(self.fusing_expert_width)

        self.noise_scale = 1e-3

    def forward(self, input, pos_emb):  # input: [B, 3, 768]

        input_1 = input
        fusion_tempfeat_main_task, _ = self.width_atten(input)
        gate_main_task = self.width_gate(fusion_tempfeat_main_task)
        final_feature_main_task = 0
        for i in range(self.width):
            fusing_expert = self.fusing_expert_width[i]
            for j in range(self.depth):
                tmp_fusion_feature = fusing_expert[j](input+pos_emb)
            tmp_fusion_feature = input_1 + tmp_fusion_feature  # 加上一个残差
            tmp_fusion_feature = tmp_fusion_feature[:, 0]  # 取cls token 得到48*768
            final_feature_main_task += tmp_fusion_feature * gate_main_task[:, i].unsqueeze(1)  # 先过一遍自己模态的专家
        
        return final_feature_main_task  # 输出 [B, 768]


# 新增：普通独立专家容器
class PlainExperts(nn.Module):
    def __init__(self, expert_factory, expert_num=4):
        super().__init__()
        self.n = expert_num
        self.experts = nn.ModuleList(
            [expert_factory() for _ in range(expert_num)]
        )

    def forward(self, x, gate, pos_emb):  # gate: [B, 4]
        out = torch.zeros(x.size(0), x.size(-1), device=x.device, dtype=x.dtype)
        for eid, expert in enumerate(self.experts):
            contrib = expert(x, pos_emb)  # [B, 768]
            w = gate[:, eid].unsqueeze(1)  # [B, 1]
            out += contrib * w
        return out

    # 空壳，保持接口统一
    def evolve(self):
        pass

class HyperNet(nn.Module):
    """为 visual / text 各生成一组 router 权重"""
    def __init__(self,H):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(H, H//2), nn.SiLU(),
            nn.Linear(H//2, H)
        )
    def forward(self, z):
        # z: [B,T,H]  ->  [B,T,H]  逐 token 生成
        return self.mlp(z)

class DTR(nn.Module):
    '''
    动态token感知路由
    对文本、图像和混合模态各用独立的HyperNet产生up/down权重
    '''
    def __init__(self, unified_dim, n_experts):
        super().__init__()

        self.h_v = HyperNet(unified_dim)
        self.h_t = HyperNet(unified_dim)
        self.h_m = HyperNet(unified_dim)
        self.topk = 2

        self.gate = nn.Sequential(nn.Linear(3*unified_dim, unified_dim),
                                  nn.SiLU(),
                                  nn.Linear(unified_dim, n_experts))

    def forward(self, input, is_img_or_text):
        hv_out = self.h_v(input)
        ht_out = self.h_t(input)
        hm_out = self.h_m(input)

        # 三选一
        mask = is_img_or_text.unsqueeze(0).unsqueeze(-1)  # [1, T, 1]
        w = (mask == 0) * ht_out + (mask == 1) * hv_out + (mask == 2) * hm_out  # 48*3*768
        if w.dim() == 3:
            w_0 = w[:, 0, :]  # 取cls token 得到48*768
            w_1 = w[:, 1, :]  # 取cls token 得到48*768
            w_2 = w[:, 2, :]  # 取cls token 得到48*768
            w = torch.cat([w_0, w_1, w_2], dim=1)  #

        logits = self.gate(w)        # [B,T,E]
        score = torch.softmax(logits, dim=-1)
        top_val, top_idx = torch.topk(score, k=self.topk, dim=-1)  # 选择top 2个专家
        return top_val, top_idx


class EvoMoELayer(nn.Module):
    def __init__(self, experts, dtr:DTR):
        super().__init__()
        self.exp = experts
        self.dtr = dtr
        self.delta = 1.0
        
    def forward(self, x, is_img_or_text, int_expert_mask, pos_emb):
        device = x.device
        gate_val, gate_idx = self.dtr(x, is_img_or_text)  # gate_idx: 48*2

        out = torch.zeros(x.size(0), x.size(-1), device=device, dtype=x.dtype)
        B, K = gate_idx.shape

        full_gate = torch.zeros(B, self.exp.n, device=device, dtype=gate_val.dtype)
        full_gate.scatter_add_(1,
            gate_idx.view(B, -1),      # [B, 2] -> 保持 2-D，但列数=2
            gate_val.view(B, -1))      # [B, 2] -> 同上

        if int_expert_mask is not None and int_expert_mask.shape == full_gate.shape:
            delta = torch.tensor(self.delta).to(device)
            full_gate = full_gate + delta * int_expert_mask
            full_gate = F.softmax(full_gate, dim=-1)


        # # gate_val: [B,2] 已经是 softmax 后的权重
        # for k in range(K):
        #     eid = gate_idx[:, k]          # [B]
        #     w   = gate_val[:, k]          # [B]
        #     for e in range(self.exp.n):
        #         mask = (eid == e).float()  # [B]
        #         contrib = self.exp.experts[e](x)  # [B,768]
        #         out += contrib * w.unsqueeze(1) * mask.unsqueeze(1)

        out = self.exp(x, full_gate, pos_emb)        # [B,768]

        return out, full_gate
    
class EvoMoE(nn.Module):
    def __init__(self, unified_dim, expert_num=4):
        super().__init__()
        # self.evolver = ExpertEvolution(OneExpert(unified_dim=unified_dim),
        #                                 unified_dim, expert_num)

        self.experts = PlainExperts(
            lambda: OneExpert(unified_dim=unified_dim),
            expert_num
        )
        self.dtr = DTR(unified_dim, expert_num)
        # self.block = EvoMoELayer(self.evolver, self.dtr)
        self.block = EvoMoELayer(self.experts, self.dtr)

        self.mix_trim = nn.Sequential(
            nn.Linear(unified_dim, 64),
            nn.SiLU(),
        )

    def forward(self, x, is_img_or_text, int_expert_mask, pos_emb):
        x, gate_val = self.block(x, is_img_or_text, int_expert_mask, pos_emb)
        x = self.mix_trim(x)  # 对齐维度
        return x, gate_val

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


class InteractionModuleV2(nn.Module):
    def __init__(self, unified_dim, agr_threshold, sem_threshold, dropout_rate=0.2):
        agr_threshold = agr_threshold
        sem_threshold = sem_threshold
        router_z_loss_coef = 0.01  # γ
        interaction_loss_coef = 0.7
        super(InteractionModuleV2, self).__init__()
        self.jsd_module = JSD()  # 用于计算Jesen-Shannon散度
        self.kl = nn.KLDivLoss(reduction="none", log_target=True)  # 普通的KL散度计算
        # 256
        self.unified_dim = 64
        self.modality_attn = TokenAttention(self.unified_dim)
        self.soft_gate = nn.Sequential(  # 输出和专家数量一样
            nn.Linear(self.unified_dim, self.unified_dim),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.unified_dim, 4),
        )

        self.agr_threshold = torch.tensor(agr_threshold, requires_grad=False)
        self.sem_threshold = torch.tensor(sem_threshold, requires_grad=False)

        self.interaction_loss = nn.CrossEntropyLoss()   # 交叉熵损失
        self.interaction_loss_coef = interaction_loss_coef
        self.router_z_loss_coef = router_z_loss_coef  # 0.01

    def cos_similarity(self, text_embeds, image_embeds):
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)  # 向量除以模
        text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)
        clip_scores = (image_embeds * text_embeds).sum(dim=-1)
        return clip_scores

    def compute_router_z_loss(self, gate1_logits, gate2_logits):  # 输入: 前两个专家，后两个专家
        logits = torch.cat([gate1_logits, gate2_logits], dim=1)  # 四个专家的输出连接起来
        max_logits = torch.logsumexp(logits, dim=1)
        router_z_loss = torch.mean(max_logits**2)
        return self.router_z_loss_coef * router_z_loss


    def forward(self, p_t, p_i, e_t, e_i, m_t, m_i):
        # 前四个都取自类别cls，m_i和m_t来自于clip # Compute supervision signal

        if p_t.shape[1] == 1:
            p_t_prob = torch.sigmoid(p_t)               # [B,1]
            p_i_prob = torch.sigmoid(p_i)               # [B,1]
            p_t_dist = torch.cat([1 - p_t_prob, p_t_prob], dim=1)  # [B,2]
            p_mm_dist = torch.cat([1 - p_i_prob, p_i_prob], dim=1)  # [B,2]
        else:
            p_t_dist = F.softmax(p_t, dim=1)
            p_mm_dist = F.softmax(p_i, dim=1)
        js_div = self.jsd_module(p_t_dist, p_mm_dist)  # 计算JSD散度
        # 将 1-D logit -> 2-D 概率分布
        clip_score = F.cosine_similarity(m_t, m_i, dim=-1)  # 计算文本和图像之间的语义相似性

        agr_th = self.agr_threshold
        sem_th = self.sem_threshold

        agr_gate_scores = (js_div < agr_th).type(torch.int64)  # 48个batch是不是小于0.3
        sem_gate_scores = (clip_score > sem_th).type(torch.int64)  # 是不是大于0.3

        stacked_features = torch.stack(
            (e_t, e_i, m_t, m_i),
            dim=1,
        )  # 48*4*64

        gate_inputs, _ = self.modality_attn(stacked_features)  # 48*64
        gate_logits = self.soft_gate(gate_inputs)  # 48*4
        targets = 2 * agr_gate_scores + sem_gate_scores  # 2 * [0, 1] + [0, 1] = [0, 3]  这个地方需要改

        agr_logits = gate_logits[:, :2]  # 前两个专家
        sem_logits = gate_logits[:, 2:]  # 后两个专家
        interaction_loss = self.interaction_loss_coef * (  # 0.7
            self.interaction_loss(gate_logits, targets)  # 计算交叉熵损失
        )  # 将四个专家映射到JSD散度和CLIP语义相似度，从而选择最可能的专家。

        agr_gate = torch.argmax(F.softmax(agr_logits, dim=1), dim=1)
        sem_gate = torch.argmax(F.softmax(sem_logits, dim=1), dim=1)
        dispatch_index = agr_gate * 2 + sem_gate  # # 2 * [0, 1] + [0, 1] = [0, 3]
        router_z_loss = self.router_z_loss_coef * self.compute_router_z_loss(
            agr_logits, sem_logits
        )  # 数值很小，感觉可以不用，乘了两次0.01，用于防止数据爆炸

        expert_mask = F.softmax(gate_logits, dim=1)
        expert_mask = gate_logits
        gate_loss = interaction_loss + router_z_loss
        return expert_mask, gate_loss
    # def forward(self, p_t, p_i, e_t, e_i, m_t, m_i):
    #     # 前四个都取自类别cls，m_i和m_t来自于clip # Compute supervision signal
    #     # 将 1-D logit -> 2-D 概率分布
    #     if p_t.shape[1] == 1:
    #         p_t_prob = torch.sigmoid(p_t)               # [B,1]
    #         p_i_prob = torch.sigmoid(p_i)               # [B,1]
    #         p_t_dist = torch.cat([1 - p_t_prob, p_t_prob], dim=1)  # [B,2]
    #         p_i_dist = torch.cat([1 - p_i_prob, p_i_prob], dim=1)  # [B,2]
    #     else:
    #         p_t_dist = F.softmax(p_t, dim=1)
    #         p_i_dist = F.softmax(p_i, dim=1)
    #     js_div = self.jsd_module(p_t_dist, p_i_dist)  # 计算JSD散度
    #     clip_score = self.cos_similarity(m_t, m_i)  # 计算文本和图像之间的语义相似性

    #     agr_th = self.agr_threshold
    #     sem_th = self.sem_threshold

    #     agr_gate_scores = (js_div < agr_th).type(torch.int64)  # 48个batch是不是小于0.3
    #     sem_gate_scores = (clip_score > sem_th).type(torch.int64)  # 是不是大于0.3

    #     stacked_features = torch.stack(
    #         (e_t, e_i, m_t, m_i),
    #         dim=1,
    #     )  # 48*4*64

    #     gate_inputs, _ = self.modality_attn(stacked_features)  # 48*64
    #     gate_logits = self.soft_gate(gate_inputs)  # 48*4
    #     targets = 2 * agr_gate_scores + sem_gate_scores  # 2 * [0, 1] + [0, 1] = [0, 3]  这个地方需要改

    #     agr_logits = gate_logits[:, :2]  # 前两个专家
    #     sem_logits = gate_logits[:, 2:]  # 后两个专家
    #     interaction_loss = self.interaction_loss_coef * (  # 0.7
    #         self.interaction_loss(gate_logits, targets)  # 计算交叉熵损失
    #     )  # 将四个专家映射到JSD散度和CLIP语义相似度，从而选择最可能的专家。

    #     agr_gate = torch.argmax(F.softmax(agr_logits, dim=1), dim=1)
    #     sem_gate = torch.argmax(F.softmax(sem_logits, dim=1), dim=1)
    #     dispatch_index = agr_gate * 2 + sem_gate  # # 2 * [0, 1] + [0, 1] = [0, 3]
    #     router_z_loss = self.router_z_loss_coef * self.compute_router_z_loss(
    #         agr_logits, sem_logits
    #     )  # 数值很小，感觉可以不用，乘了两次0.01，用于防止数据爆炸

    #     expert_mask = F.softmax(gate_logits, dim=1)
    #     expert_mask = gate_logits
    #     gate_loss = interaction_loss + router_z_loss
    #     return expert_mask, gate_loss


class InteractionModule(nn.Module):
    def __init__(self, unified_dim, agr_threshold, sem_threshold, dropout_rate=0.1):
        agr_threshold = 0.3
        sem_threshold = 0.5
        balance_loss_coef = 0.1  #η
        router_z_loss_coef = 0.01  # γ
        interaction_loss_coef = 0.7
        super(InteractionModule, self).__init__()
        self.jsd_module = JSD()  # 用于计算Jesen-Shannon散度
        self.kl = nn.KLDivLoss(reduction="none", log_target=True)  # 普通的KL散度计算
        # 256
        self.unified_dim = 64
        self.modality_attn = TokenAttention(self.unified_dim)
        self.soft_gate = nn.Sequential(  # 输出和专家数量一样
            nn.Linear(self.unified_dim, self.unified_dim),
            nn.SiLU(),
            # nn.Dropout(dropout_rate),
            nn.Linear(self.unified_dim, 4),
        )

        self.agr_threshold = torch.tensor(agr_threshold, requires_grad=False)
        self.sem_threshold = torch.tensor(sem_threshold, requires_grad=False)
        # self.agr_threshold = nn.Parameter(torch.tensor(agr_threshold, requires_grad=True))
        # self.sem_threshold = nn.Parameter(torch.tensor(sem_threshold, requires_grad=True))

        # self.noisy_gate = False
        # self.noise_scale = 1.5
        # self.log_scale = None
        self.interaction_loss = nn.CrossEntropyLoss()   # 交叉熵损失
        self.interaction_loss_coef = interaction_loss_coef
        self.balance_loss_coef = balance_loss_coef  # 0.1
        self.router_z_loss_coef = router_z_loss_coef  # 0.01

    def clip_similarity(self, text_embeds, image_embeds):
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)  # 向量除以模
        text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)
        clip_scores = (image_embeds * text_embeds).sum(dim=-1)
        return clip_scores

    def compute_router_z_loss(self, gate1_logits, gate2_logits):  # 输入: 前两个专家，后两个专家
        logits = torch.cat([gate1_logits, gate2_logits], dim=1)  # 四个专家的输出连接起来
        max_logits = torch.logsumexp(logits, dim=1)
        router_z_loss = torch.mean(max_logits**2)
        return self.router_z_loss_coef * router_z_loss

    def compute_balance_loss(self, assignments):
        num_experts = 4
        batch_size = assignments.size(0)
        expert_counts = torch.zeros(num_experts)
        for i in range(num_experts):
            expert_counts[i] = (assignments == i).sum()  # 计算索引等于专家i的个数
        distribution = expert_counts / batch_size
        target_distribution = torch.full_like(distribution, fill_value=1 / num_experts)  # 正确的标签就是每一个专家概率相同
        balancing_loss = F.mse_loss(distribution, target_distribution)
        return balancing_loss

    def forward(self, p_t, p_i, e_t, e_i, m_t, m_i):
        # 前四个都取自类别cls，m_i和m_t来自于clip # Compute supervision signal
        # 将 1-D logit -> 2-D 概率分布
        p_t_prob = torch.sigmoid(p_t)               # [B,1]
        p_i_prob = torch.sigmoid(p_i)               # [B,1]
        p_t_dist = torch.cat([1 - p_t_prob, p_t_prob], dim=1)  # [B,2]
        p_i_dist = torch.cat([1 - p_i_prob, p_i_prob], dim=1)  # [B,2]
        js_div = self.jsd_module(p_t_dist, p_i_dist)  # 计算JSD散度

        clip_score = self.clip_similarity(m_t, m_i)  # 计算文本和图像之间的语义相似性
        print(f"JSD: {js_div.mean().item():.6f}, CLIP_SIM: {clip_score.mean().item():.6f}")

        # 前向使用时
        # agr_th = torch.clamp(self.agr_threshold, 0.01, 0.2)
        # sem_th = torch.clamp(self.sem_threshold, 0.15, 0.6)
        agr_th = self.agr_threshold
        sem_th = self.sem_threshold

        agr_gate_scores = (js_div < agr_th).type(torch.int64)  # 48个batch是不是小于0.3
        sem_gate_scores = (clip_score > sem_th).type(torch.int64)  # 是不是大于0.3

        stacked_features = torch.stack(
            (e_t, e_i, m_t, m_i),
            dim=1,
        )  # 48*4*64

        gate_inputs, _ = self.modality_attn(stacked_features)  # 48*64
        gate_logits = self.soft_gate(gate_inputs)  # 48*4
        targets = 2 * agr_gate_scores + sem_gate_scores  # 2 * [0, 1] + [0, 1] = [0, 3]  这个地方需要改

        agr_logits = gate_logits[:, :2]  # 前两个专家
        sem_logits = gate_logits[:, 2:]  # 后两个专家
        interaction_loss = self.interaction_loss_coef * (  # 0.7
            self.interaction_loss(gate_logits, targets)  # 计算交叉熵损失
        )  # 将四个专家映射到JSD散度和CLIP语义相似度，从而选择最可能的专家。

        agr_gate = torch.argmax(F.softmax(agr_logits, dim=1), dim=1)
        sem_gate = torch.argmax(F.softmax(sem_logits, dim=1), dim=1)
        dispatch_index = agr_gate * 2 + sem_gate  # # 2 * [0, 1] + [0, 1] = [0, 3]
        router_z_loss = self.router_z_loss_coef * self.compute_router_z_loss(
            agr_logits, sem_logits
        )  # 数值很小，感觉可以不用，乘了两次0.01，用于防止数据爆炸
        balance_loss = self.balance_loss_coef * self.compute_balance_loss(
            dispatch_index
        )  # 平衡专家分布
        expert_mask = F.softmax(gate_logits, dim=1)
        gate_loss = interaction_loss + router_z_loss + balance_loss
        return expert_mask, gate_loss


class AdaIN(nn.Module):
    def __init__(self):
        super().__init__()

    def mu(self, x):
        """Takes a (n,c,h,w) tensor as input and returns the average across
        it's spatial dimensions as (h,w) tensor [See eq. 5 of paper]"""
        return torch.sum(x, (1)) / (x.shape[1])  # 在第一个维度求平均

    def sigma(self, x):
        """Takes a (n,c,h,w) tensor as input and returns the standard deviation
        across it's spatial dimensions as (h,w) tensor [See eq. 6 of paper] Note
        the permutations are required for broadcasting"""
        return torch.sqrt(
            (
                torch.sum((x.permute([1, 0]) - self.mu(x)).permute([1, 0]) ** 2, (1))
                + 0.000000023
            )
            / (x.shape[1])
        )

    def forward(self, x, mu, sigma):
        """Takes a content embeding x and a style embeding y and changes
        transforms the mean and standard deviation of the content embedding to
        that of the style. [See eq. 8 of paper] Note the permutations are
        required for broadcasting"""
        # print(mu.shape) # 12
        x_mean = self.mu(x)  # 求均值
        x_std = self.sigma(x)  # 计算标准差
        x_reduce_mean = x.permute([1, 0]) - x_mean
        x_norm = x_reduce_mean / x_std  # 归一化
        # print(x_mean.shape) # 768, 12
        return (sigma.squeeze(1) * (x_norm + mu.squeeze(1))).permute([1, 0])  # 实现风格迁移


class SimpleGate(nn.Module):
    def __init__(self, dim=1):
        super(SimpleGate, self).__init__()
        self.dim = dim

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=self.dim)
        return x1 * x2


class TokenAttention(torch.nn.Module):
    """
    Compute attention layer
    """

    def __init__(self, input_shape, dropout_rate=0.2):
        super(TokenAttention, self).__init__()
        # self.dropout = nn.Dropout(dropout_rate)
        self.attention_layer = nn.Sequential(
            torch.nn.Linear(input_shape, input_shape//3),
            nn.SiLU(),
            nn.LayerNorm(input_shape//3),
            torch.nn.Linear(input_shape//3, 1),
        )

    def forward(self, inputs):
        scores = self.attention_layer(inputs).view(-1, inputs.size(1))
        scores = scores.unsqueeze(1)
        outputs = torch.matmul(scores, inputs).squeeze(1)
        return outputs, scores


class SelfAttenGate(nn.Module):
    def __init__(self, unified_dim=768, num_expert=2, num_heads=4, dropout_rate=0.2):
        super().__init__()
        # 注意：batch_first=True，因为我们后面会把 seq_len=1 放在第 1 维
        self.mha = nn.MultiheadAttention(embed_dim=unified_dim,
                                         num_heads=num_heads,
                                         batch_first=True)
        self.norm  = nn.LayerNorm(unified_dim)   # 新增
        self.silu    = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.out_prj = nn.Linear(unified_dim, num_expert)

    def forward(self, x):
        # x: (48, 768)
        x = x.unsqueeze(1)                 # (48, 1, 768)
        attn_out, _ = self.mha(x, x, x)    # (48, 1, 768)
        x = attn_out.squeeze(1)            # (48, 768)
        x = self.norm(x)
        x = self.silu(x)
        x = self.dropout(x)
        gate = self.out_prj(x)             # (48, num_expert)
        # gate = F.softmax(gate, dim=-1)
        return gate


class Vimoe_V2(nn.Module):
    def __init__(
        self,
        batch_size=64,
        dataset="weibo",
        text_token_len=197,
        image_token_len=197,
        is_use_bce=False,
        thresh=0.5,
        agr_threshold=0.3,
        sem_threshold=0.5,
        warmup_epochs=0,
        dropout_rate=0.0,
        text_model_path="../models/roberta-base",
        clip_path="../models/clip-vit-base-patch32",
        img_encoding_path = "./checkpoint/mae_pretrain_vit_base.pth"
    ):
        self.projection_only = False
        self.thresh = thresh
        self.batch_size = batch_size
        self.text_token_len, self.image_token_len = text_token_len, image_token_len
        model_size = "base"
        self.model_size = model_size
        self.dataset = dataset
        self.LOW_BATCH_SIZE_AND_LR = ["Twitter", "politi"]
        print("we are using adaIN")

        self.unified_dim, self.text_dim = 768, 768
        self.clip_out_dim = 512
        self.is_use_bce = is_use_bce
        out_dim = 1 if self.is_use_bce else 2
        self.num_expert = 1  # 2
        self.num_single_expert = 2
        self.depth = 1  # 2
        super(Vimoe_V2, self).__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.text_model_path = text_model_path
        self.clip_path = clip_path
        self.img_encoding_path = img_encoding_path

        # ================ Initialize models ================

        if "mae_pretrain_vit" in img_encoding_path:
            # IMAGE SEMANTIC: MAE
            self.image_model = models_mae.__dict__[
                "mae_vit_{}_patch16".format(self.model_size)
            ](norm_pix_loss=False)  # 调用对应的函数，初始化模型参数
            checkpoint = torch.load(
                img_encoding_path, map_location="cpu"
            )  # 加载预训练好的vit模型
            self.image_model.load_state_dict(checkpoint["model"], strict=False)  # 加载预训练权重
        elif "flava" in img_encoding_path:
            # self.image_model = FlavaViTWrapper(
            #     FlavaImageModel.from_pretrained(img_encoding_path)
            # )
            self.image_model = FlavaMultimodalWrapper(
                FlavaModel.from_pretrained(img_encoding_path)
            )

        english_lists = ["fhm_intent", "Twitter"]
        self.warmup_epochs = warmup_epochs
        model_name = (
            "bert-base-chinese"
            if self.dataset not in english_lists
            else self.text_model_path
        )
        print("BERT: using {}".format(model_name))
        if "roberta" in model_name:
            self.text_model = RobertaModel.from_pretrained(model_name)
        elif "bert" in model_name:
            self.text_model = BertModel.from_pretrained(model_name)
        else:
            raise ValueError("model_name must contain 'roberta' or 'bert'")

        # CLIP MODEL
        self.clip = (
            ChineseCLIPModel.from_pretrained("OFA-Sys/chinese-clip-vit-base-patch16")
            if self.dataset not in english_lists
            else CLIPModel.from_pretrained(self.clip_path)
        )

        self.text_attention = TokenAttention(self.unified_dim)  # 注意力特征维度聚合,输出维度是1
        self.image_attention = TokenAttention(self.unified_dim)
        self.mm_attention = TokenAttention(self.unified_dim)

        '''
        For ablation purposes
        for param in self.clip.parameters():
            param.requires_grad = False
        for param in self.text_model.parameters():
            param.requires_grad = False
        for param in self.image_model.parameters():
            param.requires_grad = False
        '''
        # Register position IDs as buffers
        self.register_buffer('positional_mm', torch.zeros(self.batch_size, self.image_token_len + self.text_token_len, self.unified_dim))  # 不随梯度更新
        self.register_buffer('positional_image', torch.zeros(self.batch_size, self.image_token_len, self.unified_dim))
        self.register_buffer('positional_text', torch.zeros(self.batch_size, self.text_token_len, self.unified_dim))
        self.register_buffer('positional_modal_representation', torch.zeros(self.batch_size, 3, self.unified_dim))

        clip_embed_dim = 512
        clip_hidden_dim = 128 if self.dataset in english_lists else 256

        # --- hidden size 128 
        self.m_i_projection = nn.Sequential(
            nn.Linear(clip_embed_dim, clip_hidden_dim//2),
            nn.Linear(clip_hidden_dim//2, 64),
            nn.SiLU(),
        )
        self.m_t_projection = nn.Sequential(
            nn.Linear(clip_embed_dim, clip_hidden_dim//2),
            nn.Linear(clip_hidden_dim//2, 64),
            nn.SiLU(),
        )

        # GATE, EXPERTS for features
        image_expert_list, text_expert_list, mm_expert_list = [], [], []
        
        for i in range(self.num_single_expert):  # 2个专家
            image_expert = []  # 图片专家
            text_expert = []  # 文本专家
            mm_expert = []  # 多模态专家
            for j in range(self.depth):  # 深度为1
                text_expert.append(Block(dim=self.unified_dim, num_heads=2))  # vision transformer block
                mm_expert.append(Block(dim=self.unified_dim, num_heads=2))
                image_expert.append(
                    Block(dim=self.unified_dim, num_heads=2)
                )  # note: need to output model[:,0]
            text_expert = nn.ModuleList(text_expert)
            mm_expert = nn.ModuleList(mm_expert)
            image_expert = nn.ModuleList(image_expert)
            text_expert_list.append(text_expert)
            mm_expert_list.append(mm_expert)
            image_expert_list.append(image_expert)
        self.image_experts = nn.ModuleList(image_expert_list)  # 2层专家
        self.text_experts = nn.ModuleList(text_expert_list)
        self.mm_experts = nn.ModuleList(mm_expert_list)

        self.image_gate_mae = nn.Sequential(  # 门控机制就是两个线性层
            nn.Linear(self.unified_dim, self.unified_dim//4),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.LayerNorm(self.unified_dim//4),
            nn.Linear(self.unified_dim//4, self.num_single_expert),
        )
        self.text_gate = nn.Sequential(
            nn.Linear(self.unified_dim, self.unified_dim//4),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.LayerNorm(self.unified_dim//4),
            nn.Linear(self.unified_dim//4, self.num_single_expert),
        )
        self.mm_gate = nn.Sequential(
            nn.Linear(self.unified_dim, self.unified_dim//4),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.LayerNorm(self.unified_dim//4),
            nn.Linear(self.unified_dim//4, self.num_single_expert),
        )

        # self.image_gate_mae = SelfAttenGate(self.unified_dim, self.num_single_expert, 2)
        # self.text_gate = SelfAttenGate(self.unified_dim, self.num_single_expert, 2)
        # self.mm_gate = SelfAttenGate(self.unified_dim, self.num_single_expert, 2)

        ## MAIN TASK GATES
        self.interaction_module = InteractionModuleV2(  # 交互式门控模块
            self.unified_dim, agr_threshold, sem_threshold
        )
        self.final_attention = nn.ModuleList(
            [TokenAttention(self.unified_dim) for i in range(4)]
        )
        self.fusion_SE_network_main_task = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.unified_dim, self.unified_dim//3),
                    nn.SiLU(),
                    nn.Linear(self.unified_dim//3, self.num_expert),
                    # nn.Softmax(dim=-1),
                )
                for i in range(4)
            ]
        )

        ## CLASSIFICATION HEAD
        self.mix_classifier = nn.Sequential(
            nn.Linear(64, out_dim),
        )
        self.mix_trim = nn.Sequential(
            nn.Linear(self.unified_dim, 64),
            nn.SiLU(),
        )
        self.text_trim = nn.Sequential(
            nn.Linear(self.unified_dim, 64),
            nn.SiLU(),
        )
        self.text_alone_classifier = nn.Sequential(
            nn.Linear(64, out_dim),
        )

        self.mm_alone_classifier = nn.Sequential(
            nn.Linear(64, out_dim),
        )
        self.image_trim = nn.Sequential(
            nn.Linear(self.unified_dim, 64),
            nn.SiLU(),
        )
        self.image_alone_classifier = nn.Sequential(
            nn.Linear(64, out_dim),
        )
        self.mm_trim = nn.Sequential(
            nn.Linear(self.unified_dim, 64),
            nn.SiLU(),
        )
        self.img_text_only_input = 1 if self.is_use_bce else 2
        #### mapping MLPs
        self.mapping_IS_MLP_mu = nn.Sequential(
            nn.Linear(self.img_text_only_input, self.unified_dim),
            nn.SiLU(),
            nn.LayerNorm(self.unified_dim),
            nn.Linear(self.unified_dim, 1),
        )
        self.mapping_IS_MLP_sigma = nn.Sequential(
            nn.Linear(self.img_text_only_input, self.unified_dim),
            nn.SiLU(),
            nn.LayerNorm(self.unified_dim),
            nn.Linear(self.unified_dim, 1),
        )
        self.mapping_T_MLP_mu = nn.Sequential(
            nn.Linear(self.img_text_only_input, self.unified_dim),
            nn.SiLU(),
            nn.LayerNorm(self.unified_dim),
            nn.Linear(self.unified_dim, 1),
        )
        self.mapping_T_MLP_sigma = nn.Sequential(
            nn.Linear(self.img_text_only_input, self.unified_dim),
            nn.SiLU(),
            nn.LayerNorm(self.unified_dim),
            nn.Linear(self.unified_dim, 1),
        )
        self.adaIN = AdaIN()

        self.linear_to_unified_dim_hate = nn.Sequential(
            nn.Linear(1024, self.unified_dim),
            nn.SiLU(),
        )
        self.linear_to_unified_dim_non_hate = nn.Sequential(
            nn.Linear(1024, self.unified_dim),
            nn.SiLU(),
        )

        self.evomoe = EvoMoE(self.unified_dim)
        self.adaptive_gate_clip = AdaptiveGate(self.clip_out_dim, out_dim)
        self.adaptive_gate = AdaptiveGate(self.unified_dim, out_dim)

        self.all_feature_to_exp = nn.Sequential(
            nn.Linear(64*3, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
            nn.Softmax(dim=-1),
        )

        def _expert(ith):
            fusing_expert_ls = []
            for i in range(self.num_expert):
                fusing_expert = []
                for j in range(self.depth):
                    fusing_expert.append(nn.Sequential(
                        nn.LayerNorm(self.unified_dim),
                        nn.Linear(self.unified_dim, self.unified_dim//2),
                        nn.SiLU(),
                        nn.Dropout(0.1),
                        nn.Linear(self.unified_dim//2, self.unified_dim),
                    ))
                fusing_expert = nn.ModuleList(fusing_expert)
                fusing_expert_ls.append(fusing_expert)
            return nn.ModuleList(fusing_expert_ls)

        self.final_fusing_experts = nn.ModuleList([_expert(i) for i in range(4)])  # 最后的四个模态融合专家，两层transformer block

        # ===== 把随机 Block 换成带预训练权重的 Block =====
        # self._replace_block_by_pretrained()
        # ===============================================

        # ↓↓↓ 新增：注入 hyperbolic adapter ↓↓↓
        set_adapter_image_experts(self.image_experts, dim=32, hidden_size=768, curvature=0.05)
        set_adapter_text_experts(self.text_experts, dim=32, hidden_size=768, curvature=0.05)
        set_adapter_mm_experts(self.mm_experts, dim=32, hidden_size=768, curvature=0.05)


    def _replace_block_by_pretrained(self):
        """把 BertLayer 的权重拷到 timm Block，保证类型仍是 Block，方便 hyperbolic 注入"""
        src_blocks = self.text_model.encoder.layer
        assert len(src_blocks) >= self.depth, \
            f"pretrained model only has {len(src_blocks)} blocks, but depth={self.depth}"

        for expert_list in [self.image_experts, self.text_experts]:
            for expert in expert_list:
                for j in range(self.depth):
                    # 新建一个 Block，再把 BertLayer 的权重拷进来
                    new_block = Block(dim=self.unified_dim, num_heads=4)
                    # 把 BertLayer 的 self-attention 权重拷到 Block.attn
                    new_block.attn.qkv.weight.data = src_blocks[j].attention.self.query.weight.data.clone()
                    new_block.attn.proj.weight.data = src_blocks[j].attention.output.dense.weight.data.clone()
                    # 把 BertLayer 的 FFN 权重拷到 Block.mlp
                    new_block.mlp.fc1.weight.data = src_blocks[j].intermediate.dense.weight.data.clone()
                    new_block.mlp.fc2.weight.data = src_blocks[j].output.dense.weight.data.clone()
                    expert[j] = new_block

    def get_pretrain_features(self, input_ids, attention_mask, token_type_ids, image):
        image_feature = self.image_model.forward_ying(image)
        text_feature = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )[0]

        return image_feature, text_feature

    # def forward(self,
    #     input_ids,
    #     attention_mask,
    #     token_type_ids,
    #     image,
    #     clip_inputs,
    #     flava_processed=None,
    #     image_aug=None,
    #     image_feature=None,
    #     text_feature=None,
    #     return_features=False,
    #     true_labels=None):

    #     device = image.device
    #     batch_size = image.shape[0]
    #     if image_aug is None:
    #         image_aug = image

    #     # 这里要调用门控，选择正向意图或者反向意图
    #     input_ids_hate, input_ids_non_hate = input_ids
    #     attention_mask_hate, attention_mask_non_hate = attention_mask
    #     token_type_ids_hate, token_type_ids_non_hate = token_type_ids
    #     clip_inputs_hate, clip_inputs_non_hate = clip_inputs

    #     # BASE FEATURE AND ATTENTION
    #     # IMAGE MAE:  OUTPUT IS (BATCH, 197, 768)
    #     ## FILTER OUT INVALID MODAL INFORMATION
    #     ## NEWS TYPE: 0 MULTIMODAL 1 IMAGE 2 TEXT
    #     if image_feature is None:
    #         if "flava" in self.img_encoding_path:
    #             image_feature = self.image_model.forward_ying(
    #                 pixel_values=flava_processed["pixel_values"],
    #                 input_ids=flava_processed["input_ids"],
    #                 attention_mask=flava_processed["attention_mask"] 
    #                 )
    #         else:
    #             image_feature = self.image_model.forward_ying(image_aug)  # 48*197*768

    #     image_feature = image_feature[:,0]
    #     logit = self.mm_gate(image_feature)

    #     if return_features:
    #         return (
    #             logit,
    #             0,
    #             0,
    #             (
    #                 0,
    #                 0,
    #                 0,
    #             ),
    #             0
    #         )

    #     return (logit, 0, 0, 0, 0, 0)


    

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids,
        image,
        clip_inputs,
        flava_processed=None,
        image_aug=None,
        image_feature=None,
        text_feature=None,
        return_features=False,
        true_labels=None
    ):
        device = image.device
        batch_size = image.shape[0]
        if image_aug is None:
            image_aug = image

        # 这里要调用门控，选择正向意图或者反向意图
        input_ids_hate, input_ids_non_hate = input_ids
        attention_mask_hate, attention_mask_non_hate = attention_mask
        token_type_ids_hate, token_type_ids_non_hate = token_type_ids
        clip_inputs_hate, clip_inputs_non_hate = clip_inputs

        # BASE FEATURE AND ATTENTION
        # IMAGE MAE:  OUTPUT IS (BATCH, 197, 768)
        ## FILTER OUT INVALID MODAL INFORMATION
        ## NEWS TYPE: 0 MULTIMODAL 1 IMAGE 2 TEXT



        # TEXT:  INPUT IS (BATCH, WORDLEN, 768)
        ## NEWS TYPE: 0 MULTIMODAL 1 IMAGE 2 TEXT
        text_pred_label = torch.zeros(batch_size, 2).to(device)
        if text_feature is None:
            # 组装 RoBERTa/BERT 通用的关键字参数
            text_kwargs_hate = {
                "input_ids": input_ids_hate,
                "attention_mask": attention_mask_hate,
            }
            if token_type_ids_hate is not None:
                text_kwargs_hate["token_type_ids"] = token_type_ids_hate
            text_feature_hate = self.text_model(**text_kwargs_hate)[0]  # 48*197*768

            text_kwargs_non_hate = {
                "input_ids": input_ids_non_hate,
                "attention_mask": attention_mask_non_hate,
            }
            if token_type_ids_non_hate is not None:
                text_kwargs_non_hate["token_type_ids"] = token_type_ids_non_hate
            text_feature_non_hate = self.text_model(**text_kwargs_non_hate)[0]

            if text_feature_hate.shape[2] == 1024:
                text_feature_hate = self.linear_to_unified_dim_hate(text_feature_hate)
                text_feature_non_hate = self.linear_to_unified_dim_non_hate(text_feature_non_hate)

            adaptive_gate = self.adaptive_gate
            text_feature, text_pred_logits = adaptive_gate(text_feature_hate, text_feature_non_hate, image_feature)

            # text_pred_label,text_pred_logits = adaptive_gate(text_feature_hate, text_feature_non_hate, image_feature)
            # choose_hate = (text_pred_label[:, 1] > text_pred_label[:, 0]).float()  # 1 选 hate，0 选 non-hate
            # text_feature = (
            #     choose_hate.unsqueeze(1).unsqueeze(2) * text_feature_hate +
            #     (1 - choose_hate.unsqueeze(1).unsqueeze(2)) * text_feature_non_hate
            # )  # 形状保持 [B, T, 768]

        ## POSITIONAL ENCODINGS FOR (multimodal, text, image and modal-level)
        ## modal-level: (IMAGE TEXT MM IRRELEVANT AND VGG)
        image_token_len = image_feature.shape[1]
        text_token_len = text_feature.shape[1]
        p_1d_mm = PositionalEncoding1D(self.unified_dim).to(device)
        x_mm = torch.rand(
            batch_size, image_token_len + text_token_len, self.unified_dim, device=device
        )
        self.positional_mm = p_1d_mm(x_mm)
        p_1d_image = PositionalEncoding1D(self.unified_dim).to(device)
        x_image = torch.rand(batch_size, image_token_len, self.unified_dim,device=device)
        self.positional_image = p_1d_image(x_image)
        p_1d_text = PositionalEncoding1D(self.unified_dim).to(device)
        x_text = torch.rand(batch_size, text_token_len, self.unified_dim,device=device)
        self.positional_text = p_1d_text(x_text)
        p_1d = PositionalEncoding1D(self.unified_dim).to(device)
        x = torch.rand(batch_size, 3, self.unified_dim,device=device)
        self.positional_modal_representation = p_1d(x)

        # =================对clip特征的操作===================================
        m_i = self.clip.get_image_features(clip_inputs_hate["pixel_values"])

        m_t_hate = self.clip.get_text_features(
            input_ids=clip_inputs_hate["input_ids"],
            attention_mask=clip_inputs_hate["attention_mask"],
        )
        m_t_non_hate = self.clip.get_text_features(
            input_ids=clip_inputs_non_hate["input_ids"],
            attention_mask=clip_inputs_non_hate["attention_mask"],
        )
        adaptive_gate_clip = self.adaptive_gate_clip
        m_t, img_pred_logits = adaptive_gate_clip(m_t_hate, m_t_non_hate, m_i)
        hate_select_logits = 0.5*(text_pred_logits + img_pred_logits)

        # =====================================================================
        # # 先把 m_t、m_i 映到庞加莱球，再算双曲余弦相似度
        # # 取一个现成的双曲适配器实例即可拿到 expmap0 等工具函数
        # try:
        #     # 优先用 text expert 里第一个 Block 的 adapter
        #     hyp_tool = self.text_experts[-1][0].hyperbolic_attn.adapter_q
        # except AttributeError:
        #     # 如果 text expert 没注入，就用 image expert 的
        #     hyp_tool = self.image_experts[-1][0].hyperbolic_attn.adapter_q
        # sqrt_c = hyp_tool.curvature ** 0.5
        # scale = 0.15 / sqrt_c          # 经验缩放，防止撞边界
        # m_t_ball = hyp_tool.expmap0(m_t * scale)   # [B, 512] -> 庞加莱球
        # m_i_ball = hyp_tool.expmap0(m_i * scale)

        # # 直接用余弦相似度替代双曲内积
        # hyp_cos_sim = torch.sigmoid(
        #     F.cosine_similarity(m_t_ball, m_i_ball, dim=-1)  # [B]
        # )

        # print("hyp_cos_sim: {:.3f}".format(hyp_cos_sim.mean().item()))
        # =====================================================================

        # =====================================================================

        # print("text_feature size {}".format(text_feature.shape)) # 64,170,768
        # print("image_feature size {}".format(image_feature.shape)) # 64,197,1024
        # IMAGE ATTENTION: OUTPUT IS (BATCH, 768)
        text_atn_feature, _ = self.text_attention(text_feature)  # 48*197*768 -> 48*768
        image_atn_feature, _ = self.image_attention(image_feature)
        mm_atn_feature, _ = self.mm_attention(
            torch.cat((image_feature, text_feature), dim=1)  # 48*768
        )
        gate_image_feature = self.image_gate_mae(image_atn_feature)  # 门控 24*2,对应两个专家
        gate_text_feature = self.text_gate(text_atn_feature)  # 64 320
        gate_mm_feature = self.mm_gate(mm_atn_feature)

        # IMAGE EXPERTS
        shared_image_feature = 0
        for i in range(self.num_single_expert):
            image_expert = self.image_experts[i]  # 取到每一层专家
            tmp_image_feature = image_feature  # 48*197*768
            for j in range(self.depth):  # 一层深度
                tmp_image_feature = image_expert[j](
                    tmp_image_feature + self.positional_image
                )  # 48*197*768
            tmp_image_feature = tmp_image_feature + image_feature
            shared_image_feature += tmp_image_feature * gate_image_feature[
                :, i
            ].unsqueeze(1).unsqueeze(1)
        shared_image_feature = shared_image_feature[:, 0]  # 取cls特征

        ## TEXT
        shared_text_feature = 0
        for i in range(self.num_single_expert):
            text_expert = self.text_experts[i]
            tmp_text_feature = text_feature
            for j in range(self.depth):
                tmp_text_feature = text_expert[j](
                    tmp_text_feature + self.positional_text
                )  # text_feature: 64, 170, 768
            tmp_text_feature = tmp_text_feature + text_feature
            shared_text_feature += tmp_text_feature * gate_text_feature[:, i].unsqueeze(
                1
            ).unsqueeze(1)
        shared_text_feature = shared_text_feature[:, 0]  # 取cls特征

        # CONCAT TEXT-IMG
        mm_feature = torch.cat((image_feature, text_feature), dim=1)
        shared_mm_feature = 0
        for i in range(self.num_single_expert):
            mm_expert = self.mm_experts[i]
            tmp_mm_feature = mm_feature
            for j in range(self.depth):
                tmp_mm_feature = mm_expert[j](tmp_mm_feature + self.positional_mm)
            tmp_mm_feature = tmp_mm_feature + mm_feature
            shared_mm_feature += tmp_mm_feature * gate_mm_feature[:, i].unsqueeze(
                1
            ).unsqueeze(1)
        shared_mm_feature = shared_mm_feature[:, 0]  # 取cls特征

        shared_image_feature_lite = self.image_trim(shared_image_feature)  # 线性层，24*64
        shared_text_feature_lite = self.text_trim(shared_text_feature)  # 线性层，24*64
        shared_mm_feature_lite = self.mm_trim(shared_mm_feature)

        image_only_output = self.image_alone_classifier(shared_image_feature_lite)  # 线性层 24*1
        text_only_output = self.text_alone_classifier(shared_text_feature_lite)
        mm_alone_output = self.mm_alone_classifier(shared_mm_feature_lite)

        # =============================新增代码：动态token门控==================================

        # projected_mt = self.m_t_projection(m_t)  # 输入是clip特征，48*512，输出48*64
        # projected_mi = self.m_i_projection(m_i)
        # int_expert_mask, interaction_loss = self.interaction_module(  # 交互式门控模块，用于计算损失
        #     text_only_output,  # 24*1
        #     image_only_output,  # 24*1
        #     shared_image_feature_lite,  # 24*64
        #     shared_text_feature_lite,  # 24*64
        #     projected_mt,  # 24*64
        #     projected_mi,  # 24*64
        # )  # expert_mask就是经过softmax的输出，是一种软分类。

        # total_feature_lite = torch.stack(
        #             [shared_text_feature, shared_image_feature, shared_mm_feature],
        #             dim=1)   # [B, 3, 768]

        # # 2. 构造 mask：0=文本, 1=图像, 2=混合
        # is_modality = torch.tensor([0, 1, 2], device=x.device)   # [3]
        # total_feature, gate_val = self.evomoe(total_feature_lite, is_modality, 
        #                                       int_expert_mask, self.positional_modal_representation)
        # total_feature = total_feature + shared_mm_feature_lite
        # final_output = self.mix_classifier(total_feature)
        # balance_loss = load_balance_loss(gate_val, alpha=1e-3)  # 这里应该改成负载均衡损失
        # all_loss = balance_loss + interaction_loss
        # expert_mask = gate_val
        # final_feature_main_task_lite = total_feature
        # ====================================================================================
        expert_mask = None
        interaction_loss = 0.0
        projected_mt = self.m_t_projection(m_t)  # 输入是clip特征，48*512，输出48*64
        projected_mi = self.m_i_projection(m_i)
        expert_mask, interaction_loss = self.interaction_module(  # 交互式门控模块，用于计算损失
            text_only_output,  # 24*1
            mm_alone_output,  # 24*1
            shared_image_feature_lite,  # 24*64
            shared_text_feature_lite,  # 24*64
            projected_mt,  # 24*64
            projected_mi,  # 24*64
        )  # expert_mask就是经过softmax的输出，是一种软分类。
        # 重点看看expert_mask干什么去了
        # ## WEIGHTED MULTIMODAL FEATURES
        # is_mu = self.mapping_IS_MLP_mu(  # 线性层，输出维度为1
        #     torch.sigmoid(image_only_output).clone().detach()
        # )
        # is_sigma = self.mapping_IS_MLP_sigma(
        #     torch.sigmoid(image_only_output).clone().detach()
        # )

        # t_mu = self.mapping_T_MLP_mu(torch.sigmoid(text_only_output).clone().detach())
        # t_sigma = self.mapping_T_MLP_sigma(
        #     torch.sigmoid(text_only_output).clone().detach()
        # )

        # shared_image_feature = self.adaIN(  # 根据每个模态的贡献自适应调整特征分布
        #     shared_image_feature, is_mu, is_sigma
        # )  # shared_image_feature * (image_atn_score)
        # shared_text_feature = self.adaIN(
        #     shared_text_feature, t_mu, t_sigma
        # )  # shared_text_feature * (text_atn_score)
        # shared_mm_feature = shared_mm_feature  # shared_mm_feature #* (aux_atn_score)
        ## GATES FOR MAIN TASK

        all_feature_lite = torch.cat(
            (shared_image_feature_lite, shared_text_feature_lite, shared_mm_feature_lite),
            dim=1,
        )
        simple_gate_feature = self.all_feature_to_exp(all_feature_lite)
        if expert_mask is None:
            expert_mask = simple_gate_feature
        else:
            expert_mask = expert_mask + simple_gate_feature
            expert_mask = F.softmax(expert_mask, dim=1)

        final_fusion = []
        for k in range(4):
            concat_feature_main_biased = torch.stack(
                (
                    shared_image_feature,  # 取的都是cls特征  48*768
                    shared_text_feature,
                    shared_mm_feature,
                ),
                dim=1,
            )  # 24*3*768
            final_feature_main_task = 0
            mask = expert_mask[:, k].unsqueeze(1)  # 选择当前专家的概率
            fusion_tempfeat_main_task, _ = self.final_attention[k](  # token atten，压缩第一个维度
                concat_feature_main_biased
            )
            gate_main_task = self.fusion_SE_network_main_task[k](
                fusion_tempfeat_main_task
            )  # 门控特征，映射到当前特征专家层的数量

            for i in range(self.num_expert):  # 2层专家block
                fusing_expert = self.final_fusing_experts[k][i]
                tmp_fusion_feature = concat_feature_main_biased
                for j in range(self.depth):
                    tmp_fusion_feature = tmp_fusion_feature + fusing_expert[j](
                        tmp_fusion_feature + self.positional_modal_representation
                    )
                tmp_fusion_feature = tmp_fusion_feature[:, 0]  # 取cls token 得到48*768
                final_feature_main_task += tmp_fusion_feature * gate_main_task[
                    :, i
                ].unsqueeze(1)  # 先过一遍自己模态的专家
            final_feature_main_task_lite = self.mix_trim(final_feature_main_task)  # 线性层  24*64
            final_fusion.append(final_feature_main_task_lite * mask)  # 通过软门控来进行控制选择专家的概率


        stacked_feature = torch.stack(final_fusion, dim=0)  # 4个专家输出的特征
        fused_feature = torch.mean(stacked_feature, dim=0)  # 专家维度取平均
        final_output = self.mix_classifier(fused_feature)  # 分类
        balance_loss = load_balance_loss(expert_mask, alpha=1e-2)  # 这里应该改成负载均衡损失
        all_loss = interaction_loss + balance_loss
        # ===============================================================================================

        if return_features:
            return (
                final_output,
                image_only_output,
                text_only_output,
                (
                    final_feature_main_task_lite,
                    shared_image_feature_lite,
                    shared_text_feature_lite,
                ),
                expert_mask
            )

        return (final_output, image_only_output, text_only_output, all_loss, hate_select_logits)

    def mapping(self, score):
        ## score is within 0-1
        diff_with_thresh = torch.abs(score - self.thresh)
        interval = torch.where(score - self.thresh > 0, 1 - self.thresh, self.thresh)
        return diff_with_thresh / interval


if __name__ == "__main__":
    from thop import profile


    model = Vimoe_V2(dataset="")
    # checkpoint paths
    PATH = "/gossipcop_checkpoint.pkl"
    model.load_state_dict(torch.load(PATH))

