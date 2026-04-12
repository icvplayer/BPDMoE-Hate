import torch
import torch.nn as nn
import torch.nn.functional as F

class TokenAttention(torch.nn.Module):
    """
    Compute attention layer
    """

    def __init__(self, input_shape, dropout_rate=0.1):
        super(TokenAttention, self).__init__()
        # self.dropout = nn.Dropout(dropout_rate)
        self.attention_layer = nn.Sequential(
            nn.Linear(input_shape, input_shape//2),
            nn.SiLU(),
            nn.LayerNorm(input_shape//2),
            nn.Linear(input_shape//2, 1),
        )

    def forward(self, inputs):
        scores = self.attention_layer(inputs).view(-1, inputs.size(1))
        scores = scores.unsqueeze(1)
        outputs = torch.matmul(scores, inputs).squeeze(1)
        return outputs, scores

class AdaptiveGate(nn.Module):
    """
    一个 M3R 层，同时处理 Language / Acoustic / Visual 三个模态。
    """
    def __init__(self, d_model, n_heads=4, out_dim=2):
        super().__init__()
        assert d_model % n_heads == 0

        # 每种模态的 Self-Attention
        self.sa_L = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.sa_A = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        # 交叉注意力：src -> tgt
        # 共 6 个：A→L, V→L, L→A, V→A, L→V, A→V
        self.ca_AL = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ca_VL = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ca_LA = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ca_VA = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        # 门控：每个模态 3 路输入拼接后映射到 d_model
        self.gate_L = nn.Linear(2 * d_model, d_model)
        self.gate_A = nn.Linear(2 * d_model, d_model)

        # FFN + LayerNorm
        self.norm_L = nn.LayerNorm(d_model)
        self.norm_A = nn.LayerNorm(d_model)
        self.norm_V = nn.LayerNorm(d_model)

        self.ffn_L = self._make_ffn(d_model)
        self.ffn_A = self._make_ffn(d_model)

        self.down_L = nn.Sequential(
            nn.Linear(d_model, d_model//4),
            nn.SiLU(),
            nn.Linear(d_model//4, 10),
            nn.SiLU(),
            nn.Linear(10, out_dim),
        )

        self.linear = nn.Linear(d_model, d_model//2)

        # self.token_atten = TokenAttention(out_dim)
        self.out_dim = out_dim



    @staticmethod
    def _make_ffn(d, dropout=0.1):
        return nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.SiLU(),
            # nn.Dropout(dropout),
            nn.Linear(4 * d, d)
        )

    def forward(self, text_emb1, text_emb2, vis_emb, mask=None):

        # 如果输入是二维，先扩充一个序列维 T=1
        squeeze = False
        if text_emb1.ndim == 2:
            squeeze = True
            text_emb1 = text_emb1.unsqueeze(1)   # [B, d] -> [B, 1, d]
            text_emb2 = text_emb2.unsqueeze(1)
            vis_emb   = vis_emb.unsqueeze(1)
            mask      = None   

        # 统一 LN
        temp_l = self.norm_L(text_emb1)
        temp_a = self.norm_A(text_emb2)
        temp_v = self.norm_V(vis_emb)
        l = temp_l  # 仇恨
        a = temp_a  # 非仇恨
        v = temp_v

        # 构造 key_padding_mask: True 表示该位置被 mask（与 nn.MultiheadAttention 相反）
        key_mask = None if mask is None else ~mask
        key_mask = None if key_mask is None else key_mask.bool()

        # ————————— Language1 更新 —————————
        self_l = self.sa_L(l, l, l, key_padding_mask=key_mask)[0]
        a2l = self.ca_AL(l, a, a, key_padding_mask=key_mask)[0]
        v2l = self.ca_VL(l, v, v, key_padding_mask=key_mask)[0]
        gate_l = torch.sigmoid(self.gate_L(torch.cat([self_l, v2l], dim=-1)))
        fused_l = gate_l * self_l + (1 - gate_l) * (a2l + v2l) * 0.5
        new_l = temp_l + fused_l + self.ffn_L(self.norm_L(fused_l))
        new_l = self.norm_L(new_l)
        
        # 门控
        down_l = self.linear(new_l)

        # ————————— Language2 更新 —————————
        self_a = self.sa_A(a, a, a, key_padding_mask=key_mask)[0]
        l2a = self.ca_LA(a, l, l, key_padding_mask=key_mask)[0]
        v2a = self.ca_VA(a, v, v, key_padding_mask=key_mask)[0]
        gate_a = torch.sigmoid(self.gate_A(torch.cat([self_a, v2a], dim=-1)))
        fused_a = gate_a * self_a + (1 - gate_a) * (l2a + v2a) * 0.5
        new_a = temp_a + fused_a + self.ffn_A(self.norm_A(fused_a))
        new_a = self.norm_A(new_a)
        # 门控
        down_a = self.linear(new_a)

        cat = torch.cat([down_l, down_a], dim=-1)   # 48*197*768
        logit = self.down_L(cat)  # 48*197*2
        logit_class = logit[:, 0, :]  # 48*2
        if self.out_dim == 2:
            pred_class_ = F.softmax(logit_class, dim=-1)
            choose_hate = (pred_class_[:, 1] > pred_class_[:, 0]).float()
        else:
            pred_class_ = F.sigmoid(logit_class)
            choose_hate = (pred_class_ > 0.5).float()

        weighted = (
            choose_hate.unsqueeze(1).unsqueeze(2) * new_l +
            (1 - choose_hate.unsqueeze(1).unsqueeze(2)) * new_a
        )
        if squeeze:
            weighted = weighted.squeeze(1)

        # alpha = F.softmax(logit, dim=-1)
        # weighted = alpha[..., 0:1] * new_l + alpha[..., 1:2] * new_a

        # if squeeze:
        #     weighted = weighted.squeeze(1)
        #     alpha = alpha.squeeze(1)
        # return weighted, alpha
        return weighted, logit_class, pred_class_
    

class AdaptiveGate_rand(nn.Module):
    """
    一个 M3R 层，同时处理 Language / Acoustic / Visual 三个模态。
    """
    def __init__(self, d_model, n_heads=4, out_dim=2):
        super().__init__()
        assert d_model % n_heads == 0

        # 每种模态的 Self-Attention
        self.sa_L = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.sa_A = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        # 交叉注意力：src -> tgt
        # 共 6 个：A→L, V→L, L→A, V→A, L→V, A→V
        self.ca_AL = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ca_VL = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ca_LA = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ca_VA = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        # 门控：每个模态 3 路输入拼接后映射到 d_model
        self.gate_L = nn.Linear(2 * d_model, d_model)
        self.gate_A = nn.Linear(2 * d_model, d_model)

        # FFN + LayerNorm
        self.norm_L = nn.LayerNorm(d_model)
        self.norm_A = nn.LayerNorm(d_model)
        self.norm_V = nn.LayerNorm(d_model)

        self.ffn_L = self._make_ffn(d_model)
        self.ffn_A = self._make_ffn(d_model)

        self.down_L = nn.Sequential(
            nn.Linear(d_model, d_model//4),
            nn.SiLU(),
            nn.Linear(d_model//4, 10),
            nn.SiLU(),
            nn.Linear(10, out_dim),
        )

        self.linear = nn.Linear(d_model, d_model//2)

        # self.token_atten = TokenAttention(out_dim)
        self.out_dim = out_dim



    @staticmethod
    def _make_ffn(d, dropout=0.1):
        return nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.SiLU(),
            # nn.Dropout(dropout),
            nn.Linear(4 * d, d)
        )

    def forward(self, text_emb1, text_emb2, vis_emb, mask=None):

        # 如果输入是二维，先扩充一个序列维 T=1
        squeeze = False
        if text_emb1.ndim == 2:
            squeeze = True
            text_emb1 = text_emb1.unsqueeze(1)   # [B, d] -> [B, 1, d]
            text_emb2 = text_emb2.unsqueeze(1)
            vis_emb   = vis_emb.unsqueeze(1)
            mask      = None   

        # 统一 LN
        temp_l = self.norm_L(text_emb1)
        temp_a = self.norm_A(text_emb2)
        temp_v = self.norm_V(vis_emb)
        l = temp_l
        a = temp_a
        v = temp_v

        # 构造 key_padding_mask: True 表示该位置被 mask（与 nn.MultiheadAttention 相反）
        key_mask = None if mask is None else ~mask
        key_mask = None if key_mask is None else key_mask.bool()

        # ————————— Language1 更新 —————————
        self_l = self.sa_L(l, l, l, key_padding_mask=key_mask)[0]
        a2l = self.ca_AL(l, a, a, key_padding_mask=key_mask)[0]
        v2l = self.ca_VL(l, v, v, key_padding_mask=key_mask)[0]
        gate_l = torch.sigmoid(self.gate_L(torch.cat([self_l, v2l], dim=-1)))
        fused_l = gate_l * self_l + (1 - gate_l) * (a2l + v2l) * 0.5
        new_l = temp_l + fused_l + self.ffn_L(self.norm_L(fused_l))
        new_l = self.norm_L(new_l)

        # 门控
        down_l = self.linear(new_l)

        # ————————— Language2 更新 —————————
        self_a = self.sa_A(a, a, a, key_padding_mask=key_mask)[0]
        l2a = self.ca_LA(a, l, l, key_padding_mask=key_mask)[0]
        v2a = self.ca_VA(a, v, v, key_padding_mask=key_mask)[0]
        gate_a = torch.sigmoid(self.gate_A(torch.cat([self_a, v2a], dim=-1)))
        fused_a = gate_a * self_a + (1 - gate_a) * (l2a + v2a) * 0.5
        new_a = temp_a + fused_a + self.ffn_A(self.norm_A(fused_a))
        new_a = self.norm_A(new_a)
        # 门控
        down_a = self.linear(new_a)

        cat = torch.cat([down_l, down_a], dim=-1)   # 48*197*768
        logit = self.down_L(cat)  # 48*197*2
        logit_class = logit[:, 0, :]  # 48*2
        if self.out_dim == 2:
            pred_class_ = F.softmax(logit_class, dim=-1)
            choose_hate = (pred_class_[:, 1] > pred_class_[:, 0]).float()
        else:
            pred_class_ = F.sigmoid(logit_class)
            choose_hate = (pred_class_ > 0.5).float()

        # 修改为随机选择
        batch_size = new_l.size(0)
        # 生成随机选择：0表示选new_a，1表示选new_l
        # random_choice = torch.randint(0, 2, (batch_size, 1, 1), device=new_l.device, dtype=new_l.dtype)
        # weighted = random_choice * l + (1 - random_choice) * a
        weighted = a
        if squeeze:
            weighted = weighted.squeeze(1)

        # alpha = F.softmax(logit, dim=-1)
        # weighted = alpha[..., 0:1] * new_l + alpha[..., 1:2] * new_a

        # if squeeze:
        #     weighted = weighted.squeeze(1)
        #     alpha = alpha.squeeze(1)
        # return weighted, alpha
        return weighted, logit_class


class AdaptiveGate_linear(nn.Module):
    """
    一个 M3R 层，同时处理 Language / Acoustic / Visual 三个模态。
    """
    def __init__(self, d_model, n_heads=4, out_dim=2):
        super().__init__()
        assert d_model % n_heads == 0

        # 每种模态的 Self-Attention
        self.sa_L = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.sa_A = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        # 交叉注意力：src -> tgt
        # 共 6 个：A→L, V→L, L→A, V→A, L→V, A→V
        self.ca_AL = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ca_VL = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ca_LA = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ca_VA = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        # 门控：每个模态 3 路输入拼接后映射到 d_model
        self.gate_L = nn.Linear(2 * d_model, d_model)
        self.gate_A = nn.Linear(2 * d_model, d_model)

        # FFN + LayerNorm
        self.norm_L = nn.LayerNorm(d_model)
        self.norm_A = nn.LayerNorm(d_model)
        self.norm_V = nn.LayerNorm(d_model)

        self.ffn_L = self._make_ffn(d_model)
        self.ffn_A = self._make_ffn(d_model)

        self.down_L = nn.Sequential(
            nn.Linear(d_model, d_model//4),
            nn.SiLU(),
            nn.Linear(d_model//4, 10),
            nn.SiLU(),
            nn.Linear(10, out_dim),
        )

        self.linear = nn.Linear(d_model, d_model//2)

        # self.token_atten = TokenAttention(out_dim)
        self.out_dim = out_dim



    @staticmethod
    def _make_ffn(d, dropout=0.1):
        return nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.SiLU(),
            # nn.Dropout(dropout),
            nn.Linear(4 * d, d)
        )

    def forward(self, text_emb1, text_emb2, vis_emb, mask=None):

        # 如果输入是二维，先扩充一个序列维 T=1
        squeeze = False
        if text_emb1.ndim == 2:
            squeeze = True
            text_emb1 = text_emb1.unsqueeze(1)   # [B, d] -> [B, 1, d]
            text_emb2 = text_emb2.unsqueeze(1)
            vis_emb   = vis_emb.unsqueeze(1)
            mask      = None   

        # 统一 LN
        temp_l = self.norm_L(text_emb1)
        temp_a = self.norm_A(text_emb2)
        temp_v = self.norm_V(vis_emb)
        l = temp_l
        a = temp_a
        v = temp_v
        new_l = l

        # 门控
        down_l = self.linear(new_l)

        new_a = a
        # 门控
        down_a = self.linear(new_a)

        cat = torch.cat([down_l, down_a], dim=-1)   # 48*197*768
        logit = self.down_L(cat)  # 48*197*2
        logit_class = logit[:, 0, :]  # 48*2
        if self.out_dim == 2:
            pred_class_ = F.softmax(logit_class, dim=-1)
            choose_hate = (pred_class_[:, 1] > pred_class_[:, 0]).float()
        else:
            pred_class_ = F.sigmoid(logit_class)
            choose_hate = (pred_class_ > 0.5).float()

        weighted = (
            choose_hate.unsqueeze(1).unsqueeze(2) * new_l +
            (1 - choose_hate.unsqueeze(1).unsqueeze(2)) * new_a
        )
        if squeeze:
            weighted = weighted.squeeze(1)

        # alpha = F.softmax(logit, dim=-1)
        # weighted = alpha[..., 0:1] * new_l + alpha[..., 1:2] * new_a

        # if squeeze:
        #     weighted = weighted.squeeze(1)
        #     alpha = alpha.squeeze(1)
        # return weighted, alpha
        return weighted, logit_class


# ================= 简单测试 =================
if __name__ == "__main__":
    # B, T, d = 48, 197, 768
    # text_emb = torch.randn(B, T, d)
    # aco_emb  = torch.randn(B, T, d)
    # vis_emb  = torch.randn(B, T, d)
    # mask     = torch.ones(B, T).bool()

    # m3r = AdaptiveGate(d)
    # weighted, alpha = m3r(text_emb, aco_emb, vis_emb, mask=mask)
    # print(weighted.shape, alpha.shape)

    B, T, d = 48, 197, 768
    text_emb = torch.randn(B, d)
    aco_emb  = torch.randn(B, d)
    vis_emb  = torch.randn(B, d)
    mask     = torch.ones(B, T).bool()

    m3r = AdaptiveGate(d)
    weighted, alpha = m3r(text_emb, aco_emb, vis_emb, mask=mask)
    print(weighted.shape, alpha.shape)