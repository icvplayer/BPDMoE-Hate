import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (BertModel, BertTokenizer, AutoModel, 
                          RobertaModel, FlavaImageProcessor, 
                          FlavaImageModel, FlavaModel, T5EncoderModel,
                          Blip2Model, Blip2Config)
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
from models.adaptive_gatting import AdaptiveGate, AdaptiveGate_linear, AdaptiveGate_rand
import random
import copy
from models.hyperbolic_v2 import HyperExpert
from models.trans_expert import TransExpert
from util.loss import load_balance_loss, SupConLoss


class InteractionModuleV2(nn.Module):
    def __init__(self, agr_threshold, sem_threshold,
                  num_fusion_expert, unified_dim=64, dropout_rate=0.1):
        self.num_fusion_expert = num_fusion_expert
        agr_threshold = agr_threshold
        sem_threshold = sem_threshold
        router_z_loss_coef = 0.01  # γ
        interaction_loss_coef = 0.7
        super(InteractionModuleV2, self).__init__()
        self.jsd_module = JSD()  # 用于计算Jesen-Shannon散度
        self.kl = nn.KLDivLoss(reduction="none", log_target=True)  # 普通的KL散度计算
        # 256
        self.unified_dim = unified_dim
        self.modality_attn = TokenAttention(self.unified_dim)
        self.soft_gate = nn.Sequential(  # 输出和专家数量一样
            nn.LayerNorm(self.unified_dim),
            nn.Linear(self.unified_dim, self.unified_dim),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.unified_dim, self.num_fusion_expert),
        )

        self.mt_up = nn.Linear(512, self.unified_dim)
        self.mi_up = nn.Linear(512, self.unified_dim)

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

        if m_t.shape[1] != self.unified_dim:
            m_t = self.mt_up(m_t)
            m_i = self.mi_up(m_i)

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
        if self.num_fusion_expert == 4:
            targets = 2 * agr_gate_scores + sem_gate_scores  # 2 * [0, 1] + [0, 1] = [0, 3] 
        else:
            targets = agr_gate_scores + sem_gate_scores  # [0, 1] + [0, 1] = [0, 2]

        interaction_loss = self.interaction_loss_coef * (  # 0.7
            self.interaction_loss(gate_logits, targets)  # 计算交叉熵损失
        )  # 将四个专家映射到JSD散度和CLIP语义相似度，从而选择最可能的专家。

        expert_mask = F.softmax(gate_logits, dim=1)
        expert_mask = gate_logits
        gate_loss = interaction_loss
        return expert_mask, gate_loss

class TokenAttention(torch.nn.Module):
    """
    Compute attention layer
    """

    def __init__(self, input_shape, dropout_rate=0.2):
        super(TokenAttention, self).__init__()
        # self.dropout = nn.Dropout(dropout_rate)
        self.attention_layer = nn.Sequential(
            torch.nn.Linear(input_shape, 1),
            nn.SiLU(),
        )

    def forward(self, inputs):
        scores = self.attention_layer(inputs).view(-1, inputs.size(1))
        scores = scores.unsqueeze(1)
        outputs = torch.matmul(scores, inputs).squeeze(1)
        return outputs, scores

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
        return out.multimodal_output.last_hidden_state

class FlavaViTWrapper(nn.Module):# 只能处理图像
    def __init__(self, flava_vis):
        super().__init__()
        self.flava_vis = flava_vis

    def forward_ying(self, pixel_values):
        # pixel_values 已走 FlavaImageProcessor
        outputs = self.flava_vis(pixel_values)
        return outputs.last_hidden_state      # (B, 197, 768)
    

class Blip2MultimodalWrapper(nn.Module):
    def __init__(self, blip):
        super().__init__()
        self.blip = blip          

    def forward_ying(self, pixel_values, input_ids, attention_mask):
        device = next(self.blip.parameters()).device

        # 将输入张量移动到与模型相同的设备上
        pixel_values = pixel_values.to(device)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        out = self.blip(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            return_dict=True
        )
        # multimodal_embeddings: (B, 197+L, 768)
        # 前 197 位对应图像 token（含 cls）
        return out.qformer_outputs.last_hidden_state
    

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
    

class Idmoe(nn.Module):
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
        dropout_rate=0.1,
        text_model_path="../models/roberta-base",
        clip_path="../models/clip-vit-base-patch16",
        img_encoding_path = "./checkpoint/mae_pretrain_vit_base.pth"
    ):
        super(Idmoe, self).__init__()
        self.batch_size = batch_size
        self.text_token_len, self.image_token_len = text_token_len, image_token_len
        self.model_size = "base"
        self.dataset = dataset
        self.unified_dim, self.text_dim = 768, 768
        self.clip_out_dim = 512
        self.is_use_bce = is_use_bce
        out_dim = 1 if self.is_use_bce else 2
        self.depth = 1
        self.num_fusion_expert = 4
        self.num_single_expert = 2
        self.dropout = nn.Dropout(dropout_rate)
        self.text_model_path = text_model_path
        self.clip_path = clip_path
        self.img_encoding_path = img_encoding_path
        self.down_dim = 256
        self.agr_threshold = agr_threshold
        self.sem_threshold = sem_threshold
        self.supcon = SupConLoss(temperature=0.07)
        self.is_last_epoch = False  # 添加这一行

        self.linear_to_unified_dim_hate = nn.Sequential(
            nn.Linear(1024, self.unified_dim),
            nn.SiLU(),
            nn.LayerNorm(self.unified_dim),
        )
        self.linear_to_unified_dim_non_hate = nn.Sequential(
            nn.Linear(1024, self.unified_dim),
            nn.SiLU(),
            nn.LayerNorm(self.unified_dim),
        )
        # self.adaptive_gate_clip = AdaptiveGate(self.clip_out_dim, out_dim)
        self.adaptive_gate = AdaptiveGate(self.unified_dim, out_dim)

        self.classifier = nn.Sequential(
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.LayerNorm(256),
            nn.Linear(256, out_dim),
        )

        self.classifier2 = nn.Sequential(
            nn.Linear(self.unified_dim, out_dim)
        )

        self.block = Block(self.unified_dim, num_heads=2)

        self.expert_gate = nn.Sequential(
            nn.Linear(self.unified_dim, self.num_fusion_expert),
            nn.SiLU(),
        )

        self.expert_down = nn.Sequential(
            nn.Linear(self.unified_dim, self.down_dim),
            nn.SiLU(),
        )

        self.interaction_gate = InteractionModuleV2(self.agr_threshold, self.sem_threshold,
                                                     self.num_fusion_expert, self.unified_dim, dropout_rate)

        self.image_alone_classifier = nn.Sequential(
            nn.LayerNorm(self.unified_dim),
            nn.Linear(self.unified_dim, out_dim),
        )
        self.text_alone_classifier = nn.Sequential(
            nn.LayerNorm(self.unified_dim),
            nn.Linear(self.unified_dim, out_dim),
        )

        self.mm_feature_down = nn.Sequential(
            nn.Linear(self.unified_dim*2, self.unified_dim),
            nn.SiLU(),
            nn.LayerNorm(self.unified_dim),
        )

        self.feature_down = nn.Sequential(
            nn.Linear(self.unified_dim, self.down_dim),
            nn.SiLU(),
        )
        # fusion_experts_linear = []
        # for i in range(self.num_fusion_expert):
        #     fusion_experts_linear.append(
        #         nn.Sequential(Block(self.unified_dim, num_heads=2),
        #                       Block(self.unified_dim, num_heads=2),
        #                       nn.Linear(self.unified_dim, 256)))
        # self.fusion_experts_linear = nn.ModuleList(fusion_experts_linear)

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
        elif 'blip' in img_encoding_path:
            self.image_model = Blip2MultimodalWrapper(
                Blip2Model.from_pretrained(img_encoding_path)
            )
        print("BERT: using {}".format(self.text_model_path))
        if "roberta" in self.text_model_path:
            self.text_model = RobertaModel.from_pretrained(self.text_model_path)
        elif "bert" in self.text_model_path:
            self.text_model = BertModel.from_pretrained(self.text_model_path)
        elif "t5" in self.text_model_path:
            self.text_model = T5EncoderModel.from_pretrained(self.text_model_path)
        else:
            raise ValueError("model_name must contain 'roberta' or 'bert'")

        self.hyper_expert = HyperExpert(self.unified_dim, self.depth)
        self.trans_expert = TransExpert(self.unified_dim, self.depth)
        fusion_experts = []
        for i in range(self.num_fusion_expert):
            if i % 2 == 0:
                fusion_exp = HyperExpert(self.unified_dim, self.depth, down_dim=self.down_dim)
                fusion_experts.append(fusion_exp)
            else:
                fusion_exp = TransExpert(self.unified_dim, self.depth)
                fusion_experts.append(fusion_exp)
        self.fusion_experts = nn.ModuleList(fusion_experts)

        self.epsilon = nn.Parameter(torch.tensor(1.0))
        # self.reset_parameters()
        # ====================================================================================

    def reset_parameters(self):
        for name, module in self.named_modules():
            if "text_model" not in name and "image_model" not in name:
                if isinstance(module, (BertModel, RobertaModel, FlavaModel, FlavaImageModel, 
                                    CLIPModel, ChineseCLIPModel)):
                    print(f"Skip reset parameters for {name}")
                    continue
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0.0)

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
        true_labels=None,
        sents_token=None,
    ):
        device = image.device
        batch_size = image.shape[0]
        if image_aug is None:
            image_aug = image

        input_ids_hate, input_ids_non_hate = input_ids
        attention_mask_hate, attention_mask_non_hate = attention_mask
        token_type_ids_hate, token_type_ids_non_hate = token_type_ids
        clip_inputs_hate, clip_inputs_non_hate = clip_inputs

        if image_feature is None:
            if "flava" in self.img_encoding_path or "blip" in self.img_encoding_path:
                image_feature = self.image_model.forward_ying(
                    pixel_values=flava_processed["pixel_values"],
                    input_ids=flava_processed["input_ids"],
                    attention_mask=flava_processed["attention_mask"] 
                    )
            else:
                image_feature = self.image_model.forward_ying(image_aug)  # 48*197*768  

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

            text_feature, text_pred_logits, hate_select_class = self.adaptive_gate(
                                                text_feature_hate, 
                                                text_feature_non_hate, image_feature)  # 48*197*768
            
        # # =============同时去掉门控和对偶专家=================
        # temp_feature_all = torch.cat((text_feature_hate,text_feature_non_hate), dim=1)
        # temp_feature_all = torch.cat((temp_feature_all, image_feature), dim = 1)
        # classifier_out_temp = self.classifier2(temp_feature_all)[:,0]

        # if return_features:
        #     return (
        #         classifier_out_temp,
        #         None,
        #         None,
        #         (
        #             None,
        #             None,
        #             None,
        #         ),
        #         None
        #     )

        # return (classifier_out_temp, None, None, None, None)
        # # ==================================================

        hate_select_logits = text_pred_logits

        ######################################
        mm_feature = torch.cat((text_feature, image_feature), dim = 1)

        image_only_output = self.image_alone_classifier(image_feature)[:, 0]
        text_only_output = self.text_alone_classifier(text_feature)[:, 0]
        # interact_mask, interact_loss = self.interaction_gate(text_only_output, image_only_output,
        #                                     image_feature_0, text_feature_0, m_t_0, m_i_0)

        mm_feature = self.block(mm_feature)[:,0]
        expert_mask = self.expert_gate(mm_feature)
        expert_mask = F.softmax(expert_mask, dim=-1)
        expert_mask_ = expert_mask
        # =============================================
        topk_values, topk_indices = torch.topk(expert_mask, 2, dim=-1)  # (B, k)
        expert_mask_topk = torch.zeros_like(expert_mask)  # (B, num_experts)
        expert_mask_topk.scatter_(-1, topk_indices, topk_values)  # 将前 k 个值放回原位置
        expert_mask = expert_mask_topk  # 更新 expert_mask
        # =============================================

        # expert_mask = expert_mask + interact_mask
        # expert_mask = F.softmax(expert_mask, dim=-1)

        fused_output = None
        hyper_loss, num_hyper_loss = 0.0, 0
        for i in range(self.num_fusion_expert):
            if i % 2 == 0:
                fusion_output, hyper_loss = self.fusion_experts[i](text_feature, image_feature, self.is_last_epoch)
                hyper_loss += hyper_loss
                num_hyper_loss += 1
            else:
                fusion_output = self.fusion_experts[i](text_feature, image_feature)
                fusion_output = self.expert_down(fusion_output)
            fusion_output = fusion_output[:,0,:]
            expert_weight = expert_mask[:, i:i+1]  # (B, 1)
            weighted_fusion_output = fusion_output * expert_weight  # (B, L, D)
            # 累加加权后的专家输出
            if fused_output is None:
                fused_output = weighted_fusion_output
            else:
                fused_output += weighted_fusion_output
        if num_hyper_loss > 0:
            hyper_loss /= num_hyper_loss
        balance_loss = load_balance_loss(expert_mask_, 1e-2)

        if true_labels is not None:
            contrast_loss = self.supcon(fused_output, true_labels)
            # interact_loss = interact_loss + balance_loss
            interact_loss = balance_loss + 1.0 * contrast_loss + 0.1 * hyper_loss
        else:
            interact_loss = balance_loss
        #####################################
        classifier_output = self.classifier(fused_output)

        # # # ====去掉专家====

        # mm_feature_temp = torch.cat((text_feature, image_feature), dim = 1)
        # interact_loss=None
        # classifier_output = self.classifier2(mm_feature_temp)[:,0]
        # # # ===============

        if return_features:
            return (
                classifier_output,
                image_only_output,
                text_only_output,
                (
                    None,
                    None,
                    None,
                ),
                expert_mask,
                hate_select_class
            )

        return (classifier_output, image_only_output, text_only_output, interact_loss, hate_select_logits)







