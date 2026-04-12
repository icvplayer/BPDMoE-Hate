import torch
import torch.nn as nn
import torch.nn.functional as F
from models.transformer_block import TransformerEncoder


num_heads = 2

class TransSelfAttention(nn.Module):
        def __init__(self, unidim):
            super().__init__()
            self.unidim = unidim
            self.Linear = nn.Linear(self.unidim, self.unidim)
            self.LayerNorm = nn.LayerNorm(self.unidim)
            self.attn = TransformerEncoder(
                embed_dim=self.unidim,
                num_heads=num_heads,                # 4
                layers=1,                  # 2
                attn_dropout=0,       # 0
                relu_dropout=0,         # 0
                res_dropout=0,           # 0
                embed_dropout=0,         # 0
                attn_mask=True,
                fc_hid_coeff=4,
            )

        def forward(self, it, ti):
            no_cat = False
            if it.shape == ti.shape:
                if torch.equal(it, ti):
                    no_cat = True

            if no_cat:
                confuse = it
            else:
                it_batch_first = it.permute(1, 0, 2).contiguous()
                ti_batch_first = ti.permute(1, 0, 2).contiguous()
                confuse = torch.cat([it_batch_first, ti_batch_first], dim=1)
                confuse = confuse.permute(1, 0, 2).contiguous()
            attn_confuse = self.attn(confuse, confuse, confuse)
            attn_confuse = attn_confuse + confuse
            attn_confuse = self.Linear(attn_confuse)
            attn_confuse = self.LayerNorm(attn_confuse)
            return attn_confuse
         
class TransCoAttention(nn.Module):
    def __init__(self, unidim):
        super().__init__()
        self.unidim = unidim
        self.kq_coatt = TransformerEncoder(  # 标准的transformer编码器
            embed_dim=self.unidim,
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
            embed_dim=self.unidim,
            num_heads=num_heads,                # 4
            layers=1,                  # 2
            attn_dropout=0,       # 0
            relu_dropout=0,         # 0
            res_dropout=0,           # 0
            embed_dropout=0,         # 0
            attn_mask=True,
            fc_hid_coeff=4,
        )

    def forward(self, img, text):
        it_coatt = self.kq_coatt(img, text, text)
        ti_coatt = self.qk_coatt(text, img, img)

        return it_coatt, ti_coatt



class TransAttenNetwork(nn.Module):
    def __init__(self, unidim):
        super().__init__()
        self.unidim = unidim
        self.co_att = TransCoAttention(self.unidim)
        self.self_att = TransSelfAttention(self.unidim)

    def forward(self, input):
        if isinstance(input, tuple):
            text, img = input
            it_coatt, ti_coatt = self.co_att.forward(img, text)
            fuse_satt = self.self_att.forward(it_coatt, ti_coatt)
        else:
            fuse_satt = self.self_att.forward(input, input)

        return fuse_satt


class TransExpert(nn.Module):
    def __init__(self, unidim, depth):
        super().__init__()
        self.unidim = unidim
        self.depth = depth
        att_layers = []
        for i in range(self.depth):
            att_layers.append(TransAttenNetwork(self.unidim))
        self.layers = nn.Sequential(*att_layers)

    def forward(self, text_input, img_input):
        text_input = text_input.permute(1, 0, 2).contiguous()
        img_input = img_input.permute(1, 0, 2).contiguous()
        input = (text_input, img_input)
        final_out = self.layers(input)
        final_out = final_out.permute(1, 0, 2).contiguous()

        return final_out
