from typing import Optional
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import math
import copy
from .tsrnn import NETWORKS
from torch.nn.functional import linear

def apply_alibi(attn):
    """ 应用 ALiBi (Attention with Linear Biases) 到注意力矩阵。
    ALiBi 是一种用于 Transformer 的注意力机制，能够在不增加额外参数的情况下，提供位置编码。
    """
    # 假设 attn 是一个形状为 [Batch, Head, Seq, Seq]
    batch_size, num_heads, seq_len, _ = attn.shape
    # 创建 ALiBi 偏置
    alibi = torch.arange(seq_len, dtype=torch.float32, device=attn.device).unsqueeze(0) - torch.arange(seq_len, dtype=torch.float32, device=attn.device).unsqueeze(1)
    alibi = -torch.abs(alibi)  # 负的绝对值，越远的距离偏置越小
    alibi = alibi.unsqueeze(0).unsqueeze(0)  # 扩展到 [1, 1, Seq, Seq]
    # 将 ALiBi 偏置应用到注意力矩阵
    attn = attn + alibi
    return attn

class TransformerEncoderLayerWithALiBi(TransformerEncoderLayer):
    def __init__(self, d_model, nhead, seq_len, dim_feedforward=2048, dropout=0.1, activation="relu"):
        """
        在 nn.TransformerEncoderLayer 上加入 ALiBi 功能。

        参数:
        - d_model: 输入特征维度
        - nhead: 多头注意力头数
        - seq_len: 输入序列长度
        - dim_feedforward: 前向传播层的维度
        - dropout: Dropout 比例
        - activation: 激活函数类型
        """
        super().__init__(d_model, nhead, dim_feedforward, dropout, activation)
        self.seq_len = seq_len
        self.d_model = d_model

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        multihead_attn = self.self_attn
        qkv = linear(src, multihead_attn.in_proj_weight, multihead_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)  # [Batch, Seq, Dim]

        # 调用自注意力模块
        attn_output, _ = multihead_attn(
            q,
            k,
            v,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            is_causal=is_causal,  # 新增参数的传递
        )
        attn_output = apply_alibi(attn_output)
        
        src = self.norm1(src + self.dropout1(attn_output))
        src = self.norm2(
            src
            + self.dropout2(
                self.linear2(self.dropout(self.activation(self.linear1(src))))
            )
        )
        return src

@NETWORKS.register_module("TSTransformer_Alibi")
class TSTransformer_Alibi(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        dropout: float,
        num_layers: int = 1,
        num_heads: int = 4,
        use_last: bool = False,
        max_length: Optional[int] = 200,
        input_size: Optional[int] = None,
        weight_file: Optional[Path] = None,
    ):
        nn.Module.__init__(self)
        self.encoder = nn.Sequential(nn.Linear(input_size, hidden_size), nn.ReLU())

        # 初始化带 RoPE 的 TransformerEncoderLayer
        encoder_layers = TransformerEncoderLayerWithALiBi(
            d_model=hidden_size, nhead=num_heads, seq_len=max_length, dim_feedforward=hidden_size*4, dropout=0.1
        )
        self.temporal_encoder = TransformerEncoder(encoder_layers, num_layers)
        self.use_last = use_last
        self.__output_size = hidden_size
        self.__hidden_size = hidden_size

        if weight_file is not None:
            self.load_state_dict(torch.load(weight_file, map_location="cpu", weights_only=False))
    
    
    def forward(self, inputs):
        z = self.encoder(inputs) # B, L, D

        attn_outs = self.temporal_encoder(z)

        if self.use_last:
            out = attn_outs[:, -1, :]
        else:
            out = attn_outs.mean(dim=1)
            
        return attn_outs, out # B L D, B D

    @property
    def output_size(self):
        return self.__output_size

    @property
    def hidden_size(self):
        return self.__hidden_size
