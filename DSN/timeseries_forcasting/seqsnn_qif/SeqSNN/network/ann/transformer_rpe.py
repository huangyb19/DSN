from typing import Optional
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import math
import copy
from .tsrnn import NETWORKS
from torch.nn.functional import linear

def apply_rope(qk, seq_len, dim):
    """
    将旋转位置编码应用于 Q 或 K 矩阵。
    
    参数:
    - qk: 输入的查询或键张量，形状为 [Batch, Seq, Dim]
    - seq_len: 序列长度
    - dim: 特征维度 (Dim 必须是偶数)
    
    返回:
    - 加入旋转位置编码的 Q/K 张量
    """
    # 确保 Dim 是偶数
    assert dim % 2 == 0, "Embedding dimension must be even for RoPE."
    
    # 构造旋转位置编码的角度
    theta = torch.arange(0, dim, 2, device=qk.device).float()
    theta = 1.0 / (10000 ** (theta / dim))
    positions = torch.arange(seq_len, device=qk.device).unsqueeze(1)
    angles = positions * theta.unsqueeze(0)  # [Seq, Dim/2]

    # 计算正弦和余弦
    cos = torch.cos(angles).unsqueeze(0)  # [1, Seq, Dim/2]
    sin = torch.sin(angles).unsqueeze(0)  # [1, Seq, Dim/2]
    
    # 应用旋转
    qk_reshaped = qk.view(qk.size(0), qk.size(1), -1, 2)  # [Batch, Seq, Dim/2, 2]
    qk_real, qk_imag = qk_reshaped[..., 0], qk_reshaped[..., 1]
    
    qk_rotated = torch.cat(
        [qk_real * cos - qk_imag * sin, qk_real * sin + qk_imag * cos], dim=-1
    )  # [Batch, Seq, Dim]
    
    return qk_rotated

class TransformerEncoderLayerWithRoPE(TransformerEncoderLayer):
    def __init__(self, d_model, nhead, seq_len, dim_feedforward=2048, dropout=0.1, activation="relu"):
        """
        在 nn.TransformerEncoderLayer 上加入 RoPE 功能。
        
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
        """
        自定义前向传播，加入 RoPE。
        
        参数:
        - src: 输入张量，形状为 [Seq, Batch, Dim]
        - src_mask: 注意力掩码
        - src_key_padding_mask: 序列填充掩码
        
        返回:
        - TransformerEncoderLayer 的输出
        """
        multihead_attn = self.self_attn
        # print(src.shape) # B, L, D
        # 获取 self_attn 层
        # 计算 Q, K, V
        qkv = linear(src, multihead_attn.in_proj_weight, multihead_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)  # [Batch, Seq, Dim]

        # 将 RoPE 应用到 Q 和 K
        q = apply_rope(q, self.seq_len, self.d_model)  # RoPE 接收 [Batch, Seq, Dim]
        k = apply_rope(k, self.seq_len, self.d_model)

        # 调用自注意力模块
        attn_output, _ = multihead_attn(
            q,
            k,
            v,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            is_causal=is_causal,  # 新增参数的传递
        )

        # 调用剩余的子层逻辑
        # print(self.activation(self.linear1(src)).shape)
        # print(self.linear2(self.dropout(self.activation(self.linear1(src)))).shape)
        src = self.norm1(src + self.dropout1(attn_output))
        src = self.norm2(
            src
            + self.dropout2(
                self.linear2(self.dropout(self.activation(self.linear1(src))))
            )
        )
        return src

@NETWORKS.register_module("RelativeTSTransformer")
class RelativeTSTransformer(nn.Module):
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
        encoder_layers = TransformerEncoderLayerWithRoPE(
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
