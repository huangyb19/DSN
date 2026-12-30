from typing import Optional
from typing import Callable
import math
from pathlib import Path
import torch
from torch import nn
from spikingjelly.activation_based import surrogate, neuron, functional
from spikingjelly.activation_based.neuron import LIFNode
from spikingjelly.activation_based.surrogate import heaviside
from ..base import NETWORKS

from ...module.dsn import DSN

class ConvPE(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000, num_steps=4, conv_only=True):

        super().__init__()
        self.rpe_conv = nn.Conv1d(
            d_model, d_model, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.rpe_bn = nn.BatchNorm1d(d_model)
        self.rpe_lif = DSN(parallel_only=True, channels=d_model, conv_only=conv_only)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        B, L, _ = x.shape  # x: B, L, D
        x = x.transpose(0, 1) # L, B, D
        # x: L, B, D
        L, B, D = x.shape
        x_feat = x.permute(1, 2, 0)  # B, D, L
        # print(x_feat.shape)
        x_feat = self.rpe_conv(x_feat)  # B, D, L
        x_feat = self.rpe_bn(x_feat)  # B, D, L

        x_feat = x_feat.transpose(-2, -1) # B, L, D
        x_feat = self.rpe_lif(x_feat)
        x_feat = x_feat.transpose(-2, -1) # B, D ,L
        
        x_feat = self.dropout(x_feat)  # B, D, L
        x_feat = x_feat.permute(2, 0, 1)  # L, B, D
        x = x + x_feat # L, B, D
        x = x.transpose(0, 1) # B, L, D
        return x

class SSA(nn.Module):
    def __init__(self, dim, heads=8, qkv_bias=False, qk_scale=0.25, conv_only=True):
        super().__init__()
        assert dim % heads == 0, f"dim {dim} should be divided by num_heads {heads}."

        self.dim = dim
        self.heads = heads
        self.qk_scale = qk_scale

        self.q_m = nn.Linear(dim, dim)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = DynamicPSN(parallel_only=True, channels=dim, conv_only=conv_only)

        self.k_m = nn.Linear(dim, dim)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = DynamicPSN(parallel_only=True, channels=dim, conv_only=conv_only)

        self.v_m = nn.Linear(dim, dim)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = DynamicPSN(parallel_only=True, channels=dim, conv_only=conv_only)

        self.attn_lif = DynamicPSN(parallel_only=True, channels=dim, conv_only=conv_only)

        self.last_m = nn.Linear(dim, dim)
        self.last_bn = nn.BatchNorm1d(dim)
        self.last_lif = DynamicPSN(parallel_only=True, channels=dim, conv_only=conv_only)

    def forward(self, x):
        B, L, D = x.shape
        x_for_qkv = x # B L D
        q_m_out = self.q_m(x_for_qkv) # B L D
        q_m_out = self.q_bn(q_m_out.transpose(-1, -2)).transpose(-1, -2) # B L D
        q_m_out = self.q_lif(q_m_out)
        q = q_m_out.reshape(B, L, self.heads, D // self.heads).permute(0, 2, 1, 3).contiguous() # B H L D//H

        k_m_out = self.k_m(x_for_qkv)
        k_m_out = self.k_bn(k_m_out.transpose(-1, -2)).transpose(-1, -2)
        k_m_out = self.k_lif(k_m_out)
        k = k_m_out.reshape(B, L, self.heads, D // self.heads).permute(0, 2, 1, 3).contiguous()
        
        v_m_out = self.v_m(x_for_qkv)
        
        v_m_out = self.v_bn(v_m_out.transpose(-1, -2)).transpose(-1, -2)
        v_m_out = self.v_lif(v_m_out)
        v = v_m_out.reshape(B, L, self.heads, D // self.heads).permute(0, 2, 1, 3).contiguous()

        attn = (q @ k.transpose(-2, -1)) * self.qk_scale  # B H L L
        x = attn @ v  # x_shape: B * H * L * D//H

        x = x.transpose(1, 2).reshape(B, L, D).contiguous() # B L D
        x = self.attn_lif(x)

        x = self.last_m(x)
        x = self.last_bn(x.transpose(-1, -2)).transpose(-1, -2)
        x = self.last_lif(x)
        return x

class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, conv_only=True):
        super().__init__()
        # self.length = length
        out_features = out_features or in_features
        hidden_features = hidden_features
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.bn1 = nn.BatchNorm1d(hidden_features)
        self.lif1 = DynamicPSN(parallel_only=True, channels=hidden_features, conv_only=conv_only)

        self.fc2 = nn.Linear(hidden_features, out_features)
        self.bn2 = nn.BatchNorm1d(out_features)
        self.lif2 = DynamicPSN(parallel_only=True, channels=out_features, conv_only=conv_only)

    def forward(self, x):
        B, L, D = x.shape
        x = self.fc1(x) # B L H
        x = self.bn1(x.transpose(-1, -2)).transpose(-1, -2)
        x = self.lif1(x)
        
        x = self.fc2(x) # B L D
        x = self.bn2(x.transpose(-1, -2)).transpose(-1, -2)
        x = self.lif2(x)
        return x

class Block(nn.Module):
    def __init__(self, dim, d_ff, heads=8, qkv_bias=False, qk_scale=0.125, conv_only=True):
        super().__init__()
        self.attn = SSA(dim=dim, heads=heads, qkv_bias=qkv_bias, qk_scale=qk_scale, conv_only=conv_only)
        self.mlp = MLP(in_features=dim, hidden_features=d_ff, conv_only=conv_only)

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x

@NETWORKS.register_module("Spikformer_DSN")
class Spikformer_DSN(nn.Module):
    def __init__(
            self,
            dim: int,
            conv_only: bool=True,
            d_ff: Optional[int] = None,
            num_pe_neuron: int = 10,
            pe_type: str="conv",
            pe_mode: str="concat", # "add" or concat
            neuron_pe_scale: float=1000.0, # "100" or "1000" or "10000"
            depths: int = 2, 
            common_thr: float = 1.0, 
            max_length: int = 5000,
            num_steps: int = 4, 
            heads: int =8, 
            qkv_bias: bool=False, 
            qk_scale: float = 0.125,
            input_size: Optional[int] = None,
            weight_file: Optional[Path] = None,
            ):
        super(Spikformer_DSN, self).__init__()
        self.dim = dim
        self.d_ff = d_ff or dim * 4
        self.T = num_steps
        self.depths = depths
        self.pe_type = pe_type
        self.pe_mode = pe_mode
        self.num_pe_neuron = num_pe_neuron
        
        self.pe = ConvPE(d_model=input_size, conv_only=conv_only)
        
        self.encoder = nn.Linear(input_size, dim)
        self.init_lif = DynamicPSN(parallel_only=True, channels=dim, conv_only=conv_only)

        self.blocks = nn.ModuleList([Block(
            dim=dim, d_ff=self.d_ff, heads=heads, qkv_bias=qkv_bias, qk_scale=qk_scale, conv_only=conv_only
        ) for _ in range(depths)])
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        functional.reset_net(self)
        # B L C
        if self.pe_type != "none":
            # print(x.shape)
            x = self.pe(x) # B L C
        B, L, _ = x.shape
        
        x = self.encoder(x).reshape(B, L, -1) # B L D
        x = self.init_lif(x) # B L D
        
        D = x.shape[-1]

        for i, blk in enumerate(self.blocks):
            x = blk(x) # B L D
        # print("x.shape: ", x.shape)
        out = x
        return out, out.mean(dim=1) # B L D, B D
    
    @property
    def output_size(self):
        return self.dim
    
    @property
    def hidden_size(self):
        return self.dim