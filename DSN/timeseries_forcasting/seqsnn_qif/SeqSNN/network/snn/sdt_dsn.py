import torch
import torch.nn as nn
from typing import Optional
from pathlib import Path
from spikingjelly.clock_driven.neuron import (
    MultiStepLIFNode,
    MultiStepParametricLIFNode,
    Q_IFNode
)
from spikingjelly.clock_driven import functional, surrogate

from ..base import NETWORKS

from ...module.dsn import DSN

conv_only = False
class MS_MLP_Conv(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        drop=0.0,
        layer=0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.res = in_features == hidden_features

        self.fc1_lif = DSN(parallel_only=True, channels=in_features, conv_only=conv_only)
        self.fc1_conv = nn.Conv1d(in_features, hidden_features, kernel_size=1, stride=1)
        self.fc1_bn = nn.BatchNorm1d(hidden_features)
        
        self.fc2_lif = DSN(parallel_only=True, channels=hidden_features, conv_only=conv_only)
        self.fc2_conv = nn.Conv1d(hidden_features, out_features, kernel_size=1, stride=1)
        self.fc2_bn = nn.BatchNorm1d(out_features)

        self.c_hidden = hidden_features
        self.c_output = out_features
        self.layer = layer

    def forward(self, x):
        B, L, D = x.shape
        x = x.transpose(-2, -1) # B, D, L
        identity = x # B, D, L

        x = self.fc1_lif(x.transpose(-2, -1)).transpose(-2, -1) # B, D, L
        x = self.fc1_conv(x) # B 4D L
        x = self.fc1_bn(x).reshape(B, self.c_hidden, L).contiguous()
        if self.res:
            x = identity + x
            identity = x
        x = self.fc2_lif(x.transpose(-2, -1)).transpose(-2, -1)
        x = self.fc2_conv(x)
        x = self.fc2_bn(x)

        x = x + identity # B, D, L
        x = x.transpose(-2, -1) # B, L, D
        return x


class MS_SSA_Conv(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        mode="direct_xor",
        layer=0,
    ):
        super().__init__()
        assert (
            dim % num_heads == 0
        ), f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.125
        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = DynamicPSN(parallel_only=True, channels=dim, conv_only=conv_only)

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = DynamicPSN(parallel_only=True, channels=dim, conv_only=conv_only)

        self.v_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = DynamicPSN(parallel_only=True, channels=dim, conv_only=conv_only)

        self.attn_lif = DynamicPSN(parallel_only=True, channels=dim, conv_only=conv_only)

        self.talking_heads_lif = DynamicPSN(parallel_only=True, channels=dim//num_heads, conv_only=conv_only)

        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm1d(dim)
        self.shortcut_lif = DynamicPSN(parallel_only=True, channels=dim, conv_only=conv_only)

        self.mode = mode
        self.layer = layer

    def forward(self, x):
        B, L, D = x.shape
        x = x.transpose(-2, -1) # B, D, L
        identity = x
        x = self.shortcut_lif(x.transpose(-2, -1)).transpose(-2, -1)

        x_for_qkv = x.contiguous() # B, D, L

        q_conv_out = self.q_conv(x_for_qkv) # B, D, L
        q_conv_out = self.q_bn(q_conv_out) # B, D, L
        q_conv_out = self.q_lif(q_conv_out.transpose(-2, -1)).transpose(-2, -1) # B, D, L

        q = (
            q_conv_out.transpose(-2, -1) # B, L, D
            .reshape(B, L, self.num_heads, D // self.num_heads) # B, L, head, D//head
            .permute(0, 2, 1, 3)  # B, head, L, D//head
            .contiguous()
        )

        k_conv_out = self.k_conv(x_for_qkv) # B, D, L
        k_conv_out = self.k_bn(k_conv_out) # B, D, L
        k_conv_out = self.k_lif(k_conv_out.transpose(-2, -1)).transpose(-2, -1) # B, D, L

        k = (
            k_conv_out.transpose(-2, -1) # B, L, D
            .reshape(B, L, self.num_heads, D // self.num_heads) # B, L, head, D//head
            .permute(0, 2, 1, 3)  # B, head, L, D//head
            .contiguous()
        )

        v_conv_out = self.v_conv(x_for_qkv) # B, D, L
        v_conv_out = self.v_bn(v_conv_out) # B, D, L
        v_conv_out = self.v_lif(v_conv_out.transpose(-2, -1)).transpose(-2, -1) # B, D, L

        v = (
            v_conv_out.transpose(-2, -1) # B, L, D
            .reshape(B, L, self.num_heads, D // self.num_heads) # B, L, head, D//head
            .permute(0, 2, 1, 3)  # B, head, L, D//head
            .contiguous()
        )

        kv = k.mul(v) # kv: B, head, L, D//head
        
        kv = kv.sum(dim=-2, keepdim=True)  # kv: B, head, 1, D//head
        kv = self.talking_heads_lif(kv.squeeze(2)).unsqueeze(2) # kv: B, head, 1, D//head
        
        x = q.mul(kv) # kv: B, head, L, D//head

        x = x.transpose(-2, -1).reshape(B, D, L).contiguous() # B D L
        x = self.proj_bn(self.proj_conv(x))  # B D L
        x = x + identity # B D L
        x = x.transpose(-2, -1) # B L D
        return x, v

class MS_Block_Conv(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        attn_mode="direct_xor",
        layer=0,
    ):
        super().__init__()
        self.attn = MS_SSA_Conv(
            dim=dim,
            num_heads=num_heads,
            mode=attn_mode,
            layer=layer,
        )
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MS_MLP_Conv(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            layer=layer,
        )

    def forward(self, x):
        x_attn, attn = self.attn(x)
        x = self.mlp(x_attn)
        return x, attn


@NETWORKS.register_module("SDT_DSN")
class SDT_DSN(nn.Module):
    _snn_backend = "spikingjelly"
    def __init__(
        self,
        embed_dims:int=512,
        num_heads:int=8,
        mlp_ratios:int=4,
        depths:int=4,
        num_steps:int=4,
        attn_mode:str="direct_xor",
        max_length: int = 5000,
        input_size:Optional[int] = None,
        weight_file:Optional[Path] = None,
    ):
        super().__init__()
        self.depths = depths
        self.dim = embed_dims
        self.num_steps = num_steps

        self.encoder = nn.Conv1d(input_size, self.dim, kernel_size=1, stride=1)
        self.bn = nn.BatchNorm1d(self.dim)
        self.init_lif = DynamicPSN(parallel_only=True, channels=self.dim, conv_only=conv_only)

        blocks = nn.ModuleList(
            [
                MS_Block_Conv(
                    dim=embed_dims,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratios,
                    attn_mode=attn_mode,
                    layer=j,
                )
                for j in range(depths)
            ]
        )

        setattr(self, f"block", blocks)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x):
        functional.reset_net(self)
        # x: B, L, C
        x = self.encoder(x.transpose(-2, -1)).transpose(-2, -1) # B L C -> B L D
        x = self.bn(x.transpose(-2, -1)).transpose(-2, -1)
        x = self.init_lif(x) # B L D
        block = getattr(self, f"block")
        for blk in block:
            x, _ = blk(x)
        # B L D
        out = x
        return out, out.mean(dim=1)  # B L D, B D

    @property
    def output_size(self):
        return self.dim

    @property
    def hidden_size(self):
        return self.dim
