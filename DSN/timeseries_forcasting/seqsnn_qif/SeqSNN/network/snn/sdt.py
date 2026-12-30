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


class ConvEncoder(nn.Module):
    def __init__(self, output_size: int, kernel_size: int = 3, spike_mode="lif"):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=output_size,
                kernel_size=(1, kernel_size),
                stride=1,
                padding=(0, kernel_size // 2),
            ),
            nn.BatchNorm2d(output_size),
        )

        if spike_mode == "lif":
            self.lif = MultiStepLIFNode(
                tau=2.0, detach_reset=True, backend="torch"
            )
        elif spike_mode == "plif":
            self.lif = MultiStepParametricLIFNode(
                init_tau=2.0, detach_reset=True, backend="torch"
            )
        elif spike_mode == "qlif":
            self.lif = Q_IFNode(
                tau=2.0,
                detach_reset=True,
                surrogate_function=surrogate.Quant()
            )

    def forward(self, inputs: torch.Tensor):
        # inputs: B, L, C
        inputs = inputs.permute(0, 2, 1).unsqueeze(1)  # B, 1, C, L
        enc = self.encoder(inputs)  # B, T, C, L
        enc = enc.permute(1, 0, 2, 3)  # T, B, C, L
        spks = self.lif(enc)  # T, B, C, L
        return spks


class MS_MLP_Conv(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        drop=0.0,
        spike_mode="lif",
        layer=0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.res = in_features == hidden_features
        self.fc1_conv = nn.Conv1d(in_features, hidden_features, kernel_size=1, stride=1)
        self.fc1_bn = nn.BatchNorm1d(hidden_features)
        if spike_mode == "lif":
            self.fc1_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend="torch")
        elif spike_mode == "plif":
            self.fc1_lif = MultiStepParametricLIFNode(
                init_tau=2.0, detach_reset=True, backend="torch"
            )
        elif spike_mode == "qlif":
            self.fc1_lif = Q_IFNode(
                tau=2.0,
                detach_reset=True,
                surrogate_function=surrogate.Quant()
            )

        self.fc2_conv = nn.Conv1d(
            hidden_features, out_features, kernel_size=1, stride=1
        )
        self.fc2_bn = nn.BatchNorm1d(out_features)
        if spike_mode == "lif":
            self.fc2_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend="torch")
        elif spike_mode == "plif":
            self.fc2_lif = MultiStepParametricLIFNode(
                init_tau=2.0, detach_reset=True, backend="torch"
            )
        elif spike_mode == "qlif":
            self.fc2_lif = Q_IFNode(
                tau=2.0,
                detach_reset=True,
                surrogate_function=surrogate.Quant()
            )

        self.c_hidden = hidden_features
        self.c_output = out_features
        self.layer = layer

    def forward(self, x):
        T, B, C, N = x.shape
        identity = x # T B C N

        x = self.fc1_lif(x)
        x = self.fc1_conv(x.flatten(0, 1)) # TB C N
        x = self.fc1_bn(x).reshape(T, B, self.c_hidden, N).contiguous()
        if self.res:
            x = identity + x
            identity = x
        x = self.fc2_lif(x)
        x = self.fc2_conv(x.flatten(0, 1))
        x = self.fc2_bn(x).reshape(T, B, C, N).contiguous()

        x = x + identity # T B C N
        return x


class MS_SSA_Conv(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        mode="direct_xor",
        spike_mode="lif",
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
        if spike_mode == "lif":
            self.q_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend="torch")
        elif spike_mode == "plif":
            self.q_lif = MultiStepParametricLIFNode(
                init_tau=2.0, detach_reset=True, backend="torch"
            )
        elif spike_mode == "qlif":
            self.q_lif = Q_IFNode(
                tau=2.0,
                detach_reset=True,
                surrogate_function=surrogate.Quant()
            )

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.k_bn = nn.BatchNorm1d(dim)
        if spike_mode == "lif":
            self.k_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend="torch")
        elif spike_mode == "plif":
            self.k_lif = MultiStepParametricLIFNode(
                init_tau=2.0, detach_reset=True, backend="torch"
            )
        elif spike_mode == "qlif":
            self.k_lif = Q_IFNode(
                tau=2.0,
                detach_reset=True,
                surrogate_function=surrogate.Quant()
            )

        self.v_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.v_bn = nn.BatchNorm1d(dim)
        if spike_mode == "lif":
            self.v_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend="torch")
        elif spike_mode == "plif":
            self.v_lif = MultiStepParametricLIFNode(
                init_tau=2.0, detach_reset=True, backend="torch"
            )
        elif spike_mode == "qlif":
            self.v_lif = Q_IFNode(
                tau=2.0,
                detach_reset=True,
                surrogate_function=surrogate.Quant()
            )

        if spike_mode == "lif":
            self.attn_lif = MultiStepLIFNode(
                tau=2.0, v_threshold=0.5, detach_reset=True, backend="torch"
            )
        elif spike_mode == "plif":
            self.attn_lif = MultiStepParametricLIFNode(
                init_tau=2.0, v_threshold=0.5, detach_reset=True, backend="torch"
            )
        elif spike_mode == "qlif":
            self.attn_lif = Q_IFNode(
                tau=2.0,
                detach_reset=True,
                surrogate_function=surrogate.Quant()
            )

        # self.talking_heads = nn.Conv1d(
        #     num_heads, num_heads, kernel_size=1, stride=1, bias=False
        # )
        if spike_mode == "lif":
            self.talking_heads_lif = MultiStepLIFNode(
                tau=2.0, v_threshold=0.5, detach_reset=True, backend="torch"
            )
        elif spike_mode == "plif":
            self.talking_heads_lif = MultiStepParametricLIFNode(
                init_tau=2.0, v_threshold=0.5, detach_reset=True, backend="torch"
            )
        elif spike_mode == "qlif":
            self.talking_heads_lif = Q_IFNode(
                tau=2.0,
                detach_reset=True,
                surrogate_function=surrogate.Quant()
            )

        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm1d(dim)

        if spike_mode == "lif":
            self.shortcut_lif = MultiStepLIFNode(
                tau=2.0, detach_reset=True, backend="torch"
            )
        elif spike_mode == "plif":
            self.shortcut_lif = MultiStepParametricLIFNode(
                init_tau=2.0, detach_reset=True, backend="torch"
            )
        elif spike_mode == "qlif":
            self.shortcut_lif = Q_IFNode(
                tau=2.0,
                detach_reset=True,
                surrogate_function=surrogate.Quant()
            )

        self.mode = mode
        self.layer = layer

    def forward(self, x):
        T, B, C, N = x.shape
        identity = x
        x = self.shortcut_lif(x)

        x_for_qkv = x.flatten(0, 1) # TB, C, N
        q_conv_out = self.q_conv(x_for_qkv) # TB, C, N
        q_conv_out = self.q_bn(q_conv_out).reshape(T, B, C, N).contiguous()
        q_conv_out = self.q_lif(q_conv_out) # T, B, C, N

        q = (
            q_conv_out.transpose(-1, -2) # T, B, N, C
            .reshape(T, B, N, self.num_heads, C // self.num_heads) # T, B, N, head, C//head
            .permute(0, 1, 3, 2, 4)  # T, B, head, N, C//head
            .contiguous()
        )

        k_conv_out = self.k_conv(x_for_qkv)
        k_conv_out = self.k_bn(k_conv_out).reshape(T, B, C,N).contiguous()
        k_conv_out = self.k_lif(k_conv_out)

        k = (
            k_conv_out.transpose(-1, -2)
            .reshape(T, B, N, self.num_heads, C // self.num_heads)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )

        v_conv_out = self.v_conv(x_for_qkv)
        v_conv_out = self.v_bn(v_conv_out).reshape(T, B, C, N).contiguous()
        v_conv_out = self.v_lif(v_conv_out)
        
        v = (
            v_conv_out.transpose(-1, -2)
            .reshape(T, B, N, self.num_heads, C // self.num_heads)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        ) # T B head N C//head

        kv = k.mul(v) # kv: # T B head N C//head
        
        kv = kv.sum(dim=-2, keepdim=True) 
        kv = self.talking_heads_lif(kv)
        
        x = q.mul(kv) # kv: # T B head N C//head

        x = x.transpose(3, 4).reshape(T, B, C, N).contiguous() # T B C N
        x = (
            self.proj_bn(self.proj_conv(x.flatten(0, 1))) # TB C N
            .reshape(T, B, C, N) # T B C N
            .contiguous()
        )

        x = x + identity # T B C N
        return x, v

class MS_Block_Conv(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        attn_mode="direct_xor",
        spike_mode="lif",
        layer=0,
    ):
        super().__init__()
        self.attn = MS_SSA_Conv(
            dim=dim,
            num_heads=num_heads,
            mode=attn_mode,
            spike_mode=spike_mode,
            layer=layer,
        )
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MS_MLP_Conv(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            spike_mode=spike_mode,
            layer=layer,
        )

    def forward(self, x):
        x_attn, attn = self.attn(x)
        x = self.mlp(x_attn)
        return x, attn


@NETWORKS.register_module("SDT_V1")
class SDT_V1(nn.Module):
    _snn_backend = "spikingjelly"
    def __init__(
        self,
        embed_dims:int=512,
        num_heads:int=8,
        mlp_ratios:int=4,
        depths:int=4,
        num_steps:int=4,
        attn_mode:str="direct_xor",
        spike_mode:str="qlif",
        max_length: int = 5000,
        input_size:Optional[int] = None,
        weight_file:Optional[Path] = None,
    ):
        super().__init__()
        self.depths = depths
        self.dim = embed_dims
        self.num_steps = num_steps
        self.temporal_encoder = ConvEncoder(self.num_steps, spike_mode=spike_mode)

        self.encoder = nn.Conv1d(input_size, self.dim, kernel_size=1, stride=1)
        self.bn = nn.BatchNorm1d(self.dim)
        if spike_mode == "lif":
            self.init_lif = MultiStepLIFNode(
                tau=2.0, detach_reset=True, backend="torch"
            )
        elif spike_mode == "plif":
            self.init_lif = MultiStepParametricLIFNode(
                init_tau=2.0, detach_reset=True, backend="torch"
            )
        elif spike_mode == "qlif":
            self.init_lif = Q_IFNode(
                tau=2.0,
                detach_reset=True,
                surrogate_function=surrogate.Quant()
            )

        blocks = nn.ModuleList(
            [
                MS_Block_Conv(
                    dim=embed_dims,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratios,
                    attn_mode=attn_mode,
                    spike_mode=spike_mode,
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
        # x: B, N(L), D
        x = self.temporal_encoder(x)  # B N D -> T B D N
        T, B, _, N = x.shape
        x = self.encoder(x.flatten(0, 1)) # TB D N -> TB C N
        x = self.bn(x)
        x = x.reshape(T, B, -1, N) # TB C N->T B C N
        x = self.init_lif(x) # T B C N
        block = getattr(self, f"block")
        for blk in block:
            x, _ = blk(x)
        # T B C N
        out = x.mean(0).transpose(-2, -1) # T B C N -> B N C
        return out, out.mean(dim=1)  # B N C, B C

    @property
    def output_size(self):
        return self.dim

    @property
    def hidden_size(self):
        return self.dim
