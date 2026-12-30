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

tau = 2.0  # beta = 1 - 1/tau
detach_reset = True

try:
    from flashfftconv import FlashFFTConv # https://github.com/HazyResearch/flash-fft-conv
    FLASH_FFT_FLAG = True
except:
    FLASH_FFT_FLAG = False

def transform_tensor(input_tensor):
    # 获取输入tensor的维度
    T, B, L, D = input_tensor.shape
    # 先交换 B 和 L 维度，得到形状 [T, L, B, D]
    transposed_tensor = input_tensor.transpose(1, 2)
    # 将 T 和 L 维度融合，得到形状 [T*L, B, D]
    output_tensor = transposed_tensor.reshape(T * L, B, D)
    return output_tensor

import torch

def reverse_transform_tensor(input_tensor, T=4):
    # 获取输入tensor的当前维度
    TL, B, D = input_tensor.shape
    L = int(TL / T)
    # 先将tensor reshape为 [T, L, B, D]
    reshaped_tensor = input_tensor.view(T, L, B, D)
    # 再将 B 和 L 维度交换，恢复为 [T, B, L, D]
    output_tensor = reshaped_tensor.transpose(1, 2)
    return output_tensor

class ParallelResonateFire(LIFNode):
    def __init__(self, channels, tau: float = 2., decay_input: bool = False, v_threshold: float = 1.,
                 v_reset: float = None, surrogate_function: Callable = surrogate.ATan(),
                 detach_reset: bool = False, step_mode='m', backend='torch',
                 store_v_seq: bool = False, fr_scale: float = 1., dt_min=0.1, dt_max=0.001, use_flash_fft= False,
                 **kwargs):

        assert isinstance(tau, float) and tau > 1.
        assert v_reset == None
        assert channels != None
        if use_flash_fft:
            assert FLASH_FFT_FLAG == True

        step_mode = 'm'
        backend = 'torch'

        super().__init__(tau, decay_input, v_threshold, v_reset,
                         surrogate_function, detach_reset, step_mode, backend, store_v_seq, )
        # self.fr_scale = fr_scale
        # self.channels = channels
        self.use_flash_fft = use_flash_fft
        if self.use_flash_fft:
            self.flash_fft = FlashFFTConv(32768, dtype=torch.bfloat16)  # generally more stable!

        max_phase = 2 * torch.pi

        log_dt = torch.rand(channels) * (
                math.log(dt_max) - math.log(dt_min)
        ) + math.log(dt_min)

        u2 = torch.rand(channels)  # uniform distribution
        theta_log = torch.log(max_phase * u2 / fr_scale)

        self.register("log_dt", log_dt, 0.001)
        self.register("theta_log", theta_log, 0.001)

    def forward(self, x):
        # print("inner_x shape: ", x.shape)
        # if self.training:
        s_seq = self.parallelization_step(x)
        # else:
        # sequential_step
        return s_seq

    @staticmethod
    @torch.jit.script
    def sequential_step(x: torch.Tensor, v, delta, tau, theta, v_threshold):
        # the input without T dimension
        v = torch.exp(delta * (-1 / tau + 1j * theta)) * v + delta * x
        spike = heaviside(v.real - v_threshold)
        return spike, v

    def parallelization_step(self, x):
        dt = torch.exp(self.log_dt)
        theta = torch.exp(self.theta_log)

        beta = torch.exp(dt * (-1 / self.tau + 1j * theta))
        input_beta = dt

        time_step = x.shape[0]
        x_seq = x
        kernel = self.scan_kernel(beta=beta, input_beta=input_beta, timestep=time_step)
        u_seq = self.charge(kernel=kernel, input_seq=x_seq)

        s_seq = self.surrogate_function(u_seq.real - self.v_threshold)
        return s_seq

    def charge(self, kernel, input_seq):
        T, D = kernel.shape

        if len(input_seq.shape) == 3:
            kernel_expand = kernel.squeeze().view(T, 1, D).contiguous()
            # kernel_expand_dendr = kernel_dendr.squeeze().view(T, 1, D).contiguous()
        elif len(input_seq.shape) == 4:
            kernel_expand = kernel.squeeze().view(T, 1, D, 1).contiguous()
            # kernel_expand_dendr = kernel_dendr.squeeze().view(T, 1, D, 1).contiguous()
        else:
            raise NotImplementedError

        if self.use_flash_fft:
            x = input_seq.permute(1, 2, 0).contiguous().to(dtype=torch.bfloat16)  # (L B H) -> (B H L)
            k = kernel.T.to(dtype=torch.float32)
            u_seq = self.flash_fft(x, k).permute(2, 0, 1).contiguous().to(dtype=torch.float32)
        else:
            u_seq = self.conv_op(kernel_expand, input_seq, T)
        return u_seq

    @staticmethod
    @torch.jit.script  # error when complex kernel
    def conv_op(kernel_expand: torch.Tensor, input_seq: torch.Tensor, T: int) -> torch.Tensor:
        output_fft = torch.fft.ifft(
            torch.fft.fft(kernel_expand, n=2 * T, dim=0)
            * torch.fft.fft(input_seq, n=2 * T, dim=0)
            ,
            n=2 * T, dim=0)
        u_seq = output_fft[:T]
        return u_seq.real

    @staticmethod
    # @torch.jit.script
    def scan_kernel(beta: torch.Tensor, input_beta: torch.Tensor, timestep: int):
        K = beta.unsqueeze(-1) ** torch.arange(timestep, device=beta.device)  # (D L)
        B = input_beta.unsqueeze(-1)  # (D, 1)
        return (K * B).T

    def register(self, name, tensor, lr=None):
        """Register a tensor with a configurable learning rate and 0 weight decay"""
        if lr == 0.0:
            self.register_buffer(name, tensor)
        else:
            self.register_parameter(name, nn.Parameter(tensor))

            optim = {"weight_decay": 0.0}
            if lr is not None: optim["lr"] = lr
            setattr(getattr(self, name), "_optim", optim)

class ConvPE(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000, num_steps=4):

        super().__init__()
        self.T = num_steps
        self.rpe_conv = nn.Conv1d(
            d_model, d_model, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.rpe_bn = nn.BatchNorm1d(d_model)
        self.rpe_lif = ParallelResonateFire(channels=d_model, tau = tau, detach_reset=detach_reset, surrogate_function=surrogate.ATan())
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        T, B, L, _ = x.shape  # x: T, B, L, D
        x = x.flatten(0, 1)  # TB, L, D
        x = x.transpose(0, 1) # L, TB, D
        # x: L, TB, D
        L, TB, D = x.shape
        x_feat = x.permute(1, 2, 0)  # TB, D, L
        # print(x_feat.shape)
        x_feat = self.rpe_conv(x_feat)  # TB, D, L
        x_feat = (
            self.rpe_bn(x_feat).reshape(self.T, int(TB / self.T), D, L).contiguous()
        )  # T, B, D, L

        x_feat = x_feat.transpose(-2, -1) # T, B, L, D
        x_feat = transform_tensor(x_feat) # TL, B, D
        x_feat = self.rpe_lif(x_feat)
        x_feat = reverse_transform_tensor(x_feat) # T, B, L, D
        x_feat = x_feat.transpose(-2, -1) # T, B, D ,L

        x_feat = x_feat.flatten(0, 1)  # TB, D, L
        x_feat = self.dropout(x_feat)  # TB, D, L
        x_feat = x_feat.permute(2, 0, 1)  # L, TB, D
        x = x + x_feat # L, TB, D
        x = x.transpose(0, 1) # TB, L, D
        x = x.reshape(T, B, L, -1) # T, B, L, D
        return x

class ConvEncoder(nn.Module):
    def __init__(self, output_size: int, input_size: int, kernel_size: int = 3):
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
        self.lif = ParallelResonateFire(channels=input_size, tau = tau, detach_reset=detach_reset, surrogate_function=surrogate.ATan())
        
    def forward(self, inputs: torch.Tensor):
        # inputs: B, L, D
        inputs = inputs.permute(0, 2, 1).unsqueeze(1) # B, 1, D, L
        enc = self.encoder(inputs) # B, T, D, L
        enc = enc.permute(1, 0, 2, 3)  # T, B, D, L
        # # original
        # spks = self.lif(enc) # T, B, D, L
        enc = enc.transpose(-2, -1) # T, B, L, D
        enc = transform_tensor(enc) # TL, B, D
        # print(enc.shape)
        spks = self.lif(enc) # TL, B, D
        spks = reverse_transform_tensor(spks) # T, B, L, D
        spks = spks.transpose(-2, -1) # T, B, D, L
        return spks

class SSA(nn.Module):
    def __init__(self, length, tau, common_thr, dim, heads=8, qkv_bias=False, qk_scale=0.25):
        super().__init__()
        assert dim % heads == 0, f"dim {dim} should be divided by num_heads {heads}."

        self.dim = dim
        self.heads = heads
        self.qk_scale = qk_scale

        self.q_m = nn.Linear(dim, dim)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = ParallelResonateFire(channels=dim, tau = tau, detach_reset=detach_reset, surrogate_function=surrogate.ATan())

        self.k_m = nn.Linear(dim, dim)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = ParallelResonateFire(channels=dim, tau = tau, detach_reset=detach_reset, surrogate_function=surrogate.ATan())

        self.v_m = nn.Linear(dim, dim)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = ParallelResonateFire(channels=dim, tau = tau, detach_reset=detach_reset, surrogate_function=surrogate.ATan())

        self.attn_lif = LIFNode(tau=tau, detach_reset=detach_reset, surrogate_function=surrogate.ATan(), v_threshold=common_thr/2, step_mode="m")

        self.last_m = nn.Linear(dim, dim)
        self.last_bn = nn.BatchNorm1d(dim)
        self.last_lif = ParallelResonateFire(channels=dim, tau = tau, detach_reset=detach_reset, surrogate_function=surrogate.ATan())

    def forward(self, x):
        # x = x.transpose(0, 1)

        T, B, L, D = x.shape
        x_for_qkv = x.flatten(0, 1) # TB L D
        q_m_out = self.q_m(x_for_qkv) # TB L D
        q_m_out = self.q_bn(q_m_out.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, L, D).contiguous()
        q_m_out = transform_tensor(q_m_out)
        q_m_out = self.q_lif(q_m_out)
        q_m_out = reverse_transform_tensor(q_m_out)
        q = q_m_out.reshape(T, B, L, self.heads, D // self.heads).permute(0, 1, 3, 2, 4).contiguous()

        k_m_out = self.k_m(x_for_qkv)
        k_m_out = self.k_bn(k_m_out.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, L, D).contiguous()
        k_m_out = transform_tensor(k_m_out)
        k_m_out = self.k_lif(k_m_out)
        k_m_out = reverse_transform_tensor(k_m_out)
        k = k_m_out.reshape(T, B, L, self.heads, D // self.heads).permute(0, 1, 3, 2, 4).contiguous()
        
        v_m_out = self.v_m(x_for_qkv)
        
        v_m_out = self.v_bn(v_m_out.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, L, D).contiguous()
        v_m_out = transform_tensor(v_m_out)
        v_m_out = self.v_lif(v_m_out)
        v_m_out = reverse_transform_tensor(v_m_out)
        v = v_m_out.reshape(T, B, L, self.heads, D // self.heads).permute(0, 1, 3, 2, 4).contiguous()

        attn = (q @ k.transpose(-2, -1)) * self.qk_scale
        x = attn @ v  # x_shape: T * B * heads * L * D//heads

        x = x.transpose(2, 3).reshape(T, B, L, D).contiguous()
        x = self.attn_lif(x)
        x = x.flatten(0, 1)
        x = self.last_m(x)
        x = self.last_bn(x.transpose(-1, -2)).transpose(-1, -2)
        x = x.reshape(T, B, L, D).contiguous()
        x = transform_tensor(x)
        x = self.last_lif(x)
        x = reverse_transform_tensor(x)
        return x

class MLP(nn.Module):
    def __init__(self, length, tau, common_thr, in_features, hidden_features=None, out_features=None):
        super().__init__()
        # self.length = length
        out_features = out_features or in_features
        hidden_features = hidden_features
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.bn1 = nn.BatchNorm1d(hidden_features)
        self.lif1 = ParallelResonateFire(channels=hidden_features, tau = tau, detach_reset=detach_reset, surrogate_function=surrogate.ATan())

        self.fc2 = nn.Linear(hidden_features, out_features)
        self.bn2 = nn.BatchNorm1d(out_features)
        self.lif2 = ParallelResonateFire(channels=out_features, tau = tau, detach_reset=detach_reset, surrogate_function=surrogate.ATan())

    def forward(self, x):
        T, B, L, D = x.shape
        x = x.flatten(0, 1) # TB L D
        x = self.fc1(x) # TB L H
        x = self.bn1(x.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, L, self.hidden_features).contiguous()
        x = transform_tensor(x)
        x = self.lif1(x)
        x = reverse_transform_tensor(x)
        x = x.flatten(0, 1) # TB L H
        x = self.fc2(x) # TB L D
        x = self.bn2(x.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, L, D).contiguous()
        x = transform_tensor(x)
        x = self.lif2(x)
        x = reverse_transform_tensor(x)
        return x

class Block(nn.Module):
    def __init__(self, length, tau, common_thr, dim, d_ff, heads=8, qkv_bias=False, qk_scale=0.125):
        super().__init__()
        self.attn = SSA(length=length, tau=tau, common_thr=common_thr, dim=dim, heads=heads, qkv_bias=qkv_bias, qk_scale=qk_scale)
        self.mlp = MLP(length=length, tau=tau, common_thr=common_thr, in_features=dim, hidden_features=d_ff)

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x

@NETWORKS.register_module("Spikformer_YL")
class Spikformer_YL(nn.Module):
    def __init__(
            self,
            dim: int,
            d_ff: Optional[int] = None,
            num_pe_neuron: int = 10,
            pe_type: str="none",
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
        super(Spikformer_YL, self).__init__()
        self.dim = dim
        self.d_ff = d_ff or dim * 4
        self.T = num_steps
        self.depths = depths
        self.pe_type = pe_type
        self.pe_mode = pe_mode
        self.num_pe_neuron = num_pe_neuron

        self.temporal_encoder = ConvEncoder(num_steps, input_size=input_size)
        self.pe = ConvPE(d_model=input_size)
        
        self.encoder = nn.Linear(input_size, dim)
        self.init_lif = ParallelResonateFire(channels=dim, tau = tau, detach_reset=detach_reset, surrogate_function=surrogate.ATan())

        self.blocks = nn.ModuleList([Block(
            length=max_length, tau=tau, common_thr=common_thr, dim=dim, d_ff=self.d_ff, heads=heads, qkv_bias=qkv_bias, qk_scale=qk_scale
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

        x = self.temporal_encoder(x) # B L C -> T B C L
        x = x.transpose(-2, -1) # T B L C
        if self.pe_type != "none":
            # print(x.shape)
            x = self.pe(x) # T B L C'
        T, B, L, _ = x.shape
        
        x = self.encoder(x.flatten(0, 1)).reshape(T, B, L, -1) # T B L D
        x = transform_tensor(x) # TL B D
        # print(x.shape)
        x = self.init_lif(x)
        x = reverse_transform_tensor(x)
        D = x.shape[-1]

        for i, blk in enumerate(self.blocks):
            x = blk(x) # T B L D
        # print("x.shape: ", x.shape)
        out = x.mean(0)
        return out, out.mean(dim=1) # B L D, B D
    
    @property
    def output_size(self):
        return self.dim
    
    @property
    def hidden_size(self):
        return self.dim