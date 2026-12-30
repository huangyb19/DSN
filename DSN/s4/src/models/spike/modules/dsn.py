import torch
import torch.nn as nn
import torch.nn.functional as F

import warnings

from einops import rearrange
from .ops.hgrn import chunk_hgrn, fused_recurrent_hgrn
from spikingjelly.activation_based import surrogate

try:
    from causal_conv1d import causal_conv1d_fn
    from causal_conv1d import causal_conv1d_update as causal_conv1d_update_cuda
except ImportError:
    causal_conv1d_fn = None
    causal_conv1d_update_cuda = None


class IntegerFireOperation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u_mem, min_value, max_value):
        ctx.min = min_value
        ctx.max = max_value
        ctx.save_for_backward(u_mem)
        return torch.round(torch.clamp(u_mem, min=min_value, max=max_value))
    
    @staticmethod
    def backward(ctx, grad_output):
        grad_input = grad_output.clone()
        u_mem, = ctx.saved_tensors
        grad_input[u_mem < ctx.min] = 0
        grad_input[u_mem > ctx.max] = 0
        return grad_input, None, None


class IntegerFireFunction(nn.Module):
    def __init__(self, min_value=0, max_value=4):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value
        self.integer_fire = IntegerFireOperation()

    def forward(self, u_mem):
        return self.integer_fire.apply(u_mem, self.min_value, self.max_value)


class DynamicDecay(nn.Module):
    def __init__(
        self, 
        parallel_only: bool, 
        channels: int, 
        expand_dim: int, 
        conv_only: bool,
        causal_conv_backend: str = 'torch'
    ):
        super().__init__()
        self.parallel_only = parallel_only
        self.channels = channels
        self.expand_dim = expand_dim
        self.d_conv = 4
        self.conv1d = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            bias=True,
            kernel_size=self.d_conv,
            groups=channels,
            padding=self.d_conv - 1,            # causal padding
        )
        if conv_only:
            self.channel_mixer = nn.Identity()
        else:
            self.channel_mixer = nn.Linear(channels, channels, bias=False)

        if causal_conv_backend not in ['cuda', 'torch']:
            raise ValueError(f"Invalid backend: {causal_conv_backend}, must be one of ['cuda', 'torch']")
        if causal_conv_backend == 'cuda':
            if causal_conv1d_fn is None:
                warnings.warn(
                    "The `causal_conv_backend` parameter is set to `cuda`, but `causal_conv1d_fn` is not available. "
                    "Switching to the Torch implementation instead. "
                    "Consider installing `causal_conv1d` to enable the CUDA backend.",
                )
                causal_conv_backend = 'torch'
        self.causal_conv_backend = causal_conv_backend
    
    def forward(self, x, conv_states=None, normalizer=0.25):
        if self.expand_dim == 1:
            x = x.transpose(-2, -1).contiguous()
            if self.causal_conv_backend == 'cuda':
                x, conv_states = self.causal_conv1d_cuda(x, conv_states)
            else:
                x, conv_states = self.causal_conv1d(x, conv_states)
            x = self.channel_mixer(x.transpose(-2, -1).contiguous())
        else:
            x = rearrange(x, 'b l (c d) -> (b d) c l', d=self.expand_dim).contiguous()
            if self.causal_conv_backend == 'cuda':
                x, conv_states = self.causal_conv1d_cuda(x, conv_states)
            else:
                x, conv_states = self.causal_conv1d(x, conv_states)
            x = self.channel_mixer(x.transpose(-2, -1).contiguous())
            x = rearrange(x, '(b d) l c -> b l (c d)', d=self.expand_dim).contiguous()
        
        alpha = F.logsigmoid(x) / normalizer
        return alpha, conv_states
    
    def causal_conv1d_cuda(self, x, conv_states):
        if conv_states == None or self.parallel_only:
            if not self.parallel_only:
                # for the inference prefill step, conv_states are saved for decode steps
                conv_states = nn.functional.pad(
                    x, (self.d_conv - x.shape[-1], 0)
                )
            # for the inference prefill step or disposable training/inference
            x = causal_conv1d_fn(
                x=x,
                weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
                bias=self.conv1d.bias,
                activation=None,
            )
        else:
            # for the inference decode step
            x = causal_conv1d_update_cuda(
                    x.squeeze(-1),
                    conv_states,
                    weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
                    bias=self.conv1d.bias,
                    activation=None,
                )
            x = x.unsqueeze(-1)
        
        return x, conv_states
    
    def causal_conv1d(self, x, conv_states):
        if conv_states == None or self.parallel_only:
            if not self.parallel_only:
                # for the inference prefill step, conv_states are saved for decode steps
                conv_states = nn.functional.pad(
                    x, (self.d_conv - x.shape[-1], 0)
                )
            # for the inference prefill step or disposable training/inference
            x = self.conv1d(x)
            if self.d_conv > 1:
                x = x[..., : 1 - self.d_conv]
        else:
            # for the inference decode step
            conv_states = torch.cat((conv_states, x), dim=-1)
            x = self.conv1d(conv_states)
            conv_states = conv_states[..., 1 :]
            x = x[..., -1].unsqueeze(-1)
            
        return x, conv_states
    

class DSN(nn.Module):
    def __init__(
        self, 
        parallel_only: bool,
        channels: int, 
        expand_dim: int = 1, 
        conv_only: bool = True, 
        fire_mode: str = 'integer',
        **kwargs
    ):
        super().__init__()
        self.parallel_only = parallel_only
        self.alpha_proj = DynamicDecay(
            parallel_only=parallel_only, 
            channels=channels,
            expand_dim=expand_dim,
            conv_only=conv_only
        )
        self.u_mem = None
        self.conv_states = None
        self.fire_mode = fire_mode
        if fire_mode == 'integer':
            self.surrogate_function = IntegerFireFunction()
        else:
            self.v_threshold = 1.0
            self.surrogate_function = surrogate.ATan()
        
        self.return_all = kwargs.get("return_all", False)
    
    def clear_cache(self):
        self.u_mem = None
        self.conv_states = None
    
    def forward(self, x: torch.Tensor, last_u_mem=None):
        # x: [B, T, D]
        alpha, self.conv_states = self.alpha_proj(x, conv_states=self.conv_states)

        initial_state = last_u_mem if last_u_mem is not None else self.u_mem
        
        if self.parallel_only:
            u_mem, _ = chunk_hgrn(
                x=(1 - torch.exp(alpha)) * x, 
                g=alpha, 
                initial_state=initial_state,
                output_final_state=True
            )
        else:
            u_mem, self.u_mem = fused_recurrent_hgrn(
                x=(1 - torch.exp(alpha)) * x, 
                g=alpha, 
                initial_state=initial_state, 
                output_final_state=True
            )

        if self.fire_mode == 'integer':
            spike = self.surrogate_function(u_mem)
        else:
            spike = self.surrogate_function(u_mem - self.v_threshold)
        
        if self.return_all:
            return x, u_mem, spike
        else:
            return spike


class DSNforSCifar(nn.Module):
    def __init__(
        self, 
        parallel_only: bool, 
        channels: int, 
        expand_dim: int
    ):
        super().__init__()
        self.neuron = DSN(parallel_only, channels, expand_dim, conv_only=True)
    
    def clear_cache(self):
        self.neuron.clear_cache()
    
    def spike_count(self, x):
        x_count = x.to(torch.int64).view(-1)
        counts = torch.bincount(x_count)
        firing_rate_single = 1 - counts[0] / torch.sum(counts)
        firing_rate_compound = torch.sum(torch.arange(0, len(counts)).to(counts.device) * counts) / ((len(counts) - 1) * torch.sum(counts))
        print(counts, firing_rate_single.item(), firing_rate_compound.item())
        
    def forward(self, x):
        x_shape = x.shape 
        if len(x_shape) == 4:
            x = rearrange(x, 't b c d -> b t (c d)').contiguous()
        else:
            x = rearrange(x, 't b d -> b t d').contiguous()
            
        x = self.neuron(x)
                
        if len(x_shape) == 4:
            x = rearrange(x, 'b t (c d) -> t b c d', d=x_shape[-1]).contiguous()
        else:
            x = rearrange(x, 'b t d -> t b d').contiguous()
        
        return x
    

class DSNforCifar(nn.Module):
    def __init__(
        self, 
        parallel_only: bool, 
        channels: int, 
        expand_dim: int
    ):
        super().__init__()
        self.neuron = DSN(parallel_only, channels, expand_dim, conv_only=True)
    
    def clear_cache(self):
        self.neuron.clear_cache()
        
    def forward(self, x):
        x_shape = x.shape
        if len(x_shape) == 5:
            x = rearrange(x, 't b c h w -> b t (c h w)').contiguous()
        else:
            x = rearrange(x, 't b d -> b t d').contiguous()
            
        x = self.neuron(x)
                
        if len(x_shape) == 5:
            x = rearrange(x, 'b t (c h w) -> t b c h w', h=x_shape[-2], w=x_shape[-1]).contiguous()
        else:
            x = rearrange(x, 'b t d -> t b d').contiguous()
        
        return x


class DSNforDVSCifar(nn.Module):
    def __init__(self, parallel_only: bool, channels: int, expand_dim: int):
        super().__init__()
        self.neuron = DSN(parallel_only, channels, expand_dim, conv_only=False)
    
    def clear_cache(self):
        self.neuron.clear_cache()
    
    def forward(self, x):
        x_shape = x.shape
        if len(x_shape) == 5:
            x = rearrange(x, 'b t c h w -> b t (c h w)').contiguous()
        else:
            x = rearrange(x, 'b t d -> b t d').contiguous()
        
        x = self.neuron(x)
        
        if len(x_shape) == 5:
            x = rearrange(x, 'b t (c h w) -> b t c h w', h=x_shape[-2], w=x_shape[-1]).contiguous()
        else:
            x = rearrange(x, 'b t d -> b t d').contiguous()
        
        return x


class DSNforSpikingSSM(nn.Module):
    def __init__(
        self, 
        parallel_only: bool, 
        channels: int, 
        expand_dim: int = 1,
        **kwargs
    ):
        super().__init__()
        self.neuron = DSN(parallel_only, channels, expand_dim, conv_only=True)
    
    def clear_cache(self):
        self.neuron.clear_cache()
        
    def forward(self, x):
        x = rearrange(x, 'b c l -> b l c').contiguous()
            
        x = self.neuron(x)
                
        x = rearrange(x, 'b l c -> b c l').contiguous()
        
        return x


class DSNforRL(nn.Module):
    def __init__(
        self, 
        channels: int, 
        parallel_only: bool = False, 
        expand_dim: int = 1,
        **kwargs
    ):
        super().__init__()
        self.neuron = DSN(parallel_only, channels, expand_dim, conv_only=True)
    
    def clear_cache(self):
        self.neuron.clear_cache()
        
    def forward(self, syn_func, pre_layer_output, current, volt, spike):
        # pre_layer_output: [B, D]
        current = syn_func(pre_layer_output).unsqueeze(1)  # [B, 1, D]
        volt = volt.unsqueeze(1)  # [B, 1, D]
        current, volt, spike = self.neuron(current, volt)
        current, volt, spike = current.squeeze(1), volt.squeeze(1), spike.squeeze(1) # [B, D]
        return current, volt, spike