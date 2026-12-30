import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange

from spikingjelly.activation_based import surrogate

class qtrick(torch.autograd.Function):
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


class Qtrick(nn.Module):
    def __init__(self, min_value=0, max_value=4):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value
        self.qtrick = qtrick()

    def forward(self, u_mem):
        return self.qtrick.apply(u_mem, self.min_value, self.max_value)


############### LIF without reset ##################################
class LIFNoReset(nn.Module):
    # 去掉reset的plain if
    def __init__(self, tau: float, surrogate_function: surrogate.SurrogateFunctionBase):
        super().__init__()
        self.surrogate_function = surrogate_function
        self.v_th = 1.
        self.tau = tau

    @staticmethod
    @torch.jit.script
    def pre_forward(x_seq: torch.Tensor, tau: float):
        decay_a = 1. - 1. / tau
        decay_b = 1. / tau
        h_t = torch.zeros_like(x_seq[0])
        h_seq = []
        for t in range(x_seq.shape[0]):
            h_t = decay_a * h_t + decay_b * x_seq[t]
            h_seq.append(h_t)

        return torch.stack(h_seq)

    def forward(self, x_seq: torch.Tensor):
        # x_seq.shape = [T, N, *]
        h_seq = self.pre_forward(x_seq, self.tau)
        spike = self.surrogate_function(h_seq - self.v_th)
        return spike


class PLIFNoReset(nn.Module):
    def __init__(self, tau: float, surrogate_function: surrogate.SurrogateFunctionBase):
        super().__init__()
        self.surrogate_function = surrogate_function
        self.v_th = 1.
        self.init_tau = tau
        init_w = - math.log(self.init_tau - 1.)
        self.w = nn.Parameter(torch.as_tensor(init_w))
    
    def forward(self, x_seq: torch.Tensor):
        # x_seq.shape = [T, N, *]
        h_t = torch.zeros_like(x_seq[0])
        spike_t = torch.zeros_like(x_seq[0])
        spike_seq = []
        for t in range(x_seq.shape[0]):
            h_t = (1 - self.w.sigmoid()) * h_t + self.w.sigmoid() * x_seq[t]
            spike_t = self.surrogate_function(h_t)
            spike_seq.append(spike_t)
        return torch.stack(spike_seq)


class LIFQtrick(nn.Module):
    # 加上Qtrick的soft reset if
    def __init__(self, tau: float = 2.0):
        super().__init__()
        self.surrogate_function = Qtrick()
        self.v_th = 1.
        self.tau = tau
        self.decay_a = 1. - 1. / self.tau
        self.decay_b = 1. / self.tau

    def forward(self, x_seq: torch.Tensor):
        # x_seq.shape = [T, N, *]
        h_t = torch.zeros_like(x_seq[0])
        spike_t = torch.zeros_like(x_seq[0])
        spike_seq = []
        for t in range(x_seq.shape[0]):
            h_t = self.decay_a * h_t + self.decay_b * x_seq[t]
            spike_t = self.surrogate_function(h_t)
            spike_seq.append(spike_t)
            h_t = h_t - spike_t.clone() * self.v_th
        return torch.stack(spike_seq)


class PLIFQtrick(nn.Module):
    # 加上Qtrick的soft reset if
    def __init__(self, tau: float = 2.0):
        super().__init__()
        self.surrogate_function = Qtrick()
        self.v_th = 1.
        self.init_tau = tau
        init_w = - math.log(self.init_tau - 1.)
        self.w = nn.Parameter(torch.as_tensor(init_w))

    def forward(self, x_seq: torch.Tensor):
        # x_seq.shape = [T, N, *]
        h_t = torch.zeros_like(x_seq[0])
        spike_t = torch.zeros_like(x_seq[0])
        spike_seq = []
        for t in range(x_seq.shape[0]):
            h_t = (1 - self.w.sigmoid()) * h_t + self.w.sigmoid() * x_seq[t]
            spike_t = self.surrogate_function(h_t)
            spike_seq.append(spike_t)
            h_t = h_t - spike_t.clone() * self.v_th
        return torch.stack(spike_seq)


####################### PSN #########################
class PSN(nn.Module):
    def __init__(self, T: int, surrogate_function: surrogate.SurrogateFunctionBase):
        super().__init__()
        self.surrogate_function = surrogate_function
        # self.surrogate_function = Qtrick()
        self.fc = nn.Linear(T, T)
        nn.init.constant_(self.fc.bias, -1)

    def forward(self, x_seq: torch.Tensor):
        # x_seq.shape = [T, N, *]
        h_seq = torch.addmm(self.fc.bias.unsqueeze(1), self.fc.weight, x_seq.flatten(1))
        spike = self.surrogate_function(h_seq)
        return spike.view(x_seq.shape)

# with reset
class PSNReset(nn.Module):
    def __init__(self, T: int, surrogate_function: surrogate.SurrogateFunctionBase):
        super().__init__()
        self.surrogate_function = surrogate_function
        self.fc = nn.Linear(T, T)
        nn.init.constant_(self.fc.bias, -1)
        
    def forward(self, x_seq: torch.Tensor):
        # x_seq.shape = [T, N, *]
        x = x_seq.flatten(1)
        h_seq = torch.zeros_like(x, device=x.device)
        spike = torch.zeros_like(x, device=x.device)
        spike_mask = torch.zeros_like(x, device=x.device)
        zero_mask = torch.zeros_like(x, device=x.device)

        for t in range(x.shape[0]):
            spike_mask[t, :] = 1
            h_seq[t, :] = torch.sum(self.fc.weight[t, :].unsqueeze(1) * x * spike_mask.clone(), dim=0)
            h_seq[t, :] = torch.sum(self.fc.weight[t, :].unsqueeze(1) * x, dim=0)
            spike[t, :] = self.surrogate_function(h_seq[t, :] + self.fc.bias[t])
            zero_mask = (spike[t, :].clone() == 0)  
            spike_mask[:, zero_mask.clone()] = 0
        #     print(spike[t, :])
        
        # print(spike)
        
        return spike.view(x_seq.shape)


# class PSNReset(nn.Module):
#     def __init__(self, T: int, surrogate_function: surrogate.SurrogateFunctionBase):
#         super().__init__()
#         self.surrogate_function = surrogate_function
#         self.fc = nn.Linear(T, T)
#         nn.init.constant_(self.fc.bias, -1)
        
#     def forward(self, x_seq: torch.Tensor):
#         # x_seq.shape = [T, N, *]
#         x = x_seq.flatten(1)
#         h_seq = torch.zeros_like(x, device=x.device)
#         spike = torch.zeros_like(x, device=x.device)

#         for t in range(x.shape[0]):
#             h_seq[t, :] = torch.sum(self.fc.weight[t, :].unsqueeze(1) * x, dim=0)
#             spike[t, :] = self.surrogate_function(h_seq[t, :] + self.fc.bias[t])
        
#         return spike.view(x_seq.shape)



##################### masked PSN (P-order)###############################
class DecayPorderMaskedLinear(nn.Linear):
    def __init__(self, P: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.P = P
        mask1 = torch.ones_like(self.weight.data)
        mask0 = torch.tril(mask1) * torch.triu(mask1, -(P - 1))
        self.register_buffer('mask0', mask0)
        self.register_buffer('mask1', mask1)
        # self.k = 0.
        self.k = 1.
        # k should be set as epoch / (epochs - 1)
    
    def update_k(self, epoch, epochs):
        mk = epoch / (epochs - 1)
        self.k = min(mk * 8, 1.)

    @staticmethod
    @torch.jit.script
    def gen_mask(k: float, mask0: torch.Tensor, mask1: torch.Tensor):
        return k * mask0 + (1. - k) * mask1

    @staticmethod
    @torch.jit.script
    def gen_masked_weight(weight: torch.Tensor, k: float, mask0: torch.Tensor, mask1: torch.Tensor):
        return weight * (k * mask0 + (1. - k) * mask1)

    def masked_weight(self):
        return self.gen_masked_weight(self.weight, self.k, self.mask0, self.mask1)

    def forward(self, x: torch.Tensor):
        return F.linear(x, self.weight * self.gen_mask(self.k, self.mask0, self.mask1), self.bias)


class PorderMaskedPSN(nn.Module):
    def __init__(self, T: int, surrogate_function: surrogate.SurrogateFunctionBase, P: int):
        super().__init__()
        self.surrogate_function = surrogate_function
        self.fc = DecayPorderMaskedLinear(P, T, T)
        nn.init.constant_(self.fc.bias, -1)

    def forward(self, x_seq: torch.Tensor):
        # x_seq.shape = [T, N, *]
        h_seq = torch.addmm(self.fc.bias.unsqueeze(1), self.fc.masked_weight(), x_seq.flatten(1))
        spike = self.surrogate_function(h_seq)
        return spike.view(x_seq.shape)


############################ Masked sliding PSN ###############################
class MaskedSlidingPSN(nn.Module):
    def __init__(self, order: int, surrogate_function, exp_init: bool, backend='conv'):
        super().__init__()
        self.order = order
        self.backend = backend
        if self.backend == 'gemm':
            if exp_init:
                weight = torch.ones([order])
                for i in range(order - 2, -1, -1):
                    weight[i] = weight[i + 1] / 2.

                self.weight = nn.Parameter(weight)
            else:
                self.weight = torch.ones([1, order])
                nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
                self.weight = nn.Parameter(self.weight[0])

            self.threshold = nn.Parameter(torch.as_tensor(-1.))
            self.surrogate_function = surrogate_function

        elif self.backend == 'conv':
            self.weight = torch.zeros([1, 1, order])
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
            self.weight = nn.Parameter(self.weight)
            self.threshold = nn.Parameter(torch.as_tensor(1.))
            self.surrogate_function = surrogate_function
    
    def gen_gemm_weight(self, T: int):
        weight = torch.zeros([T, T], device=self.weight.device)
        for i in range(T):
            end = i + 1
            start = max(0, i + 1 - self.order)
            length = min(end - start, self.order)
            weight[i][start: end] = self.weight[self.order - length: self.order]

        return weight

    def forward(self, x_seq: torch.Tensor):
        # print(x_seq.shape)
        if self.backend == 'gemm':
            weight = self.gen_gemm_weight(x_seq.shape[0])
            h_seq = torch.addmm(self.threshold, weight, x_seq.flatten(1)).view(x_seq.shape)
            # print(f'gemm: {h_seq.shape}')
            return self.surrogate_function(h_seq)

        elif self.backend == 'conv':
            # x_seq.shape = [T, N, *]
            x_seq_shape = x_seq.shape
            # [T, N, *] -> [T, N] -> [N, T] -> [N, 1, T]
            x_seq = x_seq.flatten(1).t().unsqueeze(1)
            x_seq = F.pad(x_seq, pad=(self.order - 1, 0))
            x_seq = F.conv1d(x_seq, self.weight, stride=1)
            x_seq = x_seq.squeeze(1).t().view(x_seq_shape)
            return self.surrogate_function(x_seq - self.threshold)
        else:
            raise NotImplementedError(self.backend)


# with reset
class MaskedSlidingPSNReset(nn.Module):
    def __init__(self, order: int, surrogate_function, exp_init: bool, backend='gemm'):
        super().__init__()
        self.order = order

        self.weight = torch.zeros([1, order])
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.weight = nn.Parameter(self.weight[0])
        self.threshold = nn.Parameter(torch.as_tensor(1.))
        self.surrogate_function = surrogate_function
        
    def forward(self, x_seq: torch.Tensor):
        # x_seq.shape = [T, N, *]
        x = x_seq.flatten(1)
        h_seq = torch.zeros_like(x, device=x.device)
        spike = torch.zeros_like(x, device=x.device)
        spike_mask = torch.zeros_like(x, device=x.device)
        zero_mask = torch.zeros_like(x, device=x.device)

        for t in range(x.shape[0]):
            spike_mask[t, :] = 1
            sliding_weight = F.pad(self.weight[self.order - t - 1:], (0, self.order - t - 1))
            h_seq[t, :] = torch.sum(sliding_weight.unsqueeze(1) * x * spike_mask.clone(), dim=0)
            # h_seq[t, :] = torch.sum(sliding_weight.unsqueeze(1) * x, dim=0)
            spike[t, :] = self.surrogate_function(h_seq[t, :] - self.threshold)
            zero_mask = (spike[t, :].clone() == 0)  
            spike_mask[:, zero_mask.clone()] = 0
        #     print(spike[t, :])
        
        # print(spike)
        
        return spike.view(x_seq.shape)


class MaskedPSNforSpikingSSM(nn.Module):
    def __init__(
        self, 
        T: int, 
        P: int,
        surrogate_function: surrogate.SurrogateFunctionBase = surrogate.ATan(), 
        **kwargs
    ):
        super().__init__()
        self.T = T
        self.neuron = PorderMaskedPSN(T, surrogate_function, P)
        
    def forward(self, x):
        orig_len = x.shape[-1]  # 保存原始长度

        if orig_len < self.T:
            # 补零到 self.T
            pad_len = self.T - orig_len
            pad = torch.zeros(*x.shape[:-1], pad_len, device=x.device, dtype=x.dtype)
            x = torch.cat([x, pad], dim=-1)
        
        if x.shape[-1] == self.T:
            x = rearrange(x, 'b c l -> l b c').contiguous()
            x = self.neuron(x)
            x = rearrange(x, 'l b c -> b c l').contiguous()

            # 如果原始长度小于 T，截回原长度
            if orig_len < self.T:
                x = x[..., :orig_len]

        return x


class MaskedSlidingPSNforSpikingSSM(nn.Module):
    def __init__(
        self, 
        order: int,
        surrogate_function: surrogate.SurrogateFunctionBase = surrogate.ATan(), 
        exp_init: bool = False,
        **kwargs
    ):
        super().__init__()
        self.neuron = MaskedSlidingPSN(order, surrogate_function, exp_init)
        
    def forward(self, x):
        x = rearrange(x, 'b c l -> l b c').contiguous()
            
        x = self.neuron(x)
                
        x = rearrange(x, 'l b c -> b c l').contiguous()
        
        return x
