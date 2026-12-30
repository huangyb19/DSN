import torch
import torch.nn as nn
from torch.nn import functional as F

from einops import rearrange
from ops.hgrn import chunk_hgrn

device = 'cuda' if torch.cuda.is_available() else 'cpu'


class ChunkTriangularWithBiasLayer(nn.Linear):
    def __init__(self, dim_in, dim_out):
        super().__init__(dim_in, dim_out)
        assert dim_in % dim_out == 0 or dim_out % dim_in == 0, "one dim must be divisible by the other."
        mask_shortdim = min(dim_in, dim_out)
        # construct a chunk causal mask
        # for example, the if branch can create a 12 * 3 mask with following form:
        # [[1 1 1 1 0 0 0 0 0 0 0 0]
        #  [1 1 1 1 1 1 1 1 0 0 0 0]
        #  [1 1 1 1 1 1 1 1 1 1 1 1]].T
        # this chunk mask equals 4 square causal masks 
        # to combine with the weight matrix projecting the input into different subspaces respectively.
        
        if dim_out >= dim_in:
            self.mask = torch.tril(torch.ones(mask_shortdim, mask_shortdim)).to(device)
            self.mask = self.mask.repeat(1, dim_out // dim_in).view(dim_out, dim_in)
        else:
            self.mask = torch.triu(torch.ones(mask_shortdim, mask_shortdim)).to(device)
            self.mask = self.mask.repeat(1, dim_in // dim_out).view(dim_in, dim_out)
            self.mask = self.mask.transpose(0, 1).contiguous()

    def forward(self, x):
        return F.linear(x, self.mask * self.weight, self.bias)


class CausalFFNDecay(nn.Module):
    def __init__(self, T: int, channels: int, expand_ratio: int = 8):
        super().__init__()
        self.ffn_blocks = nn.ModuleList(
            [
                torch.nn.Sequential(
                    ChunkTriangularWithBiasLayer(T, expand_ratio * T),
                    torch.nn.ReLU(),
                    ChunkTriangularWithBiasLayer(expand_ratio * T, T),
                )
                for _ in range(channels)
            ]
        )
    
    def forward(self, x, normalizer=0.25):
        # x: [B, L, D]
        output = []
        for i, ffn_block in enumerate(self.ffn_blocks):
            output.append(ffn_block(x[:, :, i]))
        output = rearrange(torch.stack(output), 'd b l -> b l d').contiguous()
        
        alpha = F.logsigmoid(output) / normalizer
        return alpha



class CausalConv1dLayer(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, d_conv: int=8):
        super().__init__()
        self.d_conv = d_conv
        
        # parameters_up = dim_in * (d_conv * (dim_out/dim_in + 1) )
        # parameters_down = dim_out * (d_conv * dim_in/dim_out + 1 )
        self.conv1d = nn.Conv1d(
            in_channels=dim_in,
            out_channels=dim_out,
            bias=True,
            kernel_size=self.d_conv,
            groups=dim_in if dim_in < dim_out else dim_out,
            padding=self.d_conv - 1,            # causal padding
        )

    def forward(self, x):
        x = self.conv1d(x)
        if self.d_conv > 1:
            # truncate extra output
            x = x[..., : 1 - self.d_conv]
        # x = nn.ZeroPad1d((1, -1))(x)  # shift
        return x
        

class CausalConv1dDecay(nn.Module):
    def __init__(self, channels: int, expand_ratio: int = 8):
        super().__init__()
        self.causal_conv1d = torch.nn.Sequential(
            CausalConv1dLayer(channels, channels * expand_ratio),
            torch.nn.ReLU(),
            CausalConv1dLayer(channels * expand_ratio, channels),
        )
    
    def forward(self, x, normalizer=0.25):
        # x: [B, L, D]
        x = x.transpose(-2, -1).contiguous()
        x = self.causal_conv1d(x)
        output = x.transpose(-2, -1).contiguous()

        alpha = F.logsigmoid(output) / normalizer
        # return nn.ZeroPad2d((0, 0, 1, -1))(alpha)
        return alpha


class DynamicPSNPredictor(nn.Module):
    def __init__(self, T: int, channels: int, decay: str, beta: torch.Tensor):
        super().__init__()
        self.beta = beta.to(device)
        if decay == "causal_conv":
            self.alpha_proj = CausalConv1dDecay(
                channels=channels
            )
        elif decay == "causal_fc":
            self.alpha_proj = CausalFFNDecay(
                T=T,
                channels=channels
            )
        else:
            pass
    
    def forward(self, x: torch.Tensor):
        # x: [B, T, D]
        alpha = self.alpha_proj(x)
        u_mem, _ = chunk_hgrn(self.beta * x, alpha, output_final_state=True)
        return u_mem




