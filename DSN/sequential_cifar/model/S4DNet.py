"""S4D network for sequential CIFAR classification.

The S4D layer is adapted from ``Reset/s4/models/s4/s4d.py``.  As in
``SCIFARNet``, the image width is the sequence axis.  Each column is flattened
to a 96-dimensional (3 channels x 32 rows) feature before the S4D stack.
"""

import math
from typing import Optional

import torch
import torch.nn as nn


class DropoutNd(nn.Module):
    """Drop entire features using one dropout mask for all sequence positions."""

    def __init__(self, p: float = 0.5):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout probability must be in [0, 1), got {p}")
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        mask = torch.rand(
            x.shape[0], x.shape[1], *([1] * (x.ndim - 2)), device=x.device
        ) >= self.p
        return x * mask.to(x.dtype) / (1.0 - self.p)


class S4DKernel(nn.Module):
    """Generate the convolution kernel of a diagonal state-space model."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        lr: Optional[float] = None,
    ):
        super().__init__()
        if d_state < 2 or d_state % 2 != 0:
            raise ValueError(f"d_state must be a positive even integer, got {d_state}")
        if not 0.0 < dt_min < dt_max:
            raise ValueError(
                f"expected 0 < dt_min < dt_max, got {dt_min} and {dt_max}"
            )

        log_dt = torch.rand(d_model) * (
            math.log(dt_max) - math.log(dt_min)
        ) + math.log(dt_min)
        c = torch.randn(d_model, d_state // 2, dtype=torch.cfloat)

        self.C = nn.Parameter(torch.view_as_real(c))
        self._register_ssm_parameter("log_dt", log_dt, lr)

        log_a_real = torch.log(0.5 * torch.ones(d_model, d_state // 2))
        a_imag = math.pi * torch.arange(d_state // 2).repeat(d_model, 1)
        self._register_ssm_parameter("log_A_real", log_a_real, lr)
        self._register_ssm_parameter("A_imag", a_imag, lr)

    def forward(self, length: int) -> torch.Tensor:
        dt = torch.exp(self.log_dt)
        c = torch.view_as_complex(self.C)
        a = -torch.exp(self.log_A_real) + 1j * self.A_imag

        dt_a = a * dt.unsqueeze(-1)
        positions = torch.arange(length, device=a.device)
        vandermonde = dt_a.unsqueeze(-1) * positions
        c = c * torch.expm1(dt_a) / a
        return 2 * torch.einsum("hn,hnl->hl", c, torch.exp(vandermonde)).real

    def _register_ssm_parameter(
        self, name: str, tensor: torch.Tensor, lr: Optional[float]
    ) -> None:
        """Register SSM parameters with zero weight decay metadata."""
        if lr == 0.0:
            self.register_buffer(name, tensor)
            return

        parameter = nn.Parameter(tensor)
        parameter._optim = {"weight_decay": 0.0}  # type: ignore[attr-defined]
        if lr is not None:
            parameter._optim["lr"] = lr  # type: ignore[attr-defined]
        self.register_parameter(name, parameter)


class S4D(nn.Module):
    """Minimal S4D sequence layer accepting and returning ``[B, H, L]``."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        dropout: float = 0.0,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        lr: Optional[float] = None,
    ):
        super().__init__()
        self.D = nn.Parameter(torch.randn(d_model))
        self.kernel = S4DKernel(
            d_model=d_model,
            d_state=d_state,
            dt_min=dt_min,
            dt_max=dt_max,
            lr=lr,
        )
        self.activation = nn.GELU()
        self.dropout = DropoutNd(dropout) if dropout > 0.0 else nn.Identity()
        self.output_linear = nn.Sequential(
            nn.Conv1d(d_model, 2 * d_model, kernel_size=1),
            nn.GLU(dim=1),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        length = u.size(-1)
        kernel = self.kernel(length)

        kernel_f = torch.fft.rfft(kernel, n=2 * length)
        u_f = torch.fft.rfft(u, n=2 * length)
        y = torch.fft.irfft(u_f * kernel_f, n=2 * length)[..., :length]
        y = y + u * self.D.unsqueeze(-1)
        return self.output_linear(self.dropout(self.activation(y)))


class S4DBlock(nn.Module):
    """Post-normalized residual block used by the minimal S4D CIFAR model."""

    def __init__(self, d_model: int, d_state: int, dropout: float):
        super().__init__()
        self.s4d = S4D(d_model=d_model, d_state=d_state, dropout=dropout)
        self.residual_dropout = DropoutNd(dropout) if dropout > 0.0 else nn.Identity()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.residual_dropout(self.s4d(x))
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class S4DNet(nn.Module):
    """S4D classifier using the same width-as-time layout as ``SCIFARNet``."""

    def __init__(
        self,
        channels: int,
        class_num: int,
        d_state: int = 64,
        n_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {n_layers}")

        self.input_features = 3 * 32
        self.encoder = nn.Linear(self.input_features, channels)
        self.blocks = nn.ModuleList(
            S4DBlock(channels, d_state, dropout) for _ in range(n_layers)
        )
        self.decoder = nn.Linear(channels, class_num)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:3] != (3, 32):
            raise ValueError(
                f"expected input shape [B, 3, 32, W], got {tuple(x.shape)}"
            )

        # Match SCIFARNet's data layout:
        # [B, C, H, W] -> [W, B, C, H] -> [W, B, C*H].
        x = x.permute(3, 0, 1, 2).flatten(start_dim=2)
        x = self.encoder(x)  # [W, B, channels]

        # S4D uses the channel-first sequence layout [B, channels, L].
        x = x.permute(1, 2, 0)
        for block in self.blocks:
            x = block(x)

        # [B, channels, W] -> [W, B, class_num], then average over time.
        x = self.decoder(x.permute(2, 0, 1))
        return x.mean(dim=0)
