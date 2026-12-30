"""GRU activation used as an ANN replacement for spiking neurons."""

import math

import torch
import torch.nn as nn


class ChannelWiseGRU(nn.Module):
    """A unidirectional diagonal GRU over the leading time dimension.

    Inputs have shape ``[T, B, F, ...]``. Each of the ``F`` channels has its
    own GRU gate parameters, shared over any trailing spatial dimensions. The
    diagonal recurrence preserves SCIFARNet's feature shape and leaves spatial
    and cross-channel mixing to its existing convolutional/linear layers.
    """

    def __init__(self, features: int):
        super().__init__()
        if features <= 0:
            raise ValueError(f"features must be positive, got {features}")

        self.features = features
        self.weight_ih = nn.Parameter(torch.empty(3, features))
        self.weight_hh = nn.Parameter(torch.empty(3, features))
        self.bias_ih = nn.Parameter(torch.empty(3, features))
        self.bias_hh = nn.Parameter(torch.empty(3, features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Follow nn.GRU's default initialization scale.
        bound = 1.0 / math.sqrt(self.features)
        for parameter in self.parameters():
            nn.init.uniform_(parameter, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 3 or x.shape[2] != self.features:
            raise ValueError(
                f"expected input shape [T, B, {self.features}, ...], "
                f"got {tuple(x.shape)}"
            )

        # Broadcast channel-wise parameters over batch and spatial dimensions.
        parameter_shape = (1, self.features) + (1,) * (x.ndim - 3)
        w_ir, w_iz, w_in = (
            weight.view(parameter_shape) for weight in self.weight_ih.unbind(0)
        )
        w_hr, w_hz, w_hn = (
            weight.view(parameter_shape) for weight in self.weight_hh.unbind(0)
        )
        b_ir, b_iz, b_in = (
            bias.view(parameter_shape) for bias in self.bias_ih.unbind(0)
        )
        b_hr, b_hz, b_hn = (
            bias.view(parameter_shape) for bias in self.bias_hh.unbind(0)
        )

        hidden = torch.zeros_like(x[0])
        outputs = []
        for x_t in x.unbind(dim=0):
            reset = torch.sigmoid(x_t * w_ir + b_ir + hidden * w_hr + b_hr)
            update = torch.sigmoid(x_t * w_iz + b_iz + hidden * w_hz + b_hz)
            candidate = torch.tanh(
                x_t * w_in + b_in + reset * (hidden * w_hn + b_hn)
            )
            hidden = (1.0 - update) * candidate + update * hidden
            outputs.append(hidden)

        return torch.stack(outputs, dim=0)
