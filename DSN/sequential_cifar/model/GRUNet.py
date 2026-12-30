"""GRU baseline for sequential CIFAR classification."""

import torch
import torch.nn as nn


class GRUNet(nn.Module):
    """Process CIFAR image columns as a length-32 sequence with a stacked GRU."""

    def __init__(
        self,
        channels: int,
        class_num: int,
        n_layers: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if class_num <= 0:
            raise ValueError(f"class_num must be positive, got {class_num}")
        if n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {n_layers}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                f"dropout probability must be in [0, 1), got {dropout}"
            )

        self.input_features = 3 * 32
        self.encoder = nn.Linear(self.input_features, channels)
        self.gru = nn.GRU(
            input_size=channels,
            hidden_size=channels,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.decoder = nn.Linear(channels, class_num)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:3] != (3, 32):
            raise ValueError(
                f"expected input shape [B, 3, 32, W], got {tuple(x.shape)}"
            )

        # Match SCIFARNet and S4DNet:
        # [B, C, H, W] -> [W, B, C, H] -> [W, B, C*H].
        x = x.permute(3, 0, 1, 2).flatten(start_dim=2)
        x = self.encoder(x)  # [W, B, channels]
        x, _ = self.gru(x)  # [W, B, channels]
        x = self.decoder(x)  # [W, B, class_num]
        return x.mean(dim=0)
