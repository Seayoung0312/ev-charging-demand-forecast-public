"""Embedding layers for time-series DL models (ported from code-transformer/layers/Embed.py).

Typical usage:
    - TimesNet: ``DataEmbedding(x_enc, x_mark_enc)``
    - TimeXer:  ``DataEmbedding_inverted(x_enc, x_mark_enc)``
    - PatchTST: ``PatchEmbedding(x)``
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    """Sinusoidal position encoding (Vaswani et al.). Not trained."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        # [max_len, d_model] — row = time index, col = embedding dim
        pe = torch.zeros(max_len, d_model)
        # [max_len, 1] — absolute position 0, 1, 2, ...
        position = torch.arange(0, max_len).float().unsqueeze(1)
        # [d_model // 2] — frequency terms for even/odd dims
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # [1, max_len, d_model] — leading dim broadcasts over batch
        pe = pe.unsqueeze(0)
        # Buffer: moves with .to(device) but has no gradient
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model] — only T is used to slice pe
        return self.pe[:, : x.size(1), :]


class TokenEmbedding(nn.Module):
    """Project multivariate series [B, T, C] -> [B, T, d_model] via Conv1d along time."""

    def __init__(self, c_in: int, d_model: int) -> None:
        super().__init__()
        # Conv1d expects [B, channels, T]; kernel=3 sees 3 adjacent timesteps
        self.token_conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,  # keeps sequence length T
            padding_mode="circular",  # wrap end -> start (common for periodic series)
            bias=False,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        x = self.token_conv(x.permute(0, 2, 1))  # -> [B, d_model, T]
        return x.transpose(1, 2)  # -> [B, T, d_model]


class FixedEmbedding(nn.Module):
    """Lookup table with sin/cos weights (no gradient). Used when embed_type='fixed'."""

    def __init__(self, c_in: int, d_model: int) -> None:
        super().__init__()
        w = torch.zeros(c_in, d_model).float()
        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)
        self.emb = nn.Embedding(c_in, d_model)
        # Replace default Embedding weights with fixed sin/cos table
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: integer indices [B, T]
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    """Calendar stamp embedding from integer x_mark (month/day/weekday/hour[/minute])."""

    def __init__(self, d_model: int, embed_type: str = "fixed", freq: str = "h") -> None:
        super().__init__()
        # Vocabulary sizes (TSLib convention; day_size=32 covers 1..31)
        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == "fixed" else nn.Embedding
        if freq == "t":
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x_mark columns: [:, :, 0]=month, 1=day, 2=weekday, 3=hour, 4=minute
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(self, "minute_embed") else 0.0
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])
        # Sum field embeddings -> [B, T, d_model]
        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    """Continuous time features (embed_type='timeF'). Default path in TSLib/code-transformer."""

    def __init__(self, d_model: int, embed_type: str = "timeF", freq: str = "h") -> None:
        super().__init__()
        # Number of time features produced by time_features(dates, freq)
        freq_map = {
            "h": 4,
            "t": 5,
            "s": 6,
            "m": 1,
            "a": 1,
            "w": 2,
            "d": 3,
            "b": 3,
        }
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_inp] — float features, not integer stamps
        return self.embed(x)


class DataEmbedding(nn.Module):
    """TimesNet encoder input: value + (optional) time mark + position -> [B, T, d_model]."""

    def __init__(
        self,
        c_in: int,
        d_model: int,
        embed_type: str = "fixed",
        freq: str = "h",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        if embed_type != "timeF":
            self.temporal_embedding = TemporalEmbedding(
                d_model=d_model, embed_type=embed_type, freq=freq
            )
        else:
            self.temporal_embedding = TimeFeatureEmbedding(
                d_model=d_model, embed_type=embed_type, freq=freq
            )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor | None) -> torch.Tensor:
        # x: [B, T, C]
        if x_mark is None:
            # e.g. imputation — no calendar features
            x = self.value_embedding(x) + self.position_embedding(x)
        else:
            x = (
                self.value_embedding(x)
                + self.temporal_embedding(x_mark)
                + self.position_embedding(x)
            )
        return self.dropout(x)


class DataEmbedding_inverted(nn.Module):
    """TimeXer-style: treat variates as tokens -> [B, n_variates, d_model]."""

    def __init__(
        self,
        c_in: int,
        d_model: int,
        embed_type: str = "fixed",
        freq: str = "h",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # embed_type/freq kept for API parity with code-transformer; unused here
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor | None) -> torch.Tensor:
        # [B, T, C] -> [B, C, T] — variate axis becomes "sequence"
        x = x.permute(0, 2, 1)
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], dim=1))
        return self.dropout(x)


class DataEmbedding_wo_pos(nn.Module):
    """Like DataEmbedding but without adding positional encoding (ablation variant)."""

    def __init__(
        self,
        c_in: int,
        d_model: int,
        embed_type: str = "fixed",
        freq: str = "h",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)  # unused in forward
        if embed_type != "timeF":
            self.temporal_embedding = TemporalEmbedding(
                d_model=d_model, embed_type=embed_type, freq=freq
            )
        else:
            self.temporal_embedding = TimeFeatureEmbedding(
                d_model=d_model, embed_type=embed_type, freq=freq
            )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor | None) -> torch.Tensor:
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(x) + self.temporal_embedding(x_mark)
        return self.dropout(x)


class PatchEmbedding(nn.Module):
    """PatchTST: slice series into patches, embed each patch -> tokens."""

    def __init__(
        self,
        d_model: int,
        patch_len: int,
        stride: int,
        padding: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        # x: [B, n_vars, T]
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        # unfold last dim -> patches [B, n_vars, n_patches, patch_len]
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # merge batch and variate for shared embedding
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars
