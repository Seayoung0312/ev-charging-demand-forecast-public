from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.dl.layers.attention import AttentionLayer, FullAttention
from models.dl.layers.embed import DataEmbedding_inverted, PositionalEmbedding


# ---------------------------------------------------------------------------
# TimeXer sub-modules
# ---------------------------------------------------------------------------

class FlattenHead(nn.Module):
    """Flatten [d_model x patch_num] per variable, then project to pred_len."""

    def __init__(self, n_vars: int, nf: int, target_window: int, head_dropout: float = 0.0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, n_vars, d_model, patch_num+1]
        x = self.flatten(x)       # [B, n_vars, d_model * (patch_num+1)]
        x = self.linear(x)        # [B, n_vars, pred_len]
        x = self.dropout(x)
        return x


class EnEmbedding(nn.Module):
    """
    Endogenous embedding: patch the target variable(s), project to d_model,
    add positional encoding, and append a learnable global token per variable.
    """

    def __init__(self, n_vars: int, d_model: int, patch_len: int, dropout: float):
        super().__init__()
        self.patch_len = patch_len
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        # x: [B, n_vars, seq_len]  (already permuted by caller)
        n_vars = x.shape[1]
        glb = self.glb_token.repeat(x.shape[0], 1, 1, 1)  # [B, n_vars, 1, d_model]

        # Patch: unfold last dim into non-overlapping patches
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)
        # x: [B, n_vars, patch_num, patch_len]

        # Reshape to [B*n_vars, patch_num, patch_len] for embedding
        x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])

        # Project + positional encoding
        x = self.value_embedding(x) + self.position_embedding(x)
        # x: [B*n_vars, patch_num, d_model]

        # Reshape back to [B, n_vars, patch_num, d_model]
        x = x.reshape(-1, n_vars, x.shape[-2], x.shape[-1])

        # Append global token: [B, n_vars, patch_num+1, d_model]
        x = torch.cat([x, glb], dim=2)

        # Flatten to [B*n_vars, patch_num+1, d_model] for attention
        x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        return self.dropout(x), n_vars


class EncoderLayer(nn.Module):
    """
    TimeXer encoder layer:
      1) Self-attention on patches (including global token)
      2) Cross-attention: global token attends to exogenous embeddings
      3) Feed-forward network (Conv1d bottleneck)
    """

    def __init__(
        self,
        self_attention: AttentionLayer,
        cross_attention: AttentionLayer,
        d_model: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        # x: [B*n_vars, patch_num+1, d_model]
        # cross: [B, N_ex, d_model]  (exogenous embeddings)
        B, L, D = cross.shape

        # 1) Self-attention on patches
        x = x + self.dropout(
            self.self_attention(x, x, x, attn_mask=x_mask, tau=tau, delta=None)[0]
        )
        x = self.norm1(x)

        # 2) Cross-attention: global token (last position) attends to exogenous
        x_glb_ori = x[:, -1, :].unsqueeze(1)  # [B*n_vars, 1, d_model]
        x_glb = x_glb_ori.reshape(B, -1, D)   # [B, n_vars, d_model]
        x_glb_attn = self.dropout(
            self.cross_attention(x_glb, cross, cross, attn_mask=cross_mask, tau=tau, delta=delta)[0]
        )
        # Reshape back to [B*n_vars, 1, d_model]
        x_glb_attn = x_glb_attn.reshape(x_glb_attn.shape[0] * x_glb_attn.shape[1], x_glb_attn.shape[2]).unsqueeze(1)
        x_glb = x_glb_ori + x_glb_attn
        x_glb = self.norm2(x_glb)

        # Replace global token with updated version
        x = torch.cat([x[:, :-1, :], x_glb], dim=1)

        # 3) FFN
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class Encoder(nn.Module):
    """Stack of EncoderLayers with optional final layer norm."""

    def __init__(self, layers: list[EncoderLayer], norm_layer=None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask, tau=tau, delta=delta)
        if self.norm is not None:
            x = self.norm(x)
        return x


# ---------------------------------------------------------------------------
# TimeXer main model
# ---------------------------------------------------------------------------

class TimeXer(nn.Module):
    """
    TimeXer: patch-based transformer with dual-stream (endogenous + exogenous).

    - Endogenous stream: patches target variable(s), adds global token
    - Exogenous stream: inverted embedding of covariate variables
    - Cross-attention bridges global tokens with exogenous context
    - FlattenHead projects to prediction horizon

    In M (multivariate) mode: all variables are both endogenous and exogenous.
    In MS mode: last variable = endogenous target, rest = exogenous.
    """

    def __init__(self, configs: dict):
        super().__init__()
        self.features = str(configs.get("features", "M"))
        self.seq_len = int(configs["seq_len"])
        self.pred_len = int(configs["pred_len"])
        self.use_norm = bool(configs.get("use_norm", True))
        self.patch_len = int(configs.get("patch_len", self.seq_len))
        self.patch_num = self.seq_len // self.patch_len

        enc_in = int(configs["enc_in"])
        d_model = int(configs["d_model"])
        d_ff = int(configs.get("d_ff", 4 * d_model))
        n_heads = int(configs.get("n_heads", 8))
        e_layers = int(configs.get("e_layers", 2))
        dropout = float(configs.get("dropout", 0.1))
        factor = int(configs.get("factor", 1))
        activation = str(configs.get("activation", "gelu"))
        embed = str(configs.get("embed", "timeF"))
        freq = str(configs.get("freq", "h"))

        # In MS mode: n_vars=1 (endogenous), in M mode: n_vars=enc_in
        self.n_vars = 1 if self.features == "MS" else enc_in

        # Endogenous embedding (patches + global token)
        self.en_embedding = EnEmbedding(self.n_vars, d_model, self.patch_len, dropout)

        # Exogenous embedding (inverted: full time axis → d_model per variable)
        self.ex_embedding = DataEmbedding_inverted(self.seq_len, d_model, embed, freq, dropout)

        # Encoder stack
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout, output_attention=False),
                        d_model, n_heads,
                    ),
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout, output_attention=False),
                        d_model, n_heads,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model),
        )

        # Prediction head
        self.head_nf = d_model * (self.patch_num + 1)
        self.head = FlattenHead(enc_in, self.head_nf, self.pred_len, head_dropout=dropout)

    def forecast_multi(self, x_enc: torch.Tensor, x_mark_enc: torch.Tensor | None) -> torch.Tensor:
        """M mode: all variables are endogenous and exogenous simultaneously."""
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        # Endogenous: [B, enc_in, seq_len] → patched + global token
        en_embed, n_vars = self.en_embedding(x_enc.permute(0, 2, 1))
        # Exogenous: inverted embedding [B, N_ex, d_model]
        ex_embed = self.ex_embedding(x_enc, x_mark_enc)

        # Encode
        enc_out = self.encoder(en_embed, ex_embed)
        # enc_out: [B*n_vars, patch_num+1, d_model]
        enc_out = enc_out.reshape(-1, n_vars, enc_out.shape[-2], enc_out.shape[-1])
        # [B, n_vars, patch_num+1, d_model] → [B, n_vars, d_model, patch_num+1]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Predict
        dec_out = self.head(enc_out)  # [B, n_vars, pred_len]
        dec_out = dec_out.permute(0, 2, 1)  # [B, pred_len, n_vars]

        # De-normalize
        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)

        return dec_out

    def forecast(self, x_enc: torch.Tensor, x_mark_enc: torch.Tensor | None) -> torch.Tensor:
        """MS mode: last variable = target (endogenous), rest = exogenous."""
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        # Endogenous: only last variable
        en_embed, n_vars = self.en_embedding(x_enc[:, :, -1].unsqueeze(-1).permute(0, 2, 1))
        # Exogenous: all but last variable
        ex_embed = self.ex_embedding(x_enc[:, :, :-1], x_mark_enc)

        enc_out = self.encoder(en_embed, ex_embed)
        enc_out = enc_out.reshape(-1, n_vars, enc_out.shape[-2], enc_out.shape[-1])
        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)

        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1)

        return dec_out

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor | None,
        x_dec: torch.Tensor | None = None,
        x_mark_dec: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.features == "M":
            dec_out = self.forecast_multi(x_enc, x_mark_enc)
        else:
            dec_out = self.forecast(x_enc, x_mark_enc)
        return dec_out[:, -self.pred_len:, :]


if __name__ == "__main__":
    cfg = {
        "seq_len": 12,
        "pred_len": 3,
        "enc_in": 275,
        "d_model": 64,
        "d_ff": 128,
        "n_heads": 4,
        "e_layers": 2,
        "patch_len": 12,
        "factor": 1,
        "dropout": 0.1,
        "activation": "gelu",
        "embed": "timeF",
        "freq": "h",
        "features": "M",
        "use_norm": True,
    }

    model = TimeXer(cfg)
    x = torch.randn(2, 12, 275)
    x_mark = torch.randn(2, 12, 4)
    y = model(x, x_mark)
    print(y.shape)  # torch.Size([2, 3, 275])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,}")
