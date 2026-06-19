import torch 
import torch.nn as nn 
import torch.nn.functional as F 

from models.dl.layers.conv_blocks import Inception_Block_V1
from models.dl.layers.embed import DataEmbedding 


def FFT_for_Period(x: torch.Tensor, k: int = 2): 
    #x: [B, T, X]
    xf = torch.fft.rfft(x, dim=1) # [B, T//2+1, C]
    frequency_list = abs(xf).mean(0).mean(-1) # [T//2+1]
    frequency_list[0] = 0 # DC 성분 제외 
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[1] // top_list
    # torch index should be tensor for device-safety
    top_idx = torch.as_tensor(top_list, device=xf.device, dtype=torch.long)
    period_weight = abs(xf).mean(-1)[:, top_idx]
    return period, period_weight 


class TimesBlock(nn.Module):
    def __init__(self, configs: dict):
        super().__init__()
        self.seq_len = int(configs["seq_len"])
        self.pred_len = int(configs["pred_len"])
        self.k = int(configs["top_k"])

        self.conv = nn.Sequential(
            Inception_Block_V1(
                int(configs["d_model"]),
                int(configs["d_ff"]),
                num_kernels=int(configs["num_kernels"]),
            ),
            nn.GELU(),
            Inception_Block_V1(
                int(configs["d_ff"]),
                int(configs["d_model"]),
                num_kernels=int(configs["num_kernels"]),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, N] (N=d_model)
        B, T, N = x.size()
        period_list, period_weight = FFT_for_Period(x, self.k)

        res = []
        target_len = self.seq_len + self.pred_len

        for i in range(self.k):
            period = int(period_list[i])

            # period의 배수 길이가 되도록 오른쪽 패딩
            if target_len % period != 0:
                length = ((target_len // period) + 1) * period
                padding = torch.zeros(
                    [B, length - target_len, N], device=x.device, dtype=x.dtype
                )
                out = torch.cat([x, padding], dim=1)
            else:
                length = target_len
                out = x

            # [B, length, N] -> [B, N, length//period, period]
            out = out.reshape(B, length // period, period, N).permute(0, 3, 1, 2).contiguous()

            # 2D conv
            out = self.conv(out)

            # 원복: [B, N, h, w] -> [B, length, N]
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
            res.append(out[:, :target_len, :])

        # [B, target_len, N, k]
        res = torch.stack(res, dim=-1)

        # 주기별 가중합
        period_weight = F.softmax(period_weight, dim=1)  # [B, k]
        period_weight = period_weight.unsqueeze(1).unsqueeze(1).repeat(1, target_len, N, 1)
        res = torch.sum(res * period_weight, dim=-1)

        # residual
        return res + x


class TimesNet(nn.Module):
    def __init__(self, configs: dict):
        super().__init__()
        self.seq_len = int(configs["seq_len"])
        self.pred_len = int(configs["pred_len"])
        self.label_len = int(configs.get("label_len", self.seq_len // 2))
        self.layer = int(configs["e_layers"])

        d_model = int(configs["d_model"])
        c_out = int(configs["c_out"])
        enc_in = int(configs["enc_in"])

        self.model = nn.ModuleList([TimesBlock(configs) for _ in range(self.layer)])

        self.enc_embedding = DataEmbedding(
            c_in=enc_in,
            d_model=d_model,
            embed_type=str(configs.get("embed", "timeF")),
            freq=str(configs.get("freq", "h")),
            dropout=float(configs.get("dropout", 0.1)),
        )
        self.layer_norm = nn.LayerNorm(d_model)

        # temporal length align: seq_len -> seq_len + pred_len
        self.predict_linear = nn.Linear(self.seq_len, self.seq_len + self.pred_len)
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forecast(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor | None,
        x_dec: torch.Tensor | None = None,
        x_mark_dec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Non-stationary Transformer normalization
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev

        # embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)  # [B, seq_len, d_model]

        # 길이 확장: [B, d_model, seq_len] -> [B, d_model, seq_len+pred_len] -> [B, seq_len+pred_len, d_model]
        enc_out = self.predict_linear(enc_out.permute(0, 2, 1)).permute(0, 2, 1)

        # stacked TimesBlock
        for i in range(self.layer):
            enc_out = self.layer_norm(self.model[i](enc_out))

        dec_out = self.projection(enc_out)  # [B, seq_len+pred_len, c_out]

        # de-normalization
        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len + self.pred_len, 1)
        dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len + self.pred_len, 1)
        return dec_out

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor | None,
        x_dec: torch.Tensor | None = None,
        x_mark_dec: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len :, :]  # [B, pred_len, c_out]


if __name__ == "__main__":
    cfg = {
        "seq_len": 48,
        "pred_len": 3,
        "label_len": 24,
        "enc_in": 5,
        "c_out": 5,
        "d_model": 32,
        "d_ff": 64,
        "e_layers": 2,
        "top_k": 3,
        "num_kernels": 4,
        "embed": "timeF",
        "freq": "h",
        "dropout": 0.1,
    }

    model = TimesNet(cfg)
    x = torch.randn(2, 48, 5)
    x_mark = torch.randn(2, 48, 4)  # freq='h' -> 4
    y = model(x, x_mark)
    print(y.shape)  # torch.Size([2, 3, 5])