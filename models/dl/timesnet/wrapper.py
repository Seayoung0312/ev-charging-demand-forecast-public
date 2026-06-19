from __future__ import annotations

from typing import Any

import torch.nn as nn

from models.dl.timesnet.model import TimesNet
from models.dl.train_utils import BaseSequenceWrapper


class TimesNetSequenceModel(BaseSequenceWrapper):
    """TimesNet wrapper using shared BaseSequenceWrapper for data handling and training."""

    @property
    def _model_name(self) -> str:
        return "TimesNet"

    def _build_model(self, params: dict, enc_in: int) -> nn.Module:
        model_cfg = dict(params)
        model_cfg["enc_in"] = enc_in
        model_cfg["c_out"] = enc_in  # M mode: predict all zones
        return TimesNet(model_cfg)
