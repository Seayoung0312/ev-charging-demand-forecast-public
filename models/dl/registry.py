from __future__ import annotations

from typing import Callable

from models.dl.base import SequenceForecastModel
from models.dl.dummy import DummySequenceModel

from models.dl.timesnet.wrapper import TimesNetSequenceModel
from models.dl.timexer.wrapper import TimeXerSequenceModel

_SEQ_REGISTRY: dict[str, Callable[[dict], SequenceForecastModel]] = {}


def register_sequence_model(name: str, builder: Callable[[dict], SequenceForecastModel]) -> None:
    """Register a sequence-model builder by name."""
    key = name.lower().strip()
    if not key:
        raise ValueError("Sequence model name cannot be empty.")
    _SEQ_REGISTRY[key] = builder


def create_sequence_model(*, model_name: str, model_params: dict) -> SequenceForecastModel:
    """Create a registered sequence model instance."""
    key = model_name.lower().strip()
    if key not in _SEQ_REGISTRY:
        supported = ", ".join(sorted(_SEQ_REGISTRY.keys()))
        raise ValueError(f"Unsupported sequence model name: {model_name}. Supported: {supported}")
    return _SEQ_REGISTRY[key](model_params)


# default registration
register_sequence_model("dummy", lambda params: DummySequenceModel(params))

# TimesNet
register_sequence_model("timesnet", lambda params: TimesNetSequenceModel(params))

# TimeXer
register_sequence_model("timexer", lambda params: TimeXerSequenceModel(params))
