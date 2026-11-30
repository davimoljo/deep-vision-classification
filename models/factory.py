"""Fábrica de modelos a partir de dicionários de configuração."""

from __future__ import annotations

import torch.nn as nn

from .baseline import build_cnn
from .pretrained import build_pretrained


def build_from_config(config: dict) -> nn.Module:
    """Reconstrói o modelo a partir do bloco 'model' de um JSON de resultado.

    Suporta:
    - type="pretrained": modelos pré-treinados
    - type="baseline" / "residual": CNN de referência e variações
    """
    cfg = dict(config)
    kind = cfg.pop("type", "baseline")

    if kind == "pretrained":
        return build_pretrained(cfg["arch"], cfg["strategy"], cfg["pretrained"])
    return build_cnn(residual=(kind == "residual"), **cfg)
