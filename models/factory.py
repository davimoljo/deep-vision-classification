"""Fábrica de modelos a partir de dicionários de configuração."""

from __future__ import annotations

import torch.nn as nn

from .baseline import build_cnn
from .custom import build_custom_cnn
from .pretrained import build_pretrained


def build_from_config(config: dict) -> nn.Module:
    """Reconstrói o modelo a partir do bloco 'model' de um JSON de resultado.

    Suporta:
    - type="pretrained": modelos pré-treinados
    - type="custom": rede própria criada pelo grupo
    - type="baseline" / "residual": CNN de referência e ablações
    """
    cfg = dict(config)
    kind = cfg.pop("type", "baseline")

    if kind == "pretrained":
        return build_pretrained(cfg["arch"], cfg["strategy"], cfg["pretrained"])
    if kind == "custom":
        return build_custom_cnn(**cfg)
    return build_cnn(residual=(kind == "residual"), **cfg)
