"""Módulo de Modelos do deep-vision-classification.

Isola todas as arquiteturas convolucionais e configurações de modelos:
- Modelos Baseline e Ablações (BaselineCNN, ResidualCNN)
- Rede Própria desenvolvida para o trabalho (CustomCNN)
- Modelos pré-treinados para Transfer Learning (build_pretrained)
- Fábrica de reconstrução por configuração (build_from_config)
"""

from .baseline import BaselineCNN, ConvBlock, ResidualBlock, ResidualCNN, build_cnn
from .custom import CustomBlock, CustomCNN, SEBlock, build_custom_cnn
from .factory import build_from_config
from .pretrained import (
    ARCHS,
    STRATEGIES,
    _freeze_frozen_batchnorm,
    build_pretrained,
    count_parameters,
)

__all__ = [
    "BaselineCNN",
    "ResidualCNN",
    "ConvBlock",
    "ResidualBlock",
    "build_cnn",
    "CustomCNN",
    "CustomBlock",
    "SEBlock",
    "build_custom_cnn",
    "build_pretrained",
    "build_from_config",
    "count_parameters",
    "STRATEGIES",
    "ARCHS",
    "_freeze_frozen_batchnorm",
]
