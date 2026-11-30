"""Modelos pré-treinados do torchvision para Transfer Learning.

Suporta ResNet, VGG, DenseNet, MobileNet e EfficientNet com 3 estratégias:
- frozen: apenas o classificador final treina
- partial: último estágio convolucional + classificador treinam
- full: fine-tuning de todos os parâmetros
"""

from __future__ import annotations

import warnings
import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 10


def _replace_head(model: nn.Module, name: str) -> nn.Module:
    """Troca a última camada por uma de 10 saídas e devolve essa camada."""
    if name.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        return model.fc
    if name == "densenet121":
        model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)
        return model.classifier
    # vgg16 (classifier[6]), mobilenet_v2 e efficientnet_b0 (classifier[1])
    idx = len(model.classifier) - 1
    model.classifier[idx] = nn.Linear(model.classifier[idx].in_features, NUM_CLASSES)
    return model.classifier[idx]


# Partes descongeladas na estratégia "partial": o último estágio de cada rede
# mais o classificador inteiro.
_PARTIAL = {
    "resnet18": lambda m: [m.layer4, m.fc],
    "resnet50": lambda m: [m.layer4, m.fc],
    "vgg16": lambda m: [m.features[24:], m.classifier],  # último bloco conv5
    "densenet121": lambda m: [m.features.denseblock4, m.features.norm5, m.classifier],
    "mobilenet_v2": lambda m: [m.features[-3:], m.classifier],
    "efficientnet_b0": lambda m: [m.features[-2:], m.classifier],
}

_ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "vgg16": (models.vgg16, models.VGG16_Weights.DEFAULT),
    "densenet121": (models.densenet121, models.DenseNet121_Weights.DEFAULT),
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.DEFAULT),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
}
STRATEGIES = ("frozen", "partial", "full")
ARCHS = tuple(_ARCHS.keys())


def build_pretrained(name: str, strategy: str = "full", pretrained: bool = True) -> nn.Module:
    """Rede do torchvision com pesos do ImageNet e cabeça de 10 classes.

    frozen  = só a nova camada final treina (mede o quanto as features do
              ImageNet já separam o CIFAR-10 sem adaptação);
    partial = último estágio + classificador;
    full    = fine-tuning completo.
    """
    if name not in _ARCHS:
        raise ValueError(f"arquitetura desconhecida: {name}; opções: {list(_ARCHS)}")
    if strategy not in STRATEGIES:
        raise ValueError(f"estratégia desconhecida: {strategy}; opções: {STRATEGIES}")
    if not pretrained and strategy != "full":
        warnings.warn("pretrained=False com backbone congelado treina sobre pesos aleatórios")

    builder, weights = _ARCHS[name]
    model = builder(weights=weights if pretrained else None)
    head = _replace_head(model, name)

    if strategy != "full":
        for p in model.parameters():
            p.requires_grad = False
        trainable = [head] if strategy == "frozen" else _PARTIAL[name](model)
        for module in trainable:
            for p in module.parameters():
                p.requires_grad = True

    model.config = dict(type="pretrained", arch=name, strategy=strategy, pretrained=pretrained)
    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(total, treináveis). Os dois importam: em 'frozen' o modelo é grande,
    mas o custo de treino é proporcional só aos treináveis."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _freeze_frozen_batchnorm(model: nn.Module) -> None:
    # requires_grad=False não impede o BN de atualizar running_mean/var em
    # modo train(). Sem isto, a estratégia 'frozen' alteraria o backbone
    # mesmo sem gradiente, e deixaria de ser um backbone congelado.
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            params = list(m.parameters())
            if params and not any(p.requires_grad for p in params):
                m.eval()
