"""Modelos de referência (Baseline e Ablações) para CIFAR-10.

Contém a arquitetura BaselineCNN parametrizada para os experimentos de ablação
e o ResidualCNN com conexões residuais.
"""

from __future__ import annotations

import torch
import torch.nn as nn

NUM_CLASSES = 10


def _conv_bn_relu(in_c: int, out_c: int, k: int, use_bn: bool, relu: bool = True):
    # Com BN logo depois, o bias da conv é redundante (BN subtrai a média).
    layers = [nn.Conv2d(in_c, out_c, k, padding=k // 2, bias=not use_bn)]
    if use_bn:
        layers.append(nn.BatchNorm2d(out_c))
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return layers


class ConvBlock(nn.Module):
    """[Conv -> BN? -> ReLU] x n_convs -> MaxPool."""

    def __init__(self, in_c: int, out_c: int, kernel_size: int, n_convs: int, use_bn: bool):
        super().__init__()
        layers = []
        for i in range(n_convs):
            layers += _conv_bn_relu(in_c if i == 0 else out_c, out_c, kernel_size, use_bn)
        self.body = nn.Sequential(*layers)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.body(x))


class ResidualBlock(nn.Module):
    """Mesmo bloco, mas com atalho somado antes da última ReLU.

    O atalho usa projeção 1x1 quando o número de canais muda, porque a soma
    exige tensores do mesmo formato. Nesta rede os canais mudam em todos os
    blocos (3→32→64→128), então o atalho é sempre a projeção 1x1.
    """

    def __init__(self, in_c: int, out_c: int, kernel_size: int, n_convs: int, use_bn: bool):
        super().__init__()
        layers = []
        for i in range(n_convs):
            last = i == n_convs - 1
            # A última conv não tem ReLU: ativar depois da soma é o que permite
            # ao bloco aprender um resíduo negativo (formulação da ResNet).
            layers += _conv_bn_relu(
                in_c if i == 0 else out_c,
                out_c,
                kernel_size,
                use_bn,
                relu=not last,
            )
        self.body = nn.Sequential(*layers)
        if in_c != out_c:
            self.shortcut = nn.Sequential(*_conv_bn_relu(in_c, out_c, 1, use_bn, relu=False))
        else:
            self.shortcut = nn.Identity()
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.relu(self.body(x) + self.shortcut(x)))


class BaselineCNN(nn.Module):
    """CNN parametrizada: cada ablação é a troca de UM argumento.

    Todos os argumentos têm o valor da baseline como padrão, então
    `BaselineCNN(use_bn=False)` é exatamente "baseline sem BN" e nada mais.
    """

    block_cls = ConvBlock
    model_type = "baseline"

    def __init__(
        self,
        blocks: int = 3,
        base_filters: int = 32,
        kernel_size: int = 3,
        n_convs: int = 2,
        use_bn: bool = True,
        dropout: float = 0.3,
        fc_dim: int | None = 256,
        global_pool: bool = False,
        img_size: int = 32,
    ):
        super().__init__()
        # Cada bloco reduz a resolução pela metade; além disso o mapa vira 0x0.
        if img_size // (2**blocks) < 1:
            raise ValueError(f"{blocks} blocos reduzem {img_size}px a menos de 1px")

        # Guardado para o JSON e para reconstruir o modelo no notebook 04.
        self.config = dict(
            type=self.model_type,
            blocks=blocks,
            base_filters=base_filters,
            kernel_size=kernel_size,
            n_convs=n_convs,
            use_bn=use_bn,
            dropout=dropout,
            fc_dim=fc_dim,
            global_pool=global_pool,
            img_size=img_size,
        )

        stages, in_c = [], 3
        for b in range(blocks):
            # Dobrar filtros a cada pooling mantém o custo por camada parecido
            # enquanto a resolução cai: troca-se informação espacial por canais.
            out_c = base_filters * (2**b)
            stages.append(self.block_cls(in_c, out_c, kernel_size, n_convs, use_bn))
            in_c = out_c
        self.features = nn.Sequential(*stages)

        if global_pool:
            # GAP elimina a maior parte dos parâmetros da cabeça (que no
            # flatten cresce com a resolução) e age como regularizador.
            self.pool = nn.AdaptiveAvgPool2d(1)
            feat_dim = in_c
        else:
            self.pool = nn.Identity()
            feat_dim = in_c * (img_size // (2**blocks)) ** 2

        # Dropout só na cabeça: é onde está a maior parte dos parâmetros e o
        # risco de overfitting; nas convs o BN já regulariza.
        if fc_dim:
            head = [
                nn.Dropout(dropout),
                nn.Linear(feat_dim, fc_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(fc_dim, NUM_CLASSES),
            ]
        else:
            head = [nn.Dropout(dropout), nn.Linear(feat_dim, NUM_CLASSES)]
        self.classifier = nn.Sequential(nn.Flatten(), *head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


class ResidualCNN(BaselineCNN):
    """Mesma interface da BaselineCNN, trocando só o tipo de bloco.

    Herdar garante que "residual vs. não residual" seja a única diferença
    entre as duas: cabeça, filtros e pooling são o mesmo código.
    """

    block_cls = ResidualBlock
    model_type = "residual"


def build_cnn(residual: bool = False, **kwargs) -> BaselineCNN:
    """Permite tratar "residual" como mais um argumento de ablação."""
    return (ResidualCNN if residual else BaselineCNN)(**kwargs)
