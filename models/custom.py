"""Rede Própria (CustomCNN) para classificação no CIFAR-10.

Arquitetura moderna e modular para experimentação do grupo:
- Blocos convolucionais com suporte a conexões residuais (Residual Shortcuts)
- Módulo de atenção por canal (Squeeze-and-Excitation - SE) opcional
- Normalização por lote (Batch Normalization)
- Ativação configurável (ReLU, SiLU, GELU, LeakyReLU)
- Global Average Pooling (GAP) para redução drástica de parâmetros na cabeça
- Classificador com Dropout configurável para regularização contra overfitting
"""

from __future__ import annotations

import torch
import torch.nn as nn

NUM_CLASSES = 10


def _get_activation(act_name: str) -> nn.Module:
    act = act_name.lower()
    if act == "relu":
        return nn.ReLU(inplace=True)
    if act == "gelu":
        return nn.GELU()
    if act == "silu":
        return nn.SiLU(inplace=True)
    if act == "leaky_relu":
        return nn.LeakyReLU(0.1, inplace=True)
    raise ValueError(f"Ativação desconhecida: {act_name}. Opções: relu, gelu, silu, leaky_relu")


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (SE): mecanismo de atenção por canal."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid_channels = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid_channels, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class CustomBlock(nn.Module):
    """Bloco convolucional da rede própria com opção residual e SE-attention.

    Fluxo:
    x -> [Conv -> BN -> Act] x n_convs -> SE? -> (+ Shortcut(x)) -> Act -> Pool?
    """

    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel_size: int = 3,
        n_convs: int = 2,
        use_bn: bool = True,
        use_residual: bool = True,
        use_se: bool = False,
        activation: str = "relu",
        pool: bool = True,
    ):
        super().__init__()
        self.use_residual = use_residual
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()

        layers = []
        for i in range(n_convs):
            c_in = in_c if i == 0 else out_c
            c_out = out_c
            is_last = i == n_convs - 1

            layers.append(nn.Conv2d(c_in, c_out, kernel_size, padding=kernel_size // 2, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(c_out))

            # Se for residual, a última ativação ocorre APÓS a soma do atalho
            if not (use_residual and is_last):
                layers.append(_get_activation(activation))

        if use_se:
            layers.append(SEBlock(out_c))

        self.conv_branch = nn.Sequential(*layers)

        if use_residual:
            if in_c != out_c:
                shortcut_layers = [nn.Conv2d(in_c, out_c, 1, bias=not use_bn)]
                if use_bn:
                    shortcut_layers.append(nn.BatchNorm2d(out_c))
                self.shortcut = nn.Sequential(*shortcut_layers)
            else:
                self.shortcut = nn.Identity()
            self.final_act = _get_activation(activation)
        else:
            self.shortcut = None
            self.final_act = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.conv_branch(x)
        if self.use_residual and self.shortcut is not None:
            res = self.final_act(res + self.shortcut(x))
        return self.pool(res)


class CustomCNN(nn.Module):
    """Rede Convolucional Própria do Grupo.

    Projetada especificamente para CIFAR-10 com arquitetura moderna e flexível:
    - Estágios hierárquicos com canais progressivos (ex: 32 -> 64 -> 128 -> 256)
    - Conexões residuais opcionais para fluxo de gradiente estável
    - Atenção por canal Squeeze-and-Excitation (SE) opcional
    - Global Average Pooling (GAP) para manter poucos parâmetros e evitar overfitting
    - Cabeça densa com Dropout e Batch Normalization
    """

    model_type = "custom"

    def __init__(
        self,
        channels: list[int] | tuple[int, ...] = (32, 64, 128, 256),
        blocks_per_stage: int = 2,
        kernel_size: int = 3,
        use_bn: bool = True,
        use_residual: bool = True,
        use_se: bool = True,
        activation: str = "relu",
        dropout: float = 0.3,
        fc_dim: int | None = 256,
        global_pool: bool = True,
        num_classes: int = NUM_CLASSES,
        img_size: int = 32,
    ):
        super().__init__()
        channels = list(channels)

        # Salva a configuração para persistência em JSON e avaliação posterior
        self.config = dict(
            type=self.model_type,
            channels=channels,
            blocks_per_stage=blocks_per_stage,
            kernel_size=kernel_size,
            use_bn=use_bn,
            use_residual=use_residual,
            use_se=use_se,
            activation=activation,
            dropout=dropout,
            fc_dim=fc_dim,
            global_pool=global_pool,
            num_classes=num_classes,
            img_size=img_size,
        )

        stages = []
        in_c = 3
        current_res = img_size

        for s_idx, out_c in enumerate(channels):
            # O último bloco de cada estágio aplica downsampling (pooling) se a resolução permitir
            can_pool = current_res > 2
            for b_idx in range(blocks_per_stage):
                is_last_in_stage = b_idx == blocks_per_stage - 1
                pool_this = is_last_in_stage and can_pool
                stages.append(
                    CustomBlock(
                        in_c=in_c,
                        out_c=out_c,
                        kernel_size=kernel_size,
                        n_convs=1,
                        use_bn=use_bn,
                        use_residual=use_residual,
                        use_se=use_se if is_last_in_stage else False,
                        activation=activation,
                        pool=pool_this,
                    )
                )
                in_c = out_c
                if pool_this:
                    current_res //= 2

        self.features = nn.Sequential(*stages)

        if global_pool:
            self.pool = nn.AdaptiveAvgPool2d(1)
            feat_dim = in_c
        else:
            self.pool = nn.Identity()
            feat_dim = in_c * (current_res ** 2)

        # Cabeça de classificação
        head_layers: list[nn.Module] = []
        if fc_dim:
            head_layers += [
                nn.Dropout(dropout),
                nn.Linear(feat_dim, fc_dim),
                _get_activation(activation),
                nn.Dropout(dropout),
                nn.Linear(fc_dim, num_classes),
            ]
        else:
            head_layers += [
                nn.Dropout(dropout),
                nn.Linear(feat_dim, num_classes),
            ]

        self.classifier = nn.Sequential(nn.Flatten(), *head_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        pooled = self.pool(feat)
        return self.classifier(pooled)


def build_custom_cnn(
    channels: list[int] | tuple[int, ...] = (32, 64, 128, 256),
    blocks_per_stage: int = 2,
    kernel_size: int = 3,
    use_bn: bool = True,
    use_residual: bool = True,
    use_se: bool = True,
    activation: str = "relu",
    dropout: float = 0.3,
    fc_dim: int | None = 256,
    global_pool: bool = True,
    **kwargs,
) -> CustomCNN:
    """Função fábrica para a Rede Própria (CustomCNN).

    Permite instanciar a rede padrão pré-configurada ou ajustar hiperparâmetros
    arquiteturais facilmente.
    """
    return CustomCNN(
        channels=channels,
        blocks_per_stage=blocks_per_stage,
        kernel_size=kernel_size,
        use_bn=use_bn,
        use_residual=use_residual,
        use_se=use_se,
        activation=activation,
        dropout=dropout,
        fc_dim=fc_dim,
        global_pool=global_pool,
        **kwargs,
    )
