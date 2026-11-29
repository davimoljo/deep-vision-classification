# deep-vision-classification

Trabalho prático de Visão Computacional (UFJF): classificação do CIFAR-10 com
uma CNN própria (baseline + ablações), rede própria modular e com transfer learning
a partir de redes pré-treinadas no ImageNet. Entrega: 01/12/2026.

## Estrutura do Repositório

```
models/
  baseline.py               # BaselineCNN, ResidualCNN e blocos de ablações
  custom.py                 # Rede Própria (CustomCNN) modular (Residual, SE, GAP)
  pretrained.py             # Transfer learning torchvision (ResNet, VGG, etc.)
  factory.py                # Reconstrução de modelos a partir dos configs salvos
src/
  pipeline.py               # dados, laço de treino (fit), métricas e avaliação
  plots.py                  # figuras, matriz de confusão e tabelas comparativas
notebooks/
  01_baseline.ipynb         # CNN de referência
  01b_rede_propria.ipynb    # Rede própria desenvolvida na pasta models/
  02_ablacoes.ipynb         # uma mudança arquitetural por run
  03_transfer.ipynb         # redes pré-treinadas x estratégias
  04_avaliacao_final.ipynb  # teste, só para as configs escolhidas na validação
artifacts/                  # split_indices.npz (versionado) e pesos .pth (ignorados)
results/                    # um JSON por run + tabelas .tex
figures/                    # figuras em PDF e curvas de perda/acurácia
```

> **Separação de responsabilidades:**
> - As **definições e hiperparâmetros de arquitetura** dos modelos ficam isolados na pasta `models/`.
> - Os **notebooks são finos**: apenas carregam os dados, instanciam os modelos via `models/`, chamam o treino (`fit`) e geram gráficos (`plot_curves`).
> - A lógica de treino, reprodutibilidade (sementes) e métricas fica centralizada em `src/pipeline.py`.

---

## Como Rodar

Você pode rodar tanto com sua **GPU local** (mais rápido, sem limites de sessão) quanto no **Google Colab** (se algum integrante do grupo não tiver GPU NVIDIA).

### Opção A: Executar com GPU Local (Recomendado)

O pipeline utiliza aceleração CUDA e precisão mista automática (AMP) via PyTorch.

#### 1. Ativar o Ambiente com Suporte a CUDA

Se você já possui o ambiente conda configurado (por exemplo, `redes_neurais`):
```bash
conda activate redes_neurais
```

Ou crie um ambiente e instale as dependências com suporte a CUDA:
```bash
# Dependências do projeto
pip install -r requirements.txt
```

Para registrar o kernel do ambiente para uso no VS Code / Jupyter:
```bash
python -m ipykernel install --user --name redes_neurais --display-name "Python (redes_neurais - GPU)"
```

#### 2. Executar os Notebooks no VS Code ou Jupyter

1. Abra a pasta do projeto no VS Code:
   ```bash
   code .
   ```
2. Abra qualquer notebook em `notebooks/` (por exemplo, `notebooks/01_baseline.ipynb` ou `notebooks/01b_rede_propria.ipynb`).
3. No canto superior direito, clique em **Select Kernel** → **Jupyter Kernel** → selecione **Python (redes_neurais - GPU)**.
4. Execute as células na ordem. A primeira célula (Setup) detecta automaticamente sua GPU local e imprime o dispositivo e a VRAM disponível (ex.: `NVIDIA GeForce GTX 1060 6GB`).
5. As saídas (`results/*.json`, `figures/*.pdf` e `artifacts/*.pth`) são salvas diretamente no repositório local.

---

### Opção B: Executar via VS Code + Extensão do Google Colab

Caso alguém do grupo precise rodar em nuvem:

1. Em Extensões do VS Code (`Ctrl+Shift+X`), instale:
   - **Jupyter** (`ms-toolsai.jupyter`)
   - **Google Colab** (`google.colab`)
2. Abra o notebook desejado.
3. Clique em **Select Kernel** → **Colab** → **New Colab Server** (escolha **GPU T4**).
4. *(Recomendado)* Monte o Drive para persistir os pesos: `Ctrl+Shift+P` → **Colab: Mount Google Drive to Server...**.
5. Execute as células normalmente. A célula de Setup detecta o ambiente do Colab e configura o caminho compartilhado no Drive.

---

## Organização dos Modelos (`models/`)

A pasta `models/` isola as arquiteturas convolucionais:

- **`models/baseline.py`**:
  Define a `BaselineCNN` parametrizada e `ResidualCNN`. Utilizada em `01_baseline.ipynb` e `02_ablacoes.ipynb` para garantir testes controlados ("uma alteração por vez").
- **`models/custom.py`**:
  Contém a **Rede Própria (`CustomCNN`)** criada para o trabalho. Uma arquitetura modular com:
  - Estágios hierárquicos com canais progressivos (`[32, 64, 128, 256]`)
  - Conexões residuais com projeção 1x1 em transições de canais
  - Módulos de atenção por canal (*Squeeze-and-Excitation* - SE) opcionais
  - *Global Average Pooling* (GAP) para reduzir drasticamente o número de parâmetros na cabeça e evitar overfitting
  - Dropout e Batch Normalization configuráveis
  - Ativações configuráveis (`relu`, `gelu`, `silu`, `leaky_relu`)
- **`models/pretrained.py`**:
  Configura os modelos pré-treinados do torchvision (ResNet-18/50, VGG-16, DenseNet-121, MobileNet-V2, EfficientNet-B0) para as três estratégias de transfer learning (`frozen`, `partial`, `full`).
- **`models/factory.py`**:
  Função `build_from_config(config)` para reconstruir qualquer modelo fielmente a partir do JSON de resultados no momento da avaliação final no conjunto de teste (`04_avaliacao_final.ipynb`).

### Como Customizar a Rede Própria

Para experimentar novas configurações na rede própria, você pode:
1. Editar os padrões no arquivo [`models/custom.py`](file:///home/ryan/Ufjf/deep-vision-classification/models/custom.py), ou
2. Passar argumentos customizados diretamente em `build_custom_cnn(...)` no notebook `01b_rede_propria.ipynb`:
   ```python
   from models import build_custom_cnn

   model = build_custom_cnn(
       channels=[32, 64, 128, 256],
       blocks_per_stage=2,
       use_residual=True,
       use_se=True,
       dropout=0.3,
       activation="relu"
   )
   ```

---

## Regras do Enunciado e Como o Código as Garante

| Regra | Onde |
|---|---|
| Split fixo em todos os experimentos | `build_split()` grava `artifacts/split_indices.npz` (estratificado, 45.000/5.000, seed 42), versionado no git; se o arquivo existe, nunca é regerado |
| Teste intocado até o fim | `fit()` usa só treino/validação; `evaluate_on_test()` só é chamado no notebook 04 |
| Hiperparâmetros constantes | `DEFAULTS` em `pipeline.py`; os notebooks não os alteram dentro de um grupo de comparação |
| Uma característica por vez | Cada ablação é um dicionário com uma única chave sobre a baseline (`assert` no notebook 02) |
| Teste da melhor CNN e da melhor estratégia pré-treinada | Seleção automática pela validação no notebook 04 (inclui baseline, ablações e rede própria) |

---

## Saída de Cada Execução (`results/<run>.json`)

Cada execução salva automaticamente um arquivo JSON estruturado contendo:
- Hiperparâmetros de treino e semente
- Configuração completa do modelo para reprodutibilidade
- Dispositivo utilizado (GPU local / GPU Colab)
- Histórico por época (`train_loss`, `train_acc`, `val_loss`, `val_acc`, tempo)
- Total de parâmetros e parâmetros treináveis
- Melhor época e melhor acurácia de validação
- Tempo de treino total e tempo de inferência por imagem (em ms)
- Acurácia de teste e matriz de confusão (preenchidos no notebook 04)
