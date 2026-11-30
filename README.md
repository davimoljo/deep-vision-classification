# deep-vision-classification

Trabalho prático de Visão Computacional (UFJF): classificação do CIFAR-10 com
uma CNN de referência (baseline + variações arquiteturais) e com transfer learning
a partir de redes pré-treinadas no ImageNet. Entrega: 01/12/2026.

## Estrutura do Repositório

```
models/
  baseline.py               # BaselineCNN, ResidualCNN e blocos de variações
  pretrained.py             # Transfer learning (torchvision): ResNet18 e EfficientNet-B0 no trabalho
  factory.py                # Reconstrução de modelos a partir dos configs salvos
src/
  pipeline.py               # dados, laço de treino (fit), métricas e avaliação
  plots.py                  # figuras, matriz de confusão e tabelas comparativas
notebooks/
  01_baseline.ipynb                 # CNN de referência
  02a_blocos_residuais.ipynb        # Variação 1: blocos residuais ao invés de convolucionais
  02b_filtros_64.ipynb              # Variação 2: 64 filtros iniciais ao invés de 32
  02c_global_average_pooling.ipynb  # Variação 3: Global Average Pooling (GAP) ao invés de Flatten
  03_transfer.ipynb                 # ResNet18 e EfficientNet-B0 x 3 estratégias + ResNet18 do zero
  04_avaliacao_final.ipynb          # teste, só para as configs escolhidas na validação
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
2. Abra qualquer notebook em `notebooks/` (por exemplo, `notebooks/01_baseline.ipynb`).
3. No canto superior direito, clique em **Select Kernel** → **Jupyter Kernel** → selecione **Python (redes_neurais - GPU)**.
4. Execute as células na ordem. A primeira célula (Setup) detecta automaticamente sua GPU local e imprime o dispositivo e a VRAM disponível (ex.: `NVIDIA GeForce RTX 3050 Laptop GPU`, 3.68 GB).
5. As saídas (`results/*.json`, `figures/*.pdf` e `artifacts/*.pth`) são salvas diretamente no repositório local.

#### 3. Ordem de execução e reprodução

Os notebooks devem ser executados nesta ordem, **na mesma máquina**:

```
01_baseline → 02a / 02b / 02c (qualquer ordem) → 03_transfer → 04_avaliacao_final
```

- O CIFAR-10 é baixado automaticamente para `data/` (~170 MB) na primeira execução.
- Os pesos (`artifacts/*.pth`) **não são versionados** (`.gitignore`). O notebook 04 carrega os pesos da melhor época de cada modelo selecionado, então só funciona depois de os notebooks 01–03 terem sido executados na mesma máquina. Os JSONs em `results/` (versionados) trazem todas as métricas, históricos e configurações, inclusive para quem não for retreinar.
- Runs que já têm JSON em `results/` são puladas no notebook 03; para refazer uma run, apague o JSON correspondente.
- Execute um notebook por vez: os tempos de treino e de inferência registrados nos JSONs são usados na comparação de custo computacional.

**Hardware e tempos dos resultados versionados** (todas as runs na mesma máquina):

| Item | Valor |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB de VRAM) |
| Software | Python 3.12, PyTorch com CUDA, precisão mista (AMP) |
| CNN própria (01, 02a–c), 32 px | 1,8 a 3,9 min por run (30 épocas) |
| Transfer learning (03), 224 px | 17 a 68 min por run; ~4,2 h de treino para as 7 runs |
| Avaliação no teste (04) | poucos minutos (só inferência) |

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
  Define a `BaselineCNN` parametrizada e `ResidualCNN`. Utilizada em `01_baseline.ipynb` e nos notebooks de variações (`02a_blocos_residuais.ipynb`, `02b_filtros_64.ipynb`, `02c_global_average_pooling.ipynb`) para garantir testes controlados ("uma alteração por vez").
- **`models/pretrained.py`**:
  Configura os modelos pré-treinados no ImageNet (torchvision) para as três estratégias de transfer learning: `frozen` (só o classificador é treinado), `partial` (último estágio convolucional + classificador) e `full` (rede inteira). O módulo suporta seis arquiteturas (ResNet-18/50, VGG-16, DenseNet-121, MobileNet-V2, EfficientNet-B0), mas **o trabalho usa apenas ResNet18 e EfficientNet-B0**, definidas em `ARCHS` no notebook 03. O notebook também treina a ResNet18 sem pesos pré-treinados (`tl_resnet18_scratch`) para isolar o efeito do ImageNet.
- **`models/factory.py`**:
  Função `build_from_config(config)` para reconstruir qualquer modelo fielmente a partir do JSON de resultados no momento da avaliação final no conjunto de teste (`04_avaliacao_final.ipynb`).

---

## Regras do Enunciado e Como o Código as Garante

| Regra | Onde |
|---|---|
| Split fixo em todos os experimentos | `build_split()` grava `artifacts/split_indices.npz` (estratificado, 45.000/5.000, seed 42), versionado no git; se o arquivo existe, nunca é regerado |
| Teste intocado até o fim | `fit()` usa só treino/validação; `evaluate_on_test()` só é chamado no notebook 04 |
| Hiperparâmetros constantes | `DEFAULTS` em `pipeline.py` (30 épocas, batch 128, AdamW, lr 1e-3, weight decay 5e-4, scheduler cosine), usado em todas as runs. **Exceção documentada:** no transfer learning (notebook 03) o batch é 64 (`BATCH_TL`), porque com batch 128 em 224 px o fine-tuning completo da EfficientNet-B0 não coube nos 4 GB da RTX 3050; o valor é o mesmo para todas as redes e estratégias do transfer, mantendo a comparação entre elas justa |
| Resolução de entrada | 32 px na CNN própria; 224 px nas redes pré-treinadas, a resolução em que foram pré-treinadas no ImageNet |
| Uma característica por vez | Cada variação (notebooks 02a, 02b, 02c) altera exatamente um argumento sobre a baseline |
| Teste da melhor CNN e da melhor estratégia de cada arquitetura pré-treinada | Seleção automática pela validação no notebook 04: a melhor entre baseline e variações (02a–c) e a melhor estratégia de **cada** rede pré-treinada (ResNet18 e EfficientNet-B0); a baseline é testada também, como referência. A run treinada do zero não concorre |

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

---

## Resultados Finais (conjunto de teste)

Configurações escolhidas pela acurácia de validação (notebook 04). Tabela completa em `results/final.tex` e matrizes de confusão em `figures/confusao_*.pdf`.

| Modelo | Validação | Teste | Parâmetros | Tempo de treino |
|---|---|---|---|---|
| EfficientNet-B0 (`full`) | 96,82% | **96,85%** | 4,0 M | 68,3 min |
| ResNet18 (`full`) | 95,70% | **95,58%** | 11,2 M | 47,1 min |
| CNN própria: 64 filtros (`filtros_64`) | 90,68% | **89,94%** | 2,2 M | 3,9 min |
| Baseline (referência) | 88,74% | **87,53%** | 815 mil | 2,0 min |
