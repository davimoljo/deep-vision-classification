<div align="center">

# 🧠 Deep Vision Classification

**Uma CNN criada do zero contra transfer learning do ImageNet no CIFAR-10, comparadas sob as mesmas regras em PyTorch.**

<a href="README.md"><img src="assets/lang-en.svg" height="40" alt="Read in English"></a>&nbsp;
<a href="README.pt-BR.md"><img src="assets/lang-pt-br.svg" height="40" alt="Ler em Português"></a>

<br/><br/>

<a href="https://www.python.org/"><img src="https://skillicons.dev/icons?i=python" height="48" alt="Python" title="Python"></a>&nbsp;
<a href="https://pytorch.org/"><img src="https://skillicons.dev/icons?i=pytorch" height="48" alt="PyTorch" title="PyTorch"></a>&nbsp;
<a href="https://developer.nvidia.com/cuda-zone"><img src="https://cdn.simpleicons.org/nvidia/76B900" height="48" alt="CUDA" title="CUDA"></a>&nbsp;
<a href="https://jupyter.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/jupyter/jupyter-original.svg" height="48" alt="Jupyter" title="Jupyter"></a>

</div>

---

## 📖 Sobre

O **Deep Vision Classification** responde a uma pergunta simples: até onde vai uma CNN pequena criada do zero, e quanto o transfer learning realmente acrescenta?

Para descobrir, o projeto treina **11 modelos** no CIFAR-10: uma CNN própria com três variações, além da ResNet18 e da EfficientNet-B0 pré-treinadas no ImageNet, cada uma com três estratégias de ajuste. Todos os treinamentos usam a mesma **divisão dos dados**, a mesma **semente** e o mesmo **otimizador**, para que as diferenças de acurácia possam ser atribuídas ao modelo.

## ✨ Destaques

- 🏆 **96,85% de acurácia no teste** com a EfficientNet-B0 e fine-tuning completo.
- 🧱 **CNN própria criada do zero**: 89,94% no teste com cerca de 4 minutos de treino.
- 🔬 **Experimentos controlados**: cada variação da CNN muda um único elemento da arquitetura.
- ❄️ **Três estratégias de transfer learning**: `frozen`, `partial` e `full`.
- 🔒 **Teste isolado**: usado só depois da escolha dos modelos pela validação.
- 📊 **Resultados rastreáveis**: cada treinamento salva configuração, histórico, tempos e métricas em JSON.
- 💻 **Roda em notebook**: tudo foi treinado em uma RTX 3050 com 4 GB de VRAM.

## 🏆 Resultados

| Modelo | Validação | Teste | Parâmetros | Treino | Inferência |
|--------|:---:|:---:|:---:|:---:|:---:|
| 🥇 **EfficientNet-B0**, fine-tuning completo | 96,82% | **96,85%** | 4,02 M | 68,3 min | 3,12 ms/img |
| 🥈 **ResNet18**, fine-tuning completo | 95,70% | **95,58%** | 11,18 M | 47,1 min | 2,00 ms/img |
| 🥉 **CNN própria**, 64 filtros | 90,68% | **89,94%** | 2,20 M | 3,9 min | 0,35 ms/img |
| **CNN própria**, baseline | 88,74% | **87,53%** | 0,81 M | 2,0 min | 0,29 ms/img |

Só a baseline e os vencedores na validação foram para o teste. Acurácia de validação dos 11 treinamentos:

<div align="center">
<img src="assets/accuracy_by_model.png" alt="Acurácia de validação dos 11 modelos" width="800">
</div>

### 💡 O que aprendemos

- **O fine-tuning compensa.** Treinar mais camadas aumentou a acurácia nas duas redes pré-treinadas. Com o backbone congelado, a ResNet18 (87,72%) ficou abaixo da CNN baseline (88,74%).
- **O pré-treino faz diferença.** A mesma ResNet18 chegou a 95,70% com os pesos do ImageNet e a 92,48% sem eles.
- **A largura superou os blocos residuais.** Dobrar os filtros rendeu 1,9 ponto à CNN própria; os blocos residuais, só 0,1.
- **A rede pequena é barata.** A CNN com 64 filtros treina cerca de 17 vezes mais rápido que a EfficientNet-B0 e fica 6,9 pontos atrás no teste.

<details>
<summary>🔍 <b>Matriz de confusão do melhor modelo</b></summary>

<br/>

O erro mais comum é entre gatos e cachorros: 3,9% dos gatos foram classificados como cachorro.

<div align="center">
<img src="assets/confusion_matrix.png" alt="Matriz de confusão da EfficientNet-B0 no teste" width="650">
</div>

</details>

## 🏗️ Arquitetura

```mermaid
flowchart TD
    D[("CIFAR-10<br/>60.000 imagens")] --> S["Divisão fixa<br/><code>src/pipeline.py</code>"]
    S -->|"45.000 treino / 5.000 validação"| C["🧱 CNN própria, 32 px<br/><code>models/baseline.py</code>"]
    S -->|"45.000 treino / 5.000 validação"| T["❄️ Redes pré-treinadas, 224 px<br/><code>models/pretrained.py</code>"]
    C --> R["Resultados por treinamento<br/><code>results/*.json</code>"]
    T --> R
    R --> B["Melhores modelos na validação"]
    B --> E["🏆 Avaliação final<br/><code>04_avaliacao_final.ipynb</code>"]
    S -->|"10.000 imagens de teste"| E
```

**A CNN baseline** empilha três blocos convolucionais, cada um com duas convoluções 3×3, batch normalization, ReLU e max pooling:

```
┌─────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌────────┐   ┌────────────┐
│ Imagem  │   │ Bloco 1  │   │ Bloco 2  │   │ Bloco 3  │   │ Densa  │   │   Saída    │
│ 32×32×3 │ → │ 16×16×32 │ → │  8×8×64  │ → │ 4×4×128  │ → │  256   │ → │ 10 classes │
└─────────┘   └──────────┘   └──────────┘   └──────────┘   └────────┘   └────────────┘
```

## 🧪 Experimentos

**CNN própria**: uma mudança por vez.

| Variação | Mudança em relação à baseline | Validação | Parâmetros |
|----------|-------------------------------|:---:|:---:|
| Baseline | 3 blocos, 32 filtros iniciais | 88,74% | 0,81 M |
| Blocos residuais | Atalho somado em cada bloco | 88,88% | 0,83 M |
| ⭐ 64 filtros | Dobro de filtros em todos os blocos | **90,68%** | 2,20 M |
| Global average pooling | Substitui o flatten antes do classificador | 87,52% | 0,32 M |

**Transfer learning**: acurácia de validação por estratégia.

| Estratégia | O que é treinado | ResNet18 | EfficientNet-B0 |
|------------|------------------|:---:|:---:|
| `frozen` | Só o novo classificador | 87,72% | 91,90% |
| `partial` | Último estágio e classificador | 95,28% | 95,68% |
| ⭐ `full` | A rede inteira | **95,70%** | **96,82%** |
| Do zero | A rede inteira, sem pesos do ImageNet | 92,48% | não testado |

**Configuração de treino**: igual em todos os treinamentos, exceto o tamanho do batch.

| Parâmetro | Valor |
|-----------|-------|
| Épocas | 30 |
| Otimizador | AdamW, learning rate `1e-3`, weight decay `5e-4` |
| Scheduler | Cosine |
| Tamanho do batch | 128 na CNN própria, 64 nas redes em 224 px |
| Divisão | 45.000 treino / 5.000 validação, estratificada, semente `42` |

> 💡 As redes em 224 px usam batch 64 porque o fine-tuning completo da EfficientNet-B0 com batch 128 não coube em 4 GB de VRAM.

## 🚀 Como rodar

### Pré-requisitos

- Python (os resultados daqui usaram o 3.12)
- Uma GPU NVIDIA com CUDA, ou uma GPU gratuita no [Google Colab](#-sem-gpu-use-o-google-colab)

### Instalação

```bash
git clone https://github.com/davimoljo/deep-vision-classification.git
cd deep-vision-classification

python -m venv .venv
source .venv/bin/activate      # Windows (PowerShell): .venv\Scripts\Activate.ps1
```

Para treinar na GPU, instale antes o PyTorch com CUDA usando o comando indicado em [pytorch.org](https://pytorch.org/get-started/locally/). No Windows, a instalação padrão pelo `pip` é só para CPU. Depois:

```bash
pip install -r requirements.txt
```

### Execução

Abra a pasta no VS Code ou no Jupyter, selecione o kernel do `.venv` e execute os notebooks em ordem, um por vez:

| # | Notebook | O que faz | Tempo em uma RTX 3050 |
|---|----------|-----------|-----------------------|
| 1 | `01_baseline.ipynb` | Treina a CNN baseline | ~2 min |
| 2 | `02a_blocos_residuais.ipynb` | Variação: blocos residuais | ~2 min |
| 3 | `02b_filtros_64.ipynb` | Variação: 64 filtros | ~4 min |
| 4 | `02c_global_average_pooling.ipynb` | Variação: global average pooling | ~2 min |
| 5 | `03_transfer.ipynb` | Treina a ResNet18 e a EfficientNet-B0 | ~4,2 h |
| 6 | `04_avaliacao_final.ipynb` | Avalia os melhores modelos no teste | poucos minutos |

O CIFAR-10 (cerca de 170 MB) é baixado na primeira execução.

> ⚠️ Os pesos treinados não estão no repositório, e o notebook 04 precisa deles. O notebook 03 pula os treinamentos que já têm resultado salvo, então apague os arquivos `results/tl_*.json` antes de executá-lo para treinar os modelos de novo.

### 🌐 Sem GPU? Use o Google Colab

Abra um notebook no [Colab](https://colab.research.google.com/github/davimoljo/deep-vision-classification) e escolha um ambiente com GPU T4. A primeira célula clona o repositório, instala as dependências e pede acesso ao Google Drive para salvar os resultados e os pesos.

## 📁 Estrutura do projeto

```
deep-vision-classification/
├── models/       ⭐ CNN própria, redes pré-treinadas e factory de modelos
├── src/          pipeline de dados, treino, avaliação e gráficos
├── notebooks/    experimentos, da baseline à avaliação final
├── results/      métricas de cada treinamento (JSON) e tabelas (LaTeX)
├── figures/      curvas de treino e matrizes de confusão (PDF)
├── artifacts/    divisão dos dados e pesos treinados (pesos fora do Git)
└── assets/       imagens deste README
```

Os comentários do código e os notebooks estão em português.

## 👥 Autores

**Davi Moljo Domingues**: [@davimoljo](https://github.com/davimoljo) · **Ryan Alvim**: [@RyanPAlvim](https://github.com/RyanPAlvim) · **Gustavo Bersan**: [@Bersan121](https://github.com/Bersan121) · **Murilo**: [@Murilo19Dz9](https://github.com/Murilo19Dz9)

<div align="center">

⭐ Se você achou este projeto interessante, considere deixar uma estrela!

</div>
