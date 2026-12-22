<div align="center">

# 🧠 Deep Vision Classification

**A CNN built from scratch vs. ImageNet transfer learning on CIFAR-10, compared under the same rules in PyTorch.**

<a href="README.md"><img src="assets/lang-en.svg" height="40" alt="Read in English"></a>&nbsp;
<a href="README.pt-BR.md"><img src="assets/lang-pt-br.svg" height="40" alt="Ler em Português"></a>

<br/><br/>

<a href="https://www.python.org/"><img src="https://skillicons.dev/icons?i=python" height="48" alt="Python" title="Python"></a>&nbsp;
<a href="https://pytorch.org/"><img src="https://skillicons.dev/icons?i=pytorch" height="48" alt="PyTorch" title="PyTorch"></a>&nbsp;
<a href="https://developer.nvidia.com/cuda-zone"><img src="https://cdn.simpleicons.org/nvidia/76B900" height="48" alt="CUDA" title="CUDA"></a>&nbsp;
<a href="https://jupyter.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/jupyter/jupyter-original.svg" height="48" alt="Jupyter" title="Jupyter"></a>

</div>

---

## 📖 About

**Deep Vision Classification** answers a simple question: how far can a small CNN built from scratch go, and how much does transfer learning really add?

To find out, it trains **11 models** on CIFAR-10: a custom CNN with three variations, and ResNet18 and EfficientNet-B0 pre-trained on ImageNet, each with three fine-tuning strategies. Every run shares the same **data split**, **seed** and **optimizer**, so differences in accuracy can be attributed to the model.

## ✨ Highlights

- 🏆 **96.85% test accuracy** with EfficientNet-B0 and full fine-tuning.
- 🧱 **Custom CNN from scratch**: 89.94% on the test set after about 4 minutes of training.
- 🔬 **Controlled experiments**: each CNN variation changes a single part of the architecture.
- ❄️ **Three transfer learning strategies**: `frozen`, `partial` and `full`.
- 🔒 **Isolated test set**: used only once the models have been chosen on validation.
- 📊 **Traceable results**: every run saves its configuration, history, timings and metrics as JSON.
- 💻 **Laptop friendly**: everything was trained on an RTX 3050 with 4 GB of VRAM.

## 🏆 Results

| Model | Validation | Test | Parameters | Training | Inference |
|-------|:---:|:---:|:---:|:---:|:---:|
| 🥇 **EfficientNet-B0**, full fine-tuning | 96.82% | **96.85%** | 4.02 M | 68.3 min | 3.12 ms/img |
| 🥈 **ResNet18**, full fine-tuning | 95.70% | **95.58%** | 11.18 M | 47.1 min | 2.00 ms/img |
| 🥉 **Custom CNN**, 64 filters | 90.68% | **89.94%** | 2.20 M | 3.9 min | 0.35 ms/img |
| **Custom CNN**, baseline | 88.74% | **87.53%** | 0.81 M | 2.0 min | 0.29 ms/img |

Only the baseline and the winners on validation went to the test set. Validation accuracy for all 11 runs:

<div align="center">
<img src="assets/accuracy_by_model.png" alt="Validation accuracy of all 11 models" width="800">
</div>

### 💡 What we learned

- **Fine-tuning pays off.** Training more layers increased accuracy in both pre-trained networks. With a frozen backbone, ResNet18 (87.72%) fell below the baseline CNN (88.74%).
- **Pre-training matters.** The same ResNet18 reached 95.70% with ImageNet weights and 92.48% without them.
- **Width beat residual blocks.** Doubling the filters added 1.9 points to the custom CNN; residual blocks added only 0.1.
- **Small is cheap.** The 64-filter CNN trains about 17 times faster than EfficientNet-B0 and lands 6.9 points behind on the test set.

<details>
<summary>🔍 <b>Confusion matrix of the best model</b></summary>

<br/>

The most common mistake is between cats and dogs: 3.9% of cats were classified as dogs.

<div align="center">
<img src="assets/confusion_matrix.png" alt="Confusion matrix of EfficientNet-B0 on the test set" width="650">
</div>

</details>

## 🏗️ Architecture

```mermaid
flowchart TD
    D[("CIFAR-10<br/>60,000 images")] --> S["Fixed split<br/><code>src/pipeline.py</code>"]
    S -->|"45,000 train / 5,000 validation"| C["🧱 Custom CNN, 32 px<br/><code>models/baseline.py</code>"]
    S -->|"45,000 train / 5,000 validation"| T["❄️ Pre-trained networks, 224 px<br/><code>models/pretrained.py</code>"]
    C --> R["Results per run<br/><code>results/*.json</code>"]
    T --> R
    R --> B["Best models on validation"]
    B --> E["🏆 Final evaluation<br/><code>04_avaliacao_final.ipynb</code>"]
    S -->|"10,000 test images"| E
```

**The baseline CNN** stacks three convolutional blocks, each with two 3×3 convolutions, batch normalization, ReLU and max pooling:

```
┌─────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌────────┐   ┌────────────┐
│  Image  │   │ Block 1  │   │ Block 2  │   │ Block 3  │   │ Dense  │   │   Output   │
│ 32×32×3 │ → │ 16×16×32 │ → │  8×8×64  │ → │ 4×4×128  │ → │  256   │ → │ 10 classes │
└─────────┘   └──────────┘   └──────────┘   └──────────┘   └────────┘   └────────────┘
```

## 🧪 Experiments

**Custom CNN**: one change at a time.

| Variation | Change from the baseline | Validation | Parameters |
|-----------|--------------------------|:---:|:---:|
| Baseline | 3 blocks, 32 initial filters | 88.74% | 0.81 M |
| Residual blocks | Shortcut added to each block | 88.88% | 0.83 M |
| ⭐ 64 filters | Twice the filters in every block | **90.68%** | 2.20 M |
| Global average pooling | Replaces flatten before the classifier | 87.52% | 0.32 M |

**Transfer learning**: validation accuracy by strategy.

| Strategy | What is trained | ResNet18 | EfficientNet-B0 |
|----------|-----------------|:---:|:---:|
| `frozen` | Only the new classifier | 87.72% | 91.90% |
| `partial` | Last stage and classifier | 95.28% | 95.68% |
| ⭐ `full` | The whole network | **95.70%** | **96.82%** |
| From scratch | The whole network, no ImageNet weights | 92.48% | not tested |

**Training setup**: the same for every run, except batch size.

| Setting | Value |
|---------|-------|
| Epochs | 30 |
| Optimizer | AdamW, learning rate `1e-3`, weight decay `5e-4` |
| Scheduler | Cosine |
| Batch size | 128 for the custom CNN, 64 for the 224 px networks |
| Split | 45,000 train / 5,000 validation, stratified, seed `42` |

> 💡 The 224 px networks use batch 64 because full fine-tuning of EfficientNet-B0 with batch 128 did not fit in 4 GB of VRAM.

## 🚀 Getting started

### Prerequisites

- Python (the results here used 3.12)
- An NVIDIA GPU with CUDA, or a free GPU on [Google Colab](#-no-gpu-use-google-colab)

### Install

```bash
git clone https://github.com/davimoljo/deep-vision-classification.git
cd deep-vision-classification

python -m venv .venv
source .venv/bin/activate      # Windows (PowerShell): .venv\Scripts\Activate.ps1
```

To train on a GPU, first install PyTorch with CUDA using the command given at [pytorch.org](https://pytorch.org/get-started/locally/). On Windows, the default `pip` install is CPU-only. Then:

```bash
pip install -r requirements.txt
```

### Run

Open the folder in VS Code or Jupyter, select the `.venv` kernel and run the notebooks in order, one at a time:

| # | Notebook | What it does | Time on an RTX 3050 |
|---|----------|--------------|---------------------|
| 1 | `01_baseline.ipynb` | Trains the baseline CNN | ~2 min |
| 2 | `02a_blocos_residuais.ipynb` | Variation: residual blocks | ~2 min |
| 3 | `02b_filtros_64.ipynb` | Variation: 64 filters | ~4 min |
| 4 | `02c_global_average_pooling.ipynb` | Variation: global average pooling | ~2 min |
| 5 | `03_transfer.ipynb` | Trains ResNet18 and EfficientNet-B0 | ~4.2 h |
| 6 | `04_avaliacao_final.ipynb` | Evaluates the best models on the test set | a few minutes |

CIFAR-10 (about 170 MB) is downloaded on the first run.

> ⚠️ Trained weights are not in the repository, and notebook 04 needs them. Notebook 03 skips runs that already have saved results, so delete the `results/tl_*.json` files before running it to train the models again.

### 🌐 No GPU? Use Google Colab

Open a notebook in [Colab](https://colab.research.google.com/github/davimoljo/deep-vision-classification) and choose a T4 GPU runtime. The first cell clones the repository, installs the dependencies and asks for Google Drive access to save results and weights.

## 📁 Project structure

```
deep-vision-classification/
├── models/       ⭐ custom CNN, pre-trained networks and model factory
├── src/          data pipeline, training, evaluation and plots
├── notebooks/    experiments, from the baseline to the final evaluation
├── results/      metrics of each run (JSON) and tables (LaTeX)
├── figures/      training curves and confusion matrices (PDF)
├── artifacts/    data split and trained weights (weights not in Git)
└── assets/       images used in this README
```

Code comments and notebooks are written in Portuguese.

## 👥 Authors

**Davi Moljo Domingues**: [@davimoljo](https://github.com/davimoljo) · **Ryan Alvim**: [@RyanPAlvim](https://github.com/RyanPAlvim) · **Gustavo Bersan**: [@Bersan121](https://github.com/Bersan121) · **Murilo**: [@Murilo19Dz9](https://github.com/Murilo19Dz9)

<div align="center">

⭐ If you found this project interesting, consider giving it a star!

</div>
