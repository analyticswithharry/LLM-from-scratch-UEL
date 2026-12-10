<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=220&section=header&text=TinyGPT&fontSize=70&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Mathematical%20and%20Computational%20Study%20of%20Large%20Language%20Models&descSize=18&descAlignY=58" alt="TinyGPT banner"/>

### A Transformer language model built from scratch: math, NumPy and PyTorch

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge" alt="Matplotlib"/>
</p>

<p>
  <img src="https://img.shields.io/badge/Architecture-Decoder--only%20Transformer-8A2BE2?style=flat-square" alt="Architecture"/>
  <img src="https://img.shields.io/badge/Parameters-74K-success?style=flat-square" alt="Parameters"/>
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square" alt="Status"/>
  <img src="https://img.shields.io/badge/GPU-Not%20required-blue?style=flat-square" alt="GPU"/>
  <img src="https://img.shields.io/badge/License-Educational-orange?style=flat-square" alt="License"/>
</p>

**Hemant Thapa** | Student ID `4084551` | University of East London

[u4084551@uel.ac.uk](mailto:u4084551@uel.ac.uk)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Project Objectives](#project-objectives)
- [Architecture](#architecture)
- [Key Equations](#key-equations)
- [Repository Structure](#repository-structure)
- [Notebook Roadmap](#notebook-roadmap)
- [Model Configuration](#model-configuration)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Results](#results)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [References](#references)
- [Author](#author)

---

## Overview

Large Language Models are often treated as black boxes. This project opens the box. It studies the **Transformer** architecture behind GPT-style models from both a **mathematical** and a **computational** point of view. Every component is derived, explained with tensor shapes, and then implemented step by step.

The final result is a small **decoder-only language model** that is trained, evaluated with validation loss and perplexity, and used to generate text with several decoding strategies.

> **Core idea:** understand each operation well enough to rebuild it, not just call a library.

---

## Project Objectives

| Area | Objective |
|---|---|
| Mathematics | Understand the foundations behind neural networks and language models |
| Representation | Learn how text becomes numbers through tokenization and embeddings |
| Attention | Derive self-attention, including Query, Key and Value matrices |
| Architecture | Build the full Transformer block from scratch |
| Training | Understand cross-entropy, backpropagation, gradient descent and AdamW |
| Generation | Train a small GPT-style model and generate text |
| Evaluation | Measure validation loss, perplexity and hyperparameter effects |

---

## Architecture

```mermaid
flowchart TD
    A[Raw Text] --> B[Tokenization<br/>text to token IDs]
    B --> C[Token Embedding + Positional Embedding]
    C --> D

    subgraph D [Transformer Block x L]
        direction TB
        E[LayerNorm] --> F[Masked Multi-Head Self-Attention]
        F --> G((+ Residual))
        G --> H[LayerNorm]
        H --> I[Feed-Forward Network, GELU]
        I --> J((+ Residual))
    end

    D --> K[Final LayerNorm]
    K --> L[Linear Output Layer<br/>logits]
    L --> M[Softmax<br/>next-token probabilities]
    M --> N[Decoding<br/>greedy, temperature, top-k, top-p]
    N -.->|append token and repeat| B

    style A fill:#1f6feb,stroke:#0d419d,color:#fff
    style B fill:#8957e5,stroke:#553098,color:#fff
    style C fill:#bf4b8a,stroke:#7d2457,color:#fff
    style F fill:#238636,stroke:#196c2e,color:#fff
    style I fill:#d29922,stroke:#9e6a03,color:#fff
    style L fill:#da3633,stroke:#a40e26,color:#fff
    style M fill:#1f6feb,stroke:#0d419d,color:#fff
    style N fill:#8957e5,stroke:#553098,color:#fff
```

| Component | Class | Purpose |
|---|---|---|
| Multi-head causal self-attention | `MultiHeadAttention` | Tokens gather information from earlier tokens |
| Feed-forward network (GELU) | `FeedForward` | Per-token nonlinear transformation |
| Pre-LayerNorm block | `TransformerBlock` | Attention + FFN with residual connections |
| Full language model | `TinyGPT` | Embeddings, blocks, output layer, `generate()` |
| Training loop | `TransformerTrainer` | Cross-entropy, AdamW, gradient clipping |
| Validation trainer | `ValidationTrainer` | Validation loss, perplexity, best checkpoint |

Built with `nn.Linear` layers only. No prebuilt `nn.TransformerEncoder` is used.

---

## Key Equations

**Scaled dot-product attention with causal mask**

```
Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) + M ) V
```

**Multi-head attention**

```
MHA(X) = Concat(head_1, ..., head_h) W_O
head_r = Attention(X W_Q^r, X W_K^r, X W_V^r)
```

**Pre-LayerNorm Transformer block**

```
H     = X + MHA(LN1(X))
X_out = H + FFN(LN2(H))
FFN(x) = GELU(x W1 + b1) W2 + b2
```

**Training objective**

```
Loss = -(1/N) * sum( log p(correct next token) )
PPL  = exp(Loss)
```

Full derivations, tensor shapes and worked examples are in the notebook.

---

## Repository Structure

```
.
├── 4084551_HemantThapa_LLM_Transformer_Project.ipynb
├── tinygpt_best.pt
├── experiment_results.csv
├── decoding_comparison.csv
├── requirements.txt
└── README.md
```

| File | Description |
|---|---|
| `4084551_HemantThapa_LLM_Transformer_Project.ipynb` | Theory, math, code, training and experiments |
| `tinygpt_best.pt` | Best model weights (lowest validation loss) |
| `experiment_results.csv` | Hyperparameter experiment results |
| `decoding_comparison.csv` | Decoding strategy comparison |
| `requirements.txt` | Python dependencies |

---

## Notebook Roadmap

| Chapter | Topic | Contents |
|---|---|---|
| **1** | Transformer Architecture | Input representation, Q/K/V, scaled attention, causal mask, multi-head attention, residuals, LayerNorm, FFN, next-token prediction |
| **2** | Mathematical Foundations | Linear algebra, NumPy attention demo on a 10-word poem, tiny NumPy Transformer |
| **3** | Training and Evaluation | Data preparation, training objective, validation and perplexity, decoding strategies, experiments, limitations |

**Chapter 3 sections**

| Section | Topic |
|---|---|
| 3.1 | Data preparation (train/validation split, input/target alignment) |
| 3.2 | Training objective (cross-entropy, AdamW, gradient clipping) |
| 3.3 | Training run |
| 3.4 | Validation loss, perplexity and overfitting check |
| 3.5 | Decoding strategies (greedy, temperature, top-k, top-p) |
| 3.6 | Hyperparameter experiments |
| 3.7 | Limitations and improvements |

---

## Model Configuration

| Setting | Value |
|---|---|
| Embedding dimension `d_model` | 64 |
| Attention heads | 4 (`d_k` = 16) |
| Transformer layers | 2 |
| Feed-forward size | 128 |
| Block size (context) | 16 |
| Dropout | 0.1 |
| Optimizer | AdamW (lr = 0.001, weight decay = 0.01) |
| Gradient clipping | max norm 1.0 |
| Total parameters | **74,291** |

---

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

python -m venv venv
# Windows:     venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

**requirements.txt**

```
numpy
pandas
matplotlib
torch
jupyterlab
```

Open the notebook and run the cells from top to bottom. A GPU is not required.

---

## Quick Start

**Train and generate**

```python
model = TinyGPT(texts=train_split + val_split, embedding_dim=64, num_heads=4,
                num_layers=2, feedforward_dim=128, block_size=16, dropout=0.1)

trainer = ValidationTrainer(model, learning_rate=0.001, batch_size=32)
trainer.fit_with_validation(train_split, val_split, epochs=100)

model.load_state_dict(trainer.best_state)

print(model.generate("Water, water,", max_new_tokens=15, temperature=0.8, top_k=5))
```

**Decoding options**

| Strategy | Call |
|---|---|
| Greedy | `model.generate(prompt, temperature=0)` |
| Temperature | `model.generate(prompt, temperature=0.8)` |
| Top-k | `model.generate(prompt, top_k=5)` |
| Top-p | `model.generate(prompt, top_p=0.9)` |

**Load saved weights**

```python
model.load_state_dict(torch.load("tinygpt_best.pt", map_location="cpu"))
```

---

## Results

Fill in after running the notebook.

| Metric | Value |
|---|---|
| Best epoch | _add value_ |
| Best validation loss | _add value_ |
| Best validation perplexity | _add value_ |
| Random-guess perplexity (V) | _add value_ |
| Generalization gap (val - train loss) | _add value_ |
| Best configuration found | _add value_ |

Add screenshots of your plots, for example:

```markdown
![Training curves](images/training_curves.png)
![Attention heatmap](images/attention_heatmap.png)
```

---

## Limitations

- Very small dataset, so validation results are noisy
- Lowercase word-level tokenizer; unseen words become `<unk>`
- Short context window (16 tokens) and a small model
- Learned positional embeddings cannot extrapolate past the block size
- Each experiment uses a single random seed
- Early experiments trained and tested on the same repeated text, which measures memorization rather than generalization

---

## Future Work

- Train on a larger corpus
- Use BPE subword tokenization and keep case
- Add a separate test split
- Add learning-rate warmup and cosine decay
- Average experiments across several seeds
- Try rotary or sinusoidal positional encodings

---

## References

1. Vaswani et al., *Attention Is All You Need*, 2017
2. NumPy documentation: https://numpy.org/doc/
3. PyTorch documentation: https://pytorch.org/docs/

---

## Author

**Hemant Thapa**
University of East London | Student ID 4084551
[u4084551@uel.ac.uk](mailto:u4084551@uel.ac.uk)

Released for educational purposes. Add a license such as MIT if you want others to reuse the code.

<div align="center">

&copy; Hemant Thapa 2026

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c5364,100:0f2027&height=100&section=footer" alt="footer"/>

</div>
