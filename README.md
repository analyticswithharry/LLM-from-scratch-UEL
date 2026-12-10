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
  <img src="https://img.shields.io/badge/Chapters-1%20to%204-success?style=flat-square" alt="Chapters"/>
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square" alt="Status"/>
  <img src="https://img.shields.io/badge/GPU-Not%20required-blue?style=flat-square" alt="GPU"/>
  <img src="https://img.shields.io/badge/License-Educational-orange?style=flat-square" alt="License"/>
</p>

**Hemant Thapa** | University of East London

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
- [Chapter 4: Training on Qwen-Generated Stories](#chapter-4-training-on-qwen-generated-stories)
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
| Scaling | Train a larger model on a larger dataset with a held-out test set and compare it with a pretrained model |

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

Full derivations, tensor shapes and worked examples are in the notebooks.

---

## Repository Structure

```
.
├── 4084551_HemantThapa_LLM_Transformer_Project.ipynb   (Chapters 1 to 3)
├── ch4_tinygpt_training.ipynb                          (Chapter 4)
├── tinygpt_best.pt
├── ch4_tinygpt_best.pt
├── experiment_results.csv
├── decoding_comparison.csv
├── ch4_scores.csv
├── ch4_comparison.csv
├── ch4_results.png
├── data/
│   └── ch4_qwen_stories.json
├── requirements.txt
├── .gitignore
└── README.md
```

| File | Description |
|---|---|
| `4084551_HemantThapa_LLM_Transformer_Project.ipynb` | Theory, math, code, training and experiments (Chapters 1 to 3) |
| `ch4_tinygpt_training.ipynb` | Chapter 4: larger TinyGPT, Qwen-generated data, comparison, attention plots |
| `tinygpt_best.pt` | Chapter 3 best model weights (lowest validation loss) |
| `ch4_tinygpt_best.pt` | Chapter 4 best model weights (lowest validation loss) |
| `experiment_results.csv` | Hyperparameter experiment results |
| `decoding_comparison.csv` | Decoding strategy comparison |
| `ch4_scores.csv` | Train, validation and test loss, accuracy and perplexity |
| `ch4_comparison.csv` | TinyGPT and Qwen3-0.6B continuations of the same prompts |
| `ch4_results.png` | Chapter 4 training curves and accuracy plot |
| `data/ch4_qwen_stories.json` | Stories generated locally by Qwen3-0.6B |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Excludes the large `models/` folder |

---

## Notebook Roadmap

| Chapter | Topic | Contents |
|---|---|---|
| **1** | Transformer Architecture | Input representation, Q/K/V, scaled attention, causal mask, multi-head attention, residuals, LayerNorm, FFN, next-token prediction |
| **2** | Mathematical Foundations | Linear algebra, NumPy attention demo on a 10-word poem, tiny NumPy Transformer |
| **3** | Training and Evaluation | Data preparation, training objective, validation and perplexity, decoding strategies, experiments, limitations |
| **4** | Scaling Up | Larger TinyGPT trained on Qwen-generated stories, train/validation/test split, comparison with a pretrained model, attention heatmaps |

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

**Chapter 4 sections**

| Section | Topic |
|---|---|
| 4.1 | Data: Qwen-generated stories and train/validation/test split |
| 4.2 | Model: TinyGPT (reusing Chapters 1 and 2) |
| 4.3 | Training (reusing Chapter 3) |
| 4.4 | Results: loss, accuracy and perplexity |
| 4.5 | Comparison with Qwen3-0.6B |
| 4.6 | Attention analysis |
| 4.7 | Limitations |

---

## Model Configuration

Chapter 3 model:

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

## Chapter 4: Training on Qwen-Generated Stories

Chapter 3 showed that a small model overfits a very small text. Chapter 4
reuses the same classes (`MultiHeadAttention`, `FeedForward`, `TransformerBlock`,
`TinyGPT`, `ValidationTrainer`) on a larger dataset.

**Data.** About 1,000 short stories were generated locally by Qwen3-0.6B from
templated prompts (name, object, place) and split 90% train, 5% validation and
5% test. Qwen is a model and not a dataset, so no existing corpus was used.

| Setting | Chapter 3 | Chapter 4 |
|---|---|---|
| Embedding dimension | 64 | 128 |
| Attention heads | 4 | 4 |
| Layers | 2 | 4 |
| Feed-forward size | 128 | 512 |
| Block size | 16 | 64 |
| Dropout | 0.1 | 0.1 |
| Batch size / stride | 32 / 4 | 64 / 32 |
| Epochs | 100 | 15 |
| Parameters | 74,291 | _add value_ |
| Vocabulary | _add value_ | _add value_ |

**Results**

| Split | Loss | Accuracy (%) | Perplexity |
|---|---|---|---|
| Train | _add_ | _add_ | _add_ |
| Validation | _add_ | _add_ | _add_ |
| Test | _add_ | _add_ | _add_ |

Random-guess perplexity equals the vocabulary size. Best epoch: _add_.

![Chapter 4 results](ch4_results.png)

**Comparison with Qwen3-0.6B.** Both models continue the same prompts, saved in
`ch4_comparison.csv`. This is qualitative. Qwen receives an instruction, TinyGPT
continues raw text, and the two use different tokenizers, so their perplexities
cannot be compared.

**Attention analysis.** Heatmaps of the four heads in the first block show which
earlier tokens each position attends to, linking back to the Chapter 1 equations.

**Limitations specific to this chapter**

- The data comes from another model, so test perplexity reflects Qwen-style text, not human writing
- Prompts are templated, so near-duplicate stories may appear across train and test
- The vocabulary is built from training text only, so unseen words become `<unk>`
- Qwen also serves as the comparison model, so the comparison is not independent

To reproduce Chapter 4 without retraining, load the saved weights:

```python
model.load_state_dict(torch.load("ch4_tinygpt_best.pt", map_location="cpu"))
```

The split must use the same `set_seed()` and the same stories file, or the
vocabulary will differ and loading will fail with a size mismatch.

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
transformers
jupyterlab
```

Open the notebooks and run the cells from top to bottom. A GPU is not required.

Chapter 4 also needs the Qwen3-0.6B weights in `models/Qwen3-0.6B/` (about 1.5 GB, not stored in the repo). Download them once with:

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Qwen/Qwen3-0.6B", local_dir="models/Qwen3-0.6B")
```

The model is public, so no Hugging Face token is needed. Never commit a token to this repository.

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

Chapter 3. Fill in after running the notebook.

| Metric | Value |
|---|---|
| Best epoch | _add value_ |
| Best validation loss | _add value_ |
| Best validation perplexity | _add value_ |
| Random-guess perplexity (V) | _add value_ |
| Generalization gap (val - train loss) | _add value_ |
| Best configuration found | _add value_ |

Chapter 4 results are in the [Chapter 4](#chapter-4-training-on-qwen-generated-stories) section.

Add screenshots of your plots, for example:

```markdown
![Training curves](images/training_curves.png)
![Attention heatmap](images/attention_heatmap.png)
```

---

## Limitations

- Very small dataset, so validation results are noisy
- Lowercase word-level tokenizer; unseen words become `<unk>`
- Short context window and a small model
- Learned positional embeddings cannot extrapolate past the block size
- Each experiment uses a single random seed
- Early experiments trained and tested on the same repeated text, which measures memorization rather than generalization
- Chapter 4 trains on text written by another model, so its test scores do not show performance on human text

---

## Future Work

- Train on a larger corpus
- Use BPE subword tokenization and keep case
- Average experiments across several seeds
- Try rotary or sinusoidal positional encodings
- Add learning-rate warmup and cosine decay
- Remove near-duplicate stories and report the unknown-token rate
- Compare models with a tokenizer-independent metric such as bits per character
- Fine-tune the pretrained model with LoRA (Chapter 5)

---

## References

1. Vaswani et al., *Attention Is All You Need*, 2017
2. NumPy documentation: https://numpy.org/doc/
3. PyTorch documentation: https://pytorch.org/docs/
4. Qwen Team, *Qwen3 Technical Report*, 2025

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
