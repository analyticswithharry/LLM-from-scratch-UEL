# Mathematical and Computational Study of Large Language Models (LLMs)

**Author:** Hemant Thapa
**University:** University of East London
**Email:** u4084551@uel.ac.uk

A from-scratch study of the Transformer architecture behind Large Language Models. The project explains each component mathematically and implements it in Python, NumPy and PyTorch inside JupyterLab, ending with a small GPT-style language model that is trained, evaluated and used to generate text.

---

## Project Objectives

- Understand the mathematics behind neural networks and language models
- Learn how text becomes numbers through tokenization and embeddings
- Derive self-attention, including Query, Key and Value matrices
- Build the full Transformer block (multi-head attention, residuals, layer normalization, feed-forward network)
- Understand training: cross-entropy, backpropagation, gradient descent and AdamW
- Train a small GPT-style model and generate text with several decoding strategies
- Evaluate the model with validation loss, perplexity and hyperparameter experiments

---

## Repository Contents

| File | Description |
|---|---|
| `4084551_HemantThapa_LLM_Transformer_Project.ipynb` | Main notebook with theory, math, code, training and experiments |
| `tinygpt_best.pt` | Best model weights (lowest validation loss) |
| `experiment_results.csv` | Results of the hyperparameter experiments |
| `decoding_comparison.csv` | Comparison of decoding strategies |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

---

## Notebook Structure

### Chapter 1: Transformer Architecture
Input representation, Query/Key/Value projections, scaled dot-product attention, causal masking, multi-head attention, residual connections, layer normalization, feed-forward network and next-token prediction.

### Chapter 2: Mathematical Foundations and Demos
- Linear algebra: vectors, matrices, transpose, matrix multiplication
- A NumPy walkthrough of self-attention on a 10-word poem
- A tiny NumPy Transformer (`Q = K = V = X` for demonstration)

### Chapter 3: Training, Evaluation and Experiments
| Section | Topic |
|---|---|
| 3.1 | Data preparation (train/validation split, input/target alignment) |
| 3.2 | Training objective (cross-entropy, AdamW, gradient clipping) |
| 3.3 | Training run |
| 3.4 | Validation loss, perplexity and overfitting check |
| 3.5 | Decoding strategies (greedy, temperature, top-k, top-p) |
| 3.6 | Hyperparameter experiments |
| 3.7 | Limitations and possible improvements |

---

## Model: TinyGPT

A decoder-only Transformer built from scratch with `nn.Linear` layers (no prebuilt `nn.TransformerEncoder`).

| Component | Class |
|---|---|
| Multi-head causal self-attention | `MultiHeadAttention` |
| Feed-forward network (GELU) | `FeedForward` |
| Pre-LayerNorm Transformer block | `TransformerBlock` |
| Full language model with generation | `TinyGPT` |
| Training loop | `TransformerTrainer` |
| Training with validation and checkpoints | `ValidationTrainer` |

**Default configuration**

| Setting | Value |
|---|---|
| Embedding dimension `d_model` | 64 |
| Attention heads | 4 (`d_k = 16`) |
| Layers | 2 |
| Feed-forward size | 128 |
| Block size (context) | 16 |
| Dropout | 0.1 |
| Optimizer | AdamW (lr = 0.001, weight decay = 0.01) |
| Parameters | 74,291 |

---

## Key Equations

Scaled dot-product attention with a causal mask:

```
Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) + M ) V
```

Pre-LayerNorm Transformer block:

```
H     = X + MHA(LN1(X))
X_out = H + FFN(LN2(H))
```

Training loss and perplexity:

```
Loss = -(1/N) * sum( log p(correct next token) )
PPL  = exp(Loss)
```

Full derivations and tensor shapes are in the notebook.

---

## Features

- Multi-head self-attention built from scratch
- Causal masking for autoregressive training
- Train/validation split and perplexity tracking
- Best-checkpoint saving by validation loss
- Text generation with greedy, temperature, top-k and top-p sampling
- Attention weight heatmaps
- Experiments on model size, layers, dropout, learning rate and context length
- Save and load model weights

---

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

**`requirements.txt`**

```
numpy
pandas
matplotlib
torch
jupyterlab
```

Open the notebook and run the cells from top to bottom. A GPU is not required.

---

## Usage

Train the model and generate text:

```python
model = TinyGPT(texts=train_split + val_split, embedding_dim=64, num_heads=4,
                num_layers=2, feedforward_dim=128, block_size=16, dropout=0.1)

trainer = ValidationTrainer(model, learning_rate=0.001, batch_size=32)
trainer.fit_with_validation(train_split, val_split, epochs=100)

model.load_state_dict(trainer.best_state)

print(model.generate("Water, water,", max_new_tokens=15, temperature=0.8, top_k=5))
```

Load saved weights:

```python
model.load_state_dict(torch.load("tinygpt_best.pt", map_location="cpu"))
```

---

## Results

Fill in after running the notebook:

| Metric | Value |
|---|---|
| Best epoch | _add value_ |
| Best validation loss | _add value_ |
| Best validation perplexity | _add value_ |
| Random-guess perplexity (V) | _add value_ |
| Best configuration found | _add value_ |

---

## Limitations

- Very small dataset, so validation results are noisy
- Lowercase word-level tokenizer (unseen words become `<unk>`)
- Short context window (16 tokens) and a small model
- Learned positional embeddings cannot extrapolate past the block size
- Each experiment uses a single random seed
- Early experiments trained and tested on the same repeated text, which measures memorization rather than generalization

## Future Improvements

- Train on a larger corpus
- Use BPE subword tokenization and keep case
- Add a separate test split
- Add learning-rate warmup and cosine decay
- Average experiments across several seeds
- Try rotary or sinusoidal positional encodings

---

## References

- Vaswani et al., *Attention Is All You Need*, 2017
- NumPy documentation: https://numpy.org/doc/
- PyTorch documentation: https://pytorch.org/docs/

---

## License

Released for educational purposes. Add a license such as MIT if you want others to reuse the code.

## Author

**Hemant Thapa**, University of East London
Email: u4084551@uel.ac.uk

© Hemant Thapa 2026
