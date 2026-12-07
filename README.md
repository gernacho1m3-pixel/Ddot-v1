# Ddot-v1

**Ddot-v1** is an experimental small language model built from scratch using Python and PyTorch.

The project implements a decoder-only Transformer architecture with causal self-attention, designed to learn next-character prediction from custom text datasets.

## Features

- Character-level tokenizer
- Token embedding
- Sinusoidal positional encoding
- Causal multi-head self-attention
- Feed-forward network with GELU
- Pre-LayerNorm Transformer blocks
- Autoregressive text generation
- Custom TXT dataset training

## Architecture

| Component | Configuration |
|---|---:|
| Vocabulary size | Dynamic |
| Embedding dimension | 64 |
| Attention heads | 4 |
| FFN hidden dimension | 256 |
| Transformer blocks | 4 |
| Maximum sequence length | 512 |
| Activation | GELU |
| Normalization | LayerNorm |