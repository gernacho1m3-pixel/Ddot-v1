
import torch
import torch.nn as nn
import math

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Query, Key, Value
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        # Output projection
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, C = x.shape

        # Membuat Q, K, V
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Memisahkan attention heads
        q = q.view(B, T, self.num_heads, self.head_dim)
        k = k.view(B, T, self.num_heads, self.head_dim)
        v = v.view(B, T, self.num_heads, self.head_dim)

        # Mengubah dimensi menjadi B, H, T, D
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Menghitung attention scores
        scores = q @ k.transpose(-2, -1)

        scores = scores / math.sqrt(self.head_dim)

        # Causal mask: mencegah melihat token masa depan
        mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool),
            diagonal=1
        )

        scores = scores.masked_fill(mask, float("-inf"))

        # Mengubah scores menjadi probabilitas
        attention_weights = torch.softmax(scores, dim=-1)

        # Menggabungkan Value
        output = attention_weights @ v

        # Menggabungkan kembali seluruh heads
        output = output.transpose(1, 2).contiguous()

        output = output.view(B, T, C)

        return self.proj(output)
