
import torch
from attention import CausalSelfAttention

torch.manual_seed(42)

attention = CausalSelfAttention(
    d_model=64,
    num_heads=4
)

attention.eval()

# Input pertama
x1 = torch.randn(1, 5, 64)

# Input kedua: ubah token terakhir
x2 = x1.clone()
x2[:, 4, :] = torch.randn(1, 64)

with torch.no_grad():
    y1 = attention(x1)
    y2 = attention(x2)

# Bandingkan output token 0-3
difference = (y1[:, :4] - y2[:, :4]).abs().max()

print("Maximum difference:", difference.item())
print("Causal masking:", difference.item() < 1e-6)
