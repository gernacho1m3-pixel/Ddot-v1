
import torch
import torch.nn as nn

from positional_encoding import PositionalEncoding
from transformer_block import TransformerBlock
from language_head import LanguageHead



# DDOT-V1 CONFIGURATION
VOCAB_SIZE = 5000  # Default untuk pengujian
D_MODEL = 64
NUM_HEADS = 4
HIDDEN_DIM = 256
NUM_LAYERS = 4
MAX_SEQ_LEN = 512



# DDOT-V1 MODEL
class DdotModel(nn.Module):

    def __init__(self, vocab_size=VOCAB_SIZE):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            D_MODEL
        )

        self.position_encoding = PositionalEncoding(
            d_model=D_MODEL,
            max_len=MAX_SEQ_LEN
        )

        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                d_model=D_MODEL,
                num_heads=NUM_HEADS,
                hidden_dim=HIDDEN_DIM
            )
            for _ in range(NUM_LAYERS)
        ])

        self.language_head = LanguageHead(
            d_model=D_MODEL,
            vocab_size=vocab_size
        )

    def forward(self, input_ids):

        x = self.token_embedding(input_ids)

        x = self.position_encoding(x)

        for block in self.transformer_blocks:
            x = block(x)

        logits = self.language_head(x)

        return logits


if __name__ == "__main__":

    model = DdotModel()

    input_ids = torch.randint(0, VOCAB_SIZE, (1, 29))

    logits = model(input_ids)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Ddot-v1 initialized successfully!")
    print("Input shape:", input_ids.shape)
    print("Output shape:", logits.shape)
    print("Transformer Blocks:", len(model.transformer_blocks))
    print("Total parameters:", f"{total_params:,}")
