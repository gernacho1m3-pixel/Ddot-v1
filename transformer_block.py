
import torch
import torch.nn as nn
from pathlib import Path

from tokenizer import Tokenizer
from model_ddot import DdotModel


# CONFIG
DATA_DIR = "data"
BATCH_SIZE = 8
BLOCK_SIZE = 128
LEARNING_RATE = 0.0003
EPOCHS = 10
STEPS = 100

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# LOAD DATASET
files = list(Path(DATA_DIR).glob("*.txt"))

if not files:
    raise FileNotFoundError("Dataset tidak ditemukan!")

text = "\n".join(
    file.read_text(encoding="utf-8-sig")
    for file in files
)

# TOKENIZER
tokenizer = Tokenizer(text=text)
tokenizer.save("tokenizer.json")

data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

split = int(len(data) * 0.9)
train_data = data[:split]
val_data = data[split:]


# BATCH GENERATOR
def get_batch(source):

    indices = torch.randint(
        0,
        len(source) - BLOCK_SIZE,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        source[i:i + BLOCK_SIZE]
        for i in indices
    ])

    y = torch.stack([
        source[i + 1:i + BLOCK_SIZE + 1]
        for i in indices
    ])

    return x.to(DEVICE), y.to(DEVICE)


# MODEL
model = DdotModel(
    vocab_size=tokenizer.vocab_size
).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.CrossEntropyLoss()


# TRAINING
for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for step in range(STEPS):

        x, y = get_batch(train_data)

        logits = model(x)

        loss = criterion(
            logits.view(-1, tokenizer.vocab_size),
            y.view(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"| Loss: {total_loss / STEPS:.4f}"
    )


# SAVE
Path("checkpoints").mkdir(exist_ok=True)

torch.save(
    model.state_dict(),
    "checkpoints/ddot_v1.pt"
)

print("Training selesai!")