
import torch
import torch.nn as nn
from pathlib import Path

from tokenizer import Tokenizer
from model_ddot import DdotModel

# TRAINING CONFIGURATION
DATA_DIR = Path("data")

BATCH_SIZE = 8
BLOCK_SIZE = 128

LEARNING_RATE = 0.0003
EPOCHS = 10
STEPS_PER_EPOCH = 100

EVAL_INTERVAL = 100
EVAL_ITERS = 10

CHECKPOINT_DIR = Path("checkpoints")
TOKENIZER_PATH = "tokenizer.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)



# LOAD DATASET
def load_dataset():

    files = sorted(DATA_DIR.glob("*.txt"))

    if not files:
        raise FileNotFoundError(
            "Tidak ditemukan file .txt di folder data!"
        )

    texts = []

    print("\nLoading datasets...")

    for file in files:

        text = file.read_text(encoding="utf-8-sig")

        if text.strip():
            texts.append(text)
            print(f"Loaded: {file.name}")

    if not texts:
        raise ValueError("Semua file dataset kosong!")

    combined_text = "\n".join(texts)

    print("Total characters:", len(combined_text))

    return combined_text



# CREATE TOKENIZER
text = load_dataset()

tokenizer = Tokenizer(text=text)

tokenizer.save(TOKENIZER_PATH)

#print("\nTokenizer initialized!")
print("Vocabulary size:", tokenizer.vocab_size)



# ENCODE DATASET
encoded_data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

# Train / Validation Split
split_index = int(len(encoded_data) * 0.9)

train_data = encoded_data[:split_index]
val_data = encoded_data[split_index:]

if len(train_data) <= BLOCK_SIZE or len(val_data) <= BLOCK_SIZE:
    raise ValueError(
        "Dataset terlalu kecil untuk BLOCK_SIZE saat ini. "
        "Tambahkan data atau kurangi BLOCK_SIZE."
    )

#print("\nDataset split:")
print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))



# BATCH GENERATOR
def get_batch(split):

    data = train_data if split == "train" else val_data

    indices = torch.randint(
        0,
        len(data) - BLOCK_SIZE,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        data[i:i + BLOCK_SIZE]
        for i in indices
    ])

    y = torch.stack([
        data[i + 1:i + BLOCK_SIZE + 1]
        for i in indices
    ])

    return x.to(DEVICE), y.to(DEVICE)



# INITIALIZE MODEL
model = DdotModel(
    vocab_size=tokenizer.vocab_size
).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.CrossEntropyLoss()

total_params = sum(
    p.numel()
    for p in model.parameters()
)

#print("\nDdot-v1 Training")
#print("-----------------------------")
#print("Device:", DEVICE)
print("Parameters:", f"{total_params:,}")
#print("Batch size:", BATCH_SIZE)
#print("Block size:", BLOCK_SIZE)
print("Epochs:", EPOCHS)
#print("-----------------------------")



# EVALUATION
@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(EVAL_ITERS)

        for i in range(EVAL_ITERS):

            x, y = get_batch(split)

            logits = model(x)

            B, T, C = logits.shape

            loss = criterion(
                logits.view(B * T, C),
                y.view(B * T)
            )

            losses[i] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results



# TRAINING LOOP
model.train()

for epoch in range(EPOCHS):

    total_loss = 0

    for step in range(STEPS_PER_EPOCH):

        x, y = get_batch("train")

        # Forward
        logits = model(x)

        B, T, C = logits.shape

        loss = criterion(
            logits.view(B * T, C),
            y.view(B * T)
        )

        # Backward
        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        # Progress
        if (step + 1) % EVAL_INTERVAL == 0:

            losses = estimate_loss()

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Step [{step + 1}/{STEPS_PER_EPOCH}] "
                f"Train Loss: {losses['train']:.4f} "
                f"Val Loss: {losses['val']:.4f}"
            )

    average_loss = total_loss / STEPS_PER_EPOCH

    print(
        f"\nEpoch {epoch + 1} completed "
        f"| Average Loss: {average_loss:.4f}\n"
    )



# SAVE MODEL
CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

checkpoint_path = CHECKPOINT_DIR / "ddot_v1.pt"

torch.save({
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "vocab_size": tokenizer.vocab_size,
    "d_model": model.token_embedding.embedding_dim,
    "num_layers": len(model.transformer_blocks),
    "block_size": BLOCK_SIZE
}, checkpoint_path)

print("\nTraining completed!")
#print("Model saved:", checkpoint_path)
#print("Tokenizer saved:", TOKENIZER_PATH)
