
import torch

from tokenizer import Tokenizer
from model_ddot import DdotModel


# CONFIG
BLOCK_SIZE = 128
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.8

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# LOAD TOKENIZER
tokenizer = Tokenizer.load("tokenizer.json")


# LOAD MODEL
model = DdotModel(
    vocab_size=tokenizer.vocab_size
).to(DEVICE)

state_dict = torch.load(
    "checkpoints/ddot_v1.pt",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()


# GENERATION
@torch.no_grad()
def generate(prompt):

    input_ids = torch.tensor(
        [tokenizer.encode(prompt)],
        dtype=torch.long,
        device=DEVICE
    )

    for _ in range(MAX_NEW_TOKENS):

        input_ids = input_ids[:, -BLOCK_SIZE:]

        logits = model(input_ids)

        logits = logits[:, -1, :] / TEMPERATURE

        probabilities = torch.softmax(logits, dim=-1)

        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        input_ids = torch.cat(
            (input_ids, next_token),
            dim=1
        )

    return tokenizer.decode(input_ids[0].tolist())


# INTERACTIVE TERMINAL
while True:

    prompt = input("\nPrompt Ddot-v1 (Exit to out): ")

    if prompt.lower() == "exit":
        break

    if not prompt.strip():
        continue

    output = generate(prompt)

    print("\nDdot-v1:", output)
