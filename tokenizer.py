import json

class Tokenizer:
    def __init__(self, text=None, vocab=None):
        self.unk_token = "<UNK>"

        if vocab is not None:
            self.vocab = vocab
        elif text is not None:
            chars = sorted(set(text))
            self.vocab = [self.unk_token] + chars
        else:
            raise ValueError("Text atau vocab harus diberikan")

        self.stoi = {
            char: idx
            for idx, char in enumerate(self.vocab)
        }

        self.itos = {
            idx: char
            for idx, char in enumerate(self.vocab)
        }

        self.vocab_size = len(self.vocab)

    def encode(self, text):
        return [
            self.stoi.get(char, self.stoi[self.unk_token])
            for char in text
        ]

    def decode(self, tokens):
        return "".join(
            self.itos[token]
            for token in tokens
            if token in self.itos
            and self.itos[token] != self.unk_token
        )

    def save(self, path="tokenizer.json"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                self.vocab,
                f,
                ensure_ascii=False,
                indent=2
            )

    @classmethod
    def load(cls, path="tokenizer.json"):
        with open(path, "r", encoding="utf-8") as f:
            vocab = json.load(f)

        return cls(vocab=vocab)
