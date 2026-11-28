import json
import os

class CharTokenizer:
    def __init__(self, chars=None):
        if chars is not None:
            self.chars = chars
        else:
            self.chars = []
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    @classmethod
    def from_text(cls, text):
        chars = sorted(list(set(text)))
        return cls(chars)

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        return ''.join(self.itos.get(i, '') for i in ids)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        # Сохраняем в формате, который понимает конвертер (простой vocab.json)
        vocab = {ch: i for i, ch in enumerate(self.chars)}
        with open(os.path.join(path, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False)
        # Дополнительно сохраняем tokenizer_config.json для совместимости
        config = {
            "tokenizer_class": "GPT2Tokenizer",
            "vocab_size": self.vocab_size,
            "model_max_length": 128,
        }
        with open(os.path.join(path, "tokenizer_config.json"), "w") as f:
            json.dump(config, f)
