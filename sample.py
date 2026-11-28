import torch
from tokenizer import CharTokenizer
from model import TinyGPT
import config
import json

def main():
    with open("hf_format/vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    chars = sorted(vocab.keys())
    tokenizer = CharTokenizer(chars)
    config.vocab_size = tokenizer.vocab_size

    model = TinyGPT().to(config.device)
    model.load_state_dict(torch.load("model.pt", map_location=config.device))
    model.eval()

    start = "ROMEO:"
    context = torch.tensor([tokenizer.encode(start)], dtype=torch.long, device=config.device)
    out = model.generate(context, max_new_tokens=300)
    print(tokenizer.decode(out[0].tolist()))

if __name__ == "__main__":
    main()
