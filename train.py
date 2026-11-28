import os
import sys
import torch
from torch.utils.data import DataLoader
import config
from tokenizer import CharTokenizer
from model import TinyGPT
from dataset import TextDataset


def main():
    print("[1/6] Старт, cwd =", os.getcwd(), flush=True)

    if not os.path.exists("input.txt"):
        print("ОШИБКА: нет input.txt", flush=True)
        sys.exit(1)

    with open("input.txt", "r", encoding="utf-8") as f:
        text = f.read()
    print(f"[2/6] Прочитано {len(text)} символов", flush=True)

    if len(text) < config.block_size + 10:
        print("ОШИБКА: input.txt слишком мал", flush=True)
        sys.exit(1)

    tokenizer = CharTokenizer.from_text(text)
    config.vocab_size = tokenizer.vocab_size
    print(f"[3/6] Vocab size: {config.vocab_size}", flush=True)

    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    train_loader = DataLoader(TextDataset(train_data, config.block_size),
                              batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(TextDataset(val_data, config.block_size),
                            batch_size=config.batch_size, shuffle=False)

    model = TinyGPT().to(config.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[4/6] Модель на {config.device}, параметров: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    step = 0
    model.train()
    print(f"[5/6] Обучение: {config.max_steps} шагов", flush=True)
    while step < config.max_steps:
        for xb, yb in train_loader:
            if step >= config.max_steps:
                break
            xb = xb.to(config.device)
            yb = yb.to(config.device)
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step % 100 == 0:
                print(f"  step {step}: loss {loss.item():.4f}", flush=True)
            step += 1

    torch.save(model.state_dict(), "model.pt")
    tokenizer.save("hf_format")
    print("[6/6] Готово: model.pt + hf_format/", flush=True)


if __name__ == "__main__":
    main()
