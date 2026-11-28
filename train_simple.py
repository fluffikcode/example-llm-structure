# train_simple.py
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer, GPT2LMHeadModel, GPT2Config

# 1. Токенизатор
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# 2. Читаем текст
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 3. Токенизируем
ids = tokenizer.encode(text)
data = torch.tensor(ids, dtype=torch.long)
print(f"Токенов: {len(data)}")

BLOCK = 128
class DS(Dataset):
    def __init__(self, d): self.d = d
    def __len__(self): return len(self.d) - BLOCK
    def __getitem__(self, i):
        return self.d[i:i+BLOCK], self.d[i+1:i+BLOCK+1]

loader = DataLoader(DS(data), batch_size=8, shuffle=True)

# 4. Маленькая GPT-2 (конфиг как у tiny-gpt2, ~2M параметров)
config = GPT2Config(
    vocab_size=tokenizer.vocab_size,
    n_positions=BLOCK,
    n_embd=64,
    n_layer=2,
    n_head=2,
)
model = GPT2LMHeadModel(config)
print(f"Параметров: {sum(p.numel() for p in model.parameters()):,}")

# 5. Обучение — простой цикл
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
model.train()
step = 0
MAX_STEPS = 300
while step < MAX_STEPS:
    for xb, yb in loader:
        if step >= MAX_STEPS: break
        out = model(xb, labels=yb)
        loss = out.loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 50 == 0:
            print(f"step {step}: loss {loss.item():.4f}", flush=True)
        step += 1

# 6. Сохраняем в формат Hugging Face
model.save_pretrained("hf_model")
tokenizer.save_pretrained("hf_model")
print("Готово: hf_model/")
