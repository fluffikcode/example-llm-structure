# train_bpe.py
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments
from datasets import load_dataset

# 1. Загружаем стандартный токенизатор GPT-2
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})

# 2. Загружаем текст (ваш input.txt)
dataset = load_dataset("text", data_files={"train": "input.txt"}, split="train")

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=128)

tokenized = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

# 3. Создаём маленькую GPT-2 модель (1M параметров не получится, но будет небольшой)
#    Стандартный gpt2 ~124M. Для уменьшения можно использовать конфиг, но проще взять готовую
#    и обучить её на вашем тексте. Для 500 шагов на CPU это может быть медленно,
#    но конвертация в GGUF будет гарантированно работать.
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.resize_token_embeddings(len(tokenizer))

# 4. Настройки обучения (быстрые, для проверки пайплайна)
training_args = TrainingArguments(
    output_dir="./bpe_model",
    overwrite_output_dir=True,
    max_steps=500,
    per_device_train_batch_size=4,
    save_steps=500,
    logging_steps=50,
    learning_rate=5e-5,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    data_collator=__import__("transformers").DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    ),
)

trainer.train()

# 5. Сохраняем модель и токенизатор в формате Hugging Face
trainer.save_model("./bpe_model")
tokenizer.save_pretrained("./bpe_model")
print("Готово: ./bpe_model")
