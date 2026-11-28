import torch
import json
import os
import shutil
import sys
from safetensors.torch import save_model
from model import TinyGPT
import config


def main():
    print("[1/4] Старт, cwd =", os.getcwd(), flush=True)

    if not os.path.exists("model.pt"):
        print("ОШИБКА: нет model.pt — сначала обучите модель", flush=True)
        sys.exit(1)
    if not os.path.isdir("hf_format"):
        print("ОШИБКА: нет папки hf_format/ — токенизатор не сохранён", flush=True)
        sys.exit(1)

    with open("hf_format/vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    config.vocab_size = len(vocab)
    print(f"[2/4] vocab_size = {config.vocab_size}", flush=True)

    model = TinyGPT()
    # strict=False — игнорируем старый ключ attn.bias из model.pt
    missing, unexpected = model.load_state_dict(
        torch.load("model.pt", map_location="cpu"), strict=False
    )
    if unexpected:
        print(f"[info] проигнорированы ключи: {unexpected}", flush=True)
    model.eval()

    out_dir = "hf_model"
    os.makedirs(out_dir, exist_ok=True)

    # save_model корректно обрабатывает weight tying (wte == lm_head)
    save_model(model, os.path.join(out_dir, "model.safetensors"))
    print("[3/4] model.safetensors сохранён", flush=True)

    hf_config = {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "vocab_size": config.vocab_size,
        "n_embd": config.n_embd,
        "n_layer": config.n_layer,
        "n_head": config.n_head,
        "n_positions": config.block_size,
        "n_ctx": config.block_size,
        "activation_function": "gelu",
        "resid_pdrop": config.dropout,
        "embd_pdrop": config.dropout,
        "attn_pdrop": config.dropout,
        "layer_norm_epsilon": 1e-5,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "torch_dtype": "float32",
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(hf_config, f, indent=2)

    for fn in os.listdir("hf_format"):
        shutil.copy(os.path.join("hf_format", fn), os.path.join(out_dir, fn))

    print(f"[4/4] Готово: {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
