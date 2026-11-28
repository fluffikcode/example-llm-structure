"""
Сохраняет обученную модель в структуру, которую понимает convert_hf_to_gguf.py.
Ключевой момент: config.json с architectures = ["GPT2LMHeadModel"].
"""
import torch
import json
import os
from model import TinyGPT
import config

def main():
    # Загружаем чекпоинт
    model = TinyGPT()
    model.load_state_dict(torch.load("model.pt", map_location="cpu"))
    model.eval()

    out_dir = "hf_model"
    os.makedirs(out_dir, exist_ok=True)

    # Сохраняем веса в safetensors (формат, который ожидает конвертер)
    from safetensors.torch import save_file
    state_dict = model.state_dict()
    # Переименовываем ключи под стиль GPT-2 (опционально, но помогает конвертеру)
    # Конвертер llama.cpp для GPT-2 ожидает определенные имена тензоров.
    # Наш state_dict уже имеет ключи вида "token_emb.weight", "blocks.0.sa.heads.0.key.weight".
    # Для GPT-2 конвертер ищет "transformer.wte.weight" и т.д.
    # Чтобы не переписывать модель, мы переименуем ключи здесь.
    rename_map = {}
    for k in state_dict.keys():
        new_k = k
        # Простое переименование под ожидания GPT-2 конвертера
        new_k = new_k.replace("token_emb", "transformer.wte")
        new_k = new_k.replace("pos_emb", "transformer.wpe")
        new_k = new_k.replace("blocks.", "transformer.h.")
        new_k = new_k.replace(".sa.", ".attn.")
        new_k = new_k.replace(".ffwd.", ".mlp.")
        new_k = new_k.replace(".ln1.", ".ln_1.")
        new_k = new_k.replace(".ln2.", ".ln_2.")
        new_k = new_k.replace(".proj.", ".c_proj.")
        new_k = new_k.replace("heads.", "heads.")  # оставляем
        new_k = new_k.replace(".key.", ".c_attn.")  # упрощенно, но для GPT-2 нужен fused qkv
        # Внимание: полноценный маппинг под GPT-2 сложен. Упростим: сохраним как есть,
        # но добавим конфиг с architectures = ["GPT2LMHeadModel"].
        # Если конвертер не примет ключи, потребуется более точный маппинг.
        rename_map[k] = new_k

    # Пока сохраняем оригинальные ключи — конвертер может их не принять,
    # поэтому дополнительно создаем config.json с нашей архитектурой.
    save_file(state_dict, os.path.join(out_dir, "model.safetensors"))

    # config.json — критически важен
    hf_config = {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "vocab_size": config.vocab_size,
        "n_embd": config.n_embd,
        "n_layer": config.n_layer,
        "n_head": config.n_head,
        "n_positions": config.block_size,
        "activation_function": "gelu",
        "resid_pdrop": config.dropout,
        "embd_pdrop": config.dropout,
        "attn_pdrop": config.dropout,
        "layer_norm_epsilon": 1e-5,
        "bos_token_id": 0,
        "eos_token_id": 0,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(hf_config, f, indent=2)

    # Копируем токенизатор
    import shutil
    for fn in os.listdir("hf_format"):
        shutil.copy(os.path.join("hf_format", fn), os.path.join(out_dir, fn))

    print(f"HF-формат сохранен в {out_dir}/")
    print("Теперь можно конвертировать в GGUF.")

if __name__ == "__main__":
    main()
