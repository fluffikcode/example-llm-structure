# LLM Architecture Example

A minimal example of training a small language model in Python and converting it to the **GGUF** format for inference with [llama.cpp](https://github.com/ggml-org/llama.cpp).

## Features

- Train a simple LLM from scratch with PyTorch
- Save the trained model in Hugging Face format
- Convert the model to GGUF using `llama.cpp`
- Run local inference with `llama.cpp`

## Requirements

- Python 3.10+
- PyTorch
- Git
- CMake and a C++ compiler (required to build `llama.cpp`)

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Project Structure

```text
.
├── train_simple.py          # Training script
├── requirements.txt         # Python dependencies
├── hf_model/                # Trained Hugging Face model
├── llama.cpp/               # Cloned llama.cpp repository
└── model-f16.gguf           # Converted GGUF model
```

## 1. Train the Model

Run the training script:

```bash
python train_simple.py
```

The trained model will be saved to:

```text
hf_model/
```

## 2. Clone llama.cpp

Before converting the model, clone `llama.cpp` into the project directory:

```bash
git clone [https://github.com/ggml-org/llama.cpp.git](https://github.com/ggml-org/llama.cpp.git)
```

## 3. Convert the Model to GGUF

Convert the trained Hugging Face model to GGUF format:

```bash
python llama.cpp/convert_hf_to_gguf.py hf_model --outfile model-f16.gguf --outtype f16
```

This creates:

```text
model-f16.gguf
```

## 4. Build llama.cpp

Build the llama.cpp inference tools:

```bash
cd llama.cpp
cmake -B build
cmake --build build --config Release
cd ..
```

## 5. Run Inference

Run the converted model with `llama-cli`:

```bash
./llama.cpp/build/bin/llama-cli \
  -m model-f16.gguf \
  -p "Hello, how are you?"
```

## Notes

- `f16` produces a larger GGUF file but preserves more precision.
- For lower memory usage, convert the model using `q8_0` or another quantization type:

```bash
python llama.cpp/convert_hf_to_gguf.py hf_model --outfile model-q8_0.gguf --outtype q8_0
```

## License

This project is released under the MIT License.
