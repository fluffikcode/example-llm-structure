# config.py
vocab_size = 65
block_size = 128
n_embd = 128
n_head = 4
n_layer = 4
dropout = 0.1
batch_size = 32
learning_rate = 3e-4
max_steps = 500        # <-- было 5000
device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
