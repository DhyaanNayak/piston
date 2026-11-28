"""Inspect the KV cache: per-layer shapes growing by one per decode step, and bytes/token by hand vs measured."""
import torch
from piston.runner import Runner
from piston.sequence import Sequence

r = Runner()
cfg = r.model.config
head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
bytes_per_elem = torch.finfo(r.model.dtype).bits // 8
per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * bytes_per_elem  # keys + values
print(f"layers {cfg.num_hidden_layers}  kv_heads {cfg.num_key_value_heads}  head_dim {head_dim}  dtype {r.model.dtype}")
print(f"by hand: 2 x {cfg.num_hidden_layers} x {cfg.num_key_value_heads} x {head_dim} x {bytes_per_elem} = {per_token} bytes/token")

prompt = [{"role": "user", "content": "Write a short story about a lighthouse keeper."}]
seq = Sequence(r.encode(prompt), 6)
gen = r.generate(seq)
next(gen)
for step in range(5):
    layer = seq.cache.layers[0]
    print(f"step {step}  layer0 keys {tuple(layer.keys.shape)} values {tuple(layer.values.shape)}  get_seq_length {seq.cache.get_seq_length()}")
    next(gen)
gen.close()

# Measured: allocator delta around a long generation, taken while the cache is still alive.
ids = torch.randint(1000, 5000, (1000,)).tolist()  # 1000-token prompt, then decode 200 more tokens: ~1200 cached
seq = Sequence(ids, 200)
torch.cuda.synchronize()
before = torch.cuda.memory_allocated()
gen = r.generate(seq)
n = 0
for _ in gen:
    n += 1
    if n == 200:
        break
torch.cuda.synchronize()
cached = seq.cache.get_seq_length()
delta = torch.cuda.memory_allocated() - before
print(f"measured: {delta} bytes for {cached} cached tokens = {delta / cached:.0f} bytes/token (includes small logits/activation leftovers)")
gen.close()
