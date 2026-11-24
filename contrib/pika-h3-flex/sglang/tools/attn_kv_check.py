# attn_kv_check.py [S] [HEADS] [KV_CHUNK]: attention over key chunks (nki_attention_partial +
# merge_attention_partials, the DiT's attention_kv_rows_per_call) vs one nki_attention call, on one
# core, at a shape that stages (default 2 heads x 37735 rows, keys in chunks of 20000): checks the
# kernel's statistics layout and the merge on the device. Max |difference| and relative L2.
import sys
import time

import torch

from sglang_neuron.diffusion import neuron_api

neuron_api.initialize()
from sglang_neuron.diffusion.attention.cp_attention import (
    merge_attention_partials,
    nki_attention,
    nki_attention_partial,
)
from sglang_neuron.diffusion.envs import compile_kwargs

S = int(sys.argv[1]) if len(sys.argv) > 1 else 37735
H = int(sys.argv[2]) if len(sys.argv) > 2 else 2
CHUNK = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
D = 128
dev = torch.device("neuron:0")
torch.manual_seed(0)
# QK-normed rows (unit RMS) with a spread of score scales.
q = torch.randn(1, H, S, D).bfloat16().to(dev)
k = torch.randn(1, H, S, D).bfloat16().to(dev)
v = torch.randn(1, H, S, D).bfloat16().to(dev)
scale = D**-0.5
CK = compile_kwargs()
whole_fn = torch.compile(lambda q, k, v: nki_attention(q, k, v, scale), fullgraph=True, dynamic=False, **CK)
part_fn = torch.compile(lambda q, k, v: nki_attention_partial(q, k, v, scale), fullgraph=True, dynamic=False, **CK)
merge_fn = torch.compile(lambda parts: merge_attention_partials(parts, torch.bfloat16), fullgraph=True, dynamic=False, **CK)

t = time.perf_counter()
whole = whole_fn(q, k, v).float().cpu()
print(f"whole {tuple(whole.shape)} in {time.perf_counter() - t:.0f} s (incl. compile)", flush=True)
count = -(-S // CHUNK)
chunk = -(-S // count)
parts = []
for c in range(count):
    idx = torch.arange(c * chunk, min(S, (c + 1) * chunk), device=dev)
    parts.append(part_fn(q, k.index_select(2, idx), v.index_select(2, idx)))
merged = merge_fn(parts).float().cpu()
diff = (merged - whole).abs()
rel = (merged - whole).norm() / whole.norm()
print(f"S={S} H={H} chunks={count}x{chunk}: max |merged - whole| {diff.max():.3e}, rel L2 {rel:.3e}", flush=True)
print("PASS" if rel < 1e-2 and torch.isfinite(merged).all() else "FAIL", flush=True)
