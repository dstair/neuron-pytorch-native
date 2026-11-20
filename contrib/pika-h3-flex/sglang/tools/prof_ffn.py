# prof_ffn.py MODE ROWS: one TP8 rank's whole DiT FFN (5376 -> 2 x 1792 -> 5376) compiled as ONE
# graph, as it runs inside the DiT, so neuron-explorer can capture its NEFF (run with an empty
# TORCH_NEURONX_NEFF_CACHE_DIR to find it). MODE: bf16 (the fused nkilib MLP the DiT uses),
# fp8 (fp8_linear up+gate, silu*mul, fp8_linear down), fp8rot (+ ConvRot), fp8v2 (fp8_linear_v2:
# fused SwiGLU up+gate, then down; no pad/crop). Random weights: timing only.
import sys, time

import torch
import torch.nn.functional as F

mode, rows = sys.argv[1], int(sys.argv[2])
from sglang_neuron.diffusion import neuron_api

neuron_api.initialize()
from sglang_neuron.diffusion.quantization import fp8_linear as q
from sglang_neuron.diffusion.vn.functional.mlp import mlp as nf_mlp

dev = torch.device("neuron:0")
torch.manual_seed(0)
dim, inner = 5376, 14336 // 8
x = torch.randn(rows, dim).bfloat16().to(dev)
up, gate = ((torch.randn(dim, inner) / 73).bfloat16() for _ in range(2))
down = (torch.randn(inner, dim) / 42).bfloat16()
if mode == "bf16":
    gd, ud, dd = gate.to(dev), up.to(dev), down.to(dev)
    fn = lambda x: nf_mlp(x, gd, ud, dd)
elif mode == "fp8v2":
    pw, sw = (t.to(dev) for t in q.pack_swiglu_weight(up, gate))
    pdn, sdn = (t.to(dev) for t in q.pack_weight(down))

    def fn(x):
        return q.fp8_linear_v2(q.fp8_linear_v2(x, pw, sw, None, swiglu=True), pdn, sdn, None, dim)
else:
    rotate = mode == "fp8rot"
    pu, su = (t.to(dev) for t in q.pack_weight(torch.cat([up, gate], 1), rotate=rotate))
    pdn, sdn = (t.to(dev) for t in q.pack_weight(down, rotate=rotate))
    hd = q.hadamard_tile().to(dev) if rotate else None

    def fn(x):
        both = q.fp8_linear(x, pu, su, hd, 2 * inner)
        return q.fp8_linear(F.silu(both[:, inner:]) * both[:, :inner], pdn, sdn, hd, dim)

f = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
for i in range(6):
    t = time.perf_counter()
    f(x).reshape(-1)[:1].cpu()
    print(mode, rows, f"{(time.perf_counter() - t) * 1e3:.2f} ms", flush=True)
