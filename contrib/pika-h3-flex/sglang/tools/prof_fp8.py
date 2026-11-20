# Compile one fp8_linear (or BF16 matmul) call into an empty NEFF cache, run it a few times.
import os, sys, time, torch
mode, rows = sys.argv[1], int(sys.argv[2])
from sglang_neuron.diffusion import neuron_api
from sglang_neuron.diffusion.quantization import fp8_linear as q
neuron_api.initialize()
dev = torch.device("neuron:0")
x = torch.randn(rows, 5376).bfloat16()
w = (torch.randn(5376, 3584) / 73).bfloat16()
xd = x.to(dev)
if mode == "bf16":
    wd = w.to(dev)
    f = lambda: xd @ wd
else:
    rotate = mode == "rot"
    p, s = q.pack_weight(w, rotate=rotate)
    pd, sd = p.to(dev), s.to(dev)
    hd = q.hadamard_tile().to(dev) if rotate else None
    f = lambda: q.fp8_linear(xd, pd, sd, hd, 3584)
for i in range(5):
    t = time.perf_counter(); f().reshape(-1)[:1].cpu(); print(mode, rows, f"{(time.perf_counter()-t)*1e3:.2f} ms", flush=True)
