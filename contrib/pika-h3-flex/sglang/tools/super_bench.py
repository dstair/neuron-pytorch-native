# super_bench.py [SUPER_TILES] [ROWS]: fp8_linear_v2 with the runtime row loop (PIKA_FP8_SUPER_TILES)
# vs the PIKA_FP8_MAX_ROWS chunks, at a trn2.3xl TP4 rank's DiT shapes: max |difference| (expect 0:
# the same per-row math) and ms per call.
import os, sys, time
import torch
from sglang_neuron.diffusion import neuron_api
neuron_api.initialize()
from sglang_neuron.diffusion.quantization import fp8_linear as q
from sglang_neuron.diffusion.envs import compile_kwargs

ST = sys.argv[1] if len(sys.argv) > 1 else "18"
M = int(sys.argv[2]) if len(sys.argv) > 2 else 37735
dev = torch.device("neuron:0")
CK = dict(fullgraph=True, dynamic=False, **compile_kwargs())
torch.manual_seed(0)
q.fp8_linear_v2_launcher()
SHAPES = {"qkv": (5376, 5376, False), "o_proj": (1792, 5376, False), "up_gate": (5376, 3584, True), "down": (3584, 5376, False)}


def timed(fn, n=5):
    fn(); torch.neuron.synchronize()
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.neuron.synchronize()
        ts.append((time.perf_counter() - t) / n)
    return 1e3 * min(ts)


tot = [0.0, 0.0]
for name, (K, N, sw) in SHAPES.items():
    if sw:
        packed, scales = q.pack_swiglu_weight(torch.randn(K, N) / K**0.5, torch.randn(K, N) / K**0.5)
    else:
        packed, scales = q.pack_weight(torch.randn(K, N) / K**0.5)
    packed, scales = packed.to(dev), scales.to(dev)
    on = 0 if sw else N
    x = torch.randn(M, K).bfloat16().to(dev)
    os.environ["PIKA_FP8_SUPER_TILES"] = "0"
    fc = torch.compile(lambda a: q.fp8_linear_v2(a, packed, scales, None, on, sw), **CK)
    ref = fc(x).float().cpu()
    tc = timed(lambda: fc(x))
    os.environ["PIKA_FP8_SUPER_TILES"] = ST
    t0 = time.perf_counter()
    fs = torch.compile(lambda a: q.fp8_linear_v2(a, packed, scales, None, on, sw), **CK)
    out = fs(x).float().cpu()
    first = time.perf_counter() - t0
    ts = timed(lambda: fs(x))
    diff = (out - ref).abs().max().item()
    tot[0] += tc; tot[1] += ts
    print(f"RESULT {name:8s}: chunks {tc:6.2f} ms | super_tiles={ST} {ts:6.2f} ms (first call {first:.0f} s) | "
          f"max|diff| {diff:.3g} shape {tuple(out.shape)} finite {bool(torch.isfinite(out).all())}", flush=True)
print(f"RESULT total   : chunks {tot[0]:.1f} | super {tot[1]:.1f} ms per block", flush=True)
