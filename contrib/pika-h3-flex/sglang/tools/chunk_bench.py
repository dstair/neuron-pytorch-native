# chunk_bench.py: cost of fp8_linear_v2's PIKA_FP8_MAX_ROWS chunking (pad + split + cat) at a trn2.3xl
# TP4 rank's shapes: the plugin call at 37,735 rows (8 chunks, 153 pad rows), at 37,888 rows (8 chunks,
# no pad), and 8 bare 4,736-row kernel calls on pre-split inputs (kernel time only). ms per call.
import time
import torch
from sglang_neuron.diffusion import neuron_api
neuron_api.initialize()
from sglang_neuron.diffusion.quantization import fp8_linear as q
from sglang_neuron.diffusion.envs import compile_kwargs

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


tot = [0.0, 0.0, 0.0]
for name, (K, N, sw) in SHAPES.items():
    if sw:
        packed, scales = q.pack_swiglu_weight(torch.randn(K, N) / K**0.5, torch.randn(K, N) / K**0.5)
    else:
        packed, scales = q.pack_weight(torch.randn(K, N) / K**0.5)
    packed, scales = packed.to(dev), scales.to(dev)
    on = 0 if sw else N
    x = torch.randn(37735, K).bfloat16().to(dev)
    xn = torch.randn(37888, K).bfloat16().to(dev)
    parts = [torch.randn(4736, K).bfloat16().to(dev) for _ in range(8)]
    f = torch.compile(lambda a: q.fp8_linear_v2(a, packed, scales, None, on, sw), **CK)
    g = torch.compile(lambda a: q.fp8_linear_v2(a, packed, scales, None, on, sw), **CK)
    h = torch.compile(lambda a: q.fp8_linear_v2(a, packed, scales, None, on, sw), **CK)
    r = (timed(lambda: f(x)), timed(lambda: g(xn)), timed(lambda: [h(p) for p in parts]))
    tot = [a + b for a, b in zip(tot, r)]
    print(f"RESULT {name:8s}: 37735 rows (pad) {r[0]:6.2f} | 37888 rows (no pad) {r[1]:6.2f} | 8 bare chunks {r[2]:6.2f} ms", flush=True)
print(f"RESULT total   : {tot[0]:.1f} | {tot[1]:.1f} | {tot[2]:.1f} ms per block", flush=True)
