# lin_bench_3xl.py [ROWS]: the DiT block's linears at one trn2.3xl TP4 rank's shapes (a 5 s request's
# 37,735 gathered rows): BF16 torch.matmul vs fp8_linear_v2 (W8A8 E4M3, double_row, the plugin's
# kernel, PIKA_FP8_MAX_ROWS chunks), random weights (speed only). ms/call, TFLOP/s.
import sys, time
import torch
import torch.nn.functional as F
from sglang_neuron.diffusion import neuron_api
neuron_api.initialize()
from sglang_neuron.diffusion.quantization import fp8_linear as q
from sglang_neuron.diffusion.envs import compile_kwargs

M = int(sys.argv[1]) if len(sys.argv) > 1 else 37735
dev = torch.device("neuron:0")
CK = compile_kwargs()
torch.manual_seed(0)
q.fp8_linear_v2_launcher()
SHAPES = {"qkv": (5376, 5376, False), "o_proj": (1792, 5376, False), "up_gate": (5376, 3584, True), "down": (3584, 5376, False)}


def timed(fn, n=5):
    fn()
    torch.neuron.synchronize()
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.neuron.synchronize()
        ts.append((time.perf_counter() - t) / n)
    return min(ts)


tot = {"bf16": 0.0, "fp8": 0.0}
for name, (K, N, swiglu) in SHAPES.items():
    x = torch.randn(M, K).bfloat16().to(dev)
    if swiglu:
        up, gate = torch.randn(K, N) / K**0.5, torch.randn(K, N) / K**0.5
        wb = torch.cat([gate, up], 1).bfloat16().to(dev)
        bf = torch.compile(lambda: (lambda y: F.silu(y[:, :N]) * y[:, N:])(x @ wb), fullgraph=True, dynamic=False, **CK)
        packed, scales = q.pack_swiglu_weight(up, gate)
        flops = 2 * M * K * 2 * N
    else:
        w = torch.randn(K, N) / K**0.5
        wb = w.bfloat16().to(dev)
        bf = torch.compile(lambda: x @ wb, fullgraph=True, dynamic=False, **CK)
        packed, scales = q.pack_weight(w)
        flops = 2 * M * K * N
    packed, scales = packed.to(dev), scales.to(dev)
    f8 = torch.compile(lambda: q.fp8_linear_v2(x, packed, scales, None, N if not swiglu else 0, swiglu), fullgraph=True, dynamic=False, **CK)
    tb, tf = timed(bf), timed(f8)
    tot["bf16"] += tb; tot["fp8"] += tf
    print(f"RESULT {name:8s} K={K} N={N}{' swiglu' if swiglu else ''}: bf16 {1e3*tb:6.2f} ms ({flops/tb/1e12:5.1f} TF/s) | "
          f"fp8 {1e3*tf:6.2f} ms ({flops/tf/1e12:5.1f} TF/s) | fp8/bf16 {tf/tb:.2f}", flush=True)
print(f"RESULT total: bf16 {1e3*tot['bf16']:.1f} ms | fp8 {1e3*tot['fp8']:.1f} ms per block", flush=True)
