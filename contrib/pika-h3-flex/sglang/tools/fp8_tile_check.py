# fp8_tile_check.py [ROWS] [VARIANTS]: fp8_linear_v2 with each (m_tiles, n_tile) variant (default
# "4x512,8x256") on the DiT block's four linears at a TP8 rank's shapes, on one core: outputs
# compared with the first variant (the accumulation order is the same, so bit-identical is expected
# on the logical columns) and with the host reference, and the per-call time (median of 10).
# Weights random, DiT-like activations (a few heavy channels).
import os, sys, time
import torch
from sglang_neuron.diffusion import neuron_api

neuron_api.initialize()
from sglang_neuron.diffusion.envs import compile_kwargs
from sglang_neuron.diffusion.quantization import fp8_linear as q

M = int(sys.argv[1]) if len(sys.argv) > 1 else 37736
# Each variant M_TILESxN_TILE[xSUPER_TILES] (super tiles default 18, the kernel's default).
VARIANTS = [tuple(int(v) for v in (s + "x18" if s.count("x") == 1 else s).split("x"))
            for s in (sys.argv[2] if len(sys.argv) > 2 else "4x512,8x256x16").split(",")]
dev = torch.device("neuron:0")
torch.manual_seed(0)
q.fp8_linear_v2_launcher()
torch._dynamo.config.recompile_limit = 64
SHAPES = {"qkv": (5376, 2688, False), "o_proj": (1024, 5376, False), "up_gate": (5376, 1792, True), "down": (1792, 5376, False)}
weights = {}
for name, (K, N, sw) in SHAPES.items():
    weights[name] = ((torch.randn(K, N) / K**0.5, torch.randn(K, N) / K**0.5) if sw else torch.randn(K, N) / K**0.5)
xs = {}
for name, (K, N, sw) in SHAPES.items():
    x = torch.randn(M, K)
    x[:, torch.randperm(K)[:32]] *= 20.0
    xs[name] = x.bfloat16()

results, times = {}, {}
for m_tiles, n_tile, st in VARIANTS:
    os.environ["PIKA_FP8_M_TILES"], os.environ["PIKA_FP8_N_TILE"] = str(m_tiles), str(n_tile)
    os.environ["PIKA_FP8_SUPER_TILES"] = str(st)
    for name, (K, N, sw) in SHAPES.items():
        if sw:
            packed, scales = q.pack_swiglu_weight(*weights[name])
        else:
            packed, scales = q.pack_weight(weights[name])
        packed, scales, x = packed.to(dev), scales.to(dev), xs[name].to(dev)
        fn = torch.compile(lambda x=x, p=packed, s=scales, N=N, sw=sw: q.fp8_linear_v2(x, p, s, None, 0 if sw else N, sw),
                           fullgraph=True, dynamic=False, **compile_kwargs())
        out = fn()
        torch.neuron.synchronize()
        ts = []
        for _ in range(10):
            t0 = time.perf_counter(); fn(); torch.neuron.synchronize(); ts.append(time.perf_counter() - t0)
        results[(m_tiles, n_tile, st, name)] = out.cpu().float()[:, : (N if not sw else N)]
        times[(m_tiles, n_tile, st, name)] = sorted(ts)[5] * 1e3
        print(f"{m_tiles}x{n_tile}x{st} {name:8s} packed N {packed.shape[2]:5d} {times[(m_tiles, n_tile, st, name)]:7.3f} ms", flush=True)

base = VARIANTS[0]
for name, (K, N, sw) in SHAPES.items():
    x = xs[name][:4096].float()
    if sw:
        packed, scales = q.pack_swiglu_weight(*weights[name], stripe=512)
        ref = q.reference_swiglu(x, packed, scales, False, stripe=512)
    else:
        packed, scales = q.pack_weight(weights[name], n_tile=512)
        ref = q.reference_linear(x, packed, scales, N, False)
    for v in VARIANTS:
        out = results[(*v, name)]
        b = results[(*base, name)]
        ident = torch.equal(out, b)
        maxd = (out - b).abs().max().item()
        r = ((out[:4096] - ref).norm() / ref.norm()).item()
        print(f"{name:8s} {'x'.join(map(str, v))}: vs {'x'.join(map(str, base))} identical={ident} max|diff| {maxd:.3e}; vs host ref (4096 rows) rel {r:.3e}; "
              f"time {times[(*v, name)]:.3f} ms ({times[(*v, name)] / times[(*base, name)]:.3f}x)")
print("TOTAL", {"x".join(map(str, v)): round(sum(times[(*v, n)] for n in SHAPES), 3) for v in VARIANTS})
