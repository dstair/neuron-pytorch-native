# fp8_tile_diag.py M K N M_TILES N_TILE: fp8_linear_v2 (one shape, one variant) vs the host reference,
# error per (128-row tile, n_tile-column tile): which accumulators are wrong.
import os, sys
import torch
M, K, N, MT, NT = (int(a) for a in sys.argv[1:6])
os.environ["PIKA_FP8_M_TILES"], os.environ["PIKA_FP8_N_TILE"] = str(MT), str(NT)
from sglang_neuron.diffusion import neuron_api
neuron_api.initialize()
from sglang_neuron.diffusion.envs import compile_kwargs
from sglang_neuron.diffusion.quantization import fp8_linear as q
dev = torch.device("neuron:0")
torch.manual_seed(0)
q.fp8_linear_v2_launcher()
w = torch.randn(K, N) / K**0.5
x = torch.randn(M, K).bfloat16()
packed, scales = q.pack_weight(w)
ref = q.reference_linear(x.float(), packed, scales, N, False)
f = torch.compile(lambda: q.fp8_linear_v2(x.to(dev), packed.to(dev), scales.to(dev), None, N), fullgraph=True, **compile_kwargs())
out = f().cpu().float()
err = torch.zeros(-(-M // 128), -(-N // NT))
for i in range(err.shape[0]):
    for j in range(err.shape[1]):
        a, b = out[i * 128 : (i + 1) * 128, j * NT : (j + 1) * NT], ref[i * 128 : (i + 1) * 128, j * NT : (j + 1) * NT]
        err[i, j] = (a - b).norm() / b.norm()
print(f"M{M} K{K} N{N} {MT}x{NT}: total rel {((out - ref).norm() / ref.norm()).item():.3e}")
torch.set_printoptions(precision=3, linewidth=250, sci_mode=True)
print((err > 1e-2).int())
print("ratio out/ref per bad tile (first 6):", [round(((out[i*128:(i+1)*128, j*NT:(j+1)*NT]).norm() / ref[i*128:(i+1)*128, j*NT:(j+1)*NT].norm()).item(), 3) for i, j in (err > 1e-2).nonzero().tolist()[:6]])
