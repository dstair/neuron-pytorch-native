# fp8_pq_check.py ROWS: the AdaLN kernel's per-row FP8 output (row_quant: packed int8 [S, H + 4])
# feeding fp8_linear_v2(prequantized=True), on one core, at the DiT's norm2 call (RMSNorm, gated
# residual, per-row modulation tables gathered by row index).
#   1. AdaLN ROW (kernel) vs the bridge's BF16 output packed on the host (pack_rows_fp8).
#   2. v2 up+gate (fused SwiGLU) on the prequantized input vs on the BF16 input it quantizes itself.
#   3. Compiled wall times: AdaLN NONE vs ROW; whole FFN v2 from BF16 vs from prequantized;
#      AdaLN+FFN both ways (what a DiT block pays).
import sys, time

import torch
import torch.nn.functional as F

from sglang_neuron.diffusion import neuron_api

neuron_api.initialize()
from sglang_neuron.diffusion.quantization import fp8_linear as q
from sglang_neuron.diffusion.quantization.adaln_kernels import adaln_modulate

rows = int(sys.argv[1]) if len(sys.argv) > 1 else 4736
dev = torch.device("neuron:0")
torch.manual_seed(0)
H, inner, T = 5376, 1792, 6  # T distinct modulation rows (timestep x modality)
attn_out = (torch.randn(rows, H) * 0.5).bfloat16()
residual = torch.randn(rows, H).bfloat16()
mul = (1.0 + 0.3 * torch.randn(T, H)).bfloat16()
add = (0.2 * torch.randn(T, H)).bfloat16()
gate = (0.5 * torch.randn(T, H)).bfloat16()
idx = torch.randint(0, T, (rows,))
up, gte = ((torch.randn(H, inner) / 73).bfloat16() for _ in range(2))
down = (torch.randn(inner, H) / 42).bfloat16()
pw, sw = q.pack_swiglu_weight(up, gte)
pdn, sdn = q.pack_weight(down)
pw, sw, pdn, sdn = (t.to(dev) for t in (pw, sw, pdn, sdn))
A, R, M_, AD, G, I = (t.to(dev) for t in (attn_out, residual, mul, add, gate, idx))


def ada(row_quant):
    return adaln_modulate(A, M_, AD, eps=1e-6, norm_type="rms_norm", residual=R, gate=G, row_indices=I, row_quant=row_quant)


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


res_bf, h_bf = (t.cpu() for t in ada(False))
res_q, h_q = (t.cpu() for t in ada(True))
host_packed = q.pack_rows_fp8(h_bf)
print(f"ADALN residual_out bitwise={torch.equal(res_bf, res_q)}  packed shape={tuple(h_q.shape)} dtype={h_q.dtype}", flush=True)
deq_k, deq_h = q.unpack_rows_fp8(h_q), q.unpack_rows_fp8(host_packed)
sk, sh = h_q[:, H:].contiguous().view(torch.float32), host_packed[:, H:].contiguous().view(torch.float32)
print(f"ADALN ROW vs bf16-then-pack: dequant rel={rel(deq_k, deq_h):.5f} vs bf16 rel={rel(deq_k, h_bf):.5f} "
      f"(host pack vs bf16 {rel(deq_h, h_bf):.5f}); scale rel={rel(sk, sh):.2e}; "
      f"value bytes equal {(h_q[:, :H] == host_packed[:, :H]).float().mean().item() * 100:.2f}%", flush=True)

hq_d, hbf_d = h_q.to(dev), h_bf.to(dev)
sg_pq = q.fp8_linear_v2(hq_d, pw, sw, None, swiglu=True).cpu()
sg_bf = q.fp8_linear_v2(hbf_d, pw, sw, None, swiglu=True).cpu()
sg_hostpack = q.fp8_linear_v2(host_packed.to(dev), pw, sw, None, swiglu=True).cpu()
print(f"V2 swiglu: prequantized(kernel adaln) vs bf16 input rel={rel(sg_pq, sg_bf):.5f}; "
      f"prequantized(host pack) vs bf16 input rel={rel(sg_hostpack, sg_bf):.2e} bitwise={torch.equal(sg_hostpack, sg_bf)}; "
      f"finite={bool(torch.isfinite(sg_pq).all())}", flush=True)


def timed(name, fn, *args):
    f = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
    f(*args)
    ts = []
    for _ in range(8):
        t = time.perf_counter()
        out = f(*args)
        (out[-1] if isinstance(out, tuple) else out).reshape(-1)[:1].cpu()
        ts.append((time.perf_counter() - t) * 1e3)
    print(f"TIME {name}: {sorted(ts)[len(ts) // 2]:.3f} ms", flush=True)


ffn = lambda x: q.fp8_linear_v2(q.fp8_linear_v2(x, pw, sw, None, swiglu=True), pdn, sdn, None, H)
timed("adaln NONE", lambda: ada(False))
timed("adaln ROW", lambda: ada(True))
timed("ffn v2 from bf16", ffn, hbf_d)
timed("ffn v2 prequantized", ffn, hq_d)
timed("adaln NONE + ffn v2", lambda: ffn(ada(False)[1]))
timed("adaln ROW + ffn v2 prequantized", lambda: ffn(ada(True)[1]))
