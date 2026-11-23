# fp8_3xl_check.py: fp8_linear_v2 at the trn2.3xl TP4 shapes vs the host reference (kernel
# correctness) and vs the exact BF16 product (FP8's own error), on one core. Random weights,
# DiT-like activations (a few heavy channels).
#   DiT attention: fused Q/K/V 5376 -> 3 x 1792, out 1792 -> 5376, over the gathered ~37.7k rows.
#   DiT FFN: 5376 -> 2 x 3584 (SwiGLU) -> 5376, over the SP rows (~9.4k).
#   Text encoder MLP (Qwen3-VL-32B): 5120 -> 2 x 6400 (SwiGLU) -> 5120, prompt (~300) and
#   ref2va-image (~7k) rows.
import torch
import torch.nn.functional as F

from sglang_neuron.diffusion import neuron_api

neuron_api.initialize()
from sglang_neuron.diffusion.quantization import fp8_linear as q

dev = torch.device("neuron:0")
torch.manual_seed(0)


def act(rows, dim):
    x = torch.randn(rows, dim)
    x[:, torch.randperm(dim)[:64]] *= 20.0
    return x.bfloat16()


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


ok = True


def report(name, got, ref, exact):
    global ok
    good = bool(torch.isfinite(got).all()) and rel(got, ref) < 0.01
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} {name}: shape={tuple(got.shape)} vs_ref={rel(got, ref):.5f} "
          f"vs_bf16={rel(got, exact):.4f}", flush=True)


def linear(name, k, n, rows_list):
    w = (torch.randn(k, n) / k**0.5).bfloat16()
    pw, sw = q.pack_weight(w)
    pd, sd = pw.to(dev), sw.to(dev)
    for rows in rows_list:
        x = act(rows, k)
        got = q.fp8_linear_v2(x.to(dev), pd, sd, None, n).cpu()
        report(f"{name} rows={rows}", got, q.reference_linear(x, pw, sw, n, False), x.float() @ w.float())


def swiglu(name, k, inner, rows_list):
    up, gate = ((torch.randn(k, inner) / k**0.5).bfloat16() for _ in range(2))
    down = (torch.randn(inner, k) / inner**0.5).bfloat16()
    pw, sw = q.pack_swiglu_weight(up, gate)
    pdn, sdn = q.pack_weight(down)
    pw_d, sw_d, pdn_d, sdn_d = (t.to(dev) for t in (pw, sw, pdn, sdn))
    for rows in rows_list:
        x = act(rows, k)
        h = q.fp8_linear_v2(x.to(dev), pw_d, sw_d, None, swiglu=True)
        out = q.fp8_linear_v2(h, pdn_d, sdn_d, None, k).cpu()
        h_exact = F.silu(x.float() @ gate.float()) * (x.float() @ up.float())
        report(f"{name} upgate rows={rows}", h.cpu(), q.reference_swiglu(x, pw, sw, False), h_exact)
        hb = h.cpu()
        report(f"{name} mlp rows={rows}", out, q.reference_linear(hb, pdn, sdn, k, False),
               h_exact.bfloat16().float() @ down.float())


linear("dit qkv", 5376, 3 * 1792, [37735, 4736])
linear("dit out", 1792, 5376, [37735, 4736])
swiglu("dit ffn", 5376, 3584, [9434])
swiglu("te mlp", 5120, 6400, [300, 7000])
print("ALL PASS" if ok else "SOME FAIL", flush=True)
