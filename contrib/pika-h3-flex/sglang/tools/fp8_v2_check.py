# fp8_v2_check.py: fp8_linear_v2 (pipelined, any M, fused SwiGLU) vs fp8_linear (v1) and the
# host references, on one core. Random weights; DiT-like activations (a few heavy channels).
import sys

import torch
import torch.nn.functional as F

from sglang_neuron.diffusion import neuron_api

neuron_api.initialize()
from sglang_neuron.diffusion.quantization import fp8_linear as q

dev = torch.device("neuron:0")
torch.manual_seed(0)
dim, inner = 5376, 1792
up, gate = ((torch.randn(dim, inner) / 73).bfloat16() for _ in range(2))
down = (torch.randn(inner, dim) / 42).bfloat16()
rows_list = [int(a) for a in sys.argv[1:]] or [4736, 300, 1000, 129]


def act(rows):
    x = torch.randn(rows, dim)
    x[:, torch.randperm(dim)[:64]] *= 20.0
    return x.bfloat16()


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


pu, su = q.pack_weight(torch.cat([up, gate], 1))
pw, sw = q.pack_swiglu_weight(up, gate)
pdn, sdn = q.pack_weight(down)
pu_d, su_d, pw_d, sw_d, pdn_d, sdn_d = (t.to(dev) for t in (pu, su, pw, sw, pdn, sdn))
ok = True
for rows in rows_list:
    x = act(rows)
    xd = x.to(dev)
    v2 = q.fp8_linear_v2(xd, pu_d, su_d, None, 2 * inner).cpu()
    ref = q.reference_linear(x, pu, su, 2 * inner, False)
    line = f"rows={rows} plain: finite={bool(torch.isfinite(v2).all())} vs_ref={rel(v2, ref):.5f}"
    if rows % 1024 == 0 or rows >= 1024:
        v1 = q.fp8_linear(xd, pu_d, su_d, None, 2 * inner).cpu()
        line += f" vs_v1={rel(v2, v1):.2e} bitwise_v1={torch.equal(v2, v1)}"
    sg = q.fp8_linear_v2(xd, pw_d, sw_d, None, swiglu=True).cpu()
    sg_ref = q.reference_swiglu(x, pw, sw, False)
    exact = F.silu(ref[:, inner:]) * ref[:, :inner]
    line += f" | swiglu: shape={tuple(sg.shape)} vs_ref={rel(sg, sg_ref):.5f} vs_unfused={rel(sg, exact):.5f}"
    h = exact.bfloat16()
    dn = q.fp8_linear_v2(h.to(dev), pdn_d, sdn_d, None, dim).cpu()
    dn_ref = q.reference_linear(h, pdn, sdn, dim, False)
    line += f" | down: shape={tuple(dn.shape)} vs_ref={rel(dn, dn_ref):.5f}"
    good = all(torch.isfinite(t).all() for t in (v2, sg, dn)) and rel(v2, ref) < 0.01 and rel(sg, sg_ref) < 0.01 and rel(dn, dn_ref) < 0.01
    ok &= good
    print(("PASS " if good else "FAIL ") + line, flush=True)
print("ALL PASS" if ok else "SOME FAIL", flush=True)
