# CPU emulation: relative L2 error of attention output when P (after max-subtraction) and V are FP8.
import torch
torch.manual_seed(0)
D, SQ, SK = 128, 256, 16384
def q8(x, dt, mx):
    return x.clamp(-mx, mx).to(dt).float()
def run(g, rank_frac):
    # QK-normed rows (unit RMS) with gain g; a shared low-rank part makes some keys align with queries.
    base = torch.randn(16, D)
    def rows(n):
        z = torch.randn(n, D) * (1 - rank_frac) + rank_frac * (torch.randn(n, 16) @ base) / 4
        return z / z.pow(2).mean(-1, keepdim=True).sqrt()
    q, k = rows(SQ) * g, rows(SK) * g
    v = torch.randn(SK, D)
    s = q @ k.T / D**0.5
    p = torch.exp(s - s.max(-1, keepdim=True).values)
    ref = (p @ v) / p.sum(-1, keepdim=True)
    den = p.sum(-1, keepdim=True)
    vs = v.abs().amax(0, keepdim=True) / 240
    v8 = q8(v / vs, torch.float8_e4m3fn, 240) * vs
    out = {}
    out["bf16 P,V"] = (p.bfloat16().float() @ v.bfloat16().float()) / den
    out["bf16 P, e4m3 V"] = (p.bfloat16().float() @ v8) / den
    for sc in (1, 2**4, 2**7):
        out[f"e4m3 P x{sc}, e4m3 V"] = (q8(p * sc, torch.float8_e4m3fn, 240) / sc @ v8) / den
    out["e5m2 P x2^14, e4m3 V"] = (q8(p * 2**14, torch.float8_e5m2, 57344) / 2**14 @ v8) / den
    pmax_mass = (p.max(-1).values / den.squeeze()).mean().item()
    res = {kk: ((o - ref).norm() / ref.norm()).item() for kk, o in out.items()}
    print(f"g={g} rank={rank_frac}: score std {s.std():.1f}, mean top-P share {pmax_mass:.3f}")
    for kk, e in res.items():
        print(f"   {kk:24s} rel L2 {e:.4f}")
for g, r in [(1, 0), (2, 0.5), (3, 0.8), (4, 0.9)]:
    run(g, r)
