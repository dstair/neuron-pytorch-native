# qk_fp8_emu.py DUMP_PREFIX BLOCKS [ROWS]: host emulation of FP8 attention numerics on the DiT's real
# attention inputs (PIKA_DUMP_QKV dumps: rank 0's first 2 heads of the first DiT forward, all keys), on
# ROWS random query rows (default 1024) per head. Relative L2 of the attention output vs fp32, for:
#   bf16      the current kernel's inputs (bf16 q/k/v, fp32 accumulation)
#   pv8       FP8 PV as built: E4M3 P (unscaled, from the bf16 P) and E4M3 V (per-channel scale)
#   qk8       E4M3 Q and K before QK^T, Q per row (token) scale, K one scale per head (foldable)
#   qk8_tok   E4M3 Q and K, both per row (K's would need an extra pass over the scores)
#   qk8+pv8   qk8 and pv8 together
#   raw8      E4M3 Q and K cast unscaled (clamped to +-240), the softmax scale applied to the scores
#   raw8+pv8  raw8 and pv8 together
# and per block / head |q|max, |k|max and the fraction of q / k elements below E4M3's smallest normal.
# plus the score error |ds| (nats, after the softmax scale) for qk8. E4M3 here = OCP e4m3fn clamped to
# +-240, which matches trn2's legacy E4M3 on that range.
import sys
import torch

prefix, blocks = sys.argv[1], [int(b) for b in sys.argv[2].split(",")]
ROWS = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
E4 = 240.0


def e4(x, scale):
    return (x / scale).clamp(-E4, E4).to(torch.float8_e4m3fn).float() * scale


def attend(q, k, v, scale, qk_mode=None, pv8=False):
    qf, kf, vf = q.float(), k.float(), v.float()
    if qk_mode == "head":
        qf = e4(qf, qf.abs().amax(-1, keepdim=True) / E4)
        kf = e4(kf, kf.abs().amax() / E4)
    elif qk_mode == "raw":
        qf, kf = e4(qf, 1.0), e4(kf, 1.0)
    elif qk_mode == "tok":
        qf = e4(qf, qf.abs().amax(-1, keepdim=True) / E4)
        kf = e4(kf, kf.abs().amax(-1, keepdim=True) / E4)
    s = (qf @ kf.T) * scale
    m = s.amax(-1, keepdim=True)
    p = torch.exp(s - m)
    rs = p.sum(-1, keepdim=True)
    if pv8:
        p = p.bfloat16().float().to(torch.float8_e4m3fn).float()
        vs = vf.abs().amax(0, keepdim=True) / E4
        vf = e4(vf, vs)
    return (p @ vf) / rs, s


torch.manual_seed(0)
print(f"{'block':>5s} {'head':>4s} {'S':>6s} {'|s|max':>7s} {'bf16':>9s} {'pv8':>9s} {'qk8':>9s} {'qk8_tok':>9s} "
      f"{'qk8+pv8':>9s} {'raw8':>9s} {'raw8+pv8':>9s} {'|q|,|k|max':>12s} {'sub q,k':>11s} {'ds p50':>7s} {'ds p99':>7s} {'ds max':>7s}")
for b in blocks:
    d = torch.load(f"{prefix}_qkv{b}.pt")
    q, k, v, scale = d["q"][0], d["k"][0], d["v"][0], d["scale"]
    for h in range(q.shape[0]):
        rows = torch.randperm(q.shape[1])[:ROWS]
        qh, kh, vh = q[h, rows], k[h], v[h]
        ref, s_ref = attend(qh.float(), kh.float(), vh.float(), scale)
        rel = lambda o: ((o - ref).norm() / ref.norm()).item()
        out = {name: attend(qh, kh, vh, scale, mode, pv)[0] for name, mode, pv in
               (("bf16", None, False), ("pv8", None, True), ("qk8_tok", "tok", False), ("qk8+pv8", "head", True), ("raw8", "raw", False), ("raw8+pv8", "raw", True))}
        o_qk, s_qk = attend(qh, kh, vh, scale, "head")
        ds = (s_qk - s_ref).abs().flatten()
        sample = ds[torch.randint(0, ds.numel(), (2_000_000,))]
        print(f"{b:5d} {h:4d} {kh.shape[0]:6d} {s_ref.abs().max().item():7.2f} {rel(out['bf16']):9.3e} {rel(out['pv8']):9.3e} "
              f"{rel(o_qk):9.3e} {rel(out['qk8_tok']):9.3e} {rel(out['qk8+pv8']):9.3e} {rel(out['raw8']):9.3e} {rel(out['raw8+pv8']):9.3e} "
              f"{qh.abs().max().item():5.1f},{kh.abs().max().item():5.1f} "
              f"{(qh.abs() < 2**-6).float().mean().item():5.3f},{(kh.abs() < 2**-6).float().mean().item():5.3f} "
              f"{sample.quantile(0.5).item():7.3f} {sample.quantile(0.99).item():7.3f} {ds.max().item():7.3f}", flush=True)
