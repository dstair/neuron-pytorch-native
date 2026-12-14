# window_attn_emu.py DUMP_PREFIX BLOCKS [ROWS]: host emulation of windowed (local) attention on the DiT's
# real attention inputs (PIKA_DUMP_QKV dumps with position_ids / token_tags, scratch PIKA_DUMP_DIT_CALL).
# For ROWS random video query rows (default 1024) per head, against full attention in fp32:
#   layout     the packed sequence: rows per token tag, the video grid (t, h, w extents), and how far
#              apart packed-adjacent video rows are (is the packed order raster?)
#   mass       softmax mass outside a (dt, dh, dw) window, per query (p50 / p90 / p99)
#   win        rel. L2 of the output when video queries see only video keys in the window plus every
#              non-video key (text and audio stay global); non-video queries keep full attention
#   tile       the same at the kernel's granularity: a 128-row query tile keeps a 512-key tile if any
#              pair in them is in the window or the key tile holds a non-video key (what attention_cte
#              could skip at trace time); prints the kept fraction of (query tile, key tile) pairs
# Windows are half-widths in latent units, e.g. 2,8,8 = |dt| <= 2, |dh| <= 8, |dw| <= 8.
import sys
import torch

prefix, blocks = sys.argv[1], [int(b) for b in sys.argv[2].split(",")]
ROWS = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
WINDOWS = [tuple(int(x) for x in w.split(",")) for w in
           (sys.argv[4].split(";") if len(sys.argv) > 4 and sys.argv[4] else ["1,8,8", "2,8,8", "2,12,12", "3,16,16", "99,8,8", "2,99,99"])]
QT, KT = 128, 512


def stats(x):
    return " ".join(f"{x.quantile(p).item():.3f}" for p in (0.5, 0.9, 0.99))


first = torch.load(f"{prefix}_qkv{blocks[0]}.pt")
pos, tags = first["position_ids"].long(), first["token_tags"].long()
S = first["k"].shape[2]
pos, tags = pos[:S], tags[:S]
vid_tag = tags.mode().values.item()  # video rows dominate
is_vid = tags == vid_tag
print("rows per tag:", {int(t): int((tags == t).sum()) for t in tags.unique()}, "video tag", vid_tag, "S", S)
vp = pos[is_vid]
print("video grid extents (min..max per axis):", [(int(vp[:, a].min()), int(vp[:, a].max())) for a in range(3)])
for t in tags.unique():
    if t != vid_tag:
        p = pos[tags == t]
        print(f"tag {int(t)} position extents:", [(int(p[:, a].min()), int(p[:, a].max())) for a in range(3)])
vi = is_vid.nonzero().squeeze(1)
step = (pos[vi[1:]] - pos[vi[:-1]]).abs()
print("packed-adjacent video rows, |dpos| per axis: mean", step.float().mean(0).tolist(),
      "; contiguous video runs:", int(((vi[1:] - vi[:-1]) != 1).sum()) + 1)

# Per window: which (query tile, key tile) pairs a tile-granular kernel keeps (independent of head).
nq, nk = -(-S // QT), -(-S // KT)
def in_window(pq, pk, w):  # [a, 3], [b, 3] -> [a, b]
    d = (pq[:, None, :] - pk[None, :, :]).abs()
    return (d[..., 0] <= w[0]) & (d[..., 1] <= w[1]) & (d[..., 2] <= w[2])

tile_keep = {}
for w in WINDOWS:
    keep = torch.zeros(nq, nk, dtype=torch.bool)
    for a in range(nq):
        qs = slice(a * QT, min(S, (a + 1) * QT))
        qv = is_vid[qs]
        if not qv.all():
            keep[a] = True
            continue
        for b in range(nk):
            ks = slice(b * KT, min(S, (b + 1) * KT))
            if not is_vid[ks].all():
                keep[a, b] = True
                continue
            # bounding-box test first, then exact
            pq, pk = pos[qs], pos[ks]
            lo = (pq.min(0).values - pk.max(0).values).clamp(min=0)
            lo2 = (pk.min(0).values - pq.max(0).values).clamp(min=0)
            gap = torch.maximum(lo, lo2)
            if (gap[0] > w[0]) or (gap[1] > w[1]) or (gap[2] > w[2]):
                continue
            keep[a, b] = in_window(pq, pk, w).any()
    tile_keep[w] = keep
    print(f"window {w}: tile pairs kept {keep.float().mean().item():.3f}", flush=True)

torch.manual_seed(0)
print(f"{'block':>5s} {'head':>4s} {'window':>12s} {'mass out p50/p90/p99':>22s} {'win':>9s} {'tile':>9s} {'tile kept':>9s}")
for blk in blocks:
    d = torch.load(f"{prefix}_qkv{blk}.pt")
    q, k, v, scale = d["q"][0, :, :S].float(), d["k"][0].float(), d["v"][0].float(), d["scale"]
    for h in range(q.shape[0]):
        rows = vi[torch.randperm(vi.numel())[:ROWS]]
        s = (q[h, rows] @ k[h].T) * scale
        p = torch.softmax(s, -1)
        ref = p @ v[h]
        for w in WINDOWS:
            m = in_window(pos[rows], pos, w) | ~is_vid[None, :]
            mass_out = (p * ~m).sum(-1)
            o_win = torch.softmax(s.masked_fill(~m, float("-inf")), -1) @ v[h]
            mt = tile_keep[w][rows // QT].repeat_interleave(KT, 1)[:, :S]
            o_tile = torch.softmax(s.masked_fill(~mt, float("-inf")), -1) @ v[h]
            rel = lambda o: ((o - ref).norm() / ref.norm()).item()
            print(f"{blk:5d} {h:4d} {str(w):>12s} {stats(mass_out):>22s} {rel(o_win):9.3e} {rel(o_tile):9.3e} "
                  f"{mt.float().mean().item():9.3f}", flush=True)
