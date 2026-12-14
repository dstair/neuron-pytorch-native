# block_sparse_emu.py DUMP_PREFIX BLOCKS [QTILES] [KT]: can block-sparse attention work on the DiT at all?
# On QTILES (default 4) random 128-row video query tiles per head of the PIKA_DUMP_QKV dumps, each query
# tile keeps a fraction f of the KT-key tiles (default 512, raster packed order; text/audio keys always
# kept) and the output's rel. L2 vs full attention (fp32) is printed for:
#   oracle  the f key tiles with the most true softmax mass for that query tile (the best any selector
#           can do at this granularity)
#   pooled  the f key tiles with the highest mean-pooled score (mean q of the tile . mean k of the key
#           tile): a cheap runtime selector (SpargeAttn-like)
# plus the softmax mass the oracle keeps. f in {0.5, 0.3, 0.2, 0.1}.
import sys
import torch

prefix, blocks = sys.argv[1], [int(b) for b in sys.argv[2].split(",")]
QTILES = int(sys.argv[3]) if len(sys.argv) > 3 else 4
KT = int(sys.argv[4]) if len(sys.argv) > 4 else 512
QT, FRACS = 128, (0.5, 0.3, 0.2, 0.1)

torch.manual_seed(0)
print(f"{'block':>5s} {'head':>4s} " + " ".join(f"{'f=' + str(f) + ' orc/pool/mass':>24s}" for f in FRACS))
for blk in blocks:
    d = torch.load(f"{prefix}_qkv{blk}.pt")
    S = d["k"].shape[2]
    tags = d["token_tags"][:S].long()
    vid = tags == tags.mode().values.item()
    nk = -(-S // KT)
    kt_global = torch.tensor([not vid[b * KT:(b + 1) * KT].all() for b in range(nk)])
    q, k, v, scale = d["q"][0, :, :S].float(), d["k"][0].float(), d["v"][0].float(), d["scale"]
    vid_tiles = [a for a in range(S // QT) if vid[a * QT:(a + 1) * QT].all()]
    for h in range(q.shape[0]):
        kpool = torch.stack([k[h, b * KT:(b + 1) * KT].mean(0) for b in range(nk)])  # [nk, D]
        res = {f: [0.0, 0.0, 0.0, 0.0] for f in FRACS}  # err^2 orc, err^2 pool, ref^2, mass
        for a in torch.tensor(vid_tiles)[torch.randperm(len(vid_tiles))[:QTILES]].tolist():
            qs = q[h, a * QT:(a + 1) * QT]
            s = (qs @ k[h].T) * scale
            p = torch.softmax(s, -1)
            ref = p @ v[h]
            pad = nk * KT - S
            mass = torch.nn.functional.pad(p, (0, pad)).reshape(QT, nk, KT).sum(-1).mean(0)  # [nk]
            pooled = (qs.mean(0) @ kpool.T)
            for f in FRACS:
                n = max(1, int(round(f * nk)))
                for i, score in enumerate((mass, pooled)):
                    sel = torch.zeros(nk, dtype=torch.bool)
                    sel[score.masked_fill(kt_global, float("inf")).topk(n).indices] = True
                    m = sel.repeat_interleave(KT)[:S]
                    o = torch.softmax(s.masked_fill(~m[None], float("-inf")), -1) @ v[h]
                    res[f][i] += (o - ref).pow(2).sum().item()
                    if i == 0:
                        res[f][3] += mass[sel].sum().item() / QTILES
                res[f][2] += ref.pow(2).sum().item()
        print(f"{blk:5d} {h:4d} " + " ".join(
            f"{(r[0] / r[2]) ** 0.5:8.3f} {(r[1] / r[2]) ** 0.5:7.3f} {r[3]:7.3f}" for r in res.values()), flush=True)
