# dump_cmp.py DIR A B [C ...]: compare PIKA_DUMP_DIT dumps (<DIR>/<tag>_{video,audio,block<i>}.pt)
# of run A against each other run: rel L2 and max |diff| over the rows both hold (rank 0's hidden-state
# shard differs in length across TP sizes; its first rows are the same sequence rows).
import glob, os, re, sys
import torch

d, base, others = sys.argv[1], sys.argv[2], sys.argv[3:]


def names(tag):
    out = {}
    for p in glob.glob(os.path.join(d, f"{tag}_*.pt")):
        out[os.path.basename(p)[len(tag) + 1 : -3]] = p
    return out


def key(n):
    m = re.match(r"block(-?\d+)", n)
    return (0, int(m.group(1))) if m else (1, n)


a = names(base)
for o in others:
    b = names(o)
    print(f"== {base} vs {o}")
    for n in sorted(set(a) & set(b), key=key):
        x, y = torch.load(a[n]).float(), torch.load(b[n]).float()
        r = min(x.shape[1], y.shape[1])
        x, y = x[:, :r], y[:, :r]
        diff = (x - y).norm() / x.norm().clamp_min(1e-30)
        print(f"{n:10s} rows {r:6d} rel L2 {diff:.3e}  max|diff| {(x - y).abs().max():.3e}  |x| max {x.abs().max():.3e}")
