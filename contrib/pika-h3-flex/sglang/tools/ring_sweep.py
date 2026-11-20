# ring_sweep.py ROWS [ROWS ...]: the MiniMax-H3 ring-attention kernel (ring_attention_const_max_fwd,
# via ring_attention._ring_attend) at several per-rank row counts, on one CP ring, vs an fp32 CPU
# reference of the same rows over every rank's K/V.
#
#   python3 -m torch.distributed.run --nproc-per-node 64 ring_sweep.py 9824 10240 11264 12288 13632
#
# At 64 ranks the rings are the production CP groups (TP8 x CP8: the columns of the trn2 8 x 8
# physical mesh, parallel_state._build_2d_mesh); 8 arbitrary cores such as 0-7 are not a ring the
# runtime can route ("no_hier must_use_ring"). Each rank draws its Q/K/V from seed 1000 + rank,
# so a rank can rebuild its whole ring's K/V for the reference (softmax is order-independent over
# keys, so the ring order does not matter).
# 7 heads x 128 = the DiT's per-TP-rank shape at TP8. Env: HEADS (7), SCALE_IN (1.0, input std),
# NUM_PAD (0, zero pad keys ending the sequence on the last rank of the ring), GAIN_BLOCK (unset:
# plain randn; N: Q and K RMS-normalized and scaled by DiT block N's QK-norm gains, TP rank 0's
# heads, from /models/MiniMax-H3/transformer, as the DiT feeds the kernel), RING_IMPL (plugin:
# the const-max kernel the DiT uses; nkilib: nkilib.experimental ring_attention_spmd_fwd, online
# softmax, no pad-key support, so NUM_PAD must be 0).
import os, sys, time

import torch

rank, world, local_rank = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
os.environ["NEURON_RT_VISIBLE_CORES"] = str(local_rank)
os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:62182")
os.environ.setdefault("TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION", "1")

from sglang_neuron.diffusion import neuron_api  # noqa: E402  (vocab-pass opt-out before compiles)
from sglang_neuron.parallel.neuron_init import init_neuron_ranks, runtime_barrier  # noqa: E402

init_neuron_ranks(rank, world, local_rank, world)
runtime_barrier()
from sglang_neuron.diffusion.models.minimax_h3.ring_attention import _ring_attend  # noqa: E402

dev = torch.device("neuron", local_rank)
H, D = int(os.environ.get("HEADS", 7)), 128
std = float(os.environ.get("SCALE_IN", 1.0))
num_pad = int(os.environ.get("NUM_PAD", 0))
scale = D ** -0.5
if world == 64:
    from sglang_neuron.diffusion.distributed.parallel_state import _build_2d_mesh

    groups = tuple(tuple(g) for g in _build_2d_mesh(list(range(64)), 8, 8)[1])
else:
    groups = (tuple(range(world)),)
ring = next(g for g in groups if rank in g)
ring_size = len(ring)
REPORT = {groups[0][0], groups[0][-1], groups[-1][-1]}


gains = None
if os.environ.get("GAIN_BLOCK"):
    import json

    from safetensors import safe_open

    tdir = "/models/MiniMax-H3/transformer"
    wmap = json.load(open(f"{tdir}/diffusion_pytorch_model.safetensors.index.json"))["weight_map"]
    gains = []
    for name in ("norm_q", "norm_k"):
        key = f"transformer_blocks.{os.environ['GAIN_BLOCK']}.attn.{name}.weight"
        with safe_open(f"{tdir}/{wmap[key]}", "pt") as f:
            gains.append(f.get_tensor(key).float().reshape(-1)[-D:])  # per-head-dim gain [D]


def draw(r, rows):
    g = torch.Generator().manual_seed(1000 + r)
    q, k, v = (torch.randn(1, rows, H, D, generator=g) * std for _ in range(3))
    if gains is not None:  # RMSNorm over head_dim, then the block's gain (as norm_q / norm_k)
        q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6) * gains[0]
        k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6) * gains[1]
    if num_pad and r == ring[-1]:  # pad keys end the sequence: zero K and V
        k[:, rows - num_pad :] = 0
        v[:, rows - num_pad :] = 0
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


impl = os.environ.get("RING_IMPL", "plugin")
if impl == "nkilib":
    assert num_pad == 0, "nkilib ring attention has no pad-key support"
    from nkilib.experimental.attention.ring_attention_fwd import ring_attention_spmd_fwd

    from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel

    nkilib_ring = wrap_nki_kernel(ring_attention_spmd_fwd, supported_lnc=(2,))

    def attend(q, k, v):
        # [B, S, N, D] token-major -> [B, N, S, D]; the kernel returns [B, N, S, D]: to d-major.
        q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
        out = nkilib_ring(q, k, v, replica_groups=groups, num_workers=ring_size, softmax_scale=scale,
                          use_causal_mask=False, training=False, tp_q=True, tp_k=True)
        out = out[0] if isinstance(out, (tuple, list)) else out
        return out.transpose(-1, -2)
else:
    def attend(q, k, v):
        return _ring_attend(q, k, v, groups, ring_size, scale, num_pad)

for rows in [int(a) for a in sys.argv[1:]]:
    q, k, v = draw(rank, rows)
    f = torch.compile(attend, backend="neuron", fullgraph=True, dynamic=False)
    t = time.time()
    out = f(q.to(dev), k.to(dev), v.to(dev)).cpu().float()  # d-major [1, H, D, rows]
    first_s = time.time() - t
    t = time.time()
    f(q.to(dev), k.to(dev), v.to(dev)).cpu()
    warm_s = time.time() - t
    finite = torch.isfinite(out)
    bad_rows = (~finite).any(dim=2)[0]  # [H, rows]
    # Reference on a spread of rows (a few ranks only: it is ~rows x ring x H work).
    msg = ""
    if rank in REPORT:
        ks, vs = zip(*(draw(r, rows)[1:] for r in ring))
        K = torch.cat(ks, 1)[0].float().transpose(0, 1)  # [H, S, D]
        V = torch.cat(vs, 1)[0].float().transpose(0, 1)
        if num_pad:
            K, V = K[:, : K.shape[1] - num_pad], V[:, : V.shape[1] - num_pad]
        idx = torch.unique(torch.cat([torch.linspace(0, rows - 1, 48).long(), torch.tensor([rows - 1])]))
        Q = q[0, idx].float().transpose(0, 1)  # [H, n, D]
        ref = torch.softmax(Q @ K.transpose(1, 2) * scale, -1) @ V  # [H, n, D]
        got = out[0][:, :, idx].transpose(1, 2)  # [H, n, D]
        ok = torch.isfinite(got)
        err = (got - ref).abs()[ok].max().item() if ok.any() else float("nan")
        msg = f" sampled max_err={err:.4f} sampled_nonfinite={int((~ok).sum())}"
    first_bad = [int(torch.nonzero(bad_rows[h])[0]) if bad_rows[h].any() else -1 for h in range(H)]
    if rank not in REPORT and not (~finite).any():
        continue
    print(f"RING impl={impl} rank={rank} rows={rows} world={world} ring={ring_size} heads={H} pad={num_pad} "
          f"nonfinite={int((~finite).sum())}/{finite.numel()} bad_rows_per_head={bad_rows.sum(1).tolist()} "
          f"first_bad_row_per_head={first_bad}{msg} first={first_s:.0f}s warm={warm_s * 1e3:.1f}ms", flush=True)
