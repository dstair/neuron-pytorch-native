# attn_fp8pv_check.py [SHAPES]: the plugin's FP8-PV attention (nki_attention with PIKA_ATTN_FP8PV=1,
# attention/attention_fp8pv.py) against the stock BF16 kernel (_attention_launch) on one core, both vs a
# host fp32 reference on a subset of query rows, plus the cold per-call time (median of 10). SHAPES
# "H x S" comma list (default "1x3000,1x13159,2x37735": one section, a partial second section, the
# model's per-call shape with its 359-key tail). Run with -e PIKA_ATTN_FP8PV=1 and / or
# -e PIKA_ATTN_FP8QK=1 (FP8 QK^T, Q per query and K per head scaled).
import os, sys, time
import torch
from sglang_neuron.diffusion import neuron_api

neuron_api.initialize()
assert "1" in (os.environ.get("PIKA_ATTN_FP8PV"), os.environ.get("PIKA_ATTN_FP8QK")), "run with PIKA_ATTN_FP8PV=1 / PIKA_ATTN_FP8QK=1"
from sglang_neuron.diffusion.envs import compile_kwargs
from sglang_neuron.diffusion.attention.cp_attention import _attention_launch, nki_attention

SHAPES = [tuple(int(v) for v in s.split("x")) for s in (sys.argv[1] if len(sys.argv) > 1 else "1x3000,1x13159,2x37735").split(",")]
D = 128
torch._dynamo.config.recompile_limit = 64
dev = torch.device("neuron:0")


def timed(fn):
    out = fn()
    torch.neuron.synchronize()
    ts = []
    for _ in range(10):
        t0 = time.perf_counter(); fn(); torch.neuron.synchronize(); ts.append(time.perf_counter() - t0)
    return out, sorted(ts)[5] * 1e3


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


for H, S in SHAPES:
    torch.manual_seed(0)
    q = (torch.randn(H, S, D) * 2.0).bfloat16()  # unscaled; the softmax scale is D**-0.5
    k = torch.randn(H, S, D).bfloat16()
    v = torch.randn(H, S, D)
    v[:, :, :8] *= 6.0  # a few heavy channels
    v = v.bfloat16()
    qd, kd, vd = q.to(dev), k.to(dev), v.to(dev)
    qsd = (q.float() * D**-0.5).bfloat16().to(dev)
    f_b = torch.compile(lambda: _attention_launch(qsd, kd, vd), fullgraph=True, dynamic=False, **compile_kwargs())
    f_8 = torch.compile(lambda: nki_attention(qd[None], kd[None], vd[None], D**-0.5)[0], fullgraph=True, dynamic=False,
                        **compile_kwargs())
    ob, tb = timed(f_b)
    o8, t8 = timed(f_8)
    ob, o8 = ob.cpu().float(), o8.cpu().float()  # [H, D, S_q]
    # host fp32 reference on the first 256 and last 200 query rows
    rows = torch.cat([torch.arange(256), torch.arange(S - 200, S)])
    sc = (q.float()[:, rows] @ k.float().transpose(1, 2)) * D**-0.5
    ref = (torch.softmax(sc, -1) @ v.float()).transpose(1, 2)  # [H, D, rows]
    finite = bool(torch.isfinite(o8).all())
    print(f"H={H} S={S}: fp8 vs bf16 kernel rel {rel(o8, ob):.3e} (finite {finite}); on {len(rows)} rows vs fp32 host: "
          f"bf16 {rel(ob[:, :, rows], ref):.3e}, fp8 {rel(o8[:, :, rows], ref):.3e}, last 103 rows fp8 "
          f"{rel(o8[:, :, S - 103:], ob[:, :, S - 103:]):.3e}; time bf16 {tb:.3f} ms fp8 {t8:.3f} ms ({tb / t8:.3f}x)",
          flush=True)
