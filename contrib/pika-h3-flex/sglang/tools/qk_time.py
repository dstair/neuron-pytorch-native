# qk_time.py [H] [S]: where the FP8-QK attention call's cold time goes, on one core (median of 10):
# the whole nki_attention (torch-side scaling + d-major transposes + kernel), the kernel alone on
# prepared inputs, the torch-side preparation alone, and the stock BF16 kernel. Also the host
# emulation of the same FP8 QK numerics (rel. L2 vs fp32), to check the kernel against it.
# Run with -e PIKA_ATTN_FP8QK=1 (and PIKA_ATTN_FP8PV as wanted).
import sys, time
import torch
from sglang_neuron.diffusion import neuron_api

neuron_api.initialize()
from sglang_neuron.diffusion.envs import compile_kwargs
from sglang_neuron.diffusion.attention import cp_attention as cp

assert cp._ATTN_FP8QK, "run with PIKA_ATTN_FP8QK=1"
H = int(sys.argv[1]) if len(sys.argv) > 1 else 2
S = int(sys.argv[2]) if len(sys.argv) > 2 else 37735
D, E4 = 128, 240.0
dev = torch.device("neuron:0")
torch.manual_seed(0)
q = (torch.randn(H, S, D) * 2.0).bfloat16()  # unscaled; the softmax scale is D**-0.5
k = torch.randn(H, S, D).bfloat16()
v = torch.randn(H, S, D).bfloat16()
qd, kd, vd = q.to(dev), k.to(dev), v.to(dev)
qsd = (q.float() * D**-0.5).bfloat16().to(dev)


def timed(fn):
    f = torch.compile(fn, fullgraph=True, dynamic=False, **compile_kwargs())
    out = f()
    torch.neuron.synchronize()
    ts = []
    for _ in range(10):
        t0 = time.perf_counter(); f(); torch.neuron.synchronize(); ts.append(time.perf_counter() - t0)
    return out, sorted(ts)[5] * 1e3


_, t_all = timed(lambda: cp.nki_attention(qd[None], kd[None], vd[None], D**-0.5)[0])
o_k, t_kern = timed(lambda: cp._attention_fp8qk_launch(qd, kd, vd))
o_b, t_bf = timed(lambda: cp._attention_launch(qsd, kd, vd))
print(f"H={H} S={S}: nki_attention {t_all:.3f} ms, kernel alone {t_kern:.3f}; bf16 kernel {t_bf:.3f} ms", flush=True)

# host emulation on 512 rows: E4M3 = e4m3fn clamped to 240 (trn2's E4M3 on that range), Q / K unscaled
rows = torch.cat([torch.arange(256), torch.arange(S - 256, S)])
qf, kf, vf = q.float(), k.float(), v.float()
e4 = lambda x: x.clamp(-E4, E4).to(torch.float8_e4m3fn).float()
ref = (torch.softmax((qf[:, rows] @ kf.transpose(1, 2)) * D**-0.5, -1) @ vf).transpose(1, 2)
emu = (torch.softmax((e4(qf[:, rows]) @ e4(kf).transpose(1, 2)) * D**-0.5, -1) @ vf).transpose(1, 2)
ok = o_k.cpu().float()[:, :, rows]
rel = lambda a, b: ((a - b).norm() / b.norm()).item()
print(f"rel vs fp32 on {len(rows)} rows: kernel {rel(ok, ref):.3e}, host emulation {rel(emu, ref):.3e}, kernel vs emulation "
      f"{rel(ok, emu):.3e}", flush=True)
