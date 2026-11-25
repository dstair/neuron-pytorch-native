# attn_ceiling.py MODE [S] [HEADS]: device time of the DiT's attention_cte (tp_out, the plugin's call)
# with the PV matmul in MODE: bf16 (stock), skip (half the PV matmuls, BF16: the PE-work ceiling of a
# 2x PV), dr_fake (one double_row FP8 matmul per key-tile pair on reinterpreted BF16 bytes). Numerics
# of skip/dr_fake are meaningless; this only bounds the speed of an FP8 PV.
import sys, time
import torch
from sglang_neuron.diffusion import neuron_api
neuron_api.initialize()
import nki
import nki.language as nl
sys.path.insert(0, "/bench/attn_fork")
import attention_cte_fork as fork
from sglang_neuron.diffusion.envs import compile_kwargs
from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel

MODE = sys.argv[1]
S = int(sys.argv[2]) if len(sys.argv) > 2 else 37735
H = int(sys.argv[3]) if len(sys.argv) > 3 else 2
D = 128
fork._PV_MODE = MODE
dev = torch.device("neuron:0")


@nki.jit
def kernel(q, k, v):
    return fork.attention_cte(q=q, k=k, v=v, scale=1.0, causal_mask=False, tp_q=True, tp_k=True, tp_out=True,
                              cache_softmax=False, softmax_dtype=nl.float32, mm_out_dtype=nl.float32)


launch = wrap_nki_kernel(kernel, supported_lnc=(2,))
torch.manual_seed(0)
q = (torch.randn(H, S, D) / D**0.5).bfloat16().to(dev)
k = torch.randn(H, S, D).bfloat16().to(dev)
v = torch.randn(H, S, D).bfloat16().to(dev)
f = torch.compile(lambda: launch(q, k, v), fullgraph=True, **compile_kwargs())
t0 = time.perf_counter()
out = f()
torch.neuron.synchronize()
print(f"first call (trace+compile) {time.perf_counter() - t0:.0f} s", flush=True)
ts = []
for _ in range(3):
    t = time.perf_counter()
    for _ in range(10):
        out = f()
    torch.neuron.synchronize()
    ts.append((time.perf_counter() - t) / 10)
ref = None
if MODE == "bf16":
    qf, kf, vf = (x[:2].float().cpu() for x in (q, k, v))
    ref = torch.softmax(qf[:, :2048] @ kf.transpose(1, 2), -1) @ vf
    err = (out[:2, :, :2048].float().cpu().transpose(1, 2) - ref).norm() / ref.norm()
    print(f"rel L2 vs torch (2 heads x 2048 rows) {err:.3e}")
print(f"RESULT mode={MODE} S={S} H={H}: {1e3 * min(ts):.2f} ms/call (runs {[round(1e3 * x, 2) for x in ts]}), "
      f"{1e3 * min(ts) / H:.2f} ms/head", flush=True)
