# attn_bench.py [S] [HEADS]: the DiT's non-causal attention_cte at one TP4 rank's shape (14 heads x
# 37735 rows x 128), d-major output (tp_out=True, what the plugin runs) vs token-major (tp_out=False,
# what the FP8 out-projection takes), plus the HBM transpose the d-major one needs before an FP8
# out-projection. Device time per call (mean of 5 after a warmup) and max |difference|.
import sys
import time

import torch

from sglang_neuron.diffusion import neuron_api

neuron_api.initialize()
import nki
import nki.language as nl
from nkilib.core.attention.attention_cte import attention_cte

from sglang_neuron.diffusion.envs import compile_kwargs
from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel

CK = compile_kwargs()

S = int(sys.argv[1]) if len(sys.argv) > 1 else 37735
H = int(sys.argv[2]) if len(sys.argv) > 2 else 14
D = 128
dev = torch.device("neuron:0")


def make(tp_out):
    @nki.jit
    def kernel(q, k, v):
        return attention_cte(q=q, k=k, v=v, scale=1.0, causal_mask=False, tp_q=True, tp_k=True,
                             tp_out=tp_out, cache_softmax=False, softmax_dtype=nl.float32,
                             mm_out_dtype=nl.float32)
    return wrap_nki_kernel(kernel, supported_lnc=(2,))


torch.manual_seed(0)
# QK-normed rows: unit RMS, then the 1/sqrt(D) scale folded into q.
q = (torch.randn(H, S, D) / D**0.5).bfloat16().to(dev)
k = torch.randn(H, S, D).bfloat16().to(dev)
v = torch.randn(H, S, D).bfloat16().to(dev)
dmajor, tmajor = make(True), make(False)


def timed(fn, n=5):
    out = fn()
    torch.neuron.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        out = fn()
    torch.neuron.synchronize()
    return out, (time.perf_counter() - t) / n


f_d = torch.compile(lambda: dmajor(q, k, v), fullgraph=True, **CK)
f_dt = torch.compile(lambda: dmajor(q, k, v).transpose(1, 2).contiguous(), fullgraph=True, **CK)
f_t = torch.compile(lambda: tmajor(q, k, v), fullgraph=True, **CK)
od, td = timed(f_d)
odt, tdt = timed(f_dt)
ot, tt = timed(f_t)
print(f"S={S} H={H}: d-major {1e3 * td:.1f} ms | d-major + transpose {1e3 * tdt:.1f} ms | token-major {1e3 * tt:.1f} ms")
diff = (odt.float().cpu() - ot.float().cpu()).abs().max().item()
print(f"max |d-major^T - token-major| = {diff:.3g}  (out shapes {tuple(od.shape)} {tuple(ot.shape)})")
