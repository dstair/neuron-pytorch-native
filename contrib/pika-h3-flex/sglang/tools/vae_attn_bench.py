# vae_attn_bench.py [HEADS] [SEQ] [D]: the VAE decoder ViT's attention call (default 32 heads x 1797
# tokens x d 64: one 256-px tile of a 5 s request, 36 calls a tile) on one core, cold per-call time
# (median of 20) for: the plugin's VAE kernel (tp_out False); the same with a d-major output (tp_out
# True); and attention_fp8pv's FP8 PV (tp_out True, V per-(head, channel) scaled), with its rel. L2.
import sys, time
import torch
from sglang_neuron.diffusion import neuron_api

neuron_api.initialize()
import nki
import nki.language as nl
from nkilib.core.attention.attention_cte import attention_cte
from sglang_neuron.diffusion.attention import attention_fp8pv
from sglang_neuron.diffusion.distributed.autoencoders.vae_executor import vae_nki_attn
from sglang_neuron.diffusion.envs import compile_kwargs
from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel

H = int(sys.argv[1]) if len(sys.argv) > 1 else 32
S = int(sys.argv[2]) if len(sys.argv) > 2 else 1797
D = int(sys.argv[3]) if len(sys.argv) > 3 else 64


@nki.jit
def k_tp(q, k, v):
    return attention_cte(q=q, k=k, v=v, scale=1.0, causal_mask=False, tp_q=True, tp_k=True, tp_out=True,
                         cache_softmax=False, softmax_dtype=nl.float32, mm_out_dtype=nl.float32)


@nki.jit
def k_pv8(q, k, v):
    return attention_fp8pv.attention_cte(q=q, k=k, v=v, scale=1.0, causal_mask=False, tp_q=True, tp_k=True,
                                         tp_out=True, cache_softmax=False, softmax_dtype=nl.float32,
                                         mm_out_dtype=nl.float32, pv_fp8=True)


L_TP, L_PV8 = wrap_nki_kernel(k_tp, supported_lnc=(2,)), wrap_nki_kernel(k_pv8, supported_lnc=(2,))
dev = torch.device("neuron:0")
torch.manual_seed(0)
q = (torch.randn(H, S, D) * D**-0.5).bfloat16().to(dev)
k = torch.randn(H, S, D).bfloat16().to(dev)
v = torch.randn(H, S, D).bfloat16().to(dev)


def pv8(q, k, v):
    scale = v.abs().amax(dim=1, keepdim=True).float().clamp_min(1e-30) / 240.0  # [H, 1, D]
    v8 = (v.float() / scale).clamp(-240, 240).to(v.dtype)
    return L_PV8(q, k, v8) * scale.transpose(1, 2)  # [H, D, S]


def timed(fn):
    f = torch.compile(fn, fullgraph=True, dynamic=False, **compile_kwargs())
    out = f()
    torch.neuron.synchronize()
    ts = []
    for _ in range(20):
        t0 = time.perf_counter(); f(); torch.neuron.synchronize(); ts.append(time.perf_counter() - t0)
    return out.cpu().float(), sorted(ts)[10] * 1e3


o_stock, t_stock = timed(lambda: vae_nki_attn(q, k, v))  # [H, S, D]
o_tp, t_tp = timed(lambda: L_TP(q, k, v))  # [H, D, S]
o_pv8, t_pv8 = timed(lambda: pv8(q, k, v))
import torch.nn.functional as F
o_sdpa, t_sdpa = timed(lambda: F.scaled_dot_product_attention(q[None], k[None], v[None], scale=1.0)[0].transpose(1, 2))
ref = o_stock.transpose(1, 2)
rel = lambda a: ((a - ref).norm() / ref.norm()).item()
flops = 4 * H * S * S * D
for name, t, o in (("stock (tp_out False)", t_stock, ref), ("tp_out True", t_tp, o_tp), ("fp8 PV", t_pv8, o_pv8),
                   ("compiler SDPA", t_sdpa, o_sdpa)):
    print(f"{name:22s} {t:7.3f} ms ({flops / t / 1e9:6.1f} TF/s), x36 a tile {36 * t:6.1f} ms; rel vs stock {rel(o):.3e}",
          flush=True)
