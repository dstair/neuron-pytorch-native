# attn_wrap_bench.py [S]: the DiT's attention call as the model compiles it (nki_attention, the
# wrapper with its q*scale and copies) vs the bare kernel, on 2-head inputs that are (a) their own
# tensors, (b) head slices of a 14-head [1, 14, S, D] tensor (what block_pre hands over). ms/call.
import sys, time
import torch
from sglang_neuron.diffusion import neuron_api
neuron_api.initialize()
from sglang_neuron.diffusion.attention.cp_attention import _attention_launch, nki_attention
from sglang_neuron.diffusion.envs import compile_kwargs

S = int(sys.argv[1]) if len(sys.argv) > 1 else 37735
D, scale = 128, 128**-0.5
dev = torch.device("neuron:0")
torch.manual_seed(0)
q14, k14, v14 = (torch.randn(1, 14, S, D).bfloat16().to(dev) for _ in range(3))
q2, k2, v2 = (t[:, 0:2].clone() for t in (q14, k14, v14))
CK = compile_kwargs()
wrap = torch.compile(lambda q, k, v: nki_attention(q, k, v, scale), fullgraph=True, dynamic=False, **CK)
bare = torch.compile(lambda q, k, v: _attention_launch(q, k, v), fullgraph=True, dynamic=False, **CK)
q3, k3, v3 = ((q2 * scale).reshape(2, S, D).contiguous(), k2.reshape(2, S, D).contiguous(), v2.reshape(2, S, D).contiguous())


def timed(name, fn, n=10):
    fn()
    torch.neuron.synchronize()
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.neuron.synchronize()
        ts.append((time.perf_counter() - t) / n)
    print(f"RESULT {name}: {1e3 * min(ts):.2f} ms/call {[round(1e3 * x, 2) for x in ts]}", flush=True)


timed("bare kernel, own 2-head tensors", lambda: bare(q3, k3, v3))
timed("wrapper, own 2-head tensors", lambda: wrap(q2, k2, v2))
timed("wrapper, head slices of 14", lambda: wrap(q14[:, 2:4], k14[:, 2:4], v14[:, 2:4]))
def seven():
    for a in range(0, 14, 2):
        wrap(q14[:, a:a + 2], k14[:, a:a + 2], v14[:, a:a + 2])
timed("7 wrapper calls over the 14 heads (/7)", seven, n=2)
