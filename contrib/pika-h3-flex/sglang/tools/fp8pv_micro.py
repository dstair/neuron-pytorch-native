# fp8pv_micro.py: the primitives an FP8 PV inside attention_cte rests on, checked on one core against
# a host reference, for one [128 queries x 512 keys] exp tile and a [512 keys x 128 d] V. double_row
# needs its pair dimension at a stride that is a multiple of 16, so the pair is two 128-key blocks
# (a 2-byte P transpose would interleave the pair at stride 1, which BIR verification rejects):
#   1. the stock exp (BF16 P, fp32 row sum) and the stock BF16 dma_transpose;
#   2. one contiguous BF16 -> E4M3 tensor_copy of the transposed P on GpSimd;
#   3. double_row matmuls: stationary V8 [p, j, d] = V[256 t + 128 j + p, d], moving P^T [p, j, q]
#      at j stride 128.
import torch
from sglang_neuron.diffusion import neuron_api

neuron_api.initialize()
import nki
import nki.isa as nisa
import nki.language as nl
from sglang_neuron.diffusion.envs import compile_kwargs
from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel

Q, KEYS, D = 128, 512, 128


@nki.jit
def micro(s, negmax, v8):
    out = nl.ndarray((D, Q), dtype=nl.float32, buffer=nl.shared_hbm)
    rs = nl.ndarray((Q, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    ptp = nl.ndarray((128, KEYS), dtype=nl.int8, buffer=nl.shared_hbm)
    s_sb = nl.ndarray((Q, KEYS), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=s_sb, src=s)
    nm = nl.ndarray((Q, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nm, src=negmax)
    # 1. the stock exp: BF16 P, fp32 row sum
    e = nl.ndarray((Q, KEYS), dtype=nl.bfloat16, buffer=nl.sbuf)
    rsum = nl.ndarray((Q, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(e, op=nl.exp, data=s_sb, bias=nm, reduce_op=nl.add,
                    reduce_cmd=nisa.reduce_cmd.reset_reduce, reduce_res=rsum)
    # 2. the stock BF16 transpose: tp[k, b * 128 + q] = P[q, 128 b + k]
    tp = nl.ndarray((128, KEYS), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_transpose(
        dst=tp.ap([[KEYS, 128], [1, 1], [128, KEYS // 128], [1, Q]]),
        src=e.ap([[KEYS, Q], [1, 1], [128, KEYS // 128], [1, 128]]),
    )
    # 3. one contiguous BF16 -> E4M3 copy on GpSimd: tp8[k, (2t + j) * 128 + q]
    tp8 = nl.ndarray((128, KEYS), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tp8, src=tp, engine=nisa.gpsimd_engine)
    nisa.dma_copy(dst=ptp, src=tp8.ap([[KEYS, 128], [1, KEYS]], dtype=nl.int8))
    # 4. V pairs: v_sb[p, t, j * D + d] = V[256 t + 128 j + p, d]
    v_sb = nl.ndarray((128, KEYS // 256, 2 * D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    for t in range(KEYS // 256):
        nisa.dma_copy(dst=v_sb[:, t, :],
                      src=v8.ap(dtype=nl.float8_e4m3, pattern=[[D, 128], [128 * D, 2], [1, D]], offset=t * 256 * D))
    ps = nl.ndarray((D, Q), dtype=nl.float32, buffer=nl.psum)
    row_v = (KEYS // 256) * 2 * D
    for t in range(KEYS // 256):
        nisa.nc_matmul(
            dst=ps,
            stationary=v_sb.ap([[row_v, 128], [D, 2], [1, D]], offset=t * 2 * D),
            moving=tp8.ap([[KEYS, 128], [128, 2], [1, Q]], offset=t * 2 * 128),
            perf_mode=nisa.matmul_perf_mode.double_row,
            accumulate=(t > 0),
        )
    o_sb = nl.ndarray((D, Q), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o_sb, src=ps)
    nisa.dma_copy(dst=out, src=o_sb)
    nisa.dma_copy(dst=rs, src=rsum)
    return out, rs, ptp


launch = wrap_nki_kernel(micro, supported_lnc=(1, 2))
dev = torch.device("neuron:0")
torch.manual_seed(0)
s = (torch.randn(Q, KEYS) * 3).bfloat16()
negmax = -s.float().amax(-1, keepdim=True)
v = torch.randn(KEYS, D)
vs = v.abs().amax(0, keepdim=True) / 240
v8 = (v / vs).clamp(-240, 240).to(torch.float8_e4m3fn)
f = torch.compile(lambda a, b, c: launch(a, b, c), fullgraph=True, **compile_kwargs())
out, rs, ptp = (t.cpu() for t in f(s.to(dev), negmax.to(dev), v8.view(torch.int8).to(dev)))

p32 = torch.exp(s.float() + negmax)
p8 = p32.to(torch.float8_e4m3fn).float()
ref = (p8 @ v8.float()).T  # [d, q]
print(f"row sum rel err {((rs - p32.sum(-1, keepdim=True)).norm() / p32.sum(-1).norm()).item():.3e}")
# transposed layout: ptp[k, b * 128 + q] == E4M3(bf16(P))[q, 128 b + k]
p8 = p32.bfloat16().float().to(torch.float8_e4m3fn).float()
ref = (p8 @ v8.float()).T
dec = ptp.view(torch.float8_e4m3fn).float().reshape(128, KEYS // 128, Q)
want = p8.reshape(Q, KEYS // 128, 128).permute(2, 1, 0)
print(f"P^T layout: exact {torch.equal(dec, want)}, codes differing {(dec != want).float().mean().item():.4%}, "
      f"max |diff| {(dec - want).abs().max().item():.3e}")
print(f"PV out vs host (same P8, V8): rel {((out - ref).norm() / ref.norm()).item():.3e}; "
      f"vs fp32 P V: rel {((out * vs.T - (p32 @ v).T).norm() / (p32 @ v).norm()).item():.3e}")
