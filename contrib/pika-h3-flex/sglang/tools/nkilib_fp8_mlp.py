# nkilib_fp8_mlp.py ROWS [WEIGHTS_DIR]: nkilib's fused MLP with QuantizationType.ROW (FP8 weights
# with per-output-channel scales, per-row dynamic activation quantization, double_row matmuls,
# gate/up/act/down in ONE kernel) vs its BF16 mode (the DiT's FFN), at one TP8 rank's FFN shape,
# each compiled as one graph. Prints accuracy vs an fp32 reference and wall times; run with an
# empty TORCH_NEURONX_NEFF_CACHE_DIR to capture the NEFFs with neuron-explorer.
# Weights: E4M3 values clamped to +-240 (legacy E4M3 and OCP E4M3FN share those encodings),
# carried in torch.float8_e4m3fn; scales [128, N] float32 (the row-wise layout nkilib documents).
import sys, time

import torch
import torch.nn.functional as F

rows = int(sys.argv[1])
from sglang_neuron.diffusion import neuron_api

neuron_api.initialize()
from nkilib.core.utils.common_types import ActFnType, ComputationMode, DtypeMode, NormType, QuantizationType

from sglang_neuron.diffusion.vn.functional.mlp import wrapped_mlp
from sglang_neuron.diffusion.vn.utils.hardware_config import get_logical_nc_config

dev = torch.device("neuron:0")
torch.manual_seed(0)
dim, inner = 5376, 14336 // 8
x = torch.randn(rows, dim)
x[:, torch.randperm(dim)[:64]] *= 20.0
x = x.bfloat16()
up, gate = ((torch.randn(dim, inner) / 73).bfloat16() for _ in range(2))
down = (torch.randn(inner, dim) / 42).bfloat16()
exact = (F.silu(x.float() @ gate.float()) * (x.float() @ up.float())) @ down.float()
sample = torch.linspace(0, rows - 1, 64).round().long()


def quantize_columns(w):
    """[K, N] -> (E4M3 values in float8_e4m3fn, [128, N] float32 scales), absmax per column / 240."""
    scale = (w.float().abs().amax(0, keepdim=True) / 240.0).clamp_min(1e-12)
    q = (w.float() / scale).clamp(-240, 240).to(torch.float8_e4m3fn)
    return q, scale.expand(128, -1).contiguous()


def call(hidden, g, u, d, quant, gs=None, us=None, ds=None):
    result = wrapped_mlp()[get_logical_nc_config()](
        hidden_tensor=hidden.unsqueeze(0), gate_proj_weights_tensor=g, up_proj_weights_tensor=u,
        down_proj_weights_tensor=d, normalization_weights_tensor=None, gate_proj_bias_tensor=None,
        up_proj_bias_tensor=None, down_proj_bias_tensor=None, normalization_bias_tensor=None,
        fused_add_tensor=None, store_fused_add_result=False, activation_fn=ActFnType.SiLU,
        normalization_type=NormType.NO_NORM, quantization_type=quant, gate_w_scale=gs, up_w_scale=us,
        down_w_scale=ds, gate_up_in_scale=None, down_in_scale=None, quant_clipping_bound=0.0,
        output_dtype=None, store_output_in_sbuf=False, eps=1e-6, skip_gate_proj=False,
        use_tkg_gate_up_proj_column_tiling=True, use_tkg_down_proj_column_tiling=True,
        use_tkg_down_proj_optimized_layout=False, gate_clamp_upper_limit=None, gate_clamp_lower_limit=None,
        up_clamp_upper_limit=None, up_clamp_lower_limit=None, mode=ComputationMode.AUTO, force_cte_mode=False,
        dtype_mode=DtypeMode.AUTO,
    )
    if isinstance(result, (tuple, list)):
        result = result[0]
    return result.squeeze(0)


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


xd = x.to(dev)
modes = sys.argv[2].split(",") if len(sys.argv) > 2 else ["bf16", "row"]
for mode in modes:
    if mode == "bf16":
        args = (gate.to(dev), up.to(dev), down.to(dev))
        fn = lambda h: call(h, *args, QuantizationType.NONE)
    else:
        (gq, gs), (uq, us), (dq, ds) = (quantize_columns(w) for w in (gate, up, down))
        args = tuple(t.to(dev) for t in (gq, uq, dq, gs, us, ds))
        fn = lambda h: call(h, args[0], args[1], args[2], QuantizationType.ROW, args[3], args[4], args[5])
    f = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
    try:
        out = f(xd).cpu()
    except Exception as error:  # compile/runtime limits on trn2: report and go on
        import traceback

        chain, e = [], error
        while e is not None:
            chain.append(f"{type(e).__name__}: {str(e)[-1500:]}")
            e = e.__cause__ or e.__context__
        print(f"MODE {mode} rows={rows} FAILED: " + " <- ".join(reversed(chain[-3:])), flush=True)
        traceback.print_exc()
        continue
    times = []
    for _ in range(6):
        t = time.perf_counter()
        f(xd).reshape(-1)[:1].cpu()
        times.append((time.perf_counter() - t) * 1e3)
    print(f"MODE {mode} rows={rows} finite={bool(torch.isfinite(out).all())} vs_fp32={rel(out[sample], exact[sample]):.4f} "
          f"wall_ms={sorted(times)[len(times) // 2]:.2f} all={[round(t, 2) for t in times]}", flush=True)
