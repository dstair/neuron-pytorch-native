# sustained_rate.py KIND SECONDS [ROWS]: one kernel in a loop on this process's NeuronCore for SECONDS,
# printing the TF/s of every 10 s window, so a chip-wide run (one process per core) shows the rate the
# chip sustains under its power limit, not the cold rate. Run one process per core at the same time
# (tools/sustained_chip.sh). KIND:
#   bf16_gemm  8192^3 torch.matmul (the compiler's best BF16 case)
#   fp8_gemm   fp8_linear_v2, ROWS x 5376 x 7168 (W8A8 E4M3, double_row)
#   fp8_block  the DiT block's four linears at a TP4 rank's shapes (qkv, o_proj, up_gate SwiGLU, down)
#   attn       the attention kernel, 2 heads of ROWS x 128 (the 3xl's per-call shape)
#   attn_fork:MODE  the same through make_attn_fork.py's fork (/bench/attn_fork) with its PV in MODE
#              (bf16 stock, skip = half the PV matmuls, dr_fake = FP8 double_row PV): the sustained
#              (power-capped) bound of an FP8 PV; its numerics are meaningless, FLOPs counted as bf16's
#   attn_gen:pv8|bf16  tools/make_attn_fp8pv.py output at /bench/attn_gen (QK_FP8_FAKE env for the QK ceiling)
#   attn_fp8   nki_attention, unscaled q and scale 128**-0.5 (the FP8 QK path; env PIKA_ATTN_FP8QK / FP8PV)
#   attn_fp8pv nki_attention with PIKA_ATTN_FP8PV=1 (FP8 PV, its V scaling included); FLOPs as bf16's
# fp8_gemm / fp8_block read PIKA_FP8_M_TILES / PIKA_FP8_N_TILE / PIKA_FP8_SUPER_TILES (fp8_linear_v2).
# Weights random (speed only). Prints "RATE <kind> t=<s> <TF/s>" per window and "SUMMARY".
import sys, time
import torch
import torch.nn.functional as F
from sglang_neuron.diffusion import neuron_api
neuron_api.initialize()
from sglang_neuron.diffusion.envs import compile_kwargs

KIND, SECONDS = sys.argv[1], float(sys.argv[2])
M = int(sys.argv[3]) if len(sys.argv) > 3 else 37735
dev = torch.device("neuron:0")
CK = compile_kwargs()
torch.manual_seed(0)


def compiled(fn):
    return torch.compile(fn, fullgraph=True, dynamic=False, **CK)


calls = []  # (callable, flops)
if KIND == "bf16_gemm":
    n = 8192
    a, b = torch.randn(n, n).bfloat16().to(dev), torch.randn(n, n).bfloat16().to(dev)
    calls.append((compiled(lambda: a @ b), 2 * n**3))
elif KIND in ("fp8_gemm", "fp8_block"):
    from sglang_neuron.diffusion.quantization import fp8_linear as q
    q.fp8_linear_v2_launcher()
    shapes = {"gemm": (5376, 7168, False)} if KIND == "fp8_gemm" else {
        "qkv": (5376, 5376, False), "o_proj": (1792, 5376, False), "up_gate": (5376, 3584, True), "down": (3584, 5376, False)}
    for name, (K, N, swiglu) in shapes.items():
        x = torch.randn(M, K).bfloat16().to(dev)
        if swiglu:
            up, gate = torch.randn(K, N) / K**0.5, torch.randn(K, N) / K**0.5
            packed, scales = q.pack_swiglu_weight(up, gate)
            flops = 2 * M * K * 2 * N
        else:
            packed, scales = q.pack_weight(torch.randn(K, N) / K**0.5)
            flops = 2 * M * K * N
        packed, scales = packed.to(dev), scales.to(dev)
        fn = compiled(lambda x=x, p=packed, s=scales, N=N, sw=swiglu: q.fp8_linear_v2(x, p, s, None, 0 if sw else N, sw))
        calls.append((fn, flops))
elif KIND == "attn":
    from sglang_neuron.diffusion.attention.cp_attention import _attention_launch
    D, H = 128, 2
    qs, ks, vs = ((torch.randn(H, M, D) * (D**-0.5 if i == 0 else 1)).bfloat16().to(dev) for i in range(3))
    calls.append((compiled(lambda: _attention_launch(qs, ks, vs)), 4 * H * M * M * D))
elif KIND.startswith("attn_fork:"):
    import nki
    import nki.language as nl
    sys.path.insert(0, "/bench/attn_fork")
    import attention_cte_fork as fork
    from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel
    fork._PV_MODE = KIND.split(":", 1)[1]

    @nki.jit
    def _fork_kernel(q, k, v):
        return fork.attention_cte(q=q, k=k, v=v, scale=1.0, causal_mask=False, tp_q=True, tp_k=True, tp_out=True,
                                  cache_softmax=False, softmax_dtype=nl.float32, mm_out_dtype=nl.float32)

    launch = wrap_nki_kernel(_fork_kernel, supported_lnc=(2,))
    D, H = 128, 2
    qs, ks, vs = ((torch.randn(H, M, D) * (D**-0.5 if i == 0 else 1)).bfloat16().to(dev) for i in range(3))
    calls.append((compiled(lambda: launch(qs, ks, vs)), 4 * H * M * M * D))
elif KIND.startswith("attn_gen:"):  # /bench/attn_gen/attention_cte_gen.py (make_attn_fp8pv.py), pv8 | bf16
    import nki
    import nki.language as nl
    sys.path.insert(0, "/bench/attn_gen")
    import attention_cte_gen as gen
    from sglang_neuron.diffusion.neuron_api import wrap_nki_kernel
    _pv8 = KIND.split(":", 1)[1] == "pv8"

    @nki.jit
    def _gen_kernel(q, k, v):
        return gen.attention_cte(q=q, k=k, v=v, scale=1.0, causal_mask=False, tp_q=True, tp_k=True, tp_out=True,
                                 cache_softmax=False, softmax_dtype=nl.float32, mm_out_dtype=nl.float32, pv_fp8=_pv8)

    launch = wrap_nki_kernel(_gen_kernel, supported_lnc=(2,))
    D, H = 128, 2
    qs, ks, vs = ((torch.randn(H, M, D) * (D**-0.5 if i == 0 else 1)).bfloat16().to(dev) for i in range(3))
    calls.append((compiled(lambda: launch(qs, ks, vs)), 4 * H * M * M * D))
elif KIND == "attn_fp8pv":
    from sglang_neuron.diffusion.attention import cp_attention
    assert cp_attention._ATTN_FP8PV, "run with PIKA_ATTN_FP8PV=1"
    D, H = 128, 2
    qs, ks, vs = ((torch.randn(1, H, M, D) * (D**-0.5 if i == 0 else 1)).bfloat16().to(dev) for i in range(3))
    calls.append((compiled(lambda: cp_attention.nki_attention(qs, ks, vs, 1.0)), 4 * H * M * M * D))
elif KIND == "attn_fp8":  # nki_attention with unscaled q and scale D**-0.5 (PIKA_ATTN_FP8QK / FP8PV as set)
    from sglang_neuron.diffusion.attention import cp_attention
    D, H = 128, 2
    qs, ks, vs = (torch.randn(1, H, M, D).bfloat16().to(dev) for i in range(3))
    calls.append((compiled(lambda: cp_attention.nki_attention(qs, ks, vs, D**-0.5)), 4 * H * M * M * D))
else:
    raise SystemExit(f"unknown KIND {KIND}")

for fn, _ in calls:  # compile + first load
    fn()
torch.neuron.synchronize()
per_iter = sum(f for _, f in calls)
t0 = time.perf_counter()
win_t, win_flops, rates = t0, 0, []
while True:
    for _ in range(4):
        for fn, _ in calls:
            fn()
    torch.neuron.synchronize()
    win_flops += 4 * per_iter
    now = time.perf_counter()
    if now - win_t >= 10:
        rate = win_flops / (now - win_t) / 1e12
        rates.append(rate)
        print(f"RATE {KIND} t={now - t0:.0f} {rate:.1f}", flush=True)
        win_t, win_flops = now, 0
    if now - t0 >= SECONDS:
        break
if not rates:
    raise SystemExit(print(f"SUMMARY {KIND} compiled and ran (no full window)", flush=True))
first, last = rates[:3], rates[-6:]
print(f"SUMMARY {KIND} per-core TF/s: first 30 s {sum(first) / len(first):.1f}, last 60 s {sum(last) / len(last):.1f}, "
      f"windows {len(rates)}", flush=True)
