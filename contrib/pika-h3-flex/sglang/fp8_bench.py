# SPDX-License-Identifier: Apache-2.0
"""Single-core FP8 W8A8 (+ ConvRot) kernel check and benchmark at the Pika/MiniMax-H3 DiT FFN's
per-rank shapes (TP8: hidden 5376, inner 1792), on real block weights.

Correctness: the kernel vs its host reference (``reference_linear``: the same rotation and
quantization in float32), relative L2 over sampled rows. Approximation: each path vs the float32
product. Speed: fenced medians (each call's output probe read on the host) of the BF16 matmul,
the nkilib fused BF16 FFN, FP8 projections and the composed FP8 FFN.

  docker run --device /dev/neuron0 -e NEURON_RT_VISIBLE_CORES=0 ... python3 fp8_bench.py --rows 4736
"""

import argparse
import json
import os
import statistics
import time

import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4736)  # a 5 s request's CP slice, TP-gathered
    ap.add_argument("--block", type=int, default=25)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--weights", default="/models/MiniMax-H3/transformer")
    ap.add_argument("--out", default="/bench/out/fp8_bench.json")
    ap.add_argument("--qkv", action="store_true", help="also the fused QKV projection")
    args = ap.parse_args()
    os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:62377")

    from safetensors import safe_open

    from sglang_neuron.diffusion import neuron_api
    from sglang_neuron.diffusion.quantization import fp8_linear as q
    from sglang_neuron.diffusion.vn.functional.mlp import mlp as nf_mlp

    neuron_api.initialize()
    device = torch.device("neuron:0")
    torch.manual_seed(0)

    # Rank 0's TP8 shard of a real block's FFN: up = value rows [0, 1792), gate = [14336, +1792).
    index = json.load(open(f"{args.weights}/diffusion_pytorch_model.safetensors.index.json"))["weight_map"]
    prefix = f"transformer_blocks.{args.block}.ff"

    def tensor(key):
        with safe_open(f"{args.weights}/{index[key]}", "pt") as f:
            return f.get_tensor(key)

    w0 = tensor(f"{prefix}.net.0.proj.weight")  # [2 * 14336, 5376]
    w2 = tensor(f"{prefix}.net.2.weight")  # [5376, 14336]
    inner = 14336 // 8
    up = w0[:inner].T.contiguous().bfloat16()
    gate = w0[14336 : 14336 + inner].T.contiguous().bfloat16()
    down = w2[:, :inner].T.contiguous().bfloat16()

    # DiT-like activations: unit-ish rows with a few heavy channels (the AdaLN-modulated input).
    x = torch.randn(args.rows, 5376)
    heavy = torch.randperm(5376)[:64]
    x[:, heavy] *= 20.0
    x = x.bfloat16()

    results = {"rows": args.rows, "block": args.block}
    sample = torch.linspace(0, args.rows - 1, 64).round().long()

    def timed(fn):
        fn().reshape(-1)[:1].cpu()  # compile + warm
        samples = []
        for _ in range(args.iterations):
            t = time.perf_counter()
            out = fn()
            out.reshape(-1)[:1].cpu()
            samples.append((time.perf_counter() - t) * 1e3)
        return out, statistics.median(samples)

    def rel(a, b):
        a, b = a.double(), b.double()
        return float((a - b).norm() / b.norm())

    xd = x.to(device)
    exact_upgate = x.float() @ torch.cat([up, gate], 1).float()
    # Projections.
    projections = [("upgate", torch.cat([up, gate], 1), x, xd), ("down", down, None, None)]
    if args.qkv:
        to_q = tensor(f"transformer_blocks.{args.block}.attn.to_q.weight")[:896]
        to_k = tensor(f"transformer_blocks.{args.block}.attn.to_k.weight")[:896]
        to_v = tensor(f"transformer_blocks.{args.block}.attn.to_v.weight")[:896]
        projections.append(("qkv", torch.cat([to_q, to_k, to_v]).T.contiguous().bfloat16(), x, xd))
    for name, weight, inp, inp_dev in projections:
        if name == "down":
            hidden = (F.silu(exact_upgate[:, inner:]) * exact_upgate[:, :inner]).bfloat16()
            inp, inp_dev = hidden, hidden.to(device)
        exact = inp.float() @ weight.float()
        wd = weight.to(device)
        bf16_out, bf16_ms = timed(lambda: inp_dev @ wd)
        entry = {"bf16_ms": bf16_ms, "bf16_vs_fp32": rel(bf16_out.cpu()[sample], exact[sample])}
        for rotate, sequential, reuse in ((False, True, False), (False, False, True), (True, True, False), (True, True, True)):
            packed, scales = q.pack_weight(weight, rotate=rotate)
            hd = q.hadamard_tile().to(device) if rotate else None
            pd, sd = packed.to(device), scales.to(device)
            out, ms = timed(lambda: q.fp8_linear(inp_dev, pd, sd, hd, weight.shape[1], sequential_rows=sequential, reuse_stationary=reuse))
            out = out.cpu()
            ref = q.reference_linear(inp[sample], packed, scales, weight.shape[1], rotate)
            tag = ("rot" if rotate else "plain") + ("" if sequential else "_affine") + ("_reuse" if reuse else "")
            entry[f"fp8_{tag}_ms"] = ms
            entry[f"fp8_{tag}_vs_reference"] = rel(out[sample], ref)
            entry[f"fp8_{tag}_vs_fp32"] = rel(out[sample], exact[sample])
            entry[f"fp8_{tag}_finite"] = bool(torch.isfinite(out).all())
        results[name] = entry
        print(name, json.dumps(entry), flush=True)

    # Whole FFN: the fused BF16 nkilib kernel vs the composed FP8 path.
    exact_ffn = (F.silu(exact_upgate[:, inner:]) * exact_upgate[:, :inner]) @ down.float()
    gd, ud, dd = gate.to(device), up.to(device), down.to(device)
    out, ms = timed(lambda: nf_mlp(xd, gd, ud, dd))
    ffn = {"bf16_fused_ms": ms, "bf16_fused_vs_fp32": rel(out.cpu()[sample], exact_ffn[sample])}
    for rotate, sequential, reuse in ((False, True, False), (False, False, True), (True, True, True)):
        pu, su = q.pack_weight(torch.cat([up, gate], 1), rotate=rotate)
        pdn, sdn = q.pack_weight(down, rotate=rotate)
        hd = q.hadamard_tile().to(device) if rotate else None
        pu, su, pdn, sdn = (t.to(device) for t in (pu, su, pdn, sdn))

        def composed():
            both = q.fp8_linear(xd, pu, su, hd, 2 * inner, sequential_rows=sequential, reuse_stationary=reuse)
            return q.fp8_linear(
                F.silu(both[:, inner:]) * both[:, :inner], pdn, sdn, hd, 5376, sequential_rows=sequential, reuse_stationary=reuse
            )

        out, ms = timed(composed)
        tag = ("rot" if rotate else "plain") + ("" if sequential else "_affine") + ("_reuse" if reuse else "")
        ffn[f"fp8_{tag}_ms"] = ms
        ffn[f"fp8_{tag}_vs_fp32"] = rel(out.cpu()[sample], exact_ffn[sample])
    results["ffn"] = ffn
    print("ffn", json.dumps(ffn), flush=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
