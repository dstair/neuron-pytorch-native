# Benchmark SGLang-Neuron MiniMax-H3 (t2va) offline with DiffGenerator.
# Run inside the sglang-neuron container:  python3 /bench/bench_h3.py --model /models/MiniMax-H3 ...
import argparse
import json
import os
import time

import numpy as np
from sglang.multimodal_gen import DiffGenerator

PROMPT = (
    "A golden retriever runs along a beach at sunset, waves crashing, "
    "the dog barks happily as seagulls cry overhead"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/MiniMax-H3")
    ap.add_argument("--runs", default="5:6,5:6,5:50")  # duration:steps,...
    ap.add_argument("--out", default="/bench/out")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default=None, help="comma list, one per run (overrides --seed)")
    ap.add_argument("--task", default="t2va")
    ap.add_argument("--keyframe", default=None, help="fl2va first keyframe (file:// URI)")
    ap.add_argument("--last-keyframe", default=None, help="fl2va last keyframe (file:// URI)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--ref", action="append", default=[],
                    help="ref2va reference TYPE=URI (type image|video|audio), in order; repeatable")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--num-gpus", type=int, default=64, help="ranks (logical cores): 64 on a trn2.48xl, 4 on a 3xl")
    ap.add_argument("--tp-size", type=int, default=8, help="TP degree; CP = num-gpus / tp-size")
    ap.add_argument("--pipeline-config", default=None,
                    help='JSON, e.g. {"transformer_overrides": {"fp8_ffn": true}}')
    ap.add_argument("--x264-preset", default=None, help="SGLang's x264_preset (default: its 'fast')")
    ap.add_argument("--paths-only", action="store_true",
                    help="return_file_paths_only: the client gets the MP4 path, not the frames (as a server)")
    ap.add_argument("--run-opts", default=None,
                    help="comma list, one per run: PRESET or PRESET+paths or default (overrides the two above)")
    ap.add_argument("--time-save", action="store_true",
                    help="time the client side: scheduler round trip, save_outputs (convert + encode + mux)")
    ap.add_argument("--barrier", default=None,
                    help="after --barrier-after runs, wait until this file exists (sync replicas for a throughput window)")
    ap.add_argument("--barrier-after", type=int, default=1)
    args = ap.parse_args()
    timings = {}
    if args.time_save:
        from sglang.multimodal_gen.runtime.entrypoints import diffusion_generator as dg

        def timed(fn, key):
            def wrapper(*a, **k):
                t = time.perf_counter()
                try:
                    return fn(*a, **k)
                finally:
                    timings[key] = timings.get(key, 0.0) + time.perf_counter() - t
            return wrapper

        dg.save_outputs = timed(dg.save_outputs, "save_outputs_s")
        dg.DiffGenerator._send_to_scheduler_and_wait_for_response = timed(
            dg.DiffGenerator._send_to_scheduler_and_wait_for_response, "scheduler_round_trip_s")

    t0 = time.perf_counter()
    extra = {}
    if args.pipeline_config:
        extra["pipeline_config"] = json.loads(args.pipeline_config)
    gen = DiffGenerator.from_pretrained(model_path=args.model, num_gpus=args.num_gpus, tp_size=args.tp_size, **extra)
    print(f"BENCH load {time.perf_counter() - t0:.1f}s", flush=True)
    results = []
    seeds = [int(v) for v in args.seeds.split(",")] if args.seeds else None
    for i, spec in enumerate(args.runs.split(",")):
        dur, steps = spec.split(":")
        seed = seeds[i] if seeds else args.seed
        preset, paths_only = args.x264_preset, args.paths_only
        if args.run_opts:
            opt = args.run_opts.split(",")[i]
            paths_only = opt.endswith("+paths")
            preset = opt.removesuffix("+paths")
            preset = None if preset == "default" else preset
        conditions = []
        if args.task == "fl2va":
            if args.keyframe:
                conditions.append({"type": "image", "uri": args.keyframe, "role": "keyframe", "frame_index": 0})
            if args.last_keyframe:
                conditions.append({"type": "image", "uri": args.last_keyframe, "role": "keyframe", "frame_index": -1})
        if args.task == "ref2va":
            for ref in args.ref:
                kind, uri = ref.split("=", 1)
                conditions.append({"type": kind, "uri": uri, "role": "reference"})
        if args.barrier and i == args.barrier_after:
            print(f"BENCH barrier wait {args.barrier}", flush=True)
            while not os.path.exists(args.barrier):
                time.sleep(0.5)
        t_start = time.time()
        t = time.perf_counter()
        r = gen.generate(
            sampling_params_kwargs=dict(
                prompt=args.prompt,
                seed=seed,
                task=args.task,
                conditions=conditions,
                target={"short_edge": 768, "aspect_ratio": "auto" if args.task == "fl2va" else "16:9",
                        "duration_seconds": float(dur)},
                num_inference_steps=int(steps),
                save_output=True,
                output_path=args.out,
                output_file_name=f"{args.tag}run{i}_{args.task}_{dur}s_{steps}st" + (f"_s{seed}" if seeds else ""),
                return_file_paths_only=paths_only,
                **({"x264_preset": preset} if preset else {}),
            )
        )
        wall = time.perf_counter() - t
        m = getattr(r, "metrics", None)
        rec = dict(run=i, seed=seed, duration=dur, steps=int(steps), wall_s=round(wall, 2),
                   t_start=round(t_start, 2), t_end=round(time.time(), 2),
                   x264_preset=preset, paths_only=paths_only)
        if timings:
            rec["client"] = {k: round(v, 3) for k, v in timings.items()}
            timings.clear()
        if r.frames is not None:
            video = np.stack([np.asarray(f) for f in r.frames])
            audio = np.asarray(r.audio) if r.audio is not None else None
            rec.update(video_shape=list(video.shape), audio_shape=None if audio is None else list(audio.shape),
                       video_mean=float(video.mean()), video_std=float(video.std()))
        try:
            rec["metrics"] = m if isinstance(m, dict) else (m.to_dict() if hasattr(m, "to_dict") else str(m))
        except Exception as e:  # noqa: BLE001
            rec["metrics"] = repr(e)
        print("BENCH " + json.dumps(rec, default=str), flush=True)
        results.append(rec)
    with open(f"{args.out}/{args.tag}bench_{int(time.time())}.json", "w") as f:
        json.dump(results, f, indent=1, default=str)
    gen.shutdown()


if __name__ == "__main__":
    main()
