# vae_tile_prof.py [SECONDS]: one MiniMax-H3 VAE decode tile (post_quant_conv + the 3D conv /
# 36-layer ViT decoder), at the shape the distributed decode of a SECONDS-long 768x1344 request
# uses, compiled alone on one core with the production compiler flags (run with an empty
# TORCH_NEURONX_NEFF_CACHE_DIR so the tile's NEFF can be captured with neuron-explorer).
import sys, time

import torch

seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
from sglang_neuron.diffusion import compile_backend, neuron_api

neuron_api.initialize()
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import video_latent_num_frames

from sglang_neuron.diffusion.distributed.autoencoders.autoencoder_kl_minimax_h3 import (
    DistributedAutoencoderKLMiniMaxH3,
)
from sglang_neuron.diffusion.models.minimax_h3.neuron_minimax_h3 import (
    VAE_COMPILER_ARGS,
    VAE_FRAMES_PER_CHUNK,
    VAE_LATENTS_PER_CHUNK,
    VAE_SPATIAL_COMPRESSION,
)

import os

import torch.distributed as dist

# The checkpoint loader reads through a process group: a one-rank gloo world.
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29533")
dist.init_process_group("gloo", rank=0, world_size=1)
model = "/models/MiniMax-H3"
dev = torch.device("neuron:0")
vae = DistributedAutoencoderKLMiniMaxH3.from_config(
    DistributedAutoencoderKLMiniMaxH3.load_config(model, subfolder="vae")
).to(torch.bfloat16)
vae.load_weights(f"{model}/vae")
frames = int(round(seconds * 24)) + 4
frames = frames - (frames - 1) % 4  # 4k + 1: 124 -> 121? use the pipeline's 124 at 5 s
num_frames = {5.0: 124, 10.0: 243, 15.0: 362}.get(seconds, frames)
t_lat = video_latent_num_frames(num_frames, VAE_FRAMES_PER_CHUNK, VAE_LATENTS_PER_CHUNK)
z = torch.zeros(1, vae.config.latent_channels, t_lat, 768 // VAE_SPATIAL_COMPRESSION, 1344 // VAE_SPATIAL_COMPRESSION)
tasks, grid = vae.tile_split(z)
print(f"VAE {num_frames} frames -> latent {tuple(z.shape)}; grid (chunks, rows, columns) {grid.grid_shape} = {len(tasks)} tiles", flush=True)
zz, fr, hi, wi = tasks[0].tensor
tile = torch.randn(1, zz.shape[1], len(fr), len(hi), len(wi)).bfloat16()
print(f"VAE tile latent {tuple(tile.shape)}", flush=True)
vae = vae.to(dev)
vae.compile(backend=compile_backend.register(), options={"model_name": "minimax_h3_vae", "compiler_args": VAE_COMPILER_ARGS},
            fullgraph=True, dynamic=False)
td = tile.to(dev)
for i in range(4):
    t = time.perf_counter()
    out = vae._compiled_decoder(td)
    out.reshape(-1)[:1].cpu()
    print(f"VAE tile decode {i}: {(time.perf_counter() - t) * 1e3:.1f} ms -> {tuple(out.shape)}", flush=True)
