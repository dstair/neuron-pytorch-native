# psnr.py VIDEO KEYFRAME_PNG FRAME_INDEX ...: PSNR of video frames vs a keyframe (resized to the frame)
import sys, av, numpy as np
from PIL import Image
video, pairs = sys.argv[1], sys.argv[2:]
frames = [f.to_ndarray(format="rgb24") for f in av.open(video).decode(video=0)]
for key, idx in zip(pairs[::2], pairs[1::2]):
    f = frames[int(idx)].astype(np.float64)
    k = np.asarray(Image.open(key).convert("RGB").resize((f.shape[1], f.shape[0]), Image.LANCZOS)).astype(np.float64)
    mse = ((f - k) ** 2).mean()
    print(f"{video.split('/')[-1]} frame {idx} vs {key.split('/')[-1]}: PSNR {10 * np.log10(255**2 / mse):.2f} dB")
