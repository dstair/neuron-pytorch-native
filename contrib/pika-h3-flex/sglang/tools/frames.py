# frames.py VIDEO OUTPREFIX [idx...]: dump frames as PNG + print audio stats
import sys, av, numpy as np
from PIL import Image
path, prefix = sys.argv[1], sys.argv[2]
idx = [int(i) for i in sys.argv[3:]] or [0]
c = av.open(path)
frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
for i in idx:
    Image.fromarray(frames[i]).save(f"{prefix}_f{i}.png")
c = av.open(path)
a = [f.to_ndarray() for f in c.decode(audio=0)]
a = np.concatenate(a, axis=-1) if a else np.zeros((1, 0))
print(path, "frames", len(frames), frames[0].shape, "audio", a.shape, "rms", float(np.sqrt((a.astype(np.float64) ** 2).mean())) if a.size else 0)
