# audio_corr.py OUT.mp4 REF.mp4 SECONDS: RMS-envelope correlation (50 ms windows) of the two soundtracks
import sys, av, numpy as np
def audio(path, seconds):
    c = av.open(path); s = c.streams.audio[0]; sr = s.codec_context.sample_rate
    a = np.concatenate([f.to_ndarray() for f in c.decode(s)], axis=-1).astype(np.float64)
    a = a.mean(0) if a.ndim == 2 else a
    return a[: int(seconds * sr)], sr
out, sr1 = audio(sys.argv[1], float(sys.argv[3])); ref, sr2 = audio(sys.argv[2], float(sys.argv[3]))
def env(a, sr):
    w = int(0.05 * sr); n = len(a) // w
    return np.sqrt((a[: n * w].reshape(n, w) ** 2).mean(1))
e1, e2 = env(out, sr1), env(ref, sr2); n = min(len(e1), len(e2))
print(f"envelope corr {np.corrcoef(e1[:n], e2[:n])[0, 1]:.3f} over {n} windows; sr {sr1}/{sr2}")
