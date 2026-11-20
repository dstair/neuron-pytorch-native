# video_compare.py A.mp4 B.mp4: per-frame PSNR and SSIM (luma, 11x11 Gaussian) of A vs B, and
# audio: log-mel-ish spectral distance and 50 ms envelope correlation. Prints one JSON line.
import json
import sys

import av
import numpy as np
import torch
import torch.nn.functional as F


def frames(path):
    return np.stack([f.to_ndarray(format="rgb24") for f in av.open(path).decode(video=0)])


def audio(path):
    c = av.open(path)
    s = c.streams.audio[0]
    a = np.concatenate([f.to_ndarray() for f in c.decode(s)], axis=-1).astype(np.float64)
    return (a.mean(0) if a.ndim == 2 else a), s.codec_context.sample_rate


def luma(x):
    x = torch.from_numpy(x).double()
    return (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[:, None]


def ssim(a, b):
    g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5**2)).double()
    g = (g / g.sum())[:, None] @ (g / g.sum())[None]
    w = g[None, None]
    mu_a, mu_b = F.conv2d(a, w), F.conv2d(b, w)
    va = F.conv2d(a * a, w) - mu_a**2
    vb = F.conv2d(b * b, w) - mu_b**2
    cov = F.conv2d(a * b, w) - mu_a * mu_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2))
    return m.mean(dim=(1, 2, 3))


def main():
    fa, fb = frames(sys.argv[1]), frames(sys.argv[2])
    n = min(len(fa), len(fb))
    fa, fb = fa[:n], fb[:n]
    mse = ((fa.astype(np.float64) - fb.astype(np.float64)) ** 2).reshape(n, -1).mean(1)
    psnr = 10 * np.log10(255**2 / np.maximum(mse, 1e-12))
    s = []
    for i in range(0, n, 8):
        s.append(ssim(luma(fa[i : i + 8]), luma(fb[i : i + 8])))
    s = torch.cat(s).numpy()
    aa, sra = audio(sys.argv[1])
    ab, _ = audio(sys.argv[2])
    m = min(len(aa), len(ab))
    aa, ab = aa[:m], ab[:m]
    win = int(0.05 * sra)
    k = m // win
    ea = np.sqrt((aa[: k * win].reshape(k, win) ** 2).mean(1))
    eb = np.sqrt((ab[: k * win].reshape(k, win) ** 2).mean(1))
    spec = lambda x: np.log(np.abs(np.fft.rfft(x[: k * win].reshape(k, win) * np.hanning(win), axis=1)) + 1e-6)
    out = {
        "a": sys.argv[1].split("/")[-1],
        "b": sys.argv[2].split("/")[-1],
        "frames": n,
        "psnr_mean": round(float(psnr.mean()), 2),
        "psnr_first": round(float(psnr[0]), 2),
        "psnr_last": round(float(psnr[-1]), 2),
        "ssim_mean": round(float(s.mean()), 4),
        "ssim_min": round(float(s.min()), 4),
        "audio_envelope_corr": round(float(np.corrcoef(ea, eb)[0, 1]), 4),
        "audio_log_spectral_distance": round(float(np.sqrt(((spec(aa) - spec(ab)) ** 2).mean())), 3),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
