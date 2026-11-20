# Check pika_h3_flex_ref2va.sinc_resample against torchaudio.transforms.Resample (bit-exact).
# torchaudio has no build for the image's torch 2.14, so run it in a throwaway CPU venv:
#   python3 -m venv /tmp/ta && /tmp/ta/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
#   /tmp/ta/bin/python check_sinc_resample.py /data/sglang-neuron/sglang_neuron/diffusion/models/minimax_h3/pika_h3_flex_ref2va.py
import math, torch, torchaudio, torch.nn.functional as F, sys
src = open(sys.argv[1]).read()
start = src.index("def sinc_resample"); end = src.index("def normalize_soundtrack")
ns = {"math": math, "torch": torch, "F": F}; exec(src[start:end], ns)
x = torch.randn(2, 44100 * 3, generator=torch.Generator().manual_seed(0))
for orig in (44100, 48000, 22050, 16000, 32000):
    want = torchaudio.transforms.Resample(orig, 32000)(x)
    got = ns["sinc_resample"](x, orig, 32000)
    print(orig, tuple(got.shape), tuple(want.shape), "max abs diff", float((got - want).abs().max()))
