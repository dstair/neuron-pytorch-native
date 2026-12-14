# neff_id.py NEFF...: per NEFF, its input/output tensor sizes (MB) and collective buffers, from
# sg00/def.json, to tell the per-block DiT graphs apart in a torch-neuronx NEFF cache.
import io, json, sys, tarfile
for path in sys.argv[1:]:
    d = open(path, "rb").read()
    try:
        t = tarfile.open(fileobj=io.BytesIO(d[d.find(b"\x1f\x8b"):]), mode="r:gz")
        j = json.load(t.extractfile("sg00/def.json"))
    except Exception as e:
        print(path, "unreadable:", e); continue
    ins, outs, cc = [], [], []
    for name, v in j["var"].items():
        if v.get("type") == "input":
            ins.append(v.get("size", 0) / 1e6)
        elif v.get("type") == "output":
            outs.append(v.get("size", 0) / 1e6)
        if any(c in name for c in ("all_gather", "reduce_scatter", "all_reduce", "all-gather", "reduce-scatter")):
            cc.append(f"{name.split('_sg')[0]}:{v.get('size', 0) / 1e6:.0f}")
    print(f"{path.split('/')[-1][:8]} {len(d)/1e6:6.1f}MB in={len(ins)} big_in={[round(x) for x in sorted(ins)[-4:]]} "
          f"out={[round(x, 1) for x in outs]} cc={cc[:6]} instr={len(j.get('pe_instr', '')) if isinstance(j.get('pe_instr'), list) else ''}")
