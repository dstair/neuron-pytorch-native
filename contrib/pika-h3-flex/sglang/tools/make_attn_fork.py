# make_attn_fork.py SRC DST: copy the image's nkilib attention_cte.py into a standalone module for
# attn_ceiling.py, with a _PV_MODE switch in the tp_out PV loop: "skip" issues one BF16 matmul per
# key-tile pair (half the PV PE work), "dr_fake" one double_row FP8 matmul per pair on the BF16
# bytes reinterpreted. Numerics of both are meaningless: they bound the speed of an FP8 PV.
# SRC: /usr/local/lib/python3.14/site-packages/nkilib/core/attention/attention_cte.py (in the image).
import sys

src = open(sys.argv[1]).read().replace("from ..utils.", "from nkilib.core.utils.")
old = """        for tile in mm2_tiles:
            exp_tp_sb_tile = bufs.exp_tp_sb[pv_grp][large_tile_idx][tile.mm2_grp_i]
"""
assert src.count(old) == 1
src = src.replace(old, """        _skip = set()
        if ac.tp_out and _PV_MODE != "bf16":
            _skip = _pv_pairs(mm2_tiles, bufs, pv_grp, large_tile_idx, d_tile, mm2_psum_tile, atp)
        for _ti, tile in enumerate(mm2_tiles):
            if _ti in _skip:
                continue
            exp_tp_sb_tile = bufs.exp_tp_sb[pv_grp][large_tile_idx][tile.mm2_grp_i]
""")
helper = open(__file__.replace("make_attn_fork.py", "attn_fork_helper.py.txt")).read()
anchor = "def _pv_large_tile_impl("
src = src.replace(anchor, helper + anchor, 1)
open(sys.argv[2], "w").write(src)
