# make_attn_fp8pv.py SRC DST: nkilib's attention_cte.py (SRC, from the image:
# /usr/local/lib/python3.14/site-packages/nkilib/core/attention/attention_cte.py) as a standalone module
# with a `pv_fp8` option: the PV matmul as FP8 double_row (half the PE passes; the chip's power cap makes
# that +21% sustained attention throughput on trn2, BENCHMARKS.md "Energy floor").
#
# pv_fp8=True (tp_out, non-causal, no prefix caching / sink / SWA / position bias, d_v = 128):
#   - `v` is int8 bytes of E4M3 [bs, seqlen, d_v] (torch-neuronx takes no float8 graph values), the
#     caller's per-channel scale applied to the output by the caller;
#   - V loads as pairs of 128-key tiles, v_sb[t][0][p, j * d + c] = V[section + 256 t + 128 j + p, c],
#     keys past the sequence zeroed;
#   - after each exp tile's stock BF16 dma_transpose, one GpSimd BF16 -> E4M3 copy in the same layout
#     (a 2-byte transpose of E4M3 P would interleave each pair at stride 1, and double_row needs its
#     pair dimension at a stride that is a multiple of 16); partial tiles are zeroed first, so a pair
#     never reads stale bytes past the sequence;
#   - one double_row matmul per V tile pair: stationary V8 [p, j, d], moving P^T [p, j, q] (j stride 128).
# The row sums stay the stock fp32 sums of the BF16 exp.
import sys

src = open(sys.argv[1]).read().replace("from ..utils.", "from nkilib.core.utils.")
# The cast engine, PV_FP8_CAST (read at import; the NKI compile cache ignores module globals, so give
# each value its own cache dir): gpsimd (default), vector, scalar, any (compiler's choice), splitN (the
# first N of each large tile's 4 exp tiles on GpSimd, the rest on Vector), none (no cast: the matmul
# reads stale bytes; a speed floor only).
src = "import os\n_PV_FP8_CAST = os.environ.get('PV_FP8_CAST', 'gpsimd')\n" + src


def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, count, old[:80])
    src = src.replace(old, new)


# --- the option, threaded like allow_vector_exp
rep("    allow_vector_exp: bool = True,\n):", "    allow_vector_exp: bool = True,\n    pv_fp8: bool = False,\n):", 2)
rep("        allow_vector_exp=allow_vector_exp,\n    )", "        allow_vector_exp=allow_vector_exp,\n        pv_fp8=pv_fp8,\n    )", 2)
rep("    allow_vector_exp: bool = True\n", "    allow_vector_exp: bool = True\n    pv_fp8: bool = False  # FP8 double_row PV (make_attn_fp8pv.py)\n")
rep("    exp_tp_sb = None  # Transposed output of Exp (input to MM2)\n",
    "    exp_tp_sb = None  # Transposed output of Exp (input to MM2)\n    exp_tp8 = None  # pv_fp8: exp_tp_sb as E4M3\n")

# --- buffers: V as E4M3 tile pairs; the E4M3 copy of the transposed exp
rep('''        if ac.tp_out:
            p_v, n_v = atp.sb_p, atp.d_tile_size_par_dim_v  # d_v is free dim for MM2
            bufs.v_sb = allocator.alloc_sbuf_tensor(''', '''        if ac.pv_fp8:
            kernel_assert(
                ac.tp_out and not ac.causal_mask and not ac.is_prefix_caching and not ac.use_swa
                and not ac.use_position_bias and sink is None and atp.num_d_tiles_v == 1,
                "pv_fp8 supports tp_out, non-causal attention without prefix caching, sink, SWA or position bias, d_v <= 128",
            )
            bufs.v_sb = allocator.alloc_sbuf_tensor(
                shape=(atp.sb_p, 2 * atp.d_tile_size_par_dim_v),
                dtype=nl.float8_e4m3,
                block_dim=[div_ceil(atp.num_v_tiles_per_section, 2), 1],
                num_free_tiles=[div_ceil(atp.num_v_tiles_per_section, 2), 1],
            )
        elif ac.tp_out:
            p_v, n_v = atp.sb_p, atp.d_tile_size_par_dim_v  # d_v is free dim for MM2
            bufs.v_sb = allocator.alloc_sbuf_tensor(''')
rep('''        num_free_tiles=[2, atp.num_large_tiles_per_section, atp.num_tps_in_mm2_grp],
        align_to=32,  # align for dma transpose
    )
''', '''        num_free_tiles=[2, atp.num_large_tiles_per_section, atp.num_tps_in_mm2_grp],
        align_to=32,  # align for dma transpose
    )
    if ac.pv_fp8:
        bufs.exp_tp8 = allocator.alloc_sbuf_tensor(
            shape=(atp.sb_p, atp.mm2_grp_sz),
            dtype=nl.float8_e4m3,
            block_dim=[atp.num_grps, atp.num_large_tiles_per_section, atp.num_tps_in_mm2_grp],
            num_free_tiles=[2, atp.num_large_tiles_per_section, atp.num_tps_in_mm2_grp],
        )
''')

# --- V load
rep('''            sbuf_addr = _load_v_tile(
                v_active,
                v_prior,
                bufs.v_sb,
                batch_id_kv,
                sp,
                nl.bfloat16,
                atp.num_v_tiles_per_section,
                sbuf_addr,
                load_offset_active=bufs.k_offset_sb_u32,
            )
''', '''            if ac.pv_fp8:
                kernel_assert(bufs.k_offset_sb_u32 is None, "pv_fp8 takes no dynamic KV offset")
                sbuf_addr = _load_v_tile_fp8(v_active, bufs.v_sb, batch_id_kv, sp, sbuf_addr)
            else:
                sbuf_addr = _load_v_tile(
                    v_active,
                    v_prior,
                    bufs.v_sb,
                    batch_id_kv,
                    sp,
                    nl.bfloat16,
                    atp.num_v_tiles_per_section,
                    sbuf_addr,
                    load_offset_active=bufs.k_offset_sb_u32,
                )
''')

# --- exp: the E4M3 copy after each tile's transposes
rep('''                        offset=exp_tile_idx * atp.mm2_grp_sz + num_f_outer * atp.sb_p,
                    ),
                )

    # If there is sink''', '''                        offset=exp_tile_idx * atp.mm2_grp_sz + num_f_outer * atp.sb_p,
                    ),
                )
            if ac.pv_fp8:
                _exp_tp_to_fp8(bufs, grp_i, large_tile_idx, exp_tile_idx, num_f, num_p)

    # If there is sink''')

# --- QK speed bound, QK_FP8_FAKE (read at import, its own cache dir): "dr" = each MM1 matmul as one
# double_row matmul over 64 rows (the contraction d = 128 as 64 x 2; same cycles as BF16, fewer active
# rows), "rowtile" = adjacent K tiles' matmuls side by side on the PE's row halves (half the cycles).
# The BF16 bytes are read as E4M3: numerics are meaningless, speed only.
src = src.replace("_PV_FP8_CAST = os.environ.get('PV_FP8_CAST', 'gpsimd')\n",
                  "_PV_FP8_CAST = os.environ.get('PV_FP8_CAST', 'gpsimd')\n_QK_FP8_FAKE = os.environ.get('QK_FP8_FAKE', '')\n")
rep('''        for d_tile in range(atp.num_d_tiles):
            d_chunk = min(atp.d_tile_size_par_dim, ac.d - d_tile * atp.d_tile_size_par_dim)
            nisa.nc_matmul(
                mm1_psum_tile[:num_p, :num_f],''', '''        if _QK_FP8_FAKE:
            _qk_fake(bufs, atp, ac, qkmax_grp, large_tile_idx, k_tile_idx, k_tile_selections, num_p, num_f, sp)
        for d_tile in [] if _QK_FP8_FAKE else range(atp.num_d_tiles):
            d_chunk = min(atp.d_tile_size_par_dim, ac.d - d_tile * atp.d_tile_size_par_dim)
            nisa.nc_matmul(
                mm1_psum_tile[:num_p, :num_f],''')
qk_helper = '''

def _qk_fake(bufs, atp, ac, qkmax_grp, large_tile_idx, k_tile_idx, k_tile_selections, num_p, num_f, sp):
    """QK_FP8_FAKE: MM1 of this K tile as E4M3 double_row over 64 PE rows (bytes reinterpreted); with
    "rowtile" an even tile also issues the next tile's matmul on rows 64-127, and the odd tile issues none."""
    kernel_assert(atp.num_d_tiles == 1 and ac.d == 128, "QK_FP8_FAKE needs d = 128")
    q_tile = bufs.q_sb[qkmax_grp // atp.num_q_grps_per_load][0]
    q_off = (qkmax_grp % atp.num_q_grps_per_load) * _Q_GRP_SZ
    q_row = 2 * q_tile.shape[1]
    tiles = [(k_tile_idx, num_f, 0)]
    if _QK_FP8_FAKE == "rowtile":
        if k_tile_idx % 2:
            return
        if k_tile_idx + 1 < _NUM_K_TILES_IN_LARGE_TILE:
            nxt, ok = k_tile_selections[k_tile_idx + 1]
            if ok:
                tiles.append((k_tile_idx + 1, min(nxt.num_valid_k, _K_TILE_SZ), 64))
    for idx, nf, row in tiles:
        k_tile = bufs.k_sb[large_tile_idx * _NUM_K_TILES_IN_LARGE_TILE + idx][0]
        k_row = 2 * k_tile.shape[1]
        kwargs = {"tile_position": (row, 0), "tile_size": (64, 128)} if _QK_FP8_FAKE == "rowtile" else {}
        nisa.nc_matmul(
            bufs.mm1_psum[qkmax_grp][large_tile_idx][idx][:num_p, :nf],
            q_tile.ap([[q_row, 64], [128, 2], [1, num_p]], offset=row * q_row + 2 * q_off, dtype=nl.float8_e4m3),
            k_tile.ap([[k_row, 64], [512, 2], [1, nf]], offset=row * k_row, dtype=nl.float8_e4m3),
            perf_mode=nisa.matmul_perf_mode.double_row,
            **kwargs,
        )
'''
# --- PV
rep('''        for tile in mm2_tiles:
            exp_tp_sb_tile = bufs.exp_tp_sb[pv_grp][large_tile_idx][tile.mm2_grp_i]
''', '''        if ac.pv_fp8:
            _pv_fp8_pairs(mm2_tiles, bufs, pv_grp, large_tile_idx, d_tile, mm2_psum_tile, atp)
        for tile in [] if ac.pv_fp8 else mm2_tiles:
            exp_tp_sb_tile = bufs.exp_tp_sb[pv_grp][large_tile_idx][tile.mm2_grp_i]
''')

helpers = '''

def _load_v_tile_fp8(v, out, batch_id, sp, sbuf_addr) -> int:
    """pv_fp8: V (int8 bytes of E4M3, [bs, seqlen, d]) as pairs of 128-key tiles,
    out[t][0][p, j * d + c] = V[section_offset + 256 t + 128 j + p, c]; keys past the sequence zero."""
    _, seqlen, d = v.shape
    for t in range(len(out)):
        k0 = sp.section_offset + 2 * _V_TILE_SZ * t
        n = min(seqlen - k0, 2 * _V_TILE_SZ)
        if n <= 0:
            continue
        dst = out[t][0]
        base = batch_id * seqlen * d + k0 * d
        if n == 2 * _V_TILE_SZ:
            nisa.dma_copy(
                dst=dst.ap([[2 * d, _V_TILE_SZ], [d, 2], [1, d]]),
                src=v.ap(dtype=nl.float8_e4m3, pattern=[[d, _V_TILE_SZ], [_V_TILE_SZ * d, 2], [1, d]], offset=base),
            )
            continue
        nisa.memset(dst=dst, value=0.0)
        for j in range(2):
            nj = min(n - _V_TILE_SZ * j, _V_TILE_SZ)
            if nj > 0:
                nisa.dma_copy(
                    dst=dst.ap([[2 * d, nj], [1, d]], offset=j * d),
                    src=v.ap(dtype=nl.float8_e4m3, pattern=[[d, nj], [1, d]], offset=base + _V_TILE_SZ * j * d),
                )
    return sbuf_addr


def _exp_tp_to_fp8(bufs, grp_i, large_tile_idx, exp_tile_idx, num_k, num_q):
    """pv_fp8: one transposed BF16 exp tile ([128 keys, 4 x 128 queries]) as E4M3 in the same layout,
    on GpSimd (idle in this kernel). With fewer than 512 valid keys the tile is zeroed and only the
    valid keys copied: the double_row pairs then read zeros, never stale bytes, past the sequence."""
    src_t = bufs.exp_tp_sb[grp_i][large_tile_idx][exp_tile_idx]
    dst_t = bufs.exp_tp8[grp_i][large_tile_idx][exp_tile_idx]
    if _PV_FP8_CAST == "none":
        return
    if _PV_FP8_CAST.startswith("split"):
        eng = nisa.gpsimd_engine if exp_tile_idx < int(_PV_FP8_CAST[5:]) else nisa.vector_engine
    else:
        eng = {"gpsimd": nisa.gpsimd_engine, "vector": nisa.vector_engine, "scalar": nisa.scalar_engine,
               "any": nisa.engine.unknown}[_PV_FP8_CAST]
    if num_k >= _K_TILE_SZ:
        nisa.tensor_copy(dst=dst_t, src=src_t, engine=eng)
        return
    nisa.memset(dst=dst_t, value=0.0, engine=eng)
    for b in range(div_ceil(num_k, _V_TILE_SZ)):
        nk = min(num_k - b * _V_TILE_SZ, _V_TILE_SZ)
        nisa.tensor_copy(
            dst=dst_t[:nk, nl.ds(b * _V_TILE_SZ, num_q)],
            src=src_t[:nk, nl.ds(b * _V_TILE_SZ, num_q)],
            engine=eng,
        )


def _pv_fp8_pairs(mm2_tiles, bufs, pv_grp, large_tile_idx, d_tile, mm2_psum_tile, atp):
    """pv_fp8: one double_row matmul per pair of V tiles (2t, 2t+1) of a 512-key group: stationary
    V8 [p, j, d], moving the E4M3 P^T [p, j, q] at pair stride 128 (zeros past the sequence)."""
    dv = atp.d_tile_size_par_dim_v
    i = 0
    while i < len(mm2_tiles):
        first = mm2_tiles[i]
        kernel_assert(first.mm2_i % 2 == 0 and not first.is_prior, "pv_fp8: a V tile pair starts on an even tile")
        pp = first.num_p
        if (
            i + 1 < len(mm2_tiles)
            and mm2_tiles[i + 1].mm2_grp_i == first.mm2_grp_i
            and mm2_tiles[i + 1].mm2_i == first.mm2_i + 1
        ):
            pp = max(pp, mm2_tiles[i + 1].num_p)
            i += 2
        else:
            i += 1
        nisa.nc_matmul(
            mm2_psum_tile[d_tile][:dv, : first.num_f],
            bufs.v_sb[first.v_tile_idx // 2][0].ap([[2 * dv, pp], [dv, 2], [1, dv]]),
            bufs.exp_tp8[pv_grp][large_tile_idx][first.mm2_grp_i].ap(
                [[atp.mm2_grp_sz, pp], [_V_TILE_SZ, 2], [1, first.num_f]], offset=(first.mm2_i // 2) * 2 * _V_TILE_SZ
            ),
            perf_mode=nisa.matmul_perf_mode.double_row,
        )

'''
anchor = "def _pv_large_tile_impl("
rep(anchor, helpers.lstrip("\n") + qk_helper + "\n" + anchor)
open(sys.argv[2], "w").write(src)
print(f"wrote {sys.argv[2]}")
