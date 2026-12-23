"""One-GPU gfx1151 decode index microbenchmark: prospective HIP decode kernels vs the deployed Triton
`_index_score` / `_index_score_cand` on identical inputs.

Phase 2 harness fixes (cx2 C1, M3, M6):
  * C1: all HIP launches go through `dec_abi.launch_plan` + `dec_abi.exec_plan`; symbol,
    nt, grid, output stride and buffer extent come from the mode (dense vs CBLK candidate),
    and a `LaunchCapture` asserts the launch contract on every launch.
  * M6: timing excludes host submission gaps: arguments are pre-packed once and launches are
    timed as a captured HIP graph of `N` back-to-back device launches (both HIP and Triton).
    Each result records per-launch device time plus submission-gap evidence (eager batch
    event time, host submission time, gap).  A heterogeneous-context shared cell
    (`hetero_4444`: four streams with different contexts in the same max bucket, compact
    nonzero pool bases, realistic per-stream vis) is part of the required matrix.
  * Order B comparison: `--hsaco-b` loads a second code object built with
    `-DTF_INDEX_DEC_ORDER_B`, times it on the same inputs, and emits `order=B` records.
    Order B results never feed the BIT-IDENTICAL gate / correctness.

This module is CPU-importable: `common`/`hiprt` are imported lazily in `init_gpu_modules()`.

What is modelled (production deploy 69673fd3e2b7, round.zig / tri_index.zig / config.zig):
  * contexts 16K, 76K, 100K, 156K, 262K, 312K tokens (K = 1024); bucket = next power of two >= context
    (min 1024); a ratio-r layer scans n = bucket / r keys.  vis of a stream's rows: row i sees
    context-(m-1-i); ratio-2 vis = floor((p+1)/2).
  * layouts: solo R=1,2,4,6,8,16; four streams 4+4+4+4 (R=16), 4+4+4+3 (R=15), and `hetero_4444`
    with four streams at different contexts in the same bucket and compact nonzero bases.
  * cases: a) ratio-2 keys+tmax(± DEAD_PAD); b) layer-20 fp32 scores; c) post-source candidate mask
    at 16K; d) post-source candidate blocks at >=76K (2048 plausible blocks/row, per-stream overlap).

Output: JSONL via common.record (RESULTS/x_decode_index.jsonl) and CSV in the run directory.

Run on GPU node (lead): see evidence/RUNBOOK.md.
"""

import argparse
import csv
import ctypes
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import dec_abi as DA
import ref_decode as RD  # not R: R is the row count throughout this file

# lazy GPU modules (CPU-importable module)
C = H = TI = None


def init_gpu_modules():
    global C, H, TI
    import common as _c
    import hiprt as _h
    import t_index as _ti
    C, H, TI = _c, _h, _ti


# ---- production index shape / launch rules (config.zig, tri_index.zig) -------------------------------------------
IH, ID, BN = 32, 128, 64
CB = 8
TOPK = 512
TOPK_FUSED_MAX = 4096
BUCKET_MIN = 1024
CAND_BLOCKS = 2048
CAND_BLOCK = 8
CAND_POOL_KEYS = CAND_BLOCKS * CAND_BLOCK          # 16384
LAYER20_RATIO = 1

CONTEXT_SPECS = [("16K", 16 * 1024), ("76K", 76 * 1024), ("100K", 100 * 1024),
                 ("156K", 156 * 1024), ("262K", 262 * 1024), ("312K", 312 * 1024)]
CONTEXT_LABELS = tuple(label for label, _ in CONTEXT_SPECS)

HETERO_LAYOUT = "hetero_4444"
HETERO_STREAM_FRACTIONS = (0.98, 0.99, 0.995, 1.0)
HETERO_BASE_OFFSET = 64

LAYOUTS = [
    ("solo_r1", (1,)),
    ("solo_r2", (2,)),
    ("solo_r4", (4,)),
    ("solo_r6", (6,)),
    ("solo_r8", (8,)),
    ("solo_r16", (16,)),
    ("four_4444", (4, 4, 4, 4)),
    ("four_4443", (4, 4, 4, 3)),
    (HETERO_LAYOUT, (4, 4, 4, 4)),
]
# One rank's half of a split round (TF_DS_ROUND_INDEX_ROWS), rows by stream: only when --layouts names them (the analyzer's
# required matrix is LAYOUTS). They set TF_DS_INDEX_DEC_ROWS: 3 rows, and rows of streams that share no keys.
HALF_LAYOUTS = [
    ("half_3", (3,)), ("half_5", (5,)), ("half_13", (1, 3)), ("half_22", (2, 2)), ("half_42", (4, 2)),
    ("half_44", (4, 4)), ("half_143", (1, 4, 3)),
]
LAYOUT_NAMES = tuple(n for n, _ in LAYOUTS + HALF_LAYOUTS)

SENTINEL_BYTE = 0x5A
SENTINEL_U64 = np.uint64(0x5A5A5A5A5A5A5A5A)
SENTINEL_U32 = np.uint32(0x5A5A5A5A)


def cdiv(a, b):
    return (a + b - 1) // b


def bucket_for(n, cap=(1 << 20)):
    """round.zig:50-54 bucketFor: context bucket = power of two >= n (min bucket_min, capped by cap)."""
    b = BUCKET_MIN
    while b < n:
        b *= 2
    return min(b, max(cap, BUCKET_MIN))


def prunes(n, k=TOPK):
    """tri_index.zig:153 prunes: topk_select_pruned is used past TOPK_FUSED_MAX and more than k tiles."""
    return k > 0 and n > TOPK_FUSED_MAX and cdiv(n, BN) > k


def stream_contexts_for(layout, context):
    """Per-stream context lengths: same context for controlled layouts; heterogeneous streams in
    the same bucket (fractions of the cell context) for `hetero_4444`."""
    rps = dict(LAYOUTS + HALF_LAYOUTS)[layout]
    nstreams = len(rps)
    if layout != HETERO_LAYOUT:
        return [int(context)] * nstreams
    bucket = bucket_for(context)
    out = []
    for f in HETERO_STREAM_FRACTIONS[:nstreams]:
        c = max(1, int(round(f * int(context))))
        if bucket_for(c) != bucket:
            raise ValueError(f"hetero stream context {c} not in bucket {bucket} (context {context})")
        out.append(c)
    return out


def vis_for(rows_per_stream, context, ratio, stream_contexts=None):
    """Per-row visible compressed keys: earliest row of an m-row stream sees context-(m-1),
    deepest sees context; ratio-2 rounds each row's position+1 down by the layer ratio
    (round.zig:576-584: vis1 = pos+1; vis2 = floor((pos+1)/2))."""
    ctxs = stream_contexts if stream_contexts is not None else [int(context)] * len(rows_per_stream)
    out = []
    for s, m in enumerate(rows_per_stream):
        for i in range(m):
            pos_plus1 = int(ctxs[s]) - (m - 1 - i)
            out.append(max(0, pos_plus1) // ratio)
    return np.asarray(out, dtype=np.int64)


def base_for(rows_per_stream, n, layout=None):
    """Pool base per stream.  Controlled layouts: stream s starts at s*n (solo: 0).
    `hetero_4444`: compact nonzero bases (offset 64 + s*n) with no large gaps."""
    off = HETERO_BASE_OFFSET if layout == HETERO_LAYOUT else 0
    out = []
    for s, m in enumerate(rows_per_stream):
        out.extend([off + s * n] * m)
    return np.asarray(out, dtype=np.int64)


def make_spec(case, variant, layout, rows_per_stream, context, context_label, ratio, bucket, n,
              keys, tmax, cand, dead_pad, cblk, overlap, pad_blocks):
    rows = sum(rows_per_stream)
    streams = len(rows_per_stream)
    stream_contexts = stream_contexts_for(layout, context)
    vis = vis_for(rows_per_stream, context, ratio, stream_contexts=stream_contexts)
    vis = np.minimum(vis, int(n))
    base = base_for(rows_per_stream, n, layout=layout)
    cs = n // CB if cand else 0
    cbs = CAND_BLOCKS if cblk else 0
    nout = cbs * CB if cblk else 0
    out_elems = nout if cblk else n
    nt_dense = cdiv(n, BN)
    nt_out = cdiv(out_elems, BN)
    nt_mode = nt_out if cblk else nt_dense
    out_dtype = np.int64 if keys else np.float32
    flags = DA.flags_for(keys=keys, tmax=tmax, cand=cand, dead_pad=dead_pad,
                         cblk=cblk, has_base=True)
    pool_rows = int(base.max() + n) if rows else 0
    return {
        "case": case, "variant": variant, "layout": layout,
        "rows_per_stream": tuple(rows_per_stream), "streams": streams, "rows": rows,
        "context": int(context), "context_label": context_label,
        "stream_contexts": tuple(int(x) for x in stream_contexts),
        "hetero": layout == HETERO_LAYOUT,
        "ratio": int(ratio), "bucket": int(bucket), "n": int(n),
        "vis": vis, "base": base,
        "keys": bool(keys), "tmax": bool(tmax), "cand": bool(cand),
        "dead_pad": bool(dead_pad), "cblk": bool(cblk), "has_base": True,
        "cs": int(cs), "cb": CB, "cbs": int(cbs), "nout": int(nout),
        "nt": int(nt_mode), "nt_dense": int(nt_dense), "nt_out": int(nt_out),
        "out_elems": int(out_elems), "out_dtype": out_dtype,
        "grid_tri": (rows, nt_out if cblk else nt_dense, 1),
        "flags_hip": int(flags),
        "fma_side_mask": 0,
        "pool_rows": pool_rows,
        "overlap": float(overlap), "pad_blocks": int(pad_blocks),
    }


def build_cell_specs(overlap=0.7, pad_blocks=0, layouts=LAYOUTS):
    """All default benchmark cells: 9 layouts x 6 contexts x the engine's layer cases (a, b, c or d)."""
    specs = []
    for layout, rps in layouts:
        for label, context in CONTEXT_SPECS:
            bucket = bucket_for(context)
            n_a = bucket // 2
            specs.append(make_spec(
                "a", "keys_tmax_deadpad" if prunes(n_a) else "keys_tmax",
                layout, rps, context, label, 2, bucket, n_a,
                keys=True, tmax=True, cand=False, dead_pad=prunes(n_a), cblk=False,
                overlap=overlap, pad_blocks=pad_blocks))
            n_b = bucket // LAYER20_RATIO
            specs.append(make_spec(
                "b", "scores_fp32", layout, rps, context, label, 1, bucket, n_b,
                keys=False, tmax=False, cand=False, dead_pad=False, cblk=False,
                overlap=overlap, pad_blocks=pad_blocks))
            if n_b > CAND_POOL_KEYS:
                specs.append(make_spec(
                    "d", "cand_blocks", layout, rps, context, label, 1, bucket, n_b,
                    keys=True, tmax=False, cand=False, dead_pad=False, cblk=True,
                    overlap=overlap, pad_blocks=pad_blocks))
            elif n_b > TOPK and n_b % CB == 0:
                specs.append(make_spec(
                    "c", "keys_cand_mask", layout, rps, context, label, 1, bucket, n_b,
                    keys=True, tmax=True, cand=True, dead_pad=prunes(n_b), cblk=False,
                    overlap=overlap, pad_blocks=pad_blocks))
    return specs


def expected_shapes(spec):
    """Expected host/device shapes and dtypes for a cell (used by CPU checks and the runbook)."""
    R = spec["rows"]
    shapes = {
        "q": ((R, IH, ID), np.uint16), "w": ((R, IH), np.uint16),
        "vis": ((R,), np.int64), "base": ((R,), np.int64),
        "out": ((R, spec["out_elems"]), spec["out_dtype"]),
        "tmax": ((R, spec["nt"]), np.int64),
    }
    if spec["cand"]:
        shapes["cand"] = ((R, spec["cs"]), np.uint8)
    if spec["cblk"]:
        shapes["cblk"] = ((R, spec["cbs"]), np.int32)
    return shapes


def make_cand(vis, n, cb=CB):
    """Plausible candidate block mask at 16K: blocks that intersect visible keys (b*8 < vis)."""
    rows = len(vis)
    nb = n // cb
    mask = np.zeros((rows, nb), dtype=np.uint8)
    for r in range(rows):
        live = min(nb, max(1, (int(vis[r]) - 1) // cb + 1))
        mask[r, :live] = 1
    return mask


def make_cblk(rng, rows_per_stream, vis, n, overlap=0.7, pad_blocks=0, cbs=CAND_BLOCKS, cb=CB):
    """2048 sorted distinct plausible blocks per row; rows of one stream share ~overlap of blocks."""
    nb_all = n // cb
    R = sum(rows_per_stream)
    out = np.empty((R, cbs), dtype=np.int32)
    k_shared = max(0, min(cbs, int(round(overlap * cbs))))
    r0 = 0
    for m in rows_per_stream:
        live = [min(nb_all, max(1, (int(vis[r0 + i]) - 1) // cb + 1)) for i in range(m)]
        if m == 1:
            L = live[0]
            if L < cbs:
                raise ValueError(f"only {L} live blocks for {cbs} candidate blocks")
            out[r0] = np.sort(rng.choice(L, cbs, replace=False)).astype(np.int32)
        else:
            vmin = min(live)
            if vmin < k_shared:
                raise ValueError(f"stream live blocks {vmin} < shared {k_shared}")
            shared = rng.choice(vmin, k_shared, replace=False).astype(np.int64)
            for i in range(m):
                L = live[i]
                avail = np.setdiff1d(np.arange(L, dtype=np.int64), shared, assume_unique=True)
                need = cbs - k_shared
                if avail.size < need:
                    raise ValueError(f"row live blocks {L}: only {avail.size} extra < {need}")
                extra = rng.choice(avail, need, replace=False)
                out[r0 + i] = np.sort(np.concatenate([shared, extra]).astype(np.int32))
        r0 += m
    if pad_blocks:
        out[:, -pad_blocks:] = -1
    return out


def make_fast_pool(rng, npool):
    """Fast plausible FP4 pool: random E2M1 code bytes and E8M0 scales in the table fast path 2..252."""
    codes = rng.integers(0, 256, size=(npool, 64), dtype=np.uint8)
    scales = np.clip(120 + rng.integers(-4, 5, size=(npool, 4)), 2, 252).astype(np.uint8)
    return codes, scales


def build_pool_chunked(npool, chunk=65536):
    """t_index.make_pool in bounded chunks (real fp4_quant_rows pool, without holding a full-size deq)."""
    import t_index as _TI
    codes = np.empty((npool, 64), dtype=np.uint8)
    scales = np.empty((npool, 4), dtype=np.uint8)
    off = 0
    while off < npool:
        m = min(chunk, npool - off)
        c, s, deq = _TI.make_pool(m)
        codes[off:off + m] = np.asarray(c, dtype=np.uint8)
        scales[off:off + m] = np.asarray(s, dtype=np.uint8)
        del deq
        off += m
    return codes, scales


def _triton_root():
    return Path(os.environ.get("TRI_WORK", Path.home() / "tfp" / "tri"))


def load_launches():
    """Recorded launches.json: TRI_LAUNCHES, $TRI_WORK/upstream (x_crossover), else the repo fixtures copy."""
    cands = []
    if os.environ.get("TRI_LAUNCHES"):
        cands.append(Path(os.environ["TRI_LAUNCHES"]))
    cands.append(_triton_root() / "upstream" / "launches.json")
    cands.append(Path(__file__).resolve().parents[3] / "zig" / "src" / "families" / "dsv41" /
                 "fixtures" / "launches.json")
    for p in cands:
        if p.is_file():
            return json.loads(p.read_text()), str(p)
    raise FileNotFoundError("launches.json not found in TRI_LAUNCHES, $TRI_WORK/upstream or repo fixtures")


def _consts_of(case):
    return {k: (v if not isinstance(v, dict) else float(v["float"])) for k, v in case["consts"].items()}


def triton_consts_for(launches, spec):
    """Exact constexpr set from the recorded launches.  Raises KeyError with the missing constexpr set."""
    if spec["case"] == "d":
        fn = "_index_score_cand"
        want = {"IH": IH, "ID": ID, "BN": BN, "PACKED": True, "HAS_BASE": True, "CB": CB, "PDL": True}
    else:
        fn = "_index_score"
        want = {"IH": IH, "ID": ID, "BN": BN, "PACKED": True, "HAS_BASE": True, "PDL": True,
                "HAS_CAND": bool(spec["cand"]), "CB": CB, "KEYS": bool(spec["keys"]),
                "HAS_TMAX": bool(spec["tmax"]), "SKIP_DEAD": True, "DEAD_PAD": bool(spec["dead_pad"])}
    for c in launches.get(fn, []):
        if "n" in c["consts"] or "nt" in c["consts"] or "nout" in c["consts"]:
            continue
        k = _consts_of(c)
        if set(k) == set(want) and all(k[x] == want[x] for x in want):
            return fn, dict(k)
    raise KeyError(
        f"no recorded Triton launch for {fn} with constexprs {want}. Extend the kit: add a recorded/derived "
        f"launch carrying these constexprs (e.g. aot_build.py --extra with a case whose consts are these, or "
        f"common.extra_variant({fn!r}, base_case, ...) on the node) and rebuild the gfx1151 kit.")


def triton_arg_spec(spec):
    """Ordered runtime argument (name, Triton type, 16-divisible assumption) for the cell, for the CPU kit check."""
    if spec["case"] == "d":
        rows = spec["rows"]
        n, nout, cbs = spec["n"], spec["nout"], spec["cbs"]
        args = [("Q", "*bf16", True), ("K", "*u8", True), ("KS", "*u8", True), ("Wt", "*bf16", True),
                ("VIS", "*i64", True), ("OUT", "*i64", True),
                ("n", "i32", n != 1 and n % 16 == 0),
                ("nout", "i32", nout != 1 and nout % 16 == 0),
                ("KB", "*i64", True), ("CBLK", "*i32", True),
                ("cbs", "i32", cbs != 1 and cbs % 16 == 0)]
        return args
    out_ty = "*i64" if spec["keys"] else "*fp32"
    cand_ty = "*u8" if spec["cand"] else "*i64"
    tm_ty = "*i64" if spec["tmax"] else out_ty
    n, nt, cs = spec["n"], spec["nt"], spec["cs"]
    return [("Q", "*bf16", True), ("K", "*u8", True), ("KS", "*u8", True), ("Wt", "*bf16", True),
            ("VIS", "*i64", True), ("OUT", out_ty, True),
            ("n", "i32", n != 1 and n % 16 == 0),
            ("KB", "*i64", True), ("CAND", cand_ty, True),
            ("cs", "i32", cs != 1 and cs % 16 == 0),
            ("TMAX", tm_ty, True), ("nt", "i32", nt != 1 and nt % 16 == 0)]


class Ptr:
    """Minimal CPU-safe Ptr compatible with hiprt.Ptr (for triton args built on CPU)."""

    def __init__(self, addr, ty, buf=None):
        self.addr, self.ty, self.buf = int(addr), ty, buf


def _ptr(buf, ty):
    cls = H.Ptr if H is not None else Ptr
    return cls(buf.ptr, ty, buf)


def triton_args_for(spec, bufs):
    """Runtime args dict for hiprt.Kit.run / pre-packed launch (Ptrs hold their buffers alive)."""
    if spec["case"] == "d":
        return dict(Q=_ptr(bufs["q"], "*bf16"), K=_ptr(bufs["k"], "*u8"), KS=_ptr(bufs["ks"], "*u8"),
                    Wt=_ptr(bufs["w"], "*bf16"), VIS=_ptr(bufs["vis"], "*i64"), OUT=_ptr(bufs["out"], "*i64"),
                    n=int(spec["n"]), nout=int(spec["nout"]), KB=_ptr(bufs["base"], "*i64"),
                    CBLK=_ptr(bufs["cblk"], "*i32"), cbs=int(spec["cbs"]))
    out_ty = "*i64" if spec["keys"] else "*fp32"
    tm_ty = "*i64" if spec["tmax"] else out_ty
    return dict(Q=_ptr(bufs["q"], "*bf16"), K=_ptr(bufs["k"], "*u8"), KS=_ptr(bufs["ks"], "*u8"),
                Wt=_ptr(bufs["w"], "*bf16"), VIS=_ptr(bufs["vis"], "*i64"), OUT=_ptr(bufs["out"], out_ty),
                n=int(spec["n"]), KB=_ptr(bufs["base"], "*i64"),
                CAND=_ptr(bufs["cand"], "*u8") if spec["cand"] else _ptr(bufs["vis"], "*i64"),
                cs=int(spec["cs"]),
                TMAX=_ptr(bufs["tmax"], "*i64") if spec["tmax"] else _ptr(bufs["out"], tm_ty),
                nt=int(spec["nt"]))


def triton_packed_values(variant, args):
    """Pack Triton runtime parameters (and the two null scratch pointers) once."""
    packed = []
    for p in variant["params"]:
        a = args[p["name"]]
        if p["type"].startswith("*"):
            packed.append(ctypes.c_uint64(int(a.addr)))
        elif p["type"] == "i32":
            packed.append(ctypes.c_int32(int(a)))
        elif p["type"] == "fp32":
            packed.append(ctypes.c_float(float(a)))
        else:
            raise TypeError(p["type"])
    if variant.get("global_scratch") or variant.get("profile_scratch"):
        raise RuntimeError(f"variant needs scratch ({variant['global_scratch']}, {variant['profile_scratch']})")
    packed += [ctypes.c_uint64(0), ctypes.c_uint64(0)]
    return packed


def prepack_triton(kit, variant, args, fn_name=None):
    """Pre-packed Triton launch (loads the variant's function once through the kit cache)."""
    f = kit._load(variant)
    packed = triton_packed_values(variant, args)
    sym = f"triton:{fn_name or variant.get('fn', '?')}:{str(variant.get('hash', ''))[:16]}"
    return DA.prepack(f, (0, 0, 0), (variant["block"], 1, 1), variant["shared"], packed, symbol=sym)


def _ptr_arg(x, ty):
    return Ptr(int(x.ptr if hasattr(x, "ptr") else x), ty, x if hasattr(x, "ptr") else None)


def output_write_mask(spec, vis):
    """Positions of the output the Triton kernel writes (semantic; DEAD_PAD leaves dead tiles untouched)."""
    R = spec["rows"]
    if spec["cblk"]:
        return np.ones((R, spec["nout"]), dtype=bool)
    n = spec["n"]
    if spec["keys"] and spec["dead_pad"]:
        live_end = np.minimum(((np.asarray(vis, np.int64) + BN - 1) // BN) * BN, n)
        return np.arange(n)[None, :] < live_end[:, None]
    return np.ones((R, n), dtype=bool)


def score_comparison_mask(spec, cblk_np=None):
    """Positions whose score is meaningful for the finite-score diff (cand: valid block positions only)."""
    if spec["cblk"]:
        blk = np.repeat(cblk_np.astype(np.int64), CB, axis=1)
        j = np.arange(spec["nout"])[None, :]
        t = blk * CB + (j % CB)
        return (blk >= 0) & (t < spec["n"])
    return None


def compare_outputs(spec, vis, cblk_np, tri_raw, hip_raw, tri_tm=None, hip_tm=None):
    """Launch-check diagnostics: sentinel overwrite/untouched, bits_equal fractions, finite-score diff."""
    R = spec["rows"]
    keys = spec["keys"]
    out_mask = output_write_mask(spec, vis)
    if spec["cblk"]:
        valid = score_comparison_mask(spec, cblk_np)
        score_mask = out_mask & valid
    else:
        score_mask = out_mask

    def raw_u(a, is_i64):
        return a.view(np.uint64) if is_i64 else a.view(np.uint32)

    s_out = SENTINEL_U64 if keys else SENTINEL_U32
    tri_u = raw_u(tri_raw, keys)
    hip_u = raw_u(hip_raw, keys)
    tri_written = tri_u[out_mask] != s_out
    hip_written = hip_u[out_mask] != s_out
    n_mask = int(out_mask.sum())
    out_overwrite_frac = float(hip_written.mean()) if n_mask else 1.0
    hip_untouched_ok = bool(np.all(hip_u[~out_mask] == s_out))
    tri_untouched_ok = bool(np.all(tri_u[~out_mask] == s_out))
    out_bits_equal = float(np.mean(hip_u[out_mask] == tri_u[out_mask])) if n_mask else 1.0

    overwrite_ok = bool(out_overwrite_frac == 1.0 and hip_untouched_ok and tri_untouched_ok)
    tmax_bits_equal = None
    tmax_overwrite_frac = None
    n_tmax = 0
    if spec["tmax"]:
        if tri_tm is None or hip_tm is None:
            raise ValueError("tmax requested but tmax outputs missing")
        tm_tri = tri_tm.view(np.uint64)
        tm_hip = hip_tm.view(np.uint64)
        n_tmax = int(tm_tri.size)
        tm_written = tm_hip != SENTINEL_U64
        tmax_overwrite_frac = float(tm_written.mean()) if n_tmax else 1.0
        tmax_bits_equal = float(np.mean(tm_hip == tm_tri)) if n_tmax else 1.0
        overwrite_ok = overwrite_ok and bool(tmax_overwrite_frac == 1.0)

    total = n_mask + n_tmax
    bits_equal = (out_bits_equal * n_mask + (tmax_bits_equal or 0.0) * n_tmax) / total if total else 1.0
    bits_identical = bool(out_bits_equal == 1.0 and
                          (tmax_bits_equal is None or tmax_bits_equal == 1.0) and overwrite_ok)

    if keys:
        tri_s, _ = RD.scores_of_keys(tri_raw)
        hip_s, _ = RD.scores_of_keys(hip_raw)
        tri_s = np.asarray(tri_s, np.float64)[score_mask]
        hip_s = np.asarray(hip_s, np.float64)[score_mask]
    else:
        tri_s = np.asarray(tri_raw, np.float64)[score_mask]
        hip_s = np.asarray(hip_raw, np.float64)[score_mask]
    fin = np.isfinite(tri_s) & np.isfinite(hip_s)
    max_abs = float(np.max(np.abs(tri_s[fin] - hip_s[fin]))) if fin.any() else 0.0
    finite_mismatch = int(np.sum(np.isfinite(tri_s) != np.isfinite(hip_s)))
    mask_mismatch = int(np.sum((np.isneginf(tri_s) != np.isneginf(hip_s)) |
                               (np.isfinite(tri_s) != np.isfinite(hip_s))))
    return dict(
        overwrite_ok=overwrite_ok,
        hip_overwritten_frac=out_overwrite_frac,
        tmax_overwritten_frac=tmax_overwrite_frac,
        hip_untouched_ok=hip_untouched_ok,
        triton_untouched_ok=tri_untouched_ok,
        out_bits_equal=out_bits_equal,
        tmax_bits_equal=tmax_bits_equal,
        bits_equal=float(bits_equal),
        bits_identical=bits_identical,
        max_abs_diff_finite=max_abs,
        finite_mismatch=finite_mismatch,
        mask_mismatch=mask_mismatch,
    )


# ---- pre-packed launch helpers (C1) -----------------------------------------------------------------------------
def _k_addr(k_buf):
    return int(k_buf.ptr if hasattr(k_buf, "ptr") else k_buf)


def hip_plan_for(handle, spec, bufs, k_buf, ks_buf, splits=None):
    """Build the LaunchPlan for a cell through dec_abi.launch_plan (the only mode->launch path)."""
    cand_ptr = bufs["cand"].ptr if spec["cand"] else bufs["vis"].ptr
    cblk_ptr = bufs["cblk"].ptr if spec["cblk"] else bufs["vis"].ptr
    fma_side = spec.get("fma_side_mask", 0)
    if fma_side is None:
        raise ValueError("fma-side mask unresolved: the launched Triton variant is missing from index_fma_sides.json")
    flags = DA.with_fma_side(spec["flags_hip"], fma_side)
    return DA.launch_plan(
        handle, q=bufs["q"].ptr, k=_k_addr(k_buf), ks=_k_addr(ks_buf), w=bufs["w"].ptr,
        vis=bufs["vis"].ptr, base=bufs["base"].ptr, out=bufs["out"].ptr, tmax=bufs["tmax"].ptr,
        cand=cand_ptr, cblk=cblk_ptr, rows=spec["rows"], n=spec["n"], flags=flags,
        cs=spec["cs"], cb=spec["cb"], cbs=spec["cbs"], nout=spec["nout"], splits=splits)


def make_hip_launch(handle, spec, bufs, k_buf, ks_buf, splits=None, launcher=None, capture=None):
    """Return (LaunchPlan, launch_callable).  Used for both Order A and Order B launches."""
    plan = hip_plan_for(handle, spec, bufs, k_buf, ks_buf, splits=splits)

    def launch_callable():
        DA.exec_plan(plan, launcher=launcher, capture=capture)
        return plan

    return plan, launch_callable


# ---- timing: graph batches + submission-gap evidence (M6) -------------------------------------------------------
def _event_ms_roundtrip(fn):
    """Record default-stream events around `fn()`; returns device ms."""
    e0, e1 = H.Event(), H.Event()
    e0.record()
    fn()
    e1.record()
    return e1.ms_since(e0)


def capture_kernel_graph(packed, graph_n):
    """Capture `graph_n` back-to-back launches of a pre-packed kernel (HIP or Triton) into one graph."""
    return DA.capture_graph_of_launches(packed, int(graph_n), upload=True)


def eager_gap_evidence(packed, graph_n, repeats=3):
    """Measure eager batch device per-launch time, host submission time and the gap vs graph batch."""
    if repeats < 1:
        repeats = 1
    eager, host = [], []
    for _ in range(repeats):
        H.sync()
        e0, e1 = H.Event(), H.Event()
        e0.record()
        t0 = time.perf_counter()
        for _ in range(int(graph_n)):
            packed.enqueue()
        host.append((time.perf_counter() - t0) * 1000.0 / int(graph_n))
        e1.record()
        eager.append(e1.ms_since(e0) / int(graph_n))
    return {
        "eager_ms": float(statistics.median(eager)),
        "host_submit_ms": float(statistics.median(host)),
        "eager_samples_ms": eager,
        "host_samples_ms": host,
    }


def time_kernel_batch(packed, graph_n, reps, warmup, scrub_buf=None):
    """Per-launch device timing that excludes host submission gaps.

    Warm mode (no scrub): pre-packed args + a captured graph of `graph_n` back-to-back launches,
    timed with events around one graph launch; `eager_gap_evidence` records eager batch device
    time, host submission time and gap for the same kernel.
    Scrub mode: per-launch events with a scrub write between launches (cannot be a graph batch);
    reported separately and not usable for the gate.
    """
    graph_n = int(graph_n)
    reps = max(1, int(reps))
    if scrub_buf is None:
        graph = capture_kernel_graph(packed, graph_n)
        try:
            # launch the captured graph on the default stream so default-stream H.Event pairs order with it
            for _ in range(int(warmup)):
                graph.launch_on(None)
            H.sync()
            samples = []
            for _ in range(reps):
                samples.append(_event_ms_roundtrip(lambda: graph.launch_on(None)) / graph_n)
            gap = eager_gap_evidence(packed, graph_n, repeats=min(reps, 3))
        finally:
            graph.close()
        return _timing_result("graph_batch", graph_n, samples, gap)
    for _ in range(int(warmup)):
        packed.enqueue()
    H.sync()
    samples, host = [], []
    for _ in range(reps):
        scrub_buf.fill(SENTINEL_BYTE)
        e0, e1 = H.Event(), H.Event()
        e0.record()
        t0 = time.perf_counter()
        packed.enqueue()
        host.append((time.perf_counter() - t0) * 1000.0)
        e1.record()
        samples.append(e1.ms_since(e0))
    return _timing_result("scrub_eager", 1, samples,
                          {"eager_ms": float(statistics.median(samples)),
                           "host_submit_ms": float(statistics.median(host)),
                           "eager_samples_ms": samples, "host_samples_ms": host})


def _timing_result(mode, graph_n, samples, gap):
    med = float(statistics.median(samples))
    q1, q3 = np.percentile(np.asarray(samples, np.float64), [25.0, 75.0])
    gap_ms = float(gap["eager_ms"] - med) if mode == "graph_batch" else None
    return {
        "timing_mode": mode,
        "graph_n": int(graph_n),
        "ms_med": med,
        "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
        "samples_ms": [float(x) for x in samples],
        "eager_ms_med": float(gap["eager_ms"]),
        "host_submit_ms_per_launch": float(gap["host_submit_ms"]),
        "gap_ms": gap_ms,
        "eager_samples_ms": [float(x) for x in gap["eager_samples_ms"]],
        "host_samples_ms": [float(x) for x in gap["host_samples_ms"]],
    }


def med_iqr(xs):
    med = float(statistics.median(xs))
    q1, q3 = np.percentile(np.asarray(xs, np.float64), [25.0, 75.0])
    return med, float(q1), float(q3), float(q3 - q1)


# ---- identity helpers (M3) -------------------------------------------------------------------------------------
def sha256_file(path):
    return DA.sha256_file(path)


def sha256_array(arr):
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()


def kit_sha256():
    if C is None or getattr(C, "KIT", None) is None:
        return None
    return DA.kit_sha256(Path(C.KIT.dir))


def repo_commit():
    return DA.harness_git_revision()


def input_sha256(seed, spec, q_np, w_np, vis_np, base_np, cand_np, cblk_np,
                 pool_codes_sha256=None, pool_scales_sha256=None):
    h = hashlib.sha256()
    fma_side = spec.get("fma_side_mask")
    flags = int(spec["flags_hip"]) | ((int(fma_side) << DA.FLAG_FMA_SIDE_SHIFT) if fma_side is not None else 0)
    hdr = (f"seed={int(seed)};case={spec['case']};layout={spec['layout']};rows={spec['rows']};"
           f"n={spec['n']};nout={spec['nout']};cbs={spec['cbs']};cs={spec['cs']};"
           f"flags={flags};fma_side_mask={fma_side};pool_codes_sha256={pool_codes_sha256};"
           f"pool_scales_sha256={pool_scales_sha256}")
    h.update(hdr.encode())
    for name, arr in (("q", q_np), ("w", w_np), ("vis", vis_np), ("base", base_np),
                      ("cand", cand_np), ("cblk", cblk_np)):
        if arr is not None:
            a = np.ascontiguousarray(arr)
            h.update(name.encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
    return h.hexdigest()


CSV_COLUMNS = [
    "time", "cell", "case", "order", "variant", "layout", "streams", "rows", "rows_per_stream",
    "context", "context_label", "stream_contexts_json", "hetero", "ratio", "bucket", "n", "nt",
    "nt_dense", "nt_out", "nout", "cs", "cb", "cbs",
    "out_elems", "out_dtype", "vis_min", "vis_max", "base_min", "base_max", "pool_rows",
    "keys", "tmax", "cand", "dead_pad", "cblk_mode", "has_base", "flags_hip",
    "grid_tri", "grid_hip", "triton_fn", "triton_hash16", "triton_variant_hash",
    "fma_side_mask", "triton_consts_json", "error",
    "reps", "graph_n", "warmup", "overlap", "l2_mode", "scrub_bytes",
    "timing_mode",
    "tri_ms_med", "tri_q1", "tri_q3", "tri_iqr", "tri_samples_ms",
    "tri_eager_ms_med", "tri_host_submit_ms_per_launch", "tri_gap_ms", "tri_eager_samples_ms",
    "hip_available", "hip_ms_med", "hip_q1", "hip_q3", "hip_iqr", "hip_samples_ms",
    "hip_eager_ms_med", "hip_host_submit_ms_per_launch", "hip_gap_ms", "hip_eager_samples_ms",
    "speedup", "hsaco_path", "hsaco_sha256", "hsaco_b_path", "hsaco_b_sha256",
    "kit_sha256", "commit", "run_id", "device", "hip_runtime_version",
    "harness_git_revision", "triton_hsaco_sha256",
    "pool_codes_sha256", "pool_scales_sha256",
    "seed", "input_sha256",
    "overwrite_ok", "hip_overwritten_frac", "tmax_overwritten_frac",
    "hip_untouched_ok", "triton_untouched_ok",
    "out_bits_equal", "tmax_bits_equal", "bits_equal", "bits_identical",
    "max_abs_diff_finite", "finite_mismatch", "mask_mismatch", "ok",
]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="gfx1151 decode index microbenchmark: HIP decode kernels vs Triton")
    ap.add_argument("--run-id", default=None,
                    help="run identifier (lead-supplied, else generated); must match the correctness run")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--overlap", type=float, default=0.70,
                    help="fraction of candidate blocks shared by rows of one stream (case d)")
    ap.add_argument("--pad-blocks", type=int, default=0,
                    help="case d: set this many trailing cblk entries to -1 (edge diagnostic; default 0)")
    ap.add_argument("--reps", type=int, default=5, help="interleaved repeats (>=5 required by the task)")
    ap.add_argument("--graph-n", type=int, default=8,
                    help="number of back-to-back launches captured in one HIP graph (per-launch timing)")
    ap.add_argument("--iters", type=int, default=None,
                    help="deprecated alias: if set, overrides --graph-n")
    ap.add_argument("--warmup", type=int, default=1, help="warm-up graph launches per batch")
    ap.add_argument("--hip-first", action="store_true",
                    help="time the HIP kernel before Triton's in each cell (repeated runs alternate it: clock and order effects)")
    ap.add_argument("--scrub", action="store_true",
                    help="write a 64 MB buffer between timed launches (untimed) to approximate cold keys")
    ap.add_argument("--fast-pool", action="store_true",
                    help="generate random FP4 codes/scales directly instead of t_index.make_pool chunks")
    ap.add_argument("--pool-chunk", type=int, default=65536)
    ap.add_argument("--hsaco", default=None, help="override TRI_INDEX_DEC_HSACO (Order A)")
    ap.add_argument("--hsaco-b", default=None,
                    help="second hsaco built with -DTF_INDEX_DEC_ORDER_B (Order B comparison; never gates)")
    ap.add_argument("--run-dir", default=None, help="directory for the CSV (default C.RESULTS)")
    ap.add_argument("--cases", default=None, help="comma list subset of a,b,c,d")
    ap.add_argument("--contexts", default=None, help="comma list context labels (16K,76K,...)")
    ap.add_argument("--layouts", default=None, help="comma list layout names")
    a = ap.parse_args(argv)
    if a.iters is not None:
        a.graph_n = a.iters
    if a.graph_n < 1:
        ap.error("--graph-n/--iters must be >= 1")
    return a


def main(argv=None):
    args = parse_args(argv)
    run_id = DA.normalize_run_id(args.run_id) if args.run_id else DA.new_run_id()
    if args.reps < 5:
        print("warning: --reps < 5 is below the task's >=5 interleaved repeats", flush=True)
    init_gpu_modules()
    C.log_open("x_decode_index")
    rng = np.random.default_rng(args.seed)
    launches, launch_path = load_launches()

    specs = build_cell_specs(overlap=args.overlap, pad_blocks=args.pad_blocks,
                             layouts=LAYOUTS + HALF_LAYOUTS if args.layouts else LAYOUTS)
    if args.cases:
        want = set(args.cases.split(","))
        specs = [s for s in specs if s["case"] in want]
    if args.contexts:
        want = set(args.contexts.split(","))
        specs = [s for s in specs if s["context_label"] in want]
    if args.layouts:
        want = set(args.layouts.split(","))
        specs = [s for s in specs if s["layout"] in want]
    if not specs:
        raise SystemExit("no cells after filters")
    for s in specs:
        try:
            fn, consts = triton_consts_for(launches, s)
            s["triton_fn"], s["triton_consts"] = fn, consts
        except KeyError as e:
            raise SystemExit(str(e))

    npool = max(s["pool_rows"] for s in specs)
    print(f"[x_decode_index] cells={len(specs)} pool_rows={npool} launches={launch_path}", flush=True)

    t_pool0 = time.time()
    if args.fast_pool:
        codes_np, scales_np = make_fast_pool(rng, npool)
    else:
        codes_np, scales_np = build_pool_chunked(npool, chunk=args.pool_chunk)
    pool_codes_sha = sha256_array(codes_np)
    pool_scales_sha = sha256_array(scales_np)
    codes_buf = H.Buf.of(codes_np)
    scales_buf = H.Buf.of(scales_np)
    del codes_np, scales_np
    pool_s = time.time() - t_pool0
    print(f"[x_decode_index] pool built in {pool_s:.1f}s (codes {npool*64} B, scales {npool*4} B)", flush=True)

    hip_handle = DA.load_kernel(args.hsaco, verbose=True)
    hsaco_path_a = str(DA.hsaco_path(args.hsaco))
    hsaco_sha_a = sha256_file(hsaco_path_a) if hip_handle is not None and Path(hsaco_path_a).is_file() else None
    hip_b_handle = None
    hsaco_path_b = None
    hsaco_sha_b = None
    if args.hsaco_b:
        pb = DA.hsaco_path(args.hsaco_b)
        if not pb.is_file():
            raise SystemExit(f"--hsaco-b absent at {pb}")
        hip_b_handle = DA.load_kernel(args.hsaco_b, verbose=False)
        if hip_b_handle is None:
            raise SystemExit(f"--hsaco-b could not be loaded at {pb}")
        hsaco_path_b = str(pb)
        hsaco_sha_b = sha256_file(pb)

    kit_dir = getattr(getattr(C, "KIT", None), "dir", None)
    meta = DA.identity_meta(run_id, hip=H, kit_dir=kit_dir, hsaco_sha256=hsaco_sha_a)
    kit_sha = meta["kit_sha256"] or kit_sha256()
    commit = meta["harness_git_revision"] or repo_commit()
    device = meta["device"]
    hip_rt_version = meta["hip_runtime_version"]
    scrub_buf = H.Buf(64 << 20) if args.scrub else None
    l2_mode = "scrub_64MB" if args.scrub else "warm"
    scrub_bytes = (64 << 20) if args.scrub else 0

    run_dir = Path(args.run_dir) if args.run_dir else C.RESULTS
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "x_decode_index.csv"
    csv_f = open(csv_path, "w", newline="")
    csv_w = csv.DictWriter(csv_f, fieldnames=CSV_COLUMNS)
    csv_w.writeheader()
    csv_f.flush()

    C.gpu_lock()
    load = C.quiet_window("w-decode-idx")
    triton_launched_sha = set()

    def write_row(row):
        row2 = {k: ("" if row.get(k) is None else row.get(k)) for k in CSV_COLUMNS}
        csv_w.writerow(row2)
        csv_f.flush()

    capture = DA.LaunchCapture("x_decode_index")
    for ci, spec in enumerate(specs):
        Rrows = spec["rows"]
        vis_np = spec["vis"].astype(np.int64)
        base_np = spec["base"].astype(np.int64)
        q_np = C.rand_bf16(rng, (Rrows, IH, ID), 0.5)
        w_np = C.rand_bf16(rng, (Rrows, IH), 0.2)
        cand_np = make_cand(vis_np, spec["n"]) if spec["cand"] else None
        cblk_np = (make_cblk(rng, spec["rows_per_stream"], vis_np, spec["n"],
                             overlap=spec["overlap"], pad_blocks=spec["pad_blocks"])
                   if spec["cblk"] else None)
        out_dtype = spec["out_dtype"]
        out_elems = spec["out_elems"]
        out_bytes = Rrows * out_elems * np.dtype(out_dtype).itemsize
        tmax_bytes = Rrows * spec["nt"] * 8 if spec["tmax"] else 8
        bufs = {
            "k": codes_buf, "ks": scales_buf,
            "q": H.Buf.of(q_np), "w": H.Buf.of(w_np),
            "vis": H.Buf.of(vis_np), "base": H.Buf.of(base_np),
            "out": H.Buf(out_bytes), "tmax": H.Buf(tmax_bytes),
        }
        if spec["cand"]:
            bufs["cand"] = H.Buf.of(cand_np)
        if spec["cblk"]:
            bufs["cblk"] = H.Buf.of(cblk_np)

        targs = triton_args_for(spec, bufs)
        consts = spec["triton_consts"]
        fn = spec["triton_fn"]
        try:
            tri_var = C.KIT.find(fn, targs, consts, exact_only=True)
        except KeyError as e:
            raise SystemExit(f"deployed kit lacks the exact Triton variant for {fn} consts {consts}: {e}. "
                             f"Extend the kit as described in x_decode_index.triton_consts_for / RUNBOOK.md")
        tri_file = tri_var.get("file")
        tri_sha256 = None
        if tri_file:
            tp = Path(C.KIT.dir) / tri_file
            if tp.is_file():
                tri_sha256 = DA.sha256_file(tp)
                triton_launched_sha.add(tri_sha256)
        # fma-side mask of the exact Triton variant launched for the comparison (full hash -> fixture table)
        fma_mask = None
        fma_error = None
        try:
            fma_mask = DA.fma_mask_for_variant(fn, tri_var)
            spec["fma_side_mask"] = int(fma_mask)
            spec["triton_variant_hash"] = str(tri_var.get("hash", ""))
        except Exception as e:  # noqa: BLE001 - absent from the table is a FAIL record, never a silent 0
            fma_error = f"Triton variant {fn} {tri_var.get('hash', '')} missing from index_fma_sides.json: {e}"
            spec["fma_side_mask"] = None
            spec["triton_variant_hash"] = str(tri_var.get("hash", ""))
        in_sha = input_sha256(args.seed, spec, q_np, w_np, vis_np, base_np, cand_np, cblk_np,
                              pool_codes_sha256=pool_codes_sha,
                              pool_scales_sha256=pool_scales_sha)
        hip_flags = int(spec["flags_hip"]) | ((int(fma_mask) << DA.FLAG_FMA_SIDE_SHIFT) if fma_mask is not None else 0)
        tri_grid = spec["grid_tri"]
        packed_tri = prepack_triton(C.KIT, tri_var, targs, fn_name=fn)
        packed_tri.grid = tuple(tri_grid)  # grid_tri is the deployed Triton grid (rows, nt_out, 1)

        # ---- launch check on Order A ----
        check = {}
        hip_plan = None
        hip_launch_a = None
        if hip_handle is not None and fma_error is None:
            hip_plan, hip_launch_a = make_hip_launch(hip_handle, spec, bufs, codes_buf, scales_buf,
                                                     capture=capture)
            DA.check_buffer_extents(hip_plan, bufs["out"], bufs["tmax"])
            out_shape = (Rrows, out_elems)
            bufs["out"].fill(SENTINEL_BYTE)
            if spec["tmax"]:
                bufs["tmax"].fill(SENTINEL_BYTE)
            packed_tri.enqueue()
            H.sync()
            tri_raw = bufs["out"].download(out_shape, out_dtype)
            tri_tm = bufs["tmax"].download((Rrows, spec["nt"]), np.int64) if spec["tmax"] else None

            bufs["out"].fill(SENTINEL_BYTE)
            if spec["tmax"]:
                bufs["tmax"].fill(SENTINEL_BYTE)
            hip_launch_a()
            H.sync()
            hip_raw = bufs["out"].download(out_shape, out_dtype)
            hip_tm = bufs["tmax"].download((Rrows, spec["nt"]), np.int64) if spec["tmax"] else None
            check = compare_outputs(spec, vis_np, cblk_np, tri_raw, hip_raw, tri_tm, hip_tm)
            del tri_raw, hip_raw, tri_tm, hip_tm

        # ---- timing: pre-packed graph batches for Triton, Order A HIP and optional Order B HIP ----
        # Re-fill output buffers are irrelevant for timing (kernel overwrites outputs).
        def time_tri():
            return time_kernel_batch(packed_tri, args.graph_n, args.reps, args.warmup, scrub_buf)

        tri_t = None if args.hip_first else time_tri()
        hip_t = None
        if hip_handle is not None and fma_error is None:
            capture.check(hip_plan)
            packed_hip = DA.prepack_plan(hip_plan)
            hip_t = time_kernel_batch(packed_hip, args.graph_n, args.reps, args.warmup, scrub_buf)
        if tri_t is None:
            tri_t = time_tri()
        hip_b_t = None
        hip_b_plan = None
        grid_hip_a = tuple(hip_plan.grid) if hip_plan is not None else None
        grid_hip_b_val = None
        if hip_b_handle is not None and fma_error is None:
            hip_b_plan, hip_b_launch = make_hip_launch(hip_b_handle, spec, bufs, codes_buf, scales_buf,
                                                       capture=capture)
            DA.check_buffer_extents(hip_b_plan, bufs["out"], bufs["tmax"])
            capture.check(hip_b_plan)
            grid_hip_b_val = tuple(hip_b_plan.grid)
            packed_hip_b = DA.prepack_plan(hip_b_plan)
            hip_b_t = time_kernel_batch(packed_hip_b, args.graph_n, args.reps, args.warmup, scrub_buf)
            del packed_hip_b, hip_b_launch, hip_b_plan

        tag = f"{spec['case']}:{spec['variant']}:{spec['layout']}:ctx={spec['context_label']}"
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")

        def make_row(order, hip_timing, hsaco_sha_this, order_ok):
            hip_med = hip_timing["ms_med"] if hip_timing else None
            speedup = (tri_t["ms_med"] / hip_med) if (hip_timing and hip_med > 0) else None
            grid_hip_val = grid_hip_a if order == "A" else grid_hip_b_val
            grid_hip_str = (f"{grid_hip_val[0]},{grid_hip_val[1]},{grid_hip_val[2]}"
                            if grid_hip_val is not None else None)
            row = {
                "time": ts, "cell": spec["case"], "case": spec["case"], "order": order,
                "variant": spec["variant"], "layout": spec["layout"], "streams": spec["streams"],
                "rows": Rrows, "rows_per_stream": "+".join(str(x) for x in spec["rows_per_stream"]),
                "context": spec["context"], "context_label": spec["context_label"],
                "stream_contexts_json": json.dumps(list(spec["stream_contexts"])),
                "hetero": int(spec["hetero"]),
                "ratio": spec["ratio"], "bucket": spec["bucket"], "n": spec["n"],
                "nt": spec["nt"], "nt_dense": spec["nt_dense"], "nt_out": spec["nt_out"],
                "nout": spec["nout"], "cs": spec["cs"], "cb": spec["cb"], "cbs": spec["cbs"],
                "out_elems": out_elems, "out_dtype": str(out_dtype),
                "vis_min": int(vis_np.min()), "vis_max": int(vis_np.max()),
                "base_min": int(base_np.min()), "base_max": int(base_np.max()),
                "pool_rows": spec["pool_rows"],
                "keys": int(spec["keys"]), "tmax": int(spec["tmax"]), "cand": int(spec["cand"]),
                "dead_pad": int(spec["dead_pad"]), "cblk_mode": int(spec["cblk"]),
                "has_base": int(spec["has_base"]), "flags_hip": hip_flags,
                "grid_tri": f"{tri_grid[0]},{tri_grid[1]},{tri_grid[2]}",
                "grid_hip": grid_hip_str,
                "triton_fn": fn, "triton_hash16": tri_var["hash"][:16],
                "triton_variant_hash": str(tri_var.get("hash", "")),
                "fma_side_mask": (int(fma_mask) if fma_mask is not None else None),
                "triton_consts_json": json.dumps(consts, sort_keys=True),
                "error": fma_error or "",
                "reps": args.reps, "graph_n": args.graph_n, "warmup": args.warmup,
                "overlap": spec["overlap"], "l2_mode": l2_mode, "scrub_bytes": scrub_bytes,
                "timing_mode": (hip_timing or tri_t)["timing_mode"],
                "tri_ms_med": tri_t["ms_med"], "tri_q1": tri_t["q1"], "tri_q3": tri_t["q3"],
                "tri_iqr": tri_t["iqr"],
                "tri_samples_ms": ",".join(f"{x:.6g}" for x in tri_t["samples_ms"]),
                "tri_eager_ms_med": tri_t["eager_ms_med"],
                "tri_host_submit_ms_per_launch": tri_t["host_submit_ms_per_launch"],
                "tri_gap_ms": tri_t["gap_ms"],
                "tri_eager_samples_ms": ",".join(f"{x:.6g}" for x in tri_t["eager_samples_ms"]),
                "hip_available": hip_handle is not None,
                "hip_ms_med": hip_med,
                "hip_q1": hip_timing["q1"] if hip_timing else None,
                "hip_q3": hip_timing["q3"] if hip_timing else None,
                "hip_iqr": hip_timing["iqr"] if hip_timing else None,
                "hip_samples_ms": (",".join(f"{x:.6g}" for x in hip_timing["samples_ms"])
                                   if hip_timing else None),
                "hip_eager_ms_med": hip_timing["eager_ms_med"] if hip_timing else None,
                "hip_host_submit_ms_per_launch": hip_timing["host_submit_ms_per_launch"] if hip_timing else None,
                "hip_gap_ms": hip_timing["gap_ms"] if hip_timing else None,
                "hip_eager_samples_ms": (",".join(f"{x:.6g}" for x in hip_timing["eager_samples_ms"])
                                         if hip_timing else None),
                "speedup": speedup, "hsaco_path": str(DA.hsaco_path(args.hsaco)),
                "hsaco_sha256": hsaco_sha_this,
                "hsaco_b_path": hsaco_path_b, "hsaco_b_sha256": hsaco_sha_b,
                "kit_sha256": kit_sha, "commit": commit, "seed": args.seed,
                "run_id": run_id, "device": device, "hip_runtime_version": hip_rt_version,
                "harness_git_revision": commit, "triton_hsaco_sha256": tri_sha256,
                "pool_codes_sha256": pool_codes_sha, "pool_scales_sha256": pool_scales_sha,
                "input_sha256": in_sha,
                "overwrite_ok": check.get("overwrite_ok") if order == "A" else None,
                "hip_overwritten_frac": check.get("hip_overwritten_frac") if order == "A" else None,
                "tmax_overwritten_frac": check.get("tmax_overwritten_frac") if order == "A" else None,
                "hip_untouched_ok": check.get("hip_untouched_ok") if order == "A" else None,
                "triton_untouched_ok": check.get("triton_untouched_ok") if order == "A" else None,
                "out_bits_equal": check.get("out_bits_equal") if order == "A" else None,
                "tmax_bits_equal": check.get("tmax_bits_equal") if order == "A" else None,
                "bits_equal": check.get("bits_equal") if order == "A" else None,
                "bits_identical": (check.get("bits_identical") if order == "A" else None),
                "max_abs_diff_finite": check.get("max_abs_diff_finite") if order == "A" else None,
                "finite_mismatch": check.get("finite_mismatch") if order == "A" else None,
                "mask_mismatch": check.get("mask_mismatch") if order == "A" else None,
                "ok": order_ok,
            }
            if fma_error and order == "A":
                row.update(overwrite_ok=False, bits_identical=False, bits_equal=0.0)
            return row

        row_a_ok = False if fma_error else (bool(check.get("overwrite_ok", False)) if hip_handle is not None else None)
        row_a = make_row("A", hip_t, hsaco_sha_a, row_a_ok)
        write_row(row_a)
        rec = dict(row_a)
        rec.pop("case", None)
        rec.pop("time", None)
        C.record(kernel="x_decode_index", case=tag + ":order=A", **rec)

        if hip_b_handle is not None and fma_error is None:
            row_b = make_row("B", hip_b_t, hsaco_sha_b, None)
            row_b["overwrite_ok"] = None
            row_b["hip_available"] = True
            write_row(row_b)
            rec_b = dict(row_b)
            rec_b.pop("case", None)
            rec_b.pop("time", None)
            C.record(kernel="x_decode_index", case=tag + ":order=B", **rec_b)

        del packed_tri, tri_var, targs, hip_plan, hip_launch_a, hip_t, hip_b_t
        del bufs, q_np, w_np, cand_np, cblk_np, vis_np, base_np
        gc.collect()

    C.record(kernel="x_decode_index", case="setup", ok=None, cells=len(specs), pool_rows=npool,
             pool_s=round(pool_s, 2), hip_available=hip_handle is not None,
             hsaco_path=hsaco_path_a, hsaco_sha256=hsaco_sha_a,
             hsaco_b_path=hsaco_path_b, hsaco_b_sha256=hsaco_sha_b,
             kit_sha256=kit_sha, commit=commit, run_id=run_id, device=device,
             hip_runtime_version=hip_rt_version, harness_git_revision=commit,
             triton_hsaco_sha256=",".join(sorted(triton_launched_sha)),
             pool_codes_sha256=pool_codes_sha, pool_scales_sha256=pool_scales_sha,
             l2_mode=l2_mode, scrub_bytes=scrub_bytes, launches=launch_path, load=load,
             overlap=args.overlap, pad_blocks=args.pad_blocks, reps=args.reps,
             graph_n=args.graph_n, warmup=args.warmup, seed=args.seed, timing_mode="graph_batch")
    csv_f.close()
    if scrub_buf is not None:
        del scrub_buf
    rc = C.done()
    print(f"[x_decode_index] CSV: {csv_path}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
