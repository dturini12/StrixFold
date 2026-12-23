"""GPU correctness test for the prospective decode HIP indexers (`aux.index_dec`,
`tf_ds_aux_index_dec_h32_d128`; `aux.index_dec_cand`, `tf_ds_aux_index_dec_cand_h32_d128`)
against the deployed Triton `_index_score` / `_index_score_cand` and the CPU oracle in
ref_decode.py.

Phase 2 harness fixes (cx2 C1, M1, M2, M5) and cx3 harness fixes (C1, C2, M1, M2, M3):
  * C1: both symbols loaded; every launch goes through `dec_abi.launch_plan` +
    `dec_abi.exec_plan` with `LaunchCapture` assertions (symbol, nt, grid, stride,
    out extent, flags) on every launch (GPU or CPU fake).  Every check record has a
    stable `check_id` and an explicit PASS/FAIL/INCOMPLETE status; any guard kernel error
    or mismatch is FAIL regardless of the read checker; an unavailable/unproven read
    checker or negative control is INCOMPLETE (suite non-zero exit, never PASS).
  * C2: the suite enumerates its own 653 required check ids (`required_check_ids`) and
    `evaluate_suite` requires a unique PASS record for every required id in this run;
    disabled/skipped checks (filters, `--invariance off/auto`, `--targeted off`) ->
    INCOMPLETE.  The analyzer counts actual unique records per required id.
  * M1: run id (`--run-id`, else generated), device, HIP runtime version, kit aot.json
    sha256, every launched Triton hsaco sha256, new hsaco sha256 and harness git revision
    are recorded in receipts; negative-control receipts are per run
    (`negative_control.<run-id>.json`) and loaded FAIL/INCOMPLETE statuses are imported.
  * M2: guard buffers place the logical data end exactly at the PROT_NONE boundary via a
    shifted device pointer, validate .ptr/registration explicitly, run a per-run
    negative-control one-key over-read probe first (`--negative-control`), and include
    candidate invalid-load and mixed-base tight-extent cases.  Canaries remain write checks.
  * M3: test-only offline-built `dec_probe.hsaco` (from dec_probe.hip, never registered)
    runs the same decode16/RegKeySource paths both symbols use and compares raw bf16
    words for all 16 codes x 256 scales against the deployed rule as required check id
    `target:decoder_probe`; the final-score decoder receipts remain complementary.
  * M5: rows 7 and 9-14; a distinguished row rotated through every slot of an 8-row
    group; interleaved/repeated bases with dead/live same-base siblings; non-full
    candidate tile (`nout=80`, padded `cbs`); huge invalid block ids, duplicate and
    unsorted block lists; HIP graph capture/replay with changed base/vis buffers; decoder
    receipts (all 16 codes x 256 scales, one-hot Q +1/-1 and one-hot weights, compared
    with Triton; limitations stated) and head-/dimension-distinct operand fixtures.

Written to be run by the lead in an approved GPU window; it cannot run on the CPU-only
authoring host.  Importing this module on CPU is safe: only numpy, ref_decode and dec_abi
are imported at top level; common/hiprt/t_index are loaded lazily in main().

Run (GPU node, with dec_abi.py in the same directory and TRI_INDEX_DEC_HSACO or
$TRI_WORK/build/aux_index_dec.hsaco set):
  ~/.venvs/triton/bin/python t_hipdecode.py --negative-control --run-id "$RUN_ID" --fast-pool
  ~/.venvs/triton/bin/python t_hipdecode.py --run-id "$RUN_ID" --bound off --invariance full --fast-pool
Use `--list-cells` to inspect the matrix and `--cells`, `--contexts`, `--kinds`,
`--layouts` to filter (filtered runs are INCOMPLETE because required ids are missing).
See evidence/RUNBOOK.md for the window sequence.
"""

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import dec_abi as DA
import ref_decode as R

# ---- production constants (config.zig, tri_index.zig, round.zig) -----------------------------------------------
IH, ID, BN, CB = R.IH, R.ID, R.BN, R.CB
TOPK = R.TOPK
TOPK_FUSED_MAX = R.TOPK_FUSED_MAX
CAND_BLOCKS = R.CAND_BLOCKS
CAND_POOL_KEYS = CAND_BLOCKS * CB
BUCKET_MIN = 1024
SENTINEL_BYTE = R.SENTINEL_BYTE
TAIL_WORDS = 16
SENTINEL_U32 = R.SENTINEL_U32
SENTINEL_U64 = R.SENTINEL_U64

# lazy GPU modules (CPU-importable module)
C = H = TI = None

# ---- current-run receipt identity and explicit check statuses (C1/C2/M1) ---------------------------------------
RUN_ID = None
RUN_META = {}
RUN_RECORDS = []
TRITON_HSACO_SHA = {}          # variant hash16 -> sha256 of the kit hsaco file actually launched
DUMP_DIR = None                # --dump-dir: on any FAIL bit record save an .npz with outputs, tmax, inputs, spec
NEG_PROBE_ID = "triton_one_byte_guard_probe_v1"
STATUSES = ("PASS", "FAIL", "INCOMPLETE")


def status_from_ok(ok):
    return "PASS" if ok is True else ("FAIL" if ok is False else "INCOMPLETE")


def _meta_fields():
    return {k: RUN_META.get(k) for k in ("run_id", "device", "hip_runtime_version", "kit_sha256",
                                         "harness_git_revision", "hsaco_sha256")}


def rec(kernel="aux.index_dec", **kw):
    """Record a receipt with current-run identity fields; keep a run-local copy for status accounting."""
    kw.setdefault("kernel", kernel)
    if "run_id" not in kw:
        kw.update(_meta_fields())
    if "status" not in kw and kw.get("check_id") is not None:
        kw["status"] = status_from_ok(kw.get("ok"))
    RUN_RECORDS.append(dict(kw))
    C.record(**kw)
    return kw


def record_check(check_id, ok, status=None, case=None, **kw):
    """Record one enumerated required check with an explicit PASS / FAIL / INCOMPLETE status."""
    if status is None:
        status = status_from_ok(ok)
    if status not in STATUSES:
        status = "INCOMPLETE" if ok is None else status_from_ok(ok)
    kw.pop("check_id", None)
    kw.pop("ok", None)
    kw.pop("status", None)
    return rec(kernel="aux.index_dec", check_id=check_id, ok=ok, status=status, case=case, **kw)


def record_info(case, **kw):
    """Informational diagnostic (never part of the pass/fail/required-check accounting)."""
    kw.setdefault("ok", None)
    return rec(kernel="aux.index_dec", case=case, status="INFO", **kw)


def triton_variant_sha(var):
    """sha256 of the Triton kit hsaco file for a launched variant, tracked per variant hash16."""
    if not isinstance(var, dict):
        return None
    h = str(var.get("hash", ""))[:16]
    file = var.get("file")
    if not file:
        return TRITON_HSACO_SHA.get(h)
    p = Path(file)
    if not p.is_absolute() and C is not None and getattr(C, "KIT", None) is not None:
        p = Path(C.KIT.dir) / file
    sha = DA.sha256_file(p) if p.is_file() else None
    if h:
        TRITON_HSACO_SHA[h] = sha
    return sha


def triton_hsaco_union():
    vals = sorted(set(v for v in TRITON_HSACO_SHA.values() if v))
    return ",".join(vals)


def triton_fn_for_spec(spec):
    """The deployed Triton symbol a spec's comparison launches."""
    return "_index_score_cand" if spec["kind"] == "cblk" else "_index_score"


def variant_fma_mask(fn_name, var):
    """fma-side mask of the exact Triton variant launched (`var`'s full hash -> index_fma_sides.json).
    Raises KeyError (or FileNotFoundError/ValueError) when the variant is absent from the table: never a silent 0."""
    return DA.fma_mask_for_variant(fn_name, var)


def _dump_slug(name):
    s = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(name))
    return s.strip("_") or "case"


def save_fail_dump(spec, tri_out, hip_out, tri_tm, hip_tm, q, w, vis, base, cand, cblk, slug=None):
    """On --dump-dir, save both outputs, tmax, inputs and spec (the window-1 dump layout) for a FAIL bit record."""
    if DUMP_DIR is None:
        return None
    try:
        d = Path(DUMP_DIR)
        d.mkdir(parents=True, exist_ok=True)
        name = slug or spec.get("id") or spec.get("name") or "case"
        path = d / f"{_dump_slug(name)}.npz"
        def _arr(x):
            return np.asarray(x) if x is not None else np.zeros((0,), dtype=np.float64)
        np.savez(path,
                 tri_out=np.asarray(tri_out),
                 hip_out=np.asarray(hip_out) if hip_out is not None else np.zeros((0,), dtype=np.float64),
                 tri_tm=np.asarray(tri_tm),
                 hip_tm=np.asarray(hip_tm) if hip_tm is not None else np.zeros((0,), dtype=np.float64),
                 q=np.asarray(q), w=np.asarray(w), vis=np.asarray(vis), base=np.asarray(base),
                 cand=_arr(cand), cblk=_arr(cblk),
                 spec=np.array(json.dumps(spec, default=str)))
        return str(path)
    except Exception as e:  # noqa: BLE001 - a dump failure must not hide the bit mismatch
        print(f"[dump] failed to save FAIL dump for {slug or spec.get('name')}: {e}", flush=True)
        return None


def default_cells():
    """The suite's own default cell matrix, independent of any CLI filter."""
    class A:
        cells = contexts = kinds = layouts = None
        include_cap = False
    return build_cells(A())


def required_check_ids():
    """Enumerate stable check ids the full correctness suite requires (never derived from receipts)."""
    ids = []
    for spec in default_cells():
        name = spec.get("id", spec["name"])
        ids.extend([f"cell:{name}:bit", f"cell:{name}:struct", f"cell:{name}:determinism",
                    f"cell:{name}:split"])
        if spec["row_inv"]:
            ids.append(f"cell:{name}:rowinv")
    ids.extend(TARGETED_REQUIRED_IDS)
    return ids


TARGETED_REQUIRED_IDS = (
    "target:fp4_codes_scales_score:bit", "target:fp4_codes_scales_score:struct",
    "target:fp4_codes_scales_keys:bit", "target:fp4_codes_scales_keys:struct",
    "target:special_score:bit", "target:special_score:struct",
    "target:special_keys:bit", "target:special_keys:struct",
    "target:witness_top512:bit", "target:witness_top512:struct",
    "target:witness_top2048:bit", "target:witness_top2048:struct",
    "target:decoder_receipt_score:bit", "target:decoder_receipt_score:struct",
    "target:decoder_receipt_score:summary",
    "target:decoder_receipt_keys:bit", "target:decoder_receipt_keys:struct",
    "target:decoder_receipt_keys:summary",
    "target:head_dim_score:bit", "target:head_dim_score:struct", "target:head_dim_score:fixture",
    "target:head_dim_keys:bit", "target:head_dim_keys:struct", "target:head_dim_keys:fixture",
    "target:row_rotation:bit", "target:row_rotation:struct", "target:row_rotation:rotation",
    "target:interleaved_keys:bit", "target:interleaved_keys:struct", "target:interleaved_keys:siblings",
    "target:interleaved_score:bit", "target:interleaved_score:struct", "target:interleaved_score:siblings",
    "target:graph_replay",
    "target:decoder_probe",
    "memory:negative_control",
    "memory:dense_keys:canary", "memory:dense_keys:guard",
    "memory:candidate_invalid:canary", "memory:candidate_invalid:guard",
    "memory:mixed_keys_deadpad:canary", "memory:mixed_keys_deadpad:guard",
    "memory:mixed_scores:canary", "memory:mixed_scores:guard",
)


def evaluate_suite(records, required_ids, run_id=None):
    """PASS only if every required check id has a unique PASS record in this run; any FAIL -> FAIL,
    missing/INCOMPLETE/disabled required check -> INCOMPLETE.  Counts actual unique check ids."""
    reasons = []
    failed_records = [r for r in records if r.get("ok") is False or r.get("status") == "FAIL"]
    by_id = {}
    for r in records:
        cid = r.get("check_id")
        if not cid or (run_id is not None and r.get("run_id") != run_id):
            continue
        by_id.setdefault(cid, []).append(r)
    passed, failed_ids, incomplete, missing = [], [], [], []
    for cid in required_ids:
        rs = by_id.get(cid)
        if not rs:
            missing.append(cid)
            continue
        if any(r.get("ok") is False or r.get("status") == "FAIL" for r in rs):
            failed_ids.append(cid)
            continue
        if any(r.get("ok") is True and r.get("status") == "PASS" for r in rs) and \
                all(r.get("ok") is True and r.get("status") == "PASS" for r in rs):
            passed.append(cid)
        else:
            incomplete.append(cid)
    if failed_records or failed_ids:
        status = "FAIL"
    elif missing or incomplete:
        status = "INCOMPLETE"
    else:
        status = "PASS"
    if failed_records:
        reasons.append(f"{len(failed_records)} FAIL record(s)")
    if failed_ids:
        reasons.append(f"{len(failed_ids)} required check id(s) FAIL")
    if missing:
        reasons.append(f"{len(missing)} required check id(s) missing/disabled")
    if incomplete:
        reasons.append(f"{len(incomplete)} required check id(s) INCOMPLETE/unproven")
    extra_ids = [cid for cid in by_id if cid not in set(required_ids)]
    return {
        "status": status,
        "ok": status == "PASS",
        "full_matrix": status == "PASS",
        "failures": len(failed_records),
        "reasons": reasons,
        "required_total": len(required_ids),
        "required_passed": len(passed),
        "required_failed": len(failed_ids),
        "required_incomplete": len(incomplete),
        "required_missing": len(missing),
        "missing_ids": missing[:40],
        "incomplete_ids": incomplete[:40],
        "failed_ids": failed_ids[:40],
        "failed_records": [(r.get("check_id") or r.get("case")) for r in failed_records][:20],
        "extra_check_ids": extra_ids[:20],
    }


def init_gpu_modules():
    global C, H, TI
    import common as _c
    import hiprt as _h
    import t_index as _ti
    C, H, TI = _c, _h, _ti


def cdiv(a, b):
    return (a + b - 1) // b


def bucket_for(n, cap=1 << 20):
    b = BUCKET_MIN
    while b < n:
        b *= 2
    return min(b, max(cap, BUCKET_MIN))


def prunes(n, k=TOPK):
    return k > 0 and n > TOPK_FUSED_MAX and cdiv(n, BN) > k


def raw_bits(x):
    """Raw bit words for exact whole-buffer comparisons."""
    x = np.asarray(x)
    if x.dtype == np.int64:
        return x.view(np.uint64)
    if x.dtype == np.float32:
        return x.view(np.uint32)
    if x.dtype == np.int32:
        return x.view(np.uint32)
    return x


def sentinel_for_dtype(dtype):
    """Raw-bit sentinel word (uint32 for fp32 outputs, uint64 for int64 keys/tmax)."""
    return SENTINEL_U64 if np.dtype(dtype) == np.int64 else SENTINEL_U32


def tail_sentinel_ok(arr, dtype):
    """True iff every tail word in `arr` equals the raw-bit sentinel (never compares floats to ints)."""
    return bool(np.all(raw_bits(np.asarray(arr)) == sentinel_for_dtype(dtype)))


# ---- layouts / vis / cell builders -------------------------------------------------------------------------------

LAYOUTS = {
    "solo1": (1,), "solo2": (2,), "solo3": (3,), "solo4": (4,),
    "solo5": (5,), "solo6": (6,), "solo7": (7,), "solo8": (8,),
    "solo9": (9,), "solo10": (10,), "solo11": (11,), "solo12": (12,),
    "solo13": (13,), "solo14": (14,), "solo16": (16,),
    "two_44": (4, 4), "three_222": (2, 2, 2), "four_1111": (1, 1, 1, 1),
    "four_4444": (4, 4, 4, 4), "four_4443": (4, 4, 4, 3),
}
CONTEXTS = [("16K", 16 * 1024), ("76K", 76 * 1024), ("131K", 131 * 1024),
            ("156K", 156 * 1024), ("262K", 262 * 1024), ("312K", 312 * 1024)]
BOUNDARY_BUCKETS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288]


def prod_vis(rps, context, ratio):
    out = []
    for m in rps:
        for i in range(m):
            p = max(0, context - (m - 1 - i))
            out.append(p // ratio)
    return np.asarray(out, dtype=np.int64)


def edge_vis(rows, n):
    pat = [0, 1, 63, 64, 65, 100, 1023, 1024, 4095, 4096, 4097,
           max(0, n - 1), n, max(0, n // 3), max(0, n // 2),
           max(0, ((n + 63) // 64) * 64 - 1), min(n, 960), min(n, 961)]
    out = [max(0, min(int(n), int(pat[r % len(pat)]))) for r in range(rows)]
    return np.asarray(out, dtype=np.int64)


def context_value(context):
    if isinstance(context, str):
        for label, val in CONTEXTS:
            if context == label:
                return val
        return int(context)
    return int(context)


def make_spec(name, kind, layout, context, ratio, n, *, tmax=False, cand=False,
              dead_pad=False, cblk=False, vis=None, cand_stride=None, cand_pattern="live",
              cblk_pattern="prod", cbs=None, nout=None, row_inv=False, edge=False):
    context = context_value(context)
    rps = LAYOUTS[layout]
    rows = sum(rps)
    stream_idx = np.asarray([s for s, m in enumerate(rps) for _ in range(m)], dtype=np.int64)
    if vis is None:
        vis = prod_vis(rps, context, ratio)
    vis = np.asarray([max(0, min(int(n), int(v))) for v in vis], dtype=np.int64)
    if kind == "score":
        keys, tmax, cand, dead_pad, cblk = False, False, False, False, False
        cs = 0
        cbs = 0
        nout = 0
    elif kind == "keys":
        keys, cblk = True, False
        tmax = bool(tmax)
        cand = bool(cand)
        dead_pad = bool(dead_pad)
        if dead_pad and not tmax:
            raise ValueError("dead_pad requires tmax")
        if cand:
            if cand_stride is None:
                if n % CB != 0:
                    raise ValueError("cand mask needs n multiple of cb or explicit stride")
                cand_stride = n // CB
            cs = int(cand_stride)
        else:
            cs = 0
        cbs = 0
        nout = 0
    elif kind == "cblk":
        keys, tmax, cand, dead_pad, cblk = True, False, False, False, True
        cbs = int(CAND_BLOCKS if cbs is None else cbs)
        cs = 0
        nout = int(CAND_BLOCKS * CB if nout is None else nout)
    else:
        raise ValueError(kind)
    nt_abi = cdiv(nout, BN) if cblk else cdiv(n, BN)
    flags = DA.flags_for(keys=keys, tmax=tmax, cand=cand, dead_pad=dead_pad,
                         cblk=cblk, has_base=True)
    return {
        "name": name, "kind": kind, "layout": layout, "rows_per_stream": rps,
        "rows": rows, "stream_idx": stream_idx, "context": int(context), "ratio": int(ratio),
        "n": int(n), "vis": vis, "base": None, "keys": keys, "tmax": tmax,
        "cand": cand, "dead_pad": dead_pad, "cblk": cblk, "cs": cs, "cb": CB,
        "cbs": cbs, "nout": nout, "cand_stride": int(cand_stride) if cand else 0,
        "cand_pattern": cand_pattern, "cblk_pattern": cblk_pattern,
        "nt_abi": int(nt_abi), "nt_alloc": int(cdiv(nout, BN) if cblk else cdiv(n, BN)),
        "cand_np": None, "cblk_np": None,
        "out_elems": int(nout if cblk else n), "out_dtype": np.float32 if kind == "score" else np.int64,
        "grid_tiles": int(nt_abi), "flags": int(flags), "row_inv": row_inv, "edge": edge,
    }


def build_cells(args):
    cells = []

    def add(spec):
        cells.append(spec)

    # A. production contexts x modes x realistic layouts (solo4/6/16, four streams)
    prod_layouts = ["solo4", "solo6", "four_4444"]
    for label, ctx in CONTEXTS:
        bucket = bucket_for(ctx)
        n2 = bucket // 2
        modes = []
        if n2 > TOPK:  # ratio-2 layers; bucket 1024 has idx_all (no score/keys kernel)
            modes.append(dict(kind="keys", n=n2, tmax=(n2 > TOPK_FUSED_MAX),
                              dead_pad=prunes(n2, TOPK), cand=False, ratio=2))
        modes.append(dict(kind="score", n=bucket, ratio=1))
        if bucket <= CAND_POOL_KEYS:
            modes.append(dict(kind="keys", n=bucket, tmax=(bucket > TOPK_FUSED_MAX),
                              cand=True, dead_pad=False, ratio=1, cand_pattern="live"))
        else:
            modes.append(dict(kind="cblk", n=bucket, ratio=1, cblk_pattern="prod"))
        for mode in modes:
            for lay in prod_layouts:
                name = f"ctx_{label}_{mode['kind']}_r{LAYOUTS[lay][0]}x{len(LAYOUTS[lay])}_{lay}"
                if mode["kind"] == "keys" and mode.get("cand"):
                    name += "_cand"
                if mode["kind"] == "keys" and mode.get("dead_pad"):
                    name += "_deadpad"
                add(make_spec(name, mode["kind"], lay, ctx, mode["ratio"], mode["n"],
                              tmax=mode.get("tmax", False), cand=mode.get("cand", False),
                              dead_pad=mode.get("dead_pad", False), cblk=mode["kind"] == "cblk",
                              cand_pattern=mode.get("cand_pattern", "live"),
                              cblk_pattern=mode.get("cblk_pattern", "prod"),
                              row_inv=(lay in ("solo6", "four_4444") and label in ("76K", "312K"))))

    # B. row-count coverage 1,2,3,4,5,6,8,16 and multi-stream bases at 76K (and 16K cand)
    label, ctx = "76K", 76 * 1024
    bucket = bucket_for(ctx)
    row_layouts = ["solo1", "solo2", "solo3", "solo4", "solo5", "solo6", "solo7", "solo8",
                   "solo9", "solo10", "solo11", "solo12", "solo13", "solo14", "solo16",
                   "two_44", "three_222", "four_1111", "four_4444", "four_4443"]
    base_prod = {"solo4", "solo6", "four_4444"}
    for lay in row_layouts:
        if lay in base_prod:
            continue
        add(make_spec(f"rows_{lay}_score_76K", "score", lay, ctx, 1, bucket))
        add(make_spec(f"rows_{lay}_keys_76K", "keys", lay, ctx, 2, bucket // 2,
                      tmax=True, dead_pad=prunes(bucket // 2, TOPK)))
        add(make_spec(f"rows_{lay}_cblk_76K", "cblk", lay, ctx, 1, bucket))
        if lay in ("solo1", "solo8", "four_4444", "four_4443"):
            add(make_spec(f"rows_{lay}_score_16K_cand", "score", lay, "16K", 1, 16384,
                          row_inv=lay == "four_4444"))
    # explicit 16K cand mask rows coverage
    for lay in ("solo1", "solo8", "four_4444", "four_4443"):
        add(make_spec(f"rows_{lay}_cand_16K_cand", "keys", lay, "16K", 1, 16384,
                      tmax=True, cand=True, cand_pattern="live", row_inv=lay == "four_4444"))

    # C. bucket boundaries (contexts not already in the six contexts)
    covered_buckets = {bucket_for(ctx) for _, ctx in CONTEXTS}
    for b in BOUNDARY_BUCKETS:
        if b >= 1024 and b not in covered_buckets:
            if b > TOPK:
                add(make_spec(f"bound_b{b}_score", "score", "solo4", b, 1, b))
            if b // 2 > TOPK:
                n2 = b // 2
                add(make_spec(f"bound_b{b}_keys_r2", "keys", "solo4", b, 2, n2,
                              tmax=(n2 > TOPK_FUSED_MAX), dead_pad=prunes(n2, TOPK)))
            if b <= CAND_POOL_KEYS and b >= 1024:
                add(make_spec(f"bound_b{b}_cand", "keys", "solo4", b, 1, b,
                              tmax=(b > TOPK_FUSED_MAX), cand=True))
            if b > CAND_POOL_KEYS:
                add(make_spec(f"bound_b{b}_cblk", "cblk", "solo4", b, 1, b))

    # D. edge visible counts, partial n, candidate holes/padded stride, cblk -1/past-n
    for lay, ctx, kind, n, kw in [
        ("solo8", "16K", "score", 16384, {}),
        ("four_4444", "16K", "score", 16384, {}),
        ("solo8", "16K", "keys", 8192, dict(tmax=True)),
        ("solo8", "16K", "keys", 16384, dict(tmax=True, cand=True, cand_pattern="holes",
                                            cand_stride=16384 // CB + 16)),
        ("solo8", "76K", "keys", 65536, dict(tmax=True, dead_pad=True)),
        ("solo4", "76K", "keys", 5000, dict(tmax=True)),               # partial n tile, not a bucket
        ("solo4", "76K", "keys", 32769, dict(tmax=True, dead_pad=True)),  # nt=513, partial tile
        ("solo8", "76K", "cblk", 32768, dict(cblk_pattern="edges")),
        ("solo4", "76K", "cblk", 16385, dict(cblk_pattern="edges")),   # partial n past-block slots
        ("solo4", "76K", "cblk", 16384, dict(cblk_pattern="edges")),
        ("solo4", "76K", "cblk", 32768, dict(cblk_pattern="edges", cbs=CAND_BLOCKS + 16)),
        ("four_4444", "76K", "cblk", 32768, dict(cblk_pattern="edges")),
        # M5: non-full candidate tile (nout=80, nt=2, padded cbs=16 > nblk=10)
        ("solo4", "76K", "cblk", 32768, dict(cblk_pattern="prod", nout=80, cbs=16)),
        ("solo4", "76K", "cblk", 32768, dict(cblk_pattern="edges", nout=80, cbs=16)),
        # M5: huge invalid block ids, duplicate and unsorted block lists
        ("solo4", "76K", "cblk", 32768, dict(cblk_pattern="huge")),
        ("four_4444", "76K", "cblk", 32768, dict(cblk_pattern="huge", nout=80, cbs=16)),
        ("solo4", "76K", "cblk", 32768, dict(cblk_pattern="dups")),
    ]:
        add(make_spec(f"edge_{kind}_{n}_{lay}_{ctx}", kind, lay, ctx, 1, n,
                      vis=edge_vis(sum(LAYOUTS[lay]), n), edge=True,
                      row_inv=(lay == "four_4444"), **kw))
    # cand with all-zero row / holes (16K): ensure one explicit padded stride case
    add(make_spec("edge_cand_16384_holes_solo4", "keys", "solo4", "16K", 1, 16384,
                  vis=edge_vis(4, 16384), tmax=True, cand=True, cand_pattern="holes",
                  cand_stride=16384 // CB + 16, edge=True))
    # cand at boundary bucket 16384 with partial visible counts
    add(make_spec("edge_cand_16384_live_four", "keys", "four_4444", "16K", 1, 16384,
                  vis=edge_vis(16, 16384), tmax=True, cand=True, cand_pattern="live", edge=True,
                  row_inv=True))

    # optional non-power-of-two context cap boundary (heavy pool)
    if getattr(args, "include_cap", False):
        add(make_spec("cap_1048527_score_solo4", "score", "solo4", 1048527, 1, 1048527))
        add(make_spec("cap_524263_keys_solo4", "keys", "solo4", 524263, 2, 524263,
                      tmax=True, dead_pad=prunes(524263, TOPK)))
        add(make_spec("cap_1048527_cblk_solo4", "cblk", "solo4", 1048527, 1, 1048527))

    # stable unique cell ids (some edge specs share a display name); assigned before any CLI filter
    seen = {}
    for s in cells:
        base = s["name"]
        k = seen.get(base, 0) + 1
        seen[base] = k
        s["id"] = base if k == 1 else f"{base}#{k}"

    # filters
    if args.cells:
        want = [x.strip() for x in args.cells.split(",") if x.strip()]
        cells = [s for s in cells if any(w in s["name"] for w in want)]
    if args.contexts:
        want = set(x.strip() for x in args.contexts.split(","))
        cells = [s for s in cells
                 if (s["name"].split("_")[1] in want) or (s["edge"] and "edge" in want) or
                 (s["name"].startswith("bound") and "boundary" in want)]
    if args.kinds:
        want = set(x.strip() for x in args.kinds.split(","))
        cells = [s for s in cells if s["kind"] in want]
    if args.layouts:
        want = set(x.strip() for x in args.layouts.split(","))
        cells = [s for s in cells if s["layout"] in want]
    return cells


# ---- input generation / buffer upload ----------------------------------------------------------------------------

class InputBufs:
    def __init__(self, q, w, vis, base, cand=None, cblk=None):
        self.q = H.Buf.of(q)
        self.w = H.Buf.of(w)
        self.vis = H.Buf.of(vis)
        self.base = H.Buf.of(base)
        self.cand = H.Buf.of(cand) if cand is not None else None
        self.cblk = H.Buf.of(cblk) if cblk is not None else None
        self.keep = [self.q, self.w, self.vis, self.base]
        if self.cand is not None:
            self.keep.append(self.cand)
        if self.cblk is not None:
            self.keep.append(self.cblk)


def make_cand(spec, rng):
    rows = spec["rows"]
    n = spec["n"]
    cs = spec["cand_stride"]
    cand = np.zeros((rows, cs), dtype=np.uint8)
    nb_all = n // CB
    for r in range(rows):
        live_nb = min(nb_all, max(0, cdiv(int(spec["vis"][r]), CB)))
        if spec["cand_pattern"] == "live":
            if live_nb > 0:
                cand[r, :live_nb] = 1
        else:  # holes: random blocks inside the visible range, some rows all zero
            if r == 2 and rows >= 3:
                continue                     # all-zero candidate row
            if live_nb > 0:
                mask = rng.random(live_nb) < 0.6
                # ensure newest block (containing vis-1) is often kept as candFast does
                if r % 2 == 0 and live_nb > 0:
                    mask[-1] = True
                cand[r, :live_nb] = mask.astype(np.uint8)
    return cand


def make_cblk(spec, rng):
    """Block lists for cblk mode.  Supports prod, edges, dups (duplicate/unsorted valid
    blocks), huge (huge invalid ids: -2, INT32_MIN, INT32_MAX, 1<<30, nb_all+k, plus padded
    entries beyond nblk=nout/8) and non-full tiles (nout=80 with padded cbs=16)."""
    rows = spec["rows"]
    n = spec["n"]
    cbs = spec["cbs"]
    nblk = cdiv(spec["nout"], CB)
    slot = min(cbs, nblk)                 # entries j<nout use only the first nblk blocks
    nb_all = cdiv(n, CB)
    vis = spec["vis"]
    pat = spec["cblk_pattern"]
    cblk = np.full((rows, cbs), -1, dtype=np.int32)
    huge_invalid = [-1, -2, -2147483648, 2147483647, 1 << 30, 0x7FFFFFFD]
    for r in range(rows):
        if pat == "prod":
            nvis = min(nb_all, max(0, cdiv(int(vis[r]), CB)))
            if nvis == 0:
                continue
            k = min(slot, nb_all)
            blocks = np.sort(rng.choice(nvis if nvis >= k else nb_all, k, replace=False)).astype(np.int32)
            cblk[r, :k] = blocks
        elif pat == "dups":
            nvis = min(nb_all, max(1, cdiv(int(vis[r]), CB)))
            base = rng.choice(nvis, min(max(1, slot // 2), nvis), replace=False).astype(np.int32)
            reps = np.resize(base, slot).astype(np.int32) if base.size else np.full(slot, -1, np.int32)
            take = min(slot, max(1, int(round(0.75 * slot))))
            vals = reps[:take].copy()
            rng.shuffle(vals)
            if take > 1 and not any(int(vals[i]) > int(vals[i + 1]) for i in range(take - 1)):
                vals = vals[::-1].copy()
            cblk[r, :take] = vals
        elif pat == "huge":
            nvis = min(nb_all, max(1, cdiv(int(vis[r]), CB)))
            valid = rng.choice(nvis, min(4, nvis), replace=False).astype(np.int64)
            valid_pool = [int(v) for v in valid]
            invalid = huge_invalid + [nb_all, nb_all + 3, nb_all + 7]
            seq = []
            while len(seq) < slot:
                seq.append(valid_pool[len(seq) % len(valid_pool)])
                if len(seq) < slot:
                    seq.append(valid_pool[(len(seq) + 1) % len(valid_pool)])   # duplicate valid id
                if len(seq) < slot:
                    seq.append(int(invalid[(r + len(seq)) % len(invalid)]))
                if len(seq) < slot:
                    seq.append(-1)
                if len(seq) < slot:
                    seq.append(int(invalid[(r + 3 * len(seq)) % len(invalid)]))
            cblk[r, :slot] = np.asarray(seq[:slot], dtype=np.int64).astype(np.int32)
            if cbs > slot:
                # padded cbs entries beyond nblk: huge invalid ids must never be read
                pad = [int(invalid[(r + i) % len(invalid)]) for i in range(cbs - slot)]
                cblk[r, slot:] = np.asarray(pad, dtype=np.int64).astype(np.int32)
        else:
            kind = r % 5
            if kind == 0:
                pass                          # all -1
            elif kind == 1:
                nvis = min(nb_all, max(1, cdiv(int(vis[r]), CB)))
                take = min(max(0, slot - 6), nvis)
                blocks = np.sort(rng.choice(nvis, take, replace=False)) if take > 0 else np.array([], np.int64)
                cblk[r, :take] = blocks.astype(np.int32)
                cblk[r, take] = -1
                cblk[r, take + 1] = nb_all
                cblk[r, take + 2] = nb_all + 1
                cblk[r, take + 3] = nb_all - 1
                cblk[r, take + 4] = -1
                cblk[r, take + 5] = min(nb_all - 1, nvis)
            elif kind == 2:
                nbv = min(max(0, slot - 4), nb_all)
                blocks = np.sort(rng.choice(nb_all, nbv, replace=False)) if nbv > 0 else np.array([], np.int64)
                cblk[r, :len(blocks)] = blocks.astype(np.int32)
                cblk[r, len(blocks)] = -1
                cblk[r, len(blocks) + 1] = nb_all
                cblk[r, len(blocks) + 2] = nb_all + 3
            elif kind == 3:
                if nb_all > 0:
                    k = min(slot, nb_all)
                    blocks = rng.choice(nb_all, k, replace=False).astype(np.int32)
                    cblk[r, :k] = blocks
            else:
                if slot >= 6:
                    if n % CB != 0:
                        cblk[r, 0] = nb_all - 1
                    cblk[r, 1] = nb_all
                    cblk[r, 2] = -1
                    nvis = min(nb_all, max(1, cdiv(int(vis[r]), CB)))
                    cblk[r, 3] = 0
                    cblk[r, 4] = min(nblk - 1, max(0, nvis - 1))
                    cblk[r, 5] = min(nb_all - 1, max(0, nvis))
    return cblk


def gen_inputs(spec, rng):
    rows = spec["rows"]
    n = spec["n"]
    q = C.rand_bf16(rng, (rows, IH, ID), 0.5)
    w = C.rand_bf16(rng, (rows, IH), 0.2)
    cand = make_cand(spec, rng) if spec["cand"] else None
    cblk = make_cblk(spec, rng) if spec["cblk"] else None
    spec["_cand_np"] = cand
    spec["_cblk_np"] = cblk
    return q, w, spec["vis"], spec["base"], cand, cblk


# ---- Triton and HIP launch wrappers ------------------------------------------------------------------------------

def _addr(x):
    return int(x.ptr if hasattr(x, "ptr") else x)


def P(buf, ty):
    return H.Ptr(buf.ptr, ty, buf)


def ptr_arg(x, ty):
    return H.Ptr(_addr(x), ty, x if hasattr(x, "ptr") else None)


def triton_args_consts(spec, ibufs, out_buf, tmax_buf, k_ptr, ks_ptr, rows):
    n = spec["n"]
    if spec["kind"] == "cblk":
        nout = spec["nout"]
        args = dict(
            Q=P(ibufs.q, "*bf16"), K=ptr_arg(k_ptr, "*u8"), KS=ptr_arg(ks_ptr, "*u8"),
            Wt=P(ibufs.w, "*bf16"), VIS=P(ibufs.vis, "*i64"), OUT=P(out_buf, "*i64"),
            n=int(n), nout=int(nout), KB=P(ibufs.base, "*i64"),
            CBLK=P(ibufs.cblk, "*i32"), cbs=int(spec["cbs"]))
        consts = dict(IH=IH, ID=ID, BN=BN, PACKED=True, HAS_BASE=True, CB=CB, PDL=True)
        fn, grid = "_index_score_cand", (rows, cdiv(nout, BN), 1)
        return fn, grid, args, consts
    nt = spec["nt_abi"]
    out_ty = "*i64" if spec["keys"] else "*fp32"
    tm_ty = "*i64" if (spec["tmax"] and spec["keys"]) else out_ty
    args = dict(
        Q=P(ibufs.q, "*bf16"), K=ptr_arg(k_ptr, "*u8"), KS=ptr_arg(ks_ptr, "*u8"),
        Wt=P(ibufs.w, "*bf16"), VIS=P(ibufs.vis, "*i64"), OUT=P(out_buf, out_ty),
        n=int(n), KB=P(ibufs.base, "*i64"),
        CAND=P(ibufs.cand, "*u8") if spec["cand"] else P(ibufs.vis, "*i64"),
        cs=int(spec["cs"]),
        TMAX=P(tmax_buf, "*i64") if (spec["tmax"] and spec["keys"]) else P(out_buf, out_ty),
        nt=int(nt))
    consts = dict(IH=IH, ID=ID, BN=BN, PACKED=True, HAS_BASE=True, PDL=True,
                  HAS_CAND=bool(spec["cand"]), CB=CB, KEYS=bool(spec["keys"]),
                  HAS_TMAX=bool(spec["tmax"] and spec["keys"]), SKIP_DEAD=True,
                  DEAD_PAD=bool(spec["dead_pad"]))
    return "_index_score", (rows, nt, 1), args, consts


def triton_launch(spec, ibufs, out_buf, tmax_buf, k_ptr, ks_ptr, rows=None):
    rows = spec["rows"] if rows is None else rows
    fn, grid, args, consts = triton_args_consts(spec, ibufs, out_buf, tmax_buf, k_ptr, ks_ptr, rows)
    var = C.KIT.find(fn, args, consts, exact_only=True)
    C.KIT.run(fn, grid, args, consts, variant=var)
    triton_variant_sha(var)
    return var


def hip_launch(ctx, spec, ibufs, out_buf, tmax_buf, k_ptr, ks_ptr, splits=None, rows=None):
    """Launch HIP through the single dec_abi mode->launch path (C1) with capture assertions."""
    rows = spec["rows"] if rows is None else rows
    cand_ptr = ibufs.cand.ptr if spec["cand"] else ibufs.vis.ptr
    cblk_ptr = ibufs.cblk.ptr if spec["cblk"] else ibufs.vis.ptr
    fma_side = spec.get("fma_side_mask", 0)
    if fma_side is None:
        raise ValueError("fma-side mask unresolved: the launched Triton variant is missing from index_fma_sides.json")
    plan = DA.launch_plan(
        ctx.handle, q=ibufs.q.ptr, k=_addr(k_ptr), ks=_addr(ks_ptr), w=ibufs.w.ptr,
        vis=ibufs.vis.ptr, base=ibufs.base.ptr, out=out_buf.ptr, tmax=tmax_buf.ptr,
        cand=cand_ptr, cblk=cblk_ptr, rows=rows, n=spec["n"],
        flags=DA.with_fma_side(spec["flags"], fma_side),
        cs=spec["cs"], cb=spec["cb"], cbs=spec["cbs"],
        nout=spec["nout"] if spec["kind"] == "cblk" else 0, splits=splits)
    DA.check_buffer_extents(plan, out_buf, tmax_buf)
    DA.exec_plan(plan, launcher=getattr(ctx, "launcher", None),
                 capture=getattr(ctx, "capture", None))
    return plan


# ---- output allocation / expected masks / structural checks -------------------------------------------------------

def expected_out_mask(spec):
    rows = spec["rows"]
    if spec["kind"] == "cblk":
        return np.ones((rows, spec["nout"]), dtype=bool)
    n = spec["n"]
    if spec["kind"] == "score" or not spec["dead_pad"]:
        return np.ones((rows, n), dtype=bool)
    vis = spec["vis"]
    nt = cdiv(n, BN)
    live = (np.arange(nt, dtype=np.int64)[None, :] * BN) < vis[:, None]
    return live[:, np.arange(n, dtype=np.int64) // BN]


def expected_tmax_mask(spec):
    rows = spec["rows"]
    if spec["kind"] == "cblk":
        return np.zeros((rows, spec["nt_alloc"]), dtype=bool)
    if spec["tmax"]:
        return np.ones((rows, spec["nt_alloc"]), dtype=bool)
    return np.zeros((rows, spec["nt_alloc"]), dtype=bool)


def cblk_valid_t(spec, cblk_np, rows_subset=None):
    if rows_subset is not None:
        cb_arr = cblk_np[list(rows_subset)]
        vis = spec["vis"][list(rows_subset)]
    else:
        cb_arr = cblk_np
        vis = spec["vis"]
    rows = cb_arr.shape[0]
    n = spec["n"]
    nout = spec["nout"]
    j = np.arange(nout, dtype=np.int64)
    blk = cb_arr[:, (j // CB)].astype(np.int64)
    t = blk * CB + (j % CB)[None, :]
    ok = (blk >= 0) & (t < n)
    return ok, t, vis


def structural_check(spec, hip_out2d, hip_tmax2d, cblk_np=None):
    """Exact masks, key index bits, tile maxima, PAD values and masked -inf keys."""
    kind = spec["kind"]
    rows = spec["rows"]
    n = spec["n"]
    vis = spec["vis"]
    t = np.arange(n, dtype=np.int64)
    neg_inf = np.float32(-np.inf)
    if kind == "score":
        got = hip_out2d.view(np.float32)
        masked = t[None, :] >= vis[:, None]
        if spec["cand"]:
            masked |= (spec["_cand_np"][:, t // CB] == 0)
        ok = bool(np.all(raw_bits(got[masked]) == raw_bits(neg_inf)))
        return ok, {"masked_inf_ok": ok}
    if kind in ("keys", "cand"):
        out_mask = expected_out_mask(spec)
        keys = hip_out2d
        low = (keys.astype(np.uint64) & np.uint64(0xFFFFFFFF))
        idx_want = ((np.uint64(0xFFFFFFFF) - t.astype(np.uint64)) & np.uint64(0xFFFFFFFF))[None, :]
        idx_ok = bool(np.all(low[out_mask] == np.broadcast_to(idx_want, (rows, n))[out_mask]))
        notpad = bool(np.all(keys[out_mask] != R.PAD))
        masked = t[None, :] >= vis[:, None]
        if spec["cand"]:
            masked |= (spec["_cand_np"][:, t // CB] == 0)
        masked &= out_mask
        neg_ok = True
        if np.any(masked):
            tt = np.broadcast_to(t[None, :], (rows, n))[masked]
            neg_ok = bool(np.all(keys[masked] == R.score_key(np.full(tt.size, neg_inf), tt)))
        tm_ok = True
        if spec["tmax"]:
            nt = spec["nt_alloc"]
            want = np.empty((rows, nt), dtype=np.int64)
            for b in range(nt):
                lo = b * BN
                hi = min(n, (b + 1) * BN)
                want[:, b] = np.where(out_mask[:, lo:hi], keys[:, lo:hi], R.PAD).max(axis=1)
            tm_ok = bool(np.array_equal(hip_tmax2d, want))
        ok = idx_ok and notpad and neg_ok and tm_ok
        return ok, {"idx_ok": idx_ok, "notpad": notpad, "masked_neg_inf_ok": neg_ok, "tmax_ok": tm_ok}
    if kind == "cblk":
        keys = hip_out2d
        ok, tt, _ = cblk_valid_t(spec, cblk_np)
        pad_ok = bool(np.all(keys[~ok] == R.PAD))
        tt_safe = np.where(ok, tt, 0)
        low = (keys.astype(np.uint64) & np.uint64(0xFFFFFFFF))
        want_low = ((np.uint64(0xFFFFFFFF) - tt_safe.astype(np.uint64)) & np.uint64(0xFFFFFFFF))
        idx_ok = bool(np.all(low[ok] == want_low[ok]))
        notpad = bool(np.all(keys[ok] != R.PAD))
        invis = ok & (tt >= vis[:, None])
        neg_ok = True
        if np.any(invis):
            neg_ok = bool(np.all(keys[invis] == R.score_key(np.full(int(invis.sum()), neg_inf), tt[invis])))
        all_ok = pad_ok and idx_ok and notpad and neg_ok
        return all_ok, {"pad_ok": pad_ok, "idx_ok": idx_ok, "notpad": notpad, "invisible_neg_inf_ok": neg_ok}
    raise ValueError(kind)


# ---- FP64 reference for the BOUND gate ---------------------------------------------------------------------------

def fp64_ref_subset(spec, q_np, w_np, codes_np, scales_np, rows_sub):
    rows_sub = list(rows_sub)
    n = spec["n"]
    ref = np.full((len(rows_sub), n), -np.inf, dtype=np.float64)
    bnd = np.zeros((len(rows_sub), n), dtype=np.float64)
    for ii, r in enumerate(rows_sub):
        v = min(int(spec["vis"][r]), n)
        if v <= 0:
            continue
        base = int(spec["base"][r])
        q64 = R.bf16_bits_to_f32(q_np[r]).astype(np.float64)
        w64 = R.bf16_bits_to_f32(w_np[r]).astype(np.float64)
        chunk = 32768
        for off in range(0, v, chunk):
            m = min(chunk, v - off)
            kf = R.decode_keys_bf16(codes_np[base + off:base + off + m],
                                    scales_np[base + off:base + off + m])
            k64 = kf.astype(np.float64)
            d = q64 @ k64.T
            ad = np.abs(q64) @ np.abs(k64).T
            terms = np.maximum(d, 0.0) * w64[:, None]
            ref[ii, off:off + m] = terms.sum(0)
            bnd[ii, off:off + m] = (
                (np.abs(w64)[:, None] * C.gamma(ID) * ad).sum(0)
                + C.gamma(IH + 2) * np.abs(terms).sum(0))
    if spec["cand"]:
        cand = spec["_cand_np"][rows_sub]
        t = np.arange(n, dtype=np.int64)
        keep = cand[:, t // CB] != 0
        ref = np.where(keep, ref, -np.inf)
        bnd = np.where(keep, bnd, 0.0)
    return ref, bnd


def bound_rows(spec, bound_mode):
    rows = spec["rows"]
    if bound_mode == "off":
        return []
    if bound_mode == "full":
        return list(range(rows))
    # auto: full for small n or few rows; otherwise one row per stream
    if spec["n"] <= 16384 or rows <= 4:
        return list(range(rows))
    starts = []
    off = 0
    for m in spec["rows_per_stream"]:
        starts.append(off)
        off += m
    return sorted(set(starts))


def bound_check(spec, q_np, w_np, codes_np, scales_np, hip_out_flat, cblk_np, bound_mode):
    rows_sub = bound_rows(spec, bound_mode)
    if not rows_sub:
        return
    ref, bnd = fp64_ref_subset(spec, q_np, w_np, codes_np, scales_np, rows_sub)
    kind = spec["kind"]
    rows = spec["rows"]
    n = spec["n"]
    tag = f"{spec['name']} FP64 bound(rows={len(rows_sub)}/{rows})"
    if kind == "score":
        got = hip_out_flat[:rows * spec["out_elems"]].reshape(rows, spec["out_elems"])[rows_sub]
        got = got.view(np.float32).astype(np.float64)
        TI.check_scores("aux.index_dec", tag, got, ref, bnd)
        return
    if kind in ("keys", "cand"):
        raw = hip_out_flat[:rows * spec["out_elems"]].reshape(rows, spec["out_elems"])[rows_sub]
        got_s, _ = TI.scores_of_keys(raw)
        live = expected_out_mask(spec)[rows_sub]
        got_cmp = np.where(live, got_s, -np.inf)
        ref_cmp = np.where(live, ref, -np.inf)
        TI.check_scores("aux.index_dec", tag, got_cmp, ref_cmp, bnd)
        return
    if kind == "cblk":
        raw = hip_out_flat[:rows * spec["out_elems"]].reshape(rows, spec["out_elems"])[rows_sub]
        got_s, _ = TI.scores_of_keys(raw)
        ok, tt, _ = cblk_valid_t(spec, cblk_np, rows_sub)
        safe_t = np.where(ok, np.clip(tt, 0, n - 1), 0)
        refp = np.where(ok, np.take_along_axis(ref, safe_t, axis=1), -np.inf)
        bndp = np.where(ok, np.take_along_axis(bnd, safe_t, axis=1), 0.0)
        got_cmp = np.where(ok, got_s, -np.inf)
        TI.check_scores("aux.index_dec", tag, got_cmp, refp, bndp)


# ---- near-tie diagnostics ----------------------------------------------------------------------------------------

def near_tie_diag(spec, tri_out2d, hip_out2d, cblk_np):
    kind = spec["kind"]
    n = spec["n"]
    rows = spec["rows"]
    vis = spec["vis"]
    t = np.arange(n, dtype=np.int64)
    if kind == "score":
        ts = tri_out2d.view(np.float32)
        hs = hip_out2d.view(np.float32)
        diff = raw_bits(ts) != raw_bits(hs)
        fin = np.isfinite(ts) & np.isfinite(hs)
        max_abs = float(np.max(np.abs(ts[fin].astype(np.float64) - hs[fin].astype(np.float64)))) if fin.any() else 0.0
        kt = R.score_key(ts, t[None, :])
        kh = R.score_key(hs, t[None, :])
        td = R.top512_diff(kh, kt, vis, TOPK)
        cb_sym = cb_flips = cf_diff = 0
        if n > CAND_POOL_KEYS:
            c_t, _ = R.ref_candidate_blocks(ts, vis, cb=CB, k=CAND_BLOCKS, n=n)
            c_h, _ = R.ref_candidate_blocks(hs, vis, cb=CB, k=CAND_BLOCKS, n=n)
            dd = R.candidate_block_diff(c_h, c_t)
            cb_sym, cb_flips = dd["symdiff_total"], dd["rows_with_diff"]
        elif n % CB == 0:
            mt = R.ref_cand_fast(ts, vis, n // CB)
            mh = R.ref_cand_fast(hs, vis, n // CB)
            cf_diff = int(np.sum(mt != mh))
        return dict(score_bit_diff=int(diff.sum()), score_bit_diff_rows=int(diff.any(1).sum()),
                    max_abs_finite=max_abs, top512_symdiff=td["symdiff_total"],
                    top512_rows_flip=td["rows_with_diff"], cand_block_symdiff=cb_sym,
                    cand_block_rows_flip=cb_flips, cand_fast_mask_diff=cf_diff)
    if kind in ("keys", "cand"):
        out_mask = expected_out_mask(spec)
        kt, kh = tri_out2d, hip_out2d
        diff = (raw_bits(kt) != raw_bits(kh)) & out_mask
        kt_sel = np.where(out_mask, kt, R.PAD)
        kh_sel = np.where(out_mask, kh, R.PAD)
        td = R.top512_diff(kh_sel, kt_sel, vis, TOPK)
        st, _ = TI.scores_of_keys(kt)
        sh, _ = TI.scores_of_keys(kh)
        finite = out_mask & np.isfinite(st) & np.isfinite(sh)
        max_abs = float(np.max(np.abs(sh[finite] - st[finite]))) if finite.any() else 0.0
        return dict(score_bit_diff=int(diff.sum()), score_bit_diff_rows=int(diff.any(1).sum()),
                    max_abs_finite=max_abs, top512_symdiff=td["symdiff_total"],
                    top512_rows_flip=td["rows_with_diff"], cand_block_symdiff=0,
                    cand_block_rows_flip=0, cand_fast_mask_diff=0)
    if kind == "cblk":
        kt, kh = tri_out2d, hip_out2d
        diff = raw_bits(kt) != raw_bits(kh)
        td = R.top512_diff(kh, kt, vis, TOPK)
        st, _ = TI.scores_of_keys(kt)
        sh, _ = TI.scores_of_keys(kh)
        ok, _, _ = cblk_valid_t(spec, cblk_np)
        finite = ok & np.isfinite(st) & np.isfinite(sh)
        max_abs = float(np.max(np.abs(sh[finite] - st[finite]))) if finite.any() else 0.0
        return dict(score_bit_diff=int(diff.sum()), score_bit_diff_rows=int(diff.any(1).sum()),
                    max_abs_finite=max_abs, top512_symdiff=td["symdiff_total"],
                    top512_rows_flip=td["rows_with_diff"], cand_block_symdiff=0,
                    cand_block_rows_flip=0, cand_fast_mask_diff=0)
    return {}


# ---- invariance helpers ------------------------------------------------------------------------------------------

def download_full(buf, n_words, dtype):
    H.sync()
    return buf.download((n_words,), dtype)


def run_hip_fresh(ctx, spec, ibufs, k_ptr, ks_ptr, splits=None, rows=None):
    rows = spec["rows"] if rows is None else rows
    itemsize = np.dtype(spec["out_dtype"]).itemsize
    out_words = rows * spec["out_elems"] + TAIL_WORDS
    tm_words = rows * spec["nt_alloc"] + TAIL_WORDS
    out_b = H.Buf(out_words * itemsize)
    tm_b = H.Buf(tm_words * 8)
    out_b.fill(SENTINEL_BYTE)
    tm_b.fill(SENTINEL_BYTE)
    hip_launch(ctx, spec, ibufs, out_b, tm_b, k_ptr, ks_ptr, splits=splits, rows=rows)
    out = download_full(out_b, out_words, spec["out_dtype"])
    tm = download_full(tm_b, tm_words, np.int64)
    del out_b, tm_b
    return out, tm


def row_invariance_check(ctx, spec, inputs, ibufs, k_ptr, ks_ptr, full_out_flat, full_tm_flat):
    q, w, vis, base, cand, cblk = inputs
    rows = spec["rows"]
    out_elems = spec["out_elems"]
    nt_alloc = spec["nt_alloc"]
    out_dtype = spec["out_dtype"]
    full_out2d = full_out_flat[:rows * out_elems].reshape(rows, out_elems)
    full_tm2d = full_tm_flat[:rows * nt_alloc].reshape(rows, nt_alloc)
    starts = []
    off = 0
    for m in spec["rows_per_stream"]:
        starts.append(off)
        off += m
    test_rows = sorted(set([0, rows // 2, rows - 1] + starts + [s + m - 1 for s, m in zip(starts, spec["rows_per_stream"])]))
    ok = True
    # permutation: reverse row order, so rows move groups and mix with other streams' rows
    perm = np.arange(rows)[::-1]
    inv = np.empty(rows, dtype=np.int64)
    inv[perm] = np.arange(rows)
    ib_perm = InputBufs(q[perm], w[perm], vis[perm], base[perm],
                        cand[perm] if cand is not None else None,
                        cblk[perm] if cblk is not None else None)
    p_out, p_tm = run_hip_fresh(ctx, spec, ib_perm, k_ptr, ks_ptr)
    p_out2d = p_out[:rows * out_elems].reshape(rows, out_elems)
    p_tm2d = p_tm[:rows * nt_alloc].reshape(rows, nt_alloc)
    perm_tail_ok = (tail_sentinel_ok(p_out[rows * out_elems:], out_dtype) and
                    tail_sentinel_ok(p_tm[rows * nt_alloc:], np.int64))
    if not perm_tail_ok:
        ok = False
        print(f"[row-inv] perm tail sentinel mismatch in {spec['name']} "
              f"(out={tail_sentinel_ok(p_out[rows * out_elems:], out_dtype)}, "
              f"tmax={tail_sentinel_ok(p_tm[rows * nt_alloc:], np.int64)})")
    for r in test_rows:
        p = int(inv[r])
        if not np.array_equal(raw_bits(p_out2d[p]), raw_bits(full_out2d[r])):
            ok = False
            print(f"[row-inv] out mismatch row {r} perm pos {p} in {spec['name']}")
        if not np.array_equal(raw_bits(p_tm2d[p]), raw_bits(full_tm2d[r])):
            ok = False
            print(f"[row-inv] tmax mismatch row {r} perm pos {p} in {spec['name']}")
        # row alone (rows=1)
        ib_one = InputBufs(q[r:r + 1], w[r:r + 1], vis[r:r + 1], base[r:r + 1],
                           cand[r:r + 1] if cand is not None else None,
                           cblk[r:r + 1] if cblk is not None else None)
        o_out, o_tm = run_hip_fresh(ctx, spec, ib_one, k_ptr, ks_ptr, rows=1)
        o_out2d = o_out[:out_elems].reshape(1, out_elems)
        o_tm2d = o_tm[:nt_alloc].reshape(1, nt_alloc)
        alone_out_tail = tail_sentinel_ok(o_out[out_elems:], out_dtype)
        alone_tm_tail = tail_sentinel_ok(o_tm[nt_alloc:], np.int64)
        if not np.array_equal(raw_bits(o_out2d[0]), raw_bits(full_out2d[r])):
            ok = False
            print(f"[row-inv] alone out mismatch row {r} in {spec['name']}")
        if not np.array_equal(raw_bits(o_tm2d[0]), raw_bits(full_tm2d[r])):
            ok = False
            print(f"[row-inv] alone tmax mismatch row {r} in {spec['name']}")
        if not alone_out_tail:
            ok = False
            print(f"[row-inv] alone out tail sentinel mismatch row {r} in {spec['name']}")
        if not alone_tm_tail:
            ok = False
            print(f"[row-inv] alone tmax tail sentinel mismatch row {r} in {spec['name']}")
        del ib_one, o_out, o_tm
    del ib_perm, p_out, p_tm
    return ok


# ---- targeted GPU arithmetic / memory-safety cases ---------------------------------------------------------------

def make_spec_custom(name, kind, rows, n, vis, base, *, keys=False, tmax=False, cand=False,
                     dead_pad=False, cblk=False, cs=0, cbs=0, nout=0):
    nt_abi = cdiv(nout, BN) if cblk else cdiv(n, BN)
    out_elems = nout if cblk else n
    flags = DA.flags_for(keys=keys, tmax=tmax, cand=cand, dead_pad=dead_pad,
                         cblk=cblk, has_base=True)
    return {
        "name": name, "kind": kind, "layout": "custom", "rows_per_stream": (rows,),
        "rows": rows, "stream_idx": np.zeros(rows, dtype=np.int64), "context": 0,
        "ratio": 1, "n": int(n), "vis": np.asarray(vis, dtype=np.int64),
        "base": np.asarray(base, dtype=np.int64), "keys": keys, "tmax": tmax,
        "cand": cand, "dead_pad": dead_pad, "cblk": cblk, "cs": int(cs), "cb": CB,
        "cbs": int(cbs), "nout": int(nout), "cand_stride": int(cs),
        "nt_abi": int(nt_abi), "nt_alloc": int(cdiv(nout, BN) if cblk else cdiv(n, BN)),
        "out_elems": int(out_elems), "out_dtype": np.float32 if kind == "score" else np.int64,
        "grid_tiles": int(nt_abi), "flags": int(flags), "row_inv": False, "edge": True,
        "_cand_np": None, "_cblk_np": None,
    }


def run_pair_custom(ctx, spec, q, w, vis, base, codes_np, scales_np, cand=None, cblk=None):
    """Upload custom pool + inputs, run Triton then HIP with sentinel buffers; return raw arrays."""
    codes_b = H.Buf.of(codes_np)
    scales_b = H.Buf.of(scales_np)
    ib = InputBufs(q, w, vis, base, cand, cblk)
    spec["_cand_np"] = cand
    spec["_cblk_np"] = cblk
    rows = spec["rows"]
    itemsize = np.dtype(spec["out_dtype"]).itemsize
    out_words = rows * spec["out_elems"] + TAIL_WORDS
    tm_words = rows * spec["nt_alloc"] + TAIL_WORDS
    tri_out = H.Buf(out_words * itemsize)
    tri_tm = H.Buf(tm_words * 8)
    tri_out.fill(SENTINEL_BYTE)
    tri_tm.fill(SENTINEL_BYTE)
    var = None
    mask_error = None
    try:
        var = triton_launch(spec, ib, tri_out, tri_tm, codes_b.ptr, scales_b.ptr)
    except KeyError as e:
        mask_error = f"Triton exact variant missing: {e}"
        print(f"[x] Triton variant missing for {spec['name']}: {e}", flush=True)
    if var is not None:
        try:
            spec["fma_side_mask"] = int(variant_fma_mask(triton_fn_for_spec(spec), var))
            spec["triton_variant_hash"] = str(var.get("hash", ""))
        except Exception as e:  # noqa: BLE001 - a variant absent from the table is a FAIL record, never a silent 0
            mask_error = f"Triton variant missing from index_fma_sides.json: {e}"
            spec["fma_side_mask"] = None
            spec["triton_variant_hash"] = str(var.get("hash", ""))
    else:
        spec["fma_side_mask"] = None
    tri_o = download_full(tri_out, out_words, spec["out_dtype"])
    tri_t = download_full(tri_tm, tm_words, np.int64)
    hip_out = H.Buf(out_words * itemsize)
    hip_tm = H.Buf(tm_words * 8)
    hip_out.fill(SENTINEL_BYTE)
    hip_tm.fill(SENTINEL_BYTE)
    if mask_error is None:
        hip_launch(ctx, spec, ib, hip_out, hip_tm, codes_b.ptr, scales_b.ptr)
        hip_o = download_full(hip_out, out_words, spec["out_dtype"])
        hip_t = download_full(hip_tm, tm_words, np.int64)
    else:
        # never launch HIP with a guessed mask; zero buffers keep downstream diagnostics harmless
        hip_o = np.zeros(out_words, dtype=spec["out_dtype"])
        hip_t = np.zeros(tm_words, dtype=np.int64)
    return dict(tri_out=tri_o, tri_tm=tri_t, hip_out=hip_o, hip_tm=hip_t,
                var=var, mask_error=mask_error,
                inputs=dict(q=q, w=w, vis=vis, base=base, cand=cand, cblk=cblk),
                codes_b=codes_b, scales_b=scales_b, ib=ib,
                tri_out_buf=tri_out, tri_tm_buf=tri_tm, hip_out_buf=hip_out, hip_tm_buf=hip_tm)


def check_pair_record(tag, spec, res, prefix):
    """Record BIT-IDENTICAL and structural results for a targeted custom case under a stable check_id."""
    rows = spec["rows"]
    tri_o = res["tri_out"]; hip_o = res["hip_out"]
    tri_t = res["tri_tm"]; hip_t = res["hip_tm"]
    var = res.get("var")
    var_hash = "" if var is None else str(var.get("hash", ""))
    mask_error = res.get("mask_error")
    fma_side = spec.get("fma_side_mask", None)
    out_eq = bool(np.array_equal(raw_bits(tri_o), raw_bits(hip_o)))
    tm_eq = bool(np.array_equal(raw_bits(tri_t), raw_bits(hip_t)))
    tri_sha = triton_variant_sha(var)
    # structural from HIP oracle (for special inputs, skip value checks only where NaN expected;
    # structural_check checks masks/index bits/PAD and is valid for all special inputs)
    hip_o2d = hip_o[:rows * spec["out_elems"]].reshape(rows, spec["out_elems"])
    hip_t2d = hip_t[:rows * spec["nt_alloc"]].reshape(rows, spec["nt_alloc"])
    struct_ok, details = structural_check(spec, hip_o2d, hip_t2d, spec.get("_cblk_np"))
    ok_bit = bool(out_eq and tm_eq and var is not None and not mask_error and fma_side is not None)
    dump_path = None
    if not ok_bit:
        inp = res.get("inputs") or {}
        dump_path = save_fail_dump(spec, tri_o, hip_o, tri_t, hip_t,
                                  inp.get("q"), inp.get("w"), inp.get("vis"), inp.get("base"),
                                  inp.get("cand"), inp.get("cblk"), slug=prefix)
    bit_kw = dict(out_bytes_equal=out_eq, tmax_bytes_equal=tm_eq,
                  triton_variant=None if var is None else var_hash[:16],
                  triton_variant_hash=var_hash,
                  fma_side_mask=fma_side,
                  triton_hsaco_sha256=tri_sha,
                  dump_path=dump_path)
    if mask_error:
        bit_kw["error"] = mask_error
    record_check(prefix + ":bit", ok_bit, status="PASS" if ok_bit else "FAIL",
                 case=tag + " BIT-IDENTICAL raw bytes vs Triton", **bit_kw)
    ok_struct = bool(struct_ok)
    record_check(prefix + ":struct", ok_struct, status="PASS" if ok_struct else "FAIL",
                 case=tag + " exact masks/key index bits/tmax/PAD/sentinel", **details)


def targeted_fp4_all_codes_scales(ctx, rng):
    # all 16 E2M1 codes x all 256 E8M0 scale bytes, each key all 128 elements = (code, scale)
    n = 16 * 256
    codes = np.empty((n, ID // 2), dtype=np.uint8)
    scales = np.empty((n, ID // 32), dtype=np.uint8)
    mags = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    for ci in range(16):
        for e in range(256):
            k = ci * 256 + e
            codes[k] = np.uint8(ci | (ci << 4))
            scales[k] = np.uint8(e)
    # two rows: q0 = +1 at head0 dim0 (captures positive / zero / inf / NaN),
    # q1 = -1 at head0 dim0 (captures negative magnitudes through relu(-k)).
    q_bits = np.zeros((2, IH, ID), dtype=np.uint16)
    q_bits[0, 0, 0] = R.f32_to_bf16_bits(1.0)
    q_bits[1, 0, 0] = R.f32_to_bf16_bits(-1.0)
    w_bits = np.zeros((2, IH), dtype=np.uint16)
    w_bits[:, 0] = R.f32_to_bf16_bits(1.0)
    spec = make_spec_custom("target_fp4_codes_scales", "score", 2, n,
                            np.array([n, n], np.int64), np.array([0, 0], np.int64), keys=False)
    res = run_pair_custom(ctx, spec, q_bits, w_bits, spec["vis"], spec["base"],
                          codes, scales)
    check_pair_record("targeted fp4 decode 16 codes x 256 scales", spec, res,
                      "target:fp4_codes_scales_score")
    # also keys mode on the same pool (key encoding of NaN/inf/-0 values)
    spec_k = make_spec_custom("target_fp4_codes_scales_keys", "keys", 2, n,
                              np.array([n, n], np.int64), np.array([0, 0], np.int64),
                              keys=True, tmax=True)
    res_k = run_pair_custom(ctx, spec_k, q_bits, w_bits, spec_k["vis"], spec_k["base"],
                            codes, scales)
    check_pair_record("targeted fp4 decode 16 codes x 256 scales (keys+tmax)", spec_k, res_k,
                      "target:fp4_codes_scales_keys")


def targeted_special_inputs(ctx, rng):
    n = 512
    rows = 8
    codes = np.zeros((n, ID // 2), dtype=np.uint8)
    scales = np.full((n, ID // 32), 127, dtype=np.uint8)
    # pool keys covering normal, -0, +0*inf=NaN, nonzero*inf, subnormal scales
    for k in range(16):
        codes[k] = np.uint8((k << 4) | k)         # all 16 codes at scale 127
    for k in range(16, 32):
        codes[k] = np.uint8(0x22)                 # +1
        scales[k] = np.uint8(0 if k < 20 else (255 if k < 24 else (1 if k < 28 else 253)))
    for k in range(32, 40):
        codes[k] = np.uint8(0x80)                 # -0 code magnitude 0 sign set
        scales[k] = np.uint8(0 if k < 36 else 255)
    # bf16 special values for q/w
    special = np.array([0x0000, 0x8000, 0x0001, 0x007F, 0x0080, 0x7F7F,
                        0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x3F80, 0xBF80], dtype=np.uint16)
    q = np.zeros((rows, IH, ID), dtype=np.uint16)
    w = np.zeros((rows, IH), dtype=np.uint16)
    for r in range(rows):
        q[r] = np.tile(special[(r * 7) % len(special)], (IH, ID))  # repeat special across dims
        q[r, :, :] = special[(r + np.arange(IH * ID)) % len(special)].reshape(IH, ID)
        w[r] = special[(r * 3 + np.arange(IH)) % len(special)]
    vis = edge_vis(rows, n)
    spec = make_spec_custom("target_special_score", "score", rows, n, vis,
                            np.zeros(rows, np.int64), keys=False)
    res = run_pair_custom(ctx, spec, q, w, vis, spec["base"], codes, scales)
    check_pair_record("targeted NaN/inf/-0/denormal bf16 inputs (scores)", spec, res,
                      "target:special_score")
    spec_k = make_spec_custom("target_special_keys", "keys", rows, n, vis,
                              np.zeros(rows, np.int64), keys=True, tmax=True)
    res_k = run_pair_custom(ctx, spec_k, q, w, vis, spec_k["base"], codes, scales)
    check_pair_record("targeted NaN/inf/-0/denormal bf16 inputs (keys+tmax)", spec_k, res_k,
                      "target:special_keys")


def targeted_witness(ctx, rng):
    # cx1 1-ULP head-order witness realized with FP4 unit keys:
    #   q[h,0]=1 for h in {0,2,10}, q[0,1]=1, q[0,2]=1; w[0]=1, w[2]=w[10]=2^-24;
    #   key K2 (element dim2 = 2.0) -> score 2; key B (dim1=1) -> 1;
    #   key A (dim0=1) -> Triton ISA head tree 1+2^-23 (0x3f800001), prompt-HIP order 1.0.
    def witness_qw():
        q = np.zeros((IH, ID), dtype=np.uint16)
        w = np.zeros(IH, dtype=np.uint16)
        bf = R.f32_to_bf16_bits
        q[0, 0] = bf(1.0); q[2, 0] = bf(1.0); q[10, 0] = bf(1.0)
        q[0, 1] = bf(1.0); q[0, 2] = bf(1.0)
        w[0] = bf(1.0); w[2] = bf(2.0 ** -24); w[10] = bf(2.0 ** -24)
        return q, w

    # top-512 cutoff witness: 511 keys score 2 at t=0..510, B at 511, A at 512
    n = 513
    codes = np.zeros((n, ID // 2), dtype=np.uint8)
    scales = np.full((n, ID // 32), 127, dtype=np.uint8)
    codes[0:511, 2] = np.uint8(0x04)              # low nibble code 4 = 2.0 at element 2
    codes[511, 1] = np.uint8(0x02)                # B: element 1 = 1.0
    codes[512, 0] = np.uint8(0x02)                # A: element 0 = 1.0
    q, w = witness_qw()
    vis = np.array([n], np.int64)
    base = np.array([0], np.int64)
    spec = make_spec_custom("target_witness_top512", "score", 1, n, vis, base, keys=False)
    res = run_pair_custom(ctx, spec, q[None, :, :], w[None, :], vis, base, codes, scales)
    check_pair_record("targeted 1-ULP witness top-512", spec, res, "target:witness_top512")
    # diagnostic: top-512 selection difference between HIP and Triton scores
    ts = res["tri_out"][:n].view(np.float32)
    hs = res["hip_out"][:n].view(np.float32)
    t = np.arange(n, dtype=np.int64)
    kt = R.score_key(ts, t)
    kh = R.score_key(hs, t)
    td = R.top512_diff(kh[None, :], kt[None, :], vis, TOPK)
    record_info("targeted 1-ULP witness near-tie diagnostic",
                triton_A_bits=f"0x{int(ts[512].view(np.uint32)):08x}",
                hip_A_bits=f"0x{int(hs[512].view(np.uint32)):08x}",
                top512_symdiff=td["symdiff_total"], top512_rows_flip=td["rows_with_diff"])

    # candidate top-2048 + newest-block-pin witness: n=16400, vis=16393 -> newest block 2049
    n2 = 16400
    vis2 = np.array([2049 * CB + 1], np.int64)
    codes2 = np.zeros((n2, ID // 2), dtype=np.uint8)
    scales2 = np.full((n2, ID // 32), 127, dtype=np.uint8)
    for b in range(2046):
        codes2[b * CB, 2] = np.uint8(0x04)        # blocks 0..2045 max score 2
    codes2[2047 * CB, 1] = np.uint8(0x02)          # block 2047 B=1
    codes2[2048 * CB, 0] = np.uint8(0x02)          # block 2048 A=1 / 1+ulp
    spec2 = make_spec_custom("target_witness_top2048", "score", 1, n2, vis2,
                             np.array([0], np.int64), keys=False)
    res2 = run_pair_custom(ctx, spec2, q[None, :, :], w[None, :], vis2,
                           np.array([0], np.int64), codes2, scales2)
    check_pair_record("targeted 1-ULP witness top-2048/newest-pin", spec2, res2,
                      "target:witness_top2048")
    ts2 = res2["tri_out"][:n2].view(np.float32)
    hs2 = res2["hip_out"][:n2].view(np.float32)
    ct, _ = R.ref_candidate_blocks(ts2[None, :], vis2, cb=CB, k=CAND_BLOCKS, n=n2)
    ch, _ = R.ref_candidate_blocks(hs2[None, :], vis2, cb=CB, k=CAND_BLOCKS, n=n2)
    dd = R.candidate_block_diff(ch, ct)
    record_info("targeted 1-ULP witness top-2048 diagnostic",
                triton_A_bits=f"0x{int(ts2[2048 * CB].view(np.uint32)):08x}",
                hip_A_bits=f"0x{int(hs2[2048 * CB].view(np.uint32)):08x}",
                newest_pinned_triton=bool(np.isinf(R.ref_block_max(ts2[None, :], vis2)[0, 2049])),
                cand_block_symdiff=dd["symdiff_total"], cand_block_rows_flip=dd["rows_with_diff"])


def guard_layout(data_bytes, page):
    """Exact-end guarded layout: logical data ends at the last accessible byte before the guard page.

    Returns page-aligned accessible bytes, the shift (offset) that places the last data byte at
    accessible_bytes-1, the guard page offset/size and total mapping size.
    """
    data_bytes = int(data_bytes)
    page = int(page)
    if data_bytes <= 0:
        raise ValueError("guarded buffer data must be non-empty")
    data_pages = (data_bytes + page - 1) // page
    accessible = data_pages * page
    offset = accessible - data_bytes
    return {
        "page": page,
        "data_bytes": data_bytes,
        "data_pages": data_pages,
        "accessible_bytes": accessible,
        "offset": offset,
        "total_bytes": accessible + page,
        "guard_offset": accessible,
        "guard_size": page,
    }


class GuardedDeviceBuffer:
    """Exact-size host/device buffer whose logical data ends immediately before a PROT_NONE guard page,
    registered via hipHostRegister(Mapped).

    Geometry (cx2 M2): the data is copied at `base + offset` with `offset = accessible_bytes - data_bytes`,
    so the last valid byte is the last accessible byte; the exposed device pointer is shifted by the same
    offset.  Any read of the next byte (one-past-end) crosses into the PROT_NONE guard page.  Registration
    and `.ptr` are validated explicitly (`validate()`); construction failure leaves `available=False` and
    the caller must report the read checker INCOMPLETE.  CPU PROT_NONE alone is not assumed to prove GPU
    protection: the negative-control probe establishes whether the guard actually traps a GPU over-read.

    `hip` may be injected (a module/object with `_lib`) for CPU geometry tests.
    """

    def __init__(self, data, hip=None, page=None):
        import ctypes
        self._ctypes = ctypes
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.mmap.restype = ctypes.c_void_p
        self.libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        self.libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.available = False
        self.registered = False
        self.registered_size = None
        self.guard_protected = False
        self.base = None
        self.ptr = None
        self.device_base = None
        self.error = None
        if hip is None:
            hip = H
        self._hip = hip
        self._lib = hip._lib if hasattr(hip, "_lib") else hip
        if page is None:
            page = os.sysconf("SC_PAGE_SIZE")
        arr = np.ascontiguousarray(data)
        self.data_bytes = int(arr.nbytes)
        layout = guard_layout(self.data_bytes, page)
        self.page = layout["page"]
        self.data_pages = layout["data_pages"]
        self.accessible_bytes = layout["accessible_bytes"]
        self.offset = layout["offset"]
        self.total = layout["total_bytes"]
        self.guard_offset = layout["guard_offset"]
        self.guard_size = layout["guard_size"]
        self.last_byte = int(arr.reshape(-1)[-1]) if self.data_bytes else None
        self.base = self.libc.mmap(None, self.total, 3, 0x22, -1, 0)  # PROT_READ|WRITE, MAP_PRIVATE|ANON
        if self.base in (None, ctypes.c_void_p(-1).value):
            self.error = "mmap failed"
            self.base = None
            return
        if self.libc.mprotect(self.base + self.guard_offset, self.guard_size, 0) != 0:
            self.error = "mprotect guard page failed"
            self.close()
            return
        self.guard_protected = True
        dst = (ctypes.c_uint8 * self.data_bytes).from_address(self.base + self.offset)
        ctypes.memmove(dst, arr.ctypes.data, self.data_bytes)
        # Register ONLY the accessible pages with HIP as mapped host memory (hipHostRegisterMapped = 0x2).
        err = self._lib.hipHostRegister(ctypes.c_void_p(self.base), ctypes.c_size_t(self.accessible_bytes),
                                        ctypes.c_uint(2))
        if err != 0:
            self.error = f"hipHostRegister(Mapped) failed ({err})"
            self.close()
            return
        self.registered = True
        self.registered_size = self.accessible_bytes
        dp = ctypes.c_void_p()
        err = self._lib.hipHostGetDevicePointer(ctypes.byref(dp), ctypes.c_void_p(self.base), ctypes.c_uint(0))
        if err != 0 or not dp.value:
            self.error = f"hipHostGetDevicePointer failed ({err})"
            try:
                self._lib.hipHostUnregister(ctypes.c_void_p(self.base))
            except Exception:  # noqa: BLE001
                pass
            self.registered = False
            self.close()
            return
        self.device_base = int(dp.value)
        self.ptr = self.device_base + self.offset
        self.available = True

    def validate(self):
        """Explicitly validate registration, shifted pointer and exact-end geometry (raises AssertionError)."""
        assert self.available is True, f"guard buffer unavailable: {self.error}"
        assert self.ptr is not None and int(self.ptr) != 0, "guard buffer has no device pointer"
        assert self.base is not None and int(self.base) != 0 and self.base % self.page == 0
        assert self.accessible_bytes == self.data_pages * self.page
        assert self.offset + self.data_bytes == self.accessible_bytes == self.guard_offset
        assert self.guard_offset % self.page == 0 and self.guard_size == self.page
        assert self.total == self.accessible_bytes + self.page
        assert self.guard_protected is True
        assert self.registered is True and self.registered_size == self.accessible_bytes
        assert self.registered_size % self.page == 0
        assert self.device_base is not None and self.device_base % self.page == 0
        assert int(self.ptr) == self.device_base + self.offset
        # last valid byte is the byte immediately before the guard page, on both host and device views
        assert self.base + self.offset + self.data_bytes == self.base + self.guard_offset
        assert int(self.ptr) + self.data_bytes == self.device_base + self.accessible_bytes
        if self.data_bytes > 0:
            last = self._ctypes.c_uint8.from_address(self.base + self.offset + self.data_bytes - 1).value
            assert int(last) == int(self.last_byte), "last data byte corrupted"
        return {
            "available": True, "registered": True, "registered_size": self.registered_size,
            "offset": self.offset, "data_bytes": self.data_bytes, "accessible_bytes": self.accessible_bytes,
            "guard_offset": self.guard_offset, "guard_size": self.guard_size,
            "ptr": self.ptr, "device_base": self.device_base, "exact_end": True,
        }

    def close(self):
        if getattr(self, "registered", False) and getattr(self, "base", None):
            try:
                self._lib.hipHostUnregister(self._ctypes.c_void_p(self.base))
            except Exception:  # noqa: BLE001
                pass
            self.registered = False
        if getattr(self, "base", None):
            try:
                self.libc.munmap(self._ctypes.c_void_p(self.base), self._ctypes.c_size_t(self.total))
            except Exception:  # noqa: BLE001
                pass
            self.base = None
        self.available = False
        self.ptr = None


def guard_verdict(guard_available, guard_validated, negative_control_status, kernel_ok):
    """Read-check verdict with explicit PASS/FAIL/INCOMPLETE statuses.

    Any observed kernel error/output mismatch is FAIL regardless of the checker's state; an
    unavailable/unproven guard or negative control is INCOMPLETE (never PASS)."""
    if kernel_ok is False:
        return {"ok": False, "status": "FAIL",
                "reason": "guard fault or output mismatch on deliberately masked/invalid reads"}
    if not guard_available or not guard_validated:
        return {"ok": None, "status": "INCOMPLETE",
                "reason": "guarded read checker unavailable or registration/pointer unvalidated"}
    if negative_control_status != "PASS":
        norm = normalize_neg_status(negative_control_status)
        return {"ok": None, "status": "INCOMPLETE",
                "reason": f"negative control {norm}: guard GPU read-trap unproven"}
    if kernel_ok is True:
        return {"ok": True, "status": "PASS", "reason": "guard launch succeeded with equal outputs"}
    return {"ok": None, "status": "INCOMPLETE", "reason": "guard kernel result unavailable"}


def normalize_neg_status(status):
    s = str(status)
    if s == "UNRESOLVED":
        return "INCOMPLETE"
    return s if s in STATUSES else "INCOMPLETE"


def negative_control_verdict(safe_ok, faulted, probe_available=True):
    """Negative-control verdict: only an observed fault on the deliberate one-key over-read is PASS;
    unavailable/unproven is INCOMPLETE, a failed safe probe is FAIL."""
    if not probe_available:
        return {"ok": None, "status": "INCOMPLETE", "reason": "tiny HIP/Triton over-read probe unavailable"}
    if not safe_ok:
        return {"ok": False, "status": "FAIL", "reason": "safe last-byte probe failed"}
    if faulted:
        return {"ok": True, "status": "PASS", "reason": "deliberate one-key over-read faulted at the guard"}
    return {"ok": None, "status": "INCOMPLETE",
            "reason": "deliberate one-key over-read completed without faulting: guard read-trap unproven"}


def negative_control_guard(ctx, rng, hip=None):
    """First-in-window negative control (M2): with a 64-byte exact-end guarded buffer, a tiny Triton
    probe first reads the last valid byte (safe probe), then deliberately reads one byte past the
    logical end (the first byte of the PROT_NONE guard page).  Only a fault on the second launch
    proves the GPU read checker works; otherwise the result is INCOMPLETE (never PASS)."""
    import ctypes
    hip_mod = hip if hip is not None else H
    data = np.arange(64, dtype=np.uint8)
    guard = GuardedDeviceBuffer(data, hip=hip_mod)
    probe_available = True
    safe_ok = False
    faulted = False
    detail = {}
    try:
        if not getattr(guard, "available", False) or getattr(guard, "ptr", None) is None:
            probe_available = False
            detail["reason"] = f"guarded allocation unavailable: {guard.error}"
        else:
            guard.validate()
            out = H.Buf(16)
            try:
                import triton
                import triton.language as tl

                @triton.jit
                def _probe_byte(P, OUT, idx: tl.constexpr):
                    v = tl.load(P + idx)
                    tl.store(OUT, v)

                sig = {"P": "*u8", "OUT": "*u8", "idx": "constexpr"}
                f_safe, bs, ss, mod_s = C.jit_kernel(_probe_byte, sig, {"idx": int(guard.data_bytes - 1)}, num_warps=1)
                H.launch(f_safe, (1, 1, 1), (bs, 1, 1), ss,
                         [ctypes.c_uint64(guard.ptr), ctypes.c_uint64(out.ptr),
                          ctypes.c_uint64(0), ctypes.c_uint64(0)])
                H.sync()
                got = int(out.download((1,), np.uint8)[0])
                safe_ok = (got == int(data[-1]))
                detail["safe_got"] = got
                detail["safe_want"] = int(data[-1])
                f_oob, bo, so, mod_o = C.jit_kernel(_probe_byte, sig, {"idx": int(guard.data_bytes)}, num_warps=1)
                try:
                    H.launch(f_oob, (1, 1, 1), (bo, 1, 1), so,
                             [ctypes.c_uint64(guard.ptr), ctypes.c_uint64(out.ptr),
                              ctypes.c_uint64(0), ctypes.c_uint64(0)])
                    H.sync()
                    detail["oob_completed_value"] = int(out.download((1,), np.uint8)[0])
                    faulted = False
                except Exception as e:  # noqa: BLE001 - expected GPU fault/launch error
                    faulted = True
                    detail["oob_error"] = str(e)[:200]
            except Exception as e:  # noqa: BLE001 - Triton JIT/compile unavailable -> INCOMPLETE
                probe_available = False
                detail["reason"] = "tiny Triton probe unavailable: " + str(e)[:200]
    finally:
        guard.close()
    verdict = negative_control_verdict(safe_ok, faulted, probe_available=probe_available)
    verdict.update(detail)
    if "reason" in detail and probe_available is False:
        verdict["reason"] = detail["reason"]
    if ctx is not None and hasattr(ctx, "capture"):
        # the negative control does not launch aux.index_dec; nothing to record in the launch capture
        pass
    v = {k: val for k, val in verdict.items() if k not in ("ok", "status")}
    record_check("memory:negative_control", verdict.get("ok"), status=verdict.get("status"),
                 case="memory safety negative control (one-key over-read probe)", **v)
    # Persist a per-run receipt so the correctness suite (a later process with the SAME --run-id)
    # can see the first-in-window result without deliberately faulting the GPU a second time.
    receipt = _persist_negative_control_receipt(verdict)
    verdict["receipt_path"] = receipt.get("receipt_path") if receipt else None
    return verdict


def negative_control_receipt_path(run_id=None):
    rid = DA.normalize_run_id(run_id or RUN_META.get("run_id") or RUN_ID)
    return Path(C.RESULTS) / f"negative_control.{rid}.json"


def _persist_negative_control_receipt(verdict):
    try:
        rp = negative_control_receipt_path()
        rp.parent.mkdir(parents=True, exist_ok=True)
        m = _meta_fields()
        receipt = {
            "ok": verdict.get("ok"), "status": normalize_neg_status(verdict.get("status")),
            "reason": verdict.get("reason"), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_id": m.get("run_id"), "device": m.get("device"),
            "hip_runtime_version": m.get("hip_runtime_version"),
            "kit_sha256": m.get("kit_sha256"),
            "harness_git_revision": m.get("harness_git_revision"),
            "probe": NEG_PROBE_ID,
        }
        for k in ("safe_got", "safe_want", "oob_completed_value"):
            if k in verdict:
                receipt[k] = verdict[k]
        receipt["receipt_path"] = str(rp)
        rp.write_text(json.dumps(receipt, sort_keys=True))
        return receipt
    except Exception:  # noqa: BLE001 - receipt write failure leaves the negative control INCOMPLETE for later runs
        return None


def _receipt_valid_for(r, run_id=None, meta=None):
    """Validate a negative-control receipt against the current run/device/runtime/kit/probe identity."""
    if not isinstance(r, dict):
        return False
    rid = run_id or (meta or RUN_META).get("run_id") or RUN_ID
    if not rid:
        return False
    m = dict(meta or RUN_META)
    if m.get("run_id") is None:
        m["run_id"] = rid
    if r.get("run_id") != m.get("run_id"):
        return False
    if r.get("probe") != NEG_PROBE_ID:
        return False
    for field in ("device", "hip_runtime_version", "kit_sha256", "harness_git_revision"):
        rv, mv = r.get(field), m.get(field)
        if field not in r or rv in (None, "") or rv != mv or mv in (None, ""):
            return False
    status = r.get("status")
    if status == "UNRESOLVED":
        status = "INCOMPLETE"
    if status not in STATUSES:
        return False
    if status == "PASS" and r.get("ok") is not True:
        return False
    if status == "FAIL" and r.get("ok") is not False:
        return False
    if status == "INCOMPLETE" and r.get("ok") is not None:
        return False
    return True


def _load_negative_control_receipt(run_id=None, meta=None):
    """Load the negative-control receipt ONLY for this run id/device/runtime/kit/probe; reject anything else."""
    rid = run_id or (meta or RUN_META).get("run_id") or RUN_ID
    if not rid:
        return None
    try:
        rp = negative_control_receipt_path(rid)
        if not rp.is_file():
            return None
        r = json.loads(rp.read_text())
        if _receipt_valid_for(r, run_id=rid, meta=meta):
            return r
    except Exception:  # noqa: BLE001
        pass
    return None


def negative_control_check_from_receipt(receipt):
    """Import a loaded negative-control status into the suite check record (failure/unresolved stays so)."""
    status = normalize_neg_status(receipt.get("status"))
    ok = True if status == "PASS" else (False if status == "FAIL" else None)
    return {
        "check_id": "memory:negative_control", "ok": ok, "status": status,
        "case": "memory safety negative control (one-key over-read probe)",
        "loaded_receipt": True, "imported": True,
        "receipt_status": receipt.get("status"), "reason": receipt.get("reason"),
        "receipt_path": receipt.get("receipt_path"),
    }


def _memory_case(ctx, name, spec, q, w, vis, base, codes_np, scales_np, cand=None, cblk=None,
                 negative_status="INCOMPLETE", slug=None):
    """Tight-extent memory case: exact pool `codes_np/scales_np` sized so the last live key ends at
    the pool end.  Canary path = write check (input bytes unchanged + output bits vs Triton on a
    padded pool); guard path = read check with explicit PASS/FAIL/INCOMPLETE status (INCOMPLETE
    unless the negative control proved the guard traps GPU over-reads, FAIL on any kernel error)."""
    if slug is None:
        slug = "".join(c if c.isalnum() else "_" for c in name).strip("_")[:60]
    negative_status = normalize_neg_status(negative_status)
    pool_rows = codes_np.shape[0]
    pad_rows = pool_rows + 64
    codes_pad = np.zeros((pad_rows, ID // 2), np.uint8)
    scales_pad = np.full((pad_rows, ID // 32), 0xFF, np.uint8)
    codes_pad[:pool_rows] = codes_np
    scales_pad[:pool_rows] = scales_np
    codes_b = H.Buf.of(codes_pad)
    scales_b = H.Buf.of(scales_pad)
    ib = InputBufs(q, w, vis, base, cand, cblk)
    spec["_cand_np"] = cand
    spec["_cblk_np"] = cblk
    rows = spec["rows"]
    itemsize = np.dtype(spec["out_dtype"]).itemsize
    out_words = rows * spec["out_elems"] + TAIL_WORDS
    tm_words = rows * spec["nt_alloc"] + TAIL_WORDS
    tri_out = H.Buf(out_words * itemsize); tri_tm = H.Buf(tm_words * 8)
    tri_out.fill(SENTINEL_BYTE); tri_tm.fill(SENTINEL_BYTE)
    var = None
    try:
        var = triton_launch(spec, ib, tri_out, tri_tm, codes_b.ptr, scales_b.ptr)
    except KeyError as e:
        record_check(f"memory:{slug}:triton", False, status="FAIL",
                     case=name + " Triton exact variant", error=str(e)[:300])
        return
    try:
        spec["fma_side_mask"] = int(variant_fma_mask(triton_fn_for_spec(spec), var))
        spec["triton_variant_hash"] = str(var.get("hash", ""))
    except Exception as e:  # noqa: BLE001 - absent from table is a FAIL record, never a silent 0
        record_check(f"memory:{slug}:triton", False, status="FAIL",
                     case=name + " Triton variant missing from index_fma_sides.json", error=str(e)[:300],
                     triton_variant=str(var.get("hash", ""))[:16],
                     triton_variant_hash=str(var.get("hash", "")),
                     fma_side_mask=None)
        return
    tri_sha = triton_variant_sha(var)
    tri_o = download_full(tri_out, out_words, spec["out_dtype"])
    tri_t = download_full(tri_tm, tm_words, np.int64)

    # 1) canary path: write check only (canary input rows past exact pool must stay unchanged)
    hip_out = H.Buf(out_words * itemsize); hip_tm = H.Buf(tm_words * 8)
    hip_out.fill(SENTINEL_BYTE); hip_tm.fill(SENTINEL_BYTE)
    try:
        hip_launch(ctx, spec, ib, hip_out, hip_tm, codes_b.ptr, scales_b.ptr)
        hip_o = download_full(hip_out, out_words, spec["out_dtype"])
        hip_t = download_full(hip_tm, tm_words, np.int64)
        out_eq = bool(np.array_equal(raw_bits(tri_o), raw_bits(hip_o)))
        tm_eq = bool(np.array_equal(raw_bits(tri_t), raw_bits(hip_t)))
        hip_o2d = hip_o[:rows * spec["out_elems"]].reshape(rows, spec["out_elems"])
        hip_t2d = hip_t[:rows * spec["nt_alloc"]].reshape(rows, spec["nt_alloc"])
        struct_ok, details = structural_check(spec, hip_o2d, hip_t2d, cblk)
        can_c = codes_b.download((64 * (ID // 2),), np.uint8, offset=pool_rows * (ID // 2))
        can_s = scales_b.download((64 * (ID // 32),), np.uint8, offset=pool_rows * (ID // 32))
        canary_unchanged = bool(np.all(can_c == 0) and np.all(can_s == 0xFF))
        ok = bool(out_eq and tm_eq and struct_ok and canary_unchanged)
        dump_path = None
        if not (out_eq and tm_eq):
            dump_path = save_fail_dump(spec, tri_o, hip_o, tri_t, hip_t, q, w, vis, base,
                                       cand, cblk, slug=f"memory_{slug}_canary")
        record_check(f"memory:{slug}:canary", ok, case=name + " canary (write check)",
                     status="PASS" if ok else "FAIL",
                     out_bytes_equal=out_eq, tmax_bytes_equal=tm_eq,
                     canary_unchanged=canary_unchanged,
                     triton_variant=str(var.get("hash", ""))[:16],
                     triton_variant_hash=str(var.get("hash", "")),
                     fma_side_mask=int(spec["fma_side_mask"]),
                     dump_path=dump_path,
                     triton_hsaco_sha256=tri_sha,
                     note="canary is a write check; reads may be masked/discarded", **details)
    except Exception as e:  # noqa: BLE001 - HIP launch error must fail the check
        record_check(f"memory:{slug}:canary", False, status="FAIL",
                     case=name + " canary (write check)", error=str(e)[:200],
                     triton_variant=str(var.get("hash", ""))[:16],
                     triton_variant_hash=str(var.get("hash", "")),
                     fma_side_mask=int(spec["fma_side_mask"]))

    # 2) guard path: exact-end guarded buffers, shifted pointer, explicit validation, read check
    guard_c = guard_s = None
    try:
        guard_c = GuardedDeviceBuffer(codes_np, hip=H)
        guard_s = GuardedDeviceBuffer(scales_np, hip=H)
        avail = bool(getattr(guard_c, "available", False) and getattr(guard_s, "available", False) and
                     getattr(guard_c, "ptr", None) is not None and getattr(guard_s, "ptr", None) is not None)
        validated = False
        val_err = None
        if avail:
            try:
                guard_c.validate(); guard_s.validate(); validated = True
            except Exception as e:  # noqa: BLE001
                val_err = str(e)[:200]
        if not avail or not validated:
            v = guard_verdict(avail, validated, negative_status, None)
            v["reason"] = val_err or v["reason"] + f" (guard error: {getattr(guard_c, 'error', None)} / {getattr(guard_s, 'error', None)})"
            record_check(f"memory:{slug}:guard", v.get("ok"), status=v.get("status"),
                         case=name + " guard read check",
                         **{k: val for k, val in v.items() if k not in ("ok", "status")})
        else:
            hip_out.fill(SENTINEL_BYTE); hip_tm.fill(SENTINEL_BYTE)
            hip_o2 = hip_t2 = None
            try:
                hip_launch(ctx, spec, ib, hip_out, hip_tm, guard_c.ptr, guard_s.ptr)
                hip_o2 = download_full(hip_out, out_words, spec["out_dtype"])
                hip_t2 = download_full(hip_tm, tm_words, np.int64)
                kernel_ok = bool(np.array_equal(raw_bits(tri_o), raw_bits(hip_o2)) and
                                 np.array_equal(raw_bits(tri_t), raw_bits(hip_t2)))
                err = None
            except Exception as e:  # noqa: BLE001 - a GPU page fault / launch error
                kernel_ok = False
                err = ("guard fault / read past exact pool end: " + str(e))[:200]
            guard_dump = None
            if not kernel_ok and hip_o2 is not None and hip_t2 is not None:
                guard_dump = save_fail_dump(spec, tri_o, hip_o2, tri_t, hip_t2, q, w, vis, base,
                                            cand, cblk, slug=f"memory_{slug}_guard")
            v = guard_verdict(True, True, negative_status, kernel_ok)
            if err:
                v["reason"] = err
            if negative_status != "PASS" and v["ok"] is None:
                v["note"] = ("outputs may match with masked reads discarded; guard read-trap not proven "
                             "by the negative control, so this is INCOMPLETE not PASS")
            record_check(f"memory:{slug}:guard", v.get("ok"), status=v.get("status"),
                         case=name + " guard read check",
                         triton_variant=str(var.get("hash", ""))[:16],
                         triton_variant_hash=str(var.get("hash", "")),
                         fma_side_mask=int(spec["fma_side_mask"]),
                         dump_path=guard_dump,
                         **{k: val for k, val in v.items() if k not in ("ok", "status")})
    except Exception as e:  # noqa: BLE001
        v = guard_verdict(False, False, negative_status, None)
        v["reason"] = str(e)[:200]
        record_check(f"memory:{slug}:guard", v.get("ok"), status=v.get("status"),
                     case=name + " guard read check",
                     **{k: val for k, val in v.items() if k not in ("ok", "status")})
    finally:
        if guard_c is not None:
            guard_c.close()
        if guard_s is not None:
            guard_s.close()


def targeted_memory_safety(ctx, rng):
    neg = getattr(ctx, "neg_ctrl", None)
    loaded = False
    if neg is None:
        neg = _load_negative_control_receipt()
        loaded = neg is not None
    probed_here = False
    if neg is None:
        neg = negative_control_guard(ctx, rng)
        probed_here = True
    ctx.neg_ctrl = neg
    if not probed_here:
        cr = negative_control_check_from_receipt(neg)
        record_check(cr.pop("check_id"), cr.pop("ok"), status=cr.pop("status"),
                     case=cr.pop("case"), **cr)
    neg_status = normalize_neg_status(neg.get("status", "INCOMPLETE"))

    # 1. dense keys+tmax exact-size pool: row0 base=2048 vis=1000 ends at pool_rows=3048;
    #    last live tile t=960..1023 must load only t<1000 (base+999=3047 = last pool row).
    n = 32768
    vis = np.array([1000, 1000], np.int64)
    base = np.array([2048, 0], np.int64)
    pool_rows = int(base[0] + vis[0])
    codes_np, scales_np = build_pool(rng, pool_rows, chunk=pool_rows, fast=True)
    q = C.rand_bf16(rng, (2, IH, ID), 0.5)
    w = C.rand_bf16(rng, (2, IH), 0.2)
    spec = make_spec_custom("memory_dense_exact_pool_keys", "keys", 2, n, vis, base, keys=True, tmax=True)
    _memory_case(ctx, "memory dense exact-pool keys (base+n past end)", spec, q, w, vis, base,
                 codes_np, scales_np, negative_status=neg_status, slug="dense_keys")

    # 2. candidate cblk invalid-load tight extent: row0 base=2048, vis=1000 -> last live key
    #    block 124 slot 7 = t=999 ends at pool_rows=3048; block 125 (t>=1000) must not be loaded;
    #    list contains duplicates, unsorted valid blocks, -1, INT32_MIN, INT32_MAX, 1<<30, past-n.
    n_c = 4096
    vis_c = np.array([1000, 1000], np.int64)
    base_c = np.array([2048, 0], np.int64)
    pool_rows_c = int(base_c[0] + vis_c[0])
    codes_c, scales_c = build_pool(rng, pool_rows_c, chunk=pool_rows_c, fast=True)
    cbs_c, nout_c = CAND_BLOCKS, CAND_BLOCKS * CB
    cblk_c = np.full((2, cbs_c), -1, dtype=np.int32)
    nb_all_c = cdiv(n_c, CB)
    vals = [124, 125, 124, -2147483648, 2147483647, 1 << 30, nb_all_c, -1, 123, 0,
            -2, nb_all_c + 7, 124, 0, 1, 2]
    for r in range(2):
        row_vals = vals[r:] + vals[:r] if r else vals
        cblk_c[r, :len(row_vals)] = np.asarray(row_vals, dtype=np.int64).astype(np.int32)
    q_c = C.rand_bf16(rng, (2, IH, ID), 0.5)
    w_c = C.rand_bf16(rng, (2, IH), 0.2)
    spec_c = make_spec_custom("memory_candidate_invalid_tight", "cblk", 2, n_c, vis_c, base_c,
                              keys=True, tmax=False, cand=False, dead_pad=False, cblk=True,
                              cs=0, cbs=cbs_c, nout=nout_c)
    _memory_case(ctx, "memory candidate invalid-load tight extent", spec_c, q_c, w_c, vis_c, base_c,
                 codes_c, scales_c, cblk=cblk_c, negative_status=neg_status, slug="candidate_invalid")

    # 3. mixed-base tight-extent: interleaved/repeated bases, dead rows (vis=0) sharing a base
    #    with live siblings; row0 base=2048 vis=1000 ends at the pool boundary.
    n_m = 2048
    vis_m = np.array([1000, 1000, 0, 800, 1000, 0, 500, 400], np.int64)
    base_m = np.array([2048, 1024, 2048, 1024, 0, 0, 2048, 1024], np.int64)
    pool_rows_m = int(base_m[0] + vis_m[0])
    codes_m, scales_m = build_pool(rng, pool_rows_m, chunk=pool_rows_m, fast=True)
    q_m = C.rand_bf16(rng, (8, IH, ID), 0.5)
    w_m = C.rand_bf16(rng, (8, IH), 0.2)
    spec_mk = make_spec_custom("memory_mixed_base_tight_keys_deadpad", "keys", 8, n_m, vis_m, base_m,
                               keys=True, tmax=True, dead_pad=True)
    _memory_case(ctx, "memory mixed-base tight-extent keys+tmax+dead_pad", spec_mk, q_m, w_m, vis_m, base_m,
                 codes_m, scales_m, negative_status=neg_status, slug="mixed_keys_deadpad")
    spec_ms = make_spec_custom("memory_mixed_base_tight_score", "score", 8, n_m, vis_m, base_m, keys=False)
    _memory_case(ctx, "memory mixed-base tight-extent scores", spec_ms, q_m, w_m, vis_m, base_m,
                 codes_m, scales_m, negative_status=neg_status, slug="mixed_scores")


# ---- M5 targeted coverage: rows rotation, bases, graph replay, decoder receipts -------------------------------

def decoder_receipt_fixture():
    """All 16 E2M1 codes x 256 E8M0 scale bytes (4096 keys, each key all 128 elements = pair) with
    one-hot Q (+1 and -1) and one-hot weights so score = relu(+-decoded_bf16_value).  Compared with
    Triton raw bits on the same inputs.  Bits this cannot see are stated explicitly."""
    n = 16 * 256
    codes = np.empty((n, ID // 2), dtype=np.uint8)
    scales = np.empty((n, ID // 32), dtype=np.uint8)
    for ci in range(16):
        for e in range(256):
            k = ci * 256 + e
            codes[k] = np.uint8(ci | (ci << 4))
            scales[k] = np.uint8(e)
    q = np.zeros((4, IH, ID), dtype=np.uint16)
    w = np.zeros((4, IH), dtype=np.uint16)
    positions = [(0, 0, 1.0), (0, 0, -1.0), (31, 127, 1.0), (31, 127, -1.0)]
    for r, (h, d, sgn) in enumerate(positions):
        q[r, h, d] = R.f32_to_bf16_bits(sgn)
        w[r, h] = R.f32_to_bf16_bits(1.0)
    lim = ("cannot see bf16 sign of zero (relu/max collapses +/-0), NaN payload or NaN canonicalization"
           " (NaN after relu becomes 0), or the negative decoded sign (q=+1 yields relu(v) in {0,|v|}"
           " and q=-1 yields relu(-v)=|v| for negative values; score/key bits are post-relu)")
    return {"codes": codes, "scales": scales, "q": q, "w": w, "pairs": n,
            "q_signs": (1.0, -1.0), "heads": (0, 31), "dims": (0, 127),
            "one_hot_weights": True, "bits_not_visible": lim}


def head_dim_operand_fixture(seed=4242):
    """Fixture with distinct values across heads and dimensions to catch operand-slot/order mistakes."""
    r = np.random.default_rng(seed)
    rows, n = 4, 256
    q = C_rand_bf16_local(r, (rows, IH, ID), 0.7)
    w = C_rand_bf16_local(r, (rows, IH), 0.4)
    # make every head/dimension value deterministic and distinct enough (random bf16 has many values)
    codes = r.integers(0, 256, size=(n, ID // 2), dtype=np.uint8)
    scales = np.clip(120 + r.integers(-3, 4, size=(n, ID // 32)), 2, 252).astype(np.uint8)
    vis = np.array([n, n, 200, 129], np.int64)
    base = np.zeros(rows, np.int64)
    return {"q": q, "w": w, "codes": codes, "scales": scales, "vis": vis, "base": base,
            "rows": rows, "n": n,
            "distinct_q": int(len(np.unique(q))), "distinct_w": int(len(np.unique(w)))}


def C_rand_bf16_local(rng, shape, scale=1.0):
    """CPU-safe deterministic bf16 bits (no common.rand_bf16 needed for fixture generation)."""
    x = np.asarray(rng.standard_normal(shape) * scale, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    rr = ((u >> np.uint64(16)) & np.uint64(1)) + np.uint64(0x7FFF)
    out = ((u + rr) >> np.uint64(16)).astype(np.uint16)
    out[np.isnan(x)] = 0x7FC0
    return out


def targeted_decoder_receipts(ctx, rng):
    fx = decoder_receipt_fixture()
    n = fx["pairs"]
    spec_s = make_spec_custom("receipt_fp4_score", "score", 4, n,
                              np.full(4, n, np.int64), np.zeros(4, np.int64), keys=False)
    res_s = run_pair_custom(ctx, spec_s, fx["q"], fx["w"], spec_s["vis"], spec_s["base"],
                            fx["codes"], fx["scales"])
    check_pair_record("decoder receipts 16 codes x 256 scales (score, one-hot Q+1/-1)", spec_s, res_s,
                      "target:decoder_receipt_score")
    out_eq = bool(np.array_equal(raw_bits(res_s["tri_out"]), raw_bits(res_s["hip_out"])))
    ok_s = bool(out_eq and res_s["var"] is not None)
    record_check("target:decoder_receipt_score:summary", ok_s, status="PASS" if ok_s else "FAIL",
                 case="decoder receipts all (code,scale) pairs: one-hot Q(+1,-1)/w, Triton compare",
                 pairs=n, rows=4, q_signs="+1,-1",
                 heads="0,31", dims="0,127", one_hot_weights=True,
                 bits_not_visible=fx["bits_not_visible"],
                 triton_variant=None if res_s["var"] is None else res_s["var"].get("hash", "")[:16],
                 triton_variant_hash="" if res_s["var"] is None else str(res_s["var"].get("hash", "")),
                 fma_side_mask=spec_s.get("fma_side_mask"),
                 triton_hsaco_sha256=triton_variant_sha(res_s["var"]))
    spec_k = make_spec_custom("receipt_fp4_keys", "keys", 4, n,
                              np.full(4, n, np.int64), np.zeros(4, np.int64),
                              keys=True, tmax=True)
    res_k = run_pair_custom(ctx, spec_k, fx["q"], fx["w"], spec_k["vis"], spec_k["base"],
                            fx["codes"], fx["scales"])
    check_pair_record("decoder receipts 16 codes x 256 scales (keys+tmax, one-hot Q+1/-1)", spec_k, res_k,
                      "target:decoder_receipt_keys")
    out_eq_k = bool(np.array_equal(raw_bits(res_k["tri_out"]), raw_bits(res_k["hip_out"])))
    ok_k = bool(out_eq_k and res_k["var"] is not None)
    record_check("target:decoder_receipt_keys:summary", ok_k, status="PASS" if ok_k else "FAIL",
                 case="decoder receipts all (code,scale) pairs keys+tmax: one-hot Q(+1,-1)/w, Triton compare",
                 pairs=n, rows=4, q_signs="+1,-1",
                 heads="0,31", dims="0,127", one_hot_weights=True,
                 bits_not_visible=fx["bits_not_visible"],
                 triton_variant=None if res_k["var"] is None else res_k["var"].get("hash", "")[:16],
                 triton_variant_hash="" if res_k["var"] is None else str(res_k["var"].get("hash", "")),
                 fma_side_mask=spec_k.get("fma_side_mask"),
                 triton_hsaco_sha256=triton_variant_sha(res_k["var"]))


def decoder_probe_hsaco_path(explicit=None):
    if explicit:
        return Path(explicit)
    env = os.environ.get("TRI_DEC_PROBE_HSACO")
    if env:
        return Path(env)
    root = Path(os.environ.get("TRI_WORK", Path.home() / "tfp" / "tri"))
    return root / "build" / "dec_probe.hsaco"


def decoder_probe_fixture():
    """All 16 E2M1 codes x 256 E8M0 scales (4096 pairs, 128 bf16 each).

    Pair index p = code*256 + scale_byte.  Each of the 64 code bytes carries `code` in its low
    nibble and `(code+1)&15` in its high nibble, so both nibble paths, all 16 code values and
    every byte position (including all 4 u32 words/quads) appear; all four scale bytes are
    `scale_byte` so every (code, scale) pair is tested in every scale byte position.
    """
    n = 16 * 256
    codes = np.empty((n, ID // 2), dtype=np.uint8)
    scales = np.empty((n, ID // 32), dtype=np.uint8)
    for code in range(16):
        hi = (code + 1) & 15
        packed = np.uint8((code & 0x0F) | (hi << 4))
        for e in range(256):
            p = code * 256 + e
            codes[p, :] = packed
            scales[p, :] = np.uint8(e)
    return {"n": n, "pairs": n, "codes": codes, "scales": scales,
            "codes_per_pair": ID // 2, "scales_per_pair": ID // 32,
            "low_nibble_code": lambda code: code,
            "high_nibble_code": lambda code: (code + 1) & 15}


def decode_rule_bf16_words(codes, scales):
    """Deployed decode rule as raw bf16 words: bf16_rne(e2m1(code) * bitcast_f32(scale << 23)),
    NaN -> 0x7fff, signed zero/subnormal/overflow preserved by the fp32->bf16 RNE."""
    codes = np.asarray(codes, dtype=np.uint8)
    scales = np.asarray(scales, dtype=np.uint8)
    if codes.ndim == 1:
        codes = codes[None, :]
        scales = scales[None, :]
    lo_nib = codes & np.uint8(0x0F)
    hi_nib = codes >> np.uint8(4)
    sl = np.repeat(R.e8m0_f32(scales[:, 0:2]), 32, axis=1)
    sh = np.repeat(R.e8m0_f32(scales[:, 2:4]), 32, axis=1)
    with np.errstate(invalid="ignore", over="ignore"):
        klo = R.e2m1_f32(lo_nib) * sl
        khi = R.e2m1_f32(hi_nib) * sh
    return np.concatenate([R.f32_to_bf16_bits(klo), R.f32_to_bf16_bits(khi)], axis=1)


def decoder_probe_expected(fx):
    """Expected raw bf16 words [pairs, 128] for the probe fixture (deployed rule, both nibbles)."""
    return decode_rule_bf16_words(fx["codes"], fx["scales"])


def decoder_probe_compare(got_dense, got_cand, expected):
    got_d = np.asarray(got_dense, dtype=np.uint16)
    got_c = np.asarray(got_cand, dtype=np.uint16)
    exp = np.asarray(expected, dtype=np.uint16)
    if got_d.shape != exp.shape or got_c.shape != exp.shape:
        return {"ok": False, "shape_ok": False, "dense_shape": list(got_d.shape),
                "cand_shape": list(got_c.shape), "expected_shape": list(exp.shape),
                "dense_mismatches": None, "cand_mismatches": None,
                "dense_cand_mismatches": None, "words_compared": 0, "pairs": int(exp.shape[0]),
                "mismatch_samples": []}
    d_bad = got_d != exp
    c_bad = got_c != exp
    x_bad = got_d != got_c
    samples = []
    both = np.argwhere(d_bad | c_bad | x_bad)
    for p, d in both[:12]:
        samples.append({"pair": int(p), "code": int(p // 256), "scale": int(p % 256),
                        "dim": int(d), "dense": f"0x{int(got_d[p, d]):04x}",
                        "cand": f"0x{int(got_c[p, d]):04x}", "want": f"0x{int(exp[p, d]):04x}"})
    nd, nc, nx = int(d_bad.sum()), int(c_bad.sum()), int(x_bad.sum())
    return {"ok": bool(nd == 0 and nc == 0 and nx == 0), "shape_ok": True,
            "dense_mismatches": nd, "cand_mismatches": nc, "dense_cand_mismatches": nx,
            "words_compared": int(exp.size), "pairs": int(exp.shape[0]),
            "mismatch_samples": samples}


def targeted_decoder_probe(ctx, rng):
    """M3 direct decoder receipt: test-only dec_probe.hsaco runs the SAME decode16/RegKeySource
    code paths both production symbols use and writes raw bf16 words for all 16 codes x 256
    scales, both nibbles, mixed byte positions.  Compared bitwise against the deployed rule."""
    path = decoder_probe_hsaco_path()
    case = "decoder probe: raw bf16 words 16 codes x 256 scales, dense stage + candidate register paths"
    if not Path(path).is_file():
        record_check("target:decoder_probe", None, status="INCOMPLETE", case=case,
                     reason=f"test-only dec_probe.hsaco absent at {path}",
                     probe_hsaco=str(path))
        return
    try:
        import ctypes
        fx = decoder_probe_fixture()
        n = fx["n"]
        expected = decoder_probe_expected(fx)
        codes_b = H.Buf.of(fx["codes"])
        scales_b = H.Buf.of(fx["scales"])
        out_d = H.Buf(n * ID * 2)
        out_c = H.Buf(n * ID * 2)
        mod = H.Module(Path(path).read_bytes())
        fn_d = mod.function("tf_ds_dec_probe_dense")
        fn_c = mod.function("tf_ds_dec_probe_cand")
        pack = [ctypes.c_uint64(codes_b.ptr), ctypes.c_uint64(scales_b.ptr),
                ctypes.c_uint64(out_d.ptr), ctypes.c_int32(n)]
        H.launch(fn_d, (cdiv(4 * n, 256), 1, 1), (256, 1, 1), 0, pack)
        H.sync()
        pack_c = [ctypes.c_uint64(codes_b.ptr), ctypes.c_uint64(scales_b.ptr),
                  ctypes.c_uint64(out_c.ptr), ctypes.c_int32(n)]
        H.launch(fn_c, (cdiv(n, 256), 1, 1), (256, 1, 1), 0, pack_c)
        H.sync()
        got_d = out_d.download((n, ID), np.uint16)
        got_c = out_c.download((n, ID), np.uint16)
        cmp = decoder_probe_compare(got_d, got_c, expected)
        ok = bool(cmp.pop("ok"))  # passed once as record_check's ok, not again in **cmp
        probe_sha = DA.sha256_file(path)
        record_check("target:decoder_probe", ok, status="PASS" if ok else "FAIL",
                     case=case, probe_hsaco=str(path), probe_hsaco_sha256=probe_sha,
                     **cmp)
    except Exception as e:  # noqa: BLE001 - a probe load/launch error is a FAIL of the required check
        record_check("target:decoder_probe", False, status="FAIL", case=case,
                     probe_hsaco=str(path), error=str(e)[:300])


def targeted_head_dim_distinct(ctx, rng):
    fx = head_dim_operand_fixture()
    rows, n = fx["rows"], fx["n"]
    spec_s = make_spec_custom("head_dim_distinct_score", "score", rows, n, fx["vis"], fx["base"], keys=False)
    res_s = run_pair_custom(ctx, spec_s, fx["q"], fx["w"], fx["vis"], fx["base"], fx["codes"], fx["scales"])
    check_pair_record("head/dimension-distinct operands (scores)", spec_s, res_s,
                      "target:head_dim_score")
    ok_sf = bool(np.array_equal(raw_bits(res_s["tri_out"]), raw_bits(res_s["hip_out"])) and
                 fx["distinct_q"] > 16 and fx["distinct_w"] > 4)
    record_check("target:head_dim_score:fixture", ok_sf, status="PASS" if ok_sf else "FAIL",
                 case="head/dimension-distinct operand fixture (score)",
                 distinct_q=fx["distinct_q"], distinct_w=fx["distinct_w"], rows=rows,
                 triton_variant=None if res_s["var"] is None else str(res_s["var"].get("hash", ""))[:16],
                 triton_variant_hash="" if res_s["var"] is None else str(res_s["var"].get("hash", "")),
                 fma_side_mask=spec_s.get("fma_side_mask"))
    spec_k = make_spec_custom("head_dim_distinct_keys", "keys", rows, n, fx["vis"], fx["base"],
                              keys=True, tmax=True)
    res_k = run_pair_custom(ctx, spec_k, fx["q"], fx["w"], fx["vis"], fx["base"], fx["codes"], fx["scales"])
    check_pair_record("head/dimension-distinct operands (keys+tmax)", spec_k, res_k,
                      "target:head_dim_keys")
    ok_kf = bool(np.array_equal(raw_bits(res_k["tri_out"]), raw_bits(res_k["hip_out"])))
    record_check("target:head_dim_keys:fixture", ok_kf, status="PASS" if ok_kf else "FAIL",
                 case="head/dimension-distinct operand fixture (keys+tmax)",
                 distinct_q=fx["distinct_q"], distinct_w=fx["distinct_w"], rows=rows,
                 triton_variant=None if res_k["var"] is None else str(res_k["var"].get("hash", ""))[:16],
                 triton_variant_hash="" if res_k["var"] is None else str(res_k["var"].get("hash", "")),
                 fma_side_mask=spec_k.get("fma_side_mask"))


def rotation_orders(rows=8):
    """Permutations placing the distinguished row (index 0) in every slot of an `rows`-row group."""
    others = [i for i in range(rows) if i != 0]
    orders = []
    for slot in range(rows):
        order = others[:slot] + [0] + others[slot:]
        orders.append(order)
    return orders


def targeted_row_rotation(ctx, rng):
    rows, n = 8, 512
    pool_rows = 4096
    codes_np, scales_np = build_pool(rng, pool_rows, fast=True)
    q = C_rand_bf16_local(rng, (rows, IH, ID), 0.5)
    w = C_rand_bf16_local(rng, (rows, IH), 0.2)
    # row0 (distinguished) base 2048 vis 200; others include dead/live and mixed bases
    vis = np.array([200, 512, 0, 300, 512, 0, 128, 511], np.int64)
    base = np.array([2048, 0, 2048, 1024, 0, 1024, 2048, 0], np.int64)
    spec = make_spec_custom("row_rotation", "keys", rows, n, vis, base, keys=True, tmax=True)
    res = run_pair_custom(ctx, spec, q, w, vis, base, codes_np, scales_np)
    check_pair_record("distinguished row rotated in 8-row group (baseline)", spec, res,
                      "target:row_rotation")
    codes_b, scales_b = res["codes_b"], res["scales_b"]
    base_o2d = res["hip_out"][:rows * n].reshape(rows, n)
    base_t2d = res["hip_tm"][:rows * spec["nt_alloc"]].reshape(rows, spec["nt_alloc"])
    # alone
    ib0 = InputBufs(q[0:1], w[0:1], vis[0:1], base[0:1])
    alone_o, alone_t = run_hip_fresh(ctx, spec, ib0, codes_b.ptr, scales_b.ptr, rows=1)
    alone_o2d = alone_o[:n].reshape(1, n)
    alone_t2d = alone_t[:spec["nt_alloc"]].reshape(1, spec["nt_alloc"])
    ok = True
    ok = ok and bool(np.array_equal(raw_bits(alone_o2d[0]), raw_bits(base_o2d[0])) and
                     np.array_equal(raw_bits(alone_t2d[0]), raw_bits(base_t2d[0])) and
                     tail_sentinel_ok(alone_o[n:], spec["out_dtype"]) and
                     tail_sentinel_ok(alone_t[spec["nt_alloc"]:], np.int64))
    for slot, order in enumerate(rotation_orders(rows)):
        perm = np.asarray(order, dtype=np.int64)
        ibp = InputBufs(q[perm], w[perm], vis[perm], base[perm])
        p_o, p_t = run_hip_fresh(ctx, spec, ibp, codes_b.ptr, scales_b.ptr)
        p_o2d = p_o[:rows * n].reshape(rows, n)
        p_t2d = p_t[:rows * spec["nt_alloc"]].reshape(rows, spec["nt_alloc"])
        same = bool(np.array_equal(raw_bits(p_o2d[slot]), raw_bits(base_o2d[0])) and
                    np.array_equal(raw_bits(p_t2d[slot]), raw_bits(base_t2d[0])) and
                    tail_sentinel_ok(p_o[rows * n:], spec["out_dtype"]) and
                    tail_sentinel_ok(p_t[rows * spec["nt_alloc"]:], np.int64))
        if not same:
            ok = False
            print(f"[row-rotation] distinguished row mismatch at slot {slot}")
    record_check("target:row_rotation:rotation", bool(ok), status="PASS" if ok else "FAIL",
                 case="distinguished row rotated through every slot of an 8-row group",
                 slots=rows)


def interleaved_dead_live_fixture():
    """Repeated/interleaved bases with dead (vis=0) and live siblings sharing a base; max extent tight."""
    n = 512
    base = np.array([0, 1024, 0, 2048, 1024, 0, 2048, 1024], np.int64)
    vis = np.array([512, 0, 300, 512, 256, 512, 0, 400], np.int64)
    pool_rows = int(np.max(base + vis))
    return {"n": n, "base": base, "vis": vis, "pool_rows": pool_rows, "rows": 8,
            "dead_rows": [int(i) for i in np.nonzero(vis == 0)[0]],
            "repeated_bases": sorted(set(base.tolist()))}


def targeted_bases_interleaved(ctx, rng):
    fx = interleaved_dead_live_fixture()
    rows, n = fx["rows"], fx["n"]
    pool_rows = fx["pool_rows"]
    codes_np, scales_np = build_pool(rng, pool_rows, fast=True)
    q = C_rand_bf16_local(rng, (rows, IH, ID), 0.5)
    w = C_rand_bf16_local(rng, (rows, IH), 0.2)
    for kind, kw in (("keys", dict(keys=True, tmax=True, dead_pad=True)), ("score", dict(keys=False))):
        name = f"bases_interleaved_{kind}"
        spec = make_spec_custom(name, kind, rows, n, fx["vis"], fx["base"], **kw)
        res = run_pair_custom(ctx, spec, q, w, fx["vis"], fx["base"], codes_np, scales_np)
        prefix = f"target:interleaved_{kind}"
        check_pair_record(f"interleaved/repeated bases dead/live siblings ({kind})", spec, res, prefix)
        base_o2d = res["hip_out"][:rows * spec["out_elems"]].reshape(rows, spec["out_elems"])
        base_t2d = res["hip_tm"][:rows * spec["nt_alloc"]].reshape(rows, spec["nt_alloc"])
        ok = True
        for r in range(rows):
            ib = InputBufs(q[r:r + 1], w[r:r + 1], fx["vis"][r:r + 1], fx["base"][r:r + 1])
            o, t = run_hip_fresh(ctx, spec, ib, res["codes_b"].ptr, res["scales_b"].ptr, rows=1)
            o2d = o[:spec["out_elems"]].reshape(1, spec["out_elems"])
            t2d = t[:spec["nt_alloc"]].reshape(1, spec["nt_alloc"])
            if not (np.array_equal(raw_bits(o2d[0]), raw_bits(base_o2d[r])) and
                    np.array_equal(raw_bits(t2d[0]), raw_bits(base_t2d[r])) and
                    tail_sentinel_ok(o[spec["out_elems"]:], spec["out_dtype"]) and
                    tail_sentinel_ok(t[spec["nt_alloc"]:], np.int64)):
                ok = False
                print(f"[bases-interleaved] row {r} alone mismatch in {name}")
        record_check(f"target:interleaved_{kind}:siblings", bool(ok), status="PASS" if ok else "FAIL",
                     case=f"interleaved/repeated bases with dead/live siblings ({kind})",
                     rows=rows, dead_rows=fx["dead_rows"])


def targeted_graph_replay(ctx, rng):
    """Capture one HIP launch of the decode kernel into a graph, then replay it with changed
    base/vis device-buffer contents and compare raw bits with eager launches on the new inputs."""
    rows, n, pool_rows = 8, 512, 1536
    codes_np, scales_np = build_pool(rng, pool_rows, fast=True)
    codes_b = H.Buf.of(codes_np); scales_b = H.Buf.of(scales_np)
    q = C_rand_bf16_local(rng, (rows, IH, ID), 0.5)
    w = C_rand_bf16_local(rng, (rows, IH), 0.2)
    base0 = np.array([0, 512, 0, 512, 1024, 1024, 0, 512], np.int64)
    vis0 = np.array([512, 512, 0, 300, 512, 512, 128, 512], np.int64)
    q_b = H.Buf.of(q); w_b = H.Buf.of(w)
    base_b = H.Buf.of(base0); vis_b = H.Buf.of(vis0)
    itemsize = 8
    out_words = rows * n + TAIL_WORDS
    nt = cdiv(n, BN)
    tm_words = rows * nt + TAIL_WORDS
    graph_out = H.Buf(out_words * itemsize); graph_tm = H.Buf(tm_words * 8)
    eager_out = H.Buf(out_words * itemsize); eager_tm = H.Buf(tm_words * 8)
    spec = make_spec_custom("graph_replay", "keys", rows, n, vis0, base0, keys=True, tmax=True, dead_pad=True)
    common_kw = dict(q=q_b.ptr, k=codes_b.ptr, ks=scales_b.ptr, w=w_b.ptr, vis=vis_b.ptr, base=base_b.ptr,
                     rows=rows, n=n, flags=spec["flags"], cs=0, cb=CB, cbs=0, nout=0)
    plan_graph = DA.launch_plan(ctx.handle, out=graph_out.ptr, tmax=graph_tm.ptr, cand=vis_b.ptr, cblk=vis_b.ptr,
                                **common_kw)
    plan_eager = DA.launch_plan(ctx.handle, out=eager_out.ptr, tmax=eager_tm.ptr, cand=vis_b.ptr, cblk=vis_b.ptr,
                                **common_kw)
    stream = None
    graph = exec_graph = None
    try:
        stream = DA.hip_create_stream(H)
        DA.hip_stream_sync(stream)
        DA.hip_begin_capture(stream, 2)
        launcher = lambda fn, grid, block, shared, packed: DA.prepack(fn, grid, block, shared, packed).enqueue(stream=stream)
        DA.exec_plan(plan_graph, launcher=launcher, capture=getattr(ctx, "capture", None))
        graph = DA.hip_end_capture(stream)
        exec_graph = DA.hip_instantiate_graph(graph)
        DA.hip_graph_upload(exec_graph, stream)
        DA.hip_stream_sync(stream)
    except Exception as e:  # noqa: BLE001
        record_check("target:graph_replay", False, status="FAIL",
                     case="HIP graph capture/replay with changed bases/vis",
                     error=("graph capture/instantiate failed: " + str(e))[:200])
        if exec_graph:
            DA.hip_graph_exec_destroy(exec_graph)
        if graph:
            DA.hip_graph_destroy(graph)
        if stream:
            DA.hip_stream_destroy(stream)
        return
    replay_sets = [
        (base0, vis0),
        (np.array([512, 512, 1024, 0, 512, 1024, 512, 0], np.int64),
         np.array([512, 512, 512, 300, 512, 0, 128, 512], np.int64)),
        (np.array([512, 0, 1024, 512, 0, 1024, 512, 1024], np.int64),
         np.array([100, 512, 512, 512, 0, 0, 128, 512], np.int64)),
    ]
    ok = True
    details = []
    try:
        for si, (b_new, v_new) in enumerate(replay_sets):
            base_b.upload(b_new)
            vis_b.upload(v_new)
            H.sync()
            graph_out.fill(SENTINEL_BYTE); graph_tm.fill(SENTINEL_BYTE)
            DA.hip_graph_launch(exec_graph, stream)
            DA.hip_stream_sync(stream)
            go = download_full(graph_out, out_words, np.int64)
            gt = download_full(graph_tm, tm_words, np.int64)
            eager_out.fill(SENTINEL_BYTE); eager_tm.fill(SENTINEL_BYTE)
            DA.exec_plan(plan_eager, capture=getattr(ctx, "capture", None))
            H.sync()
            eo = download_full(eager_out, out_words, np.int64)
            et = download_full(eager_tm, tm_words, np.int64)
            same = bool(np.array_equal(raw_bits(go), raw_bits(eo)) and
                        np.array_equal(raw_bits(gt), raw_bits(et)))
            details.append({"replay": si, "equal": same})
            if not same:
                ok = False
                print(f"[graph-replay] replay {si} graph != eager")
    finally:
        if exec_graph:
            DA.hip_graph_exec_destroy(exec_graph)
        if graph:
            DA.hip_graph_destroy(graph)
        if stream:
            DA.hip_stream_destroy(stream)
    record_check("target:graph_replay", bool(ok), status="PASS" if ok else "FAIL",
                 case="HIP graph capture/replay with changed bases/vis",
                 replays=len(replay_sets), details=details)


# ---- pool builder ------------------------------------------------------------------------------------------------

def build_pool(rng, rows, chunk=65536, fast=False):
    if fast:
        codes = rng.integers(0, 256, size=(rows, ID // 2), dtype=np.uint8)
        sc = rng.integers(-4, 5, size=(rows, ID // 32), dtype=np.int64) + 120
        scales = np.clip(sc, 2, 252).astype(np.uint8)
        return codes, scales
    codes = np.empty((rows, ID // 2), dtype=np.uint8)
    scales = np.empty((rows, ID // 32), dtype=np.uint8)
    off = 0
    while off < rows:
        m = min(chunk, rows - off)
        c, s, deq = TI.make_pool(m)
        codes[off:off + m] = np.asarray(c, dtype=np.uint8)
        scales[off:off + m] = np.asarray(s, dtype=np.uint8)
        del deq
        off += m
    return codes, scales


# ---- main cell runner --------------------------------------------------------------------------------------------

def run_cell(ctx, spec, codes_np, scales_np, codes_buf, scales_buf, rng, args, diag_tot, stats=None):
    tag = spec["name"]
    cid = spec.get("id", tag)
    # upload cell inputs
    inputs = gen_inputs(spec, rng)
    q, w, vis, base, cand, cblk = inputs
    ibufs = InputBufs(q, w, vis, base, cand, cblk)
    rows = spec["rows"]
    itemsize = np.dtype(spec["out_dtype"]).itemsize
    out_words = rows * spec["out_elems"] + TAIL_WORDS
    tm_words = rows * spec["nt_alloc"] + TAIL_WORDS
    tri_out_b = H.Buf(out_words * itemsize); tri_tm_b = H.Buf(tm_words * 8)
    hip_out_b = H.Buf(out_words * itemsize); hip_tm_b = H.Buf(tm_words * 8)
    tri_out_b.fill(SENTINEL_BYTE); tri_tm_b.fill(SENTINEL_BYTE)
    try:
        var = triton_launch(spec, ibufs, tri_out_b, tri_tm_b, codes_buf.ptr, scales_buf.ptr)
    except KeyError as e:
        record_check(f"cell:{cid}:triton", False, status="FAIL",
                     case=tag + " Triton exact variant", error=str(e)[:300])
        return
    tri_sha = triton_variant_sha(var)
    tri_out = download_full(tri_out_b, out_words, spec["out_dtype"])
    tri_tm = download_full(tri_tm_b, tm_words, np.int64)
    try:
        spec["fma_side_mask"] = int(variant_fma_mask(triton_fn_for_spec(spec), var))
        spec["triton_variant_hash"] = str(var.get("hash", ""))
    except Exception as e:  # noqa: BLE001 - a variant absent from the table is a FAIL record, never a silent 0
        dump_path = save_fail_dump(spec, tri_out, None, tri_tm, None, q, w, vis, base,
                                   cand, cblk, slug=cid)
        record_check(f"cell:{cid}:bit", False, status="FAIL",
                     case=tag + " BIT-IDENTICAL raw bytes vs Triton",
                     error=f"Triton variant missing from index_fma_sides.json: {e}",
                     triton_variant=str(var.get("hash", ""))[:16],
                     triton_variant_hash=str(var.get("hash", "")),
                     fma_side_mask=None, dump_path=dump_path,
                     triton_hsaco_sha256=tri_sha)
        return
    # HIP auto split
    hip_out_b.fill(SENTINEL_BYTE); hip_tm_b.fill(SENTINEL_BYTE)
    hip_launch(ctx, spec, ibufs, hip_out_b, hip_tm_b, codes_buf.ptr, scales_buf.ptr)
    hip_out = download_full(hip_out_b, out_words, spec["out_dtype"])
    hip_tm = download_full(hip_tm_b, tm_words, np.int64)

    # BIT-IDENTICAL gate: raw bytes of complete buffers (including tail sentinel) + sentinel untouched
    out_eq = bool(np.array_equal(raw_bits(tri_out), raw_bits(hip_out)))
    tm_eq = bool(np.array_equal(raw_bits(tri_tm), raw_bits(hip_tm)))
    hip_o2d = hip_out[:rows * spec["out_elems"]].reshape(rows, spec["out_elems"])
    hip_t2d = hip_tm[:rows * spec["nt_alloc"]].reshape(rows, spec["nt_alloc"])
    tri_o2d = tri_out[:rows * spec["out_elems"]].reshape(rows, spec["out_elems"])
    tri_t2d = tri_tm[:rows * spec["nt_alloc"]].reshape(rows, spec["nt_alloc"])
    omask = expected_out_mask(spec)
    tmask = expected_tmax_mask(spec)
    sent = np.uint64(0x5A5A5A5A5A5A5A5A) if spec["out_dtype"] == np.int64 else np.uint32(0x5A5A5A5A)
    sent_tm = np.uint64(0x5A5A5A5A5A5A5A5A)
    hip_untouched = bool(np.all(raw_bits(hip_o2d)[~omask] == sent)) and bool(np.all(raw_bits(hip_out[-TAIL_WORDS:]) == sent))
    tri_untouched = bool(np.all(raw_bits(tri_o2d)[~omask] == sent)) and bool(np.all(raw_bits(tri_out[-TAIL_WORDS:]) == sent))
    hip_tm_untouched = bool(np.all(raw_bits(hip_t2d)[~tmask] == sent_tm)) and bool(np.all(raw_bits(hip_tm[-TAIL_WORDS:]) == sent_tm))
    tri_tm_untouched = bool(np.all(raw_bits(tri_t2d)[~tmask] == sent_tm)) and bool(np.all(raw_bits(tri_tm[-TAIL_WORDS:]) == sent_tm))
    bit_ok = bool(out_eq and tm_eq and hip_untouched and tri_untouched and hip_tm_untouched and tri_tm_untouched)
    dump_path = None
    if not bit_ok:
        dump_path = save_fail_dump(spec, tri_out, hip_out, tri_tm, hip_tm, q, w, vis, base,
                                   cand, cblk, slug=cid)
    record_check(f"cell:{cid}:bit", bit_ok, status="PASS" if bit_ok else "FAIL",
                 case=tag + " BIT-IDENTICAL raw bytes vs Triton",
                 out_bytes_equal=out_eq, tmax_bytes_equal=tm_eq,
                 hip_untouched_ok=hip_untouched, triton_untouched_ok=tri_untouched,
                 hip_tmax_untouched_ok=hip_tm_untouched, triton_tmax_untouched_ok=tri_tm_untouched,
                 triton_variant=var.get("hash", "")[:16],
                 triton_variant_hash=str(var.get("hash", "")),
                 fma_side_mask=int(spec["fma_side_mask"]),
                 dump_path=dump_path,
                 triton_hsaco_sha256=tri_sha)
    if stats is not None:
        stats["bit_identical_records"] = stats.get("bit_identical_records", 0) + 1
        if not bit_ok:
            stats["bit_identical_failed"] = stats.get("bit_identical_failed", 0) + 1

    # exact masks / key index bits / tile maxima / PAD / sentinel untouched (oracle)
    struct_ok, details = structural_check(spec, hip_o2d, hip_t2d, cblk)
    struct_ok = bool(struct_ok and hip_untouched and hip_tm_untouched)
    record_check(f"cell:{cid}:struct", struct_ok, status="PASS" if struct_ok else "FAIL",
                 case=tag + " exact masks/key index bits/tmax/PAD/sentinel", **details)

    # determinism: two HIP runs
    hip_out_b.fill(SENTINEL_BYTE); hip_tm_b.fill(SENTINEL_BYTE)
    hip_launch(ctx, spec, ibufs, hip_out_b, hip_tm_b, codes_buf.ptr, scales_buf.ptr)
    hip_out2 = download_full(hip_out_b, out_words, spec["out_dtype"])
    hip_tm2 = download_full(hip_tm_b, tm_words, np.int64)
    det_ok = bool(np.array_equal(raw_bits(hip_out), raw_bits(hip_out2)) and
                  np.array_equal(raw_bits(hip_tm), raw_bits(hip_tm2)))
    record_check(f"cell:{cid}:determinism", det_ok, status="PASS" if det_ok else "FAIL",
                 case=tag + " determinism (two runs)")

    # split invariance (auto vs splits 1 and 7); required check id cell:*:split is missing if skipped
    if args.invariance != "off":
        do_splits = args.invariance == "full" or spec["rows"] * spec["out_elems"] <= (1 << 21)
        if do_splits:
            split_ok = True
            for sp in (1, 7):
                hip_out_b.fill(SENTINEL_BYTE); hip_tm_b.fill(SENTINEL_BYTE)
                hip_launch(ctx, spec, ibufs, hip_out_b, hip_tm_b, codes_buf.ptr, scales_buf.ptr, splits=sp)
                o = download_full(hip_out_b, out_words, spec["out_dtype"])
                t = download_full(hip_tm_b, tm_words, np.int64)
                split_ok = split_ok and bool(np.array_equal(raw_bits(hip_out), raw_bits(o)) and
                                              np.array_equal(raw_bits(hip_tm), raw_bits(t)))
            record_check(f"cell:{cid}:split", split_ok, status="PASS" if split_ok else "FAIL",
                         case=tag + " split invariance (auto,1,7)")

    # BOUND gate
    if args.bound != "off":
        bound_check(spec, q, w, codes_np, scales_np, hip_out, cblk, args.bound)

    # row invariance selected cells
    if spec["row_inv"]:
        ok = row_invariance_check(ctx, spec, inputs, ibufs, codes_buf.ptr, scales_buf.ptr,
                                  hip_out, hip_tm)
        record_check(f"cell:{cid}:rowinv", ok, status="PASS" if ok else "FAIL",
                     case=tag + " row invariance (alone/group/permuted streams)")

    # near-tie diagnostics (informational)
    d = near_tie_diag(spec, tri_o2d, hip_o2d, cblk)
    if d:
        record_info(tag + " near-tie diagnostic", **d)
        diag_tot["cells"] += 1
        for k in ("score_bit_diff", "score_bit_diff_rows", "top512_symdiff", "top512_rows_flip",
                  "cand_block_symdiff", "cand_block_rows_flip", "cand_fast_mask_diff"):
            diag_tot[k] += int(d.get(k, 0))
        diag_tot["max_abs_finite"] = max(diag_tot["max_abs_finite"], float(d.get("max_abs_finite", 0.0)))

    del ibufs, tri_out_b, tri_tm_b, hip_out_b, hip_tm_b, tri_out, tri_tm, hip_out, hip_tm, hip_out2, hip_tm2
    del q, w, cand, cblk, inputs
    spec["_cand_np"] = None
    spec["_cblk_np"] = None


# ---- main --------------------------------------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="GPU correctness test for the decode HIP indexer")
    ap.add_argument("--run-id", default=None,
                    help="lead-supplied window/run identifier (else generated); shared with negative control and bench")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--hsaco", default=None, help="override TRI_INDEX_DEC_HSACO")
    ap.add_argument("--fast-pool", action="store_true",
                    help="build fast random E2M1/E8M0 pool instead of t_index.make_pool chunks")
    ap.add_argument("--pool-chunk", type=int, default=65536)
    ap.add_argument("--cells", default=None, help="comma list of name substrings")
    ap.add_argument("--contexts", default=None, help="comma list: 16K,76K,131K,156K,262K,312K,boundary,edge")
    ap.add_argument("--kinds", default=None, help="comma list: score,keys,cand,cblk")
    ap.add_argument("--layouts", default=None, help="comma list of layout names")
    ap.add_argument("--bound", choices=("auto", "full", "off"), default="auto",
                    help="FP64 bound rows: auto (all small/few-row cells, one row per stream large), full, off")
    ap.add_argument("--invariance", choices=("auto", "full", "off"), default="full",
                    help="split invariance all cells (full, required for PASS) or diagnostic auto/off (auto skips "
                         "cells >2M output words -> INCOMPLETE because required split checks are missing)")
    ap.add_argument("--targeted", choices=("on", "off"), default="on")
    ap.add_argument("--negative-control", action="store_true",
                    help="run only the first-in-window M2 negative-control one-key over-read probe and exit")
    ap.add_argument("--include-cap", action="store_true",
                    help="also include heavy 1048527/524263 non-power-of-two cap boundary cells")
    ap.add_argument("--list-cells", action="store_true")
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument("--dump-dir", default=None,
                    help="on any FAIL bit record save npz with both outputs, tmax, inputs and spec")
    return ap.parse_args(argv)


def main(argv=None):
    global RUN_ID, RUN_META, RUN_RECORDS, TRITON_HSACO_SHA, DUMP_DIR
    args = parse_args(argv)
    DUMP_DIR = Path(args.dump_dir) if args.dump_dir else None
    cells = build_cells(args)
    if args.max_cells and len(cells) > args.max_cells:
        cells = cells[:args.max_cells]
    if args.list_cells:
        for i, s in enumerate(cells):
            print(f"{i:3d} {s['name']} kind={s['kind']} rows={s['rows']} n={s['n']} flags={s['flags']} "
                  f"tmax={s['tmax']} dead_pad={s['dead_pad']} cand={s['cand']} cblk={s['cblk']}")
        print(f"total cells: {len(cells)}")
        return 0
    if not cells and args.targeted == "off" and not args.negative_control:
        raise SystemExit("no cells after filters")

    RUN_ID = DA.normalize_run_id(args.run_id) if args.run_id else DA.new_run_id()
    RUN_RECORDS = []
    TRITON_HSACO_SHA.clear()
    RUN_META = {}

    init_gpu_modules()
    C.log_open("t_hipdecode")
    rng = np.random.default_rng(args.seed)
    kit_dir = getattr(getattr(C, "KIT", None), "dir", None)
    if args.negative_control:
        RUN_META.update(DA.identity_meta(RUN_ID, hip=H, kit_dir=kit_dir, hsaco_sha256=None))
        C.gpu_lock()
        load = C.quiet_window("decode-index-negative-control")
        rec(case="setup-negative-control", ok=None, status="INFO", load=load, seed=args.seed)
        verdict = negative_control_guard(None, rng)
        rc = C.done()
        sys.exit(0 if verdict.get("status") == "PASS" and rc == 0 else 1)
    loaded = DA.load_kernel(args.hsaco, verbose=True)
    if loaded is None:
        RUN_META.update(DA.identity_meta(RUN_ID, hip=H, kit_dir=kit_dir, hsaco_sha256=None))
        rec(case="setup", ok=False, status="FAIL",
            error=f"HIP decode hsaco absent at {DA.hsaco_path(args.hsaco)}")
        C.done()
        sys.exit(1)
    ctx = type("Ctx", (), {})()
    ctx.handle = loaded
    ctx.path = loaded.path
    ctx.mod = loaded.mod
    ctx.fn_dense = loaded.fn_dense
    ctx.fn_cand = loaded.fn_cand
    ctx.capture = DA.LaunchCapture("t_hipdecode")
    hsaco_sha256 = DA.sha256_file(ctx.path)
    RUN_META.update(DA.identity_meta(RUN_ID, hip=H, kit_dir=kit_dir, hsaco_sha256=hsaco_sha256))

    # pool sizing across all cells
    max_n = max([s["n"] for s in cells] + ([32768] if args.targeted == "on" else [0]))
    max_streams = max([len(s["rows_per_stream"]) for s in cells] + [4])
    pool_stride = ((max_n + 2047) // 2048) * 2048
    pool_rows = max_streams * pool_stride
    for s in cells:
        s["base"] = s["stream_idx"] * pool_stride

    t0 = time.time()
    codes_np, scales_np = build_pool(rng, pool_rows, chunk=args.pool_chunk, fast=args.fast_pool)
    print(f"[t_hipdecode] pool_rows={pool_rows} stride={pool_stride} built in {time.time()-t0:.1f}s", flush=True)
    C.gpu_lock()
    codes_buf = H.Buf.of(codes_np)
    scales_buf = H.Buf.of(scales_np)

    load = C.quiet_window("decode-index-correctness")

    diag_tot = {"cells": 0, "score_bit_diff": 0, "score_bit_diff_rows": 0,
                "top512_symdiff": 0, "top512_rows_flip": 0, "cand_block_symdiff": 0,
                "cand_block_rows_flip": 0, "cand_fast_mask_diff": 0, "max_abs_finite": 0.0}
    stats = {"matrix_cells": len(cells), "bit_identical_records": 0, "bit_identical_failed": 0}

    for ci, spec in enumerate(cells):
        print(f"[t_hipdecode] cell {ci+1}/{len(cells)} {spec['name']} rows={spec['rows']} n={spec['n']} "
              f"kind={spec['kind']}", flush=True)
        try:
            run_cell(ctx, spec, codes_np, scales_np, codes_buf, scales_buf, rng, args, diag_tot, stats)
        except Exception as e:  # noqa: BLE001 - record per-cell failure and continue
            record_check(f"cell:{spec.get('id', spec['name'])}:harness", False, status="FAIL",
                         case=spec["name"] + " harness", error=str(e)[:300])
        gc.collect()

    rec(kernel="aux.index_dec", case="near-tie diagnostics summary (HIP vs Triton)",
        ok=None, status="INFO", **diag_tot)

    if args.targeted == "on":
        for fn in (targeted_fp4_all_codes_scales, targeted_decoder_receipts, targeted_decoder_probe,
                   targeted_head_dim_distinct,
                   targeted_special_inputs, targeted_witness, targeted_row_rotation,
                   targeted_bases_interleaved, targeted_graph_replay, targeted_memory_safety):
            try:
                fn(ctx, rng)
            except Exception as e:  # noqa: BLE001
                record_check(fn.__name__ + ":harness", False, status="FAIL",
                             case=fn.__name__ + " harness", error=str(e)[:300])
            gc.collect()

    rec(case="setup", ok=None, status="INFO", cells=len(cells),
        pool_rows=pool_rows, pool_stride=pool_stride, fast_pool=args.fast_pool,
        bound=args.bound, invariance=args.invariance, targeted=args.targeted,
        hsaco=ctx.path, hsaco_sha256=hsaco_sha256, load=load, seed=args.seed,
        dump_dir=str(DUMP_DIR) if DUMP_DIR is not None else None,
        triton_hsaco_sha256=triton_hsaco_union())

    required = required_check_ids()
    ev = evaluate_suite(RUN_RECORDS, required, run_id=RUN_ID)
    bit_ids = [cid for cid in required if cid.startswith("cell:") and cid.endswith(":bit")]
    bit_pass = set()
    for r in RUN_RECORDS:
        cid = r.get("check_id")
        if cid in bit_ids and r.get("ok") is True and r.get("status") == "PASS":
            bit_pass.add(cid)
    all_bit_ok = bool(len(bit_pass) == len(bit_ids) and len(bit_ids) > 0)
    status = ev["status"]
    failures = len(C.FAILS)
    rec(kernel="aux.index_dec", check_id="summary", case="correctness summary",
        ok=bool(status == "PASS"), status=status,
        failures=failures, matrix_cells=stats["matrix_cells"],
        bit_identical_records=len(bit_pass),
        bit_identical_failed=stats["bit_identical_failed"],
        all_bit_identical_ok=all_bit_ok, full_matrix=bool(ev["full_matrix"]),
        required_total=ev["required_total"], required_passed=ev["required_passed"],
        required_failed=ev["required_failed"], required_incomplete=ev["required_incomplete"],
        required_missing=ev["required_missing"], missing_ids=ev["missing_ids"],
        incomplete_ids=ev["incomplete_ids"], failed_ids=ev["failed_ids"],
        reasons=ev["reasons"], hsaco_sha256=hsaco_sha256,
        triton_hsaco_sha256=triton_hsaco_union(), seed=args.seed,
        invariance=args.invariance, targeted=args.targeted, bound=args.bound)
    del codes_buf, scales_buf, codes_np, scales_np
    rc = C.done()
    sys.exit(0 if status == "PASS" and rc == 0 else 1)


if __name__ == "__main__":
    main()
