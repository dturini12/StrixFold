#!/usr/bin/env python3
"""CPU regression checks for the phase-2 harness fixes (cx2 C1, M1, M2, M3, M5, M6, N2).

Runs CPU-only, without HIP/ROCm: GPU modules are stubbed for imports that need them, and
every harness check is exercised on fake buffers / fake launchers.  The script is meant to
be run against BOTH the wave-1 harness files (must FAIL on the cx2 findings) and the fixed
patch files (must PASS).

Usage:
  ~/.venvs/freetoken/bin/python3 -B t_dec_harness_cpu.py [--harness-dir DIR] [--json OUT]
Default harness dir is this file's directory (the fixed patch dir).  Set --harness-dir (or
env DEC_HARNESS_DIR) to a directory containing the five harness modules to test that copy.
"""

import argparse
import contextlib
import copy
import csv
import ctypes
import dataclasses
import inspect
import io
import json
import math
import os
import sys
import tempfile
import traceback
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARGS = None


# ---- GPU-independent stubs for modules old/new harness files import ---------------------------------------------
class PtrStub:
    def __init__(self, addr, ty, buf=None):
        self.addr, self.ty, self.buf = int(addr), ty, buf


class BufStub:
    _next = 0x20000000

    def __init__(self, nbytes):
        self.nbytes = int(max(nbytes, 1))
        self.ptr = BufStub._next
        BufStub._next += ((self.nbytes + 4095) // 4096) * 4096
        self.data = None

    @staticmethod
    def of(arr):
        a = np.ascontiguousarray(arr)
        b = BufStub(a.nbytes)
        b.data = a
        b.ptr = 0x100000 + len(a.tobytes()) * 0 + id(a) % 0x100000
        return b

    def fill(self, byte):
        pass

    def download(self, shape, dtype, offset=0):
        return np.zeros(shape, dtype=dtype)


class EventStub:
    def __init__(self):
        self.h = object()

    def record(self):
        pass

    def ms_since(self, start):
        return 0.0


class ModuleStub:
    def __init__(self, image):
        self.image = image

    def function(self, name):
        return name


HIP_LAUNCH_LOG = []


def launch_stub(fn, grid, block, shared, packed):
    HIP_LAUNCH_LOG.append((fn, tuple(grid), tuple(block), int(shared), list(packed)))


def make_stubs():
    # hiprt stub
    h = types.ModuleType("hiprt")
    h.Ptr, h.P, h.Buf, h.Event = PtrStub, lambda b, ty, offset=0: PtrStub(b.ptr + offset, ty, b), BufStub, EventStub
    h.Module, h.launch, h.sync = ModuleStub, launch_stub, lambda: None
    h.time_ms = lambda fn, iters=50, warmup=5: 0.0
    h._lib = types.SimpleNamespace()
    sys.modules["hiprt"] = h

    c = types.ModuleType("common")
    c.ROOT = Path(os.environ.get("TRI_WORK", tempfile.gettempdir()))
    c.RESULTS = c.ROOT / "results"
    c.log_open = lambda name: None
    c.records = []
    c.record = lambda **kw: c.records.append(kw)
    c.done = lambda: 0
    c.gpu_lock = lambda timeout=1800: None
    c.quiet_window = lambda tag: ["0.1", "0.1", "0.1"]
    c.KIT = None
    c.FAILS = []

    def rand_bf16(rng, shape, scale=1.0):
        x = np.asarray(rng.standard_normal(shape) * scale, dtype=np.float32)
        u = x.view(np.uint32).astype(np.uint64)
        rr = ((u >> np.uint64(16)) & np.uint64(1)) + np.uint64(0x7FFF)
        out = ((u + rr) >> np.uint64(16)).astype(np.uint16)
        out[np.isnan(x)] = 0x7FC0
        return out

    c.rand_bf16 = rand_bf16
    sys.modules["common"] = c

    ti = types.ModuleType("t_index")
    ti.consts_of = lambda case: {k: (v if not isinstance(v, dict) else float(v["float"])) for k, v in case["consts"].items()}
    ti.make_pool = lambda n: (np.zeros((n, 64), np.uint8), np.full((n, 4), 127, np.uint8), None)
    ti.scores_of_keys = None  # filled after ref_decode import

    def scores_of_keys(keys):
        k = np.asarray(keys, dtype=np.int64).astype(np.uint64)
        ordered = (k >> np.uint64(32)).astype(np.uint32)
        signed = ordered.view(np.int32)
        bits = np.where(signed < 0, signed ^ np.int32(0x7FFFFFFF), signed).astype(np.int32)
        idx = (np.uint64(0xFFFFFFFF) - (k & np.uint64(0xFFFFFFFF))).astype(np.int64)
        return bits.view(np.float32).astype(np.float64), idx

    ti.scores_of_keys = scores_of_keys
    sys.modules["t_index"] = ti
    return h, c, ti


# ---- test framework --------------------------------------------------------------------------------------------
RESULTS = []


def check(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"{name}: {detail}")
    print(f"[PASS] {name}" + (f" {detail}" if detail else ""))


def run_test(fn):
    print(f"\n--- {fn.__name__} ---")
    try:
        fn()
    except BaseException as e:  # noqa: BLE001 - includes argparse SystemExit from old parsers
        RESULTS.append((fn.__name__, False, f"{type(e).__name__}: {e}"))
        print(f"[FAIL] {fn.__name__}: {type(e).__name__}: {e}")
        traceback.print_exc()
    else:
        RESULTS.append((fn.__name__, True, ""))
        print(f"[OK] {fn.__name__}")


# ---- C1 ---------------------------------------------------------------------------------------------------------
def test_c1_dec_abi_loads_both_symbols():
    global DA
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dec.hsaco"
        p.write_bytes(b"HSA")
        old = sys.modules["hiprt"]
        names = []

        class FakeModule:
            def __init__(self, image):
                self.image = image

            def function(self, name):
                names.append(name)
                return f"FN:{name}"

        fake = types.SimpleNamespace(Module=FakeModule)
        sys.modules["hiprt"] = fake
        try:
            loaded = DA.load_kernel(str(p), verbose=False)
        finally:
            sys.modules["hiprt"] = old
    check("C1 load_kernel loads both symbols", loaded is not None, str(loaded))
    check("C1 load_kernel keeps dense function", getattr(loaded, "fn_dense", None) == f"FN:{DA.SYMBOL}")
    check("C1 load_kernel keeps candidate function",
          getattr(loaded, "fn_cand", None) == f"FN:{DA.SYMBOL_CAND}")
    check("C1 both symbol names requested", set(names) == {DA.SYMBOL, DA.SYMBOL_CAND}, str(names))
    check("C1 module kept alive", getattr(loaded, "mod", None) is not None)


def test_c1_launch_plan_modes_and_capture():
    global DA
    check("C1 dec_abi exposes launch_plan", hasattr(DA, "launch_plan"))
    check("C1 dec_abi exposes exec_plan", hasattr(DA, "exec_plan"))
    check("C1 dec_abi exposes LaunchCapture", hasattr(DA, "LaunchCapture"))
    handle = types.SimpleNamespace(fn_dense="fn_dense", fn_cand="fn_cand")
    calls = []

    def fake_launcher(fn, grid, block, shared, packed):
        calls.append((fn, tuple(grid), tuple(block), int(shared), list(packed)))

    cap = DA.LaunchCapture("cpu-test")
    # dense scores (n=131072, rows=4)
    p_dense = DA.launch_plan(handle, q=0x100, k=0x200, ks=0x300, w=0x400, vis=0x500, base=0x600,
                             out=0x700, tmax=0x800, cand=0x500, cblk=0x500, rows=4, n=131072,
                             flags=DA.flags_for(keys=False, tmax=False, cand=False, dead_pad=False,
                                                cblk=False, has_base=True),
                             cs=0, cb=8, cbs=0, nout=0)
    check("C1 dense symbol/nt/grid/stride/extent",
          (p_dense.symbol, p_dense.nt, p_dense.grid, p_dense.out_stride, p_dense.out_extent,
           p_dense.out_bytes, p_dense.flags) ==
          (DA.SYMBOL, 2048, (1, 240, 1), 131072, 4 * 131072, 4 * 131072 * 4, 32),
          str((p_dense.symbol, p_dense.nt, p_dense.grid, p_dense.out_stride, p_dense.out_extent)))
    DA.exec_plan(p_dense, launcher=fake_launcher, capture=cap)
    check("C1 dense launch captured", cap.records[-1]["symbol"] == DA.SYMBOL and
          cap.records[-1]["nt"] == 2048 and cap.records[-1]["out_stride"] == 131072 and
          cap.records[-1]["out_extent"] == 4 * 131072 and cap.records[-1]["flags"] == 32 and
          cap.records[-1]["grid"] == (1, 240, 1))
    check("C1 dense fake launcher invoked with packed args",
          len(calls) == 1 and calls[0][0] == "fn_dense" and calls[0][1] == (1, 240, 1) and
          calls[0][2] == (256, 1, 1) and calls[0][3] == 0 and isinstance(calls[0][4][0], DA.DecIndexArgs))
    # cblk candidate (n=131072, nout=16384, cbs=2048, rows=4)
    p_cblk = DA.launch_plan(handle, q=0x100, k=0x200, ks=0x300, w=0x400, vis=0x500, base=0x600,
                            out=0x700, tmax=0x800, cand=0x500, cblk=0x900, rows=4, n=131072,
                            flags=DA.flags_for(keys=True, tmax=False, cand=False, dead_pad=False,
                                               cblk=True, has_base=True),
                            cs=0, cb=8, cbs=2048, nout=16384)
    check("C1 candidate symbol/nt(ceil nout/64)/stride/extent",
          (p_cblk.symbol, p_cblk.fn, p_cblk.nt, p_cblk.grid, p_cblk.out_stride, p_cblk.out_extent,
           p_cblk.out_bytes, p_cblk.flags) ==
          (DA.SYMBOL_CAND, "fn_cand", 256, (1, 240, 1), 16384, 4 * 16384, 4 * 16384 * 8, 1 | 16 | 32),
          str((p_cblk.symbol, p_cblk.nt, p_cblk.out_stride, p_cblk.flags)))
    DA.exec_plan(p_cblk, launcher=fake_launcher, capture=cap)
    rec = cap.records[-1]
    check("C1 candidate launch captured symbol/nt/grid/stride/extent/flags",
          rec["symbol"] == DA.SYMBOL_CAND and rec["fn"] == "fn_cand" and rec["nt"] == 256 and
          rec["grid"] == (1, 240, 1) and rec["out_stride"] == 16384 and
          rec["out_extent"] == 4 * 16384 and rec["flags"] == (1 | 16 | 32))
    check("C1 candidate fake launcher got fn_cand",
          calls[-1][0] == "fn_cand" and isinstance(calls[-1][4][0], DA.DecIndexArgs) and
          calls[-1][4][0].nt == 256 and calls[-1][4][0].nout == 16384)
    # explicit splits
    p_split = DA.launch_plan(handle, q=1, k=2, ks=3, w=4, vis=5, base=6, out=7, tmax=8, cand=5, cblk=5,
                             rows=4, n=1024, flags=DA.flags_for(has_base=True), splits=7)
    check("C1 explicit splits grid", p_split.grid == (1, 7, 1), str(p_split.grid))
    # buffer extents explicit validation
    class B:
        def __init__(self, nbytes):
            self.nbytes = nbytes
    DA.check_buffer_extents(p_dense, B(p_dense.out_bytes), B(8))
    try:
        DA.check_buffer_extents(p_cblk, B(p_cblk.out_bytes - 1), B(8))
        raise AssertionError("expected short out buffer rejection")
    except AssertionError as e:
        if "expected short out buffer rejection" in str(e):
            raise
    # corrupt plan assertion (all mode-derived fields checked before any launch)
    n_before = len(calls)
    corruptions = [dict(nt=2048), dict(symbol=DA.SYMBOL), dict(out_stride=131072),
                   dict(out_extent=4 * 131072), dict(flags=0), dict(grid=(1, 7, 1))]
    for kw in corruptions:
        bad = dataclasses.replace(p_cblk, **kw)
        try:
            DA.exec_plan(bad, launcher=fake_launcher, capture=cap)
            raise AssertionError(f"corrupt plan accepted: {kw}")
        except AssertionError as e:
            if "corrupt plan accepted" in str(e):
                raise
    check("C1 corrupt plans rejected before launch", len(calls) == n_before, f"{n_before} vs {len(calls)}")


def test_c1_scripts_use_only_launch_plan():
    global T, X, AN
    # behavioural: t_hipdecode.hip_launch routes CBLK to cand symbol with mode nt/stride/extent
    spec = T.make_spec_custom("c1_cblk", "cblk", 2, 4096, np.array([4096, 4096], np.int64),
                              np.array([0, 0], np.int64), keys=True, tmax=False, cblk=True,
                              cs=0, cbs=2048, nout=16384)
    class O:
        def __init__(self, ptr=0, nbytes=0):
            self.ptr, self.nbytes = ptr, nbytes

    ibufs = types.SimpleNamespace(q=O(0x100), w=O(0x200), vis=O(0x300), base=O(0x400),
                                  cand=None, cblk=O(0x500))
    out_buf = O(0x600, 2 * 16384 * 8 + 16)
    tm_buf = O(0x700, 8)
    calls = []

    def fake_launcher(fn, grid, block, shared, packed):
        calls.append((fn, tuple(grid), tuple(block), int(shared), list(packed)))

    ctx = types.SimpleNamespace(handle=types.SimpleNamespace(fn_dense="dense_fn", fn_cand="cand_fn"),
                                capture=DA.LaunchCapture("t"), launcher=fake_launcher)
    ctx.fn = "dense_fn"  # wave-1 compatibility: old code uses ctx.fn
    T.hip_launch(ctx, spec, ibufs, out_buf, tm_buf, 0x800, 0x900)
    check("C1 t_hipdecode cblk launch uses cand symbol/nt/grid/stride/extent",
          len(calls) == 1 and calls[0][0] == "cand_fn" and calls[0][1] == (1, 240, 1) and
          calls[0][4][0].nt == 256 and calls[0][4][0].nout == 16384 and
          calls[0][4][0].flags == (1 | 16 | 32),
          str(calls[0][:2]) if calls else "no launch")
    rec = ctx.capture.records[-1]
    check("C1 t_hipdecode capture record",
          rec["symbol"] == DA.SYMBOL_CAND and rec["nt"] == 256 and rec["out_stride"] == 16384 and
          rec["out_extent"] == 2 * 16384 and rec["flags"] == (1 | 16 | 32) and rec["grid"] == (1, 240, 1))
    # x_decode_index behavioural
    check("C1 x_decode_index exposes make_hip_launch", hasattr(X, "make_hip_launch"))
    specs_x = X.build_cell_specs()
    spec_x = next(s for s in specs_x if s["case"] == "d" and s["layout"] == "solo_r4" and s["context_label"] == "76K")
    R = spec_x["rows"]
    bufs = {"q": O(0x101), "w": O(0x201), "vis": O(0x301), "base": O(0x401),
            "out": O(0x601, R * spec_x["nout"] * 8 + 16), "tmax": O(0x701, 8),
            "cblk": O(0x801, R * spec_x["cbs"] * 4)}
    xcalls = []
    xcap = DA.LaunchCapture("x")
    xhandle = types.SimpleNamespace(fn_dense="x_dense", fn_cand="x_cand")
    plan, launch = X.make_hip_launch(xhandle, spec_x, bufs, O(0x901), O(0xA01),
                                     launcher=lambda fn, grid, block, shared, packed: xcalls.append((fn, grid, packed)),
                                     capture=xcap)
    launch()
    check("C1 x_decode_index cblk plan/capture/launch",
          (plan.symbol, plan.fn, plan.nt, plan.out_stride, plan.out_extent, plan.grid, plan.flags) ==
          (DA.SYMBOL_CAND, "x_cand", cdiv(spec_x["nout"], 64), spec_x["nout"], R * spec_x["nout"],
           DA.grid_for(R, cdiv(spec_x["nout"], 64)), 1 | 16 | 32) and
          xcalls and xcalls[-1][0] == "x_cand" and
          xcap.records[-1]["symbol"] == DA.SYMBOL_CAND and xcap.records[-1]["nt"] == 256,
          str((plan.symbol, plan.nt, plan.out_stride)))
    # source-level: both scripts must use only launch_plan/exec_plan, no direct make_args/launch
    t_src = (HARNESS / "t_hipdecode.py").read_text()
    x_src = (HARNESS / "x_decode_index.py").read_text()
    check("C1 t_hipdecode source uses launch_plan+exec_plan",
          "DA.launch_plan(" in t_src and "DA.exec_plan(" in t_src and
          "DA.make_args(" not in t_src and "DA.launch(" not in t_src)
    check("C1 x_decode_index source uses launch_plan+exec_plan",
          "DA.launch_plan(" in x_src and "DA.exec_plan(" in x_src and
          "DA.make_args(" not in x_src and "DA.launch(" not in x_src)


def cdiv(a, b):
    return (a + b - 1) // b


# ---- M1 ---------------------------------------------------------------------------------------------------------
class FakeInputs:
    def __init__(self, q, w, vis, base, cand=None, cblk=None):
        self.q, self.w, self.vis, self.base, self.cand, self.cblk = q, w, vis, base, cand, cblk


def _m1_encoder(spec, ibufs, rows, corrupt=None, phase=None):
    out_elems = spec["out_elems"]
    nt_alloc = spec["nt_alloc"]
    out_words = rows * out_elems + T.TAIL_WORDS
    tm_words = rows * nt_alloc + T.TAIL_WORDS
    dtype = spec["out_dtype"]
    out = np.zeros(out_words, dtype=dtype)
    tm = np.zeros(tm_words, dtype=np.int64)
    if dtype == np.int64:
        raw_out = out.view(np.uint64)
        for i in range(rows):
            k = int(ibufs.q[i, 0, 0])
            seg = np.uint64((0x1000000000000000 + k * 1000) & 0x7FFFFFFFFFFFFFFF)
            raw_out[i * out_elems:(i + 1) * out_elems] = seg
        raw_out[-T.TAIL_WORDS:] = np.uint64(0x5A5A5A5A5A5A5A5A)
    else:
        raw_out = out.view(np.uint32)
        for i in range(rows):
            k = int(ibufs.q[i, 0, 0])
            seg = np.uint32(0x3F800000 + k * 1000)
            raw_out[i * out_elems:(i + 1) * out_elems] = seg
        raw_out[-T.TAIL_WORDS:] = np.uint32(0x5A5A5A5A)
    for i in range(rows):
        k = int(ibufs.q[i, 0, 0])
        tm[i * nt_alloc:(i + 1) * nt_alloc] = np.int64(1000000 + k * 100)
    tm[-T.TAIL_WORDS:] = np.int64(0x5A5A5A5A5A5A5A5A)
    if corrupt and phase == "perm":
        if corrupt == "perm_out_row":
            raw_out[0] ^= 1
        elif corrupt == "perm_out_tail":
            raw_out[-1] ^= 1
        elif corrupt == "perm_tm_row":
            tm[0] ^= 1
        elif corrupt == "perm_tm_tail":
            tm[-1] ^= 1
    if corrupt and phase == "alone":
        if corrupt == "alone_out_row":
            raw_out[0] ^= 1
        elif corrupt == "alone_out_tail":
            raw_out[-1] ^= 1
        elif corrupt == "alone_tm_row":
            tm[0] ^= 1
        elif corrupt == "alone_tm_tail":
            tm[-1] ^= 1
    return out, tm


def test_m1_row_invariance_ideal_and_corrupt():
    global T
    old_ib, old_run, old_H, old_C = getattr(T, "InputBufs", None), getattr(T, "run_hip_fresh", None), getattr(T, "H", None), getattr(T, "C", None)
    T.H = sys.modules["hiprt"]
    T.C = sys.modules["common"]
    T.InputBufs = FakeInputs
    rows = 4
    vis = np.array([64, 64, 64, 64], np.int64)
    base = np.array([0, 0, 0, 0], np.int64)
    q = np.zeros((rows, T.IH, T.ID), np.uint16)
    for r in range(rows):
        q[r, 0, 0] = 0x3F80 + r
    w = np.zeros((rows, T.IH), np.uint16)
    w[:, 0] = 0x3F80
    spec = T.make_spec_custom("m1_probe_keys", "keys", rows, 64, vis, base, keys=True, tmax=True)
    spec_s = T.make_spec_custom("m1_probe_score", "score", rows, 64, vis, base, keys=False)

    def run_for(corrupt=None):
        calls = {"n": 0}

        def fake_run(ctx, sp, ibufs, k_ptr, ks_ptr, splits=None, rows=None):
            r = sp["rows"] if rows is None else rows
            # new T uses keyword `rows`; old uses positional rows too
            phase = "perm" if r == sp["rows"] and calls["n"] == 0 else "alone"
            calls["n"] += 1
            return _m1_encoder(sp, ibufs, r, corrupt=corrupt, phase=phase)
        T.run_hip_fresh = fake_run
        return calls

    for sp, tag in ((spec, "keys+tmax"), (spec_s, "score")):
        full_ib = FakeInputs(q, w, vis, base)
        full_out, full_tm = _m1_encoder(sp, full_ib, rows, corrupt=None, phase=None)
        inputs = (q, w, vis, base, None, None)
        ibufs = FakeInputs(q, w, vis, base)
        run_for(None)
        with contextlib.redirect_stdout(io.StringIO()):
            ok_ideal = T.row_invariance_check(None, sp, inputs, ibufs, 0x1000, 0x2000, full_out, full_tm)
        check(f"M1 row invariance ideal passes ({tag})", ok_ideal is True, repr(ok_ideal))
        for corrupt in ("perm_out_row", "perm_out_tail", "perm_tm_row", "perm_tm_tail",
                        "alone_out_row", "alone_out_tail", "alone_tm_row", "alone_tm_tail"):
            run_for(corrupt)
            with contextlib.redirect_stdout(io.StringIO()):
                ok = T.row_invariance_check(None, sp, inputs, ibufs, 0x1000, 0x2000, full_out, full_tm)
            check(f"M1 row invariance catches {corrupt} ({tag})", ok is False, repr(ok))
    T.InputBufs, T.run_hip_fresh, T.H, T.C = old_ib, old_run, old_H, old_C


def _fake_check_scores(name, case, got, ref, bnd):
    got = np.asarray(got, np.float64)
    ref = np.asarray(ref, np.float64)
    bnd = np.asarray(bnd, np.float64)
    inf = np.isneginf(ref)
    ok_inf = bool(np.all(np.isneginf(got[inf]))) if inf.any() else True
    fin = ~inf
    if fin.any():
        err = np.abs(got[fin] - ref[fin])
        ok_bound = bool(np.all(np.isfinite(got[fin])) and np.all(err <= np.maximum(bnd[fin], 1e-300)))
    else:
        ok_bound = True
    ok = bool(ok_inf and ok_bound)
    T._M1_CHECK_LOG.append({"case": case, "ok": ok})
    return ok


def test_m1_bound_check_score_and_candidate():
    global T, R
    old_ref, old_ti = T.fp64_ref_subset, T.TI
    T._M1_CHECK_LOG = []
    T.TI = types.SimpleNamespace(scores_of_keys=R.scores_of_keys, check_scores=_fake_check_scores)
    rows, n = 1, 64
    vis = np.array([64], np.int64)
    base = np.array([0], np.int64)
    ref = (np.arange(n, dtype=np.float32) * np.float32(0.25)).astype(np.float64)[None, :]
    bnd = np.ones((1, n), np.float64)
    T.fp64_ref_subset = lambda *a, **k: (ref, bnd)
    # score branch ideal/corrupt
    spec_s = T.make_spec_custom("m1_bound_score", "score", rows, n, vis, base, keys=False)
    ideal = np.ascontiguousarray(ref.astype(np.float32)).reshape(-1)
    bad = ideal.copy(); bad[10] += 5.0
    T.bound_check(spec_s, None, None, None, None, ideal, None, "full")
    check("M1 bound score ideal ok", T._M1_CHECK_LOG[-1]["ok"] is True)
    T.bound_check(spec_s, None, None, None, None, bad, None, "full")
    check("M1 bound score corrupt fails", T._M1_CHECK_LOG[-1]["ok"] is False)
    # candidate cblk branch (wave-1 NameError on n)
    cbs, nout = 8, 8
    spec_c = T.make_spec_custom("m1_bound_cblk", "cblk", 1, n, vis, base, keys=True, tmax=False,
                                cblk=True, cs=0, cbs=cbs, nout=nout)
    cblk = np.zeros((1, cbs), np.int32)  # block 0 -> t=0..7 valid
    ideal_c = np.ascontiguousarray(R.score_key(ref[0, :8].astype(np.float32),
                                               np.arange(8, dtype=np.int64))).reshape(-1)
    bad_scores = (ref[0, :8].astype(np.float32) + np.float32(5.0)).astype(np.float32)
    bad_c = np.ascontiguousarray(R.score_key(bad_scores, np.arange(8, dtype=np.int64))).reshape(-1)
    T.bound_check(spec_c, None, None, None, None, ideal_c, cblk, "full")
    check("M1 bound candidate ideal ok", T._M1_CHECK_LOG[-1]["ok"] is True)
    T.bound_check(spec_c, None, None, None, None, bad_c, cblk, "full")
    check("M1 bound candidate corrupt fails", T._M1_CHECK_LOG[-1]["ok"] is False)
    T.fp64_ref_subset, T.TI = old_ref, old_ti


def test_m1_structural_check_ideal_and_corrupt():
    global T, R
    spec = T.make_spec_custom("m1_struct_keys", "keys", 1, 64, np.array([32], np.int64),
                              np.array([0], np.int64), keys=True, tmax=True)
    t = np.arange(64, dtype=np.int64)
    keys = np.empty((1, 64), np.int64)
    scores = np.where(t < 32, np.float32(0.5), np.float32(-np.inf)).astype(np.float32)
    keys[0] = R.score_key(scores, t)
    tmax = np.array([[int(keys[0].max())]], np.int64)
    ok, details = T.structural_check(spec, keys, tmax)
    check("M1 structural keys ideal", ok is True, str(details))
    bad = keys.copy(); bad[0, 0] ^= 1
    ok, _ = T.structural_check(spec, bad, tmax)
    check("M1 structural catches index bit", ok is False)
    bad = keys.copy(); bad[0, 40] = R.score_key(np.float32(0.0), np.int64(40))
    ok, _ = T.structural_check(spec, bad, tmax)
    check("M1 structural catches masked -inf", ok is False)
    bad_t = tmax.copy(); bad_t[0, 0] ^= 1
    ok, _ = T.structural_check(spec, keys, bad_t)
    check("M1 structural catches tmax", ok is False)
    spec_s = T.make_spec_custom("m1_struct_score", "score", 1, 64, np.array([32], np.int64),
                                np.array([0], np.int64), keys=False)
    sc = np.where(t < 32, np.float32(1.0), np.float32(-np.inf)).astype(np.float32)[None, :]
    ok, _ = T.structural_check(spec_s, sc, np.zeros((1, 1), np.int64))
    check("M1 structural score ideal", ok is True)
    sc2 = sc.copy(); sc2[0, 40] = np.float32(0.0)
    ok, _ = T.structural_check(spec_s, sc2, np.zeros((1, 1), np.int64))
    check("M1 structural score catches mask", ok is False)


# ---- M2 ---------------------------------------------------------------------------------------------------------
class FakeHipLib:
    def __init__(self, fail_register=False):
        self.calls = []
        self.fail_register = fail_register
        self.reg_base = None
        self.reg_size = None

    def hipHostRegister(self, ptr, size, flags):
        self.calls.append(("register", int(ptr.value), int(size.value), int(flags.value)))
        if self.fail_register:
            return 1
        self.reg_base = int(ptr.value)
        self.reg_size = int(size.value)
        return 0

    def hipHostGetDevicePointer(self, dp, base, flags):
        self.calls.append(("getdev", int(base.value), int(flags.value)))
        if self.fail_register:
            return 1
        dp._obj.value = self.reg_base + 0x10000000
        return 0

    def hipHostUnregister(self, ptr):
        self.calls.append(("unregister", int(ptr.value)))
        return 0


def test_m2_guard_buffer_geometry_validation():
    global T
    check("M2 guard_layout exists", hasattr(T, "guard_layout"))
    lay = T.guard_layout(6400, 4096)
    check("M2 guard_layout exact-end",
          (lay["data_pages"], lay["accessible_bytes"], lay["offset"], lay["guard_offset"],
           lay["guard_size"], lay["total_bytes"]) == (2, 8192, 1792, 8192, 4096, 12288), str(lay))
    check("M2 last data byte == last accessible byte",
          lay["offset"] + 6400 == lay["accessible_bytes"] == lay["guard_offset"])
    data = np.arange(100 * 64, dtype=np.uint8)
    lib = FakeHipLib()
    hip = types.SimpleNamespace(_lib=lib)
    guard = T.GuardedDeviceBuffer(data, hip=hip, page=4096)
    check("M2 guarded buffer available + registered",
          getattr(guard, "available", False) is True and getattr(guard, "registered", False) is True and
          getattr(guard, "ptr", None) is not None)
    val = guard.validate()
    check("M2 pointer shifted so last byte ends at guard",
          guard.offset == 1792 and guard.accessible_bytes == 8192 and
          guard.ptr == guard.device_base + guard.offset and
          guard.ptr + guard.data_bytes == guard.device_base + guard.accessible_bytes and
          guard.base + guard.offset + guard.data_bytes == guard.base + guard.guard_offset and
          val["exact_end"] is True, str(val))
    check("M2 registration explicit (accessible pages, mapped flag)",
          ("register", guard.base, 8192, 2) in [(c[0], c[1], c[2], c[3]) for c in lib.calls if c[0] == "register"] and
          guard.registered_size == 8192)
    guard.close()
    check("M2 close unregisters", any(c[0] == "unregister" for c in lib.calls))
    # unavailable registration -> no ptr; verdict INCOMPLETE (never PASS)
    lib2 = FakeHipLib(fail_register=True)
    guard2 = T.GuardedDeviceBuffer(data, hip=types.SimpleNamespace(_lib=lib2), page=4096)
    check("M2 unavailable guard has no ptr/available False",
          getattr(guard2, "available", False) is False and getattr(guard2, "ptr", None) is None)
    check("M2 unavailable guard_verdict INCOMPLETE",
          T.guard_verdict(False, False, "PASS", None)["ok"] is None and
          T.guard_verdict(False, False, "PASS", None)["status"] == "INCOMPLETE")
    check("M2 unproven negative control -> INCOMPLETE",
          T.guard_verdict(True, True, "INCOMPLETE", True)["ok"] is None and
          T.guard_verdict(True, True, "INCOMPLETE", True)["status"] == "INCOMPLETE")
    check("M2 proven + kernel ok -> PASS",
          T.guard_verdict(True, True, "PASS", True)["ok"] is True)
    check("M2 proven + kernel fault -> FAIL",
          T.guard_verdict(True, True, "PASS", False)["ok"] is False)
    check("M2 negative control verdict mapping",
          T.negative_control_verdict(True, True, True)["status"] == "PASS" and
          T.negative_control_verdict(True, False, True)["ok"] is None and
          T.negative_control_verdict(True, False, True)["status"] == "INCOMPLETE" and
          T.negative_control_verdict(True, True, False)["status"] == "INCOMPLETE" and
          T.negative_control_verdict(False, False, True)["ok"] is False)


def test_m2_memory_cases_and_negative_control_wired():
    global T
    src = inspect.getsource(T.targeted_memory_safety)
    check("M2 memory safety includes candidate invalid-load tight extent",
          "memory candidate invalid-load tight extent" in src)
    check("M2 memory safety includes mixed-base tight-extent",
          "memory mixed-base tight-extent keys+tmax+dead_pad" in src and
          "memory mixed-base tight-extent scores" in src)
    check("M2 memory safety validates guard .ptr/registration explicitly",
          "validate()" in src or "guard_c.validate" in inspect.getsource(T._memory_case))
    check("M2 negative control probe function exists", hasattr(T, "negative_control_guard"))
    args = T.parse_args(["--negative-control"])
    check("M2 --negative-control CLI flag", getattr(args, "negative_control", False) is True)
    check("M2 canary stays write-check named", "canary (write check)" in inspect.getsource(T._memory_case))
    msrc = inspect.getsource(T._memory_case)
    check("M2 guard read check records verdict status PASS/FAIL/INCOMPLETE",
          "guard_verdict" in msrc and "guard read check" in msrc)


# ---- M3 ---------------------------------------------------------------------------------------------------------
LAYOUT_ROWS = {"solo_r1": 1, "solo_r2": 2, "solo_r4": 4, "solo_r6": 6, "solo_r8": 8, "solo_r16": 16,
               "four_4444": 16, "four_4443": 15, "hetero_4444": 16}
BENCH_META = {"run_id": "run-1", "device": "test-gpu", "hip_runtime_version": 1,
              "kit_sha256": "b" * 64, "harness_git_revision": "c" * 40,
              "triton_hsaco_sha256": ("d1" * 32)}
POOL_CODES_SHA = "e1" * 32
POOL_SCALES_SHA = "f1" * 32


def _bench_meta(**over):
    m = dict(BENCH_META)
    m.update(over)
    return m


def _raw_record(AN, order, cell, layout, label, ctx, speedup=3.0, hsaco=None, input_sha=None,
                timing_mode="graph_batch", hip_available=True, overwrite_ok=True, bits_identical=True):
    rows = LAYOUT_ROWS[layout]
    streams = 1 if layout.startswith("solo") else 4
    return {
        "kernel": "x_decode_index", "cell": cell, "order": order, "variant": "probe",
        "layout": layout, "streams": streams, "rows": rows, "context": ctx, "context_label": label,
        "n": 16384 if ctx <= 16384 else ctx, "tri_ms_med": 1.0,
        "hip_ms_med": (1.0 / speedup) if (hip_available and speedup) else None,
        "speedup": speedup if hip_available else None,
        "bits_equal": 1.0, "bits_identical": bits_identical, "overwrite_ok": overwrite_ok,
        "hip_available": hip_available, "ok": overwrite_ok if hip_available else None,
        "timing_mode": timing_mode, "graph_n": 8 if timing_mode == "graph_batch" else 1,
        "tri_eager_ms_med": 1.1, "tri_host_submit_ms_per_launch": 0.05, "tri_gap_ms": 0.1,
        "hip_eager_ms_med": 0.4, "hip_host_submit_ms_per_launch": 0.02, "hip_gap_ms": 0.06,
        "hsaco_sha256": hsaco or ("a" * 64), "kit_sha256": "b" * 64, "commit": "c" * 40,
        "run_id": BENCH_META["run_id"], "device": BENCH_META["device"],
        "hip_runtime_version": BENCH_META["hip_runtime_version"],
        "harness_git_revision": BENCH_META["harness_git_revision"],
        "triton_hsaco_sha256": BENCH_META["triton_hsaco_sha256"],
        "pool_codes_sha256": POOL_CODES_SHA, "pool_scales_sha256": POOL_SCALES_SHA,
        "input_sha256": input_sha or f"in:{cell}:{layout}:{ctx}", "seed": 123,
        "hetero": layout == "hetero_4444",
    }


def _make_records(AN, speedup=3.0, include_b=False, b_hsaco=None, b_input_override=None):
    recs = []
    for order, cell, layout, label, ctx in AN.required_cells():
        raw = _raw_record(AN, "A", cell, layout, label, ctx, speedup=speedup)
        recs.append(AN.parse_row(raw))
    if include_b:
        for order, cell, layout, label, ctx in AN.required_cells():
            in_sha = f"in:{cell}:{layout}:{ctx}"
            if b_input_override and (cell, layout, ctx) == b_input_override[0]:
                in_sha = "different-input"
            raw = _raw_record(AN, "B", cell, layout, label, ctx, speedup=2.5,
                              hsaco=b_hsaco or ("d" * 64), input_sha=in_sha,
                              overwrite_ok=None, bits_identical=False)
            recs.append(AN.parse_row(raw))
    return recs


def _full_correctness(sha="a" * 64, run_id=None, device=None, hip_rt=None, kit=None, commit=None,
                      triton=None, omit=(), fail_ids=(), incomplete_ids=(), summary_override=None,
                      extra_records=()):
    """A synthetic correctness JSONL receipt with actual unique records per required check id."""
    run_id = BENCH_META["run_id"] if run_id is None else run_id
    device = BENCH_META["device"] if device is None else device
    hip_rt = BENCH_META["hip_runtime_version"] if hip_rt is None else hip_rt
    kit = BENCH_META["kit_sha256"] if kit is None else kit
    commit = BENCH_META["harness_git_revision"] if commit is None else commit
    triton = BENCH_META["triton_hsaco_sha256"] if triton is None else triton
    tri_set = triton if isinstance(triton, str) else ",".join(sorted(set(triton)))
    meta = {"run_id": run_id, "device": device, "hip_runtime_version": hip_rt,
            "kit_sha256": kit, "harness_git_revision": commit, "hsaco_sha256": sha}
    recs = [{"kernel": "aux.index_dec", "case": "setup", "ok": None, "status": "INFO",
             "triton_hsaco_sha256": tri_set, **meta}]
    ids = list(T.required_check_ids())
    omit = set(omit)
    fail_ids = set(fail_ids)
    incomplete_ids = set(incomplete_ids)
    for cid in ids:
        if cid in omit:
            continue
        if cid in fail_ids:
            ok, status = False, "FAIL"
        elif cid in incomplete_ids:
            ok, status = None, "INCOMPLETE"
        else:
            ok, status = True, "PASS"
        r = {"kernel": "aux.index_dec", "check_id": cid, "case": cid + " receipt",
             "ok": ok, "status": status, **meta}
        if cid.endswith(":bit"):
            r.update(out_bytes_equal=True, tmax_bytes_equal=True)
        if cid == "memory:negative_control":
            r.update(loaded_receipt=True, receipt_status="PASS")
        recs.append(r)
    recs.extend(copy.deepcopy(list(extra_records)))
    bit_claim = sum(1 for cid in ids if cid.startswith("cell:") and cid.endswith(":bit"))
    summary = {"kernel": "aux.index_dec", "case": "correctness summary", "check_id": "summary",
               "ok": True, "status": "PASS", "failures": 0,
               "matrix_cells": len(T.default_cells()), "bit_identical_records": bit_claim,
               "bit_identical_failed": 0, "all_bit_identical_ok": True, "full_matrix": True,
               "triton_hsaco_sha256": tri_set, **meta}
    if summary_override:
        summary.update(summary_override)
    recs.append(summary)
    return recs


def _make_correctness(sha="a" * 64, summary_ok=True, failures=0):
    if hasattr(T, "required_check_ids") and hasattr(T, "default_cells"):
        recs = _full_correctness(sha=sha)
        if not summary_ok or failures:
            recs[-1].update(ok=bool(summary_ok), status="PASS" if summary_ok else "FAIL",
                            failures=failures)
        return recs
    recs = [{"kernel": "aux.index_dec", "case": "setup", "ok": None, "hsaco_sha256": sha}]
    for i in range(4):
        recs.append({"kernel": "aux.index_dec", "case": f"cell{i} BIT-IDENTICAL raw bytes vs Triton",
                     "ok": True, "out_bytes_equal": True, "tmax_bytes_equal": True})
    recs.append({"kernel": "aux.index_dec", "case": "correctness summary", "ok": summary_ok,
                 "failures": failures, "matrix_cells": 4, "bit_identical_records": 4,
                 "bit_identical_failed": 0, "all_bit_identical_ok": True, "full_matrix": True,
                 "hsaco_sha256": sha})
    return recs


def _mutate(recs, idx, **kw):
    out = copy.deepcopy(recs)
    out[idx].update(kw)
    return out


def test_m3_required_matrix_and_gate():
    global AN
    req = AN.required_cells()
    check("M3 enumerates required matrix itself (162 cells, includes hetero_4444)",
          len(req) == 162 and any(layout == "hetero_4444" for _, _, layout, _, _ in req) and
          all(cases_for_ctx(AN, ctx) == ("a", "b", "c") for ctx in (16384,) for _ in [0]))
    recs = _make_records(AN)
    corr = _make_correctness()
    gate = AN.gate_eval(recs, correctness=corr)
    check("M3 complete good records PASS", gate["status"] == "PASS" and gate["complete"] == 20 and
          gate["total"] == 20 and gate["matrix_present"] == 162 and gate["required_total"] == 162,
          str((gate["status"], gate["complete"], gate["total"])))
    check("M3 PASS requires correctness receipt",
          AN.gate_eval(recs, correctness=None)["status"] == "INCOMPLETE")
    check("M3 correctness sha mismatch -> INCOMPLETE",
          AN.gate_eval(recs, correctness=_make_correctness(sha="e" * 64))["status"] == "INCOMPLETE")
    check("M3 correctness failure -> INCOMPLETE",
          AN.gate_eval(recs, correctness=_make_correctness(summary_ok=False, failures=1))["status"] == "INCOMPLETE")
    # hetero reported
    check("M3 hetero shared cells reported separately", len(gate["hetero_cells"]) == 5 and
          all(hc["min_speedup"] is not None for hc in gate["hetero_cells"]))
    # missing cell
    miss = copy.deepcopy(recs)
    miss = [r for r in miss if not (r["layout"] == "hetero_4444" and r["context_label"] == "16K" and r["cell"] == "c")]
    g_miss = AN.gate_eval(miss, correctness=corr)
    check("M3 missing cell -> INCOMPLETE", g_miss["status"] == "INCOMPLETE", g_miss["status"])
    # cx2 reproduction: only one solo shape + failed overwrite must never PASS
    subset = [r for r in _make_records(AN) if r["layout"] == "solo_r4" and r["context_label"] == "76K"]
    for r in subset:
        r["overwrite_ok"] = False; r["ok"] = False
    g_sub = AN.gate_eval(subset, correctness=corr)
    check("M3 subset+failed launch never PASS", g_sub["status"] == "INCOMPLETE", g_sub["status"])
    # overwrite / bits_identical failure
    bad_ow = _mutate(recs, 0, overwrite_ok=False, ok=False)
    check("M3 failed overwrite -> INCOMPLETE", AN.gate_eval(bad_ow, correctness=corr)["status"] == "INCOMPLETE")
    bad_bits = _mutate(recs, 0, bits_identical=False)
    check("M3 Order A bits_identical false -> INCOMPLETE", AN.gate_eval(bad_bits, correctness=corr)["status"] == "INCOMPLETE")
    # non-finite / non-positive timing
    bad_nan = _mutate(recs, 0, tri_ms=float("nan"))
    check("M3 NaN timing -> INCOMPLETE", AN.gate_eval(bad_nan, correctness=corr)["status"] == "INCOMPLETE")
    bad_inf = _mutate(recs, 0, hip_ms=float("inf"))
    check("M3 inf timing -> INCOMPLETE", AN.gate_eval(bad_inf, correctness=corr)["status"] == "INCOMPLETE")
    bad_zero = _mutate(recs, 0, hip_ms=0.0, speedup=None)
    check("M3 zero timing -> INCOMPLETE", AN.gate_eval(bad_zero, correctness=corr)["status"] == "INCOMPLETE")
    # identity mismatch
    check("M3 hsaco identity mismatch -> INCOMPLETE",
          AN.gate_eval(_mutate(recs, 1, hsaco_sha256="f" * 64), correctness=corr)["status"] == "INCOMPLETE")
    check("M3 kit sha mismatch -> INCOMPLETE",
          AN.gate_eval(_mutate(recs, 1, kit_sha256="f" * 64), correctness=corr)["status"] == "INCOMPLETE")
    check("M3 commit mismatch -> INCOMPLETE",
          AN.gate_eval(_mutate(recs, 1, commit="f" * 40), correctness=corr)["status"] == "INCOMPLETE")
    check("M3 input identity mismatch (B vs A) -> INCOMPLETE",
          AN.gate_eval(_make_records(AN, include_b=True,
                                     b_input_override=(("d", "solo_r4", 76 * 1024),)),
                       correctness=corr)["status"] == "INCOMPLETE")
    # timing gap evidence required
    check("M3 scrub/eager timing not graph_batch -> INCOMPLETE",
          AN.gate_eval(_mutate(recs, 0, timing_mode="scrub_eager", graph_n=1), correctness=corr)["status"] == "INCOMPLETE")
    check("M3 missing gap evidence -> INCOMPLETE",
          AN.gate_eval(_mutate(recs, 0, hip_gap_ms=None), correctness=corr)["status"] == "INCOMPLETE")
    # gate fail threshold
    low = copy.deepcopy(recs)
    for r in low:
        if r["layout"] == "solo_r4" and r["context_label"] == "76K" and r["cell"] == "a":
            r["hip_ms"] = r["tri_ms"] / 1.5
            r["speedup"] = 1.5
    check("M3 gate <2x -> FAIL", AN.gate_eval(low, correctness=corr)["status"] == "FAIL")
    # Order B never feeds BIT-IDENTICAL gate
    recs_b = _make_records(AN, include_b=True)
    g_b = AN.gate_eval(recs_b, correctness=corr)
    check("M3 Order B rows never gate PASS", g_b["status"] == "PASS" and g_b["order_b"]["present"] == 162,
          str((g_b["status"], g_b["order_b"])))
    cmp_rows = AN.order_b_compare(recs_b)
    check("M3 reports A vs B time comparison", len(cmp_rows) == 162 and
          all(c["a_ms"] is not None and c["b_ms"] is not None for c in cmp_rows))
    check("M3 same hsaco for A and B flagged", AN.gate_eval(_make_records(AN, include_b=True, b_hsaco="a" * 64),
                                                           correctness=corr)["status"] == "INCOMPLETE")
    # pending no hip
    pend = _mutate(recs, 0, hip_available=False, hip_ms=None, speedup=None)
    check("M3 pending no-HIP -> PENDING_NO_HIP", AN.gate_eval(pend, correctness=corr)["status"] == "PENDING_NO_HIP")


def cases_for_ctx(AN, ctx):
    return AN.cases_for_context(ctx)


def test_m3_read_records_order_dedupe():
    global AN
    cols = ["cell", "order", "layout", "streams", "rows", "context", "context_label", "n",
            "tri_ms_med", "hip_ms_med", "speedup", "bits_equal", "bits_identical", "overwrite_ok",
            "hip_available", "timing_mode", "graph_n", "tri_eager_ms_med", "tri_host_submit_ms_per_launch",
            "tri_gap_ms", "hip_eager_ms_med", "hip_host_submit_ms_per_launch", "hip_gap_ms",
            "hsaco_sha256", "kit_sha256", "commit", "input_sha256", "seed", "ok", "hetero"]
    base = _raw_record(AN, "A", "a", "solo_r4", "76K", 76 * 1024)
    b = _raw_record(AN, "B", "a", "solo_r4", "76K", 76 * 1024, hsaco="d" * 64, bits_identical=False,
                    overwrite_ok=None)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.csv"
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in (base, b):
                w.writerow({c: r.get(c, "") for c in cols})
        recs = AN.read_records([p])
    check("M3 dedupe key includes order (A and B both kept)", len(recs) == 2 and
          sorted(r["order"] for r in recs) == ["A", "B"], str([r.get("order") for r in recs]))
    check("M3 CSV keeps timing_mode/graph_n/gap fields",
          recs[0]["timing_mode"] == "graph_batch" and recs[0]["graph_n"] == 8 and
          recs[0]["hip_gap_ms"] is not None)


# ---- M5 ---------------------------------------------------------------------------------------------------------
def test_m5_matrix_rows_and_cblk_cases():
    global T
    cells = T.build_cells(T.parse_args([]))
    rcounts = sorted(set(s["rows"] for s in cells))
    for rr in (7, 9, 10, 11, 12, 13, 14):
        check(f"M5 matrix has rows={rr}", rr in rcounts, str(rcounts))
    n80 = [s for s in cells if s["kind"] == "cblk" and s["nout"] == 80]
    check("M5 matrix has non-full candidate tile nout=80 with padded cbs",
          len(n80) >= 2 and all(s["cbs"] > cdiv(s["nout"], T.CB) for s in n80),
          str([(s["name"], s["nout"], s["cbs"]) for s in n80]))
    check("M5 matrix has huge invalid block-list and dups/unsorted cells",
          any(s.get("cblk_pattern") == "huge" for s in cells) and
          any(s.get("cblk_pattern") == "dups" for s in cells))
    # make_cblk patterns: huge ids, duplicates, unsorted, padded cbs beyond nblk
    rng = np.random.default_rng(5)
    spec = T.make_spec("m5_huge", "cblk", "solo4", "76K", 1, 2048,
                       cblk_pattern="huge", nout=80, cbs=16, vis=T.edge_vis(4, 2048))
    cblk = T.make_cblk(spec, rng)
    check("M5 make_cblk huge shape/dtype", cblk.shape == (4, 16) and cblk.dtype == np.int32)
    row0 = cblk[0].tolist()
    nb_all = cdiv(2048, T.CB)
    huge_vals = {v for v in row0 if v in (-2, -2147483648, 2147483647, 1 << 30, nb_all, nb_all + 7, nb_all + 3)}
    valid_vals = [v for v in row0[:10] if 0 <= v < nb_all]
    check("M5 huge invalid ids present", len(huge_vals) >= 3, str(row0))
    check("M5 duplicate valid blocks present", len(valid_vals) != len(set(valid_vals)) and len(valid_vals) >= 2,
          str(valid_vals))
    check("M5 padded cbs entries beyond nblk carry huge invalid ids", any(v in huge_vals for v in row0[10:]))
    spec2 = T.make_spec("m5_dups", "cblk", "solo4", "76K", 1, 2048,
                        cblk_pattern="dups", nout=80, cbs=16, vis=np.full(4, 2048, np.int64))
    cblk2 = T.make_cblk(spec2, rng)
    vals = [v for v in cblk2[0].tolist() if 0 <= v < nb_all]
    check("M5 dups/unsorted pattern has duplicates and unsorted valid blocks",
          len(vals) != len(set(vals)) and any(vals[i] > vals[i + 1] for i in range(len(vals) - 1)),
          str(cblk2[0].tolist()))


def test_m5_rotation_bases_fixtures():
    global T
    check("M5 rotation_orders exists", hasattr(T, "rotation_orders"))
    orders = T.rotation_orders(8)
    check("M5 distinguished row rotated through every slot",
          len(orders) == 8 and all(len(o) == 8 and o[slot] == 0 and sorted(o) == list(range(8))
                                   for slot, o in enumerate(orders)))
    check("M5 targeted_row_rotation exists", hasattr(T, "targeted_row_rotation"))
    fx = T.interleaved_dead_live_fixture()
    base, vis = fx["base"], fx["vis"]
    check("M5 interleaved/repeated bases with dead/live same-base siblings",
          fx["rows"] == 8 and len(set(base.tolist())) == 3 and len(set(vis.tolist())) >= 3 and
          any(vis[i] == 0 for i in fx["dead_rows"]) and
          any(vis[i] > 0 and base[i] == base[dead] for dead in fx["dead_rows"] for i in range(8)),
          str((base.tolist(), vis.tolist())))
    check("M5 targeted_bases_interleaved exists", hasattr(T, "targeted_bases_interleaved"))


def test_m5_decoder_receipts_and_operand_fixture():
    global T
    check("M5 decoder_receipt_fixture exists", hasattr(T, "decoder_receipt_fixture"))
    fx = T.decoder_receipt_fixture()
    check("M5 receipts cover all 16 codes x 256 scales",
          fx["codes"].shape == (4096, 64) and fx["scales"].shape == (4096, 4) and fx["pairs"] == 4096)
    q, w = fx["q"], fx["w"]
    signs = []
    for r in range(q.shape[0]):
        nz = np.argwhere(q[r] != 0)
        check(f"M5 receipt row {r} one-hot Q", len(nz) == 1)
        h, d = int(nz[0][0]), int(nz[0][1])
        signs.append(float(R.bf16_bits_to_f32(q[r, h, d])))
        check(f"M5 receipt row {r} one-hot weight",
              int(np.count_nonzero(w[r])) == 1 and float(R.bf16_bits_to_f32(w[r, h])) == 1.0)
    check("M5 receipts have +1 and -1 one-hot Q and multiple heads/dims",
          set(signs) == {1.0, -1.0} and len(set(tuple(np.argwhere(q[r] != 0)[0]) for r in range(4))) >= 2)
    check("M5 receipt limitations state sign of zero and NaN payload",
          "sign of zero" in fx["bits_not_visible"] and "NaN payload" in fx["bits_not_visible"])
    check("M5 targeted_decoder_receipts exists", hasattr(T, "targeted_decoder_receipts"))
    check("M5 head_dim_operand_fixture exists", hasattr(T, "head_dim_operand_fixture"))
    ofx = T.head_dim_operand_fixture()
    check("M5 head/dimension-distinct operand fixture",
          ofx["distinct_q"] > 16 and ofx["distinct_w"] > 4 and ofx["q"].shape == (4, T.IH, T.ID) and
          len(set(ofx["q"][0].reshape(-1).tolist())) > 100 and len(set(ofx["w"][0].tolist())) >= 8,
          str((ofx["distinct_q"], ofx["distinct_w"])))
    check("M5 targeted_head_dim_distinct exists", hasattr(T, "targeted_head_dim_distinct"))


class FakeGraphHipLib:
    def __init__(self):
        self.calls = []
        self.stream = 0
        self.graph = 0
        self.exec_graph = 0
        self.next = 100

    def hipStreamCreate(self, byref_s):
        self.stream = self.next; self.next += 1
        byref_s._obj.value = self.stream
        self.calls.append(("stream_create", self.stream)); return 0

    def hipStreamSynchronize(self, stream):
        self.calls.append(("stream_sync", int(stream.value))); return 0

    def hipStreamDestroy(self, stream):
        self.calls.append(("stream_destroy", int(stream.value))); return 0

    def hipStreamBeginCapture(self, stream, mode):
        self.calls.append(("begin_capture", int(stream.value), int(mode.value))); return 0

    def hipStreamEndCapture(self, stream, byref_g):
        self.graph = self.next; self.next += 1
        byref_g._obj.value = self.graph
        self.calls.append(("end_capture", int(stream.value), self.graph)); return 0

    def hipGraphInstantiateWithFlags(self, byref_e, graph, flags):
        self.exec_graph = self.next; self.next += 1
        byref_e._obj.value = self.exec_graph
        self.calls.append(("instantiate_flags", self.exec_graph, int(graph.value), int(flags.value))); return 0

    def hipGraphUpload(self, exec_g, stream):
        self.calls.append(("graph_upload", int(exec_g.value), int(stream.value))); return 0

    def hipGraphLaunch(self, exec_g, stream):
        self.calls.append(("graph_launch", int(exec_g.value), int(stream.value))); return 0

    def hipGraphExecDestroy(self, exec_g):
        self.calls.append(("graph_exec_destroy", int(exec_g.value))); return 0

    def hipGraphDestroy(self, graph):
        self.calls.append(("graph_destroy", int(graph.value))); return 0

    def hipModuleLaunchKernel(self, fn, gx, gy, gz, bx, by, bz, shared, stream, arr, extra):
        self.calls.append(("module_launch", fn, (int(gx.value), int(gy.value), int(gz.value)),
                           (int(bx.value), int(by.value), int(bz.value)), int(shared.value),
                           None if stream.value is None else int(stream.value))); return 0


def test_m5_graph_replay_and_dec_abi_graph():
    global T, DA
    check("M5 targeted_graph_replay exists", hasattr(T, "targeted_graph_replay"))
    check("M5 dec_abi graph capture helpers exist",
          all(hasattr(DA, n) for n in ("capture_graph_of_launches", "hip_create_stream", "hip_begin_capture",
                                        "hip_end_capture", "hip_instantiate_graph", "hip_graph_launch",
                                        "CapturedGraph", "PackedKernel")))
    lib = FakeGraphHipLib()
    hip = types.SimpleNamespace(_lib=lib)
    pk = DA.PackedKernel(fn=77, grid=(1, 2, 1), block=(256, 1, 1), shared=0,
                         packed_values=[ctypes.c_int32(5)], symbol="fake")
    graph = DA.capture_graph_of_launches(pk, 4, hip=hip)
    kinds = [c[0] for c in lib.calls]
    check("M5 graph captures N back-to-back launches",
          kinds.count("module_launch") == 4 and kinds.count("begin_capture") == 1 and
          kinds.count("end_capture") == 1 and kinds.index("begin_capture") < kinds.index("module_launch") <
          kinds.index("end_capture") and kinds.count("instantiate_flags") == 1 and
          kinds.count("graph_upload") == 1)
    check("M5 graph uses hipStreamCaptureModeRelaxed and InstantiateWithFlags",
          any(c[0] == "begin_capture" and c[2] == 2 for c in lib.calls) and
          any(c[0] == "instantiate_flags" and c[3] == 0 for c in lib.calls))
    graph.launch(hip=hip)
    graph.close(hip=hip)
    check("M5 graph launch/destroy recorded",
          any(c[0] == "graph_launch" for c in lib.calls) and
          any(c[0] == "graph_exec_destroy" for c in lib.calls) and
          any(c[0] == "graph_destroy" for c in lib.calls) and
          any(c[0] == "stream_destroy" for c in lib.calls))
    src = inspect.getsource(T.targeted_graph_replay)
    check("M5 graph replay changes base/vis buffers and compares eager",
          "base_b.upload" in src and "vis_b.upload" in src and "hip_graph_launch" in src and
          "exec_plan(plan_eager" in src)


# ---- M6 ---------------------------------------------------------------------------------------------------------
def test_m6_args_hsaco_b_hetero_and_timing():
    global X
    args = X.parse_args(["--hsaco-b", "/tmp/b.hsaco", "--graph-n", "8"])
    check("M6 bench accepts second hsaco --hsaco-b", getattr(args, "hsaco_b", None) == "/tmp/b.hsaco")
    for col in ("order", "timing_mode", "graph_n", "tri_eager_ms_med", "tri_host_submit_ms_per_launch",
                "tri_gap_ms", "hip_eager_ms_med", "hip_host_submit_ms_per_launch", "hip_gap_ms",
                "hsaco_sha256", "kit_sha256", "commit", "input_sha256"):
        check(f"M6 CSV has column {col}", col in X.CSV_COLUMNS)
    specs = X.build_cell_specs()
    hetero = [s for s in specs if s["layout"] == "hetero_4444"]
    check("M6 heterogeneous shared cell present (3 cases at 312K + all contexts)",
          len(hetero) == 18 and any(s["context_label"] == "312K" and s["bucket"] == 524288 for s in hetero))
    h312 = [s for s in hetero if s["context_label"] == "312K"]
    for s in h312:
        sc = s["stream_contexts"]
        check("M6 hetero 312K four streams different contexts same max bucket",
              s["streams"] == 4 and len(set(sc)) == 4 and all(X.bucket_for(c) == 524288 for c in sc),
              str(sc))
        check("M6 hetero compact nonzero pool bases",
              int(s["base"].min()) > 0 and int(s["base"].max()) + s["n"] == s["pool_rows"] and
              int(s["pool_rows"]) <= 64 + 4 * s["n"], str((s["base"], s["pool_rows"])))
        check("M6 hetero realistic per-stream vis differs across streams",
              len(set(int(s["vis"][i]) for i in range(4))) > 1 and int(s["vis"].max()) <= s["n"])
    check("M6 prepack_triton exists", hasattr(X, "prepack_triton"))
    variant = {"params": [{"name": "P", "type": "*bf16"}, {"name": "n", "type": "i32"}],
               "block": 64, "shared": 0, "hash": "abc123", "global_scratch": 0, "profile_scratch": 0,
               "fn": "_index_score"}
    kit = types.SimpleNamespace(_load=lambda v: "fake_fn")
    pargs = {"P": X.Ptr(0x1000, "*bf16"), "n": 128}
    pk = X.prepack_triton(kit, variant, pargs, fn_name="_index_score")
    check("M6 Triton args pre-packed once (holders/arr built, types right)",
          len(pk.packed) == 4 and len(pk.holders) == 4 and
          isinstance(pk.packed[0], ctypes.c_uint64) and int(pk.packed[0].value) == 0x1000 and
          isinstance(pk.packed[1], ctypes.c_int32) and int(pk.packed[1].value) == 128 and
          isinstance(pk.packed[2], ctypes.c_uint64) and isinstance(pk.packed[3], ctypes.c_uint64),
          str([type(x).__name__ for x in pk.packed]))
    check("M6 timing helpers exist", hasattr(X, "time_kernel_batch") and hasattr(X, "eager_gap_evidence"))
    src = inspect.getsource(X.time_kernel_batch)
    check("M6 timing uses captured graph batch on default-stream events and records gap evidence",
          "capture_kernel_graph" in src and "graph.launch_on(None)" in src and
          "eager_gap_evidence" in src and '"timestamp"' not in src)


def test_m6_analyzer_order_b_never_gates():
    global AN
    # covered partly in M3; assert timing fields are validated for B too
    recs = _make_records(AN, include_b=True)
    corr = _make_correctness()
    check("M6 B non-finite timing rejected (INCOMPLETE)",
          AN.gate_eval(_mutate(recs, len(recs) - 1, tri_ms=float("nan")), correctness=corr)["status"] == "INCOMPLETE")
    check("M6 B rows reported but excluded from gate/savings",
          all(c["group"] in ("solo", "four_stream") for c in AN.gate_eval(recs, correctness=corr)["cells"]))
    sav = AN.round_savings(recs)
    check("M6 savings use Order A only (no hetero mixing)", len(sav) > 0 and
          all(s["layout"] in AN.GATE_LAYOUTS for s in sav))


# ---- N2 ---------------------------------------------------------------------------------------------------------
def test_n2_ref_decode_nan_alignment():
    global R
    nb = R.f32_to_bf16_bits(np.array([np.float32(np.nan), np.float32(-np.nan)], np.float32))
    check("N2 bf16 NaN canonicalized to 0x7fff", int(nb[0]) == 0x7FFF and int(nb[1]) == 0x7FFF,
          f"{int(nb[0]):04x} {int(nb[1]):04x}")
    check("N2 canonical relu helper exists", hasattr(R, "relu_triton_isa_canonical"))
    x = np.array([np.float32(np.nan), np.float32(-0.0), np.float32(-1.0), np.float32(2.0)], np.float32)
    r = R.relu_triton_isa_canonical(x)
    check("N2 canonical relu NaN->+0, -0 preserved",
          bool(r[0] == 0 and not np.signbit(r[0])) and bool(r[1] == 0 and np.signbit(r[1])) and
          r[2] == 0 and r[3] == 2.0, str(r))
    check("N2 head_sum has canonical_nan option",
          "canonical_nan" in inspect.signature(R.head_sum_triton_isa).parameters)
    check("N2 docstring documents design canonicalization / difference",
          "N2" in (R.__doc__ or "") and "0x7fff" in (R.__doc__ or "") and
          "canonical_nan" in (R.head_sum_triton_isa.__doc__ or ""))
    # legacy default keeps old class-only tests passing (documented difference)
    dots = np.full((32, 1), np.nan, dtype=np.float32)
    w = np.zeros(32, np.float32); w[0] = 1.0
    with np.errstate(invalid="ignore"):
        legacy = R.head_sum_triton_isa(dots, w)
    canon = R.head_sum_triton_isa(dots, w, canonical_nan=True)
    check("N2 default legacy NaN propagation documented / canonical gives 0",
          bool(np.isnan(legacy[0])) and canon[0] == 0.0, str((legacy, canon)))


# ---- cx3 code-review regressions: one test per finding, plus CLI exit codes --------------------------------
def _raw_bench_records(AN, speedup=3.0, hip_available=True):
    out = []
    for order, cell, layout, label, ctx in AN.required_cells():
        out.append(_raw_record(AN, "A", cell, layout, label, ctx,
                               speedup=(speedup if hip_available else None),
                               hip_available=hip_available))
    return out


def _write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _guard_record(corr, check_id, **kw):
    out = copy.deepcopy(corr)
    for r in out:
        if r.get("check_id") == check_id:
            r.update(kw)
            return out
    raise AssertionError(f"check_id {check_id} not found")


def test_cx3_c1_statuses_and_unresolved_guard():
    g_fault = T.guard_verdict(True, True, "INCOMPLETE", False)
    check("C1 guard kernel fault is FAIL even with unproven negative control",
          g_fault.get("status") == "FAIL" and g_fault.get("ok") is False, str(g_fault))
    g_unproven = T.guard_verdict(True, True, "INCOMPLETE", True)
    check("C1 unproven negative control -> INCOMPLETE (never PASS)",
          g_unproven.get("status") == "INCOMPLETE" and g_unproven.get("ok") is None, str(g_unproven))
    g_unavail = T.guard_verdict(False, False, "PASS", None)
    check("C1 unavailable guard -> INCOMPLETE",
          g_unavail.get("status") == "INCOMPLETE" and g_unavail.get("ok") is None, str(g_unavail))

    ids = T.required_check_ids()
    recs = _full_correctness()
    ev_ok = T.evaluate_suite(recs, ids, run_id="run-1")
    check("C1 complete actual checks PASS", ev_ok["status"] == "PASS" and ev_ok["ok"] is True and
          ev_ok["full_matrix"] is True, str(ev_ok["status"]))
    guard_id = "memory:dense_keys:guard"
    recs_inc = _guard_record(recs, guard_id, ok=None, status="INCOMPLETE")
    ev_inc = T.evaluate_suite(recs_inc, ids, run_id="run-1")
    check("C1 unresolved/incomplete guard makes suite INCOMPLETE/nonzero",
          ev_inc["status"] == "INCOMPLETE" and ev_inc["ok"] is False and ev_inc["full_matrix"] is False,
          str((ev_inc["status"], ev_inc["reasons"])))
    recs_fail = _guard_record(recs, guard_id, ok=False, status="FAIL")
    ev_fail = T.evaluate_suite(recs_fail, ids, run_id="run-1")
    check("C1 guard kernel fault makes suite FAIL", ev_fail["status"] == "FAIL" and ev_fail["ok"] is False)

    sha = "a" * 64
    meta = _bench_meta()
    res_inc = AN.check_correctness(recs_inc, sha, expected_meta=meta, allowed_run_ids={"run-1"})
    check("C1 analyzer rejects unresolved guard correctness receipt",
          res_inc["ok"] is False and not res_inc["reasons"] == [], str(res_inc["reasons"][:3]))
    res_fail = AN.check_correctness(recs_fail, sha, expected_meta=meta, allowed_run_ids={"run-1"})
    check("C1 analyzer rejects guard-fault receipt", res_fail["ok"] is False)
    corr_no_nc = _full_correctness(omit={"memory:negative_control"})
    res_no_nc = AN.check_correctness(corr_no_nc, sha, expected_meta=meta, allowed_run_ids={"run-1"})
    check("C1 analyzer requires PASS negative control from same run",
          res_no_nc["ok"] is False and any("negative control" in r for r in res_no_nc["reasons"]),
          str(res_no_nc["reasons"][:3]))
    corr_nc_inc = _guard_record(_full_correctness(), "memory:negative_control",
                                ok=None, status="INCOMPLETE", receipt_status="INCOMPLETE")
    res_nc_inc = AN.check_correctness(corr_nc_inc, sha, expected_meta=meta, allowed_run_ids={"run-1"})
    check("C1 analyzer rejects non-PASS negative control record", res_nc_inc["ok"] is False)


def test_cx3_c2_required_checks_and_unique_records():
    ids = list(T.required_check_ids())
    split_ids = [i for i in ids if i.startswith("cell:") and i.endswith(":split")]
    rowinv_ids = [i for i in ids if i.startswith("cell:") and i.endswith(":rowinv")]
    check("C2 enumerates stable required check ids (bit/struct/det/split/rowinv/targeted/memory/probe)",
          len(ids) == len(set(ids)) == 653 and len(split_ids) == 148 and len(rowinv_ids) == 17 and
          "target:decoder_probe" in ids and "memory:negative_control" in ids and
          any(i.startswith("memory:") and i.endswith(":guard") for i in ids) and
          all(f"cell:{c}:bit" in ids for s in T.default_cells() for c in [s.get("id", s["name"])]),
          str((len(ids), len(set(ids)))))
    sha, meta = "a" * 64, _bench_meta()
    corr = _full_correctness()
    res_ok = AN.check_correctness(corr, sha, expected_meta=meta, allowed_run_ids={"run-1"})
    check("C2 actual unique records per required id accepted", res_ok["ok"] is True,
          str(res_ok["reasons"][:3]))

    corr_no_split = _full_correctness(omit=set(split_ids))
    ev_ns = T.evaluate_suite(corr_no_split, ids, run_id="run-1")
    check("C2 disabled/skipped split invariance -> suite INCOMPLETE/full_matrix false",
          ev_ns["status"] == "INCOMPLETE" and ev_ns["ok"] is False and ev_ns["full_matrix"] is False and
          ev_ns["required_missing"] == len(split_ids), str((ev_ns["status"], ev_ns["required_missing"])))
    res_ns = AN.check_correctness(corr_no_split, sha, expected_meta=meta, allowed_run_ids={"run-1"})
    check("C2 analyzer rejects receipt with skipped required split checks",
          res_ns["ok"] is False and res_ns["required_missing"] is not None and res_ns["required_missing"] >= 148,
          str(res_ns["reasons"][:2]))

    corr_no_target = _full_correctness(omit={i for i in ids if i.startswith("target:")})
    res_nt = AN.check_correctness(corr_no_target, sha, expected_meta=meta, allowed_run_ids={"run-1"})
    check("C2 targeted checks disabled -> INCOMPLETE", res_nt["ok"] is False)

    cell_bit_ids = [i for i in ids if i.startswith("cell:") and i.endswith(":bit")]
    corr_trunc = _full_correctness(omit=set(cell_bit_ids[1:]))
    res_tr = AN.check_correctness(corr_trunc, sha, expected_meta=meta, allowed_run_ids={"run-1"})
    check("C2 analyzer counts actual unique bit records, not claimed 148 counters",
          res_tr["ok"] is False and res_tr["required_missing"] is not None and
          res_tr["required_missing"] >= len(cell_bit_ids) - 1, str(res_tr["reasons"][:2]))
    first_bit = next(r for r in corr_trunc if r.get("check_id") == cell_bit_ids[0])
    dup = [copy.deepcopy(first_bit) for _ in range(len(cell_bit_ids) - 1)]
    corr_dup = _full_correctness(omit=set(cell_bit_ids[1:]), extra_records=dup)
    res_dup = AN.check_correctness(corr_dup, sha, expected_meta=meta, allowed_run_ids={"run-1"})
    check("C2 duplicate records cannot inflate unique required coverage", res_dup["ok"] is False)


def test_cx3_m1_run_identity_stale_receipts_and_pool_hash():
    check("M1 t_hipdecode CLI accepts lead --run-id",
          hasattr(T, "parse_args") and getattr(T.parse_args(["--run-id", "lead-run-7"]), "run_id", None) == "lead-run-7")
    check("M1 x_decode_index CLI accepts lead --run-id",
          getattr(X.parse_args(["--run-id", "lead-run-7"]), "run_id", None) == "lead-run-7")
    check("M1 default run id generated and differs", hasattr(DA, "new_run_id") and
          DA.new_run_id() != DA.new_run_id())
    with tempfile.TemporaryDirectory() as td:
        aot = Path(td) / "aot.json"
        aot.write_text("{}")
        aot_sha = DA.sha256_file(aot)

        class FakeLib:
            def hipRuntimeGetVersion(self, ptr):
                ptr._obj.value = 70000
                return 0

        fake_hip = types.SimpleNamespace(device_name=lambda: "Fake GPU", _lib=FakeLib())
        meta = DA.identity_meta("run-Z", hip=fake_hip, kit_dir=td, hsaco_sha256="h" * 64)
    check("M1 identity meta records device, HIP runtime, kit aot sha, harness rev, hsaco",
          meta.get("run_id") == "run-Z" and meta.get("device") == "Fake GPU" and
          meta.get("hip_runtime_version") == 70000 and meta.get("kit_sha256") == aot_sha and
          meta.get("harness_git_revision") and meta.get("hsaco_sha256") == "h" * 64, str(meta))

    old_c = T.C
    with tempfile.TemporaryDirectory() as td:
        Path(td, "negative_control.json").write_text(json.dumps(dict(
            ok=True, status="PASS", time="2000-01-01T00:00:00", device="different device", window_id="old")))
        T.C = types.SimpleNamespace(RESULTS=td)
        stale = T._load_negative_control_receipt("run-9", meta)
        T.RUN_ID = "run-9"
        stale_legacy = T._load_negative_control_receipt()
        # per-run receipt validation
        receipt = {"ok": True, "status": "PASS", "run_id": "run-9", "device": meta["device"],
                   "hip_runtime_version": meta["hip_runtime_version"], "kit_sha256": meta["kit_sha256"],
                   "harness_git_revision": meta["harness_git_revision"], "probe": T.NEG_PROBE_ID}
        run_meta = dict(meta, run_id="run-9")
        Path(td, "negative_control.run-9.json").write_text(json.dumps(receipt))
        loaded = T._load_negative_control_receipt("run-9", run_meta)
        Path(td, "negative_control.run-9.json").write_text(json.dumps(dict(receipt, device="other")))
        wrong_dev = T._load_negative_control_receipt("run-9", run_meta)
        Path(td, "negative_control.run-9.json").write_text(json.dumps(dict(receipt, status="FAIL", ok=False)))
        loaded_fail = T._load_negative_control_receipt("run-9", run_meta)
        Path(td, "negative_control.run-9.json").write_text(json.dumps(dict(receipt, status="INCOMPLETE", ok=None)))
        loaded_inc = T._load_negative_control_receipt("run-9", run_meta)
    T.C = old_c
    T.RUN_ID = None
    check("M1 stale legacy negative-control receipt rejected", stale is None and stale_legacy is None,
          str((stale, stale_legacy)))
    check("M1 per-run negative-control receipt validated (run/device/runtime/kit/probe)",
          loaded is not None and wrong_dev is None, str(wrong_dev))
    check("M1 loaded failure/unresolved imported as such",
          loaded_fail is not None and loaded_inc is not None and
          T.negative_control_check_from_receipt(loaded_fail)["status"] == "FAIL" and
          T.negative_control_check_from_receipt(loaded_fail)["ok"] is False and
          T.negative_control_check_from_receipt(loaded_inc)["status"] == "INCOMPLETE" and
          T.negative_control_check_from_receipt(loaded_inc)["ok"] is None)
    ids = T.required_check_ids()
    recs_fail = _guard_record(_full_correctness(),
                              "memory:negative_control", ok=False, status="FAIL", loaded_receipt=True)
    check("M1 loaded negative-control failure makes suite FAIL",
          T.evaluate_suite(recs_fail, ids, run_id="run-1")["status"] == "FAIL")
    recs_inc = _guard_record(_full_correctness(),
                             "memory:negative_control", ok=None, status="INCOMPLETE", loaded_receipt=True)
    check("M1 loaded negative-control incomplete makes suite INCOMPLETE",
          T.evaluate_suite(recs_inc, ids, run_id="run-1")["status"] == "INCOMPLETE")

    sha = "a" * 64
    meta = _bench_meta()
    corr = _full_correctness()
    check("M1 analyzer requires correctness/bench agree on device, kit, hsaco, runtime, revision",
          AN.check_correctness(corr, sha, expected_meta=meta, allowed_run_ids={"run-1"})["ok"] is True)
    res_bad_kit = AN.check_correctness(corr, sha, expected_meta=_bench_meta(kit_sha256="9" * 64),
                                       allowed_run_ids={"run-1"})
    res_bad_dev = AN.check_correctness(corr, sha, expected_meta=_bench_meta(device="other-gpu"),
                                       allowed_run_ids={"run-1"})
    res_bad_run = AN.check_correctness(corr, sha, expected_meta=_bench_meta(run_id="run-2"),
                                       allowed_run_ids=set())
    res_bad_tri = AN.check_correctness(corr, sha, expected_meta=_bench_meta(triton_hsaco_sha256="e2" * 32),
                                       allowed_run_ids={"run-1"})
    check("M1 analyzer rejects different oracle kit/device/run-id/triton hsaco",
          not res_bad_kit["ok"] and not res_bad_dev["ok"] and not res_bad_run["ok"] and not res_bad_tri["ok"])
    corr_other_run = _full_correctness(run_id="run-2")
    res_allowed = AN.check_correctness(corr_other_run, sha, expected_meta=_bench_meta(),
                                       allowed_run_ids={"run-1", "run-2"})
    check("M1 another run id refused unless explicitly listed",
          res_allowed["ok"] is True and
          not AN.check_correctness(corr_other_run, sha, expected_meta=_bench_meta(),
                                   allowed_run_ids={"run-1"})["ok"])

    # bench input identity hashes pool codes/scales
    spec = X.build_cell_specs()[0]
    rows = spec["rows"]
    q = np.zeros((rows, X.IH, X.ID), np.uint16)
    w = np.zeros((rows, X.IH), np.uint16)
    vis = np.zeros(rows, np.int64)
    base = np.zeros(rows, np.int64)
    h0 = X.input_sha256(123, spec, q, w, vis, base, None, None,
                        pool_codes_sha256="1" * 64, pool_scales_sha256="2" * 64)
    h_codes = X.input_sha256(123, spec, q, w, vis, base, None, None,
                             pool_codes_sha256="3" * 64, pool_scales_sha256="2" * 64)
    h_scales = X.input_sha256(123, spec, q, w, vis, base, None, None,
                              pool_codes_sha256="1" * 64, pool_scales_sha256="4" * 64)
    check("M1 bench input identity hashes pool codes/scales",
          h0 != h_codes and h0 != h_scales and
          h0 == X.input_sha256(123, spec, q, w, vis, base, None, None,
                               pool_codes_sha256="1" * 64, pool_scales_sha256="2" * 64))
    check("M1 bench CSV has run/device/runtime/revision/triton-hsaco/pool-hash columns",
          all(c in X.CSV_COLUMNS for c in ("run_id", "device", "hip_runtime_version", "harness_git_revision",
                                           "triton_hsaco_sha256", "pool_codes_sha256", "pool_scales_sha256")))


def test_cx3_m2_gate_threshold_and_diagnostic():
    recs = _make_records(AN)
    corr = _make_correctness()
    raised = False
    try:
        AN.gate_eval(recs, gate_threshold=1.0, correctness=corr)
    except (ValueError, AssertionError):
        raised = True
    check("M2 gate_eval refuses threshold below fixed 2.0x", raised)
    g_diag = AN.gate_eval(recs, gate_threshold=2.5, correctness=corr)
    check("M2 any other threshold labelled DIAGNOSTIC and never PASS",
          g_diag.get("diagnostic") is True and g_diag["status"] != "PASS" and
          "DIAGNOSTIC" in str(g_diag["status"]), str(g_diag["status"]))
    # 1.5x data at the fixed gate is FAIL (never PASS)
    g_low = AN.gate_eval(_make_records(AN, speedup=1.5), correctness=corr)
    check("M2 sub-2x data at fixed gate is FAIL", g_low["status"] == "FAIL", g_low["status"])


def test_cx3_m2_cli_exit_codes():
    with tempfile.TemporaryDirectory() as td:
        bench = Path(td) / "x.jsonl"
        corr = Path(td) / "t.jsonl"
        _write_jsonl(bench, _raw_bench_records(AN))
        _write_jsonl(corr, _make_correctness())
        with contextlib.redirect_stdout(io.StringIO()):
            rc_pass = AN.main([str(bench), "--correctness", str(corr)])
        check("M2 CLI exit 0 only on PASS", rc_pass == 0, str(rc_pass))

        _write_jsonl(bench, _raw_bench_records(AN, speedup=1.5))
        with contextlib.redirect_stdout(io.StringIO()):
            rc_fail = AN.main([str(bench), "--correctness", str(corr)])
        check("M2 CLI non-zero exit for FAIL", rc_fail != 0, str(rc_fail))

        _write_jsonl(bench, _raw_bench_records(AN))
        with contextlib.redirect_stdout(io.StringIO()):
            rc_inc = AN.main([str(bench), "--correctness", str(Path(td) / "missing.jsonl")])
        check("M2 CLI non-zero exit for INCOMPLETE", rc_inc != 0, str(rc_inc))

        _write_jsonl(bench, _raw_bench_records(AN, hip_available=False))
        with contextlib.redirect_stdout(io.StringIO()):
            rc_pend = AN.main([str(bench), "--correctness", str(corr)])
        check("M2 CLI non-zero exit for PENDING_NO_HIP", rc_pend != 0, str(rc_pend))

        _write_jsonl(bench, _raw_bench_records(AN))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_diag = AN.main([str(bench), "--correctness", str(corr), "--gate-threshold", "2.5"])
        out_diag = buf.getvalue()
        check("M2 CLI diagnostic threshold labelled DIAGNOSTIC, non-zero, no gate PASS",
              rc_diag != 0 and "DIAGNOSTIC" in out_diag and "status: PASS" not in out_diag,
              f"rc={rc_diag}")
        got_exit = None
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                AN.main([str(bench), "--correctness", str(corr), "--gate-threshold", "1.0"])
        except SystemExit as e:
            got_exit = e.code
        check("M2 CLI refuses --gate-threshold below 2.0 (non-zero exit)",
              got_exit not in (None, 0), str(got_exit))


def test_cx3_m3_decoder_probe():
    probe = HARNESS / "dec_probe.hip"
    check("M3 probe file exists", probe.is_file())
    src = probe.read_text()
    check("M3 probe includes kernel source relatively and adds probe kernels",
          '#include "../../../zig/kernels/hip/dsv41/aux_index_dec.hip"' in src and
          'extern "C" __global__ void tf_ds_dec_probe_dense' in src and
          'extern "C" __global__ void tf_ds_dec_probe_cand' in src and
          "decode16(" in src and "RegKeySource" in src and "ksrc.get(ks)" in src)
    check("M3 t_hipdecode has probe check id and functions",
          hasattr(T, "targeted_decoder_probe") and hasattr(T, "decoder_probe_fixture") and
          hasattr(T, "decoder_probe_expected") and hasattr(T, "decoder_probe_compare") and
          "target:decoder_probe" in T.required_check_ids())
    fx = T.decoder_probe_fixture()
    exp = T.decoder_probe_expected(fx)
    check("M3 fixture covers all 16 codes x 256 scales x 128 bf16 words",
          fx["codes"].shape == (4096, 64) and fx["scales"].shape == (4096, 4) and
          exp.shape == (4096, 128) and exp.dtype == np.uint16 and
          np.unique(fx["codes"]).size == 16 and np.unique(fx["scales"]).size == 256)

    def word(code, e, dim):
        return int(exp[code * 256 + e, dim])
    check("M3 raw bf16 rule: signed zero/subnormal/overflow/NaN 0x7fff and both nibbles/mixed bytes",
          word(8, 127, 0) == 0x8000 and word(0, 255, 0) == 0x7FFF and word(8, 255, 0) == 0x7FFF and
          word(7, 254, 0) == 0x7F80 and word(1, 1, 0) == 0x0040 and
          word(4, 127, 0) == 0x4000 and word(4, 127, 64) == 0x4040 and
          word(5, 127, 64) == 0x4080 and word(15, 127, 0) == 0xC0C0 and word(15, 127, 64) == 0x0000,
          str([hex(word(c, e, d)) for c, e, d in [(8, 127, 0), (0, 255, 0), (7, 254, 0), (1, 1, 0),
                                                  (4, 127, 64), (15, 127, 0)]]))
    cmp_ok = T.decoder_probe_compare(exp, exp, exp)
    check("M3 compare accepts bit-identical dense+cand output", cmp_ok["ok"] is True and
          cmp_ok["dense_mismatches"] == 0 and cmp_ok["cand_mismatches"] == 0 and
          cmp_ok["words_compared"] == 4096 * 128)
    bad_d = exp.copy(); bad_d[5, 7] ^= 1
    bad_c = exp.copy(); bad_c[0, 0] ^= 1
    cmp_bad_d = T.decoder_probe_compare(bad_d, exp, exp)
    cmp_bad_c = T.decoder_probe_compare(exp, bad_c, exp)
    check("M3 compare catches a single wrong bf16 word in dense or candidate path",
          cmp_bad_d["ok"] is False and cmp_bad_d["dense_mismatches"] == 1 and
          cmp_bad_c["ok"] is False and cmp_bad_c["cand_mismatches"] == 1 and
          len(cmp_bad_d["mismatch_samples"]) == 1)
    check("M3 probe is a required PASS check in the suite enumeration",
          "target:decoder_probe" in T.required_check_ids() and
          hasattr(T, "record_check"))


def test_cx4_r1_r2_probe_orchestration_and_schedule():
    """cx4 R1/R2: every targeted producer is scheduled by main; perfect probe output records PASS."""
    import ast
    from types import SimpleNamespace
    from unittest import mock
    tree = ast.parse((HARNESS / "t_hipdecode.py").read_text())
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    loop = next(n for n in ast.walk(main_fn) if isinstance(n, ast.For)
                and isinstance(n.target, ast.Name) and n.target.id == "fn")
    called = [x.id for x in loop.iter.elts]
    check("cx4 R1 main schedules the FP4 code/scale producer of its four required ids",
          "targeted_fp4_all_codes_scales" in called and
          sum(cid.startswith("target:fp4_codes_scales_") for cid in T.TARGETED_REQUIRED_IDS) == 4, str(called))
    fx = T.decoder_probe_fixture()
    exp = T.decoder_probe_expected(fx)
    launches = []

    class Buf:
        def __init__(self, n=0):
            self.ptr = 4096

        @staticmethod
        def of(a):
            return Buf(a.nbytes)

        def download(self, shape, dtype):
            return exp.copy()

    fake = SimpleNamespace(Buf=Buf, Module=lambda b: SimpleNamespace(function=lambda n: n),
                           launch=lambda fn, *a: launches.append(fn), sync=lambda: None)
    probe = Path(tempfile.mkdtemp()) / "dec_probe.hsaco"
    probe.write_bytes(b"not a real code object: the fake module never reads it")
    before = len(C_STUB.records)
    with mock.patch.object(T, "H", fake), mock.patch.object(T, "decoder_probe_hsaco_path", lambda: probe):
        T.targeted_decoder_probe(SimpleNamespace(), None)
    recs = [r for r in C_STUB.records[before:] if r.get("check_id") == "target:decoder_probe"]
    check("cx4 R2 perfect dense+cand probe output records PASS (no duplicate ok argument)",
          launches == ["tf_ds_dec_probe_dense", "tf_ds_dec_probe_cand"] and len(recs) == 1 and
          recs[0].get("status") == "PASS" and recs[0].get("ok") is True,
          str(recs[-1] if recs else launches))


# ---- Phase 2b: fma-side mask from the launched Triton variant --------------------------------------------------
def test_phase2b_fma_side_table_and_flags():
    global DA, T
    check("P2b fma-side shift is bit 8", DA.FLAG_FMA_SIDE_SHIFT == 8 and DA.FLAG_FMA_SIDE_MASK == 0xFF)
    check("P2b ABI size/layout unchanged (112 B, flags at offset 92)",
          ctypes.sizeof(DA.DecIndexArgs) == 112 and DA.DecIndexArgs.flags.offset == 92 and
          DA.DecIndexArgs.nout.offset == 108)
    f = DA.flags_for(keys=True, tmax=True, cand=True, dead_pad=True, has_base=True, fma_side=0x55)
    check("P2b flags_for packs mask into bits 8..15", f == ((1 | 2 | 4 | 8 | 32) | (0x55 << 8)), hex(f))
    check("P2b with_fma_side adds mask to semantic flags", DA.with_fma_side(1 | 16 | 32, 0xAA) == (49 | (0xAA << 8)))
    check("P2b validate_flags accepts mask bits", DA.validate_flags(32 | (0xFF << 8)) == (32 | (0xFF << 8)))
    for bad in (0x40, 0x80, 1 << 16, -1):
        try:
            DA.validate_flags(bad)
            raise AssertionError(f"reserved flag bits accepted: {bad}")
        except ValueError:
            pass
    for bad_side in (-1, 0x100, 256):
        try:
            DA.flags_for(has_base=True, fma_side=bad_side)
            raise AssertionError(f"bad fma-side mask accepted: {bad_side}")
        except ValueError:
            pass
    handle = types.SimpleNamespace(fn_dense="d", fn_cand="c")
    plan = DA.launch_plan(handle, q=1, k=2, ks=3, w=4, vis=5, base=6, out=7, tmax=8, cand=5, cblk=5,
                          rows=4, n=1024,
                          flags=DA.flags_for(keys=True, tmax=True, has_base=True, fma_side=0x50))
    rec = DA.launch_record(plan)
    check("P2b plan flags/launch record carry the mask",
          plan.flags == ((35 | (0x50 << 8))) and rec["fma_side_mask"] == 0x50 and rec["flags"] == plan.flags,
          str((hex(plan.flags), rec["fma_side_mask"])))
    table = DA.load_fma_sides()
    cases = [
        ("_index_score", "f4c422302b6630d993bc73417183c71469576cfe10adf8a20bfc76f168cafebd", 0x55),
        ("_index_score", "68b2edefd5adec6ac0e8f5ef9083e2bade7aabb46171f57b60f7fc67c7e848af", 0xAA),
        ("_index_score", "5c6113a3773f4480b662656be757dcdbcf95c7cc730de6613c88ab4b08b0d560", 0x50),
        ("_index_score", "daf8034e3e7940454428012198086ef8a61ca753c4464a8a18e720a5d4152095", 0x00),
        ("_index_score_cand", "8af4b6528b53612c35877da2e9cb74795899ca962458bcc27ebd84d615b6bf8f", 0x00),
    ]
    for fn, h, want in cases:
        got = DA.fma_mask_for_variant(fn, {"fn": fn, "hash": h}, table)
        check(f"P2b mask derived from launched variant {fn} {h[:8]}", got == want, f"{got} != {want}")
    check("P2b t_hipdecode variant_fma_mask uses the same fixture table",
          T.variant_fma_mask("_index_score", {"hash": cases[0][1]}) == 0x55)


def test_phase2b_ref_decode_side_mask_positions():
    global R
    rng = np.random.default_rng(0)
    n = 256
    dots = rng.standard_normal((32, n)).astype(np.float32)
    w = R.bf16_to_f32((rng.standard_normal(32) * 0.7).astype(np.float32))
    base = np.asarray(R.head_sum_triton_isa(dots, w, side_mask=0), np.float32).view(np.uint32)
    m55 = np.asarray(R.head_sum_triton_isa(dots, w, side_mask=0x55), np.float32).view(np.uint32)
    diff = base != m55
    pos = np.arange(n)
    hi = np.isin(pos % 16, (0, 1, 4, 5, 8, 9, 12, 13))
    check("P2b ref_decode side mask 0x55 differs from 0 only at positions {0,1,4,5,8,9,12,13} mod 16",
          not bool(np.any(diff[~hi])), str(np.nonzero(diff & ~hi)[0][:10]))
    check("P2b ref_decode side mask 0x55 differs on random data inside those positions",
          bool(np.any(diff[hi])), f"diffs={int(diff.sum())}")
    q = C_STUB.rand_bf16(rng, (R.IH, R.ID), 0.5)
    wb = C_STUB.rand_bf16(rng, (R.IH,), 0.2)
    codes = rng.integers(0, 256, size=(64, R.ID // 2), dtype=np.uint8)
    scales = np.clip(120 + rng.integers(-3, 4, size=(64, R.ID // 32)), 2, 252).astype(np.uint8)
    kf = R.decode_keys_bf16(codes, scales)
    s0 = np.asarray(R.scores_triton(q, wb, kf, side_mask=0), np.float32).view(np.uint32)
    s55 = np.asarray(R.scores_triton(q, wb, kf, side_mask=0x55), np.float32).view(np.uint32)
    d = s0 != s55
    p = np.arange(64)
    hi64 = np.isin(p % 16, (0, 1, 4, 5, 8, 9, 12, 13))
    check("P2b scores_triton forwards side_mask (only hi positions differ)",
          not bool(np.any(d[~hi64])), str(np.nonzero(d & ~hi64)[0][:10]))


def test_phase2b_unknown_variant_fails_never_zero():
    global T, DA, X
    unknown = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff"
    try:
        T.variant_fma_mask("_index_score", {"hash": unknown})
        raise AssertionError("unknown variant accepted as a mask")
    except KeyError:
        pass
    try:
        DA.fma_mask_for_variant("_index_score", {"hash": unknown[:16]})
        raise AssertionError("hash16 accepted as a full variant hash")
    except KeyError:
        pass
    spec = T.make_spec_custom("p2b_unknown", "keys", 1, 64, np.array([64], np.int64),
                              np.array([0], np.int64), keys=True, tmax=True)
    spec["fma_side_mask"] = None
    out_words = 64 + T.TAIL_WORDS
    tm_words = 1 + T.TAIL_WORDS
    tri_out = np.zeros(out_words, np.int64); hip_out = tri_out.copy()
    tri_tm = np.zeros(tm_words, np.int64); hip_tm = tri_tm.copy()
    res = dict(tri_out=tri_out, hip_out=hip_out, tri_tm=tri_tm, hip_tm=hip_tm,
               var={"fn": "_index_score", "hash": unknown},
               mask_error="variant missing from index_fma_sides.json",
               inputs=dict(q=np.zeros((1, T.IH, T.ID), np.uint16), w=np.zeros((1, T.IH), np.uint16),
                           vis=spec["vis"], base=spec["base"], cand=None, cblk=None))
    before = len(C_STUB.records)
    T.check_pair_record("p2b unknown variant", spec, res, "p2b:unknown")
    recs = [r for r in C_STUB.records[before:] if r.get("check_id") == "p2b:unknown:bit"]
    check("P2b unknown variant bit record is FAIL with no silent 0 mask",
          len(recs) == 1 and recs[0].get("status") == "FAIL" and recs[0].get("fma_side_mask") is None and
          recs[0].get("triton_variant_hash") == unknown and "missing" in str(recs[0].get("error")),
          str(recs[-1] if recs else "no record"))
    # cell path: unknown Triton variant hash -> FAIL required cell:bit record, no HIP launch
    spec_c = T.make_spec("p2b_cell_unknown", "score", "solo4", "16K", 1, 16384)
    spec_c["id"] = spec_c["name"]
    orig_launch = T.triton_launch
    try:
        T.triton_launch = lambda *a, **k: {"fn": "_index_score", "hash": unknown}
        before = len(C_STUB.records)
        dummy = types.SimpleNamespace(ptr=0x5000)
        T.run_cell(None, spec_c, None, None, dummy, dummy, np.random.default_rng(1), T.parse_args([]),
                   {"cells": 0}, {})
        recs = [r for r in C_STUB.records[before:] if r.get("check_id") == f"cell:{spec_c['id']}:bit"]
        check("P2b unknown variant hash in a cell -> FAIL cell:bit record",
              len(recs) == 1 and recs[0].get("status") == "FAIL" and
              recs[0].get("fma_side_mask") is None and recs[0].get("triton_variant_hash") == unknown,
              str(recs[-1] if recs else "no record"))
    finally:
        T.triton_launch = orig_launch
    # x_decode packs the mask into HIP flags bits 8..15
    specs_x = X.build_cell_specs()
    spec_x = next(s for s in specs_x if s["case"] == "d" and s["layout"] == "solo_r4" and
                  s["context_label"] == "76K")
    spec_x["fma_side_mask"] = 0x50

    class O:
        def __init__(self, ptr=0, nbytes=0):
            self.ptr, self.nbytes = ptr, nbytes

    bufs = {"q": O(0x101), "w": O(0x201), "vis": O(0x301), "base": O(0x401),
            "out": O(0x601), "tmax": O(0x701), "cblk": O(0x801)}
    plan = X.hip_plan_for(types.SimpleNamespace(fn_dense="d", fn_cand="c"), spec_x, bufs, O(0x901), O(0xA01))
    check("P2b x_decode hip_plan_for packs mask into flags bits 8..15",
          plan.flags == (spec_x["flags_hip"] | (0x50 << 8)), hex(plan.flags))


def test_phase2b_dump_on_failed_bit():
    global T
    with tempfile.TemporaryDirectory() as td:
        old = T.DUMP_DIR
        T.DUMP_DIR = td
        try:
            args = T.parse_args(["--dump-dir", td])
            check("P2b --dump-dir parsed", args.dump_dir == td)
            spec = T.make_spec_custom("p2b_dump", "keys", 1, 64, np.array([64], np.int64),
                                      np.array([0], np.int64), keys=True, tmax=True)
            h = "f4c422302b6630d993bc73417183c71469576cfe10adf8a20bfc76f168cafebd"
            spec["fma_side_mask"] = 0x55
            out_words = 64 + T.TAIL_WORDS
            tm_words = 1 + T.TAIL_WORDS
            tri_out = np.zeros(out_words, np.int64); hip_out = tri_out.copy(); hip_out[3] ^= 1
            tri_tm = np.zeros(tm_words, np.int64); hip_tm = tri_tm.copy()
            q = np.zeros((1, T.IH, T.ID), np.uint16); w = np.zeros((1, T.IH), np.uint16)
            res = dict(tri_out=tri_out, hip_out=hip_out, tri_tm=tri_tm, hip_tm=hip_tm,
                       var={"fn": "_index_score", "hash": h}, mask_error=None,
                       inputs=dict(q=q, w=w, vis=spec["vis"], base=spec["base"], cand=None, cblk=None))
            before = len(C_STUB.records)
            T.check_pair_record("p2b forced bit failure", spec, res, "p2b:dump_force")
            recs = [r for r in C_STUB.records[before:] if r.get("check_id") == "p2b:dump_force:bit"]
            check("P2b forced failure records FAIL bit", len(recs) == 1 and recs[0].get("status") == "FAIL")
            rec = recs[0]
            check("P2b bit record records mask and full Triton variant hash",
                  rec.get("fma_side_mask") == 0x55 and rec.get("triton_variant_hash") == h and
                  rec.get("triton_variant") == h[:16], str(rec))
            dp = rec.get("dump_path")
            check("P2b FAIL bit saved dump_path", dp is not None and Path(dp).is_file(), str(dp))
            z = np.load(dp, allow_pickle=True)
            want = {"tri_out", "hip_out", "tri_tm", "hip_tm", "q", "w", "vis", "base", "cand", "cblk", "spec"}
            check("P2b dump npz has both outputs, tmax, inputs and spec", set(z.files) == want, str(set(z.files)))
            check("P2b dump arrays match the failed comparison",
                  np.array_equal(z["tri_out"], tri_out) and np.array_equal(z["hip_out"], hip_out) and
                  np.array_equal(z["tri_tm"], tri_tm) and np.array_equal(z["hip_tm"], hip_tm) and
                  np.array_equal(z["q"], q) and np.array_equal(z["w"], w) and
                  np.array_equal(z["vis"], spec["vis"]) and np.array_equal(z["base"], spec["base"]) and
                  z["cand"].shape == (0,) and z["cblk"].shape == (0,))
            check("P2b dump spec string carries name and fma_side_mask",
                  "p2b_dump" in str(z["spec"].item()) and "fma_side_mask" in str(z["spec"].item()),
                  str(z["spec"].item())[:200])
        finally:
            T.DUMP_DIR = old


# ---- main -------------------------------------------------------------------------------------------------------
def main():
    global ARGS, HARNESS, DA, R, T, X, AN, H_STUB, C_STUB, TI_STUB
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness-dir", default=os.environ.get("DEC_HARNESS_DIR", str(HERE)))
    ap.add_argument("--json", default=None)
    ARGS = ap.parse_args()
    HARNESS = Path(ARGS.harness_dir).resolve()
    sys.path.insert(0, str(HARNESS))
    H_STUB, C_STUB, TI_STUB = make_stubs()
    import dec_abi as DA  # noqa: E402
    import ref_decode as R  # noqa: E402
    import t_hipdecode as T  # noqa: E402
    TI_STUB.scores_of_keys = R.scores_of_keys
    import x_decode_index as X  # noqa: E402
    import an_decode_index as AN  # noqa: E402
    T.H = H_STUB
    T.C = C_STUB
    T.TI = TI_STUB

    tests = [
        test_c1_dec_abi_loads_both_symbols,
        test_c1_launch_plan_modes_and_capture,
        test_c1_scripts_use_only_launch_plan,
        test_m1_row_invariance_ideal_and_corrupt,
        test_m1_bound_check_score_and_candidate,
        test_m1_structural_check_ideal_and_corrupt,
        test_m2_guard_buffer_geometry_validation,
        test_m2_memory_cases_and_negative_control_wired,
        test_m3_required_matrix_and_gate,
        test_m3_read_records_order_dedupe,
        test_m5_matrix_rows_and_cblk_cases,
        test_m5_rotation_bases_fixtures,
        test_m5_decoder_receipts_and_operand_fixture,
        test_m5_graph_replay_and_dec_abi_graph,
        test_m6_args_hsaco_b_hetero_and_timing,
        test_m6_analyzer_order_b_never_gates,
        test_n2_ref_decode_nan_alignment,
        test_cx3_c1_statuses_and_unresolved_guard,
        test_cx3_c2_required_checks_and_unique_records,
        test_cx3_m1_run_identity_stale_receipts_and_pool_hash,
        test_cx3_m2_gate_threshold_and_diagnostic,
        test_cx3_m2_cli_exit_codes,
        test_cx3_m3_decoder_probe,
        test_cx4_r1_r2_probe_orchestration_and_schedule,
        test_phase2b_fma_side_table_and_flags,
        test_phase2b_ref_decode_side_mask_positions,
        test_phase2b_unknown_variant_fails_never_zero,
        test_phase2b_dump_on_failed_bit,
    ]
    print(f"harness dir: {HARNESS}")
    for t in tests:
        run_test(t)
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\nSUMMARY: {len(RESULTS)} tests, {len(RESULTS) - n_fail} passed, {n_fail} failed")
    for name, ok, msg in RESULTS:
        if not ok:
            print(f"  FAIL {name}: {msg}")
    if ARGS.json:
        Path(ARGS.json).write_text(json.dumps({"harness_dir": str(HARNESS), "results": [
            {"test": n, "ok": ok, "error": msg} for n, ok, msg in RESULTS], "failed": n_fail}, indent=2))
    if n_fail == 0:
        print("ALL CPU HARNESS CHECKS PASSED")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
