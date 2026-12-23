"""ctypes ABI + launch planning/capture helper for the decode indexer HIP kernels.

Fixed phase-2 contract (`PHASE2-CONTRACT.md`, `DESIGN.md` section 5.1):
  * one code object `aux_index_dec.hsaco` exports two symbols:
      dense/score/keys : `tf_ds_aux_index_dec_h32_d128`
      candidate blocks : `tf_ds_aux_index_dec_cand_h32_d128`
    `load_kernel` loads and keeps **both** functions (and the module image).
  * one function, `launch_plan`, derives the symbol, tile count `nt`, grid, output row stride,
    output buffer extent, tmax extent and flags contract from the mode (`FLAG_CBLK`).
    Every GPU launch in `t_hipdecode.py` / `x_decode_index.py` goes through `launch_plan`
    followed by `exec_plan`; `exec_plan` re-asserts the contract on every launch (including
    CPU runs with a fake launcher).
  * `LaunchCapture` records the checked launch contract (symbol, nt, grid, stride, out extent,
    flags) of every launch.

ABI struct (112 bytes, offsets asserted):
    tf_ds_aux_index_dec_args {
        u64 q, k, ks, w, vis, base, out, tmax, cand, cblk;
        i32 rows, n, nt, flags, cs, cb, cbs, nout;
    }
flags: bit0 KEYS, bit1 TMAX, bit2 CAND, bit3 DEAD_PAD, bit4 CBLK, bit5 HAS_BASE,
       bits 8..15 fma-side mask (bit 8+e = accumulator element e uses hi-fma); bits 6-7 and 16-31 zero.
`nt` = ceil(n/64) for score/keys modes, ceil(nout/64) for CBLK mode.
Grid = (ceil(rows/8), splits, 1), block 256, splits = max(1, min(nt, 240 // groups)).
CBLK output row stride/extent = nout (not n); score/keys = n.

Also provides low-level HIP stream/graph wrappers (`hip_create_stream`, `capture_graph_of_launches`,
`CapturedGraph`, `PackedKernel`) used by graph replay (M5) and graph-batch timing (M6), plus
`prepack` for pre-built kernel arguments.  hiprt is imported lazily so this module can be
imported on a CPU-only host without libamdhip64.

HSACO lookup: env `TRI_INDEX_DEC_HSACO`, default `<TRI_WORK>/build/aux_index_dec.hsaco`
(TRI_WORK defaults to ~/tfp/tri, the same default as common.ROOT).
"""

import ctypes
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

# ---- constants -----------------------------------------------------------------------------------------------
SYMBOL = "tf_ds_aux_index_dec_h32_d128"
SYMBOL_CAND = "tf_ds_aux_index_dec_cand_h32_d128"
SYMBOLS = ("dense", "cblk")
SYMBOL_FOR_MODE = {"dense": SYMBOL, "cblk": SYMBOL_CAND}
BLOCK = 256
ROW_GROUP = 8
TARGET_WGS = 240
TILE_KEYS = 64
CB = 8

FLAG_KEYS = 1 << 0
FLAG_TMAX = 1 << 1
FLAG_CAND = 1 << 2
FLAG_DEAD_PAD = 1 << 3
FLAG_CBLK = 1 << 4
FLAG_HAS_BASE = 1 << 5
FLAG_FMA_SIDE_SHIFT = 8
FLAG_FMA_SIDE_MASK = 0xFF
FLAG_FMA_SIDE_BITS = FLAG_FMA_SIDE_MASK << FLAG_FMA_SIDE_SHIFT
FLAG_ALL = ((1 << 6) - 1) | FLAG_FMA_SIDE_BITS

_U64 = ctypes.c_uint64
_I32 = ctypes.c_int32


class DecIndexArgs(ctypes.Structure):
    """By-value argument struct (112 bytes)."""

    _fields_ = (
        [("q", _U64), ("k", _U64), ("ks", _U64), ("w", _U64), ("vis", _U64),
         ("base", _U64), ("out", _U64), ("tmax", _U64), ("cand", _U64), ("cblk", _U64)]
        + [("rows", _I32), ("n", _I32), ("nt", _I32), ("flags", _I32),
           ("cs", _I32), ("cb", _I32), ("cbs", _I32), ("nout", _I32)]
    )


DecArgs = DecIndexArgs

assert ctypes.sizeof(DecIndexArgs) == 112, ctypes.sizeof(DecIndexArgs)

_EXPECTED_OFFSETS = {
    "q": 0, "k": 8, "ks": 16, "w": 24, "vis": 32,
    "base": 40, "out": 48, "tmax": 56, "cand": 64, "cblk": 72,
    "rows": 80, "n": 84, "nt": 88, "flags": 92,
    "cs": 96, "cb": 100, "cbs": 104, "nout": 108,
}
for _name, _off in _EXPECTED_OFFSETS.items():
    assert getattr(DecIndexArgs, _name).offset == _off, (_name, getattr(DecIndexArgs, _name).offset)


def cdiv(a, b):
    return (a + b - 1) // b


# ---- flags / mode derivation -----------------------------------------------------------------------------------
def fma_side_bits(side):
    """Pack the 8-bit fma-side mask into flags bits 8..15 (bit 8+e = accumulator element e hi-fma)."""
    side = int(side)
    if side < 0 or side > FLAG_FMA_SIDE_MASK:
        raise ValueError(f"fma-side mask must be 0..0xff, got {side}")
    return side << FLAG_FMA_SIDE_SHIFT


def with_fma_side(flags, side=0):
    """Add the fma-side mask to a flags word that carries only the semantic bits (validated)."""
    flags = int(flags)
    if flags & FLAG_FMA_SIDE_BITS:
        raise ValueError(f"flags already carry fma-side bits: 0x{flags:x}")
    return validate_flags(flags | fma_side_bits(side))


def flags_for(keys=False, tmax=False, cand=False, dead_pad=False, cblk=False, has_base=True, fma_side=0):
    """Build the flags word from semantic booleans and the fma-side mask."""
    f = 0
    if keys:
        f |= FLAG_KEYS
    if tmax:
        if not keys:
            raise ValueError("TMAX requires KEYS")
        f |= FLAG_TMAX
    if cand:
        f |= FLAG_CAND
    if dead_pad:
        f |= FLAG_DEAD_PAD
    if cblk:
        f |= FLAG_CBLK
    if has_base:
        f |= FLAG_HAS_BASE
    f |= fma_side_bits(fma_side)
    return validate_flags(f)


def validate_flags(flags):
    """Validate the flags word for the supported decode domain (raises ValueError)."""
    flags = int(flags)
    if flags < 0 or (flags & ~FLAG_ALL):
        raise ValueError(f"reserved flag bits set: 0x{flags:x}")
    keys = bool(flags & FLAG_KEYS)
    tmax = bool(flags & FLAG_TMAX)
    cand = bool(flags & FLAG_CAND)
    dead_pad = bool(flags & FLAG_DEAD_PAD)
    cblk = bool(flags & FLAG_CBLK)
    if tmax and not keys:
        raise ValueError("TMAX requires KEYS")
    if dead_pad and not (keys and tmax):
        raise ValueError("DEAD_PAD requires KEYS and TMAX")
    if cblk:
        if not keys:
            raise ValueError("CBLK requires KEYS")
        if tmax or cand or dead_pad:
            raise ValueError("CBLK forbids TMAX/CAND/DEAD_PAD")
    return flags


def mode_for_flags(flags):
    validate_flags(flags)
    return "cblk" if (int(flags) & FLAG_CBLK) else "dense"


def symbol_for_flags(flags):
    return SYMBOL_FOR_MODE[mode_for_flags(flags)]


def nt_for(flags, n, nout=0):
    """Tile count for the mode: ceil(nout/64) in CBLK mode, ceil(n/64) otherwise."""
    mode = mode_for_flags(flags)
    if mode == "cblk":
        if int(nout) <= 0:
            raise ValueError("CBLK mode requires positive nout")
        return cdiv(int(nout), TILE_KEYS)
    return cdiv(int(n), TILE_KEYS)


def out_stride_for(flags, n, nout=0):
    """Output row stride in elements: nout in CBLK mode, n otherwise."""
    return int(nout) if mode_for_flags(flags) == "cblk" else int(n)


def splits_for(rows, nt, target=TARGET_WGS, row_group=ROW_GROUP):
    """Key-tile split count (grid y): about `target` workgroups in all, at most one tile each."""
    groups = max(1, (int(rows) + row_group - 1) // row_group)
    return max(1, min(int(nt), int(target) // groups))


def grid_for(rows, nt, target=TARGET_WGS, row_group=ROW_GROUP):
    """Grid (row groups, tile splits, 1)."""
    groups = max(1, (int(rows) + row_group - 1) // row_group)
    return (groups, splits_for(rows, nt, target, row_group), 1)


def hsaco_path(explicit=None):
    """Resolved path of the decode kernel code object."""
    env = os.environ.get("TRI_INDEX_DEC_HSACO")
    if explicit:
        return Path(explicit)
    if env:
        return Path(env)
    root = Path(os.environ.get("TRI_WORK", Path.home() / "tfp" / "tri"))
    return root / "build" / "aux_index_dec.hsaco"


# ---- both-symbol loader ----------------------------------------------------------------------------------------
@dataclass
class KernelHandle:
    """Loaded code object with both decode symbols kept alive."""

    fn_dense: object
    fn_cand: object
    mod: object
    path: str
    symbols: dict = field(default_factory=dict)

    def function_for(self, mode):
        if mode == "cblk":
            return self.fn_cand
        if mode == "dense":
            return self.fn_dense
        raise ValueError(f"unknown mode {mode!r}")


def load_kernel(explicit=None, verbose=True):
    """Load aux_index_dec.hsaco, keep module alive, and return a KernelHandle with both functions.

    Returns None only when the hsaco file is absent.  A present hsaco missing either required
    symbol raises (a present-but-incompatible code object must never silently fall back).
    """
    path = hsaco_path(explicit)
    if not path.is_file():
        if verbose:
            print(f"[x_decode_index] HIP decode hsaco absent at {path}; running Triton only", flush=True)
        return None
    import hiprt as H  # local import: only needed on the GPU node
    image = path.read_bytes()
    mod = H.Module(image)
    fn_dense = mod.function(SYMBOL)
    fn_cand = mod.function(SYMBOL_CAND)
    return KernelHandle(fn_dense=fn_dense, fn_cand=fn_cand, mod=mod, path=str(path),
                        symbols={SYMBOL: fn_dense, SYMBOL_CAND: fn_cand})


# ---- launch planning / contract --------------------------------------------------------------------------------
@dataclass
class LaunchPlan:
    mode: str
    symbol: str
    fn: object
    nt: int
    grid: tuple
    splits: object
    rows: int
    n: int
    nout: int
    flags: int
    cs: int
    cb: int
    cbs: int
    out_stride: int
    out_extent: int
    out_dtype_itemsize: int
    out_bytes: int
    tmax_stride: int
    tmax_extent: int
    tmax_bytes: int
    args: DecIndexArgs


def make_args(q, k, ks, w, vis, base, out, tmax, cand, cblk,
              rows, n, nt, flags, cs, cb, cbs, nout):
    """Build a DecIndexArgs from device addresses (ints) and int32 scalars."""
    return DecIndexArgs(int(q), int(k), int(ks), int(w), int(vis),
                        int(base), int(out), int(tmax), int(cand), int(cblk),
                        int(rows), int(n), int(nt), int(flags), int(cs), int(cb),
                        int(cbs), int(nout))


def launch_plan(handle, *, q, k, ks, w, vis, base, out, tmax, cand, cblk,
                rows, n, flags, cs=0, cb=CB, cbs=0, nout=0, splits=None):
    """The one function that derives symbol, nt, grid, output stride/extent and flags contract from the mode.

    `handle` is a KernelHandle (or any object with `fn_dense`/`fn_cand`, e.g. a CPU fake).
    """
    rows = int(rows)
    n = int(n)
    flags = validate_flags(flags)
    if rows < 1:
        raise ValueError(f"rows must be >= 1, got {rows}")
    mode = mode_for_flags(flags)
    if mode == "cblk":
        nout = int(nout)
        if nout <= 0:
            raise ValueError("CBLK mode requires positive nout")
        if int(cbs) < cdiv(nout, CB):
            raise ValueError(f"cbs={cbs} < ceil(nout/cb)={cdiv(nout, CB)}")
        if int(cb) != CB:
            raise ValueError(f"CBLK requires cb={CB}, got {cb}")
        if int(cs) != 0:
            raise ValueError("CBLK mode does not use cs")
    else:
        if int(nout) != 0 or int(cbs) != 0:
            raise ValueError("non-CBLK mode requires nout=0, cbs=0")
        if flags & FLAG_CAND:
            if int(cb) != CB:
                raise ValueError(f"CAND requires cb={CB}, got {cb}")
            if int(cs) < cdiv(n, CB):
                raise ValueError(f"CAND cs={cs} < ceil(n/cb)={cdiv(n, CB)}")
        else:
            if int(cs) != 0:
                raise ValueError("CAND flag clear requires cs=0")
        if int(cb) not in (CB, 0):
            raise ValueError(f"cb must be {CB} (or 0 for unused), got {cb}")
    nt = nt_for(flags, n, nout)
    out_stride = out_stride_for(flags, n, nout)
    out_extent = rows * out_stride
    itemsize = 8 if (flags & FLAG_KEYS) else 4
    out_bytes = out_extent * itemsize
    if flags & FLAG_TMAX:
        tmax_stride = nt
        tmax_extent = rows * tmax_stride
        tmax_bytes = tmax_extent * 8
    else:
        tmax_stride = 0
        tmax_extent = 0
        tmax_bytes = 0
    symbol = symbol_for_flags(flags)
    fn = handle.function_for(mode) if hasattr(handle, "function_for") else (
        handle.fn_cand if mode == "cblk" else handle.fn_dense)
    if fn is None:
        raise ValueError(f"handle has no function for mode {mode}")
    if splits is None:
        grid = grid_for(rows, nt)
        splits_val = None
    else:
        splits_val = int(splits)
        if splits_val < 1:
            raise ValueError("splits must be >= 1")
        grid = (max(1, (rows + ROW_GROUP - 1) // ROW_GROUP), splits_val, 1)
    args = make_args(q, k, ks, w, vis, base, out, tmax, cand, cblk,
                     rows, n, nt, flags, cs, cb, cbs, nout)
    return LaunchPlan(mode=mode, symbol=symbol, fn=fn, nt=nt, grid=tuple(grid), splits=splits_val,
                      rows=rows, n=n, nout=nout, flags=flags, cs=int(cs), cb=int(cb), cbs=int(cbs),
                      out_stride=out_stride, out_extent=out_extent, out_dtype_itemsize=itemsize,
                      out_bytes=out_bytes, tmax_stride=tmax_stride, tmax_extent=tmax_extent,
                      tmax_bytes=tmax_bytes, args=args)


def check_plan(plan):
    """Assert the launch plan agrees with the mode-derived contract (raises AssertionError)."""
    flags = validate_flags(plan.flags)
    mode = "cblk" if (flags & FLAG_CBLK) else "dense"
    assert plan.mode == mode, (plan.mode, mode)
    assert plan.symbol == SYMBOL_FOR_MODE[mode], (plan.symbol, SYMBOL_FOR_MODE[mode])
    exp_nt = cdiv(plan.nout, TILE_KEYS) if mode == "cblk" else cdiv(plan.n, TILE_KEYS)
    assert plan.nt == exp_nt, (plan.nt, exp_nt)
    assert plan.out_stride == (plan.nout if mode == "cblk" else plan.n), plan.out_stride
    assert plan.out_extent == plan.rows * plan.out_stride, plan.out_extent
    itemsize = 8 if (flags & FLAG_KEYS) else 4
    assert plan.out_dtype_itemsize == itemsize
    assert plan.out_bytes == plan.out_extent * itemsize
    groups = max(1, (plan.rows + ROW_GROUP - 1) // ROW_GROUP)
    assert plan.grid[0] == groups and plan.grid[2] == 1, plan.grid
    if plan.splits is None:
        assert plan.grid == grid_for(plan.rows, plan.nt), (plan.grid, grid_for(plan.rows, plan.nt))
    else:
        assert plan.grid[1] == plan.splits and plan.splits >= 1, plan.grid
    if flags & FLAG_TMAX:
        assert plan.tmax_stride == plan.nt
        assert plan.tmax_extent == plan.rows * plan.nt
        assert plan.tmax_bytes == plan.tmax_extent * 8
    else:
        assert plan.tmax_stride == 0 and plan.tmax_extent == 0 and plan.tmax_bytes == 0
    a = plan.args
    assert a.rows == plan.rows and a.n == plan.n and a.nt == plan.nt and a.flags == plan.flags
    assert a.cs == plan.cs and a.cb == plan.cb and a.cbs == plan.cbs and a.nout == plan.nout
    return True


def launch_record(plan):
    """Plain dict of the checked launch contract (recorded by LaunchCapture)."""
    return {
        "symbol": plan.symbol,
        "mode": plan.mode,
        "fn": plan.fn,
        "nt": plan.nt,
        "grid": tuple(plan.grid),
        "out_stride": plan.out_stride,
        "out_extent": plan.out_extent,
        "out_bytes": plan.out_bytes,
        "tmax_stride": plan.tmax_stride,
        "tmax_extent": plan.tmax_extent,
        "tmax_bytes": plan.tmax_bytes,
        "flags": plan.flags,
        "fma_side_mask": (plan.flags >> FLAG_FMA_SIDE_SHIFT) & FLAG_FMA_SIDE_MASK,
        "rows": plan.rows,
        "n": plan.n,
        "nout": plan.nout,
        "cs": plan.cs,
        "cb": plan.cb,
        "cbs": plan.cbs,
        "splits": plan.splits,
    }


def check_buffer_extents(plan, out_buf, tmax_buf=None):
    """Explicitly validate that the buffers cover the mode-derived extents."""
    if out_buf is not None and hasattr(out_buf, "nbytes"):
        assert int(out_buf.nbytes) >= plan.out_bytes, (out_buf.nbytes, plan.out_bytes)
    if plan.tmax_bytes > 0 and tmax_buf is not None:
        assert int(tmax_buf.nbytes) >= plan.tmax_bytes, (tmax_buf.nbytes, plan.tmax_bytes)


class LaunchCapture:
    """Records every checked launch; assertions run for every launch (GPU or CPU fake)."""

    def __init__(self, label="launch"):
        self.label = label
        self.records = []
        self.last = None

    def check(self, plan):
        check_plan(plan)
        self.last = launch_record(plan)
        return self.last

    def record(self, plan):
        rec = launch_record(plan)
        self.records.append(rec)
        return rec


# ---- pre-packed args, HIP streams/graphs and kernel launch -----------------------------------------------------
class PackedKernel:
    """Pre-packed kernel arguments: holders/pointer array built once; enqueue does no repacking."""

    def __init__(self, fn, grid, block, shared, packed_values, symbol=None):
        self.fn = fn
        self.grid = tuple(int(x) for x in grid)
        self.block = tuple(int(x) for x in block)
        self.shared = int(shared)
        self.symbol = symbol
        self.packed = list(packed_values)
        # hiprt.launch packs pointers to each by-value ctypes argument; build them once.
        self.holders = [ctypes.pointer(v) for v in self.packed]
        self.arr = (ctypes.c_void_p * max(len(self.holders), 1))(*[ctypes.cast(h, ctypes.c_void_p)
                                                                   for h in self.holders])

    def enqueue(self, stream=None, hip=None):
        """Submit one launch (stream None = HIP default stream) without Python argument repacking."""
        if hip is None:
            import hiprt as H
            hip = H
        lib = hip._lib
        err = lib.hipModuleLaunchKernel(
            self.fn, ctypes.c_uint(self.grid[0]), ctypes.c_uint(self.grid[1]), ctypes.c_uint(self.grid[2]),
            ctypes.c_uint(self.block[0]), ctypes.c_uint(self.block[1]), ctypes.c_uint(self.block[2]),
            ctypes.c_uint(self.shared), ctypes.c_void_p(None if stream is None else int(stream)),
            self.arr, ctypes.c_void_p(None))
        _hip_check(hip, err, f"hipModuleLaunchKernel({self.symbol or self.fn})")


def prepack(fn, grid, block, shared, packed_values, symbol=None):
    return PackedKernel(fn, grid, block, shared, packed_values, symbol=symbol)


def prepack_plan(plan):
    check_plan(plan)
    return PackedKernel(plan.fn, plan.grid, (BLOCK, 1, 1), 0, [plan.args], symbol=plan.symbol)


def exec_plan(plan, launcher=None, capture=None):
    """Execute a LaunchPlan.  `launcher(fn, grid, block, shared, packed)` defaults to HIP launch via hiprt;
    a fake launcher can be supplied on CPU.  The contract is checked on every call."""
    if capture is not None:
        capture.check(plan)
    else:
        check_plan(plan)
    if launcher is None:
        prepack_plan(plan).enqueue()
    else:
        launcher(plan.fn, plan.grid, (BLOCK, 1, 1), 0, [plan.args])
    if capture is not None:
        capture.record(plan)
    return plan


def _hip_check(hip, err, what):
    if err != 0:
        if hasattr(hip, "check"):
            hip.check(err, what)  # raises RuntimeError with HIP error string
        raise RuntimeError(f"HIP error {err} in {what}")


def _hip_lib(hip=None):
    if hip is None:
        import hiprt as H
        hip = H
    return hip, hip._lib


def hip_create_stream(hip=None):
    hip, lib = _hip_lib(hip)
    s = ctypes.c_void_p()
    err = lib.hipStreamCreate(ctypes.byref(s))
    _hip_check(hip, err, "hipStreamCreate")
    if not s.value:
        raise RuntimeError("hipStreamCreate returned null stream")
    return int(s.value)


def hip_stream_sync(stream, hip=None):
    hip, lib = _hip_lib(hip)
    err = lib.hipStreamSynchronize(ctypes.c_void_p(int(stream)))
    _hip_check(hip, err, "hipStreamSynchronize")


def hip_stream_destroy(stream, hip=None):
    hip, lib = _hip_lib(hip)
    _ = lib.hipStreamDestroy(ctypes.c_void_p(int(stream)))


def hip_begin_capture(stream, mode=2, hip=None):
    """Begin graph capture on `stream` (mode 2 = hipStreamCaptureModeRelaxed, as the engine uses)."""
    hip, lib = _hip_lib(hip)
    err = lib.hipStreamBeginCapture(ctypes.c_void_p(int(stream)), ctypes.c_int(int(mode)))
    _hip_check(hip, err, "hipStreamBeginCapture")


def hip_end_capture(stream, hip=None):
    hip, lib = _hip_lib(hip)
    g = ctypes.c_void_p()
    err = lib.hipStreamEndCapture(ctypes.c_void_p(int(stream)), ctypes.byref(g))
    _hip_check(hip, err, "hipStreamEndCapture")
    if not g.value:
        raise RuntimeError("hipStreamEndCapture returned null graph")
    return int(g.value)


def hip_instantiate_graph(graph, hip=None):
    # zig/src/gpu/hip/abi.zig:163 / hip_abi_check.c pins hipGraphInstantiateWithFlags(graph, flags);
    # fall back to the 5-argument hipGraphInstantiate if a HIP runtime lacks the WithFlags entry.
    hip, lib = _hip_lib(hip)
    e = ctypes.c_void_p()
    if hasattr(lib, "hipGraphInstantiateWithFlags"):
        err = lib.hipGraphInstantiateWithFlags(ctypes.byref(e), ctypes.c_void_p(int(graph)), ctypes.c_ulonglong(0))
        _hip_check(hip, err, "hipGraphInstantiateWithFlags")
    else:
        err = lib.hipGraphInstantiate(ctypes.byref(e), ctypes.c_void_p(int(graph)),
                                      ctypes.c_void_p(None), ctypes.c_void_p(None), ctypes.c_size_t(0))
        _hip_check(hip, err, "hipGraphInstantiate")
    if not e.value:
        raise RuntimeError("hipGraphInstantiate returned null graph exec")
    return int(e.value)


def hip_graph_upload(exec_graph, stream, hip=None):
    hip, lib = _hip_lib(hip)
    err = lib.hipGraphUpload(ctypes.c_void_p(int(exec_graph)), ctypes.c_void_p(int(stream)))
    _hip_check(hip, err, "hipGraphUpload")


def hip_graph_launch(exec_graph, stream, hip=None):
    """Launch an executable graph on `stream` (None = HIP default stream)."""
    hip, lib = _hip_lib(hip)
    err = lib.hipGraphLaunch(ctypes.c_void_p(int(exec_graph)),
                             ctypes.c_void_p(None if stream is None else int(stream)))
    _hip_check(hip, err, "hipGraphLaunch")


def hip_graph_destroy(graph, hip=None):
    hip, lib = _hip_lib(hip)
    _ = lib.hipGraphDestroy(ctypes.c_void_p(int(graph)))


def hip_graph_exec_destroy(exec_graph, hip=None):
    hip, lib = _hip_lib(hip)
    _ = lib.hipGraphExecDestroy(ctypes.c_void_p(int(exec_graph)))


class CapturedGraph:
    """A captured HIP graph with its stream; close() releases exec/graph/stream."""

    def __init__(self, stream, graph, exec_graph, n_launches, hip=None):
        self.stream = int(stream)
        self.graph = int(graph)
        self.exec_graph = int(exec_graph)
        self.n_launches = int(n_launches)
        self._hip = hip

    def launch(self, hip=None):
        hip_graph_launch(self.exec_graph, self.stream, hip if hip is not None else self._hip)

    def launch_on(self, stream, hip=None):
        """Launch on a chosen stream (None = default stream, useful for default-stream event timing)."""
        hip_graph_launch(self.exec_graph, stream, hip if hip is not None else self._hip)

    def upload(self, hip=None):
        hip_graph_upload(self.exec_graph, self.stream, hip if hip is not None else self._hip)

    def sync(self, hip=None):
        hip_stream_sync(self.stream, hip if hip is not None else self._hip)

    def close(self, hip=None):
        h = hip if hip is not None else self._hip
        if getattr(self, "exec_graph", None):
            hip_graph_exec_destroy(self.exec_graph, h)
            self.exec_graph = None
        if getattr(self, "graph", None):
            hip_graph_destroy(self.graph, h)
            self.graph = None
        if getattr(self, "stream", None):
            hip_stream_destroy(self.stream, h)
            self.stream = None


def capture_graph_of_launches(packed, n_launches, stream=None, upload=True, hip=None):
    """Capture `n_launches` back-to-back launches of a PackedKernel into one HIP graph.

    Capturing on `stream` records device nodes; host gaps between enqueues do not exist when the
    graph is replayed (one hipGraphLaunch submits all N nodes back-to-back on the device).
    """
    if n_launches < 1:
        raise ValueError("n_launches must be >= 1")
    hip, _ = _hip_lib(hip)
    if stream is None:
        stream = hip_create_stream(hip)
    hip_stream_sync(stream, hip)
    hip_begin_capture(stream, 2, hip)
    for _ in range(int(n_launches)):
        packed.enqueue(stream, hip)
    graph = hip_end_capture(stream, hip)
    exec_graph = hip_instantiate_graph(graph, hip)
    if upload:
        hip_graph_upload(exec_graph, stream, hip)
    return CapturedGraph(stream, graph, exec_graph, n_launches, hip=hip)


# ---- fma-side mask table (zig/src/families/dsv41/fixtures/index_fma_sides.json, the single source of truth) -----
_FMA_SIDES_CACHE = {}


def fma_sides_path(explicit=None):
    """Path of the embedded fixture table: explicit, TF_INDEX_FMA_SIDES, or the repo path."""
    if explicit is not None:
        return Path(explicit)
    env = os.environ.get("TF_INDEX_FMA_SIDES")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "zig" / "src" / "families" / "dsv41" / "fixtures" / "index_fma_sides.json"


def _parse_fma_sides(raw):
    if not isinstance(raw, dict):
        raise ValueError("index_fma_sides.json must be an object keyed by Triton function name")
    out = {}
    for fn_name, entries in raw.items():
        if not isinstance(entries, dict):
            raise ValueError(f"index_fma_sides.json[{fn_name!r}] must be an object of hash -> mask")
        group = {}
        for h, v in entries.items():
            hs = str(h).strip().lower()
            if len(hs) != 64 or any(c not in "0123456789abcdef" for c in hs):
                raise ValueError(f"bad Triton variant hash {h!r} in index_fma_sides.json[{fn_name!r}]")
            try:
                mask = int(str(v), 16)
            except ValueError as e:
                raise ValueError(f"bad fma-side mask {v!r} for {fn_name} {hs}") from e
            if mask < 0 or mask > 0xFF:
                raise ValueError(f"fma-side mask out of range (0..0xff): {v!r}")
            group[hs] = mask
        out[str(fn_name)] = group
    return out


def load_fma_sides(path=None):
    """Load and validate index_fma_sides.json once per path; returns {fn: {full_hash: mask}}."""
    p = fma_sides_path(path)
    key = str(p.resolve())
    if key in _FMA_SIDES_CACHE:
        return _FMA_SIDES_CACHE[key]
    if not p.is_file():
        raise FileNotFoundError(f"index_fma_sides.json not found at {p}")
    table = _parse_fma_sides(json.loads(p.read_text()))
    _FMA_SIDES_CACHE[key] = table
    return table


def fma_mask_for(fn_name, variant_hash, table=None):
    """Mask for `fn_name`'s full 64-hex Triton variant hash; raises KeyError when missing (never a silent 0)."""
    if table is None:
        sides = load_fma_sides()
    elif isinstance(table, (str, Path)):
        sides = load_fma_sides(table)
    else:
        sides = table
    entries = sides.get(str(fn_name))
    if not isinstance(entries, dict):
        raise KeyError(f"no fma-side entries for {fn_name} in index_fma_sides.json")
    h = str(variant_hash or "").strip().lower()
    if h not in entries:
        raise KeyError(f"Triton variant {fn_name} hash {h or '<missing>'} missing from index_fma_sides.json")
    return int(entries[h])


def fma_mask_for_variant(fn_name, variant, table=None):
    """Mask for a launched Triton variant dict (its full `hash`); raises KeyError when absent/unknown."""
    if not isinstance(variant, dict):
        raise KeyError(f"no Triton variant dict for {fn_name}")
    h = variant.get("hash")
    if not isinstance(h, str) or len(h) != 64:
        raise KeyError(f"Triton variant {fn_name} has no full 64-hex hash: {h!r}")
    return fma_mask_for(fn_name, h, table=table)


# ---- receipt identity (run id, device, HIP runtime, deployed kit, hsaco, source revision) ---------------------
def sha256_file(path):
    """sha256 hex digest of a file (chunked; no external tools)."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def harness_git_revision():
    """The harness/source git revision recorded in receipts (TRI_COMMIT/TRI_SOURCE_COMMIT override)."""
    import subprocess
    env = os.environ.get("TRI_COMMIT") or os.environ.get("TRI_SOURCE_COMMIT")
    if env:
        return env
    repo = Path(__file__).resolve().parents[3]
    try:
        out = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                      stderr=subprocess.DEVNULL, text=True).strip()
        if out:
            return out
    except Exception:  # noqa: BLE001 - git absent in a sandbox / patch dir
        pass
    return os.environ.get("TRI_SOURCE_COMMIT", "unknown")


def kit_dir_path(kit_dir=None):
    if kit_dir is not None:
        return Path(kit_dir)
    env = os.environ.get("TRI_KIT")
    if env:
        return Path(env)
    root = Path(os.environ.get("TRI_WORK", Path.home() / "tfp" / "tri"))
    return root / "kit" / "gfx1151"


def kit_sha256(kit_dir=None):
    """sha256 of the deployed Triton kit manifest `aot.json` (None if absent)."""
    p = kit_dir_path(kit_dir) / "aot.json"
    return sha256_file(p) if p.is_file() else None


def device_name(hip=None):
    """HIP device name (None when HIP/unavailable).  `hip` may be injected for CPU tests."""
    if hip is None:
        try:
            import hiprt as hip
        except Exception:  # noqa: BLE001 - CPU-only host
            return None
    fn = getattr(hip, "device_name", None)
    if callable(fn):
        try:
            v = fn()
            return str(v) if v else None
        except Exception:  # noqa: BLE001
            return None
    return None


def hip_runtime_version(hip=None):
    """HIP runtime version integer (hipRuntimeGetVersion), None when unavailable."""
    if hip is None:
        try:
            import hiprt as hip
        except Exception:  # noqa: BLE001
            return None
    lib = getattr(hip, "_lib", None)
    if lib is None:
        return None
    try:
        v = ctypes.c_int()
        err = lib.hipRuntimeGetVersion(ctypes.byref(v))
        if err == 0:
            return int(v.value)
    except Exception:  # noqa: BLE001
        pass
    return None


def new_run_id():
    """A fresh per-run identifier when the lead does not supply --run-id."""
    import time
    import uuid
    return f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def identity_meta(run_id=None, hip=None, kit_dir=None, hsaco_sha256=None):
    """The identity fields recorded in every correctness and bench receipt.

    run_id: lead-supplied or generated; device: HIP device name; hip_runtime_version: HIP runtime
    integer; kit_sha256: deployed Triton kit aot.json sha256; hsaco_sha256: new HIP code object;
    harness_git_revision: harness/source git revision.
    """
    return {
        "run_id": run_id or new_run_id(),
        "device": device_name(hip),
        "hip_runtime_version": hip_runtime_version(hip),
        "kit_sha256": kit_sha256(kit_dir),
        "hsaco_sha256": hsaco_sha256,
        "harness_git_revision": harness_git_revision(),
    }


def normalize_run_id(value):
    """Validate a run id is a safe single token (used in per-run receipt filenames)."""
    s = str(value)
    if not s or len(s) > 128 or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in s):
        raise ValueError(f"invalid run id {value!r}")
    return s
