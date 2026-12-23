"""Pure-numpy oracle for the deployed Triton decode indexer semantics.

Everything here is CPU-only and importable without HIP/ROCm.  The module covers
the exact mask / key / tmax / PAD / selection semantics of `_index_score`,
`_index_score_cand`, `_score_keys`, `_topk_sel`/`_topk_finish` and the auxiliary
candidate builders (`block_max`, `topk_indices`, `pool_pick`, `cand_fast`) from
`tools/dsv41-hip/tri/tri_kernels.py:1167-1418` and `zig/kernels/hip/dsv41/aux.hip`.
The fp32 dot arithmetic is supplied by a caller-provided score model
(`scores_fp64` / `scores_triton`) so this oracle can be used with either an FP64
reference (for the BOUND gate) or the reconstructed Triton fp32 DAG (for the
BIT-IDENTICAL comparison).  The WMMA internal accumulation model is an explicit
assumption; see `wmma_slice_chain`.

N2 NaN/special-value model vs the design's canonicalization (`DESIGN.md:71-74,93-95,386`):
  * FP4 decode -> bf16 conversion: the deployed Triton conversion canonicalizes a NaN
    result to bf16 bits `0x7fff` (sign/payload lost).  `f32_to_bf16_bits` now matches
    that canonicalization (NaN -> 0x7fff).
  * Head epilogue ReLU: the design's `vmax2` is `max(x,x)` then `max(0,x)`; NaN after
    ReLU becomes +0 and a `-0` dot is preserved.  `head_sum_triton_isa` keeps the
    legacy NumPy `np.maximum` model (NaN propagates) by default so older class-only
    oracle tests remain unchanged, and exposes the design-aligned model with
    `canonical_nan=True` (`relu_triton_isa_canonical`).  This default/legacy
    difference is documented, not a claim about GPU bits: the deployed GPU binary and
    the lead's raw-bit comparisons remain authoritative for NaN/inf/-0 payloads.
    Do not promote CPU class-equality checks to bf16 bit proofs.

Primary-source anchors:
  tri_kernels.py:1167-1192  `_index_tile`, FP4 decode + two dots (source spelling;
                            the deployed gfx1151 ISA has one 8-step chain per
                            16-head group, reproduced by `scores_triton`).
  tri_kernels.py:1195-1246  `_index_score`
  tri_kernels.py:1305-1350  `_index_score_cand`
  tri_kernels.py:1401-1418  `_score_keys`
  tri_kernels.py:1369-1398  `_topk_sel`, `_topk_finish`, `_gather_tiles`
  aux.hip:257-317           `cand_fast`, `block_max`, `pool_pick`
  cx1 audit_cpu.py          head-order witness (ISA order verified by lead)
  DESIGN.md:71-74,93-95,386 decode/relu NaN canonicalization
"""

import numpy as np

IH = 32
ID = 128
HALF = ID // 2
BN = 64
CB = 8
TOPK = 512
TOPK_FUSED_MAX = 4096
CAND_BLOCKS = 2048
PAD = np.int64(-9223372036854775808)
SENTINEL_BYTE = 0x5A
SENTINEL_U64 = np.uint64(0x5A5A5A5A5A5A5A5A)
SENTINEL_U32 = np.uint32(0x5A5A5A5A)
NEG_INF = np.float32(-np.inf)
EVERY_VIS = 1 << 40


def cdiv(a, b):
    return (a + b - 1) // b


# ---- FP4 cache decode (Triton `_e2m1`, E8M0 scale, `.to(tl.bfloat16)`) ------------------------------------------

def e2m1_bits(code):
    """E2M1 nibble (sign bit 3) -> fp32 bit pattern exactly as tri_kernels.py:833-839."""
    code = np.asarray(code, dtype=np.uint32)
    m = code & np.uint32(7)
    bits = np.where(
        m >= 2,
        (((m >> np.uint32(1)) + np.uint32(126)) << np.uint32(23)) | ((m & np.uint32(1)) << np.uint32(22)),
        np.where(m == 1, np.uint32(0x3F000000), np.uint32(0)),
    )
    return (bits | ((code & np.uint32(8)) << np.uint32(28))).astype(np.uint32)


def e2m1_f32(code):
    return e2m1_bits(code).view(np.float32)


def e8m0_f32(byte):
    """E8M0 byte -> fp32 via bitcast: 0 -> +0.0, 1 -> 2^-126, 127 -> 1, 255 -> +inf."""
    b = np.asarray(byte, dtype=np.uint32)
    return ((b << np.uint32(23)) & np.uint32(0xFFFFFFFF)).astype(np.uint32).view(np.float32)


def bf16_bits_to_f32(bits):
    """bf16 bits -> exact fp32 value (subnormals included)."""
    return (np.asarray(bits, dtype=np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_bits(x):
    """fp32 -> bf16 bits RNE, aligned with the design's Triton decode canonicalization:
    NaN -> bf16 `0x7fff` (sign/payload lost), matching the deployed compiled conversion
    (`DESIGN.md:71-74`: lsb=(u>>16)&1; r=(u+0x7fff+lsb)>>16; if (x!=x) r=0x7fff)."""
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    lsb = (u >> np.uint64(16)) & np.uint64(1)
    rounded = ((u + np.uint64(0x7FFF) + lsb) >> np.uint64(16)) & np.uint64(0xFFFF)
    nan = np.isnan(x)
    out = np.where(nan, np.uint64(0x7FFF), rounded)
    return out.astype(np.uint16)


def bf16_to_f32(x_f32):
    """Round an fp32/fp64 value to bf16 RNE and return the bf16 value as fp32."""
    return bf16_bits_to_f32(f32_to_bf16_bits(np.asarray(x_f32, dtype=np.float32)))


def decode_keys_bf16(codes, scales):
    """Decode rows of packed FP4 cache keys to bf16-valued fp32 [N, 128].

    codes [N, 64] uint8: byte j = low nibble element j | high nibble element j + 64.
    scales [N, 4] uint8: E8M0 byte per 32 elements; bytes 0,1 cover elements 0..63 and
    bytes 2,3 cover elements 64..127.  Triton computes `_e2m1(nibble) * scale_f32` in
    fp32 then converts to bf16 (tri_kernels.py:1178-1185); NaN products are canonicalized
    to bf16 0x7fff by `f32_to_bf16_bits` per DESIGN.md:71-74.
    """
    codes = np.asarray(codes, dtype=np.uint8)
    scales = np.asarray(scales, dtype=np.uint8)
    if codes.ndim == 1:
        codes = codes[None, :]
        scales = scales[None, :]
    lo_nib = codes & np.uint8(0x0F)
    hi_nib = codes >> np.uint8(4)
    # [N, 2] scale bytes -> [N, 64] repeated 32 each
    sl = np.repeat(e8m0_f32(scales[:, 0:2]), 32, axis=1)
    sh = np.repeat(e8m0_f32(scales[:, 2:4]), 32, axis=1)
    with np.errstate(invalid="ignore", over="ignore"):
        klo = e2m1_f32(lo_nib) * sl
        khi = e2m1_f32(hi_nib) * sh
    klo = bf16_to_f32(klo)
    khi = bf16_to_f32(khi)
    return np.concatenate([klo, khi], axis=1).astype(np.float32)


def decode_key_row(codes_row, scales_row):
    return decode_keys_bf16(codes_row[None, :], scales_row[None, :])[0]


def decode_tile_bf16(codes, scales, kt, ld, bn=BN):
    """Decode one 64-key tile with Triton's masked-load semantics.

    `codes`/`scales` are the whole pool arrays; `kt` [bn] int64 addresses, `ld` [bn] bool
    load mask.  Keys with ld false must not be dereferenced at all (their loads use
    other=0 for codes and other=127 for scales, decoding to +0 bf16).  Returns
    (k_lo, k_hi), each [bn, 64] fp32 holding exact bf16 values.
    """
    kt = np.asarray(kt, dtype=np.int64)
    ld = np.asarray(ld, dtype=bool)
    bn = int(bn)
    safe = np.where(ld, kt, 0)
    # clamp only for CPU indexing; masked entries are overwritten below, so out-of-range
    # masked addresses are never treated as real reads.
    safe = np.where(ld, np.clip(safe, 0, codes.shape[0] - 1), 0)
    c = np.zeros((bn, HALF), dtype=np.uint8)
    s = np.full((bn, 4), 127, dtype=np.uint8)
    if np.any(ld):
        idx = np.nonzero(ld)[0]
        c[idx] = codes[safe[idx]]
        s[idx] = scales[safe[idx]]
    lo_nib = c & np.uint8(0x0F)
    hi_nib = c >> np.uint8(4)
    sl = np.repeat(e8m0_f32(s[:, 0:2]), 32, axis=1)
    sh = np.repeat(e8m0_f32(s[:, 2:4]), 32, axis=1)
    with np.errstate(invalid="ignore", over="ignore"):
        klo = bf16_to_f32(e2m1_f32(lo_nib) * sl)
        khi = bf16_to_f32(e2m1_f32(hi_nib) * sh)
    return klo.astype(np.float32), khi.astype(np.float32)


# ---- fp32/FMA helpers and score models ---------------------------------------------------------------------------

def fma32(a, b, c):
    """Exact IEEE fp32 FMA(a, b, c), vectorised.  Here `b` is always a bf16 weight value,
    so the product is exact in float64; the TwoSum residual keeps the sum exact before
    rounding once to fp32 (same helper as oc2-triton-order/evidence/emu.py)."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    c = np.asarray(c, np.float32)
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    c64 = c.astype(np.float64)
    p = a64 * b64
    s = p + c64
    bb = s - p
    err = (p - (s - bb)) + (c64 - bb)
    y = s.astype(np.float32)
    residual = (s - y.astype(np.float64)) + err
    absy = np.abs(y).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        nxt = np.nextafter(absy, np.float32(np.inf))
    ulp = (nxt - absy).astype(np.float64)
    half = 0.5 * ulp
    lsb = (y.view(np.uint32) & np.uint32(1)) != 0
    up = (residual > half) | ((residual == half) & lsb)
    dn = (residual < -half) | ((residual == -half) & lsb)
    finite = np.isfinite(y)
    yup = np.nextafter(y, np.float32(np.inf))
    ydn = np.nextafter(y, np.float32(-np.inf))
    out = np.where(finite & up, yup, np.where(finite & dn, ydn, y))
    bad = ~np.isfinite(s) | ~np.isfinite(p)
    if np.any(bad):
        out = np.where(bad, s.astype(np.float32), out)
    return out.astype(np.float32)


def mul_rn_f32(a, b):
    """Round-to-nearest fp32 multiply.  `b` is bf16-valued, so the fp64 product is exact."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        return (a.astype(np.float64) * b.astype(np.float64)).astype(np.float32)


def relu_triton_isa_canonical(dots):
    """Design-aligned `vmax2` relu: max(x,x) then max(0,x).  NaN becomes +0, `-0` is preserved
    (DESIGN.md:93-95,386).  This is the canonical model; the GPU binary remains authoritative."""
    dots = np.asarray(dots, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        out = np.where(np.isnan(dots), np.float32(0.0), np.maximum(dots, np.float32(0.0)))
        neg_zero = (dots == np.float32(0.0)) & np.signbit(dots)
        out = np.where(neg_zero, np.float32(-0.0), out).astype(np.float32)
    return out


def _side_mask_columns(side_mask, n):
    """Per-key-position hi-fma choice for `side_mask` bits 0..7: element e holds key positions
    (t mod 16) in {2e, 2e+1}; returns None when the mask is 0 (all lo-fma)."""
    m = 0 if side_mask is None else int(side_mask)
    if m < 0 or m > 0xFF:
        raise ValueError(f"side_mask must be 0..0xff, got {m}")
    if m == 0:
        return None
    e = (np.arange(int(n), dtype=np.int64) % 16) // 2
    return ((m >> e) & 1).astype(bool)


def head_sum_triton_isa(dots, weights, canonical_nan=False, side_mask=0):
    """Deployed gfx1151 head epilogue for dots [32, N] fp32 and bf16-valued weights [32].

    ISA order (lead-verified): for h=0..15, tmp=round_f32(relu(s_{h+16}) * w_{h+16}),
    p_h = fma32(relu(s_h), w_h, tmp); then DPP XOR butterfly masks 8, 4, 2, 1 adding
    p_h + p_{h^mask} in fp32.  `side_mask` (bits 0..7; bit e set = accumulator element e
    uses hi-fma) optionally swaps the fused product per element: lo-fma is
    `fma32(relu(s_lo), w_lo, mul_rn_f32(relu(s_hi), w_hi))` and hi-fma is
    `fma32(relu(s_hi), w_hi, mul_rn_f32(relu(s_lo), w_lo))`; element e holds key positions
    (t mod 16) in {2e, 2e+1}.  Default 0 is all lo-fma.

    NaN model (N2): `canonical_nan=False` keeps the legacy NumPy `np.maximum` relu which
    propagates NaN as a class (documented difference from the design's vmax2, kept for
    existing class-only CPU tests).  `canonical_nan=True` uses the design-aligned
    `relu_triton_isa_canonical` (NaN -> +0, -0 preserved).  GPU raw-bit comparisons settle
    actual NaN payload/max behavior.
    """
    dots = np.asarray(dots, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    hi_cols = _side_mask_columns(side_mask, dots.shape[1])
    if canonical_nan:
        r = relu_triton_isa_canonical(dots)
    else:
        r = np.maximum(dots, np.float32(0.0)).astype(np.float32)
    if hi_cols is None:
        tmp = mul_rn_f32(r[16:32], w[16:32, None])
        p = fma32(r[0:16], w[0:16, None], tmp)
    else:
        p_lo = fma32(r[0:16], w[0:16, None], mul_rn_f32(r[16:32], w[16:32, None]))
        p_hi = fma32(r[16:32], w[16:32, None], mul_rn_f32(r[0:16], w[0:16, None]))
        p = np.where(hi_cols[None, :], p_hi, p_lo).astype(np.float32)
    h = np.arange(16)
    for mask in (8, 4, 2, 1):
        partner = h ^ mask
        p = (p.astype(np.float64) + p[partner].astype(np.float64)).astype(np.float32)
    return p[0]


def head_sum_hip_prompt(dots, weights):
    """Prompt `aux_index.hip` sequential head order (for the cx1 1-ULP witness only)."""
    dots = np.asarray(dots, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    r = np.maximum(dots, np.float32(0.0)).astype(np.float32)
    n = dots.shape[1]
    out = []
    for parity in (0, 1):
        acc = np.zeros(n, dtype=np.float32)
        for half in (0, 16):
            for i in range(8):
                h = half + 2 * i + parity
                term = mul_rn_f32(r[h], w[h])
                acc = (acc.astype(np.float64) + term.astype(np.float64)).astype(np.float32)
        out.append(acc)
    return (out[0].astype(np.float64) + out[1].astype(np.float64)).astype(np.float32)


def wmma_slice_chain(qf, kf, model="exact"):
    """8 chained WMMA slices over dims 0..15,...,112..127, one chain per head.

    qf [IH, ID] fp32 (bf16 values), kf [N, ID] fp32 (bf16 values) -> dots [IH, N] fp32.
    Models are *assumptions* for the hardware internal 16-product WMMA reduction:
      exact: products exact in fp32, 16-product slice sum + accumulator rounded once (fp64
             container, rounded to fp32 after each slice);
      seq:   sequential fp32 accumulation of products;
      tree:  pairwise fp32 reduction tree of products, then fp32 add to accumulator.
    """
    qf = np.asarray(qf, np.float32)
    kf = np.asarray(kf, np.float32)
    n = kf.shape[0]
    acc = np.zeros((IH, n), dtype=np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        for sl in range(ID // 16):
            qs = qf[:, sl * 16:(sl + 1) * 16]
            ks = kf[:, sl * 16:(sl + 1) * 16]
            if model == "exact":
                s = qs.astype(np.float64) @ ks.astype(np.float64).T
                acc = (acc.astype(np.float64) + s).astype(np.float32)
            elif model == "seq":
                a = acc.copy()
                for kk in range(16):
                    prod = qs[:, kk][:, None].astype(np.float64) * ks[:, kk][None, :].astype(np.float64)
                    a = (a.astype(np.float64) + prod).astype(np.float32)
                acc = a
            elif model == "tree":
                prods = [(qs[:, kk][:, None] * ks[:, kk][None, :]).astype(np.float32) for kk in range(16)]
                while len(prods) > 1:
                    prods = [(prods[i].astype(np.float64) + prods[i + 1]).astype(np.float32)
                             for i in range(0, len(prods), 2)]
                acc = (acc.astype(np.float64) + prods[0].astype(np.float64)).astype(np.float32)
            else:
                raise ValueError(model)
    return acc


def scores_fp64(q_bits, w_bits, kf):
    """FP64 reference score of one row: q_bits bf16 [IH,ID], w_bits bf16 [IH], kf [N,ID] bf16-valued fp32."""
    q = bf16_bits_to_f32(q_bits).astype(np.float64)
    w = bf16_bits_to_f32(w_bits).astype(np.float64)
    d = q @ np.asarray(kf, dtype=np.float64).T
    terms = np.maximum(d, 0.0) * w[:, None]
    return terms.sum(0)


def scores_triton(q_bits, w_bits, kf, wmma_model="exact", canonical_nan=False, side_mask=0):
    """Reconstructed Triton fp32 score of one row (ISA DAG: one 8-step chain + FMA/DPP epilogue)."""
    q = bf16_bits_to_f32(q_bits).astype(np.float32)
    w = bf16_bits_to_f32(w_bits).astype(np.float32)
    dots = wmma_slice_chain(q, kf, wmma_model)
    return head_sum_triton_isa(dots, w, canonical_nan=canonical_nan, side_mask=side_mask)


# ---- key encoding / masking semantics ----------------------------------------------------------------------------

def score_key(score, t):
    """topk_indices' int64 key: fp32 score bits (-0 as +0) in signed total order above,
    0xFFFFFFFF - t below.  score may be fp32 or broadcastable fp64->fp32; t int64."""
    s = np.asarray(score, dtype=np.float32)
    tt = np.asarray(t, dtype=np.int64)
    bits = s.view(np.uint32).astype(np.uint64)
    bits = np.where(s == 0.0, np.uint64(0), bits)                      # both zeros -> +0
    ordered = np.where((bits & np.uint64(0x80000000)) != 0,
                       bits ^ np.uint64(0x7FFFFFFF), bits)
    low = (np.uint64(0xFFFFFFFF) - (tt.astype(np.uint64) & np.uint64(0xFFFFFFFF))) & np.uint64(0xFFFFFFFF)
    key = ((ordered & np.uint64(0xFFFFFFFF)) << np.uint64(32)) | low
    return key.astype(np.uint64).view(np.int64)


def scores_of_keys(keys):
    """Inverse of score_key: (fp32 score as float64, t int64), as t_index.scores_of_keys."""
    k = np.asarray(keys, dtype=np.int64).astype(np.uint64)
    ordered = (k >> np.uint64(32)).astype(np.uint32)
    signed = ordered.view(np.int32)
    bits = np.where(signed < 0, signed ^ np.int32(0x7FFFFFFF), signed).astype(np.int32)
    idx = (np.uint64(0xFFFFFFFF) - (k & np.uint64(0xFFFFFFFF))).astype(np.int64)
    return bits.view(np.float32).astype(np.float64), idx


def _mask_scores(raw_scores, vis, n, cand=None, cb=CB, cand_stride=None):
    """Apply `t<vis` then HAS_CAND masking to raw model scores [R,n] (NaN preserved)."""
    sc = np.asarray(raw_scores, dtype=np.float32)[:, :n].copy()
    t = np.arange(n, dtype=np.int64)
    sc = np.where(t[None, :] < vis[:, None], sc, NEG_INF).astype(np.float32)
    if cand is not None:
        cand = np.asarray(cand, dtype=np.uint8)
        if cand.ndim == 1:
            cand = cand[None, :]
        keep = cand[:, t // cb] != 0
        sc = np.where(keep, sc, NEG_INF).astype(np.float32)
    return sc


def ref_index_score(raw_scores, vis, n, keys=False, tmax=False, cand=None, cb=CB,
                    dead_pad=False, skip_dead=True, cand_stride=None):
    """Exact Triton `_index_score` semantics given raw fp32 scores [R, n].

    Returns a dict with:
      out       int64 keys [R,n] (keys=True) or fp32 scores [R,n] (keys=False); at positions
                with out_mask False the value is unspecified (caller compares sentinel there).
      out_mask  bool [R,n] positions Triton writes.  For DEAD_PAD keys, dead 64-key tiles
                (b*64 >= vis) have out_mask False; all other t<n are written.
      tmax      int64 [R, nt] or None; tmax_mask bool [R, nt] (all tiles written when tmax
                is active; DEAD_PAD writes PAD for dead tiles).
      nt        cdiv(n, 64).
    """
    raw = np.asarray(raw_scores, dtype=np.float32)
    vis = np.asarray(vis, dtype=np.int64)
    rows = raw.shape[0]
    n = int(n)
    nt = cdiv(n, BN)
    t = np.arange(n, dtype=np.int64)
    sc = _mask_scores(raw, vis, n, cand=cand, cb=cb)
    live_tile = (np.arange(nt, dtype=np.int64)[None, :] * BN) < vis[:, None]   # b*BN < vis[r]
    if skip_dead:
        # SKIP_DEAD only avoids dots for a wholly dead tile; the written values are already
        # the -inf branch produced by the t<vis mask above, so semantics are identical.
        pass
    res = {"nt": nt, "live_tile": live_tile}
    if not keys:
        res["out"] = sc
        res["out_mask"] = np.ones((rows, n), dtype=bool)
        res["tmax"] = None
        res["tmax_mask"] = None
        return res

    key = score_key(sc, t[None, :])
    if dead_pad:
        tile_of_t = t // BN
        out_mask = live_tile[:, tile_of_t]
        out = key.copy()
    else:
        out_mask = np.ones((rows, n), dtype=bool)
        out = key.copy()
    write_tmax = bool(tmax or dead_pad)
    tm = None
    tm_mask = None
    if write_tmax:
        tm = np.empty((rows, nt), dtype=np.int64)
        tm_mask = np.ones((rows, nt), dtype=bool)
        for b in range(nt):
            lo = b * BN
            hi = min(n, (b + 1) * BN)
            seg = key[:, lo:hi]
            # Triton computes max(tl.where(ok, key, PAD)) over the full 64 lane tile; our
            # slice contains exactly t<n, and missing lanes are PAD (the int64 minimum),
            # so max over seg is identical.
            if dead_pad:
                tm[:, b] = np.where(live_tile[:, b], seg.max(axis=1), PAD)
            else:
                tm[:, b] = seg.max(axis=1)
    res.update(out=out, out_mask=out_mask, key=key, tmax=tm, tmax_mask=tm_mask)
    return res


def ref_index_score_cand(raw_scores, vis, n, nout, cblk, cb=CB, cbs=None):
    """Exact Triton `_index_score_cand` semantics given raw fp32 scores [R, n].

    cblk [R, cbs] int32 (-1 = none).  Returns dict:
      out       int64 [R, nout] (every j < nout is written; invalid slots hold PAD)
      out_mask  True [R, nout]
      valid     bool [R, nout] ok = j<nout & blk>=0 & t<n
      t         int64 [R, nout] local key position blk*cb + j%cb (undefined for invalid)
      j         int64 [nout]
      key       int64 [R,nout] key before PAD replacement (valid slots: key(-inf,t) if t>=vis)
    """
    raw = np.asarray(raw_scores, dtype=np.float32)
    vis = np.asarray(vis, dtype=np.int64)
    cblk = np.asarray(cblk, dtype=np.int32)
    if cblk.ndim == 1:
        cblk = cblk[None, :]
    rows = raw.shape[0]
    cbs = int(cblk.shape[1] if cbs is None else cbs)
    n = int(n)
    nout = int(nout)
    if cblk.shape[1] < cdiv(nout, cb):
        raise ValueError("cblk row must cover nout/cb blocks")
    j = np.arange(nout, dtype=np.int64)
    blk = cblk[:, (j // cb)].astype(np.int64)
    t = blk * cb + (j % cb)[None, :]
    ok = (blk >= 0) & (t < n) & np.ones((rows, nout), dtype=bool)
    safe_t = np.where(ok, np.clip(t, 0, n - 1), 0)
    sc_raw = np.take_along_axis(raw[:, :n], safe_t, axis=1)
    sc = np.where((t < vis[:, None]) & ok, sc_raw, NEG_INF).astype(np.float32)
    key = score_key(sc, np.where(ok, t, 0))
    out = np.where(ok, key, PAD).astype(np.int64)
    return {"out": out, "out_mask": np.ones((rows, nout), dtype=bool),
            "valid": ok, "t": t, "j": j, "key": key}


def ref_score_keys(scores, n, tmax=False):
    """Exact Triton `_score_keys` semantics: fp32 scores [R,n] -> int64 keys [R,n] + tile maxima."""
    s = np.asarray(scores, dtype=np.float32)
    n = int(n)
    rows = s.shape[0]
    t = np.arange(n, dtype=np.int64)
    key = score_key(s[:, :n], t[None, :])
    res = {"out": key, "out_mask": np.ones((rows, n), dtype=bool), "nt": cdiv(n, BN)}
    if tmax:
        nt = res["nt"]
        tm = np.empty((rows, nt), dtype=np.int64)
        for b in range(nt):
            lo = b * BN
            hi = min(n, (b + 1) * BN)
            tm[:, b] = key[:, lo:hi].max(axis=1)
        res["tmax"] = tm
        res["tmax_mask"] = np.ones((rows, nt), dtype=bool)
    else:
        res["tmax"] = None
        res["tmax_mask"] = None
    return res


# ---- selection / candidate builders ------------------------------------------------------------------------------

def select_topk_from_keys(keys_row, vis, k=TOPK):
    """`_topk_sel` / `_topk_finish`: k largest int64 keys -> indices sorted ascending,
    -1 where idx >= vis.  Works on a single row's keys (any length >= k; PAD repeats
    map to idx=0xFFFFFFFF -> -1)."""
    flat = np.asarray(keys_row, dtype=np.int64).reshape(-1)
    if flat.size < k:
        top = np.concatenate([np.full(k - flat.size, PAD, dtype=np.int64), np.sort(flat)])
    else:
        top = np.sort(flat)[-k:]
    low = (top.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint64)
    idx = (np.uint64(0xFFFFFFFF) - low).astype(np.uint64).astype(np.int64)
    idx = np.sort(idx)
    return np.where(idx < vis, idx, np.int64(-1))


def ref_topk(keys, vis, k=TOPK):
    """Per-row Triton top-k output [R,k] int64."""
    keys = np.asarray(keys, dtype=np.int64)
    vis = np.asarray(vis, dtype=np.int64)
    if keys.ndim == 1:
        keys = keys[None, :]
    return np.stack([select_topk_from_keys(keys[r], vis[r], k) for r in range(keys.shape[0])])


def ref_topk_from_scores(scores, vis, k=TOPK):
    """Top-k over raw/score buffer with production `t<vis` masking (for diagnostics)."""
    s = np.asarray(scores, dtype=np.float32)
    vis = np.asarray(vis, dtype=np.int64)
    rows, n = s.shape
    t = np.arange(n, dtype=np.int64)
    sc = np.where(t[None, :] < vis[:, None], s, NEG_INF)
    keys = score_key(sc, t[None, :])
    return ref_topk(keys, vis, k)


def _last_block(vis, cb):
    """floor((vis-1)/cb) with Python/aux floor semantics for vis=0 (-1)."""
    return (np.asarray(vis, dtype=np.int64) - 1) // cb


def ref_block_max(scores, vis, cb=CB):
    """aux.block_max (aux.hip:278-297): block maxima of scores [R,width], last block padded
    with -inf, a NaN wins, newest block floor((vis-1)/cb) pinned to +inf."""
    s = np.asarray(scores, dtype=np.float32)
    vis = np.asarray(vis, dtype=np.int64)
    rows, width = s.shape
    nb = cdiv(width, cb)
    pad = nb * cb
    sp = np.full((rows, pad), NEG_INF, dtype=np.float32)
    sp[:, :width] = s
    blocks = sp.reshape(rows, nb, cb)
    has_nan = np.isnan(blocks).any(axis=2)
    safe = np.where(np.isnan(blocks), NEG_INF, blocks)
    m = safe.max(axis=2)                                          # -inf stays -inf
    nan_bits = np.full((rows, nb), np.uint32(0x7FC00000), dtype=np.uint32).view(np.float32)
    out = np.where(has_nan, nan_bits, m).astype(np.float32)
    last = _last_block(vis, cb)
    pinned = np.arange(nb, dtype=np.int64)[None, :] == last[:, None]
    out = np.where(pinned, np.float32(np.inf), out).astype(np.float32)
    return out


def ref_cand_fast(scores, vis, nb, cb=CB):
    """aux.cand_fast (aux.hip:257-272): u8 block mask [R,nb] = (!nan && max > -inf) or newest."""
    s = np.asarray(scores, dtype=np.float32)
    vis = np.asarray(vis, dtype=np.int64)
    rows = s.shape[0]
    blocks = s[:, :nb * cb].reshape(rows, nb, cb)
    has_nan = np.isnan(blocks).any(axis=2)
    above = (blocks > NEG_INF).any(axis=2)                        # NaN/-inf comparisons false
    last = _last_block(vis, cb)
    pinned = np.arange(nb, dtype=np.int64)[None, :] == last[:, None]
    return (((~has_nan) & above) | pinned).astype(np.uint8)


def ref_candidate_blocks(scores, vis, cb=CB, k=CAND_BLOCKS, n=None):
    """Layer-20 candidate-block path: block_max + topk_indices(k over block maxima with
    every=1<<40) + pool_pick(cblk).  Returns (cblk [R,k] int32, bmax [R,nb] fp32).
    Ties at the k cutoff go to the lower block id (score_key low bits); pool_pick keeps a
    block only when its maximum is > -inf (NaN is excluded)."""
    s = np.asarray(scores, dtype=np.float32)
    vis = np.asarray(vis, dtype=np.int64)
    rows = s.shape[0]
    if n is not None:
        s = s[:, :n]
    bmax = ref_block_max(s, vis, cb)
    nb = bmax.shape[1]
    if k > nb:
        raise ValueError("candidate k exceeds number of blocks")
    bkeys = score_key(bmax, np.arange(nb, dtype=np.int64)[None, :])
    picks = np.stack([select_topk_from_keys(bkeys[r], EVERY_VIS, k) for r in range(rows)])
    # select_topk_from_keys sorts recovered indices ascending; all indices < every -> kept.
    cblk = np.empty((rows, k), dtype=np.int32)
    for r in range(rows):
        cblk[r] = np.where(bmax[r, picks[r]] > NEG_INF, picks[r], np.int64(-1))
    return cblk, bmax


def candidate_block_diff(cblk_a, cblk_b):
    """Count differing valid block ids at the top-2048 cutoff (sets and row flip counts)."""
    a = np.asarray(cblk_a, dtype=np.int64)
    b = np.asarray(cblk_b, dtype=np.int64)
    rows = a.shape[0]
    sym = 0
    flips = 0
    for r in range(rows):
        sa = set(int(x) for x in a[r] if x >= 0)
        sb = set(int(x) for x in b[r] if x >= 0)
        d = len(sa ^ sb)
        sym += d
        flips += int(d > 0)
    return {"symdiff_total": sym, "rows_with_diff": flips}


def top512_diff(keys_a, keys_b, vis, k=TOPK):
    """Count top-k visible selection differences between two key buffers [R,n]."""
    ta = ref_topk(keys_a, vis, k)
    tb = ref_topk(keys_b, vis, k)
    rows = ta.shape[0]
    sym = 0
    flips = 0
    for r in range(rows):
        sa = set(int(x) for x in ta[r] if x >= 0)
        sb = set(int(x) for x in tb[r] if x >= 0)
        d = len(sa ^ sb)
        sym += d
        flips += int(d > 0)
    return {"symdiff_total": sym, "rows_with_diff": flips, "out_a": ta, "out_b": tb}
