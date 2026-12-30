#!/usr/bin/env python3
"""A whole prompt chunk of the engine's scheduler (card/fill_card.zig) against the same launches made here, one after the other.

  tf-dsv41-card-fill dump DIR --start N --rows N ..     (card/fill_main.zig)
  chunk.py KERNELS DIR [--arch 86|89]                    KERNELS: build.sh's output directory

Every layer runs through fill.py's Layer.part, whose steps `fill.py check` holds against the float64 reference: from the dump's state,
its own streams of the layer before, and the partials the dump's host made of x. Bit for bit: x of the 21 layers, the rows and
`pre` handed back, the rings, the raw rows, the pools. The rows handed back also against float64."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import fill
from fill import D, W, X

ap = argparse.ArgumentParser()
ap.add_argument("kernels"); ap.add_argument("dump"); ap.add_argument("--arch", default="89")
o = ap.parse_args()
P = Path(o.dump)
c = json.loads((P / "case.json").read_text())
M, p0, cuts = c["rows"], c["start"], [int(b - a) for a, b in zip(c["cut"], c["cut"][1:]) if b > a]
get = lambda n, dt, shape: np.fromfile(P / n, dt).reshape(shape)
x = get("x", np.uint16, (21, 2048, D))[:, :M]
image = [np.fromfile(P / f"image{i}", np.uint8) for i in (0, 1)]
RINGS, RAWS = 144 * 1024, 64 * 2048
ring = lambda i, l: image[i][l * RINGS:][:RINGS]
raw = lambda i, k: image[i][20 * RINGS + k * RAWS:][:RAWS]
pool = lambda i, l, j: np.fromfile(P / f"pool{i}.{l}.{j}", np.uint8)
val = lambda b: (b.astype(np.uint32) << 16).view(np.float32)
bad = n = 0


def same(what, a, b):
    global bad, n
    a, b = np.ascontiguousarray(a).view(np.uint8).ravel(), np.ascontiguousarray(b).view(np.uint8).ravel()
    ok = a.size == b.size and a.size > 0 and np.array_equal(a, b)
    n += 1; bad += not ok
    if not ok: print(f"  FAIL {what}: {int((a != b).sum()) if a.size == b.size else 'sizes'} of {a.size} bytes differ", flush=True)


def near(what, got, want):
    global bad, n
    ok, words = fill.verdict(got, want)
    n += 1; bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {what}, {len(got)} rows against float64: {words}", flush=True)


fill.Layer.M = M
st, k = W.Store(), fill.Kernels(o.kernels, o.arch)
h = pre = post = comb = top = None
for l in range(21):
    s = fill.Layer(st, l, k, p0)
    s.loud, s.ref, s.floor, B = False, False, 0, s.B
    if l == 0: B["emb"].up(get("emb", np.uint8, -1))
    else:
        v = val(x[l - 1])
        B["G0"].up(np.float32(0.3) * v); B["G1"].up(np.roll(np.float32(0.2) * v, 1285, 1))
        for name, a in (("h", h), ("pre", pre), ("post0", post), ("comb0", comb)): B[name].up(a)
    if l == 20:                                                      # the posts and the attention mix alone; back: its posted streams and the pre it READ
        got, r0 = {}, 0
        for R in cuts:
            s.site("attn", r0, R, 2, s.p("h", r0 * 8 * D), "h1", [s.p("G0", r0 * 4 * D), s.p("G1", r0 * 4 * D)], s.p("post0", r0 * 16), s.p("comb0", r0 * 64), s.p("pre", r0 * 16), "pre_a", "xA", [])
            for q, b in (("h1", 8 * D), ("xA", 2 * D)): got.setdefault(q, []).append(s.dn(q, (R, b), np.uint8))
            r0 += R
        got = {q: np.concatenate(v) for q, v in got.items()}
        same("layer 20 x", got["xA"], x[20])
        f = c["back"]
        same("streams handed back", got["h1"][f:], np.fromfile(P / "back_h", np.uint8)[:(M - f) * 8 * D])
        same("pre handed back", np.ascontiguousarray(pre).view(np.uint8).reshape(M, 16)[f:], np.fromfile(P / "back_pre", np.uint8)[:(M - f) * 16])
        # the same two against float64, no kernel in between: pre from layer 19's own hc_ffn weights, the streams from the partials
        rows = lambda b, dt, w: np.ascontiguousarray(b).view(dt).reshape(M, *w)[f:]
        h19 = fill.bf(rows(h, np.uint16, (4, D)))
        want = X.coef(h19, *(st.plain(19, f"hc_ffn_{q}") for q in ("fn", "scale", "base")))
        near("pre handed back", np.fromfile(P / "back_pre", np.float32)[:(M - f) * 4].reshape(-1, 4), want[0])
        for name, b, w, e in (("post", post, (4,), want[1]), ("comb", comb, (4, 4), want[2])): near(f"layer 19 {name}", rows(b, np.float32, w), e)
        v = val(x[19][f:])
        near("streams handed back", np.fromfile(P / "back_h", np.uint16)[:(M - f) * 4 * D].reshape(-1, 4, D), X.post(h19, [np.float32(0.3) * v, np.roll(np.float32(0.2) * v, 1285, 1)], rows(post, np.float32, (4,)), rows(comb, np.float32, (4, 4))))
        fill.Buf.drop()
        break
    B["ring"].up(ring(0, l))
    if s.eng:
        for r in (0, 1): B[f"eg{r}"].up(get(f"eg{r}.{W.ENGRAM.index(l)}", np.uint8, -1))
    if s.ratio:
        src = W.kv_source(l)
        for q, j in (("comp", 0), ("comp_s", 1)) + ((("ikeys", 2), ("ikeys_s", 3)) if s.idx else ()):
            if s.kv:
                a = pool(0, src, j); full = np.full(B[q].size, 0xFF, np.uint8); full[:a.size] = a
            else: full = pool(1, src, j)
            B[q].up(full)
        if s.kv: [B[q].up(raw(0, 2 * W.KV_SRC.index(l) + i)) for i, q in enumerate(("raw_kv", "raw_gate"))]
        if not s.idx: B["top_in"].up(top)
    s.state0 = {a: B[a].down((B[a].size,), np.uint8) for a in s.state}
    got = s.chunk(cuts)
    same(f"layer {l} x", got["xF"], x[l])
    same(f"layer {l} ring", got["state ring"], ring(1, l))
    if s.kv:
        for q, j in (("comp", 0), ("comp_s", 1), ("ikeys", 2), ("ikeys_s", 3)): same(f"layer {l} pool {q}", got["state " + q], pool(1, l, j))
        for i, q in enumerate(("raw_kv", "raw_gate")): same(f"layer {l} {q}", got["state " + q], raw(1, 2 * W.KV_SRC.index(l) + i))
    if s.idx: top = got["top"]
    h, pre, post, comb = got["h2"], got["pre_f"], got["post"], got["comb"]
    if not fill.Buf.guards(): bad += 1; print(f"  FAIL layer {l}: guard bytes")
    fill.Buf.drop()
print(f"{M} rows at {p0} in parts of {cuts}, sm_{o.arch}: {n - bad} of {n} checks pass")
sys.exit(bad != 0)
