"""What does another way of reading prompts leave behind, layer by layer? Reads the OUT.state files that TF_DS_PREFILL_KL
writes for texts with "state": true (pkl_texts.py's pstate.json): after every chunk of 1 to 2,048 rows, the encoder's
window rings (layers 0 to 19, the last 144 rows), raw stores (2, 8, 14, the last 64 rows), and the pools' values and index
keys (2, 8, 14, and 20, which HIP makes of the streams the encoder hands over: there every row of the chunk is seen).

  state.py A B C1 C2 --texts texts.json [--logs RANK0.log RANK1.log ..] [--json OUT]    (A, B ..: the OUT names, or their .state)
  state.py --selftest [N]     a small model with errors planted in it: which are found; N clean runs for the false alarms

A row's error is |x - a| / |a|. It is judged against the error of the two nudged runs C1 and C2 at the same row, so a row that
is delicate by nature is no finding. How far C1 and C2 are from each other says what chance does. The rule, fixed beforehand:

  not finite      any value of B that is not finite where A's is.
  ranks           the two ranks' hashes of a state differ (--logs).
  rewritten       rows of the chunk before have changed since that chunk was read.
  other row       B's row has nothing to do with A's (error over 0.7, both controls under 0.35), more often than 2 and three
                  times what C1 or C2 has against the other.
  place           rows at one place (row of the chunk, from its end, of its part, ring slot, position), in 3 chunks or more, whose
                  median error, over the larger control's and the plane's median, is over 2x (more than the plane's own ratio)
                  and over 1.25 times the largest that C1 and C2 have against each other at any place seen as often.
  steady          rows at one place in 5 chunks or more whose error is over the control's again and again, if only by a little: the
                  mean log ratio (clipped at 1.5, less the plane's median if that is over 0) is over 6 standard errors, and over
                  1.25 times the largest that C1 and C2 have against each other.
  group           the same as place for 32 rows and more of a kind: over 1.5x and 1.5 times the control's largest.
  enters          the median error of a layer's ring is over 1.5 times the control's and over 1.3 times (and four times the control's
                  largest step) more above it than at the two layers before.
A row where B equals A counts as ratio 0 and is never a finding. Where C1 and C2 equal A or nearly (chunks too short for the
nudge), B is held against the plane's typical noise. Any of these: DIFFERENT, with the first layer it is seen at. LOOK: none
of them, but B's error is over 3 times the control's somewhere: larger, smoothly. Else SAME.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HEAD = np.dtype([("magic", "<u4"), ("text", "<u4"), ("start", "<u8"), ("n", "<u8"), ("pool_from", "<u8"), ("len", "<u8"), ("hash", "<u8")])
MAGIC = 0x5453444B
EQUAL = -20.0  # the log ratio of a row where b equals a
LAYERS, RING, RAW, HD, ID, CHUNK = 20, 144, 64, 512, 128, 2048
POOLS = {2: 2, 8: 2, 14: 2, 20: 1}
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
_b = np.arange(256)
E4M3 = (np.where(_b >> 3 & 15, (1 + (_b & 7) / 8) * 2.0 ** ((_b >> 3 & 15) - 7), (_b & 7) / 8 * 2.0 ** -6) * np.where(_b >> 7, -1, 1)).astype(np.float32)


class Broken(Exception):
    pass


def bf16(x):
    return (np.asarray(x, "<u2").astype("<u4") << 16).view("<f4")


def unpack(codes, scales, block, e4m3):
    """An FP4 plane's rows as they are used (tools/dsv41-hip/tri/refs.py fp4_unpack)."""
    v = E2M1[np.concatenate([codes & 15, codes >> 4], 1)]
    with np.errstate(over="ignore"):
        s = E4M3[scales] if e4m3 else np.ldexp(np.float32(1), scales.astype(int) - 127)
    return (v.reshape(len(v), -1, block) * s[..., None]).reshape(v.shape)


def cuts(n):
    """card/fill_slab.zig describe: where a chunk's parts start."""
    parts, steps, at, out = 3 if n >= 1536 else 2, -(-n // 128), 0, []
    for p in range(parts):
        out.append(at * 128)
        at += -(-(steps - at) // (parts - p))
    return out


class State:
    """An OUT.state file: its chunks, and a chunk's planes as {(kind, layer): (positions, values, the stored bytes)}."""

    def __init__(self, path):
        self.path = path if path.endswith(".state") else path + ".state"
        self.b = np.memmap(self.path, np.uint8, "r")
        self.heads, self.at, at = [], [], 0
        while at < len(self.b):
            h = np.frombuffer(self.b[at:at + HEAD.itemsize].tobytes(), HEAD)[0] if at + HEAD.itemsize <= len(self.b) else None
            if h is None or h["magic"] != MAGIC or at + HEAD.itemsize + int(h["len"]) > len(self.b):
                raise Broken(f"{self.path}: cut short or damaged at byte {at}")
            self.heads.append(tuple(int(h[k]) for k in ("text", "start", "n", "pool_from")))
            self.at.append(at + HEAD.itemsize)
            at += HEAD.itemsize + int(h["len"])

    def planes(self, i):
        _, start, n, low = self.heads[i]
        end, at, out = start + n, self.at[i], {}

        def take(rows, width):
            nonlocal at
            at += rows * width
            return np.asarray(self.b[at - rows * width:at]).reshape(rows, width)

        def last(size):  # the newest position each slot can hold
            s = np.arange(size)
            return end - 1 - (end - 1 - s) % size

        for l in range(LAYERS):
            r = take(RING, HD * 2)
            out["ring", l] = last(RING), bf16(r.view("<u2")), r
        for l in (2, 8, 14):
            for kind in ("raw kv", "raw score"):
                r = take(RAW, HD * 4)
                out[kind, l] = last(RAW), r.view("<f4"), r
        for l, ratio in POOLS.items():
            rows = end // ratio - low // ratio
            at_ = (low // ratio + np.arange(rows)) * ratio
            c, s = take(rows, HD // 2), take(rows, HD // 16)
            out["pool", l] = at_, unpack(c, s, 16, True), np.hstack([c, s])
            c, s = take(rows, ID // 2), take(rows, ID // 32)
            out["index", l] = at_, unpack(c, s, 32, False), np.hstack([c, s])
        return out


def compare(paths, texts, logs=()):
    names = ["b", "c1", "c2"]
    runs = [State(p) for p in paths]
    a = runs[0]
    for r in runs[1:]:
        if r.heads != a.heads:
            raise Broken(f"{r.path}: other chunks than {a.path}")
    asked = [t["name"] for t in texts]
    found, table, rows = [], {}, {}
    say = lambda what, plane, text: found.append((plane[1] if plane else -1, what, f"{plane[0]} {plane[1]}" if plane else "", text))
    before = [{} for _ in runs]
    equal = True
    for i, (text, start, n, low) in enumerate(a.heads):
        got = [r.planes(i) for r in runs]
        for plane, (pos, va, raw_a) in got[0].items():
            old = pos < start
            for r, g, last, who in zip(runs, got, before, ["a"] + names):
                v = g[plane][2]
                if plane[0] in ("pool", "index"):
                    p = last.get(plane)
                    if p is not None and p[0] == text and old.any():
                        both = np.intersect1d(pos[old], p[1])
                        x, y = v[np.isin(pos, both)], p[2][np.isin(p[1], both)]
                        if (x != y).any():
                            if who != "b":
                                raise Broken(f"{r.path}: {plane} rows below {start} of {asked[text]} changed: no clean control")
                            say("rewritten", plane, f"{int((x != y).any(1).sum())} rows of the chunk before, {asked[text]} at {start}")
                    last[plane] = text, pos, v
            new = ~old if plane[0] in ("pool", "index") else np.ones(len(pos), bool)
            if not new.any() or pos[new].min() < 0:
                new &= pos >= 0
            va = va[new].astype(np.float64)
            norm = np.sqrt((va ** 2).sum(1))
            e = []
            for g, who in zip(got[1:], names):
                x = g[plane][1][new].astype(np.float64)
                nan = ~np.isfinite(x).all(1)
                if nan.any():
                    if who != "b":
                        raise Broken(f"{who} is not finite in {plane}")
                    say("not finite", plane, f"{int(nan.sum())} rows, {asked[text]} from position {int(pos[new][nan][0])}")
                    x[nan] = 0
                e.append(np.sqrt(((x - va) ** 2).sum(1)) / np.maximum(norm, 1e-30))
            same = [(g[plane][2][new] == raw_a[new]).all(1).mean() for g in got[1:]]
            equal &= same[0] == 1
            rows.setdefault(plane, []).append((np.full(new.sum(), i), pos[new], np.array(e), np.array(same) * new.sum()))
    if not all(np.isfinite(v).all() for r in rows.values() for v in (np.concatenate([x[2] for x in r], 1),)):
        raise Broken("a plain run that is not finite")

    # what a row is: columns of places and of kinds
    heads = np.array([h[:3] for h in a.heads])
    part_first = {int(n): np.array(cuts(int(n))) for n in set(heads[:, 2]) if n >= 1024}
    resumed = np.array([k == 0 and s > 0 or k > 0 and heads[k - 1][0] != t for k, (t, s, n) in enumerate(heads)]) & (heads[:, 1] > 0)
    after_short = np.array([k > 0 and heads[k - 1][2] < 1024 for k in range(len(heads))])
    level, places, groups, steadies = {}, [], [], []
    for plane, r in rows.items():
        rec, pos = (np.concatenate([x[k] for x in r]) for k in (0, 1))
        e = np.concatenate([x[2] for x in r], 1)
        ctrl = np.sqrt((e[1] ** 2 + e[2] ** 2) / 2)
        if np.median(ctrl) == 0 and ctrl.max() == 0:
            raise Broken(f"the nudged runs equal a in {plane}: did the nudge act?")
        # a row where b equals a is no finding, ever; one that the nudge left alone is judged against the plane's typical noise
        usual = max(np.median(ctrl[ctrl > 0]), 1e-9)
        floor = 0.02 * usual
        ratio = lambda x, y: np.where(x > 0, np.log(x + floor) - np.log(np.where(y > 0, y, usual) + floor), EQUAL)
        u, v = ratio(e[0], ctrl), np.where((e[1] > 0) & (e[2] > 0), ratio(e[1], e[2]), np.where(e[1] > 0, ratio(e[1], e[2]), np.where(e[2] > 0, -ratio(e[2], e[1]), 0)))
        # at a place, in a group: over the larger control and the plane's median, so a control's error near zero (by chance, or in a chunk too short for the nudge) makes no ratio
        pu, pv = np.log(np.maximum(e[0], 1e-12) / np.maximum(np.maximum(e[1], e[2]), usual)), np.log(np.maximum(e[1], 1e-12) / np.maximum(e[2], usual))
        pv2 = np.log(np.maximum(e[2], 1e-12) / np.maximum(e[1], usual))
        level[plane] = float(np.median(u)), float(np.median(v))
        low_ = 0.3 * usual  # (errors under this are all the same)
        steady = []
        for x, y in ((e[0], ctrl), (e[1], e[2]), (e[2], e[1])):
            d = np.log(np.maximum(x, low_) / np.maximum(y, low_))[(heads[rec, 2] >= 1024) & (pos >= heads[rec, 1])]
            d = np.clip(d - max(0, np.median(d)), -1.5, 1.5)
            steady.append(d / max(d.std(), 1e-9))
        share = np.sum([x[3] for x in r], 0) / len(rec)
        table[f"{plane[0]} {plane[1]}"] = dict(rows=len(rec), rms=[float(np.sqrt((x ** 2).mean())) for x in e], median=[float(np.median(x)) for x in e], largest=[float(x.max()) for x in e], equal=[float(x) for x in share], ratio=float(np.exp(level[plane][0])))
        # other row
        odd = lambda x, y: (x > 0.7) & (y < 0.35)
        w = odd(e[0], np.maximum(e[1], e[2]))
        chance = max(odd(e[1], e[2]).sum(), odd(e[2], e[1]).sum())
        if w.sum() > max(2, 3 * chance):
            k = np.flatnonzero(w)
            where = ", ".join(f"{asked[heads[rec[j]][0]]} row {pos[j] - heads[rec[j]][1]} of the chunk at {heads[rec[j]][1]}" for j in k[:3])
            say("other row", plane, f"{w.sum()} rows (chance: {chance}): {where}")
        # places and kinds
        start, n = heads[rec, 1], heads[rec, 2]
        row, big = pos - start, (heads[rec, 2] >= 1024) & (pos >= start)
        part, inside = np.full(len(rec), -1), np.full(len(rec), -1)
        for size, first in part_first.items():
            w = big & (n == size)
            part[w] = np.searchsorted(first, row[w], "right") - 1
            inside[w] = row[w] - first[part[w]]
        on_big = np.arange(big.sum())
        for name, key, on in (("row of the chunk", row, big), ("row from the chunk's end", start + n - 1 - pos, big), ("row of its part", inside, big), ("ring slot", pos % RING, big), ("position", pos, big)):
            k = key[on]
            order = np.lexsort((k,))
            vals, first, count = np.unique(k[order], return_index=True, return_counts=True)
            recs = rec[on][order]
            for x, f, c in zip(vals, first, count):
                if c < 3 or (name == "ring slot" and plane[0] != "ring"):
                    continue
                s = order[f:f + c]
                if len(np.unique(recs[f:f + c])) < 3:
                    continue
                if c >= 5:
                    z = [float(d[on_big[s]].sum() / np.sqrt(c)) for d in steady]
                    steadies.append((plane, name, int(x), int(c), z[0], max(z[1:])))
                places.append((plane, name, int(x), int(c), float(np.median(pu[on][s]) - max(0, level[plane][0])), float(max(np.median(pv[on][s]), np.median(pv2[on][s])))))
        kinds = [(f"part {p + 1}", part == p) for p in range(3)] + [(f"chunk rows {q * 128}-{q * 128 + 127}", big & (row // 128 == q)) for q in range(16)]
        kinds += [("positions under 512", pos < 512), ("positions 512-1,023", (pos >= 512) & (pos < 1024)), ("positions 1,024-2,047", (pos >= 1024) & (pos < 2048)), ("positions past 2,047", pos >= 2048)]
        kinds += [(f"chunks of {s}", n == s) for s in np.unique(n)] + [("a resumed state's first chunk", resumed[rec]), ("chunks after a short one", after_short[rec]), ("short chunks", n < 1024)]
        kinds += [(f"chunk {k} ({asked[t]} at {s})", rec == k) for k, (t, s, _) in enumerate(heads)]
        for name, w in kinds:
            if 32 <= w.sum() < len(w):
                groups.append((plane, name, int(w.sum()), float(np.median(pu[w]) - max(0, level[plane][0])), float(max(np.median(pv[w]), np.median(pv2[w])))))
    size = lambda c: 0 if c < 5 else 1 if c < 9 else 2
    most = [max([p[5] for p in places if size(p[3]) == k] or [0]) for k in range(3)]
    by = {}
    for plane, name, x, c, s, _ in places:
        if s > max(np.log(2), 1.25 * most[size(c)]):
            by.setdefault(plane, []).append((s, name, x, c))
    for plane, hits in by.items():
        hits.sort(reverse=True)
        say("place", plane, "; ".join(f"{name} {x} ({np.exp(s):.1f}x in {c})" for s, name, x, c in hits[:4]) + (f"; {len(hits) - 4} more" if len(hits) > 4 else ""))
    most_z = max(p[5] for p in steadies)
    by = {}
    for plane, name, x, c, z, _ in steadies:
        if z > max(6, 1.25 * most_z):
            by.setdefault(plane, []).append((z, name, x, c))
    for plane, hits in by.items():
        hits.sort(reverse=True)
        say("steady", plane, "; ".join(f"{name} {x} ({z:.1f} in {c})" for z, name, x, c in hits[:4]) + (f"; {len(hits) - 4} more" if len(hits) > 4 else ""))
    most_g = max(g[4] for g in groups)
    by = {}
    for plane, name, c, s, _ in groups:
        if s > max(np.log(1.5), 1.5 * most_g):
            by.setdefault(plane, []).append((s, name, c))
    for plane, hits in by.items():
        hits.sort(reverse=True)
        say("group", plane, "; ".join(f"{name} ({np.exp(s):.1f}x, {c} rows)" for s, name, c in hits[:4]))
    ring = np.array([level["ring", l] for l in range(LAYERS)])
    step = 4 * np.abs(np.diff(ring[:, 1])).max()
    for l in range(1, LAYERS):
        up = ring[l, 0] - ring[max(0, l - 2):l, 0].max()
        if ring[l, 0] > np.log(1.5) and up > max(np.log(1.3), step):
            say("enters", ("ring", l), f"the median error is {np.exp(ring[l, 0]):.2f} times the control's, {np.exp(ring[l - 1, 0]):.2f} times at the layer before")
    hashes = [re.findall(r"read state: pass (\d+), rows (\d+) to (\d+): ([0-9a-f]{16})", open(p, errors="replace").read()) for p in logs]
    for p, q, x, y in zip(logs[::2], logs[1::2], hashes[::2], hashes[1::2]):
        if not x or len(x) != len(y):
            raise Broken(f"{p}, {q}: {len(x)} and {len(y)} states")
        other = [k for k, (r, s) in enumerate(zip(x, y)) if r != s]
        if other:
            say("ranks", None, f"{len(other)} of {len(x)} states differ, first pass {x[other[0]][0]} rows {x[other[0]][1]} to {x[other[0]][2]} ({os.path.basename(os.path.dirname(p))})")
    found.sort(key=lambda f: f[0])
    high = max(level, key=lambda k: level[k][0])
    word = "DIFFERENT" if found else "LOOK" if level[high][0] > np.log(3) else "SAME"
    return word, found, table, dict(equal=bool(equal), highest=(f"{high[0]} {high[1]}", float(np.exp(level[high][0]))), chance_place=[float(np.exp(m)) for m in most], chance_group=float(np.exp(most_g)), chance_steady=most_z, highest_steady=max(p[4] for p in steadies), chunks=len(heads))


def report(paths, texts, logs=()):
    word, found, table, more = compare(paths, texts, logs)
    print(f"{more['chunks']} chunks. Error |x - a| / |a| a row: b, and the nudged runs c1 and c2. b / c: the median row's ratio\n")
    print(f"{'':<14}{'rows':>7}{'rms b':>10}{'c1':>10}{'c2':>10}{'median b':>10}{'c1':>10}{'c2':>10}{'b / c':>7}{'largest b':>11}{'c1':>9}{'c2':>9}{'rows equal b':>14}{'c1':>7}")
    for k, t in table.items():
        print(f"{k:<14}{t['rows']:>7}" + "".join(f"{x:>10.2e}" for x in t["rms"] + t["median"]) + f"{t['ratio']:>7.2f}{t['largest'][0]:>11.2e}" + "".join(f"{x:>9.1e}" for x in t["largest"][1:]) + f"{100 * t['equal'][0]:>12.1f} %{100 * t['equal'][1]:>5.0f} %")
    print("\nwhat chance does between c1 and c2: at one place " + ", ".join(f"{x:.2f}x" for x in more["chance_place"]) + f" (seen 3-4, 5-8, more times), in a group {more['chance_group']:.2f}x; steady {more['chance_steady']:.1f} (b's highest: {more['highest_steady']:.1f})")
    if more["equal"]:
        print("b EQUALS a in every byte: read alike, or the way under test never acted (see its log)")
    for _, what, plane, text in found:
        print(f"  {what:<12}{plane:<14}{text}")
    print(f"\nSTATE: {word}" + (f": first seen at {'layer ' + str(found[0][0]) if found[0][0] >= 0 else 'no layer'}" if found else f": b's error is at most {more['highest'][1]:.2f} times the control's (median row, {more['highest'][0]}), and no layer, place or kind of row stands out"))
    return word, dict(answer=word, found=[list(f) for f in found], planes=table) | more


# ---- a small model ----

def to_bf16(x):
    return (np.asarray(x, "<f4").view("<u4") + 0x8000 >> 16).astype("<u2")


def pack(x, block, e4m3):
    b = x.reshape(len(x), -1, block)
    s = np.maximum(np.abs(b).max(2) / 6, 2.0 ** -9)
    if e4m3:
        by = np.searchsorted((E4M3[1:120] + E4M3[:119]) / 2, s).astype(np.uint8)
        s = E4M3[by]
    else:
        by = (np.ceil(np.log2(np.nan_to_num(s, nan=1))) + 127).astype(np.uint8)
        s = np.ldexp(1.0, by.astype(int) - 127)
    c = np.searchsorted([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], np.abs(b) / s[..., None]).astype(np.uint8)
    c = np.where((b < 0) & (c > 0), c | 8, c).reshape(x.shape).astype(np.uint8)
    h = x.shape[1] // 2
    return c[:, :h] | c[:, h:] << 4, by


class Toy:
    """Streams of 256 values through 20 layers: a window of rows before, a picked far row, one of 8 experts by a close choice."""

    def __init__(self, texts, seed=1):
        r = np.random.default_rng(seed)
        D = 256
        g = lambda *s: r.normal(size=s).astype(np.float32) / np.sqrt(s[-2])
        self.w = [dict(own=g(D, D), near=g(D, D), far=g(D, D), route=g(D, 8), expert=g(8, D), out=g(D, HD), score=g(D, HD), key=g(D, ID)) for _ in range(LAYERS + 1)]
        self.texts, self.r = texts, r
        self.words = r.normal(size=(5000, D)).astype(np.float32)
        self.chunks = []
        for t, x in enumerate(texts):
            at, end = x["from"], len(x["prompt"])
            while at < end:
                n = min(CHUNK, end - at)
                self.chunks.append((t, at, n))
                at += n

    def write(self, path, nudge=None, noise=None, fault=None):
        """nudge: a seed; noise: (seed, size) rounding of another kind in every layer; fault(l, chunk rows' streams h, start, n) before layer l."""
        with open(path, "wb") as f:
            for t, text in enumerate(self.texts):
                ids = np.array(text["prompt"])
                N = len(ids)
                h = self.words[ids % 5000].copy()
                r = np.random.default_rng([nudge if nudge is not None else 77, t])
                q = np.random.default_rng([noise[0] if noise else 78, t])
                pick = np.random.default_rng(t).integers(0, np.maximum(np.arange(N), 1))
                rings, pools = [], {}
                for l, w in enumerate(self.w):
                    if nudge is not None and l % 4 == 0 and l < LAYERS:
                        move = 5.7e-3 * (r.random(h.shape) < 0.25) * r.choice([-1, 1], h.shape)
                        for tt, s, n in self.chunks:
                            if tt == t and n < 1024:
                                move[s:s + n] = 0  # (prefill_kl.zig least_rows: short chunks are not nudged)
                        h *= 1 + move
                    if fault and l < LAYERS:
                        for tt, s, n in self.chunks:
                            if tt == t and (n < 1024) == getattr(fault, "short", False):
                                fault(l, h[s:s + n], s, n)
                    x = (h / np.sqrt((h ** 2).mean(1, keepdims=True))).astype(np.float32)
                    kv = x @ w["out"]
                    rings.append(kv)
                    if l in POOLS:
                        sc, m = x @ w["score"], N // POOLS[l]
                        g = lambda y: y[:m] if POOLS[l] == 1 else (y[:2 * m:2] + y[1:2 * m:2]) / 2
                        pools[l] = kv, sc, pack(g(kv), 16, True), pack(g(x @ w["key"]), 32, False)
                    near = np.cumsum(np.nan_to_num(x), 0)
                    near = (near - np.vstack([np.zeros((min(16, N), 256), np.float32), near[:-16]])) / 16
                    e = (x @ w["route"]).argmax(1)
                    y = np.tanh(x @ w["own"] + near @ w["near"] + 0.5 * x[pick] @ w["far"]) + 0.3 * w["expert"][e]
                    if noise and l < LAYERS:
                        y *= 1 + noise[1] * q.normal(size=y.shape)
                    h = h + (0.4 * y).astype(np.float32)
                for tt, s, n in self.chunks:
                    if tt != t:
                        continue
                    end, low, out = s + n, max(0, s - CHUNK), []
                    old = lambda v, size: v[end - 1 - (end - 1 - np.arange(size)) % size]
                    for l in range(LAYERS):
                        k = to_bf16(old(rings[l], RING))
                        if fault:
                            k = getattr(fault, "ring", lambda l, k, *a: k)(l, k, end)
                        out.append(k)
                    for l in (2, 8, 14):
                        out += [old(pools[l][0], RAW).astype("<f4"), old(pools[l][1], RAW).astype("<f4")]
                    for l, ratio in POOLS.items():
                        out += [p[low // ratio:end // ratio] for x in pools[l][2:] for p in x]
                    b = b"".join(x.tobytes() for x in out)
                    f.write(np.array([(MAGIC, t, s, n, low, len(b), 0)], HEAD).tobytes() + b)


def selftest(trials):
    import tempfile
    import pkl_texts
    r = np.random.default_rng(3)
    lengths = {}
    texts = []
    for p in pkl_texts.states():
        k = pkl_texts.kept(lengths[p["on"]]) if p.get("on") else 0
        lengths[p["name"]] = p["n"]
        ids = r.integers(5000, size=p["n"])
        if k:
            ids[:k] = next(t for t in texts if t["name"] == p["on"])["prompt"][:k]
        texts.append(dict(name=p["name"], prompt=ids, **{"from": k}))
    toy, bad = Toy(texts), 0

    def steps(layer, a, b, size):
        def f(l, h, s, n):
            if l == layer:
                w = h[a:b]
                w *= 1 + size * 5.7e-3 * np.random.default_rng(s + l).choice([-1, 1], w.shape)
        return f

    def swap(layer, a, b):
        def f(l, h, s, n):
            if l == layer and n > max(a, b):
                h[[a, b]] = h[[b, a]]
        return f

    class Stale:
        def __call__(self, *a):
            pass

        def ring(self, l, k, end):
            if l == 7 and end >= 1024:
                k = k.copy()
                k[(end - 21) % RING] = to_bf16(np.random.default_rng(end).normal(size=HD) * 1.0)
            return k

    def part(l, h, s, n):  # a term left out in the last part, at one layer
        if l == 11:
            w = h[cuts(n)[-1]:]
            w += 0.1 * np.roll(w, 1, 1)

    def early(l, h, s, n):  # (rows past them pick them at layer 9: the ring of layer 10 is the first to show it)
        if l == 9 and s == 0:
            h[:300] = np.nan

    def missing(l, h, s, n):
        if l == 3 and n > 1000:
            h[1000] = 0.01
    def unnudged(size):  # where c1 and c2 equal a
        f = steps(0, 0, CHUNK, size)
        f.short = True
        return f
    cases = [("far quieter than the nudge, equal at layer 0", dict(noise=(9, 1e-4)), "SAME", None), ("the plane's typical noise in the short chunks, layer 0", dict(nudge=5, fault=unnudged(0.5)), "SAME", None), ("S=4 in the short chunks, layer 0", dict(nudge=5, fault=unnudged(4)), "DIFFERENT", 0),
             ("another seed", dict(nudge=5), "SAME", None), ("another rounding, every layer", dict(noise=(9, 4e-3)), "SAME", None), ("equal", {}, "SAME", None),
             ("S=4 at layer 7", dict(nudge=5, fault=steps(7, 0, CHUNK, 4)), "DIFFERENT", 7), ("S=2 at layer 7", dict(nudge=5, fault=steps(7, 0, CHUNK, 2)), None, 7), ("S=4 at layer 17", dict(nudge=5, fault=steps(17, 0, CHUNK, 4)), "DIFFERENT", 17),
             ("one wrong row, layer 7", dict(nudge=5, fault=steps(7, 700, 701, 64)), "DIFFERENT", 8), ("a row a little wrong, layer 7", dict(nudge=5, fault=steps(7, 700, 701, 16)), "DIFFERENT", 8), ("a row missing, layer 3", dict(nudge=5, fault=missing), "DIFFERENT", 3), ("two rows swapped at a part's border, layer 7", dict(nudge=5, fault=swap(7, 767, 768)), "DIFFERENT", 8),
             ("a stale ring slot, layer 7", dict(nudge=5, fault=Stale()), "DIFFERENT", 7), ("the last part 10 % off, layer 11", dict(noise=(9, 4e-3), fault=part), "DIFFERENT", 11), ("NaN in the first rows, layer 9", dict(nudge=5, fault=early), "DIFFERENT", 10)]
    with tempfile.TemporaryDirectory() as d:
        path = lambda x: os.path.join(d, x + ".state")
        toy.write(path("a"))
        toy.write(path("c1"), nudge=0)
        toy.write(path("c2"), nudge=1)
        for name, how, want, layer in cases:
            toy.write(path("b"), **how)
            word, found, _, more = compare([path(x) for x in ("a", "b", "c1", "c2")], texts)
            first = min((f[0] for f in found), default=None)
            ok = want is None or word == want and (layer is None or first == layer)
            bad += not ok
            print(f"{'PASS' if ok else 'FAIL'} {name}: {word}" + (f", first at layer {first}: " + "; ".join(sorted({f[1] for f in found})) + f" | {found[0][3][:90]}" if found else f", at most {more['highest'][1]:.2f}x") + ("" if want else "   (for information)"), flush=True)
        false = 0
        for s in range(trials):
            toy.write(path("b"), nudge=100 + s) if s % 2 else toy.write(path("b"), noise=(100 + s, 4e-3))
            word, found, _, _ = compare([path(x) for x in ("a", "b", "c1", "c2")], texts)
            false += word != "SAME"
            if word != "SAME":
                print("     ", found[:3])
        if trials:
            bad += false > 0.05 * trials
            print(f"{'PASS' if false <= 0.05 * trials else 'FAIL'} false alarms: {false} of {trials}")
    return bad


if __name__ == "__main__":
    if sys.argv[1:2] == ["--selftest"]:
        sys.exit(selftest(int(sys.argv[2]) if len(sys.argv) > 2 else 10) > 0)
    u = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    u.add_argument("runs", nargs=4, metavar="A B C1 C2")
    u.add_argument("--texts", required=True)
    u.add_argument("--logs", nargs="*", default=[])
    u.add_argument("--json")
    o = u.parse_args()
    try:
        word, out = report(o.runs, json.load(open(o.texts))["texts"], o.logs)
    except Broken as err:
        print(f"\nSTATE: BROKEN: {err}")
        sys.exit(2)
    if o.json:
        json.dump(out, open(o.json, "w"), indent=1)
    sys.exit(word != "SAME")
