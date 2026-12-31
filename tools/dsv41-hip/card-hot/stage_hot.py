#!/usr/bin/env python3
"""Stage the hot pack for helper_hot (Tier S with hot routed experts); no GPU, no external dependencies.

For each of the 40 decode layers the pack holds a table of whole experts (not split into the ranks' halves; the
trellises in the checkpoint's layout, as stage_draft.py's): place 0 the shared expert, places 1 .. the layer's hot
routed experts in id order. Which routed experts are hot is chosen here from routing counts (the engine's
TF_DS_EXPERT_HIST files: u64 [64][512], layer by expert), most picks per byte first, until --budget-gib is used; or it
is given (--spec: an earlier receipt, or {"per_layer": [[ids], ...]}).

Three files are written:
  OUTPUT       the pack (helper_hot.hip's loader checks every field):
               char[8] 'TFP5V301'; u32 layers (40), D, I, max_E (the largest table); u64 pack_id; u8[32] bundle SHA-256;
               i16 map[layers][384] (an expert's place in its layer's table from 1, -1: not hot); then per layer:
               u32 E; i32 k2[3][E] (w1 gate, w3 up, w2 down); u64 trellis_bytes;
               f16 suh_g [E, D], suh_u [E, D], svh_g [E, I], svh_u [E, I], suh_d [E, I], svh_d [E, D];
               the trellises: w1 of places 0 .. E-1, then w3 of each, then w2 of each.
  OUTPUT.map   the ranks' hot map (TF_DS_R9700_HOT_MAP on every rank; r9700.zig HotMap):
               char[8] 'TFHOTM01'; u32 layers, u32 384; u64 pack_id; u8[32] bundle SHA-256; the same i16 map.
  OUTPUT.json  a receipt: sources, the choice, each layer's ids, the share of the counted picks that are hot, SHA-256s.

pack_id (never 0) is the first 8 bytes of SHA-256('TFP5V301' + bundle SHA-256 + checkpoint index SHA-256 + map): the
helper publishes it with its epoch and a rank whose map carries another refuses the helper. The bundle SHA-256 is the
served inputs' manifest (serve.conf BUNDLE_SHA256): it names the quantization the pack must be made from, since a pack
of another checkpoint computes other experts without any error.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path

PACK_TAG = b'TFP5V301'
PACK_TAG_ROUTED = b'TFP5R301'
MAP_TAG = b'TFHOTM01'
MUL1 = 0x83DCD12D
CHUNK = 64 << 20
LAYERS, D, I, ROUTED = 40, 5120, 2304, 384
HIST_SHAPE = (64, 512)
OPS = ('w1', 'w3', 'w2')  # gate, up, down: the pack's matrix order


def require(test, what):
    if not test:
        raise ValueError(what)


class Shard:
    def __init__(self, path):
        self.f = path.open('rb')
        n, = struct.unpack('<Q', self.f.read(8))
        self.base = n + 8
        self.size = path.stat().st_size
        require(0 < n <= 100_000_000 and self.base <= self.size, path)
        self.head = json.loads(self.f.read(n))

    def info(self, name, dtype, shape):
        info = self.head[name]
        a, b = info['data_offsets']
        require(info['dtype'] == dtype and info['shape'] == shape and 0 <= a <= b <= self.size - self.base and
                b - a == math.prod(shape) * {'I16': 2, 'F16': 2, 'I32': 4}[dtype], (name, info))
        return self.base + a, b - a

    def tensor(self, name, dtype, shape):
        at, size = self.info(name, dtype, shape)
        self.f.seek(at)
        data = self.f.read(size)
        require(len(data) == size, name)
        return data

    def copy(self, name, dtype, shape, put):
        at, size = self.info(name, dtype, shape)
        self.f.seek(at)
        left = size
        while left:
            data = self.f.read(min(CHUNK, left))
            require(data, name)
            put(data)
            left -= len(data)
        return size


def read_hists(paths):
    counts = [[0] * ROUTED for _ in range(LAYERS)]
    for path in paths:
        raw = path.read_bytes()
        require(len(raw) == HIST_SHAPE[0] * HIST_SHAPE[1] * 8, (path, 'not a TF_DS_EXPERT_HIST file'))
        for l in range(HIST_SHAPE[0]):
            row = struct.unpack_from(f'<{HIST_SHAPE[1]}Q', raw, l * HIST_SHAPE[1] * 8)
            # (layers past 39 and ids past 383 are never counted by a 40-layer, 384-expert model)
            require(l < LAYERS or not any(row), (path, 'counts past layer 39'))
            require(not any(row[ROUTED:]), (path, 'counts past expert 383'))
            if l < LAYERS:
                for e in range(ROUTED):
                    counts[l][e] += row[e]
    return counts


def choose(counts, sizes, shared_bytes, budget, per_layer_max):
    """Most picks per byte first, ties by (layer, id); a layer's table holds at most per_layer_max hot experts."""
    order = sorted(((-counts[l][e] / sizes[l][e], l, e) for l in range(LAYERS) for e in range(ROUTED) if counts[l][e]))
    used = shared_bytes
    hot = [[] for _ in range(LAYERS)]
    for _, l, e in order:
        if len(hot[l]) >= per_layer_max or used + sizes[l][e] > budget:
            continue
        hot[l].append(e)
        used += sizes[l][e]
    return [sorted(x) for x in hot], used


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('output', type=Path)
    p.add_argument('--source', type=Path, required=True, help='the EXL3 checkpoint directory the served inputs were made from')
    p.add_argument('--bundle-sha256', required=True, help="the served inputs' manifest SHA-256 (serve.conf BUNDLE_SHA256)")
    p.add_argument('--hist', type=Path, action='append', default=[], help='a TF_DS_EXPERT_HIST file (repeat to add them up)')
    p.add_argument('--spec', type=Path, help='the hot experts given: {"per_layer": [[ids], ...]} (an earlier receipt)')
    p.add_argument('--budget-gib', type=float, help='with --hist: the pack\'s size at most (the helper\'s card holds it whole)')
    p.add_argument('--per-layer-max', type=int, default=ROUTED, help='with --hist: hot experts a layer at most')
    p.add_argument('--eval-hist', type=Path, action='append', default=[],
                   help='counts the choice was not made from (repeat to add them up): their hot share is reported too')
    p.add_argument('--no-shared', action='store_true',
                   help='omit the 40 shared experts (writes TFP5R301 routed-only pack for in-card CARD=1 hot experts)')
    p.add_argument('--dry-run', action='store_true', help='choose and report, write nothing')
    a = p.parse_args()
    bundle = bytes.fromhex(a.bundle_sha256)
    require(len(bundle) == 32, '--bundle-sha256: 64 hex characters')
    require(bool(a.hist) != bool(a.spec), 'one of --hist (with --budget-gib) and --spec')
    require(a.spec or a.budget_gib, '--hist needs --budget-gib')
    require(1 <= a.per_layer_max <= ROUTED, '--per-layer-max')

    index = (a.source / 'model.safetensors.index.json').read_bytes()
    weight_map = json.loads(index)['weight_map']
    shards = {}

    def shard(key):
        require(key in weight_map, ('missing tensor', key))
        sid = weight_map[key]
        if sid not in shards:
            shards[sid] = Shard(a.source / sid)
        return shards[sid]

    def prefix(l, e):  # e: a routed expert's id, or None for the shared expert
        return f'layers.{l}.ffn.shared_experts' if e is None else f'layers.{l}.ffn.experts.{e}'

    def k2_of(l, e):
        out = []
        for op in OPS:
            k, n = (I, D) if op == 'w2' else (D, I)
            key = f'{prefix(l, e)}.{op}.trellis'
            shape = shard(key).head[key]['shape']
            require(len(shape) == 3 and shape[:2] == [k // 16, n // 16] and shape[2] % 8 == 0, (key, shape))
            v = shape[2] // 8
            # build.sh's subset module: TF_DS_EXL3_GROUPED(2, 10)
            require(2 <= v <= 10, (key, 'K2 outside 2..10'))
            out.append(v)
        return out

    scales = 2 * (2 * D + 2 * I + I + D)  # an expert's six scale rows

    def size_of(k2):
        return sum(D * I * v // 16 for v in k2) + scales

    pack_tag = PACK_TAG_ROUTED if a.no_shared else PACK_TAG
    k2_shared = None if a.no_shared else [k2_of(l, None) for l in range(LAYERS)]
    k2_routed = [[k2_of(l, e) for e in range(ROUTED)] for l in range(LAYERS)]
    sizes = [[size_of(k2_routed[l][e]) for e in range(ROUTED)] for l in range(LAYERS)]
    shared_bytes = 0 if a.no_shared else sum(size_of(k) for k in k2_shared)

    counts = read_hists(a.hist) if a.hist else None
    if a.spec:
        hot = [sorted(set(int(e) for e in ids)) for ids in json.loads(a.spec.read_text())['per_layer']]
        require(len(hot) == LAYERS and all(0 <= e < ROUTED for ids in hot for e in ids), '--spec: 40 lists of ids 0..383')
        used = shared_bytes + sum(sizes[l][e] for l in range(LAYERS) for e in hot[l])
    else:
        hot, used = choose(counts, sizes, shared_bytes, int(a.budget_gib * (1 << 30)), a.per_layer_max)
    n_hot = sum(map(len, hot))
    max_e = max(1, max(map(len, hot))) if a.no_shared else (1 + max(map(len, hot)))
    place = [[-1] * ROUTED for _ in range(LAYERS)]
    for l in range(LAYERS):
        for i, e in enumerate(hot[l]):
            place[l][e] = i + 1
    map_bytes = b''.join(struct.pack(f'<{ROUTED}h', *row) for row in place)
    index_sha = hashlib.sha256(index).digest()
    pack_id, = struct.unpack('<Q', hashlib.sha256(pack_tag + bundle + index_sha + map_bytes).digest()[:8])
    require(pack_id != 0, 'pack_id 0')

    receipt = {'tag': pack_tag.decode(), 'source': str(a.source), 'index_sha256': index_sha.hex(),
               'bundle_sha256': bundle.hex(), 'pack_id': f'{pack_id:016x}', 'layers': LAYERS, 'D': D, 'I': I,
               'max_E': max_e, 'hot_experts': n_hot, 'no_shared': bool(a.no_shared), 'payload_bytes': used,
               'hists': [str(x) for x in a.hist], 'spec': str(a.spec) if a.spec else None,
               'budget_gib': a.budget_gib, 'per_layer_max': a.per_layer_max, 'per_layer': hot}
    shared_lbl = ' (routed-only, no shared)' if a.no_shared else f' + {LAYERS} shared'
    if counts:
        total = sum(map(sum, counts))
        hit = sum(counts[l][e] for l in range(LAYERS) for e in hot[l])
        receipt.update(counted_picks=total, hot_picks=hit, hot_share=hit / total if total else 0.0,
                       hot_share_by_layer=[round(sum(counts[l][e] for e in hot[l]) / max(1, sum(counts[l])), 4)
                                           for l in range(LAYERS)])
        print(f'{n_hot} hot routed experts ({min(map(len, hot))}..{max(map(len, hot))} a layer){shared_lbl}, '
              f'{used / (1 << 30):.2f} GiB; {hit}/{total} counted picks are hot ({100 * hit / max(1, total):.2f}%: '
              f'{6 * hit / max(1, total):.2f} of a row\'s 6 routed slots)', flush=True)
    else:
        print(f'{n_hot} hot routed experts{shared_lbl}, {used / (1 << 30):.2f} GiB (from {a.spec})', flush=True)
    if a.eval_hist:
        held = read_hists(a.eval_hist)
        total = sum(map(sum, held))
        hit = sum(held[l][e] for l in range(LAYERS) for e in hot[l])
        receipt.update(eval_hists=[str(x) for x in a.eval_hist], eval_picks=total, eval_hot_picks=hit,
                       eval_hot_share=hit / total if total else 0.0)
        print(f'held out: {hit}/{total} picks are hot ({100 * hit / max(1, total):.2f}%: '
              f'{6 * hit / max(1, total):.2f} of a row\'s 6 routed slots)', flush=True)
    if a.dry_run:
        return

    a.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=a.output.parent, prefix='.hot-pack-', delete=False) as f:
        tmp = Path(f.name)
        digest = hashlib.sha256()

        def put(data):
            f.write(data)
            digest.update(data)

        try:
            put(pack_tag + struct.pack('<4I', LAYERS, D, I, max_e) + struct.pack('<Q', pack_id) + bundle + map_bytes)
            for l in range(LAYERS):
                table = list(hot[l]) if a.no_shared else ([None] + hot[l])
                k2 = [k2_routed[l][e] for e in hot[l]] if a.no_shared else ([k2_shared[l]] + [k2_routed[l][e] for e in hot[l]])
                E = len(table)
                total = sum(D * I * k2[i][m] // 16 for i in range(E) for m in range(3))
                put(struct.pack('<I', E))
                for m in range(3):
                    put(struct.pack(f'<{E}i', *(k2[i][m] for i in range(E))))
                put(struct.pack('<Q', total))
                for op, part, n in (('w1', 'suh', D), ('w3', 'suh', D), ('w1', 'svh', I), ('w3', 'svh', I),
                                    ('w2', 'suh', I), ('w2', 'svh', D)):
                    for e in table:
                        key = f'{prefix(l, e)}.{op}.{part}'
                        put(shard(key).tensor(key, 'F16', [n]))
                for m, op in enumerate(OPS):
                    k, n = (I, D) if op == 'w2' else (D, I)
                    for i, e in enumerate(table):
                        pre = f'{prefix(l, e)}.{op}.'
                        require(shard(pre + 'mul1').tensor(pre + 'mul1', 'I32', []) == struct.pack('<I', MUL1), pre)
                        got = shard(pre + 'trellis').copy(pre + 'trellis', 'I16', [k // 16, n // 16, 8 * k2[i][m]], put)
                        require(got == D * I * k2[i][m] // 16, pre)
                print(f'layer {l}: {E if a.no_shared else E - 1} hot{"" if a.no_shared else " + shared"}, {total} trellis bytes', flush=True)
            f.flush()
            os.fsync(f.fileno())
            receipt.update(bytes=tmp.stat().st_size, sha256=digest.hexdigest())
            map_file = MAP_TAG + struct.pack('<2I', LAYERS, ROUTED) + struct.pack('<Q', pack_id) + bundle + map_bytes
            receipt['map_sha256'] = hashlib.sha256(map_file).hexdigest()
            os.replace(tmp, a.output)
            for name, data in (('.map', map_file), ('.json', (json.dumps(receipt, indent=1) + '\n').encode())):
                out = a.output.with_name(a.output.name + name)
                pending = out.with_name(out.name + '.tmp')
                pending.write_bytes(data)
                os.replace(pending, out)
            print(f"{receipt['bytes']} bytes, pack_id {receipt['pack_id']}, SHA256 {receipt['sha256']}; "
                  f"map SHA256 {receipt['map_sha256']}")
        finally:
            tmp.unlink(missing_ok=True)
            for s in shards.values():
                s.f.close()


if __name__ == '__main__':
    main()
