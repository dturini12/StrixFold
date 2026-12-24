//! kernels.py's indexer launches: the compressed keys' scores (a row a program in decode windows, row tiles in prompt
//! chunks), their top-k keys and tile maxima, the pool-only keys and the selection, each as its Python wrapper does.
const std = @import("std");
const gpu = @import("gpu");
const tri = @import("tri.zig");
const tri_aux = @import("tri_aux.zig");
const aot = gpu.aot;
const Tri = tri.Tri;
const u = tri.u;
const p = aot.ptr;

/// kernels.DECODE_ROWS (TF_DS_DECODE_ROWS unset): calls of at most this many rows take the row-invariant kernels.
pub const decode_rows = 16;
/// The score kernels' key tile: index_score's bn and TOPK_PRUNE_BN (the tile maxima's).
pub const tile = 64;
/// kernels.TOPK_FUSED_MAX (TF_DS_TOPK_FUSED_MAX unset): keys a row the fused selection takes at most.
pub const topk_fused_max = 4096;
/// kernels.IDX_RB with IDX_TREE on (TF_DS_IDX_TREE / TF_DS_IDX_RB unset): prompt chunks' scores one row a program.
const idx_rb = 1;
/// What topk_select_pruned's `every` holds in each row: a visible count past every tile position.
pub const every_vis: i64 = 1 << 40;

fn ci(name: []const u8, v: usize) aot.Const {
    return aot.ci(name, @intCast(v));
}

fn cb(name: []const u8, v: bool) aot.Const {
    return aot.ci(name, @intFromBool(v));
}

fn int(name: []const u8, v: usize) aot.Arg {
    return aot.int(name, @intCast(v));
}

/// kernels._pow2.
fn pow2(n: usize) bool {
    return n > 0 and n & (n - 1) == 0;
}

/// index_score's k: the indexer's keys, a packed FP4 pair (codes u8 [N, ID/2], E8M0 scales u8 [N, ID/32]) or bf16 [N, ID].
pub const IndexK = union(enum) {
    fp4: struct { codes: u64, scales: u64 },
    bf16: u64,

    fn ty(k: IndexK) []const u8 {
        return if (k == .fp4) "*u8" else "*bf16";
    }

    fn codes(k: IndexK) u64 {
        return switch (k) {
            .fp4 => |f| f.codes,
            .bf16 => |a| a,
        };
    }

    fn scales(k: IndexK) u64 {
        return switch (k) {
            .fp4 => |f| f.scales,
            .bf16 => |a| a,
        };
    }
};

/// index_keys' cand: the candidate pool's block mask (bool [R, >= cdiv(n, cand_block)], read as u8) and its row stride.
pub const Cand = struct { mask: u64, stride: usize };

/// TF_DS_INDEX_DEC's least rows a call (serve.conf INDEX_DEC_ROWS) unset, and its bounds: aux.index_dec costs about the same
/// from 1 to 4 rows of one stream, so it loses at 1, ties at 2 and takes half of Triton's time at 4 (measured 2026-12-16;
/// 3 was not measured). A rank's call has its own rows only: half the round's when TF_DS_ROUND_INDEX_ROWS splits it.
pub const dec_rows_default = 4;
pub const dec_rows_max = 16;
/// The least keys a row that take aux.index_dec: the shortest measured width (1.5-1.7 times faster there at 4 rows).
pub const dec_min_keys = 8192;

pub fn decRowsSetting(v: ?[]const u8) error{BadSetting}!usize {
    const s = v orelse return dec_rows_default;
    if (s.len == 0) return dec_rows_default;
    const n = std.fmt.parseInt(usize, s, 10) catch return error.BadSetting;
    return if (n >= 2 and n <= dec_rows_max) n else error.BadSetting;
}

/// Whether a round's call of `rows` rows over n keys without a candidate mask is aux.index_dec's (fp4 keys, the kit's shape).
pub fn decTakes(t: Tri, rows: usize, n: usize) bool {
    const x = t.aux orelse return false;
    return x.index_dec != null and x.index_dec_rows != 0 and rows >= x.index_dec_rows and rows <= dec_rows_max and n >= dec_min_keys;
}

/// One aux.index_dec call: indexScore's or indexKeys' arguments (base: each row's first pool row).
pub const Dec = struct { q: u64, codes: u64, scales: u64, w: u64, vis: u64, base: u64, out: u64, tmax: ?u64, rows: usize, n: usize, keys: bool, dead_pad: bool = false };

pub fn launchDec(t: Tri, f: gpu.Function, sides: u8, d: Dec) !void {
    const nt = tri.cdiv(d.n, tile);
    const flags = tri_aux.dec_has_base | (if (d.keys) tri_aux.dec_keys else 0) | (if (d.keys and d.tmax != null) tri_aux.dec_tmax else 0) |
        (if (d.dead_pad) tri_aux.dec_dead_pad else 0) | @as(i32, sides) << tri_aux.dec_sides_shift;
    return t.runHip("aux.index_dec", f, tri_aux.indexGrid(d.rows, nt), tri_aux.DecIndexArgs{
        .q = d.q,
        .k = d.codes,
        .ks = d.scales,
        .w = d.w,
        .vis = d.vis,
        .base = d.base,
        .out = d.out,
        .tmax = d.tmax orelse d.out,
        .cand = d.vis,
        .cblk = d.vis,
        .rows = @intCast(d.rows),
        .n = @intCast(d.n),
        .nt = @intCast(nt),
        .flags = flags,
    });
}

/// Which product of each accumulator element Triton's compiler fused, by the variant's SHA-256: tools/dsv41-hip/tri/
/// fma_sides.py reads it from the kit's code objects. The kernel's bits are Triton's only with its variant's sides.
const fma_sides = @embedFile("fixtures/index_fma_sides.json");

fn fmaSides(hash: []const u8) ?u8 {
    // {"_index_score": {"<64 hex>": "0x<2 hex>", ...}, ...}: a hash names one entry of the file
    if (hash.len != 64) return null;
    const at = std.mem.indexOf(u8, fma_sides, hash) orelse return null;
    const v = fma_sides[at + hash.len ..];
    if (v.len < 9 or !std.mem.startsWith(u8, v, "\": \"0x")) return null;
    return std.fmt.parseInt(u8, v[6..8], 16) catch null;
}

/// Whether the side table has this _index_score variant (the model's open refuses a kit with one it lacks).
pub fn decKnows(hash: []const u8) bool {
    return fmaSides(hash) != null;
}

var dec_logged: [2]bool = @splat(false);

/// Whether a launch aux.index_dec should have taken stayed on Triton (it had no exact variant), since open.
pub fn decFellBack() bool {
    return dec_logged[0];
}

/// The sides of the exact variant this _index_score launch would take; null (Triton launches) for a variant the table lacks.
fn decSides(t: Tri, rows: usize, n: usize, args: []const aot.Arg, consts: []const aot.Const) ?u8 {
    const hash = t.variantHash("_index_score", args, consts);
    const sides = if (hash) |h| fmaSides(h) else null;
    if (t.log == null and !dec_logged[@intFromBool(sides != null)]) {
        dec_logged[@intFromBool(sides != null)] = true;
        if (sides) |m|
            std.log.info("dsv41: TF_DS_INDEX_DEC: aux.index_dec scores {d} rows of {d} keys (fma sides 0x{x:0>2})", .{ rows, n, m })
        else
            std.log.warn("dsv41: TF_DS_INDEX_DEC: Triton keeps {d} rows of {d} keys: its variant {s} is not in index_fma_sides.json", .{ rows, n, hash orelse "(no exact one)" });
    }
    return sides;
}

/// index_score: q [R, IH, ID], k, w [R, IH], vis [R] -> out [R, n] fp32 scores; `keys`: int64 keys; `tmax`: tile maxima.
pub fn indexScore(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, out: u64, base: ?u64, keys: bool, tmax: ?u64, rowwise: bool, rows: usize, ih: usize, id: usize) !void {
    const nt = tri.cdiv(n, tile);
    if (t.aux) |x| if (x.index) |f| if (base == null and !rowwise and k == .fp4 and ih == tri_aux.index_heads and id == tri_aux.index_dim) {
        // aux.index_rows: the same scores (or keys and tile maxima) a row, whatever the row count
        const flags = @as(i32, @intFromBool(keys)) | @as(i32, @intFromBool(keys and tmax != null)) << 1;
        return t.runHip("aux.index_rows", f, tri_aux.indexGrid(rows, nt), tri_aux.IndexArgs{
            .q = q,
            .k = k.codes(),
            .ks = k.scales(),
            .w = w,
            .vis = vis,
            .out = out,
            .tmax = tmax orelse out,
            .rows = @intCast(rows),
            .n = @intCast(n),
            .nt = @intCast(nt),
            .flags = flags,
        });
    };
    const ot: []const u8 = if (keys) "*i64" else "*fp32";
    // tmax [R, cdiv(n, 64)] int64 (its maxima only with keys); without it the kernel gets out there
    const tm = p("TMAX", if (tmax != null) "*i64" else ot, tmax orelse out);
    if (rows <= tri.decode_rows or rowwise) {
        // base [R]: each row's first pool row (concurrent rounds); vis stands in for it and for the candidate mask
        // HAS_CAND, CB and DEAD_PAD at the kernel's defaults (index_score passes none of them)
        // SKIP_DEAD: switch "tile_skip" (served on), a tile wholly at or past vis skips its dots
        const args = [_]aot.Arg{
            p("Q", "*bf16", q),     p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()), p("Wt", "*bf16", w),
            p("VIS", "*i64", vis),  p("OUT", ot, out),         int("n", n),                 p("KB", "*i64", base orelse vis),
            p("CAND", "*i64", vis), int("cs", 0),              tm,                          int("nt", nt),
        };
        const consts = [_]aot.Const{
            ci("IH", ih),          ci("ID", id), ci("BN", tile),   cb("PACKED", k == .fp4),               cb("HAS_BASE", base != null), t.pdlConst(),
            cb("HAS_CAND", false), ci("CB", 8),  cb("KEYS", keys), cb("HAS_TMAX", tmax != null and keys), cb("SKIP_DEAD", true),        cb("DEAD_PAD", false),
        };
        if (base != null and !rowwise and k == .fp4 and ih == tri_aux.index_heads and id == tri_aux.index_dim and decTakes(t, rows, n)) {
            if (decSides(t, rows, n, &args, &consts)) |sides| return launchDec(t, t.aux.?.index_dec.?, sides, .{ .q = q, .codes = k.codes(), .scales = k.scales(), .w = w, .vis = vis, .base = base.?, .out = out, .tmax = tmax, .rows = rows, .n = n, .keys = keys });
        }
        return t.run("_index_score", .{ u(rows), nt, 1 }, &args, &consts);
    }
    std.debug.assert(base == null);
    try t.run("_index_score_rows", .{ tri.cdiv(rows, idx_rb), nt, 1 }, &.{
        p("Q", "*bf16", q),    p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()), p("Wt", "*bf16", w),
        p("VIS", "*i64", vis), p("OUT", ot, out),         int("n", n),                 int("rows", rows),
        tm,                    int("nt", nt),
    }, &.{
        ci("IH", ih),     ci("ID", id),                          ci("BN", tile),   ci("RB", idx_rb), cb("PACKED", k == .fp4),
        cb("KEYS", keys), cb("HAS_TMAX", tmax != null and keys), cb("TREE", true),
    });
}

/// index_keys: index_score's int64 keys (decode windows), apply_candidates' mask folded in; pruned_k: topk_select_pruned's k.
pub fn indexKeys(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, base: ?u64, cand: ?Cand, cand_block: usize, tmax: ?u64, pruned_k: usize, out: u64, rows: usize, ih: usize, id: usize) !void {
    std.debug.assert(rows <= tri.decode_rows);
    const nt = tri.cdiv(n, tile);
    // switch "tile_skip" (served on): dead tiles skip their dots, and write no keys when only the pruned selection reads
    const skip = true;
    // the mask as u8 (cand.view(torch.uint8)), its row stride; without one vis stands in, stride 0
    const cv = if (cand) |m| p("CAND", "*u8", m.mask) else p("CAND", "*i64", vis);
    const cs: usize = if (cand) |m| m.stride else 0;
    const args = [_]aot.Arg{
        p("Q", "*bf16", q),    p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()),        p("Wt", "*bf16", w),
        p("VIS", "*i64", vis), p("OUT", "*i64", out),     int("n", n),                        p("KB", "*i64", base orelse vis),
        cv,                    int("cs", cs),             p("TMAX", "*i64", tmax orelse out), int("nt", nt),
    };
    const dead_pad = skip and tmax != null and prunes(n, pruned_k);
    const consts = [_]aot.Const{
        ci("IH", ih),                 ci("ID", id),         ci("BN", tile),   cb("PACKED", k == .fp4),      cb("HAS_BASE", base != null), t.pdlConst(),
        cb("HAS_CAND", cand != null), ci("CB", cand_block), cb("KEYS", true), cb("HAS_TMAX", tmax != null), cb("SKIP_DEAD", skip),        cb("DEAD_PAD", dead_pad),
    };
    if (base != null and cand == null and k == .fp4 and ih == tri_aux.index_heads and id == tri_aux.index_dim and decTakes(t, rows, n)) {
        if (decSides(t, rows, n, &args, &consts)) |sides| return launchDec(t, t.aux.?.index_dec.?, sides, .{ .q = q, .codes = k.codes(), .scales = k.scales(), .w = w, .vis = vis, .base = base.?, .out = out, .tmax = tmax, .rows = rows, .n = n, .keys = true, .dead_pad = dead_pad });
    }
    try t.run("_index_score", .{ u(rows), nt, 1 }, &args, &consts);
}

/// index_keys_cand: the keys of the pool's blocks only, cblk [R, nblk] i32 (-1: none; row stride cbs) -> out [R, nblk * CB].
pub fn indexKeysCand(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, cblk: u64, cbs: usize, nblk: usize, cand_block: usize, base: ?u64, out: u64, rows: usize, ih: usize, id: usize) !void {
    std.debug.assert(rows <= tri.decode_rows);
    const nout = nblk * cand_block;
    try t.run("_index_score_cand", .{ u(rows), tri.cdiv(nout, tile), 1 }, &.{
        p("Q", "*bf16", q),               p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()), p("Wt", "*bf16", w),
        p("VIS", "*i64", vis),            p("OUT", "*i64", out),     int("n", n),                 int("nout", nout),
        p("KB", "*i64", base orelse vis), p("CBLK", "*i32", cblk),   int("cbs", cbs),
    }, &.{ ci("IH", ih), ci("ID", id), ci("BN", tile), cb("PACKED", k == .fp4), cb("HAS_BASE", base != null), ci("CB", cand_block), t.pdlConst() });
}

/// torch's top-k, topk_select's one step that is no Triton launch: keys.topk(k, sorted=False).values into top [R, k] int64.
pub const TopK = struct {
    top: u64,
    ctx: ?*anyopaque = null,
    run: *const fn (ctx: ?*anyopaque, t: Tri, keys: u64, ks: usize, rows: usize, n: usize, k: usize, top: u64) anyerror!void,
    /// TF_DS_INDEX_TILE_SELECT, decode rounds only: topkSelectPruned picks its tiles with this top-k where tileTakes.
    tiles: bool = false,
};

/// topk_select: keys int64 [R, n] (row stride ks) -> out [R, k] int64, the k largest keys' indices sorted, -1 past vis[r].
pub fn topkSelect(t: Tri, keys: u64, ks: usize, k: usize, vis: u64, out: u64, top: TopK, rows: usize, n: usize) !void {
    // switch "topk_fused" (served on): one launch a row for power-of-two k <= n <= TOPK_FUSED_MAX, contiguous int64 keys
    if (pow2(n) and pow2(k) and k <= n and n <= topk_fused_max and (ks == n or rows <= 1)) {
        return t.run("_topk_sel", .{ u(rows), 1, 1 }, &.{ p("KEYS", "*i64", keys), p("VIS", "*i64", vis), p("OUT", "*i64", out) }, &.{ ci("N", n), ci("KK", k), t.pdlConst() });
    }
    return topkRunFinish(t, keys, ks, k, vis, out, top, rows, n);
}

/// topk_select's other form, at any n: torch's top-k into top.top [R, k], then its keys' indices sorted, -1 past vis[r].
fn topkRunFinish(t: Tri, keys: u64, ks: usize, k: usize, vis: u64, out: u64, top: TopK, rows: usize, n: usize) !void {
    try top.run(top.ctx, t, keys, ks, rows, n, k, top.top);
    try t.run("_topk_finish", .{ u(rows), 1, 1 }, &.{ p("TOP", "*i64", top.top), p("VIS", "*i64", vis), p("OUT", "*i64", out) }, &.{ ci("KK", k), t.pdlConst() });
}

/// prunes: topk_select_pruned searches tiles for rows of n keys (more than TOPK_FUSED_MAX keys and more than k tiles).
pub fn prunes(n: usize, k: usize) bool {
    // switch "topk_prune" (served on)
    return k > 0 and n > topk_fused_max and tri.cdiv(n, tile) > k;
}

/// The least tiles whose selection TF_DS_INDEX_TILE_SELECT moves off _topk_sel, a full sort: 36 us at 2,048 tiles and 80
/// at 4,096, against about 25 for the top-k and its finish at 8,192 (a trace of 2026-11-29); fewer were not measured.
pub const tile_select_min = 2048;

/// Whether TF_DS_INDEX_TILE_SELECT changes the tile selection of a pruned row of n keys: past TOPK_FUSED_MAX tiles, or at
/// a count that is no power of two, topkSelect takes the top-k and its finish anyway.
pub fn tileTakes(n: usize, k: usize) bool {
    const nt = tri.cdiv(n, tile);
    return prunes(n, k) and pow2(k) and pow2(nt) and nt >= tile_select_min and nt <= topk_fused_max;
}

/// topk_select_pruned's buffers: tpos [R, k], cand [R, k * 64], every [>= R] all every_vis (constant: filled once).
pub const PrunedBufs = struct { tpos: u64, cand: u64, every: u64 };

/// topk_select_pruned: topk_select(keys, k, vis) from the k 64-key tiles whose maxima tmax [R, cdiv(n, 64)] are largest.
pub fn topkSelectPruned(t: Tri, keys: u64, ks: usize, tmax: u64, k: usize, vis: u64, out: u64, bufs: PrunedBufs, top: TopK, rows: usize, n: usize) !void {
    // kernels.py also falls back to topk_select when keys.stride(1) != 1: every caller's keys have unit column stride
    if (!prunes(n, k)) return topkSelect(t, keys, ks, k, vis, out, top, rows, n);
    const nt = tri.cdiv(n, tile);
    // both forms pick the same set (live maxima are unique keys, dead tiles' all PAD_KEY) and store it ascending, a dead
    // tile as 0xffffffff
    if (top.tiles and tileTakes(n, k)) {
        try topkRunFinish(t, tmax, nt, k, bufs.every, bufs.tpos, top, rows, nt);
    } else try topkSelect(t, tmax, nt, k, bufs.every, bufs.tpos, top, rows, nt);
    if (t.aux) |x| if (x.topk_i64_tiles) |f| if (k <= tri_aux.topk_tiles_max_k) {
        const a: tri_aux.TopkTilesArgs = .{ .keys = keys, .tpos = bufs.tpos, .vis = vis, .out = out, .ks = @intCast(ks), .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k) };
        return t.runHipBlock("aux.topk_i64_tiles", f, .{ u(rows), 1, 1 }, tri_aux.topk_tiles_block, a);
    };
    try t.run("_gather_tiles", .{ u(rows), u(k), 1 }, &.{
        p("KEYS", "*i64", keys), p("TPOS", "*i64", bufs.tpos), p("OUT", "*i64", bufs.cand), int("n", n), int("ks", ks),
    }, &.{ ci("BN", tile), ci("KK", k), t.pdlConst() });
    try topkSelect(t, bufs.cand, k * tile, k, vis, out, top, rows, k * tile);
}

/// Where a row of `vis` visible keys is cut for a selection split by keys: rank 0 scores columns [0, cut), rank 1 [cut, vis).
/// On a tile's edge, so no tile holds keys of both halves, and neither half is wider than half of a bucket of whole tiles.
pub fn keySplitCut(vis: i64) i64 {
    return @divTrunc(vis + 2 * tile - 1, 2 * tile) * tile;
}

/// Rank 0's or rank 1's visible keys of that row: a row that ends inside its first tile leaves rank 1 none.
pub fn keySplitVis(vis: i64, cut: i64, rank: usize) i64 {
    return if (rank == 0) @min(vis, cut) else @max(vis - cut, 0);
}

/// Whether halves of n keys can select by topkKeysPruned and topkMerge: the kernels are there and the row prunes (an
/// unpruned row's dead tiles hold keys, not padding).
pub fn keySplitTakes(t: Tri, n: usize, k: usize) bool {
    const x = t.aux orelse return false;
    return x.topk_keys_tiles != null and x.topk_merge != null and k == tri_aux.topk_tiles_max_k and prunes(n, k);
}

/// topkSelectPruned's two steps over a rank's half of a row (n keys, columns from 0), but the k best keys themselves, int64
/// [R, k] into out: ascending columns, INT64_MIN past the live keys.
pub fn topkKeysPruned(t: Tri, keys: u64, ks: usize, tmax: u64, k: usize, out: u64, bufs: PrunedBufs, top: TopK, rows: usize, n: usize) !void {
    if (!keySplitTakes(t, n, k)) return error.NoKeySplitKernels;
    const nt = tri.cdiv(n, tile);
    if (top.tiles and tileTakes(n, k)) {
        try topkRunFinish(t, tmax, nt, k, bufs.every, bufs.tpos, top, rows, nt);
    } else try topkSelect(t, tmax, nt, k, bufs.every, bufs.tpos, top, rows, nt);
    try topkKeysTiles(t, keys, ks, k, out, bufs, rows, n);
}

/// The k best keys of the tiles in bufs.tpos.
pub fn topkKeysTiles(t: Tri, keys: u64, ks: usize, k: usize, out: u64, bufs: PrunedBufs, rows: usize, n: usize) !void {
    const f = (t.aux orelse return error.NoKeySplitKernels).topk_keys_tiles orelse return error.NoKeySplitKernels;
    const a: tri_aux.TopkTilesArgs = .{ .keys = keys, .tpos = bufs.tpos, .vis = 0, .out = out, .ks = @intCast(ks), .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k) };
    try t.runHipBlock("aux.topk_keys_tiles", f, .{ u(rows), 1, 1 }, tri_aux.topk_tiles_block, a);
}

/// Both halves' lists (topkKeysPruned's: rank 0's lo, rank 1's hi) into the ids topkSelectPruned gives over the whole row:
/// hi's columns move up by cut [R] (keySplitCut) here and nowhere else; vis [R] is the whole row's.
pub fn topkMerge(t: Tri, lo: u64, hi: u64, cut: u64, vis: u64, k: usize, out: u64, rows: usize) !void {
    const f = (t.aux orelse return error.NoKeySplitKernels).topk_merge orelse return error.NoKeySplitKernels;
    std.debug.assert(k <= tri_aux.topk_tiles_max_k);
    const a: tri_aux.TopkMergeArgs = .{ .lo = lo, .hi = hi, .cut = cut, .vis = vis, .out = out, .rows = @intCast(rows), .k = @intCast(k) };
    try t.runHipBlock("aux.topk_merge", f, .{ u(rows), 1, 1 }, tri_aux.topk_tiles_block, a);
}

/// score_keys: fp32 scores [R, n] (contiguous) -> out [R, n] int64 keys; tmax: each 64-key tile's largest [R, cdiv(n, 64)].
pub fn scoreKeys(t: Tri, score: u64, tmax: ?u64, out: u64, rows: usize, n: usize) !void {
    try t.run("_score_keys", .{ u(rows), tri.cdiv(n, 1024), 1 }, &.{
        p("S", "*fp32", score), p("OUT", "*i64", out), int("n", n), p("TMAX", "*i64", tmax orelse out), int("nt", tri.cdiv(n, tile)),
    }, &.{ ci("BN", 1024), cb("HAS_TMAX", tmax != null), ci("TB", tile), t.pdlConst() });
}

// -- conformance with the recorded launches ----------------------------------------------------------------------

const Case = tri.Case;

/// config.json's index_topk: rounds.py's k (and index_keys' pruned_k) is min(index_topk, n).
const index_topk = 512;

/// The recorded key cache: FP4 codes [N, ID/2] with their scales, or bf16 rows [N, ID].
fn caseK(c: Case) IndexK {
    if (2 * c.dim("K", 1) == c.dim("Q", 2)) return .{ .fp4 = .{ .codes = c.ptr("K"), .scales = c.ptr("KS") } };
    return .{ .bf16 = c.ptr("K") };
}

/// A launch of a decode round (rounds.py passes the pool's per-row bases), not of the prompt forward (attention_k: none).
fn inRound(c: Case) bool {
    return std.mem.startsWith(u8, c.v.get("phase").?.string, "round:");
}

/// A recorded int argument, passed or folded by Triton (the value 1) into a constexpr.
fn num(c: Case, name: []const u8) usize {
    return @intCast(if (c.hasConst(name)) c.constInt(name) else c.int(name));
}

/// The tests' torch top-k: nothing (no Triton launch to check).
fn noTopK(_: ?*anyopaque, _: Tri, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64) anyerror!void {}

test "index_score and index_keys launch _index_score as recorded" {
    try tri.conform("_index_score", struct {
        fn call(t: Tri, c: Case) !void {
            const rows = c.dim("Q", 0);
            const n = c.dim("OUT", 1);
            const keys = c.constInt("KEYS") != 0;
            const tmax: ?u64 = if (c.constInt("HAS_TMAX") != 0) c.ptr("TMAX") else null;
            const base: ?u64 = if (inRound(c)) c.ptr("KB") else null;
            if (keys and inRound(c)) {
                // rounds.py's index_keys: a pool mask is [R, blocks] (vis [R] stands in without one)
                const cand: ?Cand = if (c.rank("CAND") == 2) .{ .mask = c.ptr("CAND"), .stride = c.stride("CAND", 0) } else null;
                return indexKeys(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), n, base, cand, @intCast(c.constInt("CB")), tmax, @min(index_topk, n), c.ptr("OUT"), rows, c.dim("Q", 1), c.dim("Q", 2));
            }
            try indexScore(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), n, c.ptr("OUT"), base, keys, tmax, false, rows, c.dim("Q", 1), c.dim("Q", 2));
        }
    }.call);
}

test "index_score (prompt chunks) launches _index_score_rows as recorded" {
    try tri.conform("_index_score_rows", struct {
        fn call(t: Tri, c: Case) !void {
            const tmax: ?u64 = if (c.constInt("HAS_TMAX") != 0) c.ptr("TMAX") else null;
            try indexScore(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), c.dim("OUT", 1), c.ptr("OUT"), null, c.constInt("KEYS") != 0, tmax, false, c.dim("Q", 0), c.dim("Q", 1), c.dim("Q", 2));
        }
    }.call);
}

test "index_keys_cand launches _index_score_cand as recorded" {
    try tri.conform("_index_score_cand", struct {
        fn call(t: Tri, c: Case) !void {
            const base: ?u64 = if (inRound(c)) c.ptr("KB") else null;
            try indexKeysCand(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), num(c, "n"), c.ptr("CBLK"), c.stride("CBLK", 0), c.dim("CBLK", 1), @intCast(c.constInt("CB")), base, c.ptr("OUT"), c.dim("Q", 0), c.dim("Q", 1), c.dim("Q", 2));
        }
    }.call);
}

test "topk_select (fused) launches _topk_sel as recorded" {
    try tri.conform("_topk_sel", struct {
        fn call(t: Tri, c: Case) !void {
            const top: TopK = .{ .top = 0x7e00_0000_0000, .run = noTopK };
            try topkSelect(t, c.ptr("KEYS"), c.stride("KEYS", 0), c.dim("OUT", 1), c.ptr("VIS"), c.ptr("OUT"), top, c.dim("KEYS", 0), c.dim("KEYS", 1));
        }
    }.call);
}

test "topk_select (torch's top-k) launches _topk_finish as recorded" {
    try tri.conform("_topk_finish", struct {
        fn call(t: Tri, c: Case) !void {
            // the keys are not in the launch (torch's top-k read them): a width past the fused selection's stands in
            const n = 2 * topk_fused_max;
            const top: TopK = .{ .top = c.ptr("TOP"), .run = noTopK };
            try topkSelect(t, 0x7e00_0000_0000, n, c.dim("TOP", 1), c.ptr("VIS"), c.ptr("OUT"), top, c.dim("TOP", 0), n);
        }
    }.call);
}

test "topk_select_pruned launches _gather_tiles as recorded" {
    try tri.conform("_gather_tiles", struct {
        fn call(t: Tri, c: Case) !void {
            const bufs: PrunedBufs = .{ .tpos = c.ptr("TPOS"), .cand = c.ptr("OUT"), .every = 0x7e00_0000_0000 };
            const top: TopK = .{ .top = 0x7e00_0000_0100, .run = noTopK };
            try topkSelectPruned(t, c.ptr("KEYS"), c.stride("KEYS", 0), 0x7e00_0000_0200, c.dim("TPOS", 1), 0x7e00_0000_0300, 0x7e00_0000_0400, bufs, top, c.dim("KEYS", 0), c.dim("KEYS", 1));
        }
    }.call);
}

test "TF_DS_INDEX_TILE_SELECT: 2,048 and 4,096 tiles leave _topk_sel, with the 8,192-tile launches' arguments; the rest stays" {
    const F = struct {
        var calls: [4][7]u64 = undefined;
        var n: usize = 0;
        fn run(_: ?*anyopaque, _: Tri, keys: u64, ks: usize, rows: usize, nk: usize, k: usize, top: u64) anyerror!void {
            calls[n] = .{ keys, ks, rows, nk, k, top, 0 };
            n += 1;
        }
    };
    const f: gpu.Function = undefined; // a logging Tri launches nothing
    const bufs: PrunedBufs = .{ .tpos = 0x1000, .cand = 0x2000, .every = 0x3000 };
    // the keys a row at each context: 64K, 128K, 256K, 512K, and the cap that is no power of two (ratios 1 and 2)
    for ([_]usize{ 4096, 32768, 65536, 131072, 262144, 524288, 524264, 1048527 }) |n| for ([_]bool{ false, true }) |fused| for (1..17) |rows| {
        const aux: tri_aux.Aux = .{ .topk_i64_tiles = if (fused) f else null };
        var logs: [2]tri.Log = undefined;
        var got: [2][4][7]u64 = undefined;
        var ns: [2]usize = undefined;
        for (&logs, [_]bool{ false, true }, 0..) |*l, on, i| {
            l.* = .{ .gpa = std.testing.allocator };
            F.n = 0;
            const t: Tri = .{ .log = l, .aux = &aux };
            try topkSelectPruned(t, 0x4000, n, 0x5000, 512, 0x6000, 0x7000, bufs, .{ .top = 0x8000, .run = F.run, .tiles = on }, rows, n);
            got[i] = F.calls;
            ns[i] = F.n;
        }
        defer for (&logs) |*l| l.deinit();
        const off = logs[0].items.items;
        const on = logs[1].items.items;
        const takes = n == 131072 or n == 262144;
        try std.testing.expectEqual(takes, tileTakes(n, 512));
        try std.testing.expectEqual(off.len, on.len);
        try std.testing.expectEqual(ns[0] + @intFromBool(takes), ns[1]);
        const nt = tri.cdiv(n, tile);
        if (takes) {
            try std.testing.expectEqualStrings("_topk_sel", off[0].name);
            try std.testing.expectEqualStrings("_topk_finish", on[0].name);
            try std.testing.expectEqual([7]u64{ 0x5000, nt, rows, nt, 512, 0x8000, 0 }, got[1][0]);
            // the launch a wider row's selection makes already: the same variant
            var wide: tri.Log = .{ .gpa = std.testing.allocator };
            defer wide.deinit();
            try topkSelectPruned(.{ .log = &wide, .aux = &aux }, 0x4000, 524288, 0x5000, 512, 0x6000, 0x7000, bufs, .{ .top = 0x8000, .run = F.run }, rows, 524288);
            try std.testing.expectEqualDeep(wide.items.items[0].args, on[0].args);
            try std.testing.expectEqualDeep(wide.items.items[0].consts, on[0].consts);
            try std.testing.expectEqual(wide.items.items[0].grid, on[0].grid);
        }
        // everything else launches as before
        for (off[@intFromBool(takes)..], on[@intFromBool(takes)..]) |a, b| {
            try std.testing.expectEqualStrings(a.name, b.name);
            try std.testing.expectEqual(a.grid, b.grid);
            try std.testing.expectEqualDeep(a.args, b.args);
        }
    };
}

test "a row's cut for a selection split by keys: a tile's edge, both halves within half a bucket, every key once" {
    for ([_]i64{ 131072, 262144, 524288 }) |n| {
        var v: i64 = 0;
        while (v <= n) : (v += if (v < 2000 or v > n - 2000 or @abs(v - @divExact(n, 2)) < 2000) 1 else 997) {
            const cut = keySplitCut(v);
            const lo = keySplitVis(v, cut, 0);
            const hi = keySplitVis(v, cut, 1);
            try std.testing.expect(@mod(cut, tile) == 0 and cut >= 0 and cut <= @divExact(n, 2) and lo >= 0 and hi >= 0 and hi <= @divExact(n, 2));
            try std.testing.expect(lo + hi == v and (hi == 0 or lo == cut) and lo - hi <= 2 * tile);
        }
    }
}

test "topkKeysPruned and topkMerge: today's tile choice at the half's width, then the two kernels; refused without them" {
    const F = struct {
        fn run(_: ?*anyopaque, _: Tri, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64) anyerror!void {}
    };
    const f: gpu.Function = undefined; // a logging Tri launches nothing
    const aux: tri_aux.Aux = .{ .topk_i64_tiles = f, .topk_keys_tiles = f, .topk_merge = f };
    const bufs: PrunedBufs = .{ .tpos = 0x1000, .cand = 0, .every = 0x3000 };
    for ([_]usize{ 65536, 131072, 262144 }) |h| for ([_]bool{ false, true }) |tiles| for (1..17) |rows| {
        var logs: [2]tri.Log = .{ .{ .gpa = std.testing.allocator }, .{ .gpa = std.testing.allocator } };
        defer for (&logs) |*l| l.deinit();
        const top: TopK = .{ .top = 0x8000, .run = F.run, .tiles = tiles };
        const t: Tri = .{ .log = &logs[0], .aux = &aux };
        try std.testing.expect(keySplitTakes(t, h, 512));
        try topkKeysPruned(t, 0x4000, h, 0x5000, 512, 0x7000, bufs, top, rows, h);
        try topkMerge(t, 0x7000, 0x9000, 0xa000, 0xb000, 512, 0xc000, rows);
        try topkSelectPruned(.{ .log = &logs[1], .aux = &aux }, 0x4000, h, 0x5000, 512, 0x6000, 0x7000, bufs, top, rows, h);
        const a = logs[0].items.items;
        const b = logs[1].items.items;
        try std.testing.expect(a.len == 3 and b.len == 2);
        try std.testing.expectEqualStrings(b[0].name, a[0].name);
        try std.testing.expectEqualDeep(b[0].args, a[0].args);
        try std.testing.expectEqualStrings("aux.topk_keys_tiles", a[1].name);
        try std.testing.expectEqual([3]u32{ @intCast(rows), 1, 1 }, a[1].grid);
        var want = logs[1].hipArgs(tri_aux.TopkTilesArgs, 1);
        want.vis = 0;
        try std.testing.expectEqual(want, logs[0].hipArgs(tri_aux.TopkTilesArgs, 1));
        try std.testing.expectEqualStrings("aux.topk_merge", a[2].name);
        try std.testing.expectEqual(tri_aux.TopkMergeArgs{ .lo = 0x7000, .hi = 0x9000, .cut = 0xa000, .vis = 0xb000, .out = 0xc000, .rows = @intCast(rows), .k = 512 }, logs[0].hipArgs(tri_aux.TopkMergeArgs, 2));
    };
    // rows whose halves do not prune, another k, a kit without the kernels
    const t: Tri = .{ .aux = &aux };
    try std.testing.expect(!keySplitTakes(t, 32768, 512) and !keySplitTakes(t, 65536, 256));
    const old: tri_aux.Aux = .{ .topk_i64_tiles = f };
    try std.testing.expect(!keySplitTakes(.{ .aux = &old }, 65536, 512));
    try std.testing.expectError(error.NoKeySplitKernels, topkKeysPruned(.{ .aux = &old }, 0x4000, 65536, 0x5000, 512, 0x7000, bufs, .{ .top = 0x8000, .run = F.run }, 4, 65536));
    try std.testing.expectError(error.NoKeySplitKernels, topkMerge(.{ .aux = &old }, 0x7000, 0x9000, 0xa000, 0xb000, 512, 0xc000, 4));
}

test "score_keys launches _score_keys as recorded" {
    try tri.conform("_score_keys", struct {
        fn call(t: Tri, c: Case) !void {
            const tmax: ?u64 = if (c.constInt("HAS_TMAX") != 0) c.ptr("TMAX") else null;
            try scoreKeys(t, c.ptr("S"), tmax, c.ptr("OUT"), c.dim("S", 0), c.dim("S", 1));
        }
    }.call);
}

test "aux.index_rows takes the scores without a base at any row count, and leaves the rest to Triton" {
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const f: gpu.Function = undefined; // a logging Tri launches nothing
    const aux: tri_aux.Aux = .{ .index = f };
    const t: Tri = .{ .log = &log, .aux = &aux };
    const k: IndexK = .{ .fp4 = .{ .codes = 0x200, .scales = 0x300 } };
    // a prompt chunk's keys and tile maxima; a small chunk's scores
    try indexScore(t, 0x100, k, 0x400, 0x500, 8192, 0x600, null, true, 0x700, false, 2048, 32, 128);
    try indexScore(t, 0x100, k, 0x400, 0x500, 300, 0x600, null, false, null, false, 4, 32, 128);
    // a round's (a base), bf16 keys, other head shapes: Triton
    try indexScore(t, 0x100, k, 0x400, 0x500, 300, 0x600, 0x800, false, null, false, 4, 32, 128);
    try indexScore(t, 0x100, .{ .bf16 = 0x200 }, 0x400, 0x500, 8192, 0x600, null, true, 0x700, false, 2048, 32, 128);
    try indexScore(t, 0x100, k, 0x400, 0x500, 8192, 0x600, null, true, 0x700, false, 2048, 64, 128);
    const it = log.items.items;
    try std.testing.expectEqual(@as(usize, 5), it.len);
    try std.testing.expectEqualStrings("aux.index_rows", it[0].name);
    try std.testing.expectEqual(tri_aux.indexGrid(2048, 128), it[0].grid);
    const a = log.hipArgs(tri_aux.IndexArgs, 0);
    try std.testing.expect(a.flags == 3 and a.tmax == 0x700 and a.n == 8192 and a.nt == 128 and a.rows == 2048 and a.k == 0x200 and a.ks == 0x300);
    try std.testing.expectEqualStrings("aux.index_rows", it[1].name);
    const b = log.hipArgs(tri_aux.IndexArgs, 1);
    try std.testing.expect(b.flags == 0 and b.tmax == 0x600 and b.nt == 5);
    try std.testing.expectEqualStrings("_index_score", it[2].name);
    try std.testing.expectEqualStrings("_index_score_rows", it[3].name);
    try std.testing.expectEqualStrings("_index_score_rows", it[4].name);
}

fn testVariant(name: []const u8, _: []const aot.Arg, consts: []const aot.Const) ?[]const u8 {
    if (!std.mem.eql(u8, name, "_index_score")) return null;
    // two of the kit's variants with different sides: keys' and scores'
    for (consts) |c| if (std.mem.eql(u8, c.name, "KEYS")) return if (c.int.? != 0)
        "5c6113a3773f4480b662656be757dcdbcf95c7cc730de6613c88ab4b08b0d560"
    else
        "f4c422302b6630d993bc73417183c71469576cfe10adf8a20bfc76f168cafebd";
    return null;
}

fn noVariant(_: []const u8, _: []const aot.Arg, _: []const aot.Const) ?[]const u8 {
    return "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
}

test "TF_DS_INDEX_DEC_ROWS: 2 to 16, 4 when unset or empty" {
    try std.testing.expectEqual(@as(usize, 4), try decRowsSetting(null));
    try std.testing.expectEqual(@as(usize, 4), try decRowsSetting(""));
    for ([_]usize{ 2, 3, 16 }, [_][]const u8{ "2", "3", "16" }) |n, v| try std.testing.expectEqual(n, try decRowsSetting(v));
    for ([_][]const u8{ "0", "1", "17", "x", " 4" }) |v| try std.testing.expectError(error.BadSetting, decRowsSetting(v));
}

test "the fma side table: every entry reads back, an unknown variant has none" {
    const v = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fma_sides, .{});
    defer v.deinit();
    const t = v.value.object.get("_index_score").?.object;
    try std.testing.expect(t.count() > 0);
    var it = t.iterator();
    while (it.next()) |en| try std.testing.expectEqual(try std.fmt.parseInt(u8, en.value_ptr.string[2..], 16), fmaSides(en.key_ptr.*).?);
    try std.testing.expect(fmaSides(noVariant("", &.{}, &.{}).?) == null and fmaSides("") == null and fmaSides("_index_score") == null);
}

test "aux.index_dec takes a round's keys and scores from its least rows and keys on, Triton everything else" {
    const f: gpu.Function = undefined; // a logging Tri launches nothing
    const k: IndexK = .{ .fp4 = .{ .codes = 0x200, .scales = 0x300 } };
    for ([_]usize{ 0, 2, 3, 4, 16 }) |least| for (1..18) |rows| for ([_]usize{ 4096, 8192, 65536, 524264 }) |n| {
        var log: tri.Log = .{ .gpa = std.testing.allocator, .hash_hook = testVariant };
        defer log.deinit();
        const bound = tri.decode_rows;
        tri.decode_rows = 48;
        defer tri.decode_rows = bound;
        const aux: tri_aux.Aux = .{ .index = f, .index_dec = f, .index_dec_rows = least };
        const t: Tri = .{ .log = &log, .aux = &aux };
        try indexKeys(t, 0x100, k, 0x400, 0x500, n, 0x800, null, 8, 0x700, 512, 0xa00, rows, 32, 128);
        try indexScore(t, 0x100, k, 0x400, 0x500, n, 0x600, 0x800, false, null, false, rows, 32, 128);
        // never: a candidate mask, the pool's blocks, bf16 keys, no base, another head shape
        try indexKeys(t, 0x100, k, 0x400, 0x500, n, 0x800, .{ .mask = 0x900, .stride = n / 8 }, 8, 0x700, 512, 0xa00, rows, 32, 128);
        try indexKeysCand(t, 0x100, k, 0x400, 0x500, n, 0xb00, 2048, 2048, 8, 0x800, 0xa00, rows, 32, 128);
        try indexKeys(t, 0x100, .{ .bf16 = 0x200 }, 0x400, 0x500, n, 0x800, null, 8, 0x700, 512, 0xa00, rows, 32, 128);
        try indexKeys(t, 0x100, k, 0x400, 0x500, n, null, null, 8, 0x700, 512, 0xa00, rows, 32, 128);
        try indexScore(t, 0x100, k, 0x400, 0x500, n, 0x600, 0x800, false, null, false, rows, 64, 128);
        const it = log.items.items;
        try std.testing.expectEqual(@as(usize, 7), it.len);
        for (it[2..]) |x| try std.testing.expect(std.mem.startsWith(u8, x.name, "_index_score"));
        const on = least != 0 and rows >= least and rows <= 16 and n >= 8192;
        for (it[0..2]) |x| try std.testing.expectEqualStrings(if (on) "aux.index_dec" else "_index_score", x.name);
        if (!on) continue;
        const nt = tri.cdiv(n, 64);
        for (it[0..2]) |x| try std.testing.expect(std.meta.eql(x.grid, tri_aux.indexGrid(rows, nt)) and x.block == 256);
        const a = log.hipArgs(tri_aux.DecIndexArgs, 0);
        const pad: i32 = if (n > 32768) tri_aux.dec_dead_pad else 0; // more tiles than the 512 best
        try std.testing.expectEqualDeep(tri_aux.DecIndexArgs{ .q = 0x100, .k = 0x200, .ks = 0x300, .w = 0x400, .vis = 0x500, .base = 0x800, .out = 0xa00, .tmax = 0x700, .cand = 0x500, .cblk = 0x500, .rows = @intCast(rows), .n = @intCast(n), .nt = @intCast(nt), .flags = 0x5000 | 35 | pad }, a);
        const b = log.hipArgs(tri_aux.DecIndexArgs, 1);
        try std.testing.expectEqualDeep(tri_aux.DecIndexArgs{ .q = 0x100, .k = 0x200, .ks = 0x300, .w = 0x400, .vis = 0x500, .base = 0x800, .out = 0x600, .tmax = 0x600, .cand = 0x500, .cblk = 0x500, .rows = @intCast(rows), .n = @intCast(n), .nt = @intCast(nt), .flags = 0x5500 | 32 }, b);
    };
}

test "aux.index_dec: a Triton variant the side table lacks stays Triton's" {
    const f: gpu.Function = undefined;
    const k: IndexK = .{ .fp4 = .{ .codes = 0x200, .scales = 0x300 } };
    try std.testing.expect(decKnows(testVariant("_index_score", &.{}, &.{cb("KEYS", true)}).?) and !decKnows(noVariant("", &.{}, &.{}).?));
    for ([_]?tri.VariantHashHook{ null, noVariant }) |hook| {
        var log: tri.Log = .{ .gpa = std.testing.allocator, .hash_hook = hook };
        defer log.deinit();
        const aux: tri_aux.Aux = .{ .index_dec = f, .index_dec_rows = 4 };
        const t: Tri = .{ .log = &log, .aux = &aux };
        try indexKeys(t, 0x100, k, 0x400, 0x500, 65536, 0x800, null, 8, 0x700, 512, 0xa00, 8, 32, 128);
        try indexScore(t, 0x100, k, 0x400, 0x500, 65536, 0x600, 0x800, false, null, false, 8, 32, 128);
        try std.testing.expectEqual(@as(usize, 2), log.items.items.len);
        for (log.items.items) |x| try std.testing.expectEqualStrings("_index_score", x.name);
    }
}
