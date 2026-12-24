//! TF_DS_INDEX_SPLIT_KEYS: an index layer of a decode round split between the two ranks by keys, not rows. Each rank
//! scores its part of every row's visible keys and keeps its 512 best (score bits above, inverted column below); the
//! ranks exchange them, and the 512 best of the two lists are the full selection's: every key is unique, and the order
//! inside a part does not change when one constant is added to its columns. This file is the arithmetic of the cut.
const std = @import("std");
const tri_index = @import("tri_index.zig");

/// The indexer's key tile. A cut inside a tile would give rank 0 dead keys whose columns are visible in
/// the whole row, and rank 1 keys at other positions of a tile, whose score's rounding order may differ.
pub const tile = tri_index.tile;
/// The rows and the keys a row (a layer's part of the context bucket) that split by keys; else the row split. At 2 rows
/// the row split is as fast. Under 131,072 keys a part is at most 512 tiles, whose selection takes other kernels
/// than the full row's. A row that is no power of two (a context cap's bucket: 524,263 keys) keeps the row split too:
/// Triton's scoring variant for a count off a multiple of 16 rounds another product first (fixtures/index_fma_sides.json:
/// 0x00, not 0x55), so a part of whole tiles would not give its bits. Over 262,144 keys (the last bucket of
/// a context cap of 1,048,576) the row split again: no test covers that width.
pub const min_rows = 3;
pub const max_rows = 16; // aux.topk_merge's and aux.index_dec's most
pub const min_keys = 128 << 10;
pub const max_keys = 256 << 10;

/// Whether rounds of `rows` rows split index layers of `nb` keys a row by keys: the same answer on both ranks, from the
/// rows and the bucket (round.Graphs.Key's fields).
pub fn takes(rows: usize, nb: usize) bool {
    return rows >= min_rows and rows <= max_rows and nb >= min_keys and nb <= max_keys and std.math.isPowerOfTwo(nb);
}

/// The visible keys of a row whose stream's deepest row in the round sees `deepest` that rank 0 scores: half, on a tile
/// edge. One cut a stream, not a row: aux.index_dec loads a tile once for the rows that share its first pool row.
pub fn cut(deepest: usize) usize {
    return @intCast(tri_index.keySplitCut(@intCast(deepest)));
}

/// The keys a row either part is scored over, in a round of `nb` keys a row: no part of a row is larger.
pub fn width(nb: usize) usize {
    return cut(nb);
}

/// Rank `rank`'s part of a row: its first column, and how many of its keys the row sees (none: a dead row).
pub const Part = struct { first: usize, vis: usize };

pub fn part(vis: usize, at: usize, rank: usize) Part {
    return .{ .first = if (rank == 0) 0 else at, .vis = @intCast(tri_index.keySplitVis(@intCast(vis), @intCast(at), rank)) };
}

/// Every row's part on `rank`, from its stream's first pool row (base) and visible keys: the pool row its columns start
/// at, the visible keys from there, and the row's cut (the same on both ranks: the merge's).
pub fn parts(rank: usize, base: []const i64, vis: []const i64, base_out: []i64, vis_out: []i64, cut_out: []i64) void {
    for (base, vis, base_out, vis_out, cut_out) |b, v, *bo, *vo, *co| {
        var deepest: i64 = 0;
        for (base, vis) |b2, v2| if (b2 == b) {
            deepest = @max(deepest, v2);
        };
        const at = cut(@intCast(deepest));
        const p = part(@intCast(v), at, rank);
        bo.* = b + @as(i64, @intCast(p.first));
        vo.* = @intCast(p.vis);
        co.* = @intCast(at);
    }
}

test "which rounds split by keys" {
    for (0..49) |rows| for ([_]usize{ 512, 65536, 131071, 131072, 150000, 262144, 524263, 524288 }) |nb| {
        // (524,263 and 524,288: context caps of 1,048,527 and 1,048,576 at ratio 2)
        const on = rows >= 3 and rows <= 16 and (nb == 131072 or nb == 262144);
        if (on) try std.testing.expect(width(nb) == nb / 2);
        try std.testing.expectEqual(on, takes(rows, nb));
    };
}

test "the parts of every visible count: whole tiles below the cut, both within the width, nothing lost" {
    for ([_]usize{ 131072, 262144, 524263, 524288 }) |nb| {
        const w = width(nb);
        try std.testing.expect(w % tile == 0 and w >= nb / 2 and w < nb / 2 + tile + 1);
        // every count near a tile edge, a half's edge and the ends
        for ([_]usize{ 0, 64, 128, 1024, 32768, 65536, nb / 2, nb - 64, nb }) |mid| for (0..200) |i| {
            const v = (mid + i) -| 100;
            if (v > nb) continue;
            const at = cut(v);
            const a = part(v, at, 0);
            const b = part(v, at, 1);
            try std.testing.expect(at % tile == 0 and a.first == 0 and b.first == at);
            try std.testing.expectEqual(v, a.vis + b.vis);
            try std.testing.expect(a.vis <= w and b.vis <= w and at <= w);
            // rank 0 sees no dead key below the cut unless rank 1 sees nothing
            if (b.vis > 0) try std.testing.expectEqual(at, a.vis);
            // the larger part is at most a tile and a half over the smaller, from two tiles on
            if (v >= 2 * tile) try std.testing.expect(a.vis - b.vis <= 2 * tile);
        };
    }
}

test "a stream's rows share one cut, whatever the other streams' depths and the rows' order" {
    // a long stream (pool row 5,000), one shorter than a tile, one whose deepest row is one past a tile edge
    const base = [_]i64{ 5000, 5000, 900000, 5000, 900000, 700000, 700000 };
    const vis = [_]i64{ 200000, 200001, 7, 200003, 9, 128, 129 };
    var out: [2][3][7]i64 = undefined;
    for (&out, 0..) |*o, rank| parts(rank, &base, &vis, &o[0], &o[1], &o[2]);
    for (0..7) |r| {
        try std.testing.expectEqual(vis[r], out[0][1][r] + out[1][1][r]);
        try std.testing.expect(out[0][0][r] == base[r] and out[0][2][r] == out[1][2][r]);
        try std.testing.expectEqual(out[1][2][r], out[1][0][r] - base[r]);
        try std.testing.expectEqual(@as(i64, 0), @mod(out[1][2][r], tile));
        for (0..7) |q| if (base[q] == base[r]) try std.testing.expectEqual(out[1][0][q], out[1][0][r]);
    }
    try std.testing.expectEqual(@as(i64, @intCast(cut(200003))), out[1][2][0]);
    try std.testing.expectEqual(@as(i64, 0), out[1][1][2]); // the short stream: all on rank 0
    try std.testing.expectEqual(@as(i64, 0), out[1][1][5]); // 128 keys under a cut of 128
    try std.testing.expectEqual(@as(i64, 1), out[1][1][6]);
}

/// The key of `score` at column c (_index_score's KEYS).
fn key(score: u32, c: usize) i64 {
    return @as(i64, score) << 32 | @as(i64, 0xffffffff - @as(i64, @intCast(c)));
}

const pad = std.math.minInt(i64);
const dead: i64 = @as(i64, @as(i32, @bitCast(@as(u32, 0xff800000) ^ 0x7fffffff))) << 32; // -inf's bits, column 0xffffffff

/// The ids topk_select gives of a row's keys: the k largest, ascending, -1 past vis (last).
fn select(keys: []i64, k: usize, vis: usize, out: []i64) void {
    std.mem.sort(i64, keys, {}, std.sort.desc(i64));
    for (out, 0..) |*o, j| {
        o.* = if (j < k and j < keys.len) 0xffffffff - (keys[j] & 0xffffffff) else 0xffffffff;
    }
    std.mem.sort(i64, out, {}, std.sort.asc(i64));
    for (out) |*o| if (o.* >= vis) {
        o.* = -1;
    };
}

/// A part's keys as a rank scores them: live tiles' columns from `first`, past the visible -inf, dead tiles padding.
fn scored(score: *const fn (usize) u32, p: Part, w: usize, out: []i64) void {
    for (out[0..w], 0..) |*o, t| {
        o.* = if (t / tile * tile >= p.vis) pad else if (t < p.vis) key(score(p.first + t), t) else dead | @as(i64, 0xffffffff - @as(i64, @intCast(t)));
    }
}

test "the best of the two parts' best are the full row's, ties and short rows in it" {
    const F = struct {
        fn tied(_: usize) u32 {
            return 0x3f800000;
        }
        fn few(c: usize) u32 {
            return 0x3f800000 + @as(u32, @intCast(c *% 2654435761 >> 7 & 3));
        }
        fn any(c: usize) u32 {
            return @truncate((c *% 0x9e3779b97f4a7c15 >> 34) & 0x3fffffff);
        }
        fn up(c: usize) u32 {
            return @intCast(c);
        }
    };
    const gpa = std.testing.allocator;
    const k = 512;
    const nb = 4096; // (the arithmetic does not depend on the width; the kernels' own sizes run in the GPU test)
    const w = width(nb);
    const full = try gpa.alloc(i64, nb);
    defer gpa.free(full);
    const half = try gpa.alloc(i64, w);
    defer gpa.free(half);
    for ([_]*const fn (usize) u32{ F.tied, F.few, F.any, F.up }) |score| {
        for ([_]usize{ 0, 1, 2, 63, 64, 65, 127, 128, 129, 191, 192, 193, 511, 512, 513, 1023, 1024, 1025, 1151, 1152, 1153, 4031, 4032, 4095, 4096 }) |v| {
            // the row's own cut, and its stream's when a deeper row sets it (a round's rows are at most 47 apart)
            for ([_]usize{ 0, 1, 47 }) |more| {
                if (v + more > nb) continue;
                scored(score, .{ .first = 0, .vis = v }, nb, full);
                var want: [k]i64 = undefined;
                select(full, k, v, &want);
                var both: [2 * k]i64 = undefined;
                for (0..2) |rank| {
                    const p = part(v, cut(v + more), rank);
                    scored(score, p, w, half);
                    std.mem.sort(i64, half, {}, std.sort.desc(i64));
                    // the part's columns into the row's; padding names no column and keeps its value
                    for (both[rank * k ..][0..k], half[0..k]) |*o, x| o.* = if (x == pad) pad else x - @as(i64, @intCast(p.first));
                }
                var got: [k]i64 = undefined;
                select(&both, k, v, &got);
                try std.testing.expectEqualSlices(i64, &want, &got);
            }
        }
    }
}

test "a shared round of one long and one short stream: both ranks' parts of every row merge into the row's own selection" {
    const F = struct {
        // a key's score is its pool row's: a part that started at a wrong pool row would pick other ids
        var first: usize = 0;
        fn any(c: usize) u32 {
            return @truncate(((first + c) *% 0x9e3779b97f4a7c15 >> 37) & 0xffff);
        }
    };
    const gpa = std.testing.allocator;
    const k = 512;
    const nb = 8192; // the bucket is the long stream's
    const w = width(nb);
    const full = try gpa.alloc(i64, nb);
    defer gpa.free(full);
    const half = try gpa.alloc(i64, w);
    defer gpa.free(half);
    // the short one: empty, under a tile, one whose half is under 512 keys (dead keys below the cut must not count), longer
    for ([_]i64{ 0, 5, 90, 700, 1000, 2900 }) |short| for ([_]bool{ false, true }) |short_first| {
        const long_rows = [_]i64{ 8001, 8001, 8002 };
        const short_rows = [_]i64{ short, short + 1, short + 1 };
        var base: [6]i64 = undefined;
        var vis: [6]i64 = undefined;
        const at: [2]usize = if (short_first) .{ 3, 0 } else .{ 0, 3 };
        for (0..3) |i| {
            base[at[0] + i] = 20000;
            vis[at[0] + i] = long_rows[i];
            base[at[1] + i] = 640; // (its stream lies before the long one's in the pool)
            vis[at[1] + i] = short_rows[i];
        }
        var pb: [2][6]i64 = undefined;
        var pv: [2][6]i64 = undefined;
        var pc: [2][6]i64 = undefined;
        for (0..2) |rank| parts(rank, &base, &vis, &pb[rank], &pv[rank], &pc[rank]);
        try std.testing.expectEqualSlices(i64, &pc[0], &pc[1]);
        for (0..6) |r| {
            F.first = @intCast(base[r]);
            scored(F.any, .{ .first = 0, .vis = @intCast(vis[r]) }, nb, full);
            var want: [k]i64 = undefined;
            select(full, k, @intCast(vis[r]), &want);
            var both: [2 * k]i64 = undefined;
            for (0..2) |rank| {
                try std.testing.expect(pv[rank][r] >= 0 and pv[rank][r] <= w);
                F.first = @intCast(pb[rank][r]);
                scored(F.any, .{ .first = 0, .vis = @intCast(pv[rank][r]) }, w, half);
                std.mem.sort(i64, half, {}, std.sort.desc(i64));
                for (both[rank * k ..][0..k], half[0..k]) |*o, x| o.* = if (x == pad or rank == 0) x else x - pc[rank][r];
            }
            var got: [k]i64 = undefined;
            select(&both, k, @intCast(vis[r]), &got);
            try std.testing.expectEqualSlices(i64, &want, &got);
        }
    };
}

test "rows of 0, 1, 63, 64 and 65 visible keys on both ranks: rank 1 sees none before the 65th, and the merge is the row's" {
    const F = struct {
        fn any(c: usize) u32 {
            return @truncate((c *% 0x9e3779b97f4a7c15 >> 37) & 0xffff);
        }
    };
    const k = 512;
    const nb = 2048;
    const w = comptime width(nb);
    const vis = [_]i64{ 0, 1, 63, 64, 65 };
    // streams of their own, then rows of one stream, whose deepest sets the cut
    for ([_][5]i64{ .{ 0, 4096, 8192, 12288, 16384 }, @splat(4096) }, 0..) |base, shared| {
        var pb: [2][5]i64 = undefined;
        var pv: [2][5]i64 = undefined;
        var pc: [2][5]i64 = undefined;
        for (0..2) |rank| parts(rank, &base, &vis, &pb[rank], &pv[rank], &pc[rank]);
        const cuts: [5]i64 = if (shared == 1) @splat(64) else .{ 0, 64, 64, 64, 64 };
        try std.testing.expectEqualSlices(i64, &cuts, &pc[0]);
        try std.testing.expectEqualSlices(i64, &cuts, &pc[1]);
        try std.testing.expectEqualSlices(i64, &.{ 0, 1, 63, 64, 64 }, &pv[0]);
        try std.testing.expectEqualSlices(i64, &.{ 0, 0, 0, 0, 1 }, &pv[1]);
        for (0..5) |r| {
            try std.testing.expect(pb[0][r] == base[r] and pb[1][r] == base[r] + cuts[r]);
            var both: [2 * k]i64 = undefined;
            for (0..2) |rank| {
                var half: [w]i64 = undefined;
                scored(F.any, .{ .first = @intCast(pb[rank][r] - base[r]), .vis = @intCast(pv[rank][r]) }, w, &half);
                std.mem.sort(i64, &half, {}, std.sort.desc(i64));
                for (both[rank * k ..][0..k], half[0..k]) |*o, x| o.* = if (x == pad or rank == 0) x else x - pc[rank][r];
                if (pv[rank][r] == 0) try std.testing.expect(std.mem.allEqual(i64, both[rank * k ..][0..k], pad)); // padding, never offset
            }
            var got: [k]i64 = undefined;
            select(&both, k, @intCast(vis[r]), &got);
            // fewer keys than are picked: every visible column, then -1
            for (got, 0..) |id, j| try std.testing.expectEqual(if (j < vis[r]) @as(i64, @intCast(j)) else -1, id);
        }
    }
}
