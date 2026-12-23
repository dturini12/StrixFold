//! Shared rows by landing probability and forward costs between timed widths (Python allocate.py, extend_costs).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Table = @import("table.zig").Table;

pub const Cost = struct { width: u32, ms: f64 };

/// Draft prefixes per stream with the most expected tokens a ms; fixed rows always run. Caller frees.
pub fn allocate(gpa: Allocator, fixed: []const u32, probs: []const []const f64, costs: *const Table, overhead_ms: f64, max_rows: u64) ![]u32 {
    return allocatePriced(gpa, fixed, probs, costs, overhead_ms, max_rows, null);
}

/// The long-run rate's weight in the price of a ms, the rest this round's own best ratio (RATE_BLEND). The whole price
/// (1) gains a little more with the right rate and loses with one 20 % off; at a half neither error loses.
const long_run_share = 0.5;

/// As `allocate`; given the rounds' long-run tokens a ms, the prefixes with the most expected tokens past the price of
/// the round's ms. The best ratio alone stops early in a good round and drafts on in a poor one.
pub fn allocatePriced(gpa: Allocator, fixed: []const u32, probs: []const []const f64, costs: *const Table, overhead_ms: f64, max_rows: u64, long_run: ?f64) ![]u32 {
    const counts = try gpa.alloc(u32, probs.len);
    defer gpa.free(counts);
    const best_counts = try gpa.alloc(u32, probs.len);
    const own = walk(fixed, probs, costs, overhead_ms, max_rows, null, counts, best_counts);
    if (long_run) |r| if (!costs.empty() and own > 0) {
        _ = walk(fixed, probs, costs, overhead_ms, max_rows, (1 - long_run_share) * own + long_run_share * r, counts, best_counts);
    };
    return best_counts;
}

/// Walks the likeliest prefixes a row at a time, leaves the best round's in `best_counts` and returns its worth.
fn walk(fixed: []const u32, probs: []const []const f64, costs: *const Table, overhead_ms: f64, max_rows: u64, price: ?f64, counts: []u32, best_counts: []u32) f64 {
    @memset(counts, 0);
    @memset(best_counts, 0);
    var rows: u64 = 0;
    for (fixed) |f| rows += f;
    var expected: f64 = @floatFromInt(rows);
    const timed = !costs.empty();
    var best = worth(costs, timed, rows, expected, overhead_ms, price);
    while (rows < max_rows) {
        // the likeliest next node, ties to the lowest stream (Python's heapq of (-p, stream))
        var pick: ?usize = null;
        var pick_p: f64 = 0.0;
        for (probs, 0..) |p, s| {
            if (counts[s] >= p.len) continue;
            const v = p[counts[s]];
            if (pick == null or v > pick_p) {
                pick = s;
                pick_p = v;
            }
        }
        const s = pick orelse break;
        counts[s] += 1;
        rows += 1;
        expected += pick_p;
        const now = worth(costs, timed, rows, expected, overhead_ms, price);
        if (now > best) {
            best = now;
            @memcpy(best_counts, counts);
        }
    }
    return best;
}

/// A round's expected tokens a ms or, with a price of a ms, its expected tokens past what its ms cost.
fn worth(costs: *const Table, timed: bool, rows: u64, expected: f64, overhead_ms: f64, price: ?f64) f64 {
    var cost: f64 = 1.0;
    if (timed) cost = costs.get(@intCast(rows)) orelse return if (price == null) -1.0 else -std.math.inf(f64);
    if (price) |p| return expected - p * (cost + overhead_ms);
    return expected / (cost + overhead_ms);
}

/// A chain's nodes' chances from per-depth acceptance (the j-th lands if every earlier one did). Caller frees.
pub fn chainProbabilities(gpa: Allocator, rates: []const f64, count: usize) ![]f64 {
    const out = try gpa.alloc(f64, count);
    var reach: f64 = 1.0;
    for (out, 0..) |*o, j| {
        reach *= if (j < rates.len) rates[j] else rates[rates.len - 1];
        o.* = reach;
    }
    return out;
}

/// Costs for 1..rows: timed widths as measured, interpolated between them, the widest's ms a row past it.
pub fn extendCosts(gpa: Allocator, costs: []const Cost, rows: u32) !Table {
    var out: Table = .{};
    if (costs.len == 0) return out;
    const measured = try gpa.dupe(Cost, costs);
    defer gpa.free(measured);
    std.mem.sort(Cost, measured, {}, struct {
        fn less(_: void, a: Cost, b: Cost) bool {
            return a.width < b.width;
        }
    }.less);
    const widest = measured[measured.len - 1];
    var total: u32 = 1;
    while (total <= rows) : (total += 1) {
        var value: f64 = undefined;
        if (find(measured, total)) |ms| {
            value = ms;
        } else if (total > widest.width) {
            value = widest.ms * @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(widest.width));
        } else {
            var above: Cost = undefined;
            for (measured) |c| {
                if (c.width > total) {
                    above = c;
                    break;
                }
            }
            var below: ?Cost = null;
            for (measured) |c| {
                if (c.width < total) below = c;
            }
            if (below) |b| {
                const span: f64 = @floatFromInt(above.width - b.width);
                value = b.ms + (above.ms - b.ms) * @as(f64, @floatFromInt(total - b.width)) / span;
            } else value = above.ms;
        }
        try out.put(gpa, total, value);
    }
    return out;
}

fn find(costs: []const Cost, width: u32) ?f64 {
    for (costs) |c| if (c.width == width) return c.ms;
    return null;
}

test "allocate takes the widest round when no cost is timed" {
    const gpa = std.testing.allocator;
    const empty: Table = .{};
    const probs = [_][]const f64{ &.{ 0.9, 0.5 }, &.{0.8} };
    const counts = try allocate(gpa, &.{ 1, 1 }, &probs, &empty, 0.0, 8);
    defer gpa.free(counts);
    try std.testing.expectEqualSlices(u32, &.{ 2, 1 }, counts);
}

test "extendCosts interpolates and extrapolates" {
    const gpa = std.testing.allocator;
    var t = try extendCosts(gpa, &.{ .{ .width = 4, .ms = 8.0 }, .{ .width = 2, .ms = 4.0 } }, 6);
    defer t.deinit(gpa);
    try std.testing.expectEqual(@as(?f64, 4.0), t.get(1));
    try std.testing.expectEqual(@as(?f64, 6.0), t.get(3));
    try std.testing.expectEqual(@as(?f64, 12.0), t.get(6));
}

/// Rows by the prefix walk's definition (every width scored, the smallest best one kept), for the tests.
fn widthByScan(chances: []const f64, streams: usize, costs: *const Table, overhead_ms: f64, price: ?f64) usize {
    var expected: f64 = @floatFromInt(streams);
    var best_rows = streams;
    var best: f64 = -std.math.inf(f64);
    for (0..chances.len + 1) |extra| {
        if (extra > 0) expected += chances[extra - 1];
        const cost = costs.get(@intCast(streams + extra)).? + overhead_ms;
        const v = if (price) |x| expected - x * cost else expected / cost;
        if (v > best) {
            best = v;
            best_rows = streams + extra;
        }
    }
    return best_rows;
}

fn servedCosts(gpa: Allocator) !Table {
    const ms = [_]f64{ 33.05, 38.07, 43.32, 48.51, 53.60, 58.86, 65.19, 71.20, 77.60, 83.49, 89.12, 94.56, 99.86, 105.05, 110.32, 115.60 };
    var t: Table = .{};
    for (ms, 1..) |v, rows| try t.put(gpa, @intCast(rows), v);
    return t;
}

test "a long-run rate prices the rows half-way; without one the ratio rule as before" {
    const gpa = std.testing.allocator;
    var costs = try servedCosts(gpa);
    defer costs.deinit(gpa);
    var prng: std.Random.DefaultPrng = .init(7);
    const rnd = prng.random();
    for (0..400) |_| {
        const n = 1 + rnd.uintLessThan(usize, 4);
        var store: [4][5]f64 = undefined;
        var probs: [4][]const f64 = undefined;
        var all: [20]f64 = undefined;
        for (0..n) |s| {
            var run: f64 = 1.0;
            for (&store[s], 0..) |*p, j| {
                run *= 0.3 + 0.7 * rnd.float(f64);
                p.* = run;
                all[5 * s + j] = run;
            }
            probs[s] = &store[s];
        }
        // each stream's chances fall with depth, so the walk takes them all in falling order
        std.mem.sort(f64, all[0 .. 5 * n], {}, std.sort.desc(f64));
        const chances = all[0..@min(5 * n, 16 - n)];
        const ones = ([_]u32{ 1, 1, 1, 1 })[0..n];
        const over = 6.0 * rnd.float(f64);
        const before = try allocate(gpa, ones, probs[0..n], &costs, over, 16);
        defer gpa.free(before);
        const width = n + granted(before);
        try std.testing.expectEqual(widthByScan(chances, n, &costs, over, null), width);
        var expected: f64 = @floatFromInt(n);
        for (chances[0 .. width - n]) |p| expected += p;
        const own = expected / (costs.get(@intCast(width)).? + over);
        // a rate 20 % low, right and 20 % high: the width of the blended price, never wider as the rate rises
        var last: usize = 16;
        for ([_]f64{ 0.8, 1.0, 1.2 }) |off| {
            const long_run = 0.06 * off;
            const got = try allocatePriced(gpa, ones, probs[0..n], &costs, over, 16, long_run);
            defer gpa.free(got);
            const rows = n + granted(got);
            try std.testing.expectEqual(widthByScan(chances, n, &costs, over, 0.5 * own + 0.5 * long_run), rows);
            try std.testing.expect(rows <= last);
            if (long_run > own) try std.testing.expect(rows <= width) else try std.testing.expect(rows >= width);
            last = rows;
        }
    }
}

fn granted(counts: []const u32) usize {
    var n: usize = 0;
    for (counts) |c| n += c;
    return n;
}

test "over good and poor text the blend is no slower than the ratio rule with the rate 20 % off either way" {
    const gpa = std.testing.allocator;
    var costs = try servedCosts(gpa);
    defer costs.deinit(gpa);
    // one stream's rounds, the chance of each next draft from 0.35 to 0.98, taken at their expected tokens
    const speed = struct {
        fn of(a: Allocator, table: *const Table, long_run: ?f64) !f64 {
            var tokens: f64 = 0;
            var ms: f64 = 0;
            for (0..64) |i| {
                const step = 0.35 + 0.01 * @as(f64, @floatFromInt(i));
                const p = try chainProbabilities(a, &.{step}, 5);
                defer a.free(p);
                const counts = try allocatePriced(a, &.{1}, &.{p}, table, 1.0, 16, long_run);
                defer a.free(counts);
                tokens += 1.0;
                for (p[0..counts[0]]) |x| tokens += x;
                ms += table.get(1 + counts[0]).? + 1.0;
            }
            return tokens / ms;
        }
    }.of;
    const ratio = try speed(gpa, &costs, null);
    try std.testing.expect(try speed(gpa, &costs, ratio) > ratio);
    for ([_]f64{ 0.8, 1.2 }) |off| try std.testing.expect(try speed(gpa, &costs, ratio * off) >= ratio);
}

test "a long-run rate changes nothing where no cost is timed" {
    const gpa = std.testing.allocator;
    const empty: Table = .{};
    const counts = try allocatePriced(gpa, &.{ 1, 1 }, &.{ &.{ 0.9, 0.5 }, &.{0.8} }, &empty, 0.0, 8, 5.0);
    defer gpa.free(counts);
    try std.testing.expectEqualSlices(u32, &.{ 2, 1 }, counts);
}
