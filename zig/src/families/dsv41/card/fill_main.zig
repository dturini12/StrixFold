//! tf-dsv41-card-fill MODE --weights FILE --tables DIR --cubins DIR --case DIR [..]: prompt chunks through fill_card.zig with no
//! pair: a host thread plays both iGPUs and the link. It answers each x with partials made from it, so the parts' rows go on
//! through all layers as they would, and a chunk's bits do not depend on how it is cut.
//!   check          whole chunks of 1,024, 1,500 and 2,048 rows at the start of a stream, at 36,796 and near 262,144, each in its own
//!                  cut and in others: x of every layer, the rows handed back and the state left behind, bit for bit; an odd chunk against
//!                  the next even one; two chunks in a row against one; a decode round before and after them
//!   kit            the cases of check that matter most and fewer times, about a minute; a line `bits` for each whole chunk, the same on
//!                  every card (out/.../w2-kit compares them with the 4090's)
//!   dump DIR       one chunk (--start, --rows, --back) with its state before and after, for tools/dsv41-cuda/fill/chunk.py
//!   time           chunks whose partials are there at once, and with --work us an iGPU part; memory
//!   fault KIND     rebase (a first three-part chunk after two-part ones, the epoch past 2^31, its first flag missing), own0, own1 (these never come), emb, eg0, eg1, peer, begin, launch: each ends in check()'s error, then close()
//! Options: round_main.zig's; no --cubins: the kernels built into the program (step tf-dsv41-card-kit).
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41");
const rounds = @import("round_main.zig");
const slab = dsv41.card.slab;
const fill_api = dsv41.card_fill;
const fill = dsv41.card_fill_cuda;
const fs = fill.fs;
const Io = std.Io;

const D = fs.hidden;
const most = fs.max_rows;
const x_all = (fs.layers + 1) * most * fs.x_row;

const Out = struct {
    x: []u8, // [layer][row]
    h: []u8,
    pre: []u8,
    image: []u8,
    pool: [fs.encoder_spans][]u8, // each plane's rows of [from, to)

    fn init(a: std.mem.Allocator, positions: usize) !Out {
        var o: Out = .{ .x = try a.alloc(u8, x_all), .h = try a.alloc(u8, fs.back_rows * fs.h_row), .pre = try a.alloc(u8, fs.back_rows * fs.pre_row), .image = try a.alloc(u8, fs.encoder_image_bytes), .pool = undefined };
        for (&o.pool, 0..) |*p, i| p.* = try a.alloc(u8, (positions / 2 + 1) * slab.plane_row[i % 4]);
        return o;
    }
};

const Run = struct {
    slot: usize = 1,
    base: usize = 524288,
    start: usize,
    rows: usize,
    back: usize = fs.back_rows, // the last rows, handed back
    cut: ?[]const u32 = null,
    /// The rows' place in the made-up prompt, for a chunk that continues another.
    first: usize = 0,
    keep: bool = false, // the state as it is
    /// us an iGPU takes for a part.
    work: u32 = 0,
    ready: bool = false, // the partials as the slab has them
    stop: ?struct { r: fs.Region, p: usize, i: usize } = null, // this flag never comes
};

const Host = struct {
    r: *rounds.Host,
    m: fill_api.Fill,
    c: fill_api.Card,
    f: *fill.Impl,
    emb: []const u8,
    eg: [2][2][]const u8,
    epoch: u32 = 0,
    us: f64 = 0,
    queue_us: f64 = 0,
    launch_us: f64 = 0,
    at: [fs.layers + 1]f64 = @splat(0), // when the last part's x of a layer came

    fn place(h: *Host, q: *const Run) !void {
        const c = h.r.case;
        const img = h.r.mem.span(.{ .off = slab.state_off, .len = slab.image_bytes });
        if (q.start == 0) @memset(img, 0) else @memcpy(img, c.image);
        try h.c.image(.to_card, q.slot, 0);
        const piece = slab.piece_positions;
        var at: usize = 0;
        while (at < q.start) : (at += piece) {
            var whole: [slab.pool_spans]slab.PoolSpan = undefined;
            var part: [slab.pool_spans]slab.PoolSpan = undefined;
            const had = @min(at + piece, c.state);
            const to = @min(at + piece, q.start);
            if (to > had) return error.CaseTooShort;
            const full = try slab.poolSpans(0, 0, piece, &whole);
            _ = try slab.poolSpans(0, at, had, &whole);
            const n = try fs.encoderPoolSpans(q.base, at, to, &part);
            const b = h.r.mem.span(.{ .off = slab.state_off + slab.state_step, .len = n });
            for (part[0..fs.encoder_spans], whole[0..fs.encoder_spans]) |s, w| @memcpy(b[s.off..][0..s.len], c.pool[at / piece * full + w.off ..][0..s.len]);
            try h.c.pool(.to_card, q.base, at, to, 1);
        }
    }

    fn state(h: *Host, q: *const Run, from: usize, to: usize, o: *Out) !void {
        try h.c.image(.from_card, q.slot, 0);
        @memcpy(o.image, h.r.mem.span(.{ .off = slab.state_off, .len = fs.encoder_image_bytes }));
        var at = from;
        while (at < to) {
            const end = @min(at + slab.piece_positions, to);
            var list: [slab.pool_spans]slab.PoolSpan = undefined;
            const n = try fs.encoderPoolSpans(q.base, at, end, &list);
            try h.c.pool(.from_card, q.base, at, end, 1);
            const b = h.r.mem.span(.{ .off = slab.state_off + slab.state_step, .len = n });
            for (list[0..fs.encoder_spans], &o.pool) |s, p| {
                const row = slab.plane_row[s.plane];
                @memcpy(p[(at - from) / 2 * row ..][0..s.len], b[s.off..][0..s.len]);
            }
            at = end;
        }
    }

    fn chunk(h: *Host, q: *const Run, o: ?*Out) !void {
        if (!q.keep) try h.place(q);
        var c = try fs.describe(q.slot, q.base, q.start, q.rows, q.start + q.rows - @min(q.rows, q.back));
        if (q.cut) |cut| {
            c.parts = @intCast(cut.len);
            c.cut = @splat(c.rows);
            var at: u32 = 0;
            for (cut, 0..) |n, p| {
                c.cut[p] = at;
                at += n;
            }
        }
        if (!q.ready) {
            @memcpy(h.m.s.span(.{ .off = fs.emb_off, .len = q.rows * fs.x_row }), h.emb[q.first * fs.x_row ..][0 .. q.rows * fs.x_row]);
            for ([_]usize{ fs.eg0_off, fs.eg1_off }, 0..) |off, r| for (0..2) |j| @memcpy(h.m.s.span(.{ .off = off + j * fs.eg_step, .len = q.rows * fs.eg_row }), h.eg[r][j][q.first * fs.eg_row ..][0 .. q.rows * fs.eg_row]);
        }
        h.epoch += 1;
        c.epoch = h.epoch;
        h.m.publish(c);
        const t = try std.Thread.spawn(.{}, igpus, .{ h, q, c, o, h.r.now() });
        const t0 = h.r.now();
        const begun = h.c.begin(&c);
        h.queue_us = h.r.since(t0);
        while (h.f.c.busy.load(.acquire) != 0) std.Thread.yield() catch {};
        h.launch_us = h.r.since(t0);
        try h.c.finish();
        h.us = h.r.since(t0);
        t.join();
        try begun;
        try h.c.check();
        const w = o orelse return;
        @memcpy(w.h[0 .. c.back_count * fs.h_row], h.m.s.span(fs.spanOf(&c, .back, 0, 0)));
        @memcpy(w.pre[0 .. c.back_count * fs.pre_row], h.m.s.span(fs.backPre(&c)));
        if (!h.m.s.isUp(fs.flagAt(.back, 0, 0), c.epoch)) return error.NoBack;
        try h.state(q, q.start, (q.start + q.rows) / 2 * 2, w);
    }

    fn igpus(h: *Host, q: *const Run, c: fs.Chunk, o: ?*Out, t0: Io.Timestamp) void {
        const s = h.m.s;
        const lim: f64 = @floatFromInt(2 * h.f.q.wait_ns / 1000);
        for (0..c.parts) |p| {
            h.up(q, .emb, p, 0, c.epoch);
            for (0..2) |j| {
                h.up(q, .eg0, p, j, c.epoch);
                h.up(q, .eg1, p, j, c.epoch);
            }
        }
        var free: f64 = 0; // the iGPUs do one part after the other
        for (0..fs.layers + 1) |l| for (0..c.parts) |p| {
            while (!s.isUp(fs.flagAt(.xf, p, l), c.epoch)) {
                if (s.failed() or h.r.since(t0) > lim) return;
                std.atomic.spinLoopHint();
            }
            const x = h.m.bytesAt(&c, .xf, p, l);
            if (o) |w| @memcpy(w.x[(l * most + c.cut[p]) * fs.x_row ..][0..x.len], x);
            h.at[l] = h.r.since(t0);
            if (l == fs.layers) continue;
            if (!q.ready) answer(@alignCast(std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(x)))), floats(h.m.bytesAt(&c, .own0, p, l)), floats(h.m.bytesAt(&c, .own1, p, l)));
            free = @max(free, h.at[l]) + @as(f64, @floatFromInt(q.work));
            while (q.work > 0 and h.r.since(t0) < free) std.atomic.spinLoopHint();
            h.up(q, .own0, p, l, c.epoch);
            h.up(q, .own1, p, l, c.epoch);
        };
    }

    fn up(h: *Host, q: *const Run, r: fs.Region, p: usize, i: usize, epoch: u32) void {
        if (q.stop) |x| if (x.r == r and x.p == p and x.i == i) return;
        h.m.s.raise(fs.flagAt(r, p, i), epoch);
    }
};

fn floats(b: []u8) []f32 {
    return @alignCast(std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(b))));
}

fn answer(x: []const u16, own0: []f32, own1: []f32) void {
    var row: usize = 0;
    while (row < x.len) : (row += D) for (0..D) |c| {
        const v: f32 = @bitCast(@as(u32, x[row + c]) << 16);
        own0[row + c] = 0.3 * v;
        own1[row + (c + 1285) % D] = 0.2 * v;
    };
}

/// n rows made from the case's: each time round the values one group of four further on.
fn stretch(a: std.mem.Allocator, from: []const u8, stride: usize, off: usize, len: usize, rows: usize, n: usize) ![]u8 {
    const out = try a.alloc(u8, n * len);
    for (0..n) |i| {
        const src = from[(i % rows) * stride + off ..][0..len];
        const k = (i / rows * 8) % len;
        @memcpy(out[i * len ..][0 .. len - k], src[k..]);
        @memcpy(out[i * len + len - k ..][0..k], src[0..k]);
    }
    return out;
}

fn differs(a: *const Out, b: *const Out, layers: []const usize, rows: [2]usize, n: usize) ?[]const u8 {
    for (layers) |l| {
        const i = (l * most + rows[0]) * fs.x_row;
        const j = (l * most + rows[1]) * fs.x_row;
        if (!std.mem.eql(u8, a.x[i..][0 .. n * fs.x_row], b.x[j..][0 .. n * fs.x_row])) return "x";
    }
    return null;
}

fn sameState(a: *const Out, b: *const Out, positions: usize) ?[]const u8 {
    if (!std.mem.eql(u8, a.image, b.image)) return "the rings or raw rows";
    for (a.pool, b.pool, 0..) |p, q, i| if (!std.mem.eql(u8, p[0 .. positions / 2 * slab.plane_row[i % 4]], q[0 .. positions / 2 * slab.plane_row[i % 4]])) return "the pools";
    return null;
}

fn finite(o: *const Out, rows: usize) bool {
    for (0..fs.layers + 1) |l| for (std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(o.x[l * most * fs.x_row ..][0 .. rows * fs.x_row])))) |v| if (v & 0x7f80 == 0x7f80) return false;
    return true;
}

const every = blk: {
    var v: [fs.layers + 1]usize = undefined;
    for (&v, 0..) |*x, i| x.* = i;
    break :blk v;
};

fn say(good: *bool, ok: bool, comptime fmt: []const u8, args: anytype, what: ?[]const u8) void {
    std.debug.print("{s} " ++ fmt ++ "{s}{s}\n", .{if (ok) "ok  " else "FAIL"} ++ args ++ .{ if (what == null) "" else ": differs in ", what orelse "" });
    good.* = good.* and ok;
}

/// A chunk's rows, state and rows handed back as one digest.
fn bits(o: *const Out, start: usize, rows: usize) void {
    var hash: std.crypto.hash.sha2.Sha256 = .init(.{});
    for (0..fs.layers + 1) |l| hash.update(o.x[l * most * fs.x_row ..][0 .. rows * fs.x_row]);
    hash.update(o.h);
    hash.update(o.pre);
    hash.update(o.image);
    for (o.pool, 0..) |p, i| hash.update(p[0 .. rows / 2 * slab.plane_row[i % 4]]);
    std.debug.print("bits {d} rows at {d}: {x}\n", .{ rows, start, hash.finalResult()[0..16] });
}

fn check(h: *Host, a: std.mem.Allocator, short: bool) !bool {
    var good = true;
    var one: Out = try .init(a, most);
    var two: Out = try .init(a, most);
    const before = try a.create(rounds.Result);
    const after = try a.create(rounds.Result);
    before.* = try .init(a);
    after.* = try .init(a);
    const round: rounds.Round = .{ .parts = &.{.{ .n = h.r.case.rows }}, .head = .full };
    try h.r.run(&round, before);
    const deep = @min(h.r.case.state, 262144) - most;
    const starts: []const usize = if (short) &.{ 0, deep } else &.{ 0, @min(36796, deep), deep };
    for (starts) |start| for (if (short) &[_]usize{ 1500, 2048 } else &[_]usize{ 1024, 1500, 2048 }) |rows| {
        const t: u32 = @intCast(rows);
        try h.chunk(&.{ .start = start, .rows = rows }, &one);
        if (!finite(&one, rows)) say(&good, false, "{d} rows at {d}: finite", .{ rows, start }, null);
        bits(&one, start, rows);
        const cuts = [_][]const u32{ &.{ 512, t - 512 }, &.{ t - t % 128 - 128, t % 128 + 128 }, &.{ 128, 384, t - 512 }, &.{ 384, 512, t - 896 }, &.{ 768, 128, t - 896 }, if (rows == 2048) &.{ 1024, 1024 } else &.{ 256, t - 256 } };
        for (cuts, 0..) |cut, i| {
            if (short and rows == 1500 and i % 3 != 0) continue;
            var fits = true;
            for (cut) |n| fits = fits and n <= fs.part_rows;
            if (!fits) continue;
            try h.chunk(&.{ .start = start, .rows = rows, .cut = cut }, &two);
            var d = differs(&one, &two, &every, .{ 0, 0 }, rows) orelse sameState(&one, &two, rows);
            if (!std.mem.eql(u8, one.h, two.h) or !std.mem.eql(u8, one.pre, two.pre)) d = d orelse "the rows handed back";
            // an empty last part cannot be, and the rows handed back lie in the last one
            say(&good, d == null, "{d} rows at {d}, cut {any}", .{ rows, start, cut }, d);
        }
    };
    // an odd chunk: its rows are those of the next even one, its last a raw row alone
    for (starts[if (short) starts.len - 1 else 0..]) |start| {
        try h.chunk(&.{ .start = start, .rows = 1502 }, &one);
        try h.chunk(&.{ .start = start, .rows = 1501 }, &two);
        var d = differs(&one, &two, &every, .{ 0, 0 }, 1501) orelse null;
        for (one.pool, two.pool, 0..) |p, q, i| if (!std.mem.eql(u8, p[0 .. 750 * slab.plane_row[i % 4]], q[0 .. 750 * slab.plane_row[i % 4]])) {
            d = d orelse "the pools";
        };
        for (0..fs.encoder_pools * 2) |k| for (0..slab.raw_rows) |r| if (r != (start + 1501) % slab.raw_rows) {
            const row = slab.raw_bytes / slab.raw_rows;
            const off = fs.layers * slab.ring_bytes + k * slab.raw_bytes + r * row;
            if (!std.mem.eql(u8, one.image[off..][0..row], two.image[off..][0..row])) d = d orelse "the raw rows";
        };
        say(&good, d == null, "1,501 rows at {d}, as the first of 1,502", .{start}, d);
    }
    // two chunks in a row, and one of the same rows
    for (starts[if (short) starts.len - 1 else 0..]) |at| {
        try h.chunk(&.{ .start = at, .rows = 2048 }, &one);
        try h.chunk(&.{ .start = at, .rows = 1024 }, &two);
        var d = differs(&one, &two, &every, .{ 0, 0 }, 1024);
        try h.chunk(&.{ .start = at + 1024, .rows = 1024, .first = 1024, .keep = true }, &two);
        d = d orelse differs(&one, &two, &every, .{ 1024, 0 }, 1024);
        if (!std.mem.eql(u8, one.h, two.h) or !std.mem.eql(u8, one.pre, two.pre)) d = d orelse "the rows handed back";
        if (!std.mem.eql(u8, one.image, two.image)) d = d orelse "the rings or raw rows";
        for (one.pool, two.pool, 0..) |p, q, i| if (!std.mem.eql(u8, p[512 * slab.plane_row[i % 4] ..][0 .. 512 * slab.plane_row[i % 4]], q[0 .. 512 * slab.plane_row[i % 4]])) {
            d = d orelse "the pools";
        };
        say(&good, d == null, "two chunks of 1,024 rows at {d}, as one of 2,048", .{at}, d);
    }
    // a decode round on another stream, with the chunks' scratch in its scores
    try h.r.run(&round, after);
    var d: ?[]const u8 = null;
    for (0..h.r.case.rows) |i| d = d orelse before.differs(i, after, i);
    say(&good, d == null, "a decode round before and after", .{}, d);
    return good;
}

fn write(h: *Host, a: std.mem.Allocator, dir: []const u8, name: []const u8, bytes: []const u8) !void {
    const f = try Io.Dir.cwd().createFile(h.r.io, try std.fs.path.join(a, &.{ dir, name }), .{});
    defer f.close(h.r.io);
    try f.writePositionalAll(h.r.io, bytes, 0);
}

fn dump(h: *Host, a: std.mem.Allocator, dir: []const u8, start: usize, rows: usize, back: usize) !bool {
    var o: Out = try .init(a, start + rows);
    const q: Run = .{ .start = start, .rows = rows, .back = back };
    try h.place(&q);
    try h.state(&q, 0, start, &o);
    try write(h, a, dir, "image0", o.image);
    for (o.pool, 0..) |p, i| try write(h, a, dir, try std.fmt.allocPrint(a, "pool0.{d}.{d}", .{ slab.pool_layers[i / 4], i % 4 }), p[0 .. start / 2 * slab.plane_row[i % 4]]);
    try h.chunk(&q, &o);
    try h.state(&q, 0, start + rows, &o);
    const c = h.m.chunk();
    try write(h, a, dir, "case.json", try std.fmt.allocPrint(a, "{{\"start\": {d}, \"rows\": {d}, \"cut\": [{d}, {d}, {d}, {d}], \"parts\": {d}, \"back\": {d}}}\n", .{ start, rows, c.cut[0], c.cut[1], c.cut[2], c.cut[3], c.parts, c.back_first }));
    try write(h, a, dir, "x", o.x);
    try write(h, a, dir, "back_h", o.h);
    try write(h, a, dir, "back_pre", o.pre);
    try write(h, a, dir, "emb", h.emb[0 .. rows * fs.x_row]);
    for (h.eg, 0..) |e, r| for (e, 0..) |b, j| try write(h, a, dir, try std.fmt.allocPrint(a, "eg{d}.{d}", .{ r, j }), b[0 .. rows * fs.eg_row]);
    try write(h, a, dir, "image1", o.image);
    for (o.pool, 0..) |p, i| try write(h, a, dir, try std.fmt.allocPrint(a, "pool1.{d}.{d}", .{ slab.pool_layers[i / 4], i % 4 }), p[0 .. (start + rows) / 2 * slab.plane_row[i % 4]]);
    return true;
}

fn time(h: *Host, work: u32, short: bool) !void {
    for ([_]usize{ 0, @min(h.r.case.state, 262144) - most }) |start| for (if (short) &[_]usize{ 1024, 2048 } else &[_]usize{ 1024, 1500, 2048 }) |rows| for ([_]u32{ 0, work }) |w| {
        var q: Run = .{ .start = start, .rows = rows, .work = w };
        try h.chunk(&q, null); // (its partials stay in the slab: every later one has the same)
        q.ready = true;
        q.keep = true; // (nor does its state change a chunk's time)
        var v: [7]f64 = undefined;
        var last: [7][fs.layers + 1]f64 = undefined;
        for (&v, &last) |*x, *l| {
            try h.chunk(&q, null);
            x.* = h.us;
            l.* = h.at;
        }
        std.mem.sort(f64, &v, {}, std.sort.asc(f64));
        var plain: f64 = 0;
        for (last) |l| plain += (l[7] - l[3]) / 4 / 7; // layers 4 to 7
        std.debug.print("{d} rows at {d}, {d} us an iGPU part: chunk {d:.1} ms (fastest {d:.1}), {d:.2} ms a plain layer, {d:.2} a part and plain layer; begin {d:.0} us, queued after {d:.1} ms, {d} launches\n", .{ rows, start, w, v[3] / 1e3, v[0] / 1e3, plain / 1e3, plain / 1e3 / @as(f64, if (rows >= 1536) 3 else 2), h.queue_us, h.launch_us / 1e3, h.f.q.launches });
        if (w == 0) {
            std.debug.print("  layer by layer, ms:", .{});
            for (1..fs.layers + 1) |l| std.debug.print(" {d:.1}", .{(last[6][l] - last[6][l - 1]) / 1e3});
            std.debug.print("\n", .{});
        }
    };
    try h.r.c.ctx.makeCurrent();
    const m = try h.r.c.ctx.memInfo();
    std.debug.print("buffers on the card: {d} MiB, decode's included; {d} MiB of them for chunks; {d} of {d} free\n", .{ cuda.usage(false).device >> 20, h.f.buffers.len >> 20, m.free >> 20, m.total >> 20 });
}

fn fault(h: *Host, kind: []const u8) !bool {
    var q: Run = .{ .start = 0, .rows = 2048 };
    try h.chunk(&q, null);
    const eql = std.mem.eql;
    if (eql(u8, kind, "rebase")) {
        // the card's words as if parts 2 never ran, and the slab's flags as publish leaves them then
        try h.r.c.ctx.makeCurrent();
        try h.f.status.fill8(0, null);
        try h.r.c.ctx.synchronize();
        h.epoch = 0x8000_0000;
        h.m.setFlags(h.epoch);
        try h.chunk(&.{ .start = 0, .rows = 1024 }, null);
        q.stop = .{ .r = .emb, .p = 0, .i = 0 };
    }
    if (eql(u8, kind, "own0")) q.stop = .{ .r = .own0, .p = 1, .i = 5 };
    if (eql(u8, kind, "own1")) q.stop = .{ .r = .own1, .p = 2, .i = 19 };
    if (eql(u8, kind, "emb")) q.stop = .{ .r = .emb, .p = 0, .i = 0 };
    if (eql(u8, kind, "eg0")) q.stop = .{ .r = .eg0, .p = 0, .i = 0 };
    if (eql(u8, kind, "eg1")) q.stop = .{ .r = .eg1, .p = 2, .i = 1 };
    if (eql(u8, kind, "peer")) h.m.s.fail(.link, .{ .why = .driver, .at = .none, .group = 0, .layer = 0 });
    if (eql(u8, kind, "begin")) q.cut = &.{ 100, 1000, 948 };
    if (eql(u8, kind, "launch")) h.f.q.base.w.layers[7].wqb.K2 = 11; // the scheduler must refuse it in the middle of a chunk
    const t = h.r.now();
    var ended = false;
    h.chunk(&q, null) catch |err| {
        ended = err == error.CollectiveFailed or err == error.BadChunk;
        std.debug.print("{s}: {t} after {d:.0} ms\n", .{ kind, err, h.r.since(t) / 1e3 });
    };
    if (h.c.check()) |_| ended = false else |_| {}
    // no x that a missing flag was for, none after it, and nothing for the decoder's layers
    var silent = !h.m.s.isUp(fs.flagAt(.back, 0, 0), h.epoch);
    if (q.stop) |x| for (0..fs.layers + 1) |l| for (0..fs.max_parts) |p| {
        const first: [2]usize = switch (x.r) {
            .own0, .own1 => .{ x.i + 1, x.p },
            .eg0, .eg1 => if (x.i == 0) .{ 1, x.p } else .{ fs.engram_at[1] - 3 + x.p, 0 },
            else => .{ x.i, x.p },
        };
        const after = l > first[0] or (l == first[0] and p >= first[1]);
        if (h.m.s.isUp(fs.flagAt(.xf, p, l), h.epoch) == after) silent = false;
    };
    if (!silent) std.debug.print("FAIL {s}: a flag is up that waited for the missing one, or one before it is not\n", .{kind});
    ended = ended and silent;
    var again = false;
    var c = h.m.chunk().*;
    c.epoch += 1;
    if (h.c.begin(&c)) |_| {} else |_| again = true;
    // nothing is left on the card
    try h.r.c.ctx.makeCurrent();
    for (&h.f.q.streams.values) |s| again = again and h.r.c.d.api.cuStreamQuery(s.handle) == 0;
    std.debug.print("{s} {s}: ends in an error, nothing left running, no chunk after it\n", .{ if (ended and again) "ok  " else "FAIL", kind });
    return ended and again;
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    var o: rounds.Opts = .{ .pool = "1048576", .context = "262144" };
    var start: usize = 0;
    var rows: usize = 2048;
    var back: usize = fs.back_rows;
    var work: u32 = 8000;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (!std.mem.startsWith(u8, args[i], "--")) {
            if (o.mode.len == 0) o.mode = args[i] else o.kind = args[i];
            continue;
        }
        const name = args[i][2..];
        i += 1;
        if (i == args.len) return 2;
        if (std.mem.eql(u8, name, "start")) start = try std.fmt.parseInt(usize, args[i], 10) else if (std.mem.eql(u8, name, "rows")) rows = try std.fmt.parseInt(usize, args[i], 10) else if (std.mem.eql(u8, name, "back")) back = try std.fmt.parseInt(usize, args[i], 10) else if (std.mem.eql(u8, name, "work")) work = try std.fmt.parseInt(u32, args[i], 10) else {
            const known = inline for (@typeInfo(rounds.Opts).@"struct".field_names) |f| {
                if (std.mem.eql(u8, name, f)) {
                    @field(o, f) = args[i];
                    break true;
                }
            } else false;
            if (!known) {
                std.debug.print("unknown option --{s}\n", .{name});
                return 2;
            }
        }
    }
    const case: rounds.Case = try .load(a, io, o.case);
    var r = try rounds.Host.open(a, init.gpa, io, &o, &case, false);
    const wait = try std.fmt.parseInt(u64, o.@"wait-ms", 10) * 1_000_000;
    var m = try fill_api.Fill.map(0);
    m.init(0, wait);
    var images: fill.Images = undefined;
    if (o.cubins.len > 0) for (std.enums.values(fill.Kernel.Mod)) |k| images.set(k, try rounds.file(a, io, o.cubins, try std.fmt.allocPrint(a, "{t}.{s}.cubin", .{ k, o.arch })));
    try r.c.ctx.makeCurrent();
    const had = (try r.c.ctx.memInfo()).free;
    const t0 = r.now();
    const opened: anyerror!*fill.Impl = if (o.cubins.len > 0) fill.openImpl(init.gpa, io, r.c, m, &.{ .images = &images }) else if (fill.open(init.gpa, io, r.card, m)) |x| @ptrCast(@alignCast(x.ptr)) else |err| err;
    const f = opened catch |err| {
        std.debug.print("open: {t}\n", .{err});
        r.close();
        return 1;
    };
    try r.c.ctx.makeCurrent();
    std.debug.print("open: {d:.0} ms, {d} MiB of the card\n", .{ r.since(t0) / 1e3, (had - (try r.c.ctx.memInfo()).free) >> 20 });
    var h: Host = .{ .r = &r, .m = m, .c = f.card(), .f = f, .emb = try stretch(a, case.emb, fs.x_row, 0, fs.x_row, case.rows, most), .eg = undefined };
    for (&h.eg, 0..) |*e, k| for (e, 0..) |*b, j| {
        b.* = try stretch(a, case.eg[j * case.rows * slab.engram_row ..], slab.engram_row, k * fs.eg_row, fs.eg_row, case.rows, most);
    };
    var good = true;
    if (std.mem.eql(u8, o.mode, "check")) good = try check(&h, a, false);
    if (std.mem.eql(u8, o.mode, "dump")) good = try dump(&h, a, o.kind, start, rows, back);
    if (std.mem.eql(u8, o.mode, "time")) try time(&h, work, false);
    if (std.mem.eql(u8, o.mode, "kit")) {
        good = try check(&h, a, true);
        try time(&h, work, true);
    }
    if (std.mem.eql(u8, o.mode, "fault")) good = try fault(&h, o.kind);
    h.c.close();
    r.close();
    m.unmap();
    return if (good) 0 else 1;
}
