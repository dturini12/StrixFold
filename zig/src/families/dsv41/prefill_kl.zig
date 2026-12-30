//! TF_DS_PREFILL_KL=LIST (both ranks), a test of how prompts are READ (tools/dsv41-cuda/kl/pkl.py): the forced texts
//! (forced.zig) go through this server once for every entry of LIST, and in each of these passes
//!   -          prompts are read as this server reads them;
//!   7          a rounding is planted in the streams: before layers 0, 4, 8, 12 and 16 of every chunk of `least_rows` rows or
//!              more a quarter of the values goes one bf16 step up or down, by the pattern of seed 7;
//!   eL:A:B:S   an error is planted: before layer L of such a chunk every value of its rows [A, B) goes S bf16 steps up or
//!              down. It shows what the check finds, as do the next two;
//!   sL:A:B     the streams of such a chunk's rows A and B change places before layer L (both in one half of a split chunk);
//!   oL:K       layer L's window ring keeps what its slot held before such a chunk for the chunk's row K from its end (K < 144);
//!   7e.., 7s.., 7o..   seed 7's rounding and the error;
//!   h          CARD_PREFILL=1: every second chunk stays on HIP (Run.onHip), else as -.
//! The last rows of every prompt (the replay window: the only ones the decoder's layers run for) also get all their logits;
//! a forced text's go to its records.
//!
//! The chunks are those the card reads (CARD_PREFILL=1: 1,024 rows and more, no pictures), so that a nudged pass differs from a
//! plain one where the card's does. After every chunk of a forced text, whoever ran it, HIP's encoder state is taken on both
//! ranks (after, below): its hash to each rank's log, where the two must be equal, and on rank 0 the state itself to OUT.state
//! when the texts' file has "state": true (tools/dsv41-cuda/kl/state.py). A row's pattern depends on its position in the prompt, never on how the chunks were cut,
//! and the ranks hold the same streams, so both change them alike. Decode rounds are never touched.
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");

/// The card reads chunks of this many rows and more (card/fill's Options.min_rows).
pub const least_rows = 1024;
/// A nudged pass changes the streams before every one of these layers of the encoder.
pub const nudge_every = 4;
pub const max_passes = 8;
pub const most_text = 120;
/// ChunkFrame.pass of a prompt that is no forced text (the start's probe): read plainly.
pub const no_pass = 0xff;

/// A window ring's rows (window + ring_extra, checked in after) and a raw store's.
const ring_rows = 144;
const raw_rows = prompt.raw_rows;

pub const Planted = union(enum) {
    steps: struct { layer: u8, from: u16, to: u16, steps: u8 },
    swap: struct { layer: u8, a: u16, b: u16 },
    old: struct { layer: u8, back: u8 },

    fn layer(p: Planted) usize {
        return switch (p) {
            inline else => |e| e.layer,
        };
    }
};
pub const Pass = struct {
    nudge: ?u16 = null,
    planted: ?Planted = null,
    alternate: bool = false,

    /// Whether prompts are read as the server reads them, by either path.
    fn plain(p: Pass) bool {
        return p.nudge == null and p.planted == null;
    }
};

pub const Settings = struct {
    passes: [max_passes]Pass = undefined,
    n: usize = 0,
    text: []const u8, // as given: the handshake's plan compares it

    /// `encoder`: its layers. error.BadSetting on anything but the list above.
    pub fn parse(text: []const u8, encoder: usize) error{BadSetting}!Settings {
        if (text.len > most_text) return error.BadSetting;
        var s: Settings = .{ .text = text };
        var it = std.mem.splitScalar(u8, text, ',');
        while (it.next()) |w| {
            if (s.n == max_passes or w.len == 0) return error.BadSetting;
            s.passes[s.n] = if (std.mem.eql(u8, w, "-")) .{} else if (std.mem.eql(u8, w, "h")) .{ .alternate = true } else blk: {
                const at = std.mem.indexOfAny(u8, w, "eso") orelse w.len;
                break :blk .{
                    .nudge = if (at > 0) int(u16, w[0..at]) orelse return error.BadSetting else null,
                    .planted = if (at < w.len) try planted(w[at], w[at + 1 ..], encoder) else null,
                };
            };
            s.n += 1;
        }
        return s;
    }

    fn planted(kind: u8, text: []const u8, encoder: usize) error{BadSetting}!Planted {
        var it = std.mem.splitScalar(u8, text, ':');
        var v: [4]u16 = undefined;
        const n: usize = switch (kind) {
            'e' => 4,
            's' => 3,
            else => 2,
        };
        for (v[0..n]) |*x| x.* = int(u16, it.next() orelse "") orelse return error.BadSetting;
        if (it.next() != null or v[0] >= encoder) return error.BadSetting;
        const l: u8 = @intCast(v[0]);
        if (kind == 'e') return if (v[1] < v[2] and v[3] > 0 and v[3] <= 64) .{ .steps = .{ .layer = l, .from = v[1], .to = v[2], .steps = @intCast(v[3]) } } else error.BadSetting;
        if (kind == 's') return if (v[1] != v[2]) .{ .swap = .{ .layer = l, .a = v[1], .b = v[2] } } else error.BadSetting;
        return if (v[1] < ring_rows) .{ .old = .{ .layer = l, .back = @intCast(v[1]) } } else error.BadSetting;
    }

    fn int(comptime T: type, w: []const u8) ?T {
        for (w) |ch| if (!std.ascii.isDigit(ch)) return null;
        return std.fmt.parseInt(T, w, 10) catch null;
    }

    pub fn changes(s: *const Settings) bool {
        for (s.passes[0..s.n]) |p| if (!p.plain()) return true;
        return false;
    }
};

/// TF_DS_PREFILL_KL: null when unset or empty, and then nothing below is ever reached. disk: whether kept states go to disk.
pub fn settings(encoder: usize, disk: bool) error{BadSetting}!?Settings {
    const text = std.mem.span(std.c.getenv("TF_DS_PREFILL_KL") orelse return null);
    if (text.len == 0) return null;
    const s = Settings.parse(text, encoder) catch return refused("not a list as prefill_kl.zig describes: {s}", .{text});
    if (gpu.backend != .hip) return refused("a test of the HIP build", .{});
    if (disk) return refused("a changed prompt's states must never reach the disk cache: TF_DS_PROMPT_DISK_GIB must be 0", .{});
    if (s.changes()) if (std.c.getenv("TF_DS_CARD_PREFILL")) |v| {
        const on = std.mem.span(v);
        if (on.len > 0 and !std.mem.eql(u8, on, "0")) return refused("its changes are made in the iGPUs' own prompt pass: with TF_DS_CARD_PREFILL=1 only - and h", .{});
    };
    std.log.warn("dsv41: TF_DS_PREFILL_KL={s}: a test: the forced texts are read {d} times, and only the passes - and h read them unchanged", .{ text, s.n });
    return s;
}

fn refused(comptime fmt: []const u8, args: anytype) error{BadSetting} {
    std.log.err("dsv41: TF_DS_PREFILL_KL: " ++ fmt, args);
    return error.BadSetting;
}

/// Who takes the logits of a chunk's rows (rank 0, a forced text): rows [start, start + n) of the prompt.
pub const Sink = struct {
    ctx: *anyopaque,
    take: *const fn (ctx: *anyopaque, start: usize, n: usize, logits: []const f32) anyerror!void,
    /// The encoder's state after the chunk of rows [start, start + n) (Kept's bytes); null: not asked for.
    state: ?*const fn (ctx: *anyopaque, kept: Kept, bytes: []const u8) anyerror!void = null,
};

/// The head of a state in OUT.state, before its bytes: rings 0 to 19, the raw keys and raw scores of layers 2, 8 and 14, then
/// for pool layers 2, 8, 14 and 20 the codes, scales, index codes and index scales of positions [pool_from, start + n).
/// Layer 20's pool is HIP's own, made of the streams the encoder hands over, every row of the chunk.
pub const Kept = extern struct {
    magic: u32 = 0x5453444b, // "KDST"
    text: u32 = 0,
    start: u64,
    n: u64,
    pool_from: u64, // a chunk before start: what it left must still be there
    len: u64,
    hash: u64,
};
pub const pool_layers = [_]u8{ 2, 8, 14, 20 };
const state_layers = 20;
const most_spans = state_layers + 6 + 16;
const Piece = struct { ptr: u64, len: usize };

/// Where the state lies on the device, in Kept's order.
fn pieces(view: *const prompt.Caches, rings: []const u64, hd: usize, id: usize, from: usize, to: usize, out: *[most_spans]Piece) []Piece {
    var n: usize = 0;
    for (rings[0..state_layers]) |r| {
        out[n] = .{ .ptr = r, .len = ring_rows * hd * 2 };
        n += 1;
    }
    for (pool_layers[0..3]) |l| for ([_]u64{ view.raw_kv[l], view.raw_score[l] }) |p| {
        out[n] = .{ .ptr = p, .len = raw_rows * hd * 4 };
        n += 1;
    };
    for (pool_layers) |l| {
        const r: usize = if (l < state_layers) 2 else 1;
        for ([_]u64{ view.comp_codes[l], view.comp_scales[l], view.idx_codes[l], view.idx_scales[l] }, [_]usize{ hd / 2, hd / 16, id / 2, id / 32 }) |p, row| {
            out[n] = .{ .ptr = p + from / r * row, .len = (to / r - from / r) * row };
            n += 1;
        }
    }
    return out[0..n];
}

pub const Run = struct {
    set: Settings,
    pass: u8 = no_pass, // of the prompt in hand
    on: bool = false, // the chunk in hand is one the pass changes
    start: usize = 0, // its first row's position
    sink: ?Sink = null,
    host: ?gpu.HostBuffer = null, // a half chunk's streams, pinned
    n: usize = 0,
    old: ?[ring_rows * 16]u8 = null, // (a ring row's bytes: the planted `old`'s)
    kept: ?gpu.HostBuffer = null, // a state, pinned

    pub fn close(x: *Run) void {
        if (x.host) |*b| b.free();
        x.host = null;
        if (x.kept) |*b| b.free();
        x.kept = null;
    }

    /// CARD_PREFILL=1 (Model.cardTakes): whether this pass keeps the chunk from position `start` on HIP.
    pub fn onHip(x: *const Run, start: usize) bool {
        return x.what().alternate and start / 2048 % 2 == 1;
    }

    fn what(x: *const Run) Pass {
        return if (x.pass < x.set.n) x.set.passes[x.pass] else .{};
    }

    /// Before the chunk of n rows from position `start`.
    pub fn begin(x: *Run, start: usize, n: usize, pictures: bool) void {
        x.start = start;
        x.n = n;
        x.old = null;
        x.on = n >= least_rows and !pictures and !x.what().plain();
    }

    /// Whether this chunk's streams change before layer li: the caller then ends its pending gathers and drains the stream.
    pub fn changes(x: *const Run, li: usize) bool {
        if (!x.on) return false;
        const p = x.what();
        return (p.nudge != null and li % nudge_every == 0) or (p.planted != null and li == p.planted.?.layer());
    }

    /// The streams of `ch` (the chunk in hand, or its half) changed before layer li, whose ring of this slot is `ring`. The
    /// stream is idle.
    pub fn apply(x: *Run, e: *const prompt.Engine, ch: *const prompt.Chunk, li: usize, ring: u64) !void {
        if (x.oldRow(li)) |at| {
            const row = e.c.head_dim * 2;
            if (x.old == null) x.old = @as([ring_rows * 16]u8, @splat(0)); // (undefined would leave it null)
            try gpu.copyD2H(e.d, x.old.?[0..row], ring + at * row);
        }
        const width = e.c.hc * e.c.hidden;
        const bytes = ch.n * width * 2;
        if (x.host) |*b| if (b.slice(u8).len < bytes) x.close();
        if (x.host == null) x.host = try gpu.HostBuffer.alloc(e.d, @max(bytes, ch.cap * width * 2));
        const h = x.host.?.slice(u16)[0 .. ch.n * width];
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(h), ch.h);
        try change(x.what(), h, width, ch.start, ch.start - x.start, li);
        try gpu.copyH2D(e.d, ch.h, std.mem.sliceAsBytes(h)[0..bytes]);
    }

    /// The ring slot that `old` plants at layer li.
    fn oldRow(x: *const Run, li: usize) ?usize {
        const p = x.what().planted orelse return null;
        return if (p == .old and p.old.layer == li) (x.start + x.n - 1 - p.old.back) % ring_rows else null;
    }

    /// Both ranks, after the chunk of rows [start, start + n) and with the stream idle: the state it left (Kept).
    pub fn after(x: *Run, e: *const prompt.Engine, view: *const prompt.Caches, rings: []const u64, rank: usize, start: usize, n: usize) !void {
        const c = e.c;
        if (c.window + prompt.ring_extra != ring_rows or c.head_dim * 2 > ring_rows * 16 or rings.len < state_layers) return error.BadShape;
        if (x.old) |*row| {
            const li = x.what().planted.?.old.layer;
            try gpu.copyH2D(e.d, rings[li] + x.oldRow(li).? * c.head_dim * 2, row[0 .. c.head_dim * 2]);
            x.old = null;
            std.log.info("dsv41: read state: layer {d}'s ring slot {d} got its old row back", .{ li, x.oldRow(li).? });
        }
        var k: Kept = .{ .start = start, .n = n, .pool_from = (start -| 2048) & ~@as(usize, 1), .len = 0, .hash = 0 };
        var buf: [most_spans]Piece = undefined;
        const ps = pieces(view, rings, c.head_dim, c.index_head_dim, @intCast(k.pool_from), start + n, &buf);
        for (ps) |p| k.len += p.len;
        const len: usize = @intCast(k.len);
        if (x.kept) |*b| if (b.slice(u8).len < len) {
            b.free();
            x.kept = null;
        };
        if (x.kept == null) x.kept = try gpu.HostBuffer.alloc(e.d, len);
        const bytes = x.kept.?.slice(u8)[0..len];
        var at: usize = 0;
        for (ps) |p| {
            if (p.len > 0) try gpu.copyD2H(e.d, bytes[at..][0..p.len], p.ptr);
            at += p.len;
        }
        k.hash = std.hash.Wyhash.hash(0, bytes);
        std.log.info("dsv41: read state: pass {d}, rows {d} to {d}: {x:0>16}", .{ x.pass, start, start + n, k.hash });
        if (rank == 0) if (x.sink) |s| if (s.state) |f| try f(s.ctx, k, bytes);
    }

    /// Whether after() has work: a forced text's chunk.
    pub fn takes(x: *const Run) bool {
        return x.pass < x.set.n;
    }
};

/// Rows h [n, width], the first at position `at` of the prompt and row `row0` of its chunk.
fn change(p: Pass, h: []u16, width: usize, at: usize, row0: usize, li: usize) error{PlantedRowsApart}!void {
    const n = h.len / width;
    if (p.nudge) |seed| if (li % nudge_every == 0) for (0..n) |r| move(h[r * width ..][0..width], key(seed, li, at + r), 1, false);
    const x = p.planted orelse return;
    if (x.layer() != li) return;
    switch (x) {
        .steps => |e| for (@max(e.from, row0)..@max(@min(e.to, row0 + n), @max(e.from, row0))) |r| move(h[(r - row0) * width ..][0..width], key(0, li, at + r - row0), e.steps, true),
        .swap => |e| {
            const in = [2]bool{ e.a >= row0 and e.a < row0 + n, e.b >= row0 and e.b < row0 + n };
            if (in[0] != in[1]) return error.PlantedRowsApart;
            if (in[0]) for (h[(e.a - row0) * width ..][0..width], h[(e.b - row0) * width ..][0..width]) |*a, *b| std.mem.swap(u16, a, b);
        },
        .old => {}, // (apply, after)
    }
}

fn key(seed: u64, li: usize, at: usize) u64 {
    return std.hash.int((seed << 48) ^ (@as(u64, li) << 40) ^ at);
}

const lanes = 16;
const V = @Vector(lanes, u32);

/// A quarter of the values (all: every one) `steps` bf16 steps up or down. Zeros, the smallest and the largest stay.
fn move(row: []u16, k: u64, steps: u8, all: bool) void {
    const k0: V = @splat(@truncate(k));
    const k1: V = @splat(@truncate(k >> 32 | 1));
    const mul: V = @splat(0x9E3779B1);
    const mix: V = @splat(0x85EBCA77);
    const by: @Vector(lanes, u16) = @splat(steps);
    const lo: @Vector(lanes, u16) = @splat(0x100);
    const hi: @Vector(lanes, u16) = @splat(0x7f00);
    var i: usize = 0;
    var count: V = std.simd.iota(u32, lanes);
    std.debug.assert(row.len % lanes == 0);
    while (i < row.len) : (i += lanes) {
        var x = (count ^ k0) *% mul;
        x ^= x >> @splat(15);
        x = (x +% k1) *% mix;
        x ^= x >> @splat(13);
        x *%= mul;
        x ^= x >> @splat(16);
        const v: @Vector(lanes, u16) = row[i..][0..lanes].*;
        const size = v & @as(@Vector(lanes, u16), @splat(0x7fff));
        const zero: V = @splat(0);
        const chosen = if (all) @as(@Vector(lanes, bool), @splat(true)) else (x & @as(V, @splat(3))) == zero;
        const fits = @select(bool, size >= lo, size < hi, @as(@Vector(lanes, bool), @splat(false)));
        const up = (x & @as(V, @splat(4))) != zero;
        const moved = @select(u16, up, v +% by, v -% by);
        row[i..][0..lanes].* = @select(u16, @select(bool, chosen, fits, @as(@Vector(lanes, bool), @splat(false))), moved, v);
        count +%= @splat(lanes);
    }
}

// ---- tests ----

const t = std.testing;

fn value(b: u16) f64 {
    return @as(f32, @bitCast(@as(u32, b) << 16));
}

/// The change's size, relative.
fn relative(was: []const u16, now: []const u16) f64 {
    var d: f64 = 0;
    var s: f64 = 0;
    for (was, now) |a, b| {
        d += (value(b) - value(a)) * (value(b) - value(a));
        s += value(a) * value(a);
    }
    return @sqrt(d / s);
}

test "TF_DS_PREFILL_KL's list" {
    const s = try Settings.parse("-,0,65535,e19:0:2048:64,5s7:767:768,12o0:143,h", 20);
    try t.expectEqual(@as(usize, 7), s.n);
    try t.expect(s.passes[0].plain() and s.passes[1].nudge.? == 0 and s.passes[2].nudge.? == 65535 and s.changes());
    try t.expectEqual(Pass{ .planted = .{ .steps = .{ .layer = 19, .from = 0, .to = 2048, .steps = 64 } } }, s.passes[3]);
    try t.expectEqual(Pass{ .nudge = 5, .planted = .{ .swap = .{ .layer = 7, .a = 767, .b = 768 } } }, s.passes[4]);
    try t.expectEqual(Pass{ .nudge = 12, .planted = .{ .old = .{ .layer = 0, .back = 143 } } }, s.passes[5]);
    try t.expect(s.passes[6].alternate and s.passes[6].plain());
    try t.expect(!(try Settings.parse("-,h", 20)).changes());
    for ([_][]const u8{ "s1:5:5", "s1:5", "s20:1:2", "o1:144", "o1", "o20:0", "hh", "5h", "x1", "e1:2:3:4e1:2:3:4" }) |bad| try t.expectError(error.BadSetting, Settings.parse(bad, 20));
    for ([_][]const u8{ "", ",", "-,", "65536", "+1", "1_0", " 1", "--", "e20:0:1:1", "e1:5:5:1", "e1:0:9", "e1:0:9:0", "e1:0:9:65", "e1:0:9:1:1", "e", "-,-,-,-,-,-,-,-,-" }) |bad|
        try t.expectError(error.BadSetting, Settings.parse(bad, 20));
}

test "a nudge is a rounding: a quarter of the values one step, as many up as down; by seed, layer and position, not by the chunk's cut" {
    const width = 4 * 5120;
    const n = 6;
    const gpa = t.allocator;
    const was = try gpa.alloc(u16, n * width);
    defer gpa.free(was);
    var prng: std.Random.DefaultPrng = .init(5);
    for (was) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().floatNorm(f32) * 3)) >> 16);
    was[0] = 0;
    was[1] = 0x8000;
    was[2] = 0x7f7f;
    was[3] = 0xff7f;
    const now = try gpa.dupe(u16, was);
    defer gpa.free(now);
    try change(.{ .nudge = 7 }, now, width, 1000, 0, 4);
    var moved: usize = 0;
    var up: usize = 0;
    var both: usize = 0; // moved in this row and in the one before it: a pattern of its own a row
    for (was, now, 0..) |a, b, i| {
        if (a == b) continue;
        try t.expect(b == a + 1 or b + 1 == a);
        moved += 1;
        up += @intFromBool(b > a);
        if (i >= width) both += @intFromBool(was[i - width] != now[i - width]);
    }
    const all: f64 = @floatFromInt(was.len);
    try t.expectApproxEqAbs(0.25, @as(f64, @floatFromInt(moved)) / all, 0.005);
    try t.expectApproxEqAbs(0.5, @as(f64, @floatFromInt(up)) / @as(f64, @floatFromInt(moved)), 0.01);
    try t.expectApproxEqAbs(1.0 / 16.0, @as(f64, @floatFromInt(both)) / @as(f64, @floatFromInt((n - 1) * width)), 0.004);
    try t.expectEqualSlices(u16, was[0..4], now[0..4]);
    // the decode check's nudge has the same size (card/forward.zig of local/egpu-kl)
    try t.expect(relative(was[width..], now[width..]) > 2.4e-3 and relative(was[width..], now[width..]) < 3.1e-3);
    // the same rows as two pieces
    const cut = try gpa.dupe(u16, was);
    defer gpa.free(cut);
    try change(.{ .nudge = 7 }, cut[0 .. 2 * width], width, 1000, 0, 4);
    try change(.{ .nudge = 7 }, cut[2 * width ..], width, 1002, 2, 4);
    try t.expectEqualSlices(u16, now, cut);
    // another seed, layer or place: another pattern
    for ([_][3]usize{ .{ 8, 4, 1000 }, .{ 7, 8, 1000 }, .{ 7, 4, 1001 } }) |o| {
        @memcpy(cut, was);
        try change(.{ .nudge = @intCast(o[0]) }, cut, width, o[2], 0, o[1]);
        try t.expect(!std.mem.eql(u16, now, cut));
    }
    @memcpy(cut, was);
    try change(.{}, cut, width, 1000, 0, 4);
    try t.expectEqualSlices(u16, was, cut);
}

test "a planted error changes its rows of the chunk alone, by its steps" {
    const width = 64;
    const was: [8 * width]u16 = @splat(0x4000);
    var now = was;
    try change(.{ .planted = .{ .steps = .{ .layer = 3, .from = 101, .to = 103, .steps = 8 } } }, &now, width, 5000, 100, 3);
    for (was, now, 0..) |a, b, i| {
        const row = i / width;
        if (row == 1 or row == 2) try t.expect(b == a + 8 or b + 8 == a) else try t.expectEqual(a, b);
    }
}

test "which chunks and layers a pass changes" {
    var x: Run = .{ .set = try Settings.parse("-,3,e5:0:9:1,7o5:3,h", 20) };
    for ([_]u8{ no_pass, 0, 1, 2, 3, 4 }) |pass| for ([_]usize{ 1023, 1024, 2048 }) |n| for ([_]bool{ false, true }) |pictures| {
        x.pass = pass;
        x.begin(0, n, pictures);
        for (0..20) |li| {
            const want = n >= 1024 and !pictures and (((pass == 1 or pass == 3) and li % 4 == 0) or ((pass == 2 or pass == 3) and li == 5));
            try t.expectEqual(want, x.changes(li));
        }
    };
}

test "chunks that stay on HIP, the ring slot that keeps its old row, two rows swapped" {
    var x: Run = .{ .set = try Settings.parse("-,h,7o5:3", 20), .pass = 1 };
    try t.expect(!x.onHip(0) and x.onHip(2048) and !x.onHip(4096));
    x.pass = 0;
    try t.expect(!x.onHip(2048) and x.takes());
    x.pass = no_pass;
    try t.expect(!x.onHip(2048) and !x.takes());
    x.pass = 2;
    x.begin(2048, 1500, false);
    try t.expectEqual(@as(?usize, 3544 % 144), x.oldRow(5));
    try t.expectEqual(@as(?usize, null), x.oldRow(4));
    var h = [_]u16{ 1, 1, 2, 2, 3, 3 };
    const swap: Pass = .{ .planted = .{ .swap = .{ .layer = 7, .a = 100, .b = 102 } } };
    try change(swap, &h, 2, 0, 200, 7);
    try change(swap, &h, 2, 0, 100, 6);
    try t.expectEqualSlices(u16, &.{ 1, 1, 2, 2, 3, 3 }, &h);
    try change(swap, &h, 2, 0, 100, 7);
    try t.expectEqualSlices(u16, &.{ 3, 3, 2, 2, 1, 1 }, &h);
    try t.expectError(error.PlantedRowsApart, change(swap, h[0..4], 2, 0, 100, 7));
}

test "a state's pieces: 20 rings, the raw stores, the pools' rows from a chunk before the chunk in hand" {
    var v: prompt.Caches = .{};
    var rings: [40]u64 = undefined;
    for (&rings, 0..) |*r, i| r.* = 0x1000000 * (i + 1);
    for (pool_layers, 1..) |l, i| {
        v.comp_codes[l] = i << 40;
        v.comp_scales[l] = i << 41;
        v.idx_codes[l] = i << 42;
        v.idx_scales[l] = i << 43;
        if (l < state_layers) {
            v.raw_kv[l] = i << 44;
            v.raw_score[l] = i << 45;
        }
    }
    var buf: [most_spans]Piece = undefined;
    const ps = pieces(&v, &rings, 512, 128, 2048, 4097, &buf);
    try t.expectEqual(@as(usize, most_spans), ps.len);
    try t.expectEqual(Piece{ .ptr = rings[19], .len = 147456 }, ps[19]);
    try t.expectEqual(Piece{ .ptr = 3 << 45, .len = 131072 }, ps[25]);
    try t.expectEqual(Piece{ .ptr = (1 << 40) + 1024 * 256, .len = 1024 * 256 }, ps[26]);
    try t.expectEqual(Piece{ .ptr = (4 << 41) + 2048 * 32, .len = 2049 * 32 }, ps[39]);
    try t.expectEqual(Piece{ .ptr = (4 << 43) + 2048 * 4, .len = 2049 * 4 }, ps[41]);
    try t.expectEqual(@as(usize, 48), @sizeOf(Kept));
}
