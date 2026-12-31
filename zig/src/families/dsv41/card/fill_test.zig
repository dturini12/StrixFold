//! fill.zig's program of a chunk on either rank, with a fake card and link and the iGPU's steps written down: their order and
//! arguments, the slab's rows as the card and the link find them (real, small Engram tables through the real read-ahead),
//! what is refused, and every fault. forward_test.zig's rig has the model. No GPU work.
const std = @import("std");
const gpu = @import("gpu");
const api = @import("fill_api.zig");
const base_api = @import("api.zig");
const fill = @import("fill.zig");
const forward_test = @import("forward_test.zig");
const prompt = @import("../prompt.zig");
const engram_prefetch = @import("../engram_prefetch.zig");
const coll = @import("../coll.zig");
const model = @import("../model.zig");
const prefill_kl = @import("../prefill_kl.zig");
const slab = api.slab;
const Chunk = api.Chunk;
const Model = model.Model;
const t = std.testing;
const gpa = std.heap.c_allocator;

const What = enum { lend, link_begin, card_begin, take, moe, give, key_store, back, attention, link_finish, card_finish, card_check, mirror, ffn, head };
/// part and layer, or a move's positions; at, n: the rows m.ch stands for.
const Ev = struct { what: What, a: usize = 0, b: usize = 0, at: usize = 0, n: usize = 0 };

const Rec = struct {
    var got: std.ArrayList(Ev) = .empty;
    /// The call of this kind that fails.
    var fail: ?struct { what: What, skip: usize = 0 } = null;
    var c: Chunk = undefined; // as the link's threads were given it
    var rig: *Rig = undefined;
    var late: usize = 0; // waits for the card or the link begun under the host's fault with the rounds' slab not told yet

    fn waits() void {
        const s = &rig.j.side;
        late += @intFromBool(s.mem.s.fault(.host) != null and !s.base.mem.failed());
    }

    fn note(e: Ev) error{Refused}!void {
        got.append(gpa, e) catch @panic("test memory");
        if (fail) |*f| if (f.what == e.what) {
            if (f.skip == 0) return error.Refused;
            f.skip -= 1;
        };
    }
    fn step(what: What, a: usize, b: usize) error{Refused}!void {
        const ch = &rig.r.m.ch;
        return note(.{ .what = what, .a = a, .b = b, .at = ch.start, .n = ch.n });
    }

    // fill.zig's H
    pub fn lend(_: *fill.Join, _: *Model, base: usize, upto: usize) !void {
        return note(.{ .what = .lend, .a = base, .b = upto });
    }
    pub fn mirror(_: *fill.Join, _: *Model, base: usize, from: usize, to: usize) !void {
        return note(.{ .what = .mirror, .a = base, .at = from, .n = to - from });
    }
    pub fn take(_: *fill.Join, _: *Model, _: *const Chunk, p: usize, l: usize) !void {
        return step(.take, p, l);
    }
    pub fn moe(_: *fill.Join, _: *Model, l: usize) !void {
        return step(.moe, 0, l);
    }
    pub fn give(_: *fill.Join, _: *Model, _: *const Chunk, p: usize, l: usize) !void {
        return step(.give, p, l);
    }
    pub fn keyStore(_: *Model, sh: *prompt.Shared) !void {
        sh.kv_layer = slab.layers;
        return step(.key_store, 0, slab.layers);
    }
    pub fn back(_: *fill.Join, _: *Model, _: *const Chunk) !void {
        return step(.back, 0, 0);
    }
    pub fn attention(_: *Model, sh: *prompt.Shared, l: usize, floor: usize) !void {
        std.debug.assert(sh.kv_layer.? == slab.layers);
        return step(.attention, floor, l);
    }
    pub fn ffn(_: *Model, l: usize) !void {
        return step(.ffn, 0, l);
    }
    pub fn head(_: *Model, _: []const i32) !void {
        return step(.head, 0, 0);
    }

    // the link and the card
    fn linkBegin(_: *anyopaque, x: *const Chunk) anyerror!void {
        const s = &rig.j.side;
        std.debug.assert(x.epoch == s.epoch and std.meta.eql(s.mem.chunk().*, x.*)); // (published)
        c = x.*;
        return note(.{ .what = .link_begin });
    }
    /// Every message of this rank's list goes out, as the senders do it: the host's rows once their flags are up (the others'
    /// flags are the fakes').
    fn linkFinish(_: *anyopaque) coll.Error!void {
        const m = rig.j.side.mem;
        waits();
        note(.{ .what = .link_finish }) catch return error.PeerLost;
        if (rig.r.j.side.rank == 1) for (0..slab.engram_layers) |j| for (0..c.parts) |p| rig.landed(m, .eg1, p, j) catch return error.CollectiveFailed;
        if (m.s.failed()) return error.CollectiveFailed;
    }
    fn cardBegin(_: *anyopaque, x: *const Chunk) anyerror!void {
        std.debug.assert(std.meta.eql(c, x.*));
        return note(.{ .what = .card_begin });
    }
    fn cardFinish(_: *anyopaque) anyerror!void {
        const m = rig.j.side.mem;
        waits();
        try note(.{ .what = .card_finish });
        for (0..c.parts) |p| {
            rig.landed(m, .emb, p, 0) catch return error.DeviceFault;
            for (0..slab.engram_layers) |j| rig.landed(m, .eg0, p, j) catch return error.DeviceFault;
        }
    }
    fn cardCheck(_: *anyopaque) coll.Error!void {
        note(.{ .what = .card_check }) catch return error.CollectiveFailed;
    }
};

const Rig = struct {
    r: forward_test.Rig,
    j: fill.Join,
    seq: []i32,
    want: [2][]u16, // this rank's Engram rows of every position
    ring: *engram_prefetch.Ring,

    const total = 9000;

    fn init(x: *Rig, rank: u32, ring: bool) !void {
        try x.r.init(rank);
        const m = &x.r.m;
        const a = x.r.arena.allocator();
        const h = &x.r.j.eh;
        m.cfg = x.r.c;
        m.eng.c = &m.cfg;
        m.eh = try prompt.EngramHost.init(a, &m.cfg, h.hasher, h.tables, h.pool, rank, 2, model.chunk_rows);
        m.ahead = null;
        m.ahead_planned = false;
        m.pre_engram = null;
        x.ring = try engram_prefetch.Ring.init(gpa, t.io, model.chunk_rows, slab.eg_k, 2, false, rank);
        m.eprefetch = if (ring) x.ring else null;
        x.seq = try a.alloc(i32, total);
        var rng: std.Random.DefaultPrng = .init(77);
        for (x.seq) |*id| id.* = rng.random().intRangeLessThan(i32, 0, 64);
        for (&x.want) |*w| w.* = try a.alloc(u16, total * slab.eg_k);
        try x.read();
        m.fill_seq = x.seq;
        m.ch.cap = slab.part_rows;
        try x.view(2, 4096);
        x.j = .{ .side = .{ .base = &x.r.j.side, .mem = try api.Fill.map(rank), .hip = 0, .kernels = undefined, .link = .{ .ptr = x, .vtable = &.{ .begin = Rec.linkBegin, .finish = Rec.linkFinish } }, .card = if (rank == 0) .{ .ptr = x, .vtable = &.{ .begin = Rec.cardBegin, .finish = Rec.cardFinish, .check = Rec.cardCheck, .image = undefined, .pool = undefined, .close = undefined } } else null } };
        x.j.side.mem.init(rank, 500 * std.time.ns_per_ms);
        m.card_fill = &x.j;
        Rec.rig = x;
        Rec.fail = null;
        Rec.got.clearRetainingCapacity();
    }

    /// want, by another way than the chunk's: a chunk of its own for each stretch.
    fn read(x: *Rig) !void {
        const m = &x.r.m;
        const a = x.r.arena.allocator();
        const h = &x.r.j.eh;
        const rank = x.r.j.side.rank;
        var other = try prompt.EngramHost.init(a, &m.cfg, h.hasher, h.tables, h.pool, rank, 2, 1000);
        for (0..total / 1000) |k| {
            prompt.engramReadAheadAll(&other, &m.cfg, x.seq[0 .. (k + 1) * 1000], k * 1000, 1000);
            if (other.ahead_err) |err| return err;
            for (x.want, other.ahead_rows) |w, got| @memcpy(w[k * 1000 * slab.eg_k ..][0 .. 1000 * slab.eg_k], got[0 .. 1000 * slab.eg_k]);
        }
    }

    fn view(x: *Rig, slot: usize, base: usize) !void {
        const m = &x.r.m;
        m.fill_slot = slot;
        m.view = m.caches;
        m.view.slots = 1;
        m.view.cap = m.caches.cap - base;
        m.ch.spans = &.{};
    }

    fn deinit(x: *Rig) void {
        x.r.m.joinAhead();
        x.ring.deinit();
        x.j.side.mem.unmap();
        x.r.deinit();
    }

    fn chunk(x: *Rig, start: usize, n: usize, replay: usize) !bool {
        return x.j.runWith(Rec, &x.r.m, x.seq[0 .. start + n], start, n, replay);
    }

    /// The part's flag, awaited, then its bytes: the embedding rows, or this rank's Engram rows.
    fn landed(x: *Rig, m: api.Fill, region: slab.Region, p: usize, j: usize) !void {
        const c = &Rec.c;
        const t0 = std.Io.Timestamp.now(t.io, .awake).nanoseconds;
        while (!m.s.isUp(slab.flagAt(region, p, j), c.epoch)) {
            if (m.s.failed()) return error.Fault;
            if (std.Io.Timestamp.now(t.io, .awake).nanoseconds - t0 > 20 * std.time.ns_per_s) return error.NeverUp;
            std.Thread.yield() catch {};
        }
        const at = @as(usize, @intCast(c.start)) + c.part(p).first;
        const got = m.bytesAt(c, region, p, j);
        if (region == .emb) {
            for (0..c.part(p).n) |i| try t.expectEqualSlices(u8, std.mem.sliceAsBytes(x.r.embed[@as(usize, @intCast(x.seq[at + i])) * slab.hidden ..][0..slab.hidden]), got[i * slab.x_row ..][0..slab.x_row]);
        } else try t.expect(std.mem.eql(u8, got, std.mem.sliceAsBytes(x.want[j][at * slab.eg_k ..][0 .. c.part(p).n * slab.eg_k])));
    }
};

/// fill_api's ORDER, written out from the chunk's numbers alone.
fn expectOrder(rank: u32, base: usize, start: usize, n: usize, replay: usize) !void {
    var want: std.ArrayList(Ev) = .empty;
    defer want.deinit(gpa);
    const parts: usize = if (n >= 1536) 3 else 2;
    try want.append(gpa, .{ .what = .lend, .a = base, .b = start });
    try want.append(gpa, .{ .what = .link_begin });
    if (rank == 0) try want.append(gpa, .{ .what = .card_begin });
    const cut = &Rec.c.cut;
    for (0..parts) |p| try t.expect(cut[p] % 128 == 0 and cut[p + 1] > cut[p] and cut[p + 1] - cut[p] <= 1024);
    try t.expect(cut[0] == 0 and cut[parts] == n);
    for (0..20) |l| for (0..parts) |p| for ([_]What{ .take, .moe, .give }) |w| try want.append(gpa, .{ .what = w, .a = if (w == .moe) 0 else p, .b = l, .at = start + cut[p], .n = cut[p + 1] - cut[p] });
    for (0..parts) |p| for ([_]What{ .take, .key_store }) |w| try want.append(gpa, .{ .what = w, .a = if (w == .take) p else 0, .b = 20, .at = start + cut[p], .n = cut[p + 1] - cut[p] });
    const from = @max(start, replay);
    const rows = (start + n) -| from;
    if (rows > 0) {
        try want.append(gpa, .{ .what = .back, .at = from, .n = rows });
        try want.append(gpa, .{ .what = .attention, .a = replay, .b = 20, .at = from, .n = rows });
    }
    try want.append(gpa, .{ .what = .link_finish });
    if (rank == 0) for ([_]What{ .card_finish, .card_check }) |w| try want.append(gpa, .{ .what = w });
    try want.append(gpa, .{ .what = .mirror, .a = base, .at = start, .n = n });
    if (rows > 0) {
        for (20..40) |l| {
            if (l > 20) try want.append(gpa, .{ .what = .attention, .a = replay, .b = l, .at = from, .n = rows });
            try want.append(gpa, .{ .what = .ffn, .b = l, .at = from, .n = rows });
        }
        try want.append(gpa, .{ .what = .head, .at = from, .n = rows });
    }
    for (want.items, 0..) |w, i| {
        if (i >= Rec.got.items.len) return error.TooFew;
        try t.expectEqual(w, Rec.got.items[i]);
    }
    try t.expectEqual(want.items.len, Rec.got.items.len);
}

test "a chunk's program on both ranks: order, parts, the decoder's rows, the host's rows in the slab, chunk after chunk" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    for ([_]u32{ 0, 1 }) |rank| for ([_]bool{ true, false }) |ring| {
        var x: Rig = undefined;
        try x.init(rank, ring);
        defer x.deinit();
        const m = &x.r.m;
        const len = 8000;
        m.fill_seq = x.seq[0..len];
        const replay = len - 128;
        // whole chunks, one HIP would have read between them, short ones, and the last with the decoder's rows in it
        for ([_][2]usize{ .{ 0, 2048 }, .{ 2048, 2048 }, .{ 4608, 1536 }, .{ 6144, 1856 } }, 1..) |at, k| {
            Rec.got.clearRetainingCapacity();
            const reached = try x.chunk(at[0], at[1], replay);
            errdefer std.debug.print("rank {d} ring {} chunk {any}\n", .{ rank, ring, at });
            try t.expectEqual(at[0] + at[1] == len, reached);
            try expectOrder(rank, 4096, at[0], at[1], replay);
            try t.expect(x.j.side.epoch == k and !x.j.side.mem.s.failed() and x.j.feed.thread == null);
            try t.expectEqual(at[0] + at[1] < len, m.ahead_planned); // (preRead's plan, as after a HIP chunk)
            try x.j.settle(m);
        }
        // a prompt that ends in the middle of a part; odd rows; two parts; all 128 rows and one alone
        for ([_][2]usize{ .{ 1025, 1025 - 128 }, .{ 1535, 1407 }, .{ 2047, 2046 }, .{ 1024, 1024 } }) |y| {
            Rec.got.clearRetainingCapacity();
            m.joinAhead();
            m.fill_seq = x.seq[0..y[0]];
            try t.expectEqual(y[1] < y[0], try x.chunk(0, y[0], y[1]));
            try expectOrder(rank, 4096, 0, y[0], y[1]);
        }
    };
}

test "random prompts: what rank 0 sends to the card rank 1 accepts, with the same descriptor; it refuses the rest before anything changes" {
    var j: fill.Join = undefined;
    var rng: std.Random.DefaultPrng = .init(5);
    const q = rng.random();
    var on: usize = 0;
    for (0..20000) |_| {
        const len = q.intRangeAtMost(usize, 1, 300000);
        const start = q.uintLessThan(usize, len);
        const n = @min(2048 - start % 2048, len - start); // (chunkBegin's)
        const replay = len -| 128;
        const plain = q.uintLessThan(u8, 8) != 0;
        const card = j.eligible(start, n, replay, plain);
        const base = 2048 * q.uintLessThan(usize, 100);
        const ranks = [2]error{BadChunk}!Chunk{ slab.describe(3, base, start, n, replay), slab.describe(3, base, start, n, replay) };
        if (card) {
            on += 1;
            try t.expect(plain and n >= 1024 and start % 2 == 0);
            try t.expectEqual(try ranks[0], try ranks[1]);
        } else if (plain) try t.expectError(error.BadChunk, ranks[1]);
    }
    try t.expect(on > 4000 and on < 16000);
}

test "a chunk that does not fit is refused on both ranks and leaves everything as it was" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    for ([_]u32{ 0, 1 }) |rank| {
        var x: Rig = undefined;
        try x.init(rank, true);
        defer x.deinit();
        const m = &x.r.m;
        const one = [_]prompt.Span{.{ .at = 0, .len = 1, .row = 0 }};
        for (0..7) |k| {
            try x.view(2, 4096);
            var start: usize = 0;
            var n: usize = 2048;
            var replay: usize = 1 << 20;
            const id = x.seq[100];
            defer x.seq[100] = id;
            switch (k) {
                0 => n = 1023,
                1 => start = 1025,
                2 => replay = 1900, // more rows for the decoder than its window
                3 => m.ch.spans = &one,
                4 => x.seq[100] = -1,
                5 => x.seq[100] = 129280,
                else => m.view.cap = 2047,
            }
            try t.expectError(error.BadChunk, x.chunk(start, n, replay));
        }
        try t.expect(x.j.side.epoch == 0 and Rec.got.items.len == 0 and !x.j.side.mem.s.failed() and !x.r.j.side.mem.failed());
        try x.view(2, 4096);
        try t.expect(!try x.chunk(0, 2048, 1 << 20));
    }
}

test "every step that fails once the chunk is published ends the pair: the fault in both slabs, card and link finished, no thread left" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const level = t.log_level;
    t.log_level = .err; // (the expected warnings)
    defer t.log_level = level;
    for ([_]u32{ 0, 1 }) |rank| for (std.enums.values(What)) |w| {
        if (w == .lend or rank == 1 and (w == .card_begin or w == .card_finish or w == .card_check)) continue;
        errdefer std.debug.print("rank {d}: {s}\n", .{ rank, @tagName(w) });
        var x: Rig = undefined;
        try x.init(rank, true);
        defer x.deinit();
        x.r.m.fill_seq = x.seq[0..2048];
        Rec.fail = .{ .what = w, .skip = if (w == .give or w == .ffn) 5 else 0 };
        Rec.late = 0;
        try t.expectError(error.CollectiveFailed, x.chunk(0, 2048, 1920));
        try t.expect(x.j.side.mem.s.failed() and x.r.j.side.mem.failed() and x.j.feed.thread == null);
        var ends: [2]usize = @splat(0);
        for (Rec.got.items) |e| {
            ends[0] += @intFromBool(e.what == .link_finish);
            ends[1] += @intFromBool(e.what == .card_finish);
        }
        try t.expect(ends[0] > 0 and (rank == 1 or ends[1] > 0));
        try t.expectEqual(0, Rec.late);
        // the pair is over: neither a chunk nor a round starts
        Rec.fail = null;
        const n = Rec.got.items.len;
        try t.expectError(error.CollectiveFailed, x.chunk(0, 2048, 1920));
        try t.expectEqual(n, Rec.got.items.len);
        try t.expect(x.r.m.contextFailed() == false); // (this rank's stream does come to its end)
    };
}

test "a fault another writer raises, and Engram rows that cannot be read, end the chunk the same way" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const level = t.log_level;
    t.log_level = .err;
    defer t.log_level = level;
    for ([_]u32{ 0, 1 }) |rank| for (0..2) |k| {
        var x: Rig = undefined;
        try x.init(rank, k == 0);
        defer x.deinit();
        const s = &x.j.side;
        if (k == 0) {
            // the iGPU's take gives up after the link and the card are done: only the last look sees it
            s.mem.s.fail(.igpu, .{ .why = .timeout, .at = slab.Region.xf.at(), .group = 2, .layer = 7 });
        } else {
            const eh = &x.r.m.eh.?;
            eh.ahead_start = 0;
            eh.ahead_n = 2048;
            eh.ahead_ready = .{ false, false };
            x.r.m.ahead = try std.Thread.spawn(.{}, struct {
                fn run(h: *prompt.EngramHost) void {
                    h.ahead_err = error.ReadFailed;
                }
            }.run, .{eh});
        }
        try t.expectError(error.CollectiveFailed, x.chunk(0, 2048, 1 << 20));
        const f = s.mem.s.fault(if (k == 0) .igpu else .host).?;
        try t.expectEqualStrings(if (k == 0) "xf" else if (rank == 0) "eg0" else "eg1", slab.atName(f.at));
        try t.expect(x.r.j.side.mem.failed());
    };
}

test "another prompt over a range read before gets its own Engram rows, with the ring and without" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    for ([_]u32{ 0, 1 }) |rank| for ([_]bool{ false, true }) |ring| {
        errdefer std.debug.print("rank {d} ring {}\n", .{ rank, ring });
        var x: Rig = undefined;
        try x.init(rank, ring);
        defer x.deinit();
        const m = &x.r.m;
        // 1: a prompt of one chunk, nothing read ahead; 2: one dropped with its next chunk read ahead; each time the next prompt
        // is in the same slot, its ids in the same memory
        for ([_][3]usize{ .{ 1024, 0, 0 }, .{ 5000, 0, 1024 } }, 0..) |y, k| {
            m.fill_seq = x.seq[0..y[0]];
            _ = try x.chunk(y[1], 1024, 1 << 20);
            m.joinAhead(); // (Lanes.closeFill, followPassEnd)
            for (x.seq) |*id| id.* = @mod(id.* + 1 + @as(i32, @intCast(k)), 64);
            try x.read();
            m.fill_seq = x.seq[0 .. y[2] + 1024];
            _ = try x.chunk(y[2], 1024, 1 << 20);
            m.joinAhead();
        }
    };
}

test "an Engram read that never ends holds a failed chunk no longer than any other wait, and nothing is freed under it" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const level = t.log_level;
    t.log_level = .err;
    defer t.log_level = level;
    const Read = struct {
        var over: std.atomic.Value(bool) = .init(false);
        var began: i96 = 0;
        fn now() i96 {
            return std.Io.Timestamp.now(t.io, .awake).nanoseconds;
        }
        fn run() void { // (6 s, so that a join without a limit fails the test and does not hang it)
            while (!over.load(.acquire) and now() - began < 6 * std.time.ns_per_s) std.Thread.yield() catch {};
        }
    };
    for ([_]u32{ 0, 1 }) |rank| {
        var x: Rig = undefined;
        try x.init(rank, false);
        defer x.deinit();
        Read.over.store(false, .release);
        Read.began = Read.now();
        x.r.m.eh.?.ahead_start = 0;
        x.r.m.eh.?.ahead_n = 2048;
        x.r.m.ahead = try std.Thread.spawn(.{}, Read.run, .{});
        Rec.fail = .{ .what = .take };
        // the card and the link end by the fault, before their rows came
        try t.expectError(error.CollectiveFailed, x.chunk(0, 2048, 1 << 20));
        const took = Read.now() - Read.began;
        const left = x.j.feed.thread != null;
        const failed = x.r.m.contextFailed();
        Read.over.store(true, .release);
        if (x.j.feed.thread) |th| th.join();
        x.j.feed.thread = null;
        x.r.j.hung = false;
        try t.expect(took < 4 * std.time.ns_per_s);
        try t.expect(left and failed and x.r.j.side.mem.failed());
    }
}

test "TF_DS_PREFILL_KL's pass h keeps every second chunk on HIP, the others go where they would without it" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var x: Rig = undefined;
    try x.init(0, true);
    defer x.deinit();
    const m = &x.r.m;
    m.prefill_kl = null;
    defer m.prefill_kl = null;
    for ([_]?u8{ null, 0, 1, prefill_kl.no_pass }) |pass| {
        m.prefill_kl = if (pass) |p| .{ .set = try prefill_kl.Settings.parse("-,h", 20), .pass = p } else null;
        for (0..4) |k| try t.expectEqual(pass == null or pass.? != 1 or k % 2 == 0, m.cardTakes(k * 2048, 2048, 1 << 20, true));
        try t.expect(!m.cardTakes(0, 1000, 1 << 20, true));
    }
}
