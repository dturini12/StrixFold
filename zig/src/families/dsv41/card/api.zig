//! Decode rounds on the card: the types and calls the packages build against (out/egpu-port-20261229/PLAN.md item 10).
//! slab.zig has the shared memory: layout, flags, faults, the round's descriptor, the link's messages.
//!
//! How the parts fit. A rank with CARD=1 has one Side. Card and Link are interfaces (a pointer and a vtable, as coll.Coll):
//! their files hand out an opener, so no file here names CUDA (rank 1's binary must not) and a test puts a fake in
//! their place. igpu, state and rounds are plain functions: the stubs below fix their signatures; the real ones live in
//! card/igpu.zig, card/state.zig and card/forward.zig, each with `comptime { api.same(@This(), api.igpu); }`.
//!
//! Threads. ONE host thread per rank (the one that runs Model.verify) makes every call here. Besides it there are
//! the link's threads, which touch the slab and the socket, never a GPU driver, and the card's one, which queues a
//! round's launches and nothing else: they take 2 ms, and the iGPU must start beside them.
//!
//! Errors. A failure once a round is published ends the pair: write the slab fault (slab.fail) so every waiter returns,
//! then return error.CollectiveFailed, which lanes.zig's broken() and ended() already take. An error before publish()
//! (error.BadRound, error.CheckModeWithCard) leaves everything as it was. There is no fallback to round.forward.
const std = @import("std");
const gpu = @import("gpu");
const coll = @import("../coll.zig");
const prompt = @import("../prompt.zig");
const round = @import("../round.zig");
pub const slab = @import("slab.zig");
pub const Desc = slab.Desc;
pub const Slab = slab.Slab;

pub const max_streams = 16; // (lanes.max_streams: a pool's slots at most)

/// The card, on rank 0 only (card.zig, over CUDA). It owns its context, two streams, modules, weights, pools, rings.
/// Every call makes its context current itself and leaves none current behind.
pub const Card = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const Dir = enum { from_card, to_card };
    pub const VTable = struct {
        /// Hands the whole round to the card's thread, which queues it on both streams (embedding, 40 layers a group, taps, head),
        /// and returns at once: a launch refused there is a slab fault by .host, logged by name, and check's error. Call after
        /// slab.publish and after the embedding rows are in the slab; the Engram rows may still be on their way (their
        /// flags hold the card's Engram layers back). d is copied. Nothing may be loaded or
        /// allocated here: a module load behind a waiting kernel hangs.
        queueRound: *const fn (ptr: *anyopaque, d: *const Desc) anyerror!void,
        /// Blocks until everything is queued and both streams are idle. Bounded, because every kernel's wait is.
        finish: *const fn (ptr: *anyopaque) anyerror!void,
        /// After finish: a driver error, a refused launch, a kernel's own err word, or a NaN or infinite logit
        /// since the last check (also as a slab fault, by .host), each named on a line.
        check: *const fn (ptr: *anyopaque) coll.Error!void,
        /// After finish of a .candidates round whose rows carry a NaN flag: the round's logits [rows, vocab] to
        /// slab.logits_off. They stay on the card until the next queueRound. Blocks.
        logits: *const fn (ptr: *anyopaque, rows: usize) anyerror!void,
        /// Slot `slot`'s image (slab.image_bytes, Model.snapCopy's order) between the card and staging buffer `buf`. Blocks.
        image: *const fn (ptr: *anyopaque, dir: Dir, slot: usize, buf: usize) anyerror!void,
        /// The pool rows slab.poolSpans(base, from, to) lists, the same way. Blocks.
        pool: *const fn (ptr: *anyopaque, dir: Dir, base: usize, from: usize, to: usize, buf: usize) anyerror!void,
        /// Frees everything, the slab's CUDA registration too (the memory itself is Side's). Not with a round in flight.
        close: *const fn (ptr: *anyopaque) void,
    };

    pub fn queueRound(c: Card, d: *const Desc) !void {
        return c.vtable.queueRound(c.ptr, d);
    }
    pub fn finish(c: Card) !void {
        return c.vtable.finish(c.ptr);
    }
    pub fn check(c: Card) coll.Error!void {
        return c.vtable.check(c.ptr);
    }
    pub fn logits(c: Card, rows: usize) !void {
        return c.vtable.logits(c.ptr, rows);
    }
    pub fn image(c: Card, dir: Dir, slot: usize, buf: usize) !void {
        return c.vtable.image(c.ptr, dir, slot, buf);
    }
    pub fn pool(c: Card, dir: Dir, base: usize, from: usize, to: usize, buf: usize) !void {
        return c.vtable.pool(c.ptr, dir, base, from, to, buf);
    }
    pub fn close(c: Card) void {
        c.vtable.close(c.ptr);
    }
};

/// What Card.open needs. The strings live as long as the card.
pub const CardOptions = struct {
    lib: [:0]const u8, // TF_DS_CARD_LIB: libcuda
    weights: []const u8, // TF_DS_CARD_WEIGHTS: the joined card file (cache.zig)
    key: []const u8, // the 40 characters that file must carry: rank 0's cache's content key, then rank 1's
    streams: usize, // slots of rings and raw stores
    pool: usize, // positions of the pool
    context: usize, // the most positions a stream reaches (the RoPE tables, which need 17 rows more; the index's buckets)
    tables: []const u8, // the directory of rope-{plain,compressed}-{cos,sin}.f32 (Options.kit_dir)
    print: ?u64, // cache.fingerprint of rank 0's open cache, which the file must name; null: a test without the caches
    print1: ?u64 = null,
    engram: bool = true, // false: a test without the Engram layers' weights
};
/// card.zig's `open`, given to the model by the server's root (as Options.open_coll). It registers `mem` with CUDA, loads every
/// module and weight, and runs the start checks; each failure is one log line `dsv41: CARD=1 needs ...`.
pub const OpenCard = *const fn (gpa: std.mem.Allocator, io: std.Io, mem: Slab, o: *const CardOptions) anyerror!Card;

/// The ranks' second connection, on both ranks (link.zig). It owns the sockets and a sender and a receiver thread a cable.
pub const Link = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// After slab.publish, before any GPU work of the round: both threads run the round d. The sender takes
        /// slab.toRank1 (rank 1: toRank0) from i = 0: waits for the message's flag, sends Wire and parts. The receiver
        /// takes the other list: reads Wire, checks it whole, reads the parts into this slab, raises the flag.
        begin: *const fn (ptr: *anyopaque, d: *const Desc) anyerror!void,
        /// Blocks until both lists are done, or a fault. After it neither thread touches the slab or the socket.
        finish: *const fn (ptr: *anyopaque) coll.Error!void,
        /// One message now, on the caller's thread; site.kind is .state. Only between finish and begin.
        push: *const fn (ptr: *anyopaque, site: slab.Site, bytes: []const u8) coll.Error!void,
        /// The peer's next message, which must be `site` with exactly out.len bytes (else Mismatch). The same limits.
        pull: *const fn (ptr: *anyopaque, site: slab.Site, out: []u8) coll.Error!void,
        /// Joins the threads, closes the socket. Raises the .closed fault first if a round is in flight.
        close: *const fn (ptr: *anyopaque) void,
    };

    pub fn begin(l: Link, d: *const Desc) !void {
        return l.vtable.begin(l.ptr, d);
    }
    pub fn finish(l: Link) coll.Error!void {
        return l.vtable.finish(l.ptr);
    }
    pub fn push(l: Link, site: slab.Site, bytes: []const u8) coll.Error!void {
        return l.vtable.push(l.ptr, site, bytes);
    }
    pub fn pull(l: Link, site: slab.Site, out: []u8) coll.Error!void {
        return l.vtable.pull(l.ptr, site, out);
    }
    pub fn close(l: Link) void {
        l.vtable.close(l.ptr);
    }
};

pub const LinkOptions = struct {
    rank: u32, // 0 listens, 1 connects (link.zig's Link.listen and connect)
    ip: [4]u8, // rank 0's address on the cable
    ip2: ?[4]u8 = null, // its address on the second cable: every message of a round in halves, one a cable (null: one cable)
    port: u16, // and the ones after it: a socket per direction and cable
    identity: []const u8 = "", // plan text and kit hash: equal on both ranks, or the link does not open
    open_s: u32 = 60, // how long either waits for the other
    progress_ns: u64, // TF_COLL_PROGRESS_MS: a message begun must move
    send_cpu: ?u16 = null, // the threads' cores (null: not pinned)
    recv_cpu: ?u16 = null,
    send_cpu2: ?u16 = null, // the second cable's
    recv_cpu2: ?u16 = null,
};
pub const OpenLink = *const fn (gpa: std.mem.Allocator, io: std.Io, mem: Slab, o: *const LinkOptions) anyerror!Link;

/// Who holds a slot's newest rows. Both ranks keep it alike: rounds and frames reach them in the same order.
pub const Slot = struct {
    owner: enum { hip, card } = .hip,
    base: usize = 0,
    /// While the card owns it: HIP's pool rows are current for positions [0, hip_to); even.
    hip_to: usize = 0,
};

/// One rank's part of the card rounds; Model holds a pointer (null: CARD=0, and nothing of this runs).
pub const Side = struct {
    gpa: std.mem.Allocator,
    rank: u32,
    mem: Slab,
    hip: u64, // the slab's address for HIP kernels
    kernels: igpu.Kernels,
    link: Link,
    card: ?Card, // rank 0
    embed: []const u16 = &.{}, // rank 0: the embedding [vocab, hidden] bf16, mapped from the rank cache
    epoch: u32 = 0, // the last round published
    slots: [max_streams]Slot = @splat(.{}),
    igpu_graphs: ?*anyopaque = null,
};

/// The round's descriptor from the rows Model.verify gets, on both ranks. Rows keep today's order: the windows one
/// after the other as Built.build laid them, positions ascending in each.
pub fn describe(epoch: u32, rows: round.Rows, head: round.HeadMode, context_cap: usize, taps: bool) error{ BadRound, CheckModeWithCard }!Desc {
    const n = rows.ids.len;
    if (n == 0 or n > slab.max_rows or rows.pos.len != n) return error.BadRound;
    const out: slab.HeadOut = switch (head) {
        .full => .full,
        .argmax => .argmax,
        .candidates => .candidates,
        .check, .check_candidates => return error.CheckModeWithCard,
    };
    if (out == .candidates and (rows.want == 0 or rows.want > round.cand_slots)) return error.BadRound;
    const s = slab.split(n);
    var d: Desc = .{
        .epoch = epoch,
        .rows = @intCast(n),
        .groups = s.groups,
        .start = s.start,
        .count = s.count,
        .head = @backingInt(out),
        .want = if (out == .candidates) rows.want else 0,
        .taps = @intFromBool(taps),
        .streams = @intCast(if (rows.windows) |w| w.len else 1),
        .bucket = 0,
    };
    var deepest: usize = 0;
    for (0..n) |i| {
        if (rows.pos[i] < 0) return error.BadRound;
        d.id[i] = rows.ids[i];
        d.pos[i] = rows.pos[i];
        d.slot[i] = if (rows.slots) |v| v[i] else 0;
        d.base[i] = if (rows.bases) |v| v[i] else rows.base;
        d.end[i] = if (rows.ends) |v| v[i] else rows.end;
        deepest = @max(deepest, @as(usize, @intCast(rows.pos[i])) + 1);
    }
    d.bucket = @intCast(round.bucketFor(deepest, context_cap));
    return d;
}

/// After both GPUs and the link are idle: any writer's fault, each logged on a line, as the error that ends the pair.
pub fn checkSlab(mem: Slab) coll.Error!void {
    if (!mem.failed()) return;
    for (std.enums.values(slab.By)) |b| if (mem.fault(b)) |f|
        std.log.warn("dsv41: card round {d}: the {s} gave up: why {d}, waiting for {d}, group {d}, layer {d}", .{ mem.desc().epoch, @tagName(b), @backingInt(f.why), @backingInt(f.at), f.group, f.layer });
    return error.CollectiveFailed;
}

/// The iGPU's side of a round (igpu.zig, kernels in card.hip).
pub const igpu = struct {
    /// card.hip's kernels. Each reads the epoch, the group's rows and head.wait_ns from the slab, so a launch is the
    /// same every round. None touches its data once a fault is set.
    pub const Kernels = struct {
        /// (slab, group, layer, x, pick, wts): waits PUB, copies the three to the device
        take: gpu.Function,
        /// (slab, group, layer, own): rank 0: waits R1, sum = own + part 1 in fp32, raises RET
        give: gpu.Function,
        /// (slab, group, layer, own): rank 1: part 1 = own, raises R1
        give1: gpu.Function,
        /// (slab, group, taps, tok, cand, logits): waits TAPS and, on rank 0, HEAD; copies the group's rows
        tail: gpu.Function,
    };

    /// Queues the round's iGPU work on e.s, eagerly, and returns: for l in 0..40, for each group: take, the routed
    /// experts, give (rank 1: give1); then tail. rank is e.comm.rank.
    ///  - Experts: exl3_experts.decode with ch.xsd at slots = 6 and split_rows = e.experts_split.layers, on rd.x, rd.pick,
    ///    rd.mw (contiguous [R, 6], as published: no compactSlots), out = rd.pm. A table that still holds the shared
    ///    expert (id 384) is fine: no pick names it.
    ///  - tail, both ranks: rd.taps [R, 3, 5120] in the round's row order. rank 0: rd.amax (argmax), rd.logits (full), or
    ///    rd.hcr (candidates): rank 0's block = the card's lists (ids of the whole vocabulary: round.mergeCandidates adds
    ///    0), rank 1's block = flag 0 and pairs (-inf, 0xffffffff). rank 1: rd.hcr's flags 0, so that verify's NaN
    ///    fallback never starts a gather there.
    pub fn queue(k: *const Kernels, hip: u64, e: *const prompt.Engine, rd: *round.Round, ch: *const prompt.Chunk, d: *const Desc) anyerror!void {
        _ = .{ k, hip, e, rd, ch, d };
        return error.NotBuilt;
    }
};

/// A stream's state between HIP and the card (state.zig). Between rounds only, HIP's stream synchronized by the callee.
/// Bytes pass through the slab's two staging buffers, laid out by slab.poolSpans and Model.snapCopy.
pub const state = struct {
    /// First on the link for a toHip: what rank 1 must take. Then the image, then the pieces of [from, to) in order.
    pub const Move = extern struct { slot: u64, base: u64, from: u64, to: u64 };

    /// Rank 0, before a round: slot `slot`'s image and its extent's rows [from, to), HIP to card. No link traffic: rank 1's
    /// HIP state is rank 0's. The caller passes from = 0 (see Slot) and to = the stream's start.
    pub fn toCard(s: *Side, e: *const prompt.Engine, cs: *const prompt.Caches, rings: []const u64, slot: usize, base: usize, from: usize, to: usize) anyerror!void {
        _ = .{ s, e, cs, rings, slot, base, from, to };
        return error.NotBuilt;
    }

    /// Rank 0: the same, card to HIP and to rank 1 (Move, image, pieces pushed). The card stays the owner: this is a copy.
    pub fn toHip(s: *Side, e: *const prompt.Engine, cs: *const prompt.Caches, rings: []const u64, slot: usize, base: usize, from: usize, to: usize) anyerror!void {
        _ = .{ s, e, cs, rings, slot, base, from, to };
        return error.NotBuilt;
    }

    /// Rank 1's half of toHip: pulls Move (its slot must be `slot`), then the bytes, into its HIP state.
    pub fn follow(s: *Side, e: *const prompt.Engine, cs: *const prompt.Caches, rings: []const u64, slot: usize) anyerror!void {
        _ = .{ s, e, cs, rings, slot };
        return error.NotBuilt;
    }
};

/// The round, in round.forward's place in Model.verify (forward.zig).
pub const rounds = struct {
    /// Both ranks' arguments. rows.windows is set (Engram's n-grams). eh covers BOTH ranks' columns (lo 0, hi 24: rank 0's
    /// first), rank 1 only: it reads the round's Engram rows for the card. taps: the drafter is open.
    pub const In = struct {
        e: *const prompt.Engine,
        rd: *round.Round,
        ch: *const prompt.Chunk,
        cs: *const prompt.Caches,
        rings: []const u64,
        rows: round.Rows,
        head: round.HeadMode,
        context_cap: usize,
        eh: ?*prompt.EngramHost = null,
        taps: bool = true,
    };

    /// Rank 0. Sets rd.r, rd.want and rd.head as round.forward and verify do. In order: describe; state.beforeRound (both
    /// ranks: it calls toCard for each slot HIP owns); the embedding rows; publish; Link.begin; the Engram reads started; Card.queueRound;
    /// igpu.queue; each Engram layer's rows landed, decoded into the slab, its flag raised. Returns with the work
    /// queued: rd holds the results for what is queued on e.s after it. Engram's 24 columns are 768 reads a layer at 16
    /// rows: today's Aio of 1,024 slots would hold the second layer's start until the first's land; open one of 2,048.
    pub fn forward(s: *Side, in: *const In) anyerror!void {
        _ = .{ s, in };
        return error.NotBuilt;
    }

    /// Rank 1: describe, state.beforeRound, publish, Link.begin, igpu.queue. The same owners as rank 0's.
    pub fn follow(s: *Side, in: *const In) anyerror!void {
        _ = .{ s, in };
        return error.NotBuilt;
    }

    /// Both ranks, after verify synchronized e.s and before it reads a result: Card.finish, Link.finish, Card.check,
    /// checkSlab. After it nothing of the round runs.
    pub fn settle(s: *Side) anyerror!void {
        _ = s;
        return error.NotBuilt;
    }

    /// Rank 0, after settle, in place of Model.fullHeadGather when a candidate row's flag is set: Card.logits, then the
    /// rows to rd.logits. Rank 1 does nothing.
    pub fn fullLogits(s: *Side, in: *const In) anyerror!void {
        _ = .{ s, in };
        return error.NotBuilt;
    }
};

/// Compile error unless Impl has every function of the stub namespace Api with the same type.
pub fn same(comptime Impl: type, comptime Api: type) void {
    for (std.meta.declarations(Api)) |name| {
        const want = @TypeOf(@field(Api, name));
        if (@typeInfo(want) != .@"fn") continue;
        if (!@hasDecl(Impl, name)) @compileError(@typeName(Impl) ++ " lacks " ++ name);
        if (@TypeOf(@field(Impl, name)) != want) @compileError(@typeName(Impl) ++ "." ++ name ++ " is not the interface's");
    }
}

test "a round of two streams: rows in order, the second cut by the groups' boundary, the deepest row's bucket" {
    const wins = [_]round.Window{ .{ .row = 0, .n = 2, .seq = &.{} }, .{ .row = 2, .n = 3, .seq = &.{} } };
    const rows: round.Rows = .{ .ids = &.{ 7, 8, 9, 10, 11 }, .pos = &.{ 100, 101, 5000, 5001, 5002 }, .slots = &.{ 3, 3, 0, 0, 0 }, .bases = &.{ 8192, 8192, 0, 0, 0 }, .ends = &.{ 10240, 10240, 8192, 8192, 8192 }, .windows = &wins, .want = 24 };
    const d = try describe(9, rows, .candidates, 1 << 20, true);
    try std.testing.expect(d.epoch == 9 and d.rows == 5 and d.groups == 2 and d.streams == 2 and d.want == 24 and d.bucket == round.bucketFor(5003, 1 << 20));
    // A: 3 rows, the second stream's first position in it; B: its later ones
    try std.testing.expectEqual(slab.Range{ .start = 3, .n = 2 }, d.group(1));
    try std.testing.expect(d.pos[2] == 5000 and d.pos[3] == 5001 and d.slot[0] == 3 and d.base[1] == 8192 and d.end[4] == 8192 and d.id[4] == 11);
    try std.testing.expectEqual(@as(u32, 0), (try describe(1, rows, .argmax, 1 << 20, false)).want);
    try std.testing.expectError(error.CheckModeWithCard, describe(1, rows, .check, 1 << 20, true));
    try std.testing.expectError(error.BadRound, describe(1, .{ .ids = &.{}, .pos = &.{} }, .full, 1 << 20, true));
    const wide: [17]i64 = @splat(1);
    try std.testing.expectError(error.BadRound, describe(1, .{ .ids = &wide, .pos = &wide }, .full, 1 << 20, true));
}

test "the slab's shapes are the engine's" {
    const c = @import("../config.zig");
    var why: c.Why = .{};
    const k = try c.parse(std.testing.allocator, c.test_config, &why);
    try std.testing.expect(k.layers == slab.layers and k.hidden == slab.hidden and k.vocab == slab.vocab and k.top_k == slab.slots and k.head_dim == slab.head_dim);
    try std.testing.expect(k.dspark_taps.len == slab.taps and k.engram_layers.len == slab.engram_layers);
    try std.testing.expectEqual(slab.engram_k, (k.engram_ngram - 1) * k.engram_heads * k.engram_head_dim);
    try std.testing.expect(k.window + prompt.ring_extra == slab.ring_rows and prompt.raw_rows == slab.raw_rows and round.cand_stride == slab.cand_stride);
    try std.testing.expectEqual(slab.pool_layers.len, k.kv_sources.len);
    for (slab.pool_layers, slab.pool_ratio) |l, r| try std.testing.expect(k.kv_sources.has(l) and k.ratios[l] == r);
    try std.testing.expectEqualSlices(u16, &.{ 256, 32, @intCast(k.index_head_dim / 2), @intCast(k.index_head_dim / 32) }, &slab.plane_row);
}

test "stubs answer NotBuilt, and same() takes a file with the interface's functions" {
    comptime same(rounds, rounds);
    comptime same(igpu, igpu);
    comptime same(state, state);
    var s: Side = undefined;
    try std.testing.expectError(error.NotBuilt, rounds.settle(&s));
}

test "a fault becomes the error that ends the pair" {
    var m = try Slab.map();
    defer m.unmap();
    m.init(0, 1000);
    try checkSlab(m);
    m.fail(.link, .{ .why = .peer, .at = .r1, .group = 1, .layer = 3 });
    try std.testing.expectError(error.CollectiveFailed, checkSlab(m));
}
