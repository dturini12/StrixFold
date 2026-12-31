//! The iGPU's side of a card round, on either rank (kernels in zig/kernels/hip/dsv41/card.hip): api.igpu's queue.
//!
//! LAUNCHES. For each layer and group take, exl3_experts.decode, give (rank 1: give1), then a tail a group: 4 launches a
//! layer and group with the persistent experts kernel, 322 a round of two groups and 161 of one. A group has at most 8
//! rows, so production's TF_DS_EXPERTS_SPLIT_ROWS=12 (5 launches) never applies here.
//!
//! ONE STREAM. Its launches run one after the other, so both groups use one DecodeScratch and one rd.x, pick, mw and pm:
//! group B's take starts after group A's give is done. (Two streams would need two of each.) decode reads its scratch
//! only after writing it in the same call, except epoch and ready, which carry over between calls whatever their rows
//! and slots, and the counters, which every call leaves zero.
//!
//! WAITS. Nothing that ends a wait may sit behind the round on this stream: the flags come from the card and from the
//! link's CPU threads alone. Work already on the stream (the drafter's absorb of the round before, a state copy) runs
//! first; the card's and the link's waits count that time, the iGPU's own do not (its clock starts with its kernel).
//! Prompts never overlap: verify returns only after the round's results are there, and Lanes.fillChunks synchronizes the
//! stream before a round. queue itself must not block (the Engram rows are landed after it).
//!
//! GRAPHS. Every argument is the same in every round of the same rows, so a round could be captured by its row count.
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("../prompt.zig");
const round = @import("../round.zig");
const exl3_experts = @import("../exl3_experts.zig");
const api = @import("api.zig");
const slab = @import("slab.zig");
const Kernels = api.igpu.Kernels;

comptime {
    api.same(@This(), api.igpu);
}

/// The kernels' parameter lists, in card.hip's order.
pub const params = struct {
    pub const Take = extern struct { slab: u64, group: u32, layer: u32, x: u64, pick: u64, wts: u64 };
    pub const Give = extern struct { slab: u64, group: u32, layer: u32, own: u64 };
    pub const Tail = extern struct { slab: u64, group: u32, taps: u64, tok: u64, cand: u64, logits: u64 };
};

/// card.hip's kernels from the kit, their parameters checked against the code object's.
pub fn load(kit: *const gpu.Kit) !Kernels {
    return .{
        .take = (try gpu.Kernel("card.take", params.Take).bind(kit, &.{})).f,
        .give = (try gpu.Kernel("card.give", params.Give).bind(kit, &.{})).f,
        .give1 = (try gpu.Kernel("card.give1", params.Give).bind(kit, &.{})).f,
        .tail = (try gpu.Kernel("card.tail", params.Tail).bind(kit, &.{})).f,
    };
}

/// A block a row of the group.
fn launch(e: *const prompt.Engine, f: gpu.Function, rows: usize, p: anytype) !void {
    var a: gpu.Args = .{};
    inline for (@typeInfo(@TypeOf(p)).@"struct".field_names) |name| a.add(@field(p, name));
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, e.s, &a);
}

/// api.igpu.queue. An error leaves a round half queued: the caller raises the host's fault, which ends every wait.
pub fn queue(k: *const Kernels, hip: u64, e: *const prompt.Engine, rd: *round.Round, ch: *const prompt.Chunk, d: *const api.Desc) anyerror!void {
    const c = e.c;
    inline for (round.card_fields) |name| if (@field(rd, name) == 0) return error.RoundBuffersLeftOut;
    var xsd = ch.xsd;
    xsd.slots = slab.slots;
    xsd.split_rows = e.experts_split.layers;
    for (e.w.layers[0..slab.layers], 0..) |lay, l| for (0..d.groups) |g| {
        const n = d.group(g).n;
        const at: struct { u32, u32 } = .{ @intCast(g), @intCast(l) };
        try launch(e, k.take, n, params.Take{ .slab = hip, .group = at[0], .layer = at[1], .x = rd.x, .pick = rd.pick, .wts = rd.mw });
        try exl3_experts.decode(e.ex, e.s, lay.experts, xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, n, c.swiglu_limit);
        try launch(e, if (e.comm.rank == 0) k.give else k.give1, n, params.Give{ .slab = hip, .group = at[0], .layer = at[1], .own = rd.pm });
    };
    for (0..d.groups) |g| try launch(e, k.tail, d.group(g).n, params.Tail{ .slab = hip, .group = @intCast(g), .taps = rd.taps, .tok = rd.amax, .cand = rd.hcr, .logits = rd.logits });
}

/// Captured HIP graphs for the iGPU's card rounds (one stream, all args invariant by shape + buffer addresses).
pub const Graphs = struct {
    pub const Key = struct {
        hip: u64,
        groups: u32,
        count: [slab.max_groups]u32,
        x: u64,
        pick: u64,
        mw: u64,
        pm: u64,
        taps: u64,
        amax: u64,
        hcr: u64,
        logits: u64,
        xsd_y: u64,
        rank: u32,
    };
    const Entry = struct {
        exec: gpu.graph.Exec,
        used: u64 = 0,
    };

    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(Key, Entry) = .{},
    cap: usize = 32,
    captured: u64 = 0,
    replayed: u64 = 0,
    tick: u64 = 0,

    pub fn init(gpa: std.mem.Allocator) Graphs {
        return .{ .gpa = gpa };
    }

    pub fn deinit(g: *Graphs) void {
        var it = g.map.valueIterator();
        while (it.next()) |en| en.exec.deinit();
        g.map.deinit(g.gpa);
        g.* = undefined;
    }

    pub fn fromOpaque(p: *anyopaque) *Graphs {
        return @ptrCast(@alignCast(p));
    }

    pub fn run(g: *Graphs, k: *const Kernels, hip: u64, e: *const prompt.Engine, rd: *round.Round, ch: *const prompt.Chunk, d: *const api.Desc) anyerror!void {
        if (gpu.backend != .hip or e.s.handle == null) {
            return queue(k, hip, e, rd, ch, d);
        }
        inline for (round.card_fields) |name| if (@field(rd, name) == 0) return error.RoundBuffersLeftOut;
        const key: Key = .{
            .hip = hip,
            .groups = d.groups,
            .count = d.count,
            .x = rd.x,
            .pick = rd.pick,
            .mw = rd.mw,
            .pm = rd.pm,
            .taps = rd.taps,
            .amax = rd.amax,
            .hcr = rd.hcr,
            .logits = rd.logits,
            .xsd_y = ch.xsd.y,
            .rank = e.comm.rank,
        };
        if (g.map.getPtr(key)) |en| {
            try en.exec.launchOn(e.s);
            g.replayed += 1;
            g.tick += 1;
            en.used = g.tick;
            return;
        }
        if (g.cap != 0) while (g.map.count() >= g.cap) {
            try e.s.synchronize();
            var oldest_k: ?Key = null;
            var oldest_u: u64 = std.math.maxInt(u64);
            var it = g.map.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.used < oldest_u) {
                    oldest_u = kv.value_ptr.used;
                    oldest_k = kv.key_ptr.*;
                }
            }
            if (oldest_k) |ok| {
                if (g.map.fetchRemove(ok)) |rm| {
                    var ex = rm.value.exec;
                    ex.deinit();
                }
            } else break;
        };
        try gpu.graph.beginCapture(e.s, .thread_local);
        queue(k, hip, e, rd, ch, d) catch |err| {
            if (gpu.graph.endCapture(e.s)) |got| {
                var gg = got;
                gg.deinit();
            } else |_| {}
            return err;
        };
        var graph = try gpu.graph.endCapture(e.s);
        defer graph.deinit();
        var exec = try graph.instantiate();
        errdefer exec.deinit();
        try g.map.ensureUnusedCapacity(g.gpa, 1);
        try exec.launchOn(e.s);
        g.tick += 1;
        g.captured += 1;
        g.map.putAssumeCapacityNoClobber(key, .{ .exec = exec, .used = g.tick });
    }
};

// ---- tests: the launch list on a fake HIP runtime (no GPU work) ----

const t = std.testing;

const Fake = struct {
    const Launch = struct { f: usize, grid: u32, block: u32, args: gpu.Args };
    var got: std.ArrayList(Launch) = .empty;
    /// The launch number that fails (null: none).
    var fail_at: ?usize = null;

    fn before(f: gpu.Function, cfg: gpu.Config, a: *const gpu.Args) gpu.Error!void {
        if (fail_at) |n| if (got.items.len == n) return error.Invalid;
        got.append(t.allocator, .{ .f = @intFromPtr(f.handle), .grid = @intCast(cfg.grid.x), .block = @intCast(cfg.block.x), .args = a.* }) catch @panic("test memory");
    }

    fn arg(l: *const Launch, comptime T: type, i: usize) T {
        std.debug.assert(l.args.sizes[i] == @sizeOf(T));
        return std.mem.bytesToValue(T, l.args.storage[l.args.offsets[i]..][0..@sizeOf(T)]);
    }

    fn params(l: *const Launch, comptime P: type) !P {
        var p: P = undefined;
        try t.expectEqual(@typeInfo(P).@"struct".field_names.len, l.args.count);
        inline for (@typeInfo(P).@"struct".field_names, 0..) |name, i| @field(p, name) = arg(l, @FieldType(P, name), i);
        return p;
    }
};

const Rig = struct {
    f: exl3_experts.FakeDecode,
    log: @import("../tri.zig").Log,
    c: @import("../config.zig").Config,
    e: prompt.Engine,
    layers: [slab.layers]@import("../weights.zig").Layer,
    w: @import("../weights.zig").Weights,
    ch: prompt.Chunk,
    rd: round.Round,
    k: Kernels,

    fn init(r: *Rig) void {
        r.f.init();
        gpu.launch.before = Fake.before;
        Fake.got = .empty;
        Fake.fail_at = null;
        r.log = .{ .gpa = t.allocator };
        r.c.hidden = slab.hidden;
        r.c.swiglu_limit = 10;
        r.f.engine(&r.e, &r.c, &r.log);
        r.e.experts_split = .{ .layers = 12 };
        for (&r.layers, 0..) |*l, i| {
            l.* = .{ .idx = @intCast(i), .ratio = 1, .experts = exl3_experts.FakeDecode.table };
            l.experts.suh_g = 0x7000 + i; // tells the layers' tables apart
        }
        r.w.layers = &r.layers;
        r.e.w = &r.w;
        r.ch.xsd = exl3_experts.FakeDecode.scratch;
        inline for (.{ "x", "pick", "mw", "pm", "taps", "amax", "hcr", "logits" }, 1..) |name, i| @field(r.rd, name) = i << 24;
        const fun = struct {
            fn at(d: *gpu.Driver, h: usize) gpu.Function {
                return .{ .d = d, .handle = @ptrFromInt(h) };
            }
        }.at;
        r.k = .{ .take = fun(&r.f.driver, 0x100), .give = fun(&r.f.driver, 0x200), .give1 = fun(&r.f.driver, 0x300), .tail = fun(&r.f.driver, 0x400) };
    }

    fn deinit(r: *Rig) void {
        Fake.got.deinit(t.allocator);
        r.log.deinit();
        r.f.deinit();
    }
};

fn descOf(rows: usize) api.Desc {
    const s = slab.split(rows);
    return .{ .epoch = 7, .rows = @intCast(rows), .groups = s.groups, .start = s.start, .count = s.count, .head = 1, .streams = 1, .bucket = 1024 };
}

test "a card round's launches at 1 to 16 rows on both ranks: order, grids and arguments" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    _ = &load; // (compiled here; the parameters meet the code object's when a kit is opened)
    var r: Rig = undefined;
    r.init();
    defer r.deinit();
    const base: u64 = 0xabc0000;
    for ([_]u32{ 0, 1 }) |rank| for (1..slab.max_rows + 1) |rows| {
        r.f.comm.rank = rank;
        Fake.got.clearRetainingCapacity();
        const d = descOf(rows);
        try queue(&r.k, base, &r.e, &r.rd, &r.ch, &d);
        const got = Fake.got.items;
        try t.expectEqual(if (rows == 1) @as(usize, 161) else 322, got.len);
        var i: usize = 0;
        for (0..slab.layers) |l| for (0..d.groups) |g| {
            const n = d.count[g];
            for (got[i..][0..4], [_]usize{ 0x100, 0x10, 0x40, if (rank == 0) 0x200 else 0x300 }) |x, f| try t.expectEqual(f, x.f);
            try t.expectEqual(params.Take{ .slab = base, .group = @intCast(g), .layer = @intCast(l), .x = r.rd.x, .pick = r.rd.pick, .wts = r.rd.mw }, try Fake.params(&got[i], params.Take));
            try t.expectEqual(params.Give{ .slab = base, .group = @intCast(g), .layer = @intCast(l), .own = r.rd.pm }, try Fake.params(&got[i + 3], params.Give));
            try t.expect(got[i].grid == n and got[i].block == 256 and got[i + 3].grid == n and got[i + 3].block == 256);
            // decode_prep: x, its stride, pick, this layer's table; slots 6 (argument 8) and the group's rows (10)
            const prep = &got[i + 1];
            try t.expect(Fake.arg(prep, u64, 0) == r.rd.x and Fake.arg(prep, c_int, 1) == slab.hidden and Fake.arg(prep, u64, 2) == r.rd.pick and Fake.arg(prep, u64, 3) == 0x7000 + l);
            try t.expect(Fake.arg(prep, c_int, 8) == slab.slots and Fake.arg(prep, c_int, 10) == n);
            try t.expect(Fake.arg(prep, u64, 15) == r.rd.mw and Fake.arg(prep, u64, 18) == r.rd.pm);
            i += 4;
        };
        for (0..d.groups) |g| {
            try t.expect(got[i].f == 0x400 and got[i].grid == d.count[g] and got[i].block == 256);
            try t.expectEqual(params.Tail{ .slab = base, .group = @intCast(g), .taps = r.rd.taps, .tok = r.rd.amax, .cand = r.rd.hcr, .logits = r.rd.logits }, try Fake.params(&got[i], params.Tail));
            i += 1;
        }
        try t.expectEqual(got.len, i);
    };
}

test "a launch that fails ends queue with its error" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    r.init();
    defer r.deinit();
    r.f.comm.rank = 0;
    const d = descOf(3);
    for ([_]usize{ 0, 1, 3, 321 }) |n| {
        Fake.got.clearRetainingCapacity();
        Fake.fail_at = n;
        try t.expectError(error.Invalid, queue(&r.k, 0x1000, &r.e, &r.rd, &r.ch, &d));
        try t.expectEqual(n, Fake.got.items.len);
    }
}

test "a buffer of the round that was never allocated ends queue before its first launch" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    r.init();
    defer r.deinit();
    r.f.comm.rank = 0;
    const d = descOf(3);
    inline for (round.card_fields) |name| {
        const at = @field(r.rd, name);
        @field(r.rd, name) = 0;
        try t.expectError(error.RoundBuffersLeftOut, queue(&r.k, 0x1000, &r.e, &r.rd, &r.ch, &d));
        try t.expectEqual(0, Fake.got.items.len);
        @field(r.rd, name) = at;
    }
}
