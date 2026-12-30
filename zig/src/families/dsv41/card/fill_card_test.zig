//! fill_card.zig without a card: its structs, limits and grids against fill.h and fill_link.h; where its buffers lie; and a chunk's
//! launches over a driver that only writes them down, whose order is then proved: every two uses of the same bytes of which one
//! writes are ordered by the streams, the events and the slab's flags, nothing else. In glue_test.zig's binary.
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41");
const g = @import("glue_test.zig");
const slab = dsv41.card.slab;
const cardz = dsv41.card_cuda;
const glue = cardz.glue;
const sched = cardz.sched;
const fill = dsv41.card_fill_cuda;
const fg = fill.fg;
const fs = fill.fs;
const abi = cuda.abi;
const C = @import("glue_h");
const t = std.testing;

test "each limit and grid of a part's kernels answers as fill.h's does" {
    var prng: std.Random.DefaultPrng = .init(5);
    const x: g.Rand = .{ .r = prng.random() };
    inline for (.{
        .{ fg.MixArgs, C.tf_ds_card_fill_mix_args, fg.mixOk, C.tf_ds_card_fill_mix_ok },
        .{ fg.FinishArgs, C.tf_ds_card_fill_finish_args, fg.finishOk, C.tf_ds_card_fill_finish_ok },
        .{ fg.EngramRotArgs, C.tf_ds_card_fill_engram_rot_args, fg.engramRotOk, C.tf_ds_card_fill_engram_rot_ok },
        .{ fg.CompressArgs, C.tf_ds_card_fill_compress_args, fg.compressOk, C.tf_ds_card_fill_compress_ok },
        .{ fg.AttnArgs, C.tf_ds_card_fill_attn_args, fg.attnOk, C.tf_ds_card_fill_attn_ok },
        .{ fg.RingArgs, C.tf_ds_card_fill_ring_args, fg.ringOk, C.tf_ds_card_fill_ring_ok },
        .{ fg.WaitArgs, C.tf_ds_card_fill_wait_args, fg.waitOk, C.tf_ds_card_fill_wait_ok },
    }) |k| {
        var yes: usize = 0;
        for (0..200_000) |i| {
            var a: k[0] = .{};
            x.fill(&a);
            if (i % 4 != 0) inline for (.{ .{ "rows", 1024 }, .{ "np", 2 }, .{ "heads", 64 }, .{ "n_idx", 512 }, .{ "ring_size", 144 }, .{ "start", 4096 }, .{ "raw_rows", 64 }, .{ "iters", 20 }, .{ "flag", fs.flagAt(.own0, 1, 7) }, .{ "wait_ns", 1_000_000_000 }, .{ "fault", 0x01020501 } }) |n| if (@hasField(k[0], n[0])) {
                if (x.r.uintLessThan(u8, 12) != 0) @field(a, n[0]) = @intCast(n[1]);
            };
            const want = k[3](g.twin(k[1], &a)) != 0;
            yes += @intFromBool(want);
            t.expectEqual(want, k[2](&a)) catch |e| {
                std.debug.print("{any}\n", .{a});
                return e;
            };
        }
        errdefer std.debug.print("{s}: {d} accepted\n", .{ @typeName(k[0]), yes });
        try t.expect(yes > 200 and yes < 199_800);
    }
    for ([_]i32{ 1, 2, 7, 8, 9, 127, 128, 129, 500, 732, 768, 1023, 1024 }) |r| {
        try g.sameGrid(C.tf_ds_card_fill_mix_grid(r), fg.mixGrid(r));
        try g.sameGrid(C.tf_ds_card_fill_mix0_grid(r), fg.mix0Grid(r));
        try g.sameGrid(C.tf_ds_card_fill_finish_grid(r), fg.finishGrid(r));
        try g.sameGrid(C.tf_ds_card_fill_engram_rot_grid(r), fg.engramRotGrid(r));
        try g.sameGrid(C.tf_ds_card_fill_compress_grid(r), fg.compressGrid(r));
        for ([_]i32{ 32, 64 }) |h| try g.sameGrid(C.tf_ds_card_fill_attn_grid(r, h), fg.attnGrid(r, h));
        try g.sameGrid(C.tf_ds_card_fill_ring_grid(r), fg.ringGrid(r));
    }
    for (0..20_000) |_| {
        const m: i32 = if (x.r.uintLessThan(u8, 20) == 0) 1025 else x.r.intRangeAtMost(i32, 1, 1024);
        var a: glue.GArgs = .{};
        var b = std.mem.zeroes(C.tf_ds_exl3_gargs);
        var ga: i32 = 0;
        var gb: c_int = 0;
        for (0..x.r.intRangeAtMost(usize, 1, 3)) |_| {
            const whole = ([_]i32{ 1280, 5120, 8192 })[x.r.uintLessThan(usize, 3)];
            const w: glue.Lin = .{ .T = x.wide(), .svh = x.wide(), .K = if (x.r.boolean()) whole else @divExact(whole, 2), .N = ([_]i32{ 128, 1280, 5120, 100 })[x.r.uintLessThan(usize, 4)], .K2 = 10 };
            const at = [_]u64{ x.wide(), x.wide() };
            const dt: glue.Dt = if (x.r.boolean()) .bf16 else .f32;
            _ = fg.gemmAdd(&a, &ga, m, w, whole, at[0], whole, at[1], w.N, dt);
            _ = C.tf_ds_card_fill_gemm_add(&b, &gb, m, w.K, whole, w.N, w.K2, w.T, w.svh, at[0], whole, at[1], w.N, @backingInt(dt));
        }
        try t.expectEqual(gb, ga);
        try t.expectEqualSlices(u8, std.mem.asBytes(&b), std.mem.asBytes(&a));
        var ra: glue.RArgs = .{};
        var rb = std.mem.zeroes(C.tf_ds_exl3_rargs);
        ga = 0;
        gb = 0;
        const v = [_]u64{ x.wide(), x.wide(), x.wide() };
        fg.rotAdd(&ra, &ga, m, 512, v[0], 512, .bf16, v[1], v[2]);
        C.tf_ds_card_fill_rot_add(&rb, &gb, m, 512, v[0], 512, @backingInt(glue.Dt.bf16), v[1], v[2]);
        try t.expectEqual(gb, ga);
        try t.expectEqualSlices(u8, std.mem.asBytes(&rb), std.mem.asBytes(&ra));
    }
}

test "no two buffers of a chunk share a byte, and none leaves its place" {
    const base = 0x10_0000_0000;
    for ([_]bool{ true, false }) |engram| for ([_]usize{ 0, 1 << 20, 16 << 20, 64 << 20 }) |len| {
        const spare = [_]fill.Region{ .{ .at = 0x5000_0100, .len = len }, .{ .at = 0x9000_0000, .len = len } };
        var b: fill.Buffers = undefined;
        const own = b.place(engram, base, &spare);
        const Range = struct { at: u64, end: u64 };
        var all: [64]Range = undefined;
        var n: usize = 0;
        const size = fill.Buffers.sizes(engram);
        inline for (@typeInfo(fill.Buffers).@"struct".field_names) |f| {
            const v = @field(b, f);
            for (if (@TypeOf(v) == u64) [1]u64{v} else v) |at| {
                const r: Range = .{ .at = at, .end = at + @field(size, f) };
                if (r.at == r.end) continue;
                try t.expect((r.at >= base and r.end <= base + own) or (r.at >= spare[0].at and r.end <= spare[0].at + len) or (r.at >= spare[1].at and r.end <= spare[1].at + len));
                for (all[0..n]) |o| try t.expect(r.end <= o.at or o.end <= r.at);
                all[n] = r;
                n += 1;
            }
        }
    };
}

/// A driver that writes down what is queued.
const Tape = struct {
    const Clock = [5]u32; // the four streams, and nobody
    const Use = struct { at: u64, len: usize, writes: bool };
    const Op = struct { stream: u8, clock: Clock, kernel: ?usize = null, use: [2]Use = undefined, uses: u8 = 0, args: []const u8 = &.{} };

    var ops: std.ArrayList(Op) = .empty;
    var now: [5]Clock = undefined;
    var marks: [5]Clock = undefined;
    /// By flag offset: the clock its copy was queued with.
    var flags: std.AutoHashMap(usize, Clock) = undefined;
    var arena: std.heap.ArenaAllocator = undefined;
    var slab_from: usize = 0;
    var slab_len: usize = 0;
    var fence: bool = false; // the stream's own store was the last thing `down` got
    var fails_at: ?usize = null;
    /// The words of the passes, as they were set: from, words, value.
    var words: ?[3]u64 = null;
    var polls: Clock = undefined; // after the last poll so far
    var chunk: fs.Chunk = undefined;
    var err: ?anyerror = null;

    fn reset() void {
        arena = .init(t.allocator);
        ops = .empty;
        flags = .init(arena.allocator());
        now = @splat(@splat(0));
        marks = @splat(@splat(0));
        err = null;
        fence = false;
        fails_at = null;
        words = null;
        polls = @splat(0);
    }

    fn put(s: abi.Stream, op: Op) void {
        const i = @intFromPtr(s.?) / 16 - 1;
        now[i][i] += 1;
        var o = op;
        o.stream = @intCast(i);
        o.clock = now[i];
        ops.append(arena.allocator(), o) catch @panic("memory");
    }

    fn join(a: *Clock, b: Clock) void {
        for (a, b) |*x, y| x.* = @max(x.*, y);
    }

    fn launch(f: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, s: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        if (fails_at) |n| if (ops.items.len >= n) return abi.error_not_ready; // (no line in the log)
        const k = @intFromPtr(f.?) / 16 - 1;
        const i = @intFromPtr(s.?) / 16 - 1;
        if (k == @backingInt(fill.Kernel.fill_wait)) {
            if (words == null) err = error.PollBeforeWords;
            // an iGPU's partials are the answer to the same part's x: what its flag came after is before this wait's end
            const a: *const fg.WaitArgs = @ptrCast(@alignCast(args.?[0].?));
            for ([_]fs.Region{ .own0, .own1 }) |r| for (0..chunk.parts) |p| for (0..fs.layers) |l| if (a.flag == fs.flagAt(r, p, l)) {
                if (flags.get(fs.flagAt(.xf, p, l))) |c| join(&now[i], c) else err = error.AnswerBeforeX;
            };
            put(s, .{ .stream = 0, .clock = undefined, .kernel = k, .args = arena.allocator().dupe(u8, std.mem.asBytes(a)) catch @panic("memory") });
            polls = now[i];
            return 0;
        }
        // every address in the arguments, as if written
        const n: usize = argBytes(k);
        put(s, .{ .stream = 0, .clock = undefined, .kernel = k, .args = arena.allocator().dupe(u8, @as([*]const u8, @ptrCast(args.?[0].?))[0..n]) catch @panic("memory") });
        return 0;
    }

    fn argBytes(k: usize) usize {
        if (k < std.enums.values(fill.Kernel).len) return switch (@as(fill.Kernel, @fromBackingInt(@intCast(k)))) {
            .fill_mix, .fill_mix0 => @sizeOf(fg.MixArgs),
            .fill_finish => @sizeOf(fg.FinishArgs),
            .fill_gemm_k10, .fill_gemm_k12, .fill_gemm_k16 => @sizeOf(glue.GArgs),
            .fill_engram_rot => @sizeOf(fg.EngramRotArgs),
            .fill_compress => @sizeOf(fg.CompressArgs),
            .fill_attn => @sizeOf(fg.AttnArgs),
            .fill_ring => @sizeOf(fg.RingArgs),
            .fill_wait => @sizeOf(fg.WaitArgs),
        };
        return switch (@as(sched.Kernel, @fromBackingInt(@intCast(k - 100)))) {
            .embed_init => @sizeOf(glue.EmbedArgs),
            .engram_gate => @sizeOf(glue.EngramArgs),
            else => 8, // (none of them has an address the copy engine uses)
        };
    }

    fn inSlab(p: ?*const anyopaque) ?usize {
        const a = @intFromPtr(p.?);
        return if (a >= slab_from and a < slab_from + slab_len) a - slab_from else null;
    }

    fn up(to: abi.DevicePtr, from: ?*const anyopaque, n: usize, s: abi.Stream) callconv(.c) abi.Result {
        var o: Op = .{ .stream = 0, .clock = undefined };
        o.use[0] = .{ .at = to, .len = n, .writes = true };
        o.uses = 1;
        if (inSlab(from)) |off| {
            // the flag of just these bytes must have been waited for
            const i = @intFromPtr(s.?) / 16 - 1;
            var known = false;
            for (std.enums.values(fs.Region)) |r| for (0..chunk.parts) |p| for (0..if (r == .back) 0 else r.count()) |x| {
                const q = fs.spanOf(&chunk, r, p, x);
                if (q.off != off or q.len != n) continue;
                for (ops.items) |w| if (w.kernel == @backingInt(fill.Kernel.fill_wait)) {
                    const a = std.mem.bytesToValue(fg.WaitArgs, w.args[0..@sizeOf(fg.WaitArgs)]);
                    if (a.flag == fs.flagAt(r, p, x) and w.clock[w.stream] <= now[i][w.stream]) known = true;
                };
            };
            if (!known) err = error.CopyBeforeFlag;
            o.use[1] = .{ .at = @intFromPtr(from.?), .len = n, .writes = false };
            o.uses = 2;
        }
        put(s, o);
        return 0;
    }

    fn down(to: ?*anyopaque, from: abi.DevicePtr, n: usize, s: abi.Stream) callconv(.c) abi.Result {
        put(s, .{ .stream = 0, .clock = undefined, .use = .{ .{ .at = from, .len = n, .writes = false }, .{ .at = @intFromPtr(to.?), .len = n, .writes = true } }, .uses = 2 });
        const i = @intFromPtr(s.?) / 16 - 1;
        if (inSlab(to)) |off| if (off < fs.xf_off) {
            if (!fence) err = error.FlagWithoutFence;
            for (0..chunk.parts) |p| for (1..fs.layers + 1) |l| if (off == fs.flagAt(.xf, p, l)) {
                // fill_slab.zig's rule 1: the partials of the layer before were read
                for ([_]fs.Region{ .own0, .own1 }) |r| {
                    const q = fs.spanOf(&chunk, r, p, l - 1);
                    var read: usize = 0;
                    for (ops.items) |o| for (o.use[0..o.uses]) |u| if (u.at == slab_from + q.off and !u.writes) {
                        read += 1;
                        if (o.clock[o.stream] > now[i][o.stream]) err = error.FlagBeforeRead;
                    };
                    if (read != l) err = error.PartialsNotRead;
                }
            };
            flags.put(off, now[i]) catch @panic("memory");
        };
        fence = false;
        return 0;
    }

    fn store(_: abi.Stream, _: abi.DevicePtr, _: u32, flags_: c_uint) callconv(.c) abi.Result {
        fence = flags_ == 0;
        return 0;
    }
    fn within(_: abi.DevicePtr, _: abi.DevicePtr, _: usize, s: abi.Stream) callconv(.c) abi.Result {
        put(s, .{ .stream = 0, .clock = undefined });
        return 0;
    }
    fn set(at: abi.DevicePtr, v: c_uint, n: usize, s: abi.Stream) callconv(.c) abi.Result {
        words = .{ at, n, v };
        put(s, .{ .stream = 0, .clock = undefined });
        return 0;
    }
    fn record(e: abi.Event, s: abi.Stream) callconv(.c) abi.Result {
        marks[@intFromPtr(e.?) / 16 - 1] = now[@intFromPtr(s.?) / 16 - 1];
        return 0;
    }
    fn wait(s: abi.Stream, e: abi.Event, _: c_uint) callconv(.c) abi.Result {
        join(&now[@intFromPtr(s.?) / 16 - 1], marks[@intFromPtr(e.?) / 16 - 1]);
        return 0;
    }
    fn name(_: abi.Result, to: *?[*:0]const u8) callconv(.c) abi.Result {
        to.* = "made up";
        return 0;
    }
};

const Rig = struct {
    d: cuda.Driver,
    s: sched.Sched,
    q: fill.Queue,
    mem: fs.Fill,
    rows: fill.Rows,
    err: u32,

    fn init(r: *Rig, context: usize) !void {
        Tape.reset();
        r.d = undefined;
        r.d.api.cuLaunchKernel = Tape.launch;
        r.d.api.cuMemcpyHtoDAsync_v2 = Tape.up;
        r.d.api.cuMemcpyDtoHAsync_v2 = Tape.down;
        r.d.api.cuMemcpyDtoDAsync_v2 = Tape.within;
        r.d.api.cuStreamWriteValue32_v2 = Tape.store;
        r.d.api.cuMemsetD32Async = Tape.set;
        r.d.api.cuEventRecord = Tape.record;
        r.d.api.cuStreamWaitEvent = Tape.wait;
        r.d.api.cuGetErrorName = Tape.name;
        r.d.api.cuGetErrorString = Tape.name;
        r.mem = try fs.Fill.map(0);
        r.mem.init(0, 1_000_000_000);
        Tape.slab_from = @intFromPtr(r.mem.s.mem.ptr);
        Tape.slab_len = r.mem.s.mem.len;
        r.s = undefined;
        r.s.w = .{};
        for (&r.s.w.layers, 0..) |*w, l| {
            const lin = struct {
                fn f(k: i32, n: i32, k2: i32) glue.Lin {
                    return .{ .T = 0x1000, .suh = 0x2000, .svh = 0x3000, .K = k, .N = n, .K2 = k2 };
                }
            }.f;
            const k2: i32 = if (l == 0) 12 else 10;
            w.wqa = lin(5120, 1280, k2);
            w.wkv = lin(5120, 512, k2);
            w.cwkv = lin(5120, 512, k2);
            w.cgate = lin(5120, 512, k2);
            w.wqb = lin(1280, 32768, k2);
            w.iwqb = lin(1280, 4096, 12);
            w.iwk = lin(512, 128, 16);
            w.woa = @splat(lin(4096, 1024, k2));
            w.wob = lin(8192, 5120, k2);
            if (l == fs.engram_at[0] or l == fs.engram_at[1]) w.eng = lin(6144, 25600, 12);
            inline for (.{ "an", "fn_a", "sc_a", "ba_a", "fnw", "fn_f", "sc_f", "ba_f", "qn", "kvn", "cn", "ikn", "sink", "woa_suh", "wproj", "qk" }) |f| @field(w, f) = 0x4000;
        }
        r.s.st = .{ .ring = @splat(0x10000), .planes = @splat(@splat(0x100000)), .raws = @splat(0x20000), .cos = @splat(0x30000), .sin = @splat(0x40000) };
        r.s.sms = 68;
        r.s.engram = true;
        r.s.keys = context;
        for (std.enums.values(sched.Kernel), 0..) |k, i| r.s.k.set(k, .{ .d = &r.d, .handle = @ptrFromInt((i + 101) * 16) });
        r.q = .{ .k = undefined, .base = &r.s, .b = undefined, .streams = undefined, .marks = undefined, .mem = r.mem, .slab_at = 0x7000_0000, .wait_ns = 1_000_000_000, .state = 0x6000_0000, .out = &r.rows, .err = &r.err, .engram = true };
        for (std.enums.values(fill.Kernel), 0..) |k, i| r.q.k.set(k, .{ .d = &r.d, .handle = @ptrFromInt((i + 1) * 16) });
        for (&r.q.streams.values, &r.q.marks.values, 0..) |*s, *e, i| {
            s.* = .{ .d = &r.d, .handle = @ptrFromInt((i + 1) * 16) };
            e.* = .{ .d = &r.d, .handle = @ptrFromInt((i + 1) * 16) };
        }
        _ = r.q.b.place(true, 0x100_0000_0000, &.{});
    }

    fn deinit(r: *Rig) void {
        Tape.arena.deinit();
        r.mem.unmap();
    }

    /// The uses of the chunk's shared buffers by a computing kernel: an address among its arguments, the part's rows from there.
    fn usesOf(r: *Rig, o: *const Tape.Op, out: *[64]Tape.Use) usize {
        const c = &Tape.chunk;
        const b = &r.q.b;
        var n: usize = 0;
        const places = [_]struct { at: u64, row: usize }{ .{ .at = b.g[0], .row = fs.own_row }, .{ .at = b.g[1], .row = fs.own_row }, .{ .at = b.xf, .row = fs.x_row }, .{ .at = b.eg[0], .row = fs.eg_row }, .{ .at = b.eg[1], .row = fs.eg_row }, .{ .at = b.tmp, .row = fs.h_row } };
        for (std.mem.bytesAsSlice(u64, o.args[0 .. o.args.len / 8 * 8])) |v| for (places) |q| for (0..c.parts) |p| {
            const x = c.part(p);
            if (v == q.at + x.first * q.row and n < out.len and !(q.at == b.tmp and p > 0)) {
                out[n] = .{ .at = v, .len = x.n * q.row, .writes = true };
                n += 1;
            }
        };
        return n;
    }
};

test "a chunk's launches: every flag waited for before its data is touched, every buffer's uses in order" {
    const r = try t.allocator.create(Rig);
    defer t.allocator.destroy(r);
    for ([_][3]usize{ .{ 0, 1024, 1024 }, .{ 36796, 1500, 1500 }, .{ 260096, 2048, 2048 }, .{ 4096, 2047, 2040 }, .{ 0, 2048, 4000 } }) |v| {
        try r.init(262144);
        defer r.deinit();
        var c = try fs.describe(1, 65536, v[0], v[1], v[0] + v[2] -| 100);
        c.epoch = 9;
        Tape.chunk = c;
        try t.expect(r.q.accepts(&c, 262144, 1 << 20, 4));
        try r.q.queue(&c);
        if (Tape.err) |e| return e;
        // every x and, with rows for the decoder's layers, `back` announced; nothing else
        try t.expectEqual((fs.layers + 1) * c.parts + @intFromBool(c.back_count > 0), Tape.flags.count());
        for (0..c.parts) |p| for (0..fs.layers + 1) |l| try t.expect(Tape.flags.contains(fs.flagAt(.xf, p, l)));
        // every pass word is the epoch before, on the polls' stream, before the first poll
        try t.expectEqual([3]u64{ r.q.state + @offsetOf(fg.State, "pass"), @typeInfo(@FieldType(fg.State, "pass")).array.len * (fs.layers + 1), c.epoch - 1 }, Tape.words.?);
        try t.expectEqual(@as(u8, @backingInt(fill.Queue.Stream.polls)), Tape.ops.items[1].stream);
        // layer 20's last x and `back` are announced after every poll of the chunk: none of them after a failed one
        const last = Tape.polls[@backingInt(fill.Queue.Stream.polls)];
        try t.expect(Tape.flags.get(fs.flagAt(.xf, c.parts - 1, fs.layers)).?[@backingInt(fill.Queue.Stream.polls)] == last);
        if (c.back_count > 0) try t.expect(Tape.flags.get(fs.flagAt(.back, 0, 0)).?[@backingInt(fill.Queue.Stream.polls)] == last);
        if (c.back_count > 0) try handedBack(&c);
        // pairs of uses: a kernel's as writes (it may), a copy's as they are
        const Seen = struct { u: Tape.Use, stream: u8, clock: Tape.Clock };
        var seen: std.ArrayList(Seen) = .empty;
        defer seen.deinit(t.allocator);
        var pairs: usize = 0;
        for (Tape.ops.items) |*o| {
            var u: [64]Tape.Use = undefined;
            var n: usize = o.uses;
            @memcpy(u[0..n], o.use[0..n]);
            if (o.kernel != null and o.kernel != @backingInt(fill.Kernel.fill_wait)) n = r.usesOf(o, &u);
            for (u[0..n]) |a| {
                for (seen.items) |*s| if ((a.writes or s.u.writes) and a.at < s.u.at + s.u.len and s.u.at < a.at + a.len) {
                    pairs += 1;
                    if (s.clock[s.stream] > o.clock[s.stream]) {
                        std.debug.print("{d} rows: {x}+{d} on stream {d} against stream {d}, kernel {?d}\n", .{ c.rows, a.at, a.len, o.stream, s.stream, o.kernel });
                        return error.UsesNotOrdered;
                    }
                };
                try seen.append(t.allocator, .{ .u = a, .stream = o.stream, .clock = o.clock });
            }
        }
        try t.expect(pairs > 1000);
    }
}

/// `back` is what prompt.replayCut leaves in ch.h and ch.pre: the streams layer 20's attention mix posted, and the pre that mix
/// READ (layer 19's), not the one it made: HIP runs the mix again on these rows.
fn handedBack(c: *const fs.Chunk) !void {
    const p = c.parts - 1;
    const row = c.back_first - c.cut[p];
    var at: usize = 0;
    var mix: fg.MixArgs = undefined;
    for (Tape.ops.items, 0..) |*o, i| if (o.kernel == @backingInt(fill.Kernel.fill_mix)) {
        at = i;
        mix = std.mem.bytesToValue(fg.MixArgs, o.args[0..@sizeOf(fg.MixArgs)]);
    };
    try t.expectEqual(@as(i32, @intCast(c.part(p).n)), mix.rows);
    // that pre is layer 19's: its ffn site was the last to write there, before the mix
    var made: ?usize = null;
    for (Tape.ops.items, 0..) |*o, i| if (o.kernel == @backingInt(fill.Kernel.fill_finish)) {
        const f = std.mem.bytesToValue(fg.FinishArgs, o.args[0..@sizeOf(fg.FinishArgs)]);
        if (f.pre_out < mix.pre_in + c.part(p).n * fs.pre_row and mix.pre_in < f.pre_out + @as(u64, @intCast(f.rows)) * fs.pre_row) made = i;
    };
    try t.expect(made.? < at);
    for ([_]struct { to: usize, from: u64, len: usize }{
        .{ .to = fs.spanOf(c, .back, 0, 0).off, .from = mix.xo + row * fs.h_row, .len = c.back_count * fs.h_row },
        .{ .to = fs.backPre(c).off, .from = mix.pre_in + row * fs.pre_row, .len = c.back_count * fs.pre_row },
    }) |x| {
        var copies: usize = 0;
        for (Tape.ops.items) |*o| if (o.uses == 2 and o.use[1].writes and o.use[1].at == Tape.slab_from + x.to) {
            copies += 1;
            try t.expectEqual(x.from, o.use[0].at);
            try t.expectEqual(x.len, o.use[0].len);
            const m = &Tape.ops.items[at];
            try t.expect(m.clock[m.stream] <= o.clock[m.stream]);
        };
        try t.expectEqual(@as(usize, 1), copies);
    }
}

test "a launch the driver refuses ends the chunk there" {
    const r = try t.allocator.create(Rig);
    defer t.allocator.destroy(r);
    try r.init(262144);
    defer r.deinit();
    var c = try fs.describe(0, 0, 0, 2048, 2048);
    c.epoch = 1;
    Tape.chunk = c;
    Tape.fails_at = 500;
    try t.expectError(error.NotReady, r.q.queue(&c));
    try t.expectEqual(@as(usize, 500), Tape.ops.items.len);
    // and one whose arguments are outside a kernel's limits is never launched
    Tape.fails_at = null;
    r.s.w.layers[7].wqb.K2 = 11;
    try t.expectError(error.CardRefused, r.q.queue(&c));
    try t.expectEqual(@as(usize, 7), r.q.where.layer);
}

test "chunks the card does not take" {
    const r = try t.allocator.create(Rig);
    defer t.allocator.destroy(r);
    try r.init(262144);
    defer r.deinit();
    const good = try fs.describe(3, 8192, 4096, 2048, 6100);
    const ok = struct {
        fn f(q: *Rig, c: fs.Chunk) bool {
            return q.q.accepts(&c, 262144, 1 << 20, 4);
        }
    }.f;
    try t.expect(ok(r, good));
    inline for (.{ .{ "slot", 4 }, .{ "start", 4097 }, .{ "start", 262144 - 2046 }, .{ "base", (1 << 20) - 4096 }, .{ "base", 1 }, .{ "parts", 0 }, .{ "parts", 4 }, .{ "rows", 2047 }, .{ "engram", 1 }, .{ "back_first", 100 }, .{ "back_count", 129 } }) |x| {
        var c = good;
        @field(c, x[0]) = x[1];
        try t.expect(!ok(r, c));
    }
    for ([_][4]u32{ .{ 0, 100, 1024, 2048 }, .{ 0, 128, 256, 2048 }, .{ 0, 0, 1024, 2048 }, .{ 128, 768, 1408, 2048 } }) |cut| {
        var c = good;
        c.cut = cut;
        try t.expect(!ok(r, c));
    }
}
