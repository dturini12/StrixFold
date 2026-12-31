//! The card of api.zig over CUDA: its context, two streams, modules, weights, pools, rings, scratch and the slab's
//! registration, the checks of a start, and the calls between rounds. sched.zig has the round's launches.
//!
//! This file and sched.zig name CUDA: dsv41.zig imports them (card_cuda) only in a build with card_build.on, which also has
//! the modules `cuda` and `card_kernels`. A binary without the card has none of it.
//!
//! Failures. Before the first round: one line `dsv41: CARD=1 needs ...`, everything freed. In a round: the slab's fault line
//! of the card, so that every waiter returns; check() then logs and returns CollectiveFailed. close() returns also when the
//! driver answers every call with an error, as it does after a kernel's fault.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const api = @import("api.zig");
const cache = @import("cache.zig");
const slab = @import("slab.zig");
const coll = @import("../coll.zig");
pub const glue = @import("glue.zig");
pub const sched = @import("sched.zig");
const hot_mod = if (@hasDecl(cuda, "is_hip")) @import("hot.zig") else struct {};
const Sched = sched.Sched;
const Io = std.Io;

/// The kernels' code, a cubin or fatbin each (8-byte aligned).
pub const Images = std.EnumArray(sched.Kernel.Mod, []const u8);

/// What a test changes.
pub const Setup = struct {
    images: *const Images, // open: the build's own
    /// false: the state and the epochs untouched by the start's rounds.
    selftest: bool = true,
};

/// Card memory for the modules' code, the kernels' stacks and the driver's own pools, beyond the buffers.
const code_bytes = 256 << 20;
const round_trips = 1000;

pub const Impl = struct {
    gpa: std.mem.Allocator,
    d: cuda.Driver,
    ctx: cuda.Context,
    mem: api.Slab,
    reg: cuda.Registered,
    modules: std.EnumArray(sched.Kernel.Mod, cuda.Module),
    weights: cuda.DeviceBuffer,
    rope: cuda.DeviceBuffer,
    store: cuda.DeviceBuffer, // rings, raw stores, pools
    scratch: cuda.DeviceBuffer,
    status: cuda.DeviceBuffer,
    pinned: cuda.HostBuffer,
    s: Sched,
    streams: usize,
    pool: usize,
    context: usize,
    last: api.Desc = undefined, // the last round queued
    ran: bool = false,
    /// A driver call failed in a round: nothing more is asked of the card.
    broken: bool = false,
    /// The thread that queues the rounds. turn: moves when there is something to do (a round, or the end); busy: until the round
    /// is queued. While busy the thread owns `s`, `broken` and the streams.
    thread: ?std.Thread = null,
    turn: std.atomic.Value(u32) = .init(0),
    busy: std.atomic.Value(u32) = .init(0),
    ending: bool = false,
    /// What the thread queues in a round's place: a prompt chunk (fill_card.zig).
    job: ?Job = null,

    pub const Job = struct { ptr: *anyopaque, run: *const fn (*anyopaque) anyerror!void };

    fn loop(c: *Impl) void {
        var seen: u32 = 0;
        while (true) {
            while (c.turn.load(.acquire) == seen) futexWait(&c.turn, seen);
            seen +%= 1;
            if (c.ending) return;
            const job = c.job;
            c.job = null;
            if (job) |j| c.with(j) catch {
                c.broken = true; // (its own slab has the fault)
            } else c.launchAll() catch {
                c.broken = true;
                c.give_up(.driver);
            };
            c.busy.store(0, .release);
            futexWake(&c.busy);
        }
    }

    fn with(c: *Impl, j: Job) !void {
        try c.enter();
        defer c.leave();
        try j.run(j.ptr);
    }

    /// Hands `j` to the launch thread, which has nothing to do (queued() before it, by the same caller).
    pub fn start(c: *Impl, j: ?Job) void {
        c.job = j;
        c.busy.store(1, .monotonic);
        _ = c.turn.fetchAdd(1, .release);
        futexWake(&c.turn);
    }

    fn launchAll(c: *Impl) !void {
        try c.enter();
        defer c.leave();
        c.s.queue(&c.last) catch |err| {
            const w = c.s.where;
            std.log.err("dsv41: card round {d}: {s} of layer {d}, group {d}: {s} ({t})", .{ c.last.epoch, @tagName(w.kernel), w.layer, w.group, if (err == error.CardRefused) "its arguments are outside the kernel's limits, not launched" else "the driver refused it", err });
            return err;
        };
    }

    /// Until the round is queued. The launches wait for nothing: about 2 ms. (A chunk: as long as the driver's queues are full.)
    pub fn queued(c: *Impl) void {
        var turns: usize = 0;
        while (c.busy.load(.acquire) != 0) : (turns += 1) {
            if (turns > 2000) futexWait(&c.busy, 1) else std.atomic.spinLoopHint();
        }
    }

    pub fn enter(c: *Impl) !void {
        try c.ctx.makeCurrent();
    }

    pub fn leave(c: *Impl) void {
        _ = c.d.api.cuCtxSetCurrent(null);
    }

    fn of(ptr: *anyopaque) *Impl {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn card(c: *Impl) api.Card {
        return .{ .ptr = c, .vtable = &.{ .queueRound = queueRound, .finish = finish, .check = check, .logits = logits, .image = image, .pool = poolRows, .close = close } };
    }

    /// The round cannot end: a fault line, so that every other waiter returns. The host's: the card's belongs to its kernels,
    /// which may be writing it.
    fn give_up(c: *Impl, why: slab.Why) void {
        const w = c.s.where;
        c.mem.fail(.host, .{ .why = why, .group = @intCast(w.group), .layer = @intCast(w.layer) });
    }

    fn queueRound(ptr: *anyopaque, d: *const api.Desc) anyerror!void {
        const c = of(ptr);
        c.queued();
        if (c.broken) return error.CollectiveFailed;
        if (!c.s.accepts(d, c.context, c.pool, c.streams)) {
            std.log.err("dsv41: card round {d}: {d} rows in {d} groups, bucket {d}, head {d}: not a round the card takes", .{ d.epoch, d.rows, d.groups, d.bucket, d.head });
            c.s.where = .{};
            c.give_up(.data);
            return error.BadRound;
        }
        c.ran = true;
        c.last = d.*;
        c.start(null);
    }

    fn finish(ptr: *anyopaque) anyerror!void {
        const c = of(ptr);
        c.queued();
        // an error here is check's to report: the caller still has the link to finish
        c.enter() catch return c.dead();
        defer c.leave();
        for (c.s.streams) |x| x.synchronize() catch c.dead();
        if (!c.broken) c.s.prof.harvest();
    }

    fn dead(c: *Impl) void {
        if (!c.broken) c.s.where = .{};
        c.broken = true;
        c.give_up(.driver);
    }

    fn check(ptr: *anyopaque) coll.Error!void {
        const c = of(ptr);
        if (c.ran and !c.broken) for (0..c.last.groups) |k| {
            const err = c.s.back[k].err;
            const odd = c.s.back[k].odd;
            if (err != 0) std.log.err("dsv41: card round {d}: the index kernel refused group {d}'s arguments (err {d})", .{ c.last.epoch, k, err });
            if (odd != 0) {
                const first = (1 << 31) - odd;
                std.log.err("dsv41: card round {d}: row {d} (position {d}): logit {d} is a NaN or infinite, the first of its group: no token is taken from this round", .{ c.last.epoch, c.last.start[k] + (first >> 17), c.last.pos[c.last.start[k] + (first >> 17)], first & 0x1ffff });
            }
            if (err == 0 and odd == 0) continue;
            c.s.where = .{ .group = k, .layer = if (odd != 0) slab.layers - 1 else 0 };
            c.give_up(.data);
            c.broken = true;
        };
        try api.checkSlab(c.mem);
        if (c.broken) return error.CollectiveFailed;
    }

    fn logits(ptr: *anyopaque, rows: usize) anyerror!void {
        const c = of(ptr);
        if (!c.ran or c.broken or rows != c.last.rows) return error.BadRound;
        try c.enter();
        defer c.leave();
        for (0..c.last.groups) |k| {
            const r = c.last.group(k);
            const to = c.mem.span(.{ .off = slab.logits_off + r.start * slab.logits_row, .len = r.n * slab.logits_row });
            try c.d.check(c.d.api.cuMemcpyDtoH_v2(to.ptr, c.s.grp[k].logits, to.len), "cuMemcpyDtoH");
        }
    }

    fn image(ptr: *anyopaque, dir: api.Card.Dir, slot: usize, buf: usize) anyerror!void {
        const c = of(ptr);
        if (slot >= c.streams or buf >= slab.state_bufs) return error.BadSlot;
        try c.copy(glue.spansImage(c.reg.ptr, buf, dir == .to_card, slot, &c.s.st.ring, &c.s.st.raws));
    }

    fn poolRows(ptr: *anyopaque, dir: api.Card.Dir, base: usize, from: usize, to: usize, buf: usize) anyerror!void {
        const c = of(ptr);
        if (base + to > c.pool or buf >= slab.state_bufs) return error.BadPiece;
        try c.copy(try glue.spansPool(c.reg.ptr, buf, dir == .to_card, base, from, to, &c.s.st.planes));
    }

    pub fn copy(c: *Impl, a: glue.SpansArgs) !void {
        if (c.broken) return error.CollectiveFailed;
        try c.enter();
        defer c.leave();
        errdefer c.broken = true;
        try c.s.spans(a);
        try c.s.streams[0].synchronize();
    }

    fn close(ptr: *anyopaque) void {
        const c = of(ptr);
        c.stop();
        c.enter() catch {};
        for (c.s.streams) |x| _ = c.d.api.cuStreamSynchronize(x.handle);
        c.s.graphs.report();
        c.s.graphs.deinit();
        if (comptime @hasDecl(cuda, "is_hip")) {
            if (c.s.hot) |ht| {
                ht.report();
                ht.deinit();
                c.s.hot = null;
            }
        }
        c.s.prof.report();
        c.s.prof.deinit(c.gpa);
        for (&c.s.stored) |*e| e.deinit();
        for (&c.s.streams) |*x| x.deinit();
        for ([_]*cuda.DeviceBuffer{ &c.status, &c.scratch, &c.store, &c.rope, &c.weights }) |b| b.free();
        c.pinned.free();
        c.reg.deinit();
        for (&c.modules.values) |*m| m.unload();
        c.ctx.deinit();
        c.leave();
        c.d.close();
        c.gpa.destroy(c);
    }

    fn stop(c: *Impl) void {
        c.queued();
        c.ending = true;
        _ = c.turn.fetchAdd(1, .release);
        futexWake(&c.turn);
        if (c.thread) |t| t.join();
        c.thread = null;
    }

    /// cuMemsetD8 returns before it is done, and the streams (non-blocking) do not wait for it: without the wait it could erase
    /// what they write next.
    pub fn zeroStore(c: *Impl) !void {
        try c.store.fill8(0, null);
        try c.ctx.synchronize();
    }

    /// Rings, raw stores, pools and the kernels' status as a new card has them.
    pub fn clear(c: *Impl) !void {
        try c.zeroStore();
        try c.status.fill8(0, null);
        try c.ctx.synchronize();
        @memset(c.pinned.bytes, 0);
        c.ran = false;
    }
};

fn need(comptime fmt: []const u8, args: anytype, err: anyerror) anyerror {
    std.log.err("dsv41: CARD=1 needs " ++ fmt, args);
    return err;
}

fn futexWait(v: *const std.atomic.Value(u32), old: u32) void {
    _ = std.os.linux.futex_4arg(v, .{ .cmd = .WAIT, .private = true }, old, null);
}

fn futexWake(v: *const std.atomic.Value(u32)) void {
    _ = std.os.linux.futex_3arg(v, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
}

const mib = 1 << 20;

/// api.OpenCard, with the kernels built into this binary.
pub fn open(gpa: std.mem.Allocator, io: Io, mem: api.Slab, o: *const api.CardOptions) anyerror!api.Card {
    const kernels = @import("card_kernels");
    var images: Images = undefined;
    inline for (comptime std.enums.values(sched.Kernel.Mod)) |m| images.set(m, &@field(kernels, @tagName(m)));
    return (try openImpl(gpa, io, mem, o, &.{ .images = &images })).card();
}
comptime {
    if (@as(?api.OpenCard, open) == null) unreachable; // its type is the interface's
}

pub fn openImpl(gpa: std.mem.Allocator, io: Io, mem: api.Slab, o: *const api.CardOptions, setup: *const Setup) !*Impl {
    const t0 = Io.Timestamp.now(io, .awake);
    // settings
    if (std.c.getenv("TF_DS_EDIT")) |v| if (v[0] != 0) return need("the plain weights: TF_DS_EDIT is set, and the card's file has no edits", .{}, error.CardConflict);
    if (o.streams < 1 or o.streams > api.max_streams) return need("1 to {d} streams, not {d}", .{ api.max_streams, o.streams }, error.CardConflict);
    if (o.context < 1 or o.context > glue.index_n_max or o.pool < 2 or o.pool % 2 != 0) return need("a context of at most {d} positions and an even pool, not {d} and {d}", .{ glue.index_n_max, o.context, o.pool }, error.CardConflict);
    if (o.key.len != 40) return need("both rank caches' keys (40 characters), not \"{s}\"", .{o.key}, error.CardConflict);
    const head = mem.at(slab.Head, slab.head_off).*;
    if (head.magic != slab.magic or head.wait_ns == 0) return need("an initialised slab with a wait limit", .{}, error.CardConflict);

    const c = try gpa.create(Impl);
    errdefer gpa.destroy(c);
    c.* = .{ .gpa = gpa, .d = undefined, .ctx = undefined, .mem = mem, .reg = undefined, .modules = undefined, .weights = undefined, .rope = undefined, .store = undefined, .scratch = undefined, .status = undefined, .pinned = undefined, .s = undefined, .streams = o.streams, .pool = o.pool, .context = o.context };
    c.d = cuda.Driver.openPath(o.lib) catch |err| return need("NVIDIA's driver: {s} does not open", .{o.lib}, err);
    errdefer c.d.close();
    const d = &c.d;

    // the device
    if (try d.deviceCount() < 1) return need("an NVIDIA card: the driver sees none", .{}, error.NoCard);
    const cap = try d.capability(0);
    if (cap < 86 or cap >= 90) return need("a card of compute capability 8.6 (its kernels' code), not {d}.{d}", .{ cap / 10, cap % 10 }, error.WrongCard);
    c.ctx = try cuda.Context.init(d, 0);
    errdefer c.ctx.deinit();
    defer c.leave();

    // the weights' file, before anything is allocated for it
    var why: cache.Why = .{};
    var file = cache.File.open(gpa, io, o.weights, .{ .keys = .{ o.key[0..20].*, o.key[20..40].* } }, &why) catch |err| return need("the weight file {s}: {s}", .{ o.weights, why.text() }, err);
    defer file.close(io);
    for ([_]?u64{ o.print, o.print1 }, 0..) |print, rank| if (print) |p| if (p != file.header.prints[rank])
        return need("a weight file made from the ranks' caches: {s} was made from other bytes than rank {d}'s (its fingerprint differs), write it again", .{ o.weights, rank }, error.CardFileOtherSource);

    // TF_DS_CARD_ROUNDS=0 (forward.zig): prompt chunks alone. The card then never runs a round, so it holds what layers 0 to
    // 20 of a chunk read and nothing of the decoder's: no weights of layers 21 to 39, no head, no pool of layer 20.
    const chunks_only = if (std.c.getenv("TF_DS_CARD_ROUNDS")) |v| v[0] == '0' and v[1] == 0 else false;
    const places = try gpa.alloc(?u64, file.tensors.len);
    defer gpa.free(places);
    var weights_len: usize = 0;
    for (places, file.tensors, 0..) |*to, *t, i| {
        const l = file.layerOf(i) orelse file.layers;
        const kept = !chunks_only or l <= chunk_layers or (l == file.layers and t.bytes <= mib);
        to.* = if (kept) weights_len else null;
        if (kept) weights_len = std.mem.alignForward(usize, weights_len + @as(usize, @intCast(t.bytes)), 256);
    }
    if (!chunks_only) {
        // (the file's own places, as before)
        for (places, file.tensors) |*to, *t| to.* = t.offset;
        weights_len = file.data().len;
    }

    // memory
    const keys = @max(o.context, 1024);
    const rope_rows = o.context + slab.max_rows + 1;
    const rope_len = std.mem.alignForward(usize, rope_rows * 32 * 4, 256);
    const sizes = sched.Group.sizes(keys, o.engram);
    var plan: Plan = .{};
    const store_len = plan.store(o.streams, o.pool, !chunks_only);
    var scratch_len: usize = 0;
    inline for (@typeInfo(sched.Group).@"struct".field_names) |f| scratch_len += (@sizeOf(@FieldType(sched.Group, f)) / 8) * std.mem.alignForward(usize, @field(sizes, f), 256);
    scratch_len *= slab.max_groups;
    const buffers = weights_len + 4 * rope_len + store_len + scratch_len + @sizeOf(sched.Status);
    const room = try c.ctx.memInfo();
    if (room.free < buffers + code_bytes) return need("{d} MiB free on the card, it has {d} (of {d})", .{ (buffers + code_bytes) / mib, room.free / mib, room.total / mib }, error.CardTooSmall);

    // every module, before any launch: a load behind a waiting kernel hangs
    var loaded: usize = 0;
    errdefer for (c.modules.values[0..loaded]) |*m| m.unload();
    for (&c.modules.values, setup.images.values, 0..) |*m, bytes, i| {
        m.* = cuda.Module.load(d, bytes) catch |err| return need("the {s} kernels' code for this card", .{@tagName(@as(sched.Kernel.Mod, @fromBackingInt(@intCast(i))))}, err);
        loaded += 1;
    }
    for (std.enums.values(sched.Kernel)) |k| {
        var name: [64]u8 = undefined;
        const f = c.modules.get(k.module()).function(try std.fmt.bufPrintSentinel(&name, "tf_ds_card_{s}", .{@tagName(k)}, 0)) catch |err| return need("a kernel {s}", .{@tagName(k)}, err);
        if (k.dynamicShared()) try f.allowDynamicShared(glue.denseSmem(sched.rows_max));
        c.s.k.set(k, f);
    }

    c.weights = try .alloc(d, weights_len);
    errdefer c.weights.free();
    for (file.tensors, places) |*t, place| {
        file.check(t, &why) catch |err| return need("a sound weight file: {s}: {s}", .{ o.weights, why.text() }, err);
        if (place) |at| try c.weights.upload(@intCast(at), file.bytesOf(t));
    }
    // read back once: a wrong bit on the way would stay for the process's life, in every reply
    const back_from = Io.Timestamp.now(io, .awake);
    var back: cuda.HostBuffer = try .alloc(d, 16 * mib);
    defer back.free();
    for (file.tensors, places) |*t, place| if (place) |at| try sameOnCard(&c.weights, @intCast(at), file.bytesOf(t), back.bytes, t.name);
    const back_s = seconds(io, back_from);
    c.s.w = readWeights(&file, c.weights.ptr, places, o.engram) catch |err| return need("a weight file with every tensor of a round", .{}, err);

    c.rope = try .alloc(d, 4 * rope_len);
    errdefer c.rope.free();
    try loadTables(gpa, io, o.tables, &c.rope, rope_rows, rope_len, back.bytes);
    c.store = try .alloc(d, store_len);
    errdefer c.store.free();
    c.scratch = try .alloc(d, scratch_len);
    errdefer c.scratch.free();
    try c.scratch.fill8(0, null);
    c.status = try .alloc(d, @sizeOf(sched.Status));
    errdefer c.status.free();
    c.pinned = try .alloc(d, slab.max_groups * (@sizeOf(sched.Glue) + @sizeOf(sched.Own)));
    errdefer c.pinned.free();
    try c.clear();

    c.reg = cuda.Registered.init(d, mem.mem) catch |err| return need("the slab's {d} MiB registered with CUDA", .{mem.mem.len / mib}, err);
    errdefer c.reg.deinit();

    var streams: usize = 0;
    errdefer for (c.s.streams[0..streams]) |*x| x.deinit();
    for (&c.s.streams) |*x| {
        x.* = try .init(d, true);
        streams += 1;
    }
    var events: usize = 0;
    errdefer for (c.s.stored[0..events]) |*e| e.deinit();
    for (&c.s.stored) |*e| {
        e.* = try .init(d, false);
        events += 1;
    }
    var at = c.scratch.ptr;
    for (&c.s.grp) |*g| inline for (@typeInfo(sched.Group).@"struct".field_names) |f| {
        const n = std.mem.alignForward(usize, @field(sizes, f), 256);
        const to = &@field(g, f);
        if (@TypeOf(to.*) == u64) {
            to.* = at;
            at += n;
        } else for (to) |*x| {
            x.* = at;
            at += n;
        }
    };
    const r = c.rope.ptr;
    c.s.st = plan.state(c.store.ptr);
    c.s.st.cos = .{ r, r + 2 * rope_len };
    c.s.st.sin = .{ r + rope_len, r + 3 * rope_len };
    c.s.slab_at = c.reg.ptr;
    c.s.wait_ns = head.wait_ns;
    c.s.status = c.status.ptr;
    c.s.out = @ptrCast(@alignCast(c.pinned.bytes.ptr));
    c.s.back = @ptrCast(@alignCast(c.pinned.bytes.ptr + slab.max_groups * @sizeOf(sched.Glue)));
    c.s.sms = @intCast(try c.ctx.attribute(.multiprocessor_count));
    c.s.keys = keys;
    c.s.engram = o.engram;
    c.s.launches = 0;
    c.s.broken = .no;
    c.s.last = @splat(0);
    c.s.where = .{};
    c.s.prof = .{};
    c.s.graphs = .{};
    c.s.capturing = false;
    if (comptime @hasDecl(cuda, "is_hip")) c.s.hot = null;
    const sk_stock = if (std.c.getenv("TF_DS_CARD_SK_STOCK")) |v| v[0] == '1' and v[1] == 0 else false;
    c.s.sk_hip = @hasDecl(cuda, "is_hip") and !sk_stock;

    const prof_on = if (std.c.getenv("TF_DS_CARD_PROFILE")) |v| v[0] == '1' and v[1] == 0 else false;
    const prefill_on = if (std.c.getenv("TF_DS_CARD_PREFILL")) |v| v[0] == '1' and v[1] == 0 else false;
    const sched_graphs_force_on = if (std.c.getenv("TF_DS_CARD_SCHED_GRAPHS")) |v| v[0] == '1' and v[1] == 0 else false;
    // On ROCm/gfx1201, card sched HIP graphs run decode rounds about half as fast once CARD_PREFILL=1 has opened its own
    // streams, with or without a hot pack (CP-10a, hot pack off: code 48.2 -> 85.2 tok/s, prose 39.5 -> 54.3 with them off;
    // CP-9d saw the same with a hot pack). Without CARD_PREFILL they neither help nor hurt. So CARD_PREFILL=1 keeps the iGPU
    // graphs and runs the card's rounds eagerly (override with TF_DS_CARD_SCHED_GRAPHS=1).
    const graphs_off = (if (std.c.getenv("TF_DS_CARD_GRAPHS")) |v| v[0] == '0' and v[1] == 0 else false) or
        (if (std.c.getenv("TF_DS_CARD_SCHED_GRAPHS")) |v| v[0] == '0' and v[1] == 0 else false) or
        (@hasDecl(cuda, "is_hip") and prefill_on and !sched_graphs_force_on);
    if (@hasDecl(cuda, "is_hip") and !prof_on and !graphs_off) {
        try c.s.graphs.init(gpa, c.modules.get(.link));
    }
    errdefer c.s.graphs.deinit();

    var name: [64]u8 = undefined;
    std.log.info("dsv41: card {s}: {d} MiB of weights, {d} of pools and rings, {d} of RoPE tables, {d} of scratch; {d} MiB free before, {d} after (graphs={s})", .{ try c.ctx.name(&name), c.weights.len / mib, c.store.len / mib, c.rope.len / mib, c.scratch.len / mib, room.free / mib, (try c.ctx.memInfo()).free / mib, if (c.s.graphs.on) "on" else "off" });
    c.thread = try std.Thread.spawn(.{}, Impl.loop, .{c});
    errdefer c.stop();
    if (setup.selftest) {
        // on a failure nothing may run any more when the buffers go: every kernel's wait is bounded
        errdefer {
            c.enter() catch {};
            c.ctx.synchronize() catch {};
        }
        roundTrips(c, io) catch |err| return need("{d} flag round trips within the wait limit", .{round_trips}, err);
        // (a round needs every layer and the head: with chunks alone the start's chunk, fill_card.selfTest, is the check)
        if (!chunks_only) replay(c, &file.header.keys) catch |err| return need("the start's round to give the stored result", .{}, err);
        try c.enter();
        try c.clear();
        mem.init(head.rank, head.wait_ns);
    }
    if (prof_on) {
        try c.enter();
        try c.s.prof.init(gpa, d);
    }
    if (comptime @hasDecl(cuda, "is_hip")) {
        try c.enter();
        const card_k = @import("card_kernels");
        if (chunks_only) {
            if (std.c.getenv("TF_DS_CARD_HOT_PACK")) |v| if (v[0] != 0) std.log.warn("dsv41: card: TF_DS_CARD_HOT_PACK is not loaded with TF_DS_CARD_ROUNDS=0: hot routed experts on the card are a round's", .{});
        } else if (try hot_mod.Hot.openIfEnabled(gpa, d, &c.ctx, c.modules.get(.route), &card_k.hot_experts)) |ht| {
            c.s.hot = ht;
            // Drop any graphs captured during startup replay() so live graphs include hot_split + hot.run.
            if (c.s.graphs.on) {
                c.s.graphs.deinit();
                try c.s.graphs.init(gpa, c.modules.get(.link));
            }
        }
    }
    std.log.info("dsv41: card open after {d:.1} s, {d:.1} of them for the weights read back", .{ seconds(io, t0), back_s });
    return c;
}

/// The places of rings, raw stores and pools in one allocation.
const Plan = struct {
    ring: [slab.layers]usize = undefined,
    raws: [6]usize = undefined,
    planes: [4][4]usize = undefined,

    /// rounds: false for a card that reads prompt chunks alone, which has no use for the decoder's rings and layer 20's pool.
    fn store(p: *Plan, streams: usize, pool: usize, rounds: bool) usize {
        var at: usize = 0;
        const take = struct {
            fn f(n: *usize, len: usize) usize {
                const was = n.*;
                n.* = std.mem.alignForward(usize, was + len, 256);
                return was;
            }
        }.f;
        for (&p.ring, 0..) |*x, l| x.* = take(&at, if (rounds or l < chunk_layers) streams * slab.ring_bytes else 0);
        for (&p.raws) |*x| x.* = take(&at, streams * slab.raw_bytes);
        for (&p.planes, slab.pool_ratio, slab.pool_layers) |*l, ratio, source| for (l, slab.plane_row) |*x, row| {
            x.* = take(&at, if (rounds or source < chunk_layers) pool / ratio * row else 0);
        };
        return at;
    }

    fn state(p: *const Plan, base: u64) sched.State {
        var s: sched.State = undefined;
        for (&s.ring, p.ring) |*x, at| x.* = base + at;
        for (&s.raws, p.raws) |*x, at| x.* = base + at;
        for (&s.planes, p.planes) |*l, from| for (l, from) |*x, at| {
            x.* = base + at;
        };
        return s;
    }
};

/// std.mem.eql, whose code for zen 5 is ten times slower (1 GB/s): the start reads 5 GB back.
pub fn same(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    const block = 4096;
    var i: usize = 0;
    while (a.len - i >= block) : (i += block) {
        var x: u64 = 0;
        for (std.mem.bytesAsSlice(u64, a[i..][0..block]), std.mem.bytesAsSlice(u64, b[i..][0..block])) |p, q| x |= p ^ q;
        if (x != 0) return false;
    }
    return std.mem.eql(u8, a[i..], b[i..]);
}

/// The bytes at `at` of a buffer, read back in pieces of `room`, are `want`.
fn sameOnCard(b: *cuda.DeviceBuffer, at: usize, want: []const u8, room: []u8, name: []const u8) !void {
    var i: usize = 0;
    while (i < want.len) {
        const n = @min(room.len, want.len - i);
        try b.download(at + i, room[0..n]);
        if (!same(room[0..n], want[i..][0..n])) return need("memory that keeps its bits: {s} read back from the card is not what was sent (its bytes {d} to {d})", .{ name, i, i + n }, error.CardUploadDiffers);
        i += n;
    }
}

fn seconds(io: Io, from: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(from.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
}

fn loadTables(gpa: std.mem.Allocator, io: Io, dir: []const u8, to: *cuda.DeviceBuffer, rows: usize, step: usize, back: []u8) !void {
    const part = try gpa.alloc(u8, rows * 32 * 4);
    defer gpa.free(part);
    for ([_][]const u8{ "rope-plain-cos.f32", "rope-plain-sin.f32", "rope-compressed-cos.f32", "rope-compressed-sin.f32" }, 0..) |name, i| {
        const path = try std.fs.path.join(gpa, &.{ dir, name });
        defer gpa.free(path);
        var f = Io.Dir.cwd().openFile(io, path, .{}) catch |err| return need("the RoPE table {s}", .{path}, err);
        defer f.close(io);
        if (try f.readPositionalAll(io, part, 0) != part.len) return need("{d} rows in the RoPE table {s}", .{ rows, path }, error.ShortRopeTable);
        try to.upload(i * step, part);
        try sameOnCard(to, i * step, part, back, name);
    }
}

/// places: each tensor's place in the card's buffer; null: not loaded (a card of prompt chunks alone), and its address is 0.
fn readWeights(f: *const cache.File, base: u64, places: []const ?u64, engram: bool) !sched.Weights {
    const R = struct {
        f: *const cache.File,
        base: u64,
        places: []const ?u64,

        /// The card's address of the file's data offset `off`, which lies in one tensor.
        fn at(x: @This(), off: u64) u64 {
            for (x.f.tensors, x.places) |*y, place| if (off >= y.offset and off < y.offset + y.bytes) {
                return if (place) |p| x.base + p + (off - y.offset) else 0;
            };
            return 0;
        }
        fn t(x: @This(), l: ?usize, role: cache.Role) !u64 {
            return x.at((x.f.tensor(l, role) orelse return error.MissingTensor).offset);
        }
        fn lin(x: @This(), l: ?usize, p: cache.Proj) !glue.Lin {
            const v = x.f.linear(l, p) orelse return error.MissingTensor;
            return .{ .T = x.at(v.T), .suh = x.at(v.suh), .svh = x.at(v.svh), .K = @intCast(v.K), .N = @intCast(v.N), .K2 = @intCast(v.K2) };
        }
    };
    const x: R = .{ .f = f, .base = base, .places = places };
    var w: sched.Weights = .{ .head = try x.lin(null, .head), .norm = try x.t(null, .norm) };
    for (&w.layers, 0..) |*y, l| {
        inline for (.{
            .{ "an", .attn_norm }, .{ "fn_a", .hc_attn_fn },  .{ "sc_a", .hc_attn_scale }, .{ "ba_a", .hc_attn_base },
            .{ "fnw", .ffn_norm }, .{ "fn_f", .hc_ffn_fn },   .{ "sc_f", .hc_ffn_scale },  .{ "ba_f", .hc_ffn_base },
            .{ "qn", .q_norm },    .{ "kvn", .kv_norm },      .{ "sink", .sink },          .{ "gate", .gate_w },
            .{ "bias", .gate_b },  .{ "woa_suh", .wo_a_suh },
        }) |p| @field(y, p[0]) = try x.t(l, p[1]);
        inline for (.{
            .{ "wqa", .wq_a }, .{ "wkv", .wkv }, .{ "wqb", .wq_b }, .{ "wob", .wo_b }, .{ "w1", .shared_w1 }, .{ "w3", .shared_w3 }, .{ "w2", .shared_w2 },
        }) |p| @field(y, p[0]) = try x.lin(l, p[1]);
        for (&y.woa, 0..) |*v, g| v.* = try x.lin(l, .woA(g));
        if (std.mem.indexOfScalar(u8, &slab.pool_layers, @intCast(l))) |p| {
            y.cwkv = try x.lin(l, .comp_wkv);
            if (slab.pool_ratio[p] == 2) y.cgate = try x.lin(l, .comp_wgate);
            y.iwk = try x.lin(l, .idx_wk);
            y.cn = try x.t(l, .comp_norm);
            y.ikn = try x.t(l, .idx_k_norm);
        }
        if (f.linear(l, .idx_wq_b) != null) {
            y.iwqb = try x.lin(l, .idx_wq_b);
            y.wproj = try x.t(l, .idx_proj_h);
        }
        if (engram and (l == engram_at[0] or l == engram_at[1])) {
            y.eng = try x.lin(l, .engram_wkv);
            y.qk = try x.t(l, .engram_qk);
        }
    }
    return w;
}
const engram_at = sched.engram_at;
/// A prompt chunk's last layer on the card (fill_slab.layers): its attention mix alone.
const chunk_layers = 20;

// ---- the checks of a start that run on the card ----

/// The host raises a flag, the card's poll copies the data after it and its publish answers: 1,000 times.
fn roundTrips(c: *Impl, io: Io) !void {
    const m = c.mem;
    const a = &c.s.grp[0];
    var ns: [round_trips]u64 = undefined;
    const sum = m.span(.{ .off = slab.sum_off, .len = slab.part_row });
    const x = m.span(.{ .off = slab.x_off, .len = slab.x_row });
    for (&ns, 1..) |*n, i| {
        const epoch: u32 = @intCast(i);
        const at: glue.At = .{ .slab = c.s.slab_at, .state = c.s.status, .wait_ns = c.s.wait_ns, .epoch = epoch, .group = 0, .start = 0, .rows = 1 };
        try c.s.poll(0, glue.pollSum(at, 0, a.G));
        try c.s.publish(0, glue.publishX(at, 0, a.G, a.pick, a.wts));
        @memset(sum, @truncate(i));
        // the poll runs by now or soon: what is timed is the flags' way, not the launches
        const wait = Io.Timestamp.now(io, .awake);
        while (wait.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds < 20_000) std.atomic.spinLoopHint();
        const t = Io.Timestamp.now(io, .awake);
        m.raise(slab.flagAt(.ret, 0, 0), epoch);
        while (true) {
            const now: u64 = @intCast(t.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds);
            if (m.isUp(slab.flagAt(.pub_x, 0, 0), epoch)) {
                n.* = now;
                break;
            }
            if (now > c.s.wait_ns or m.failed()) {
                std.log.err("dsv41: card: flag round trip {d} did not come back in {d} ms", .{ i, now / 1_000_000 });
                return error.FlagLate;
            }
        }
        if (!std.mem.allEqual(u8, x, @truncate(i))) return error.FlagBeforeData;
    }
    try c.ctx.synchronize();
    std.mem.sort(u64, &ns, {}, std.sort.asc(u64));
    std.log.info("dsv41: card: {d} flag round trips: median {d:.1} us, the longest {d:.1} us", .{ round_trips, us(ns[round_trips / 2]), us(ns[round_trips - 1]) });
}

fn us(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e3;
}

/// The start's round: its two rows' tokens, and the top logits as this repository's kernels gave them on a 4090.
const Known = struct { keys: [2][]const u8, token: [2]u32, logit: [2]f32 };
const known: Known = .{ .keys = .{ "a0c4889699c27acf04e3", "e5859709e2dae747d477" }, .token = .{ 83762, 101638 }, .logit = .{ 12.962365, 13.715972 } };
/// How far a top logit may lie from the stored one.
const logit_slack = 0.01;

/// A round of two rows from made-up inputs, at positions 0 and 1 of an empty state: in two groups and in one, which must agree
/// bit for bit, and against the stored result when the weights are the known ones. The buckets make every kernel run
/// once: a short index, whole scores, scores among the candidates.
fn replay(c: *Impl, keys: *const [2]cache.Key) !void {
    const m = c.mem;
    var rng: std.Random.DefaultPrng = .init(41);
    const r = rng.random();
    for (m.at([2 * slab.hidden]u16, slab.emb_off)) |*x| x.* = bf16(0.05 * r.floatNorm(f32));
    for (0..slab.engram_layers) |j| for (m.at([2 * slab.engram_k]u16, slab.engram_off + j * slab.engram_step)) |*x| {
        x.* = bf16(r.floatNorm(f32));
    };
    var sums: [2][slab.hidden]f32 = undefined;
    for (&sums) |*s| for (s) |*x| {
        x.* = 0.02 * r.floatNorm(f32);
    };
    const card = c.card();
    const first = try c.gpa.create([2 * slab.vocab]f32);
    defer c.gpa.destroy(first);
    const logit = m.at([2 * slab.vocab]f32, slab.logits_off);
    var epoch: u32 = m.desc().epoch;
    const deep: u32 = @intCast(@min(c.s.keys, 65536));
    for ([_]struct { groups: u32, bucket: u32, head: slab.HeadOut }{
        .{ .groups = 2, .bucket = 1024, .head = .candidates },
        .{ .groups = 1, .bucket = 1024, .head = .argmax },
        .{ .groups = 2, .bucket = deep, .head = .full },
        .{ .groups = 1, .bucket = deep, .head = .full },
    }, 0..) |v, n| {
        try c.enter();
        try c.zeroStore();
        epoch = @max(epoch, round_trips) + 1;
        var d: api.Desc = .{ .epoch = epoch, .rows = 2, .groups = v.groups, .start = .{ 0, 1 }, .count = if (v.groups == 2) .{ 1, 1 } else .{ 2, 0 }, .head = @backingInt(v.head), .want = if (v.head == .candidates) 24 else 0, .taps = 1, .engram = if (c.s.engram) slab.engram_layers else 0, .streams = 1, .bucket = v.bucket };
        d.pos[1] = 1;
        d.end = @splat(@intCast(c.pool));
        for (0..2) |i| {
            const off = if (v.groups == 2) i * slab.part_step else i * slab.part_row;
            m.at([slab.hidden]f32, slab.sum_off + off).* = sums[i];
        }
        m.publish(d);
        for (0..v.groups) |g| for (0..slab.layers) |l| m.raise(slab.flagAt(.ret, g, l), epoch);
        for (0..slab.engram_layers) |j| m.raise(slab.flagAt(.engram, 0, j), epoch);
        try card.queueRound(&d);
        try card.finish();
        try card.check();
        try card.logits(2);
        // the first two rounds differ from the last two in the ids an unfilled index holds, which nothing may read
        if (n == 0) first.* = logit.* else if (!std.mem.eql(u8, std.mem.asBytes(first), std.mem.asBytes(logit))) {
            std.log.err("dsv41: card: the start's round {d} (groups {d}, bucket {d}) gives other logits than the first", .{ n, v.groups, v.bucket });
            return error.CardRoundDiffers;
        }
    }
    for (0..2) |i| {
        const row = first[i * slab.vocab ..][0..slab.vocab];
        const top = std.mem.findMax(f32, row);
        if (!std.math.isFinite(row[top])) return error.CardRoundNotFinite;
        std.log.info("dsv41: card: the start's round, row {d}: token {d}, logit {d:.6}", .{ i, top, row[top] });
        const k = &known;
        // the stored round is NVIDIA's (4090 kernels' rounding); HIP/RDNA4 differs near ties, so it is informational there
        if (@hasDecl(cuda, "is_hip")) std.log.info("dsv41: card: stored NVIDIA golden token {d} logit {d:.6} (HIP card: internal round consistency checked only)", .{ k.token[i], k.logit[i] });
        if (!@hasDecl(cuda, "is_hip") and c.s.engram and std.mem.eql(u8, k.keys[0], &keys[0]) and std.mem.eql(u8, k.keys[1], &keys[1])) {
            if (top != k.token[i] or @abs(row[top] - k.logit[i]) > logit_slack) {
                std.log.err("dsv41: card: the stored round has token {d}, logit {d:.6}", .{ k.token[i], k.logit[i] });
                return error.CardRoundDiffers;
            }
        }
    }
}

fn bf16(x: f32) u16 {
    return @intCast(@as(u32, @bitCast(x)) >> 16);
}
