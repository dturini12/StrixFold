//! The card's side of prompt chunks (fill_api.Card), over the decode rounds' card (card.zig's Impl): its context, weights,
//! rings, raw stores, pools and launch thread, with kernels, scratch and two streams more.
//!
//! THE ORDER. Queue.queue hands a whole chunk to the driver, layer by layer and part by part; nothing in it waits for the card.
//! Four streams, each in the order it was queued:
//!   compute  every kernel that computes. The parts go through a layer in order, and that is the only order there is: part p of
//!            layer l reads the ring, the raw rows and the pool as part p - 1 left them, and the partials come in this order too.
//!            So one stream loses nothing: when it waits, no other part could run.
//!   polls    one thread at a time that waits for a flag (fill_link.cu). First by priority: its block is on the card before the
//!            flag comes, however many blocks of a computing kernel are still to be placed.
//!   up       the copy engine brings what a flag announced, each partial by itself, while other parts compute
//!   down     the copy engine takes x out, then the flag
//! Events tie them: poll -> up -> compute -> down. An event is recorded and waited for by the same thread at once, and a wait
//! keeps the record it saw, so one event a stream is enough.
//!
//! WHY A BUFFER IS FREE (fill_slab.zig has the slab's own rules). The partials and x have a place a part for all layers. The copy
//! of own(p, l) into g[p] cannot begin before its flag, which answers xf(p, l), which left after the last kernel that read
//! own(p, l - 1). x of (p, l + 1) is written after own(p, l) came, so after xf(p, l) was out. Engram's rows of layer 14 come behind
//! the partials of layer 10, which answer an x that is later than layer 1's projection. The streams lie at h[p] between layers and
//! at `tmp` inside one. Everything else is the compute stream's own, one part's at a time.
//!
//! A FLAG IS A COPY of a word on the card that the last of the part's polls set to the epoch (pass). A poll that gives up leaves it
//! alone, and so does every later one, so nothing after a failed wait is announced. Between x and its flag the stream stores a word
//! of its own (Stream.writeValue): that call's fence is what orders the two for the readers.
//!
//! The words are the epoch before when a chunk begins, so that the copy of one no poll set never counts as raised, however long
//! ago its part was used.
//!
//! FAILURES. A wait that ends without its flag: the card's fault line (fill_link.h); what is queued runs out on old data and
//! announces nothing. It does not hold back for copies of an earlier x: x of a part announced before the failure may change while an
//! iGPU or the link reads it. No result can come of that. The polls are in order, so layer 20's last x and `back` are announced only
//! when every poll of the chunk was good: rank 1 waits for that x, rank 0 meets the fault line in check, before either
//! takes any state; and a partial made from such an x comes to a card that announces nothing more. A launch that is refused or fails: the host's line in the fill slab, and nothing more is queued; every
//! wait that is queued ends by that line. Either way finish returns, check says what it was, and the card takes no further round.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("api.zig");
const fill_api = @import("fill_api.zig");
const cardz = @import("card.zig");
const coll = @import("../coll.zig");
pub const fg = @import("fill_glue.zig");
const glue = @import("glue.zig");
const sched = @import("sched.zig");
const hot_mod = if (@hasDecl(cuda, "is_hip")) @import("hot.zig") else struct {
    pub const Hot = void;
};
pub const fs = @import("fill_slab.zig");
const slab = @import("slab.zig");
const Chunk = fs.Chunk;
const Fill = fs.Fill;
const Lin = glue.Lin;
const Io = std.Io;

const D = fs.hidden;
const heads = 64;
const eps: f32 = 1e-20;
const hc_eps: f32 = 1e-6;
const most = fs.max_rows;
const part_most = fs.part_rows;
/// Ids a row of an index layer's list, always: -1 where fewer keys are visible.
const ids = glue.index_k;
/// Rows of a scoring launch at most (the scratch may hold fewer for a deep index).
const score_rows = 256;

pub const Kernel = enum {
    fill_mix,
    fill_mix0,
    fill_finish,
    fill_gemm_k10,
    fill_gemm_k12,
    fill_gemm_k16,
    fill_engram_rot,
    fill_compress,
    fill_attn,
    fill_ring,
    fill_wait,

    pub const Mod = enum { fill_mix, fill_gemm, fill_attn, fill_link };

    pub fn module(k: Kernel) Mod {
        return switch (k) {
            .fill_mix, .fill_mix0, .fill_finish => .fill_mix,
            .fill_gemm_k10, .fill_gemm_k12, .fill_gemm_k16, .fill_engram_rot => .fill_gemm,
            .fill_compress, .fill_attn, .fill_ring => .fill_attn,
            .fill_wait => .fill_link,
        };
    }
};
pub const Kernels = std.EnumArray(Kernel, cuda.Function);
pub const Images = std.EnumArray(Kernel.Mod, []const u8);

/// A chunk's values by row, made by the host, in the extent's own positions.
pub const Rows = extern struct {
    pos: [most]i64,
    vis: [most]i64,
    base: [most]i64, // the extent's first pool row
    none: [most]i64, // -1: q_kv_norm stores nothing in the ring
    ids: [most]i64, // 0, 1, 2 ..
    gpos: [most / 2]i64, // a pair's first position
    target: [most / 2]i64, // its pool row in the extent

    pub fn fill(o: *Rows, c: *const Chunk) void {
        const start: i64 = @intCast(c.start);
        for (0..most) |i| {
            const p = start + @as(i64, @intCast(i));
            o.pos[i] = p;
            o.vis[i] = @divFloor(p + 1, 2);
            o.base[i] = @intCast(c.base / 2);
            o.none[i] = -1;
            o.ids[i] = @intCast(i);
        }
        for (0..most / 2) |i| {
            const g = @divExact(start, 2) + @as(i64, @intCast(i));
            o.gpos[i] = 2 * g;
            o.target[i] = g;
        }
    }
};

/// The buffers on the card. A chunk's: a place for each of its rows; the others hold one part's rows.
pub const Buffers = struct {
    // a chunk's
    h: u64, // the streams between layers
    g: [2]u64, // the ranks' partials of the layer before
    xf: u64, // what goes out as x; before layer 0 the embedding rows
    eg: [2]u64, // one Engram layer's hash columns
    yeg: u64, // its projection
    top: u64, // the last index layer's lists
    pre: u64,
    post: u64,
    comb: u64,
    rows: u64, // Rows
    // a part's
    tmp: u64, // the streams inside a layer
    pre_a: u64,
    part: u64,
    xa: u64,
    qa: u64,
    ykv: u64,
    ckv: u64,
    cgate: u64,
    qr: u64,
    xq: u64,
    xiq: u64,
    win: u64,
    lat2: u64,
    lat: u64,
    xl: u64,
    ikp: u64,
    iq: [2]u64, // the index's queries, and roped; later wo_a's output, which only its rotation is read of
    iw: u64,
    /// One after the other in a part's course: xeg (Engram); xh (the attention site's rotated inputs); the scores; q, xo, xu, at.
    work: u64,

    const names = @typeInfo(Buffers).@"struct".field_names;

    pub fn sizes(engram: bool) std.enums.EnumFieldStruct(std.meta.FieldEnum(Buffers), usize, null) {
        const e: usize = @intFromBool(engram);
        const n = part_most;
        return .{
            .h = most * fs.h_row,
            .g = most * fs.own_row,
            .xf = most * fs.x_row,
            .eg = e * most * fs.eg_row,
            .yeg = e * most * yeg_row,
            .top = most * ids * 8,
            .pre = most * 16,
            .post = most * 16,
            .comb = most * 64,
            .rows = @sizeOf(Rows),
            .tmp = n * fs.h_row,
            .pre_a = n * 16,
            .part = glue.hcPartBytes(n),
            .xa = n * fs.x_row,
            .qa = n * 2560,
            .ykv = n * 1024,
            .ckv = n * 2048,
            .cgate = n * 2048,
            .qr = n * 2560,
            .xq = n * 2560,
            .xiq = n * 2560,
            .win = n * 1024,
            .lat2 = n / 2 * 1024,
            .lat = n / 2 * 1024,
            .xl = n / 2 * 1024,
            .ikp = n / 2 * 256,
            .iq = n * 8192,
            .iw = n * 64,
            .work = work_bytes,
        };
    }

    /// Bytes this needs beyond `spare`, and each buffer's place: the first of `spare`'s regions it fits, else base and on.
    pub fn place(b: *Buffers, engram: bool, base: u64, spare: []const Region) usize {
        var free: [8]Region = undefined;
        @memcpy(free[0..spare.len], spare);
        const size = sizes(engram);
        var at: usize = 0;
        inline for (names) |f| {
            const n = std.mem.alignForward(usize, @field(size, f), align_to);
            const to = &@field(b, f);
            for (if (@TypeOf(to.*) == u64) to[0..1] else to) |*x| {
                x.* = for (free[0..spare.len]) |*r| {
                    const from = std.mem.alignForward(u64, r.at, align_to);
                    const end = r.at + r.len;
                    if (from + n > end) continue;
                    r.at = from + n;
                    r.len = end - r.at;
                    break from;
                } else own: {
                    at += n;
                    break :own base + at - n;
                };
            }
        }
        return at;
    }
};
pub const Region = struct { at: u64, len: usize };
const align_to = 4096;
const yeg_row = 5 * D * 2;
// `work` at the end of a part's course
const q_bytes = part_most * heads * 512 * 2;
const xu_bytes = part_most * 16384;
const work_bytes = 2 * q_bytes + xu_bytes + 2 * part_most * fs.own_row;
comptime {
    std.debug.assert(work_bytes >= 4 * part_most * fs.x_row and work_bytes >= part_most * 2 * fs.eg_row);
}

/// Rows of a scoring launch over n keys: what the scratch holds, whole fours.
pub fn scoreRows(n: usize) usize {
    const nt = (n + 63) / 64;
    return @min(score_rows, work_bytes / (nt * 256 + (nt + 3) * 4) / 4 * 4);
}
comptime {
    std.debug.assert(scoreRows(1 << 20) >= 32);
}

/// Engram layer j's rows of part `part` are projected before (layer, before): layer 1's when they are needed, layer 14's a part a
/// layer before that, each in the time the card waits for partials anyway.
const Ahead = struct { part: usize, j: usize };
pub fn ahead(parts: usize, layer: usize, part: usize) ?Ahead {
    if (layer == fs.engram_at[0]) return .{ .part = part, .j = 0 };
    const last = fs.engram_at[1];
    if (part == 0 and layer < last and layer + parts >= last) return .{ .part = layer + parts - last, .j = 1 };
    return null;
}

/// Per-kernel-family GPU event timing of a chunk's compute stream (HIP, TF_DS_CARD_FILL_PROFILE=1; nothing when off).
/// Mark i closes the interval since mark i - 1 and names the family it belongs to: a launch's own time, and before it
/// whatever the stream waited for (wait_up: the partials' copies, which the polls release).
pub const kprof_max = 4096;
pub const KProf = struct {
    pub const Fam = enum {
        wait_up,
        gemm_k10,
        gemm_k12,
        gemm_k16,
        attn,
        compress,
        ring,
        mix,
        qkv_norm,
        kv_store,
        index,
        rot,
        hot,
        other,

        pub fn of(comptime name: []const u8) Fam {
            const eq = std.mem.eql;
            if (eq(u8, name, "fill_gemm_k10")) return .gemm_k10;
            if (eq(u8, name, "fill_gemm_k12")) return .gemm_k12;
            if (eq(u8, name, "fill_gemm_k16")) return .gemm_k16;
            if (eq(u8, name, "fill_attn")) return .attn;
            if (eq(u8, name, "fill_compress")) return .compress;
            if (eq(u8, name, "fill_ring")) return .ring;
            if (eq(u8, name, "fill_mix") or eq(u8, name, "fill_mix0") or eq(u8, name, "fill_finish") or eq(u8, name, "embed_init") or eq(u8, name, "engram_gate")) return .mix;
            if (eq(u8, name, "q_kv_norm")) return .qkv_norm;
            if (eq(u8, name, "kv_store")) return .kv_store;
            if (eq(u8, name, "rot_many") or eq(u8, name, "fill_engram_rot")) return .rot;
            if (std.mem.startsWith(u8, name, "index_") or eq(u8, name, "rope_qd") or eq(u8, name, "iota_vis")) return .index;
            if (eq(u8, name, "swiglu_rot")) return .hot;
            return .other;
        }
    };
    ev: []cuda.Event, // kprof_max + 1, on the compute stream
    fam: []Fam,
    dn: []cuda.Event, // two a (layer, part), on the down stream: after the compute it follows, after its flag
    n: usize = 0,
    dn_n: usize = 0,
    over: bool = false,

    fn mark(kp: *KProf, s: cuda.Stream, f: Fam) void {
        if (kp.n >= kprof_max) {
            kp.over = true;
            return;
        }
        kp.ev[kp.n + 1].record(s) catch return;
        kp.fam[kp.n] = f;
        kp.n += 1;
    }
};

/// HIP, TF_DS_CARD_FILL_SUM (on unless 0): the two ranks' partials of a (part, layer) go to
/// the card as ONE bf16 row a chunk row, not two fp32 ones: a quarter of the bytes on the card's cable, which is what a prompt
/// chunk waits for (CP-10a: 1.68 GB a chunk up against 0.44 GB down, at about 2.4 GB/s).
///
/// The same bits. fill_mix and engram_gate take of the partials only y = bf16(own0 + own1) (mix.cuh's post_y: one fp32 add,
/// then rne_hi). Rank 0's CPU makes exactly that: the IEEE add of the same two floats, the same integer rounding. The card
/// widens the bf16 to fp32 (fill_y16, exact) and runs the mix with one partial, whose pack returns the bf16 it came from.
///
/// Who waits for what. Threads of this rank wait for own0(p, l) and own1(p, l), each sums its share of the part's rows into
/// pinned memory of the card's driver, and the last one raises the pair's flag: a word of own0's flag page past the layers'
/// (slot sum_slot + l), so the slab's layout, the kernels' headers and rank 1 know nothing of it. The card polls that flag
/// alone. fill_slab's rules hold as they were: the sum of (p, l) is read from own0[p] and own1[p] before its flag, hence
/// before the card can raise xf(p, l + 1), which is what lets the iGPU and the link write those places again; and the sum's
/// place of part p is written again only behind own(p, l + 1), after the card's copy of (p, l).
///
/// WIDE (with TF_DS_CARD_FILL_HOT). The card then adds a partial of its own, so the sum stays fp32: own0 + own1 in one row,
/// half the bytes, and the mix takes bf16((own0 + own1) + card's). Without the Summer that mode adds the card's to own0
/// first; the two orders round differently, as the mode itself does against the iGPUs' shared expert.
pub const Summer = struct {
    pub const max_threads = 8;
    pub const sum_slot = 32;
    io: Io,
    m: Fill,
    out: []u8, // bf16 [max_rows][hidden], pinned; wide: fp32
    wide: bool = false,
    c: Chunk = undefined,
    threads: [max_threads]?std.Thread = @splat(null),
    want: usize,
    go: std.atomic.Value(u32) = .init(0), // the threads that run, once all are started
    stop: std.atomic.Value(bool) = .init(false),
    done: [fs.max_parts * fs.layers]std.atomic.Value(u32) = @splat(.init(0)),
    ns: std.atomic.Value(u64) = .init(0),
    /// Thread 0's clock of a chunk's pairs (TF_DS_CARD_FILL_PROFILE): ns from both partials up to the sum's flag, and how
    /// many pairs. (From x to a rank's partial: fill.zig's Watch, on each rank.)
    lat: [2]u64 = @splat(0),
    timed: bool = false,

    pub fn flag(p: usize, l: usize) usize {
        return fs.flagAt(.own0, p, 0) + (sum_slot + l) * fs.flag_step;
    }
    comptime {
        std.debug.assert((sum_slot + fs.layers) * fs.flag_step <= fs.flag_part and sum_slot >= fs.layers);
    }

    fn start(s: *Summer, c: *const Chunk) void {
        s.c = c.*;
        s.stop.store(false, .release);
        s.go.store(0, .release);
        s.ns.store(0, .release);
        s.lat = @splat(0);
        for (&s.done) |*d| d.store(0, .release);
        // (as Fill.setFlags does for the slab's own flags, which these are not among)
        if (c.epoch % (1 << 30) == 0) for (0..fs.max_parts) |p| for (0..fs.layers) |l| s.m.s.raise(flag(p, l), c.epoch -% 1);
        var n: u32 = 0;
        for (0..s.want) |k| {
            s.threads[n] = std.Thread.spawn(.{}, work, .{ s, @as(u32, @intCast(k)) }) catch null;
            if (s.threads[n] == null) break;
            n += 1;
        }
        if (n == 0) return s.m.s.fail(.host, .{ .why = .driver, .at = fs.Region.own0.at() }); // (every wait of the chunk ends by it)
        s.go.store(n, .release);
    }

    fn join(s: *Summer) void {
        s.stop.store(true, .release);
        for (&s.threads) |*t| if (t.*) |th| {
            th.join();
            t.* = null;
        };
    }

    fn work(s: *Summer, k: u32) void {
        var n: u32 = 0;
        while (true) {
            n = s.go.load(.acquire);
            if (n != 0) break;
            if (s.stop.load(.acquire)) return;
            std.atomic.spinLoopHint();
        }
        if (k >= n) return;
        const c = &s.c;
        for (0..fs.layers) |l| for (0..c.parts) |p| {
            const f0 = fs.flagAt(.own0, p, l);
            const f1 = fs.flagAt(.own1, p, l);
            var turns: u32 = 0;
            const clock = s.timed and k == 0;
            while (true) : (turns +%= 1) {
                if (s.m.s.isUp(f0, c.epoch) and s.m.s.isUp(f1, c.epoch)) break;
                if (s.stop.load(.acquire)) return;
                if (turns % 64 == 63 and s.m.s.failed()) return;
                if (turns < 4096) std.atomic.spinLoopHint() else std.Io.sleep(s.io, .fromMicroseconds(20), .awake) catch {};
            }
            const t0 = Io.Timestamp.now(s.io, .awake);
            const r = c.part(p);
            const lo = r.n * k / n;
            const hi = r.n * (k + 1) / n;
            const a = floats(s.m.bytesAt(c, .own0, p, l));
            const b = floats(s.m.bytesAt(c, .own1, p, l));
            if (s.wide) {
                const to = floats(s.out[(r.first + lo) * fs.own_row ..][0 .. (hi - lo) * fs.own_row]);
                for (to, a[lo * D .. hi * D], b[lo * D .. hi * D]) |*y, x0, x1| y.* = x0 + x1;
            } else {
                const to: []u16 = @alignCast(std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(s.out[(r.first + lo) * fs.x_row ..][0 .. (hi - lo) * fs.x_row]))));
                sumRows(to, a[lo * D .. hi * D], b[lo * D .. hi * D]);
            }
            _ = s.ns.fetchAdd(@intCast(t0.durationTo(Io.Timestamp.now(s.io, .awake)).nanoseconds), .monotonic);
            if (s.done[p * fs.layers + l].fetchAdd(1, .acq_rel) + 1 == n) s.m.s.raise(flag(p, l), c.epoch);
            if (clock) {
                s.lat[0] += @intCast(t0.durationTo(Io.Timestamp.now(s.io, .awake)).nanoseconds);
                s.lat[1] += 1;
            }
        };
    }

    /// to[i] = mix.cuh's rne_hi(a[i] + b[i]) >> 16: post_y's sum and pack, in its order.
    pub fn sumRows(to: []u16, a: []const f32, b: []const f32) void {
        const W = 16;
        const F = @Vector(W, f32);
        const U = @Vector(W, u32);
        var i: usize = 0;
        while (i + W <= to.len) : (i += W) {
            const x: F = a[i..][0..W].*;
            const y: F = b[i..][0..W].*;
            const u: U = @bitCast(x + y);
            const v = (u +% @as(U, @splat(0x7fff)) +% ((u >> @splat(16)) & @as(U, @splat(1)))) >> @splat(16);
            to[i..][0..W].* = @as(@Vector(W, u16), @truncate(v));
        }
        while (i < to.len) : (i += 1) {
            const u: u32 = @bitCast(a[i] + b[i]);
            to[i] = @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
        }
    }
};

test "Summer.sumRows is post_y's pack of the sum" {
    var rng: std.Random.DefaultPrng = .init(7);
    const r = rng.random();
    var a: [1000]f32 = undefined;
    var b: [1000]f32 = undefined;
    var got: [1000]u16 = undefined;
    for (&a, &b, 0..) |*x, *y, i| {
        x.* = @bitCast(r.int(u32));
        y.* = if (i % 7 == 0) -x.* else @bitCast(r.int(u32));
        if (i % 5 == 0) {
            x.* = (r.float(f32) - 0.5) * 8;
            y.* = (r.float(f32) - 0.5) * 1e-3;
        }
    }
    a[3] = 1.0;
    b[3] = 0x1p-8; // a tie between two bf16 values: to the even one
    Summer.sumRows(&got, &a, &b);
    for (a, b, got) |x, y, g| {
        const u: u32 = @bitCast(x + y);
        const want: u16 = @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
        try std.testing.expectEqual(want, g);
    }
    try std.testing.expectEqual(@as(u16, 0x3f80), got[3]);
}

pub const Queue = struct {
    k: Kernels,
    /// The decode rounds' kernels, weights, state and stream (its first).
    base: *sched.Sched,
    b: Buffers,
    streams: std.EnumArray(Stream, cuda.Stream),
    marks: std.EnumArray(Stream, cuda.Event),
    mem: Fill,
    slab_at: u64,
    wait_ns: u64,
    state: u64, // fg.State on the card
    /// Pinned: a chunk's Rows on their way to the card, the index's err word on its way back.
    out: *Rows,
    err: *u32,
    engram: bool,
    launches: usize = 0, // of the last chunk
    where: struct { step: []const u8 = "", layer: usize = 0, part: usize = 0 } = .{},
    prof_on: bool = false,
    prof_ev: [130]cuda.Event = undefined,
    prof_n: usize = 0,
    prof_parts: usize = 0,
    kp: ?*KProf = null,
    fill_hot: FillHotMode = .off,
    fill_max_hot: i32 = 6,
    g_card: u64 = 0,
    k_fill_add: ?cuda.Function = null,
    /// The partials come summed (Summer): its pinned rows and the kernel that widens them, else null. sum_wide: fp32 rows,
    /// which need no widening.
    sum: ?[]u8 = null,
    sum_wide: bool = false,
    k_y16: ?cuda.Function = null,

    pub const FillHotMode = enum { off, shared, all };
    pub const Stream = enum { compute, polls, up, down };
    pub const Error = cuda.Error || error{ CardRefused, BadChunk };

    /// What the launches need from the descriptor, checked before the first one.
    pub fn accepts(q: *const Queue, c: *const Chunk, context: usize, pool: usize, slots: usize) bool {
        if (c.rows < 2 or c.rows > most or c.parts < 1 or c.parts > fs.max_parts or c.cut[0] != 0 or c.cut[c.parts] != c.rows) return false;
        for (0..c.parts) |p| {
            if (c.cut[p + 1] <= c.cut[p] or c.cut[p + 1] - c.cut[p] > part_most or c.cut[p] % fs.part_step != 0) return false;
        }
        if (c.part(c.parts - 1).n < 2 or c.slot >= slots or c.start % 2 != 0 or c.base % 2 != 0) return false;
        if (c.start > context or c.rows > context - c.start or c.base > pool or c.start + c.rows > pool - c.base) return false;
        if (c.engram != 0 and (c.engram != fs.engram_layers or !q.engram)) return false;
        // the last part has all the rows that go back
        return c.back_count <= fs.back_rows and c.back_first + c.back_count == c.rows and (c.back_count == 0 or c.back_first >= c.cut[c.parts - 1]);
    }

    pub fn queue(q: *Queue, c: *const Chunk) Error!void {
        q.launches = 0;
        q.where = .{ .step = "the rows' positions" };
        const s = q.stream(.compute);
        q.out.fill(c);
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(q.b.rows, q.out, @sizeOf(Rows), s.handle), "cuMemcpyHtoDAsync");
        {
            const w = q.stream(.polls);
            try w.d.check(w.d.api.cuMemsetD32Async(q.pass(0, 0), c.epoch -% 1, fs.max_parts * (fs.layers + 1), w.handle), "cuMemsetD32Async");
        }
        if (q.prof_on) {
            q.prof_n = 0;
            q.prof_parts = c.parts;
            try q.prof_ev[0].record(q.stream(.compute));
            if (q.kp) |kp| {
                kp.n = 0;
                kp.dn_n = 0;
                kp.over = false;
                try kp.ev[0].record(q.stream(.compute));
            }
        }
        for (0..fs.layers + 1) |l| for (0..c.parts) |p| {
            if (c.engram != 0) if (ahead(c.parts, l, p)) |e| {
                q.where = .{ .layer = fs.engram_at[e.j], .part = e.part };
                try q.project(c, e.part, e.j);
            };
            q.where = .{ .layer = l, .part = p };
            if (l == 0) {
                try q.fetch(c, .emb, p, 0, l, q.pass(p, l), q.b.xf);
            } else {
                if (q.sum != null) {
                    try q.fetchSum(c, p, l - 1, q.pass(p, l));
                } else {
                    // rank 0's is the first of the two, by the link's way
                    try q.fetch(c, .own0, p, l - 1, l - 1, 0, q.b.g[0]);
                    try q.fetch(c, .own1, p, l - 1, l - 1, q.pass(p, l), q.b.g[1]);
                }
            }
            try q.follow(.compute, .up);
            if (l >= 1) if (q.k_y16) |k| if (q.sum != null and !q.sum_wide) {
                // bf16 [n, hidden] at g[1]'s place of the part -> fp32 at g[0]'s
                q.where.step = "fill_y16";
                const n: u32 = @intCast(c.part(p).n * D);
                var args: cuda.Args = .{};
                args.add(q.chunkAt(q.b.g[0], c, p, fs.own_row));
                args.add(q.chunkAt(q.b.g[1], c, p, fs.x_row));
                args.add(n);
                try cuda.launch.launch(k, .{ .grid = .{ .x = @min(@as(u32, 2048), (n / 4 + 255) / 256) }, .block = .{ .x = 256 } }, q.stream(.compute), &args);
                q.launches += 1;
                if (q.kp) |kp| kp.mark(q.stream(.compute), .other);
            };
            if (q.prof_on and q.prof_n * 2 + 2 < q.prof_ev.len) try q.prof_ev[q.prof_n * 2 + 1].record(q.stream(.compute));
            if (q.kp) |kp| kp.mark(q.stream(.compute), .wait_up);
            if (comptime @hasDecl(cuda, "is_hip")) {
                if (l >= 1 and q.fill_hot != .off) try q.addCardMoE(c, p);
            }
            if (l < fs.layers) try q.layer(c, p, l) else try q.site(c, p, l, .attn, q.chunkAt(q.b.h, c, p, fs.h_row), q.b.tmp, .pending, q.chunkAt(q.b.xf, c, p, fs.x_row), &.{});
            if (q.kp) |kp| kp.mark(q.stream(.compute), .other);
            try q.follow(.down, .compute);
            const dn_at: ?usize = if (q.kp) |kp| (if (kp.dn_n * 2 + 1 < kp.dn.len) kp.dn_n else null) else null;
            if (dn_at) |i| try q.kp.?.dn[2 * i].record(q.stream(.down));
            try q.send(.{ .off = fs.spanOf(c, .xf, p, l).off, .len = fs.spanOf(c, .xf, p, l).len }, q.chunkAt(q.b.xf, c, p, fs.x_row));
            try q.raise(.xf, p, l, q.pass(p, l));
            if (dn_at) |i| {
                try q.kp.?.dn[2 * i + 1].record(q.stream(.down));
                q.kp.?.dn_n += 1;
            }
            if (comptime @hasDecl(cuda, "is_hip")) {
                if (l < fs.layers and q.fill_hot != .off) {
                    try q.runCardMoE(c, p, l);
                    if (q.kp) |kp| kp.mark(q.stream(.compute), .hot);
                }
            }
            if (q.prof_on and q.prof_n * 2 + 2 < q.prof_ev.len) {
                try q.prof_ev[q.prof_n * 2 + 2].record(q.stream(.compute));
                q.prof_n += 1;
            }
        };
        if (c.back_count > 0) {
            const p = c.parts - 1;
            const r = c.back_first - c.cut[p];
            q.where = .{ .step = "the rows handed back", .layer = fs.layers, .part = p };
            try q.send(fs.spanOf(c, .back, 0, 0), q.b.tmp + r * fs.h_row);
            // the pre that layer 20's mix read, not the one it made: HIP runs that mix again on these rows (prompt.replayCut)
            try q.send(fs.backPre(c), q.chunkAt(q.b.pre, c, p, fs.pre_row) + r * fs.pre_row);
            try q.raise(.back, 0, 0, q.pass(p, fs.layers));
        }
        q.where = .{ .step = "the index's error word", .layer = fs.layers };
        try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(q.err, q.state + @offsetOf(fg.State, "err"), 4, s.handle), "cuMemcpyDtoHAsync");
        // Flush all four streams (notably .down after the final xf/back raises) before returning so ROCm/CLR does not
        // hold the trailing DtoH flag copies in a deferred batch while fill.zig waits on link.finish() before card.finish().
        if (@hasDecl(cuda, "is_hip")) {
            try q.marks.get(.down).record(q.stream(.down));
            for (&q.streams.values) |st| _ = st.done() catch {};
        }
    }

    fn stream(q: *const Queue, x: Stream) cuda.Stream {
        return q.streams.get(x);
    }

    /// What `s` does from here on comes after all that `after` has so far.
    fn follow(q: *Queue, s: Stream, after: Stream) Error!void {
        const e = q.marks.get(after);
        try e.record(q.stream(after));
        try q.stream(s).wait(e);
    }

    fn chunkAt(_: *const Queue, buf: u64, c: *const Chunk, p: usize, row: usize) u64 {
        return buf + c.cut[p] * row;
    }

    fn pass(q: *const Queue, p: usize, l: usize) u64 {
        return q.state + @offsetOf(fg.State, "pass") + (p * (fs.layers + 1) + l) * 4;
    }

    /// Part p's rows of a region into the chunk's place `to`, once their flag is up. layer: the model's, for a fault.
    fn fetch(q: *Queue, c: *const Chunk, r: fs.Region, p: usize, index: usize, l: usize, passed: u64, to: u64) Error!void {
        const a: fg.WaitArgs = .{
            .slab = q.slab_at,
            .state = q.state,
            .pass = passed,
            .wait_ns = q.wait_ns,
            .flag = @intCast(fs.flagAt(r, p, index)),
            .epoch = c.epoch,
            .fault = @bitCast(slab.Fault{ .why = .timeout, .at = r.at(), .group = @intCast(p), .layer = @intCast(l) }),
        };
        if (!fg.waitOk(&a)) return q.refuse(.fill_wait);
        try q.goOn(.polls, Kernel.fill_wait, .{ .x = 1, .y = 1, .z = 1, .threads = 1 }, .{a});
        try q.follow(.up, .polls);
        const from = q.mem.bytesAt(c, r, p, index);
        const s = q.stream(.up);
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(to + from.len / c.part(p).n * c.cut[p], from.ptr, from.len, s.handle), "cuMemcpyHtoDAsync");
    }

    /// The summed partials of (p, index) into g[1]'s place of the part as bf16, once the Summer's flag is up.
    fn fetchSum(q: *Queue, c: *const Chunk, p: usize, index: usize, passed: u64) Error!void {
        const a: fg.WaitArgs = .{
            .slab = q.slab_at,
            .state = q.state,
            .pass = passed,
            .wait_ns = q.wait_ns,
            .flag = @intCast(Summer.flag(p, index)),
            .epoch = c.epoch,
            .fault = @bitCast(slab.Fault{ .why = .timeout, .at = fs.Region.own0.at(), .group = @intCast(p), .layer = @intCast(index) }),
        };
        if (!fg.waitOk(&a)) return q.refuse(.fill_wait);
        try q.goOn(.polls, Kernel.fill_wait, .{ .x = 1, .y = 1, .z = 1, .threads = 1 }, .{a});
        try q.follow(.up, .polls);
        const r = c.part(p);
        const row: usize = if (q.sum_wide) fs.own_row else fs.x_row;
        const from = q.sum.?[r.first * row ..][0 .. r.n * row];
        const s = q.stream(.up);
        // bf16 to g[1]'s place, which fill_y16 widens into g[0]'s; wide: fp32 straight to g[0]'s
        const to = if (q.sum_wide) q.chunkAt(q.b.g[0], c, p, fs.own_row) else q.chunkAt(q.b.g[1], c, p, fs.x_row);
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(to, from.ptr, from.len, s.handle), "cuMemcpyHtoDAsync");
    }

    fn send(q: *Queue, to: slab.Span, from: u64) Error!void {
        const s = q.stream(.down);
        const bytes = q.mem.s.span(to);
        try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(bytes.ptr, from, bytes.len, s.handle), "cuMemcpyDtoHAsync");
    }

    /// The flag after what `down` sent: a copy of the part's word.
    fn raise(q: *Queue, r: fs.Region, p: usize, index: usize, passed: u64) Error!void {
        try q.stream(.down).writeValue(q.state + @offsetOf(fg.State, "barrier"), 0);
        try q.send(.{ .off = fs.flagAt(r, p, index), .len = 4 }, passed);
    }

    fn refuse(q: *Queue, k: anytype) error{CardRefused} {
        q.where.step = @tagName(k);
        return error.CardRefused;
    }

    fn goOn(q: *Queue, s: Stream, comptime k: anytype, g: glue.Grid, values: anytype) Error!void {
        const f = if (comptime @TypeOf(k) == Kernel) q.k.get(k) else q.base.k.get(k);
        q.where.step = @tagName(k);
        var args: cuda.Args = .{};
        inline for (values) |v| args.add(v);
        try cuda.launch.launch(f, .{ .grid = .{ .x = g.x, .y = g.y, .z = g.z }, .block = .{ .x = g.threads } }, q.stream(s), &args);
        q.launches += 1;
        if (q.kp) |kp| if (s == .compute) kp.mark(q.stream(.compute), comptime KProf.Fam.of(@tagName(k)));
    }

    fn go(q: *Queue, comptime k: anytype, g: glue.Grid, values: anytype) Error!void {
        return q.goOn(.compute, k, g, values);
    }

    const Item = struct { w: Lin, whole_k: i32 = 0, xh: u64, ldx: i64, y: u64, ldy: i64, dt: glue.Dt, rope: bool = false, next: ?struct { suh: u64, xh: u64, ld: i64, off: i32 } = null };

    /// Linears of one input step, a launch for each bit width. t: the layer's tables; pos: the rows' positions (rope).
    fn linears(q: *Queue, rows: i32, items: []const Item, t: [2]u64, pos: u64) Error!void {
        inline for (.{ .{ 10, Kernel.fill_gemm_k10 }, .{ 12, Kernel.fill_gemm_k12 }, .{ 16, Kernel.fill_gemm_k16 } }) |v| {
            var a: glue.GArgs = .{};
            var grid: i32 = 0;
            for (items) |*i| if (i.w.K2 == v[0]) {
                if (a.n == glue.gmax) return q.refuse(v[1]);
                const l = fg.gemmAdd(&a, &grid, rows, i.w, if (i.whole_k > 0) i.whole_k else i.w.K, i.xh, i.ldx, i.y, i.ldy, i.dt);
                if (i.rope) {
                    l.rcos = t[0];
                    l.rsin = t[1];
                    l.rpos = pos;
                    l.rhd = 512;
                    l.rrd = 64;
                }
                if (i.next) |n| {
                    l.rsuh = n.suh;
                    l.rxh = n.xh;
                    l.ldr = n.ld;
                    l.roff = n.off;
                }
            };
            if (a.n > 0) {
                if (grid <= 0) return q.refuse(v[1]);
                try q.go(v[1], .{ .x = @intCast(grid), .y = 1, .z = 1, .threads = fg.block }, .{a});
            }
        }
        for (items) |*i| if (i.w.K2 != 10 and i.w.K2 != 12 and i.w.K2 != 16) return q.refuse(Kernel.fill_gemm_k10);
    }

    /// Engram layer j's projection of part p, once both ranks' columns are there.
    fn project(q: *Queue, c: *const Chunk, p: usize, j: usize) Error!void {
        const l = fs.engram_at[j];
        const w = &q.base.w.layers[l].eng;
        const n: i32 = @intCast(c.part(p).n);
        try q.fetch(c, .eg0, p, j, l, 0, q.b.eg[0]);
        try q.fetch(c, .eg1, p, j, l, 0, q.b.eg[1]);
        try q.follow(.compute, .up);
        if (q.kp) |kp| kp.mark(q.stream(.compute), .wait_up);
        const a: fg.EngramRotArgs = .{ .x = .{ q.chunkAt(q.b.eg[0], c, p, fs.eg_row), q.chunkAt(q.b.eg[1], c, p, fs.eg_row) }, .suh = w.suh, .xh = q.b.work, .rows = n };
        if (w.K != 2 * fs.eg_k or w.N != 5 * D or !fg.engramRotOk(&a)) return q.refuse(Kernel.fill_engram_rot);
        try q.go(Kernel.fill_engram_rot, fg.engramRotGrid(n), .{a});
        try q.linears(n, &.{.{ .w = w.*, .xh = q.b.work, .ldx = w.K, .y = q.chunkAt(q.b.yeg, c, p, yeg_row), .ldy = w.N, .dt = .bf16 }}, .{ 0, 0 }, 0);
    }

    const Post = union(enum) { none, pending, at: [2]u64 };

    /// A mixing site: the pending partials into the streams (x -> xo), the site's mixes, x normed at `out`, and its rotations for
    /// `next` in the work buffer. Without partials the streams stay at x.
    fn site(q: *Queue, c: *const Chunk, p: usize, l: usize, comptime which: enum { attn, ffn }, x: u64, xo: u64, post: Post, out: u64, next: []const *const Lin) Error!void {
        const w = &q.base.w.layers[l];
        const b = &q.b;
        const n: i32 = @intCast(c.part(p).n);
        const pre = q.chunkAt(b.pre, c, p, 16);
        const from, const to = if (which == .attn) .{ pre, b.pre_a } else .{ b.pre_a, pre };
        var m: fg.MixArgs = .{ .x = x, .xo = xo, .post = q.chunkAt(b.post, c, p, 16), .comb = q.chunkAt(b.comb, c, p, 64), .pre_in = from, .@"fn" = if (which == .attn) w.fn_a else w.fn_f, .part = b.part, .out = out, .rows = n, .np = 2 };
        switch (post) {
            .none => m.np = 0,
            .pending => {
                for (&m.g, b.g) |*g, y| g.* = q.chunkAt(y, c, p, fs.own_row);
                if (q.sum != null) m.np = 1; // (g[0] holds their sum's bf16, widened)
            },
            .at => |g| m.g = g,
        }
        if (!fg.mixOk(&m)) return q.refuse(Kernel.fill_mix);
        if (m.np == 0) try q.go(Kernel.fill_mix0, fg.mix0Grid(n), .{m}) else try q.go(Kernel.fill_mix, fg.mixGrid(n), .{m});
        var f: fg.FinishArgs = .{ .part = b.part, .scale = if (which == .attn) w.sc_a else w.sc_f, .base = if (which == .attn) w.ba_a else w.ba_f, .nw = if (which == .attn) w.an else w.fnw, .out = out, .pre_out = to, .post = m.post, .comb = m.comb, .eps = eps, .hc_eps = hc_eps, .rows = n, .iters = 20 };
        for (next, 0..) |r, i| {
            f.rot_s[i] = r.suh;
            f.rot_o[i] = b.work + i * c.part(p).n * fs.x_row;
        }
        if (!fg.finishOk(&f)) return q.refuse(Kernel.fill_finish);
        try q.go(Kernel.fill_finish, fg.finishGrid(n), .{f});
    }

    fn rowsAt(q: *const Queue, comptime field: []const u8, first: usize) u64 {
        return q.b.rows + @offsetOf(Rows, field) + first * 8;
    }

    fn layer(q: *Queue, c: *const Chunk, p: usize, l: usize) Error!void {
        const s = q.base;
        const w = &s.w.layers[l];
        const b = &q.b;
        const first = c.part(p).first;
        const rows = c.part(p).n;
        const n: i32 = @intCast(rows);
        const start = c.start + first;
        const pool = sched.poolOf(l);
        const source = pool != null and slab.pool_layers[pool.?] == l;
        const tables: [2]u64 = .{ s.st.cos[@intFromBool(pool != null)], s.st.sin[@intFromBool(pool != null)] };
        const pos = q.rowsAt("pos", first);
        const h = q.chunkAt(b.h, c, p, fs.h_row);
        const pre = q.chunkAt(b.pre, c, p, 16);

        // the attention site; its streams end at tmp
        const into: [4]*const Lin = .{ &w.wqa, &w.wkv, &w.cwkv, &w.cgate };
        const next = into[0..if (source) 4 else 2];
        if (l == 0) {
            const e: glue.EmbedArgs = .{ .emb = q.chunkAt(b.xf, c, p, fs.x_row), .ids = q.rowsAt("ids", 0), .h = b.tmp, .pre = pre, .rows = n };
            try q.go(sched.Kernel.embed_init, .{ .x = @intCast(5 * n), .y = 1, .z = 1, .threads = glue.mix_block }, .{e});
            try q.site(c, p, l, .attn, b.tmp, 0, .none, b.xa, next);
        } else if (c.engram != 0 and w.eng.T != 0) {
            const e: glue.EngramArgs = .{ .h = h, .out = b.tmp, .kv = q.chunkAt(b.yeg, c, p, yeg_row), .qk = w.qk, .g = .{ q.chunkAt(b.g[0], c, p, fs.own_row), q.chunkAt(b.g[1], c, p, fs.own_row), 0, 0 }, .post = q.chunkAt(b.post, c, p, 16), .comb = q.chunkAt(b.comb, c, p, 64), .eps = eps, .rows = n, .np = if (q.sum != null) 1 else 2 };
            if (e.qk % 16 != 0) return q.refuse(sched.Kernel.engram_gate);
            try q.go(sched.Kernel.engram_gate, .{ .x = @intCast(n), .y = 1, .z = 1, .threads = glue.mix_block }, .{e});
            try q.site(c, p, l, .attn, b.tmp, 0, .none, b.xa, next);
        } else try q.site(c, p, l, .attn, h, b.tmp, .pending, b.xa, next);

        const in: [4]Item = .{
            .{ .w = w.wqa, .xh = b.work, .ldx = D, .y = b.qa, .ldy = 1280, .dt = .bf16 },
            .{ .w = w.wkv, .xh = b.work + rows * fs.x_row, .ldx = D, .y = b.ykv, .ldy = 512, .dt = .bf16 },
            .{ .w = w.cwkv, .xh = b.work + 2 * rows * fs.x_row, .ldx = D, .y = b.ckv, .ldy = 512, .dt = .f32 },
            .{ .w = w.cgate, .xh = b.work + 3 * rows * fs.x_row, .ldx = D, .y = b.cgate, .ldy = 512, .dt = .f32 },
        };
        try q.linears(n, in[0..next.len], tables, pos);
        {
            var a: glue.QKvNormArgs = .{ .x = b.qa, .w = w.qn, .out = b.qr, .s0 = w.wqb.suh, .h0 = b.xq, .y = b.ykv, .wk = w.kvn, .cos = tables[0], .sin = tables[1], .pos = pos, .kout = b.win, .ring = s.st.ring[l], .slots = q.rowsAt("none", 0), .xs = 1280, .rows = n, .eps = eps };
            if (source) {
                a.s1 = w.iwqb.suh;
                a.h1 = b.xiq;
            }
            if (!glue.qKvNormOk(&a)) return q.refuse(sched.Kernel.q_kv_norm);
            try q.go(sched.Kernel.q_kv_norm, glue.qKvNormGrid(n), .{a});
        }
        if (source) {
            try q.keys(c, p, l, pool.?);
            try q.choose(c, p, l, pool.?, tables);
        }
        const wq = b.work;
        const xo = wq + q_bytes;
        const xu = xo + q_bytes;
        const at = xu + xu_bytes;
        try q.linears(n, &.{.{ .w = w.wqb, .xh = b.xq, .ldx = 1280, .y = wq, .ldy = heads * 512, .dt = .bf16, .rope = true }}, tables, pos);
        const ring = s.st.ring[l] + c.slot * slab.ring_bytes;
        {
            var a: fg.AttnArgs = .{ .q = wq, .win = b.win, .ring = ring, .sink = w.sink, .cos = tables[0], .sin = tables[1], .suh = w.woa_suh, .xh = xo, .start = @intCast(start), .rows = n, .heads = heads, .ring_size = slab.ring_rows, .scale = 0.04419417382415922 };
            if (pool) |k| {
                a.codes = s.st.planes[k][0] + c.base / 2 * slab.plane_row[0];
                a.scales = s.st.planes[k][1] + c.base / 2 * slab.plane_row[1];
                a.idx = q.chunkAt(b.top, c, p, ids * 8);
                a.n_idx = ids;
            }
            if (!fg.attnOk(&a)) return q.refuse(Kernel.fill_attn);
            try q.go(Kernel.fill_attn, fg.attnGrid(n, heads), .{a});
            const r: fg.RingArgs = .{ .win = b.win, .ring = ring, .start = @intCast(start), .rows = n, .ring_size = slab.ring_rows };
            if (!fg.ringOk(&r)) return q.refuse(Kernel.fill_ring);
            try q.go(Kernel.fill_ring, fg.ringGrid(n), .{r});
        }
        {
            var a: [8]Item = undefined;
            for (&a, &w.woa, 0..) |*i, v, g| i.* = .{ .w = v, .xh = xo + g * rows * 8192, .ldx = 4096, .y = b.iq[g / 4] + g % 4 * 2048, .ldy = 4096, .dt = .bf16, .next = .{ .suh = w.wob.suh, .xh = xu, .ld = 8192, .off = @intCast(1024 * g) } };
            try q.linears(n, &a, tables, pos);
            var o: [2]Item = undefined;
            for (&o, 0..) |*i, r| {
                var half = w.wob;
                half.K = @divExact(half.K, 2);
                half.T += r * 256 * 128 * @as(u64, @intCast(half.K2)); // half the 512 tiles of K
                i.* = .{ .w = half, .whole_k = w.wob.K, .xh = xu + r * 8192, .ldx = 8192, .y = at + r * rows * fs.own_row, .ldy = D, .dt = .f32 };
            }
            try q.linears(n, &o, tables, pos);
        }
        const ffn_next: [2]*const Lin = .{ &w.w1, &w.w3 };
        const ffn_rot: []const *const Lin = if (@hasDecl(cuda, "is_hip") and q.fill_hot != .off) ffn_next[0..] else &.{};
        try q.site(c, p, l, .ffn, b.tmp, h, .{ .at = .{ at, at + rows * fs.own_row } }, q.chunkAt(b.xf, c, p, fs.x_row), ffn_rot);
    }

    fn addCardMoE(q: *Queue, c: *const Chunk, p: usize) Error!void {
        if (comptime !@hasDecl(cuda, "is_hip")) return;
        const rows = c.part(p).n;
        const k_add = q.k_fill_add orelse return;
        q.where.step = "fill_add_f32";
        try hot_mod.Hot.fillAddFn(k_add, q.stream(.compute), q.chunkAt(q.b.g[0], c, p, fs.own_row), q.chunkAt(q.g_card, c, p, fs.own_row), @intCast(rows * D));
        if (q.kp) |kp| kp.mark(q.stream(.compute), .hot);
    }

    fn runCardMoE(q: *Queue, c: *const Chunk, p: usize, l: usize) Error!void {
        if (comptime !@hasDecl(cuda, "is_hip")) return;
        const s = q.base;
        const w = &s.w.layers[l];
        const b = &q.b;
        const rows = c.part(p).n;
        const n: i32 = @intCast(rows);
        const g_out = q.chunkAt(q.g_card, c, p, fs.own_row);

        // Shared expert on card (rotated inputs already written to b.work by q.site(.ffn))
        const g_sh = b.work + (24 << 20);
        const u_sh = b.work + (36 << 20);
        const xd_sh = b.work + (48 << 20);
        try q.linears(n, &.{
            .{ .w = w.w1, .xh = b.work, .ldx = D, .y = g_sh, .ldy = 2304, .dt = .f32 },
            .{ .w = w.w3, .xh = b.work + rows * fs.x_row, .ldx = D, .y = u_sh, .ldy = 2304, .dt = .f32 },
        }, .{ 0, 0 }, 0);
        const sw: glue.SwigluArgs = .{ .g = g_sh, .u = u_sh, .suh = w.w2.suh, .h = xd_sh, .ld = 2304, .ldh = 2304, .width = 2304, .rows = n, .limit = 10 };
        if (!glue.swigluOk(&sw)) return q.refuse(sched.Kernel.swiglu_rot);
        try q.go(sched.Kernel.swiglu_rot, .{ .x = glue.swigluGrid(n, 2304), .y = 1, .z = 1, .threads = glue.swiglu_block }, .{sw});
        try q.linears(n, &.{.{ .w = w.w2, .xh = xd_sh, .ldx = 2304, .y = g_out, .ldy = D, .dt = .f32 }}, .{ 0, 0 }, 0);

        // Hot routed experts on card (accumulating into g_out)
        if (q.fill_hot == .all) {
            if (s.hot) |ht| {
                q.where.step = "fill_hot_layer";
                try ht.fillHotLayer(q.stream(.compute), s.k.get(.route_parts), l, n, q.chunkAt(b.xf, c, p, fs.x_row), w.gate, w.bias, b.work, g_out, q.fill_max_hot);
            }
        }
    }

    /// A kv source layer's rows into its stores: the raw rows, the closed pairs' compressed rows and their index keys.
    fn keys(q: *Queue, c: *const Chunk, p: usize, l: usize, pool: usize) Error!void {
        const s = q.base;
        const w = &s.w.layers[l];
        const b = &q.b;
        const first = c.part(p).first;
        const rows = c.part(p).n;
        const start = c.start + first;
        const raw: [2]u64 = .{ s.st.raws[2 * pool] + c.slot * slab.raw_bytes, s.st.raws[2 * pool + 1] + c.slot * slab.raw_bytes };
        const even: i32 = @intCast(rows / 2 * 2);
        const a: fg.CompressArgs = .{ .kv = b.ckv, .gate = b.cgate, .lat = b.lat2, .raw_kv = raw[0], .raw_gate = raw[1], .start = @intCast(start), .rows = even, .raw_rows = slab.raw_rows };
        if (!fg.compressOk(&a)) return q.refuse(Kernel.fill_compress);
        try q.go(Kernel.fill_compress, fg.compressGrid(even), .{a});
        if (rows % 2 != 0) { // the chunk's odd last row: a pair still open, in the raw stores alone
            const row = slab.raw_bytes / slab.raw_rows;
            const g = q.stream(.compute);
            for (raw, [_]u64{ b.ckv, b.cgate }) |to, from|
                try g.d.check(g.d.api.cuMemcpyDtoDAsync_v2(to + (start + rows - 1) % slab.raw_rows * row, from + (rows - 1) * row, row, g.handle), "cuMemcpyDtoDAsync");
        }
        const f = @divExact(even, 2);
        try q.store(c, first, f, pool, 0, .{ .kv = b.lat2, .w = w.cn, .lat = b.lat, .d = 512 });
        var r: glue.RArgs = .{};
        var warps: i32 = 0;
        fg.rotAdd(&r, &warps, f, 512, b.lat, 512, .bf16, w.iwk.suh, b.xl);
        if (warps <= 0) return q.refuse(sched.Kernel.rot_many);
        try q.go(sched.Kernel.rot_many, .{ .x = @intCast(@divTrunc(warps + 3, 4)), .y = 1, .z = 1, .threads = glue.dense_block }, .{r});
        try q.linears(f, &.{.{ .w = w.iwk, .xh = b.xl, .ldx = 512, .y = b.ikp, .ldy = 128, .dt = .bf16 }}, .{ 0, 0 }, 0);
        try q.store(c, first, f, pool, 2, .{ .kv = b.ikp, .w = w.ikn, .lat = 0, .d = 128 });
    }

    fn store(q: *Queue, c: *const Chunk, first: usize, f: i32, pool: usize, plane: usize, x: struct { kv: u64, w: u64, lat: u64, d: i32 }) Error!void {
        const st = &q.base.st;
        try q.go(sched.Kernel.kv_store, glue.kvStoreGrid(f, x.d), .{glue.KvStoreArgs{
            .kv = x.kv,
            .w = x.w,
            .lat = x.lat,
            .cos = st.cos[1],
            .sin = st.sin[1],
            .gpos = q.rowsAt("gpos", first / 2),
            .codes = st.planes[pool][plane] + c.base / 2 * slab.plane_row[plane],
            .scales = st.planes[pool][plane + 1] + c.base / 2 * slab.plane_row[plane + 1],
            .target = q.rowsAt("target", first / 2),
            .rows = f,
            .d = x.d,
            .eps = eps,
        }});
    }

    /// An index layer's lists for the part's rows, over the keys up to its end.
    fn choose(q: *Queue, c: *const Chunk, p: usize, l: usize, pool: usize, tables: [2]u64) Error!void {
        const s = q.base;
        const w = &s.w.layers[l];
        const b = &q.b;
        const first = c.part(p).first;
        const rows = c.part(p).n;
        const n: usize = @intCast((c.start + first + rows) / 2);
        const top = q.chunkAt(b.top, c, p, ids * 8);
        if (n <= ids) // every visible key
            return q.go(sched.Kernel.iota_vis, .{ .x = ids / 256, .y = @intCast(rows), .z = 1, .threads = 256 }, .{ q.rowsAt("vis", first), top, @as(i32, ids) });
        try q.linears(@intCast(rows), &.{.{ .w = w.iwqb, .xh = b.xiq, .ldx = 1280, .y = b.iq[0], .ldy = 4096, .dt = .bf16 }}, .{ 0, 0 }, 0);
        try q.go(sched.Kernel.rope_qd, glue.ropeQdGrid(@intCast(rows)), .{glue.RopeQdArgs{ .x = b.iq[0], .out = b.iq[1], .cos = tables[0], .sin = tables[1], .pos = q.rowsAt("pos", first), .rows = @intCast(rows) }});
        try q.go(sched.Kernel.index_wts, .{ .x = @intCast(rows), .y = 4, .z = 1, .threads = 256 }, .{ b.xa, @as(i64, D), w.wproj, b.iw, @as(f32, 0.015625) });
        const step = scoreRows(n);
        const tmax = std.mem.alignForward(u64, b.work + step * ((n + 63) / 64) * 256, 16);
        var at: usize = 0;
        while (at < rows) : (at += step) {
            const m = @min(step, rows - at);
            const a: glue.IndexArgs = .{ .q = b.iq[1] + at * 8192, .k = s.st.planes[pool][2], .ks = s.st.planes[pool][3], .w = b.iw + at * 64, .vis = q.rowsAt("vis", first + at), .base = q.rowsAt("base", 0), .out = b.work, .tmax = tmax, .err = q.state + @offsetOf(fg.State, "err"), .rows = @intCast(m), .n = @intCast(n), .rb = 4 };
            if (!glue.indexOk(&a)) return q.refuse(sched.Kernel.index_score_t2);
            try q.go(sched.Kernel.index_score_t2, .{ .x = @min(2 * s.sms, @as(u32, @intCast((n + 255) / 256))), .y = @intCast((m + 3) / 4), .z = 1, .threads = 128 }, .{a});
            const t: glue.IndexSelectArgs = .{ .score = a.out, .tmax = tmax, .vis = a.vis, .out = top + at * ids * 8, .rows = a.rows, .n = a.n, .k = ids };
            if (!glue.indexSelectOk(&t)) return q.refuse(sched.Kernel.index_select);
            try q.go(sched.Kernel.index_select, .{ .x = @intCast(m), .y = 1, .z = 1, .threads = 1024 }, .{t});
        }
    }
};

// ---- the card as fill_api has it ----

/// What a test changes.
pub const Setup = struct { images: *const Images, selftest: bool = true };

/// Card memory for the modules' code and the driver's own, beyond the buffers.
const code_bytes = 64 << 20;
const mib = 1 << 20;

pub const Impl = struct {
    gpa: std.mem.Allocator,
    io: Io,
    c: *cardz.Impl,
    mem: Fill,
    reg: cuda.Registered,
    modules: std.EnumArray(Kernel.Mod, cuda.Module),
    buffers: cuda.DeviceBuffer,
    g_card_buf: ?cuda.DeviceBuffer = null,
    own_hot_mod: ?cuda.Module = null,
    summer: ?*Summer = null,
    queue_ns: u64 = 0, // the launch thread's time in Queue.queue of the last chunk (profile)
    sum_pinned: ?cuda.HostBuffer = null,
    status: cuda.DeviceBuffer,
    pinned: cuda.HostBuffer,
    q: Queue,
    last: Chunk = undefined, // the last chunk queued
    ran: bool = false,

    fn of(ptr: *anyopaque) *Impl {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn card(f: *Impl) fill_api.Card {
        return .{ .ptr = f, .vtable = &.{ .begin = begin, .finish = finish, .check = check, .image = image, .pool = poolRows, .close = close } };
    }

    fn giveUp(f: *Impl, why: slab.Why) void {
        const w = f.q.where;
        f.mem.s.fail(.host, .{ .why = why, .group = @intCast(w.part), .layer = @intCast(w.layer) });
    }

    fn begin(ptr: *anyopaque, x: *const Chunk) anyerror!void {
        const f = of(ptr);
        f.c.queued();
        if (f.c.broken) return error.CollectiveFailed;
        if (!f.q.accepts(x, f.c.context, f.c.pool, f.c.streams)) {
            std.log.err("dsv41: card chunk {d}: {d} rows in {d} parts from position {d}, slot {d}: not a chunk the card takes", .{ x.epoch, x.rows, x.parts, x.start, x.slot });
            f.q.where = .{};
            f.giveUp(.data);
            return error.BadChunk;
        }
        f.ran = true;
        f.last = x.*;
        if (f.summer) |s| s.start(&f.last);
        f.c.start(.{ .ptr = f, .run = launchAll });
    }

    /// The card's launch thread, its context current.
    fn launchAll(ptr: *anyopaque) anyerror!void {
        const f = of(ptr);
        const t0 = if (f.q.prof_on) Io.Timestamp.now(f.io, .awake) else undefined;
        defer if (f.q.prof_on) {
            f.queue_ns = @intCast(t0.durationTo(Io.Timestamp.now(f.io, .awake)).nanoseconds);
        };
        f.q.queue(&f.last) catch |err| {
            const w = f.q.where;
            std.log.err("dsv41: card chunk {d}: {s} of layer {d}, part {d}: {s} ({t})", .{ f.last.epoch, w.step, w.layer, w.part, if (err == error.CardRefused) "its arguments are outside the kernel's limits, not launched" else "the driver refused it", err });
            f.giveUp(.driver);
            return err;
        };
    }

    fn finish(ptr: *anyopaque) anyerror!void {
        const f = of(ptr);
        f.c.queued();
        defer if (f.summer) |s| s.join(); // (the streams are through, or a fault ends its waits)
        // an error here is check's to report: the caller still has the link to finish
        f.c.enter() catch return f.dead();
        defer f.c.leave();
        for (&f.q.streams.values) |s| s.synchronize() catch f.dead();
        if (@hasDecl(cuda, "is_hip")) {
            if (f.q.prof_on and f.q.prof_n > 0 and !f.c.broken) {
                var wait_ms: f64 = 0;
                var comp_ms: f64 = 0;
                var idx_ms: f64 = 0;
                const parts = f.q.prof_parts;
                for (0..f.q.prof_n) |i| {
                    const w = cuda.Event.elapsedMs(f.q.prof_ev[2 * i], f.q.prof_ev[2 * i + 1]) catch 0;
                    const c = cuda.Event.elapsedMs(f.q.prof_ev[2 * i + 1], f.q.prof_ev[2 * i + 2]) catch 0;
                    wait_ms += w;
                    comp_ms += c;
                    const lay = i / parts;
                    if (lay == 2 or lay == 8 or lay == 14) idx_ms += c;
                }
                const tot = cuda.Event.elapsedMs(f.q.prof_ev[0], f.q.prof_ev[2 * f.q.prof_n]) catch 0;
                std.log.info("dsv41: card_fill_profile: rows={d} parts={d} start={d} back={d}: compute={d:.1}ms (idx2_8_14={d:.1}ms) wait_up={d:.1}ms total_gpu={d:.1}ms", .{
                    f.last.rows, parts, f.last.start, f.last.back_count, comp_ms, idx_ms, wait_ms, tot,
                });
                f.q.prof_n = 0;
                if (f.q.kp) |kp| {
                    const Fam = KProf.Fam;
                    var ms: std.EnumArray(Fam, f64) = .initFill(0);
                    var calls: std.EnumArray(Fam, u32) = .initFill(0);
                    for (0..kp.n) |i| {
                        const e = cuda.Event.elapsedMs(kp.ev[i], kp.ev[i + 1]) catch 0;
                        ms.getPtr(kp.fam[i]).* += e;
                        calls.getPtr(kp.fam[i]).* += 1;
                    }
                    var down: f64 = 0;
                    for (0..kp.dn_n) |i| down += cuda.Event.elapsedMs(kp.dn[2 * i], kp.dn[2 * i + 1]) catch 0;
                    var buf: [1024]u8 = undefined;
                    var w: std.Io.Writer = .fixed(&buf);
                    for (std.enums.values(Fam)) |fam| w.print(" {t}={d:.1}ms/{d}", .{ fam, ms.get(fam), calls.get(fam) }) catch {};
                    var lat: f64 = 0;
                    if (f.summer) |sm| if (sm.lat[1] > 0) {
                        lat = @as(f64, @floatFromInt(sm.lat[0])) / 1e6 / @as(f64, @floatFromInt(sm.lat[1]));
                    };
                    std.log.info("dsv41: card_fill_kprof: rows={d} parts={d} start={d} back={d}:{s} | down={d:.1}ms/{d} sum_cpu={d:.1}ms, {d:.2} ms a pair; queue() {d:.1}ms for {d} launches{s}", .{
                        f.last.rows, parts, f.last.start, f.last.back_count, w.buffered(), down, kp.dn_n,
                        if (f.summer) |sm| @as(f64, @floatFromInt(sm.ns.load(.monotonic))) / 1e6 else 0,
                        lat,
                        @as(f64, @floatFromInt(f.queue_ns)) / 1e6, f.q.launches,
                        if (kp.over) " (marks ran out: later launches uncounted)" else "",
                    });
                }
            }
        }
    }

    fn dead(f: *Impl) void {
        if (!f.c.broken) f.q.where = .{};
        f.c.broken = true;
        f.giveUp(.driver);
    }

    fn check(ptr: *anyopaque) coll.Error!void {
        const f = of(ptr);
        if (f.ran and !f.c.broken and !f.mem.s.failed() and f.q.err.* != 0) {
            std.log.err("dsv41: card chunk {d}: the index kernel refused a part's query (err {d})", .{ f.last.epoch, f.q.err.* });
            f.q.where = .{};
            f.giveUp(.data);
        }
        if (f.mem.s.failed()) {
            for (std.enums.values(slab.By)) |b| if (f.mem.s.fault(b)) |x|
                std.log.warn("dsv41: card chunk {d}: the {t} gave up: {s}, waiting for {s}, part {d}, layer {d}", .{ f.mem.chunk().epoch, b, std.enums.tagName(slab.Why, x.why) orelse "?", fs.atName(x.at), x.group, x.layer });
            f.c.broken = true; // (a fault is final, and the kernels' word for it is set)
        }
        if (f.c.broken) return error.CollectiveFailed;
    }

    fn image(ptr: *anyopaque, dir: api.Card.Dir, slot: usize, buf: usize) anyerror!void {
        const f = of(ptr);
        if (slot >= f.c.streams or buf >= slab.state_bufs) return error.BadSlot;
        const st = &f.c.s.st;
        var a: glue.SpansArgs = .{};
        var at = f.c.reg.ptr + slab.state_off + buf * slab.state_step;
        for (st.ring[0..fs.layers]) |r| {
            a.put(dir == .to_card, r + slot * slab.ring_bytes, at, slab.ring_bytes);
            at += slab.ring_bytes;
        }
        for (st.raws) |r| {
            a.put(dir == .to_card, r + slot * slab.raw_bytes, at, slab.raw_bytes);
            at += slab.raw_bytes;
        }
        try f.c.copy(a);
    }

    fn poolRows(ptr: *anyopaque, dir: api.Card.Dir, base: usize, from: usize, to: usize, buf: usize) anyerror!void {
        const f = of(ptr);
        if (base + to > f.c.pool or buf >= slab.state_bufs) return error.BadPiece;
        var a = try glue.spansPool(f.c.reg.ptr, buf, dir == .to_card, base, from, to, &f.c.s.st.planes);
        a.n = fs.encoder_spans; // (pool 20's rows are the last ones)
        try f.c.copy(a);
    }

    fn close(ptr: *anyopaque) void {
        const f = of(ptr);
        f.c.queued();
        f.c.enter() catch {};
        for (&f.q.streams.values) |s| _ = f.c.d.api.cuStreamSynchronize(s.handle);
        f.free();
        f.c.leave();
        f.gpa.destroy(f);
    }

    fn free(f: *Impl) void {
        if (f.q.prof_on) for (&f.q.prof_ev) |*e| e.deinit();
        if (f.q.kp) |kp| {
            for (kp.ev) |*e| e.deinit();
            for (kp.dn) |*e| e.deinit();
            f.gpa.free(kp.ev);
            f.gpa.free(kp.fam);
            f.gpa.free(kp.dn);
            f.gpa.destroy(kp);
            f.q.kp = null;
        }
        for (&f.q.marks.values) |*e| e.deinit();
        for (own_streams) |s| f.q.streams.getPtr(s).deinit();
        if (f.summer) |s| {
            s.join();
            f.gpa.destroy(s);
            f.summer = null;
        }
        if (f.sum_pinned) |*b| b.free();
        f.pinned.free();
        f.status.free();
        if (f.g_card_buf) |*g| g.free();
        if (f.own_hot_mod) |*m| m.unload();
        f.buffers.free();
        f.reg.deinit();
        for (&f.modules.values) |*m| m.unload();
    }
};
/// The streams beside the decode rounds' two.
const own_streams = [_]Queue.Stream{ .polls, .down };

fn need(comptime fmt: []const u8, args: anytype, err: anyerror) anyerror {
    std.log.err("dsv41: CARD_PREFILL=1 needs " ++ fmt, args);
    return err;
}

/// fill_api.OpenCard, with the kernels built into this binary.
pub fn open(gpa: std.mem.Allocator, io: Io, card: api.Card, mem: Fill) anyerror!fill_api.Card {
    const kernels = @import("card_kernels");
    var images: Images = undefined;
    inline for (comptime std.enums.values(Kernel.Mod)) |m| images.set(m, &@field(kernels, @tagName(m)));
    return (try openImpl(gpa, io, @ptrCast(@alignCast(card.ptr)), mem, &.{ .images = &images })).card();
}
comptime {
    if (@as(?fill_api.OpenCard, open) == null) unreachable; // its type is the interface's
}

pub fn openImpl(gpa: std.mem.Allocator, io: Io, c: *cardz.Impl, mem: Fill, setup: *const Setup) !*Impl {
    const head = mem.s.at(slab.Head, fs.head_off).*;
    if (head.magic != fs.magic or head.wait_ns == 0 or head.rank != 0) return need("rank 0's initialised slab with a wait limit", .{}, error.CardConflict);
    c.queued();
    if (c.broken) return error.CollectiveFailed;
    const f = try gpa.create(Impl);
    errdefer gpa.destroy(f);
    const d = &c.d;
    try c.enter();
    defer c.leave();
    f.* = .{ .gpa = gpa, .io = io, .c = c, .mem = mem, .reg = undefined, .modules = undefined, .buffers = undefined, .status = undefined, .pinned = undefined, .q = undefined };
    const q = &f.q;
    q.* = .{ .k = undefined, .base = &c.s, .b = undefined, .streams = undefined, .marks = undefined, .mem = mem, .slab_at = undefined, .wait_ns = head.wait_ns, .state = undefined, .out = undefined, .err = undefined, .engram = c.s.engram };

    // memory: what the decode rounds' scores have no use for between rounds, the rest allocated
    const score = sched.Group.sizes(c.s.keys, c.s.engram).score;
    var spare: [slab.max_groups]Region = undefined;
    for (&spare, &c.s.grp) |*r, *g| r.* = .{ .at = g.score, .len = score };
    const len = q.b.place(q.engram, 0, &spare);
    const room = try c.ctx.memInfo();
    if (room.free < len + code_bytes) return need("{d} MiB free on the card beside the decode rounds' memory, it has {d} (of {d})", .{ (len + code_bytes) / mib, room.free / mib, room.total / mib }, error.CardTooSmall);

    var loaded: usize = 0;
    errdefer for (f.modules.values[0..loaded]) |*m| m.unload();
    for (&f.modules.values, setup.images.values, 0..) |*m, bytes, i| {
        m.* = cuda.Module.load(d, bytes) catch |err| return need("the {t} kernels' code for this card", .{@as(Kernel.Mod, @fromBackingInt(@intCast(i)))}, err);
        loaded += 1;
    }
    for (std.enums.values(Kernel)) |k| {
        var name: [64]u8 = undefined;
        q.k.set(k, f.modules.get(k.module()).function(try std.fmt.bufPrintSentinel(&name, "tf_ds_card_{t}", .{k}, 0)) catch |err| return need("a kernel {t}", .{k}, err));
    }
    f.reg = cuda.Registered.init(d, mem.s.mem) catch |err| return need("the fill slab's {d} MiB registered with CUDA", .{mem.s.mem.len / mib}, err);
    errdefer f.reg.deinit();
    f.buffers = try .alloc(d, len);
    errdefer f.buffers.free();
    _ = q.b.place(q.engram, f.buffers.ptr, &spare);
    f.status = try .alloc(d, @sizeOf(fg.State));
    errdefer f.status.free();
    f.pinned = try .alloc(d, @sizeOf(Rows) + 16);
    errdefer f.pinned.free();
    @memset(f.pinned.bytes, 0);
    q.out = @ptrCast(@alignCast(f.pinned.bytes.ptr));
    q.err = @ptrCast(@alignCast(f.pinned.bytes.ptr + @sizeOf(Rows)));
    q.slab_at = f.reg.ptr;
    q.state = f.status.ptr;
    try f.status.fill8(0, null);
    try c.ctx.synchronize();

    q.streams.set(.compute, c.s.streams[0]);
    q.streams.set(.up, c.s.streams[1]);
    var streams: usize = 0;
    errdefer for (own_streams[0..streams]) |s| q.streams.getPtr(s).deinit();
    for (own_streams) |s| {
        q.streams.set(s, if (s == .polls and !@hasDecl(cuda, "is_hip")) try .initFirst(d) else try .init(d, true));
        streams += 1;
    }
    var events: usize = 0;
    errdefer for (q.marks.values[0..events]) |*e| e.deinit();
    for (&q.marks.values) |*e| {
        e.* = try .init(d, false);
        events += 1;
    }
    if (@hasDecl(cuda, "is_hip")) {
        if (std.c.getenv("TF_DS_CARD_FILL_PROFILE")) |pv| {
            if (std.mem.eql(u8, std.mem.span(pv), "1")) {
                for (&q.prof_ev) |*e| e.* = try .init(d, true);
                q.prof_on = true;
                const kp = try gpa.create(KProf);
                kp.* = .{ .ev = try gpa.alloc(cuda.Event, kprof_max + 1), .fam = try gpa.alloc(KProf.Fam, kprof_max), .dn = try gpa.alloc(cuda.Event, 2 * fs.max_parts * (fs.layers + 1)) };
                for (kp.ev) |*e| e.* = try .init(d, true);
                for (kp.dn) |*e| e.* = try .init(d, true);
                q.kp = kp;
            }
        }
    }
    var target_fill_hot: Queue.FillHotMode = .off;
    var target_fill_max_hot: i32 = 6;
    if (comptime @hasDecl(cuda, "is_hip")) {
        if (std.c.getenv("TF_DS_CARD_FILL_HOT")) |fv| {
            const sv = std.mem.span(fv);
            if (std.mem.eql(u8, sv, "shared")) {
                target_fill_hot = .shared;
            } else if (std.mem.eql(u8, sv, "1") or std.mem.eql(u8, sv, "all")) {
                if (c.s.hot != null) {
                    target_fill_hot = .all;
                } else {
                    std.log.warn("dsv41: TF_DS_CARD_FILL_HOT={s} requested without TF_DS_CARD_HOT_PACK; falling back to shared-only", .{sv});
                    target_fill_hot = .shared;
                }
            }
        }
        if (std.c.getenv("TF_DS_CARD_FILL_MAX_HOT")) |mv| {
            target_fill_max_hot = @intCast(std.math.clamp(std.fmt.parseInt(u32, std.mem.span(mv), 10) catch 6, 1, 6));
        }
        if (target_fill_hot != .off) {
            f.g_card_buf = try cuda.DeviceBuffer.alloc(d, fs.max_rows * fs.own_row);
            q.g_card = f.g_card_buf.?.ptr;
            if (c.s.hot) |ht| {
                q.k_fill_add = ht.k_fill_add;
            } else {
                const kernels = @import("card_kernels");
                f.own_hot_mod = try cuda.Module.load(d, &kernels.hot_experts);
                q.k_fill_add = try f.own_hot_mod.?.function("tf_ds_card_fill_add_f32");
            }
            std.log.info("dsv41: card: CARD_PREFILL in-card MoE enabled (mode={s}, max_hot={d}, g_card={d} MiB)", .{ @tagName(target_fill_hot), target_fill_max_hot, (fs.max_rows * fs.own_row) / mib });
        }
    }
    if (comptime @hasDecl(cuda, "is_hip")) {
        const off = if (std.c.getenv("TF_DS_CARD_FILL_SUM")) |v| v[0] == '0' and v[1] == 0 else false;
        if (!off) {
            const wide = target_fill_hot != .off;
            if (!wide) {
                const kernels = @import("card_kernels");
                if (f.own_hot_mod == null) f.own_hot_mod = try cuda.Module.load(d, &kernels.hot_experts);
                q.k_y16 = try f.own_hot_mod.?.function("tf_ds_card_fill_y16");
            }
            q.sum_wide = wide;
            const sum_row: usize = if (wide) fs.own_row else fs.x_row;
            f.sum_pinned = try cuda.HostBuffer.alloc(d, fs.max_rows * sum_row);
            var want: usize = 3;
            if (std.c.getenv("TF_DS_CARD_FILL_SUM_THREADS")) |v| want = std.math.clamp(std.fmt.parseInt(usize, std.mem.span(v), 10) catch 3, 1, Summer.max_threads);
            const sm = try gpa.create(Summer);
            sm.* = .{ .io = io, .m = mem, .out = f.sum_pinned.?.bytes, .want = want, .timed = q.prof_on, .wide = wide };
            f.summer = sm;
            q.sum = f.sum_pinned.?.bytes;
            std.log.info("dsv41: card: CARD_PREFILL partials summed on rank 0's CPU ({d} threads): one {s} row up for two fp32 ({d} MiB pinned)", .{ want, if (wide) "fp32" else "bf16", f.sum_pinned.?.bytes.len / mib });
        }
    }
    std.log.info("dsv41: card: prompt chunks: {d} MiB of scratch; {d} MiB free before, {d} after", .{ len / mib, room.free / mib, (try c.ctx.memInfo()).free / mib });
    if (setup.selftest) {
        // on a failure nothing may run any more when the buffers go: every kernel's wait is bounded
        errdefer {
            c.queued();
            c.enter() catch {};
            c.ctx.synchronize() catch {};
        }
        selfTest(f) catch |err| return need("the start's chunk to come back the same from two cuts", .{}, err);
        try c.enter();
        try c.zeroStore();
        try f.status.fill8(0, null);
        try c.ctx.synchronize();
        mem.init(0, head.wait_ns);
        f.ran = false;
    }
    q.fill_hot = target_fill_hot;
    q.fill_max_hot = target_fill_max_hot;
    return f;
}

/// Two chunks of the same made-up rows from an empty state, in three parts and in two, the partials made from the x that came
/// out. Short enough for lists of every key, long enough for scores. x of the last layers, the rows handed back and the state must
/// have the same bits.
fn selfTest(f: *Impl) !void {
    const n = fs.three_parts;
    if (n > f.c.context or n > f.c.pool) return;
    const m = f.mem;
    const t0 = Io.Timestamp.now(f.io, .awake);
    var a = try fs.describe(0, 0, 0, n, n - fs.back_rows);
    if (!f.q.engram) a.engram = 0;
    a.epoch = m.chunk().epoch;
    var rng: std.Random.DefaultPrng = .init(43);
    const r = rng.random();
    for (std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(m.s.span(.{ .off = fs.emb_off, .len = n * fs.x_row }))))) |*x| x.* = small(r, 0.1);
    if (a.engram != 0) for ([_]usize{ fs.eg0_off, fs.eg1_off }) |off| for (0..fs.engram_layers) |j| {
        for (std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(m.s.span(.{ .off = off + j * fs.eg_step, .len = n * fs.eg_row }))))) |*x| x.* = small(r, 2);
    };
    var seen: [2][32]u8 = undefined;
    const cut3: [4]u32 = .{ 0, n / 3, 2 * (n / 3), n };
    for (&seen, [_][4]u32{ cut3, .{ 0, n / 2, n, n } }, [_]u32{ 3, 2 }) |*to, cut, parts| {
        try f.c.enter();
        try f.c.zeroStore();
        a.epoch += 1;
        a.cut = cut;
        a.parts = parts;
        m.publish(a);
        const card = f.card();
        try card.begin(&a);
        for (0..parts) |p| {
            m.s.raise(fs.flagAt(.emb, p, 0), a.epoch);
            if (a.engram != 0) for ([_]fs.Region{ .eg0, .eg1 }) |g| for (0..fs.engram_layers) |j| m.s.raise(fs.flagAt(g, p, j), a.epoch);
        }
        var hash: std.crypto.hash.sha2.Sha256 = .init(.{});
        for (0..fs.layers + 1) |l| for (0..parts) |p| {
            const wait = Io.Timestamp.now(f.io, .awake);
            while (!m.s.isUp(fs.flagAt(.xf, p, l), a.epoch)) {
                if (m.s.failed() or wait.durationTo(Io.Timestamp.now(f.io, .awake)).nanoseconds > f.q.wait_ns) {
                    m.s.fail(.host, .{ .why = .timeout, .at = fs.Region.xf.at(), .group = @intCast(p), .layer = @intCast(l) });
                    card.finish() catch {};
                    try card.check();
                    return error.FlagLate;
                }
                std.atomic.spinLoopHint();
            }
            const x = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(m.bytesAt(&a, .xf, p, l))));
            for (x) |v| if (v & 0x7f80 == 0x7f80) {
                m.s.fail(.host, .{ .why = .data, .group = @intCast(p), .layer = @intCast(l) });
                card.finish() catch {};
                return error.CardChunkNotFinite;
            };
            if (l + 1 >= fs.layers) hash.update(std.mem.sliceAsBytes(x));
            if (l == fs.layers) continue;
            const own = [2][]f32{ floats(m.bytesAt(&a, .own0, p, l)), floats(m.bytesAt(&a, .own1, p, l)) };
            for (x, own[0], own[1]) |v, *y, *z| {
                const w: f32 = @bitCast(@as(u32, v) << 16);
                y.* = 0.3 * w;
                z.* = 0.2 * w;
            }
            m.s.raise(fs.flagAt(.own0, p, l), a.epoch);
            m.s.raise(fs.flagAt(.own1, p, l), a.epoch);
        };
        try card.finish();
        try card.check();
        if (!m.s.isUp(fs.flagAt(.back, 0, 0), a.epoch)) return error.FlagLate;
        const h = m.s.span(fs.spanOf(&a, .back, 0, 0));
        for (std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(h)))) |v| if (v & 0x7f80 == 0x7f80) return error.CardChunkNotFinite;
        hash.update(h);
        hash.update(m.s.span(fs.backPre(&a)));
        try card.image(.from_card, 0, 0);
        hash.update(f.c.mem.span(.{ .off = slab.state_off, .len = fs.encoder_image_bytes }));
        try card.pool(.from_card, 0, 0, n, 0);
        var list: [slab.pool_spans]slab.PoolSpan = undefined;
        hash.update(f.c.mem.span(.{ .off = slab.state_off, .len = try fs.encoderPoolSpans(0, 0, n, &list) }));
        hash.final(to);
    }
    if (!std.mem.eql(u8, &seen[0], &seen[1])) return error.CardChunkDiffers;
    std.log.info("dsv41: card: the start's chunk of {d} rows, in three parts and in two: the same bits, {d} ms", .{ n, @divTrunc(t0.durationTo(Io.Timestamp.now(f.io, .awake)).nanoseconds, 1_000_000) });
}

fn floats(b: []u8) []f32 {
    return @alignCast(std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(b))));
}

fn small(r: std.Random, scale: f32) u16 {
    return @intCast(@as(u32, @bitCast(scale * (r.float(f32) - 0.5))) >> 16);
}
