//! A decode round's launches on the card, in the order tools/dsv41-cuda/chain/rounds.cpp fixed and measured: two row groups,
//! a stream each. A layer of a group: wait for the layer before's routed sum, the attention site (which posts it), the
//! attention, the ffn site's critical path, the router, publish; then what the experts' time covers: the next coefficients
//! and the shared expert, and before an Engram layer its rows' projection. Group B's rows of a layer wait for A's KV rows of
//! it (an event): a stream cut by the boundary has its later positions in B. Each group has every scratch buffer of its own.
//!
//! What differs from rounds.cpp: positions, slots and extents come from the round's descriptor; a short context's index
//! (index_abi.h's cases); the embedding, the taps and the three heads; the router publishes the six routed experts alone.
//!
//! queue() makes launches, event calls and copies from pinned memory only: it never allocates, loads or waits.
const std = @import("std");
const cuda = @import("cuda");
const slab = @import("slab.zig");
const glue = @import("glue.zig");
const hot_mod = if (@hasDecl(cuda, "is_hip")) @import("hot.zig") else struct {
    pub const Hot = void;
};
const Lin = glue.Lin;
const Desc = slab.Desc;

pub const layers = slab.layers;
pub const rows_max = slab.max_group_rows;
const D = slab.hidden;
const heads = 64;
const eps: f32 = 1e-20;
const hc_eps: f32 = 1e-6;
const vocab = slab.vocab;
/// The layers whose attention site leaves a tap of the streams it reads (config dspark_taps).
const first_tap = layers - slab.taps;
/// The index layer whose blocks the later ones choose from (config candidate_source).
const cand_source = 20;
/// The layers with Engram's rows (config engram_layer_ids), in the slab's order.
pub const engram_at = slab.engram_at;
/// Bytes of a group's dense scratch Z, its counters and its glue.
const z_bytes = 16 << 20;
const cn_bytes = 65536;

pub const Layer = struct {
    wqa: Lin = .{},
    wkv: Lin = .{},
    cwkv: Lin = .{},
    cgate: Lin = .{},
    wqb: Lin = .{},
    iwqb: Lin = .{},
    iwk: Lin = .{},
    woa: [8]Lin = @splat(.{}),
    wob: Lin = .{},
    w1: Lin = .{},
    w3: Lin = .{},
    w2: Lin = .{},
    eng: Lin = .{},
    an: u64 = 0,
    fn_a: u64 = 0,
    sc_a: u64 = 0,
    ba_a: u64 = 0,
    fnw: u64 = 0,
    fn_f: u64 = 0,
    sc_f: u64 = 0,
    ba_f: u64 = 0,
    qn: u64 = 0,
    kvn: u64 = 0,
    cn: u64 = 0,
    ikn: u64 = 0,
    sink: u64 = 0,
    woa_suh: u64 = 0,
    gate: u64 = 0,
    bias: u64 = 0,
    wproj: u64 = 0,
    qk: u64 = 0,
};
pub const Weights = struct { layers: [layers]Layer = @splat(.{}), head: Lin = .{}, norm: u64 = 0 };

/// The pool layer (index into slab.pool_layers) whose rows layer l attends to; null: the window alone.
pub fn poolOf(l: usize) ?usize {
    var p: ?usize = null;
    for (slab.pool_layers, 0..) |s, i| if (l >= s) {
        p = i;
    };
    return p;
}

/// The streams' state on the card: slot 0's and position 0's addresses, and the RoPE tables (plain, compressed).
pub const State = struct {
    ring: [layers]u64,
    /// [pool layer][codes, scales, index keys, index scales]
    planes: [4][4]u64,
    /// raw kv, raw score of layers 2, 8, 14
    raws: [6]u64,
    cos: [2]u64,
    sin: [2]u64,
};

/// Every kernel of a round, with the module that has it (the tag names are the symbols without tf_ds_card_).
pub const Kernel = enum {
    hc_site,
    hc_row,
    hc_coef,
    engram_gate,
    embed_init,
    glinear_k10,
    glinear_k12,
    glinear_k16,
    glinear_pair_k10,
    glinear_pair_k12,
    rot_many,
    q_kv_norm,
    kv_store,
    attn_score,
    attn_value,
    rope_qd,
    index_score_t2,
    index_cand,
    index_select,
    index_wts,
    iota_vis,
    gate_logits,
    route_parts,
    swiglu_rot,
    head_argmax,
    head_topk,
    head_finite,
    poll,
    publish,
    spans,

    pub const Mod = enum { mix, dense, attn, index, route, link };

    pub fn module(k: Kernel) Mod {
        return switch (k) {
            .hc_site, .hc_row, .hc_coef, .engram_gate, .embed_init => .mix,
            .glinear_k10, .glinear_k12, .glinear_k16, .glinear_pair_k10, .glinear_pair_k12, .rot_many => .dense,
            .q_kv_norm, .kv_store, .attn_score, .attn_value, .rope_qd => .attn,
            .index_score_t2, .index_cand, .index_select, .index_wts, .iota_vis => .index,
            .gate_logits, .route_parts, .swiglu_rot, .head_argmax, .head_topk, .head_finite => .route,
            .poll, .publish, .spans => .link,
        };
    }

    /// Its shared memory depends on the rows (dense.h).
    pub fn dynamicShared(k: Kernel) bool {
        return switch (k) {
            .glinear_k10, .glinear_k12, .glinear_k16, .glinear_pair_k10, .glinear_pair_k12 => true,
            else => false,
        };
    }
};
pub const Kernels = std.EnumArray(Kernel, cuda.Function);

/// A group's per-round values, int64 [rows_max] each, filled by the host (round.zig setGlue's formulas).
pub const Glue = extern struct {
    pos: [rows_max]i64,
    wslot: [rows_max]i64, // the row's place in the rings
    rbase: [rows_max]i64, // its slot's first ring row
    cbase: [2][rows_max]i64, // its extent's first pool row, of ratio 1 and 2
    vis: [2][rows_max]i64,
    gpos2: [rows_max]i64,
    target: [2][rows_max]i64,
    rslot: [rows_max]i64,
    gi: [2 * rows_max]i64,
    row: [rows_max]i64, // the row in the round

    pub fn fill(o: *Glue, d: *const Desc, g: usize) void {
        const r = d.group(g);
        for (0..r.n) |i| {
            const j = r.start + i;
            const p = d.pos[j];
            const slot = d.slot[j];
            const groups = @divFloor(p, 2);
            const cb2 = @divFloor(d.base[j], 2);
            o.pos[i] = p;
            o.rbase[i] = slot * slab.ring_rows;
            o.wslot[i] = slot * slab.ring_rows + @mod(p, slab.ring_rows);
            o.cbase[0][i] = d.base[j];
            o.cbase[1][i] = cb2;
            o.vis[0][i] = p + 1;
            o.vis[1][i] = @divFloor(p + 1, 2);
            o.gpos2[i] = groups * 2;
            o.target[0][i] = d.base[j] + p;
            // a pair still open goes to the extent's last row, which nothing reads
            o.target[1][i] = if (@mod(p, 2) == 1) cb2 + groups else @divFloor(d.end[j], 2) - 1;
            o.rslot[i] = slot * slab.raw_rows + @mod(p, slab.raw_rows);
            o.gi[2 * i] = slot * slab.raw_rows + @mod(groups * 2, slab.raw_rows);
            o.gi[2 * i + 1] = slot * slab.raw_rows + @mod(groups * 2 + 1, slab.raw_rows);
            o.row[i] = @intCast(j);
        }
    }
};

/// A group's buffers on the card, all for rows_max rows.
pub const Group = struct {
    h: [2]u64, // the streams, in turn
    pre: [2]u64,
    post: u64,
    comb: u64,
    part: u64,
    cnt: u64,
    G: u64, // the routed sum, then the shared expert's output
    xA: u64,
    xa: u64,
    xs: u64,
    qa: u64,
    ykv: u64,
    ckv: u64,
    cgate: u64,
    qr: u64,
    xq: u64,
    xiq: u64,
    q: u64,
    iq: u64,
    iq4: u64,
    iw: u64,
    lat: u64,
    xik: u64,
    ikp: u64,
    ik: u64,
    score: u64,
    tmax: u64,
    bmax: u64,
    top: u64,
    cblk: u64,
    o: u64,
    sc: u64,
    xo: u64,
    u: u64,
    xb: u64,
    at: u64,
    xF: u64,
    lg: u64,
    pick: u64,
    wts: u64,
    g: u64,
    uu: u64,
    xd: u64,
    Z: u64,
    cn: u64,
    ctl: u64,
    xN: u64,
    xh: u64,
    logits: u64,
    tok: u64,
    cand: u64,
    amax: u64, // the head kernels' scratch, each its own: zero at rest
    topk: u64,
    eg: u64,
    xeg: u64,
    yeg: u64,
    taps: u64,
    glue: u64,

    /// Bytes of each buffer, for keys = the most positions an index layer scores.
    pub fn sizes(keys: usize, engram: bool) std.enums.EnumFieldStruct(std.meta.FieldEnum(Group), usize, null) {
        const r = rows_max;
        const nt = (keys + 63) / 64;
        const e: usize = @intFromBool(engram);
        return .{
            .h = r * 4 * D * 2,
            .pre = r * 16,
            .post = r * 16,
            .comb = r * 64,
            .part = glue.hcPartBytes(r),
            .cnt = glue.hc_cnt_bytes,
            .G = 2 * r * D * 4,
            .xA = r * D * 2,
            .xa = 4 * r * D * 2,
            .xs = 2 * r * D * 2,
            .qa = r * 2560,
            .ykv = r * 1024,
            .ckv = r * 2048,
            .cgate = r * 2048,
            .qr = r * 2560,
            .xq = r * 2560,
            .xiq = r * 2560,
            .q = r * 65536,
            .iq = r * 8192,
            .iq4 = r * 8192,
            .iw = r * 64,
            .lat = r * 1024,
            .xik = r * 1024,
            .ikp = r * 256,
            .ik = r * 256,
            .score = r * @max(nt * 64, glue.index_pool * 8) * 4,
            .tmax = r * (nt + 3) * 4,
            .bmax = r * nt * 8 * 4,
            .top = r * glue.index_k * 8,
            .cblk = r * glue.index_pool * 4,
            .o = r * 65536,
            .sc = glue.attnScratch(r, heads),
            .xo = r * 65536,
            .u = r * 16384,
            .xb = r * 16384,
            .at = r * D * 4,
            .xF = r * D * 2,
            .lg = r * 1536,
            .pick = r * slab.pick_row,
            .wts = r * slab.pick_row,
            .g = r * 9216,
            .uu = r * 9216,
            .xd = r * 4608,
            .Z = z_bytes,
            .cn = cn_bytes,
            .ctl = 4 * glue.pair_ctl,
            .xN = r * D * 2,
            .xh = r * D * 2,
            .logits = r * slab.logits_row,
            .tok = r * 4,
            .cand = r * slab.cand_stride,
            .amax = glue.argmaxScratch(r),
            .topk = glue.topkScratch(r, vocab),
            .eg = e * r * slab.engram_row,
            .xeg = e * r * slab.engram_row,
            .yeg = e * r * 5 * D * 2,
            .taps = r * slab.taps_row,
            .glue = @sizeOf(Glue),
        };
    }

    fn gl(a: *const Group, comptime field: []const u8) u64 {
        return a.glue + @offsetOf(Glue, field);
    }
    fn gl2(a: *const Group, comptime field: []const u8, ratio: usize) u64 {
        return a.glue + @offsetOf(Glue, field) + (ratio - 1) * rows_max * 8;
    }
    fn other(a: *const Group, h: u64) u64 {
        return if (h == a.h[0]) a.h[1] else a.h[0];
    }
};

/// What a group's kernels leave for the host: the index's err word, head_finite's.
pub const Own = extern struct { err: u32, odd: u32, pad: [2]u32 };
/// The words on the card: the link state, which both streams write, each group's own, and inter-stream KV ready epochs.
pub const Status = extern struct { link: [glue.link_state_bytes / 4]u32, own: [slab.max_groups]Own, kv_ready: [layers]u32 };

/// Per-kernel GPU event timing on stream 0 (TF_DS_CARD_PROFILE=1; zero overhead when off).
pub const prof_max = 1024;
pub const Prof = struct {
    on: bool = false,
    n: usize = 0,
    rounds: u64 = 0,
    ev: ?[]cuda.Event = null,
    kinds: [prof_max]Kernel = undefined,
    sum_ms: std.EnumArray(Kernel, f64) = .initFill(0),
    calls: std.EnumArray(Kernel, u64) = .initFill(0),

    pub fn init(p: *Prof, gpa: std.mem.Allocator, d: *const cuda.Driver) !void {
        const buf = try gpa.alloc(cuda.Event, prof_max + 1);
        errdefer gpa.free(buf);
        var made: usize = 0;
        errdefer for (buf[0..made]) |*e| e.deinit();
        for (buf) |*e| {
            e.* = try cuda.Event.init(d, true);
            made += 1;
        }
        p.ev = buf;
        p.on = true;
    }

    pub fn deinit(p: *Prof, gpa: std.mem.Allocator) void {
        if (p.ev) |buf| {
            for (buf) |*e| e.deinit();
            gpa.free(buf);
            p.ev = null;
        }
        p.on = false;
    }

    pub fn harvest(p: *Prof) void {
        const buf = p.ev orelse return;
        if (!p.on or p.n == 0) return;
        for (0..p.n) |i| {
            const ms = cuda.Event.elapsedMs(buf[i], buf[i + 1]) catch 0;
            const k = p.kinds[i];
            p.sum_ms.set(k, p.sum_ms.get(k) + @as(f64, @floatCast(ms)));
            p.calls.set(k, p.calls.get(k) + 1);
        }
        p.rounds += 1;
        p.n = 0;
    }

    pub fn report(p: *const Prof) void {
        if (!p.on or p.rounds == 0) return;
        const r: f64 = @floatFromInt(p.rounds);
        var mod_ms: std.EnumArray(Kernel.Mod, f64) = .initFill(0);
        var total_ms: f64 = 0;
        var poll_ms: f64 = 0;
        var pub_ms: f64 = 0;
        var head_ms: f64 = 0;
        std.log.info("dsv41: card profile (stream 0, {d} rounds):", .{p.rounds});
        for (std.enums.values(Kernel)) |k| {
            const c = p.calls.get(k);
            if (c == 0) continue;
            const ms = p.sum_ms.get(k);
            total_ms += ms;
            mod_ms.set(k.module(), mod_ms.get(k.module()) + ms);
            if (k == .poll) poll_ms += ms;
            if (k == .publish) pub_ms += ms;
            if (k == .head_argmax or k == .head_topk or k == .head_finite) head_ms += ms;
            std.log.info("dsv41: card profile:   {s:<18} calls/rd={d:>5.1}  ms/rd={d:>6.3}  us/call={d:>6.1}", .{
                @tagName(k),
                @as(f64, @floatFromInt(c)) / r,
                ms / r,
                (ms * 1000.0) / @as(f64, @floatFromInt(c)),
            });
        }
        const compute_ms = total_ms - poll_ms;
        std.log.info("dsv41: card profile: PHASE ms/rd: dense={d:.3} attn={d:.3} index={d:.3} mix={d:.3} route(excl head)={d:.3} head={d:.3} publish={d:.3} poll_wait={d:.3} | compute={d:.3} total={d:.3}", .{
            mod_ms.get(.dense) / r,
            mod_ms.get(.attn) / r,
            mod_ms.get(.index) / r,
            mod_ms.get(.mix) / r,
            (mod_ms.get(.route) - head_ms) / r,
            head_ms / r,
            pub_ms / r,
            poll_ms / r,
            compute_ms / r,
            total_ms / r,
        });
    }
};

pub const Sched = struct {
    k: Kernels,
    w: Weights,
    st: State,
    grp: [slab.max_groups]Group,
    streams: [slab.max_groups]cuda.Stream,
    /// By layer: group A's KV and compressed rows are stored.
    stored: [layers]cuda.Event,
    slab_at: u64, // the slab for the card
    wait_ns: u64,
    status: u64, // a Status on the card
    /// Pinned: each group's Glue on its way to the card, and its own words on their way back.
    out: *[slab.max_groups]Glue,
    back: *[slab.max_groups]Own,
    sms: u32,
    keys: usize, // the most positions the scratch holds scores for
    engram: bool,
    launches: usize = 0, // of the last round
    /// A test's broken variants of the wait of B's rows for A's: none at all, or for A's window rows alone (the event
    /// before A's raw and compressed rows).
    broken: enum { no, no_wait, early } = .no,
    /// The last round's streams before the last post, a group (a test reads them).
    last: [slab.max_groups]u64 = @splat(0),
    /// Where queue is, for the message of a refused or failed launch.
    where: struct { kernel: Kernel = .poll, layer: usize = 0, group: usize = 0 } = .{},
    prof: Prof = .{},
    graphs: Graphs = .{},
    capturing: bool = false,
    sk_hip: bool = false,
    hot: if (@hasDecl(cuda, "is_hip")) ?*hot_mod.Hot else void = if (@hasDecl(cuda, "is_hip")) null else {},

    pub const Graphs = if (@hasDecl(cuda, "is_hip")) struct {
        pub const Key = struct {
            groups: u32,
            count: [slab.max_groups]u32,
            head: u32,
            want: u32,
            taps: u32,
            engram: u32,
            bucket: u32,
        };
        const Entry = struct {
            exec: [slab.max_groups]?cuda.graph.Exec = @splat(null),
            last: [slab.max_groups]u64,
            launches: usize,
            used: u64 = 0,

            fn deinit(e: *Entry) void {
                for (&e.exec) |*x| if (x.*) |*ex| {
                    ex.deinit();
                    x.* = null;
                };
            }
        };
        on: bool = false,
        gpa: std.mem.Allocator = undefined,
        mark_kv: cuda.Function = undefined,
        wait_kv: cuda.Function = undefined,
        map: std.AutoHashMapUnmanaged(Key, Entry) = .{},
        cap: usize = 32,
        captured: u64 = 0,
        replayed: u64 = 0,
        tick: u64 = 0,

        pub fn init(g: *Graphs, gpa: std.mem.Allocator, link_mod: cuda.Module) !void {
            g.* = .{
                .on = true,
                .gpa = gpa,
                .mark_kv = try link_mod.function("tf_ds_card_mark_kv"),
                .wait_kv = try link_mod.function("tf_ds_card_wait_kv"),
            };
        }

        pub fn deinit(g: *Graphs) void {
            if (!g.on) return;
            var it = g.map.valueIterator();
            while (it.next()) |en| en.deinit();
            g.map.deinit(g.gpa);
            g.* = .{};
        }

        pub fn report(g: *const Graphs) void {
            if (!g.on) return;
            std.log.info("dsv41: card graphs: captured={d} replayed={d} kept={d}", .{ g.captured, g.replayed, g.map.count() });
        }

        fn evictOne(g: *Graphs, streams: []const cuda.Stream) cuda.Error!void {
            for (streams) |x| try x.synchronize();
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
                    var en = rm.value;
                    en.deinit();
                }
            }
        }
    } else struct {
        on: bool = false,
        pub fn init(_: *@This(), _: std.mem.Allocator, _: cuda.Module) !void {}
        pub fn deinit(_: *@This()) void {}
        pub fn report(_: *const @This()) void {}
    };

    pub const Error = cuda.Error || error{ CardRefused, BadRound };

    /// What the launches of a round need from its descriptor, checked before the first one.
    pub fn accepts(s: *const Sched, d: *const Desc, context: usize, pool: usize, slots: usize) bool {
        if (d.rows < 1 or d.rows > slab.max_rows or d.groups < 1 or d.groups > slab.max_groups) return false;
        var at: u32 = 0;
        for (0..d.groups) |g| {
            if (d.start[g] != at or d.count[g] < 1 or d.count[g] > rows_max) return false;
            at += d.count[g];
        }
        if (at != d.rows or (d.engram != 0 and (d.engram != slab.engram_layers or !s.engram))) return false;
        if (d.bucket < 1024 or d.bucket > s.keys) return false;
        const head = std.enums.fromInt(slab.HeadOut, d.head) orelse return false;
        if (head == .candidates and (d.want < 1 or d.want > glue.head_want)) return false;
        for (0..d.rows) |i| {
            if (d.pos[i] < 0 or d.pos[i] >= context or d.pos[i] >= d.bucket or d.slot[i] < 0 or d.slot[i] >= slots) return false;
            if (d.base[i] < 0 or @mod(d.base[i], 2) != 0 or d.end[i] > pool) return false;
            // the extent's last pair is the open pairs' scratch row, which several rows of a round write at once: no position
            // may reach it (lanes.zig gives an extent round_rows + 2 positions past the request's)
            if (d.base[i] + d.pos[i] + 2 >= d.end[i]) return false;
        }
        return true;
    }

    pub fn queue(s: *Sched, d: *const Desc) Error!void {
        if (comptime @hasDecl(cuda, "is_hip")) {
            if (s.graphs.on and !s.prof.on and s.broken == .no) {
                return s.queueGraphed(d);
            }
        }
        return s.queueEager(d, false);
    }

    fn queueGraphed(s: *Sched, d: *const Desc) Error!void {
        if (comptime !@hasDecl(cuda, "is_hip")) return s.queueEager(d, false);
        const n: usize = d.groups;
        for (0..n) |k| {
            if (spanOf(d, k) > slab.ring_rows) return s.refuse(.attn_score);
            s.out[k].fill(d, k);
        }
        const key: Graphs.Key = .{
            .groups = d.groups,
            .count = d.count,
            .head = d.head,
            .want = d.want,
            .taps = d.taps,
            .engram = d.engram,
            .bucket = d.bucket,
        };
        if (s.graphs.map.getPtr(key)) |en| {
            for (0..n) |k| try en.exec[k].?.launchOn(s.streams[k]);
            s.last = en.last;
            s.launches = en.launches;
            s.graphs.replayed += 1;
            s.graphs.tick += 1;
            en.used = s.graphs.tick;
            return;
        }
        if (s.graphs.cap != 0) while (s.graphs.map.count() >= s.graphs.cap) {
            try s.graphs.evictOne(&s.streams);
        };
        var en: Graphs.Entry = .{ .last = @splat(0), .launches = 0 };
        errdefer en.deinit();
        s.launches = 0;
        s.prof.n = 0;
        s.capturing = true;
        defer s.capturing = false;
        const head: slab.HeadOut = @fromBackingInt(d.head);
        for (0..n) |k| {
            try cuda.graph.beginCapture(s.streams[k], .thread_local);
            errdefer {
                if (cuda.graph.endCapture(s.streams[k])) |got| {
                    var gg = got;
                    gg.deinit();
                } else |_| {}
            }
            try s.queueGroup(d, k, head, true);
            var g = try cuda.graph.endCapture(s.streams[k]);
            defer g.deinit();
            en.exec[k] = try g.instantiate();
        }
        en.last = s.last;
        en.launches = s.launches;
        s.graphs.map.ensureUnusedCapacity(s.graphs.gpa, 1) catch return error.OutOfDeviceMemory;
        for (0..n) |k| try en.exec[k].?.launchOn(s.streams[k]);
        s.graphs.tick += 1;
        en.used = s.graphs.tick;
        s.graphs.captured += 1;
        s.graphs.map.putAssumeCapacityNoClobber(key, en);
    }

    fn queueGroup(s: *Sched, d: *const Desc, k: usize, head: slab.HeadOut, prefilled: bool) Error!void {
        const a = &s.grp[k];
        const g = &s.streams[k];
        s.where = .{ .kernel = .embed_init, .group = k };
        if (!prefilled) s.out[k].fill(d, k);
        try g.d.check(g.d.api.cuMemcpyHtoDAsync_v2(a.glue, &s.out[k], @sizeOf(Glue), g.handle), "cuMemcpyHtoDAsync");
        const e: glue.EmbedArgs = .{ .emb = s.slab_at + slab.emb_off, .ids = a.gl("row"), .h = a.h[1], .pre = a.pre[0], .rows = @intCast(d.count[k]) };
        if (!glue.embedOk(&e)) return s.refuse(.embed_init);
        try s.go(.embed_init, k, .{ .x = glue.hcRowGrid(e.rows) }, glue.mix_block, 0, .{e});
        var cur: u64 = a.h[1];
        for (0..layers) |l| {
            s.where = .{ .layer = l, .group = k };
            if (d.engram != 0 and s.w.layers[l].eng.T != 0) try s.engramRows(d, k, l);
            if (l > 0) try s.poll(k, glue.pollSum(s.place(d, k), l - 1, s.grp[k].G));
            try s.layer(d, k, l, &cur);
        }
        s.where = .{ .layer = layers, .group = k };
        try s.poll(k, glue.pollSum(s.place(d, k), layers - 1, s.grp[k].G));
        s.last[k] = cur;
        try s.headLaunches(d, k, cur, head);
        try g.d.check(g.d.api.cuMemcpyDtoHAsync_v2(&s.back[k], s.own(k), @sizeOf(Own), g.handle), "cuMemcpyDtoHAsync");
    }

    fn kvReady(s: *const Sched, l: usize) u64 {
        return s.status + @offsetOf(Status, "kv_ready") + l * @sizeOf(u32);
    }

    fn markKv(s: *Sched, l: usize) cuda.Error!void {
        if (comptime @hasDecl(cuda, "is_hip")) {
            if (s.capturing) {
                var args: cuda.Args = .{};
                args.add(s.slab_at);
                args.add(s.kvReady(l));
                try cuda.launch.launch(s.graphs.mark_kv, .{ .grid = .{}, .block = .{ .x = 1 } }, s.streams[0], &args);
                s.launches += 1;
                return;
            }
        }
        try s.stored[l].record(s.streams[0]);
    }

    fn waitKv(s: *Sched, k: usize, l: usize) cuda.Error!void {
        if (comptime @hasDecl(cuda, "is_hip")) {
            if (s.capturing) {
                var args: cuda.Args = .{};
                args.add(s.slab_at);
                args.add(s.status);
                args.add(s.kvReady(l));
                args.add(s.wait_ns);
                try cuda.launch.launch(s.graphs.wait_kv, .{ .grid = .{}, .block = .{ .x = 1 } }, s.streams[k], &args);
                s.launches += 1;
                return;
            }
        }
        try s.streams[k].wait(s.stored[l]);
    }

    fn queueEager(s: *Sched, d: *const Desc, prefilled: bool) Error!void {
        s.launches = 0;
        s.prof.n = 0;
        const n: usize = d.groups;
        const head: slab.HeadOut = @fromBackingInt(d.head);
        var cur: [slab.max_groups]u64 = undefined;
        for (0..n) |k| {
            const a = &s.grp[k];
            const g = &s.streams[k];
            s.where = .{ .kernel = .embed_init, .group = k };
            if (!prefilled) s.out[k].fill(d, k);
            try g.d.check(g.d.api.cuMemcpyHtoDAsync_v2(a.glue, &s.out[k], @sizeOf(Glue), g.handle), "cuMemcpyHtoDAsync");
            const e: glue.EmbedArgs = .{ .emb = s.slab_at + slab.emb_off, .ids = a.gl("row"), .h = a.h[1], .pre = a.pre[0], .rows = @intCast(d.count[k]) };
            if (!glue.embedOk(&e)) return s.refuse(.embed_init);
            try s.go(.embed_init, k, .{ .x = glue.hcRowGrid(e.rows) }, glue.mix_block, 0, .{e});
            cur[k] = a.h[1];
        }
        for (0..layers) |l| for (0..n) |k| {
            s.where = .{ .layer = l, .group = k };
            // before the wait for the last layer's sum: the projection reads nothing of the round
            if (d.engram != 0 and s.w.layers[l].eng.T != 0) try s.engramRows(d, k, l);
            if (l > 0) try s.poll(k, glue.pollSum(s.place(d, k), l - 1, s.grp[k].G));
            try s.layer(d, k, l, &cur[k]);
        };
        for (0..n) |k| {
            s.where = .{ .layer = layers, .group = k };
            try s.poll(k, glue.pollSum(s.place(d, k), layers - 1, s.grp[k].G));
            s.last[k] = cur[k];
            try s.headLaunches(d, k, cur[k], head);
            const g = &s.streams[k];
            try g.d.check(g.d.api.cuMemcpyDtoHAsync_v2(&s.back[k], s.own(k), @sizeOf(Own), g.handle), "cuMemcpyDtoHAsync");
        }
    }

    pub fn own(s: *const Sched, k: usize) u64 {
        return s.status + @offsetOf(Status, "own") + k * @sizeOf(Own);
    }

    fn place(s: *const Sched, d: *const Desc, k: usize) glue.At {
        return .{ .slab = s.slab_at, .state = s.status, .wait_ns = s.wait_ns, .epoch = if (s.capturing) 0 else d.epoch, .group = @intCast(k), .start = d.start[k], .rows = d.count[k] };
    }

    fn refuse(s: *Sched, k: Kernel) error{CardRefused} {
        s.where.kernel = k;
        return error.CardRefused;
    }

    pub fn go(s: *Sched, k: Kernel, stream: usize, grid: cuda.Dim3, threads: u32, shared: u32, values: anytype) cuda.Error!void {
        s.where.kernel = k;
        var args: cuda.Args = .{};
        inline for (values) |v| args.add(v);
        const rec = s.prof.on and stream == 0 and s.prof.n < prof_max and k != .spans;
        if (rec and s.prof.n == 0) try s.prof.ev.?[0].record(s.streams[0]);
        try cuda.launch.launch(s.k.get(k), .{ .grid = grid, .block = .{ .x = threads }, .shared = shared }, s.streams[stream], &args);
        if (rec) {
            s.prof.kinds[s.prof.n] = k;
            try s.prof.ev.?[s.prof.n + 1].record(s.streams[0]);
            s.prof.n += 1;
        }
        s.launches += 1;
    }

    fn goGrid(s: *Sched, k: Kernel, stream: usize, g: glue.Grid, values: anytype) cuda.Error!void {
        try s.go(k, stream, .{ .x = g.x, .y = g.y, .z = g.z }, g.threads, 0, values);
    }

    pub fn poll(s: *Sched, k: usize, a: glue.PollArgs) Error!void {
        if (!glue.pollOk(&a)) return s.refuse(.poll);
        try s.go(.poll, k, .{}, glue.link_block, 0, .{a});
    }

    pub fn publish(s: *Sched, k: usize, a: glue.PublishArgs) Error!void {
        if (!glue.publishOk(&a)) return s.refuse(.publish);
        try s.go(.publish, k, .{ .x = glue.publishGrid(&a) }, glue.link_block, 0, .{a});
    }

    /// The state's copies, on group A's stream; the caller waits for it.
    pub fn spans(s: *Sched, a: glue.SpansArgs) Error!void {
        if (!glue.spansOk(&a)) return s.refuse(.spans);
        const n = glue.spansGrid(&a);
        if (n > 0) try s.go(.spans, 0, .{ .x = n }, glue.link_block, 0, .{a});
    }

    const Item = struct { w: *const Lin, xh: u64, ldx: i64, y: u64, ldy: i64, dt: glue.Dt, cos: u64 = 0, sin: u64 = 0 };

    /// Linears of one input step: a launch for each bit width.
    fn linears(s: *Sched, k: usize, rows: i32, items: []const Item) Error!void {
        const a = &s.grp[k];
        var z = a.Z;
        var cn: u64 = a.cn;
        inline for (.{ .{ 10, Kernel.glinear_k10 }, .{ 12, Kernel.glinear_k12 }, .{ 16, Kernel.glinear_k16 } }) |v| {
            var g: glue.GArgs = .{};
            var grid: i32 = 0;
            for (items) |i| if (i.w.K2 == v[0]) {
                if (g.n == glue.gmax) return s.refuse(v[1]);
                const sk = if (s.sk_hip) glue.denseSkHip(i.w.K, i.w.N) else glue.denseSk(i.w.K, i.w.N);
                const l = g.addWithSk(&grid, &z, rows, i.w.*, i.xh, i.ldx, i.y, i.ldy, i.dt, cn, sk);
                cn += @intCast(@divExact(i.w.N, 128) * 4);
                if (i.cos != 0) {
                    l.rcos = i.cos;
                    l.rsin = i.sin;
                    l.rpos = a.gl("pos");
                    l.rhd = 512;
                    l.rrd = 64;
                }
            };
            if (g.n > 0) {
                if (grid <= 0 or !glue.glinearOk(&g) or z - a.Z > z_bytes or cn - a.cn > cn_bytes) return s.refuse(v[1]);
                try s.go(v[1], k, .{ .x = @intCast(grid) }, glue.dense_block, glue.denseSmem(rows), .{g});
            }
        }
        for (items) |i| if (i.w.K2 != 10 and i.w.K2 != 12 and i.w.K2 != 16) return s.refuse(.glinear_k10);
    }

    fn rotate(s: *Sched, k: usize, rows: i32, x: u64, dt: glue.Dt, w: *const Lin, xh: u64) Error!void {
        var r: glue.RArgs = .{};
        var warps: i32 = 0;
        r.add(&warps, rows, w.K, x, w.K, dt, w.suh, xh);
        if (warps <= 0) return s.refuse(.rot_many);
        try s.go(.rot_many, k, .{ .x = @intCast(@divTrunc(warps + 3, 4)) }, glue.dense_block, 0, .{r});
    }

    /// Bytes of a kv source layer's rows into its pool: the compressed values (d 512) or the index keys (d 128).
    fn store(s: *Sched, k: usize, rows: i32, l: usize, kv: u64, gate: u64, d: i32, norm: u64, lat: u64, plane: usize) Error!void {
        const a = &s.grp[k];
        const p = poolOf(l).?;
        const ratio: usize = slab.pool_ratio[p];
        const g = glue.kvStoreGrid(rows, d);
        try s.goGrid(.kv_store, k, g, .{glue.KvStoreArgs{
            .kv = kv,
            .gate = gate,
            .raw_kv = if (gate != 0) s.st.raws[2 * p] else 0,
            .raw_score = if (gate != 0) s.st.raws[2 * p + 1] else 0,
            .rslot = a.gl("rslot"),
            .gi = a.gl("gi"),
            .w = norm,
            .lat = lat,
            .cos = s.st.cos[1],
            .sin = s.st.sin[1],
            .gpos = if (ratio == 2) a.gl("gpos2") else a.gl("pos"),
            .codes = s.st.planes[p][plane],
            .scales = s.st.planes[p][plane + 1],
            .target = a.gl2("target", ratio),
            .rows = rows,
            .d = d,
            .flags = if (gate != 0) 2 else 0,
            .eps = eps,
        }});
    }

    fn hc(a: *const Group, rows: i32, norm: u64, out: u64) glue.HcArgs {
        return .{ .post = a.post, .comb = a.comb, .nw = norm, .out = out, .eps = eps, .hc_eps = hc_eps, .rows = rows, .iters = 20, .part = a.part, .cnt = a.cnt };
    }

    /// The rows' Engram projection, once they are there.
    fn engramRows(s: *Sched, d: *const Desc, k: usize, l: usize) Error!void {
        const a = &s.grp[k];
        const w = &s.w.layers[l].eng;
        const R: i32 = @intCast(d.count[k]);
        const j = std.mem.indexOfScalar(usize, &engram_at, l) orelse return s.refuse(.poll);
        try s.poll(k, glue.pollEngram(s.place(d, k), l, j, a.eg));
        try s.rotate(k, R, a.eg, .bf16, w, a.xeg);
        try s.linears(k, R, &.{.{ .w = w, .xh = a.xeg, .ldx = slab.engram_k, .y = a.yeg, .ldy = 5 * D, .dt = .bf16 }});
    }

    fn layer(s: *Sched, d: *const Desc, k: usize, l: usize, cur: *u64) Error!void {
        const w = &s.w.layers[l];
        const a = &s.grp[k];
        const g = &s.streams[k];
        const R: i32 = @intCast(d.count[k]);
        const rd = @as(u64, d.count[k]) * D; // a partial's values
        const pool = poolOf(l);
        const ratio: usize = if (pool) |p| slab.pool_ratio[p] else 0;
        const cos = s.st.cos[@intFromBool(pool != null)];
        const sin = s.st.sin[@intFromBool(pool != null)];
        const source = pool != null and slab.pool_layers[pool.?] == l;
        const two = d.groups > 1;

        // the attention site: the pending post, collapse, norm, rotations and the next coefficients
        var post = l > 0;
        if (d.engram != 0 and w.eng.T != 0) {
            const e: glue.EngramArgs = .{ .h = cur.*, .out = cur.*, .kv = a.yeg, .qk = w.qk, .g = .{ a.G, a.G + rd * 4, 0, 0 }, .post = a.post, .comb = a.comb, .eps = eps, .rows = R, .np = 2 };
            if (!glue.engramOk(&e)) return s.refuse(.engram_gate);
            try s.go(.engram_gate, k, .{ .x = @intCast(R) }, glue.mix_block, 0, .{e});
            post = false;
        }
        {
            var h = hc(a, R, w.an, a.xA);
            h.x = cur.*;
            h.@"fn" = w.fn_a;
            h.scale = w.sc_a;
            h.base = w.ba_a;
            h.pre_in = a.pre[0];
            h.pre_out = a.pre[1];
            if (post) {
                h.np = 2;
                h.g = .{ a.G, a.G + rd * 4, 0, 0 };
                h.xo = a.other(cur.*);
            }
            for ([_]*const Lin{ &w.wqa, &w.wkv, &w.cwkv, &w.cgate }, 0..) |r, i| if (r.T != 0) {
                h.rot_s[i] = r.suh;
                h.rot_o[i] = a.xa + i * rd * 2;
            };
            if (d.taps != 0 and l >= first_tap) {
                h.tap = a.taps + (l - first_tap) * D * 2;
                h.tap_ld = slab.taps * D;
            }
            if (!glue.hcOk(&h)) return s.refuse(.hc_site);
            try s.go(.hc_site, k, .{ .x = glue.hcSiteGrid(R) }, glue.mix_block, 0, .{h});
            if (post) cur.* = h.xo;
        }
        {
            var v: [4]Item = undefined;
            var n: usize = 2;
            v[0] = .{ .w = &w.wqa, .xh = a.xa, .ldx = D, .y = a.qa, .ldy = 1280, .dt = .bf16 };
            v[1] = .{ .w = &w.wkv, .xh = a.xa + rd * 2, .ldx = D, .y = a.ykv, .ldy = 512, .dt = .bf16 };
            if (source) {
                v[2] = .{ .w = &w.cwkv, .xh = a.xa + 2 * rd * 2, .ldx = D, .y = a.ckv, .ldy = 512, .dt = if (ratio == 1) .bf16 else .f32 };
                n = 3;
                if (ratio == 2) {
                    v[3] = .{ .w = &w.cgate, .xh = a.xa + 3 * rd * 2, .ldx = D, .y = a.cgate, .ldy = 512, .dt = .f32 };
                    n = 4;
                }
            }
            try s.linears(k, R, v[0..n]);
        }
        if (two and k > 0 and s.broken != .no_wait) try s.waitKv(k, l);
        const index = w.iwqb.T != 0;
        const keys: usize = if (ratio != 0) d.bucket / ratio else 0;
        // the top-k takes every key it scans: no query, no scores
        const all = index and l != cand_source and keys <= glue.index_k;
        const query = index and !all;
        {
            var n: glue.QKvNormArgs = .{ .x = a.qa, .w = w.qn, .out = a.qr, .s0 = w.wqb.suh, .h0 = a.xq, .y = a.ykv, .wk = w.kvn, .cos = cos, .sin = sin, .pos = a.gl("pos"), .ring = s.st.ring[l], .slots = a.gl("wslot"), .xs = 1280, .rows = R, .eps = eps };
            if (query) {
                n.s1 = w.iwqb.suh;
                n.h1 = a.xiq;
            }
            if (!glue.qKvNormOk(&n)) return s.refuse(.q_kv_norm);
            try s.goGrid(.q_kv_norm, k, glue.qKvNormGrid(R), .{n});
        }
        const early = s.broken == .early and source;
        if (two and k == 0 and early) {
            try s.stored[l].record(g.*);
            // held until the test has seen B's layer end (R1's flag is rank 1's own: unused on the card)
            var late = glue.pollSum(s.place(d, k), l, a.xd);
            late.flag = @intCast(slab.flagAt(.r1, k, l));
            late.bytes = 16;
            try s.poll(k, late);
        }
        // the raw rows, the compressed row and its index key, before the event: B's rows may pick the last two, and a pair
        // cut by the groups' boundary is compressed in B from A's raw row
        if (source) {
            try s.store(k, R, l, a.ckv, if (ratio == 2) a.cgate else 0, 512, w.cn, a.lat, 0);
            try s.rotate(k, R, a.lat, .bf16, &w.iwk, a.xik);
            try s.linears(k, R, &.{.{ .w = &w.iwk, .xh = a.xik, .ldx = 512, .y = a.ikp, .ldy = 128, .dt = .bf16 }});
            try s.store(k, R, l, a.ikp, 0, 128, w.ikn, a.ik, 2);
        }
        if (two and k == 0 and !early) try s.markKv(l);
        {
            const v = [_]Item{
                .{ .w = &w.wqb, .xh = a.xq, .ldx = 1280, .y = a.q, .ldy = heads * 512, .dt = .bf16, .cos = cos, .sin = sin },
                .{ .w = &w.iwqb, .xh = a.xiq, .ldx = 1280, .y = a.iq, .ldy = 4096, .dt = .bf16 },
            };
            try s.linears(k, R, v[0..if (query) 2 else 1]);
        }
        if (all) {
            const n: i32 = @intCast(keys);
            try s.go(.iota_vis, k, .{ .x = @intCast((keys + 255) / 256), .y = @intCast(R) }, 256, 0, .{ a.gl2("vis", ratio), a.top, n });
        } else if (query) {
            try s.choose(k, R, l, ratio, keys, cos, sin);
        }
        {
            var t: glue.AttnArgs = .{ .q = a.q, .ring = s.st.ring[l], .pos = a.gl("pos"), .rbase = a.gl("rbase"), .sink = w.sink, .scores = a.sc, .out = a.o, .cos = cos, .sin = sin, .suh = w.woa_suh, .xh = a.xo, .rows = R, .heads = heads, .ring_size = slab.ring_rows, .gh = 8, .flags = 1, .scale = 0.04419417382415922 };
            if (pool) |p| {
                t.codes = s.st.planes[p][0];
                t.scales = s.st.planes[p][1];
                t.idx = a.top;
                t.n_idx = if (keys < glue.index_k) @intCast(keys) else glue.index_k;
                t.cbase = a.gl2("cbase", ratio);
            }
            if (!glue.attnOk(&t, spanOf(d, k))) return s.refuse(.attn_score);
            try s.goGrid(.attn_score, k, glue.attnScoreGrid(R, heads, t.n_idx), .{t});
            try s.goGrid(.attn_value, k, glue.attnValueGrid(R, heads), .{t});
        }
        {
            var p: glue.PairArgs = .{};
            var grid: i32 = 0;
            var z = a.Z;
            var cn = a.cn;
            for (&w.woa, 0..) |*v, i| {
                const q = p.add(&grid, &z, R, v.*, a.xo + i * d.count[k] * 8192, 4096, a.u + i * 2048, 8192, .bf16, cn);
                q.rsuh = w.wob.suh;
                q.rxh = a.xb;
                q.ldr = 8192;
                q.roff = @intCast(i * 1024);
                cn += @intCast(@divExact(v.N, 128) * 4);
            }
            const wob_sk: i32 = if (s.sk_hip and w.wob.K == 8192 and w.wob.N == 5120) 8 else glue.denseSk(w.wob.K, w.wob.N);
            _ = p.addWithSk(&grid, &z, R, w.wob, a.xb, 8192, a.at, D, .f32, cn, wob_sk);
            const kernel: Kernel = if (w.wob.K2 == 10) .glinear_pair_k10 else .glinear_pair_k12;
            if (grid <= 0 or (w.wob.K2 != 10 and w.wob.K2 != 12) or !glue.pairOk(&p) or z - a.Z > z_bytes) return s.refuse(kernel);
            try s.go(kernel, k, .{ .x = @intCast(grid) }, glue.dense_block, glue.denseSmem(R), .{ p, a.ctl });
        }
        // the ffn site's critical path, the router, out
        var h = hc(a, R, w.fnw, a.xF);
        h.@"fn" = w.fn_f;
        h.scale = w.sc_f;
        h.base = w.ba_f;
        h.pre_in = a.pre[1];
        h.pre_out = a.pre[0];
        h.x = cur.*;
        h.xo = a.other(cur.*);
        h.np = 1;
        h.g[0] = a.at;
        h.rot_s = .{ w.w1.suh, w.w3.suh, 0, 0 };
        h.rot_o = .{ a.xs, a.xs + rd * 2, 0, 0 };
        if (!glue.hcOk(&h)) return s.refuse(.hc_row);
        try s.go(.hc_row, k, .{ .x = glue.hcRowGrid(R) }, glue.mix_block, 0, .{h});
        cur.* = h.xo;
        const t: glue.GateLogitsArgs = .{ .x = a.xF, .w = w.gate, .lg = a.lg, .xs = D, .rows = R };
        if (!glue.gateLogitsOk(&t)) return s.refuse(.gate_logits);
        try s.go(.gate_logits, k, .{ .x = 384, .y = @intCast(@divTrunc(R + 3, 4)) }, glue.gate_logits_block, 0, .{t});
        const r: glue.RoutePartsArgs = .{ .s = a.lg, .bias = w.bias, .pick = a.pick, .wts = a.wts, .scale = 1.5, .shared_id = 384, .ne = 384, .topk = slab.slots, .slots = slab.slots };
        if (!glue.routePartsOk(&r)) return s.refuse(.route_parts);
        try s.go(.route_parts, k, .{ .x = @intCast(R) }, glue.route_parts_block, 0, .{r});
        if (comptime @hasDecl(cuda, "is_hip")) {
            if (s.hot) |ht| try ht.split(s.streams[k], k, l, R, a.pick, a.wts);
        }
        try s.publish(k, glue.publishX(s.place(d, k), l, a.xF, a.pick, a.wts));
        if (d.taps != 0 and l == layers - 1) try s.publish(k, glue.publishTaps(s.place(d, k), a.taps));
        // what the experts' time covers: the next coefficients and the shared expert
        h.x = cur.*;
        h.np = 0;
        h.g[0] = 0;
        if (!glue.hcOk(&h)) return s.refuse(.hc_coef);
        try s.go(.hc_coef, k, .{ .x = glue.hcCoefGrid(R) }, glue.mix_block, 0, .{h});
        try s.linears(k, R, &.{
            .{ .w = &w.w1, .xh = a.xs, .ldx = D, .y = a.g, .ldy = 2304, .dt = .f32 },
            .{ .w = &w.w3, .xh = a.xs + rd * 2, .ldx = D, .y = a.uu, .ldy = 2304, .dt = .f32 },
        });
        const m: glue.SwigluArgs = .{ .g = a.g, .u = a.uu, .suh = w.w2.suh, .h = a.xd, .ld = 2304, .ldh = 2304, .width = 2304, .rows = R, .limit = 10 };
        if (!glue.swigluOk(&m)) return s.refuse(.swiglu_rot);
        try s.go(.swiglu_rot, k, .{ .x = glue.swigluGrid(R, 2304) }, glue.swiglu_block, 0, .{m});
        try s.linears(k, R, &.{.{ .w = &w.w2, .xh = a.xd, .ldx = 2304, .y = a.G + rd * 4, .ldy = D, .dt = .f32 }});
        if (comptime @hasDecl(cuda, "is_hip")) {
            if (s.hot) |ht| try ht.run(s.streams[k], k, l, R, a.xF, a.G + rd * 4);
        }
    }

    /// An index layer's 512 ids a row of its pool's `keys` scanned rows (index_abi.h's cases past the one without scores).
    fn choose(s: *Sched, k: usize, R: i32, l: usize, ratio: usize, keys: usize, cos: u64, sin: u64) Error!void {
        const w = &s.w.layers[l];
        const a = &s.grp[k];
        const p = poolOf(l).?;
        try s.goGrid(.rope_qd, k, glue.ropeQdGrid(R), .{glue.RopeQdArgs{ .x = a.iq, .out = a.iq4, .cos = cos, .sin = sin, .pos = a.gl("pos"), .rows = R }});
        try s.go(.index_wts, k, .{ .x = @intCast(R), .y = 4 }, 256, 0, .{ a.xA, @as(i64, D), w.wproj, a.iw, @as(f32, 0.015625) });
        const among = l > cand_source and keys > glue.index_pool * 8; // the pool of layer 20 holds fewer than every block
        const n: i32 = @intCast(keys);
        const i: glue.IndexArgs = .{
            .q = a.iq4,
            .k = s.st.planes[p][2],
            .ks = s.st.planes[p][3],
            .w = a.iw,
            .vis = a.gl2("vis", ratio),
            .base = a.gl2("cbase", ratio),
            .out = a.score,
            .tmax = a.tmax,
            .bmax = if (l == cand_source) a.bmax else 0,
            .cblk = if (among) a.cblk else 0,
            .err = s.own(k) + @offsetOf(Own, "err"),
            .rows = R,
            .n = n,
            .rb = if (n <= 16384) 1 else if (n <= 65536) 2 else 4,
        };
        if (!glue.indexOk(&i)) return s.refuse(if (among) .index_cand else .index_score_t2);
        if (among) {
            try s.go(.index_cand, k, .{ .x = 64, .y = @intCast(R) }, 128, 0, .{i});
        } else {
            try s.go(.index_score_t2, k, .{ .x = @min(2 * s.sms, @as(u32, @intCast((keys + 255) / 256))), .y = @intCast(@divTrunc(R + i.rb - 1, i.rb)) }, 128, 0, .{i});
        }
        const t: glue.IndexSelectArgs = .{ .score = a.score, .tmax = a.tmax, .bmax = i.bmax, .vis = i.vis, .cblk = i.cblk, .out = a.top, .pool = if (l == cand_source) a.cblk else 0, .rows = R, .n = n, .k = glue.index_k };
        if (!glue.indexSelectOk(&t)) return s.refuse(.index_select);
        try s.go(.index_select, k, .{ .x = @intCast(if (t.pool != 0) 2 * R else R) }, 1024, 0, .{t});
    }

    /// The last post, collapse, norm, both vocabulary halves, and what the round's head mode asks of the logits.
    fn headLaunches(s: *Sched, d: *const Desc, k: usize, cur: u64, mode: slab.HeadOut) Error!void {
        const a = &s.grp[k];
        const R: i32 = @intCast(d.count[k]);
        var h = hc(a, R, s.w.norm, a.xN);
        h.x = cur;
        h.xo = a.other(cur);
        h.np = 2;
        h.g = .{ a.G, a.G + @as(u64, d.count[k]) * D * 4, 0, 0 };
        h.pre_in = a.pre[0];
        h.rot_s[0] = s.w.head.suh;
        h.rot_o[0] = a.xh;
        if (!glue.hcOk(&h)) return s.refuse(.hc_row);
        try s.go(.hc_row, k, .{ .x = glue.hcRowGrid(R) }, glue.mix_block, 0, .{h});
        try s.linears(k, R, &.{.{ .w = &s.w.head, .xh = a.xh, .ldx = D, .y = a.logits, .ldy = vocab, .dt = .f32 }});
        const tiles: cuda.Dim3 = .{ .x = glue.headTiles(vocab), .y = @intCast(R) };
        const out = switch (mode) {
            .full => a.logits,
            .argmax => out: {
                const t: glue.HeadArgmaxArgs = .{ .logits = a.logits, .out = a.tok, .scratch = a.amax, .ld = vocab, .n = vocab, .rows = R };
                if (!glue.headArgmaxOk(&t)) return s.refuse(.head_argmax);
                try s.go(.head_argmax, k, tiles, glue.argmax_block, 0, .{t});
                break :out a.tok;
            },
            .candidates => out: {
                const t: glue.HeadTopkArgs = .{ .logits = a.logits, .out = a.cand, .scratch = a.topk, .ld = vocab, .stride = slab.cand_stride, .n = vocab, .rows = R, .want = @intCast(d.want), .first = 1 };
                if (!glue.headTopkOk(&t)) return s.refuse(.head_topk);
                try s.go(.head_topk, k, tiles, glue.topk_block, 0, .{t});
                break :out a.cand;
            },
        };
        try s.publish(k, glue.publishHead(s.place(d, k), mode, out));
        // after the flag: the iGPU need not wait for it, the host takes no token before check()
        const f: glue.HeadFiniteArgs = .{ .logits = a.logits, .out = s.own(k) + @offsetOf(Own, "odd"), .ld = vocab, .n = vocab, .rows = R };
        if (!glue.headFiniteOk(&f)) return s.refuse(.head_finite);
        try s.go(.head_finite, k, tiles, glue.finite_block, 0, .{f});
    }
};

/// The most consecutive positions of one stream a group's rows cover.
fn spanOf(d: *const Desc, g: usize) i32 {
    const r = d.group(g);
    var most: i64 = 1;
    var first = r.start;
    for (r.start..r.start + r.n) |i| {
        if (d.slot[i] != d.slot[first]) first = i;
        most = @max(most, d.pos[i] - d.pos[first] + 1);
    }
    return @intCast(most);
}
