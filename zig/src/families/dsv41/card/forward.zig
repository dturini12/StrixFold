//! The decode round with the card, in round.forward's place in Model.verify (api.rounds), and what a rank opens for it at
//! start (Join). Rank 0: the card runs the layers, its iGPU half of the routed experts, rank 1's iGPU the other half, the
//! two halves meeting in the slab. Rank 1: the same launches with the link in the card's place.
//!
//! ORDER of a round, on both ranks: what can be refused is refused first, the same on both; then the conversations' state;
//! then publish. From publish on every waiter counts, so any error raises the host's fault, waits until nothing of the round
//! runs, and ends the pair (error.CollectiveFailed, one log line). There is no way back to round.forward within a run.
//!
//! With CARD off Model.card is null and none of this runs; TF_DS_CARD is the only setting read.
const std = @import("std");
const gpu = @import("gpu");
const api = @import("api.zig");
const cache = @import("cache.zig");
const fill_api = @import("fill_api.zig");
const igpu = @import("igpu.zig");
const state = @import("state.zig");
const prompt = @import("../prompt.zig");
const round = @import("../round.zig");
const engram = @import("../engram.zig");
const engram_aio = @import("../engram_aio.zig");
const rank_cache = @import("../rank_cache.zig");
const fan = @import("../fan.zig");
const model = @import("../model.zig");
const slab = api.slab;
const Side = api.Side;
const In = api.rounds.In;
const Model = model.Model;

comptime {
    api.same(@This(), api.rounds);
}

// ---- the round (api.rounds) ----

pub fn forward(s: *Side, in: *const In) anyerror!void {
    const card = s.card orelse return error.NoCard;
    const d = try prepare(s, in);
    for (0..d.rows) |i| {
        const to = std.mem.bytesAsSlice(u16, s.mem.span(.{ .off = slab.emb_off + i * slab.x_row, .len = slab.x_row }));
        @memcpy(to, s.embed[@as(usize, @intCast(d.id[i])) * slab.hidden ..][0..slab.hidden]);
    }
    publish(s, in, &d);
    queueAll(s, in, card, &d) catch |err| return giveUp(s, in.e.s, .{ .why = .driver }, err);
}

fn queueAll(s: *Side, in: *const In, card: api.Card, d: *const slab.Desc) !void {
    try s.link.begin(d);
    try card.queueRound(d);
    if (s.igpu_graphs) |p| try igpu.Graphs.fromOpaque(p).run(&s.kernels, s.hip, in.e, in.rd, in.ch, d) else try igpu.queue(&s.kernels, s.hip, in.e, in.rd, in.ch, d);
}

/// Rank 1 reads the round's Engram rows, both ranks' columns, and the link takes them to the card: rank 0's drive also
/// has the token tables' slow stretches (7 ms a read for half a minute at a time), and its page cache does not help here.
pub fn follow(s: *Side, in: *const In) anyerror!void {
    const eh = in.eh orelse return error.NoEngramTables;
    const d = try prepare(s, in);
    publish(s, in, &d);
    var at: slab.Fault = .{ .why = .driver };
    followAll(s, in, eh, &d, &at) catch |err| return giveUp(s, in.e.s, at, err);
}

fn followAll(s: *Side, in: *const In, eh: *prompt.EngramHost, d: *const slab.Desc, at: *slab.Fault) !void {
    try s.link.begin(d);
    at.at = .engram;
    const reads = try startReads(eh, in.e.c, in.rows);
    at.at = .none;
    if (s.igpu_graphs) |p| try igpu.Graphs.fromOpaque(p).run(&s.kernels, s.hip, in.e, in.rd, in.ch, d) else try igpu.queue(&s.kernels, s.hip, in.e, in.rd, in.ch, d);
    // nothing above waits for these rows: the link's senders do, by their flags, and then the card's Engram layers
    at.at = .engram;
    for (in.e.c.engram_layers.slice(), 0..) |li, j| {
        at.layer = @intCast(li);
        try land(s, eh, &reads, li, j, d);
    }
}

pub fn settle(s: *Side) anyerror!void {
    var first: ?anyerror = null;
    if (s.card) |c| c.finish() catch |err| {
        first = err;
        s.mem.fail(.host, .{ .why = why(err) }); // (what still waits for the card stops now)
    };
    s.link.finish() catch |err| {
        first = first orelse err;
    };
    if (first == null and !s.mem.failed()) {
        const c = s.card orelse return;
        c.check() catch |err| return lost(s, err);
        if (!s.mem.failed()) return;
    }
    return lost(s, first orelse error.CollectiveFailed);
}

pub fn fullLogits(s: *Side, in: *const In) anyerror!void {
    const c = s.card orelse return;
    const rows = in.rows.ids.len;
    c.logits(rows) catch |err| return lost(s, err);
    try gpu.uploadPinned(in.e.d, in.e.s, in.rd.logits, s.mem.span(.{ .off = slab.logits_off, .len = rows * slab.logits_row }));
}

/// Everything that may refuse the round, before anything of it exists; then the streams HIP still owns go to the card.
fn prepare(s: *Side, in: *const In) !slab.Desc {
    if (s.mem.failed()) return error.CollectiveFailed;
    const rows = in.rows;
    const wins = rows.windows orelse return error.BadRound;
    var at: usize = 0;
    for (wins) |w| {
        if (w.row != at or w.n == 0 or w.n > rows.ids.len - at) return error.BadRound;
        const start = std.math.cast(usize, rows.pos[at]) orelse return error.BadRound;
        if (w.seq.len < start + w.n) return error.ShortSequence;
        at += w.n;
    }
    if (at != rows.ids.len) return error.BadRound;
    for (rows.ids) |id| if (id < 0 or id >= slab.vocab) return error.BadRound;
    var d = try api.describe(s.epoch +% 1, rows, in.head, in.context_cap, in.taps);
    if (d.rows <= slab.max_group_rows) {
        // Default 1-group for <=3 rows on live HIP card (avoids 2x dense read on small rounds; 2-group pipelining wins >=4).
        var single_max: u32 = if (s.igpu_graphs != null) 3 else 0;
        if (std.c.getenv("TF_DS_CARD_GROUPS")) |v| if (v[0] == '1' and v[1] == 0) {
            single_max = slab.max_group_rows;
        };
        if (std.c.getenv("TF_DS_CARD_SINGLE_MAX")) |v| {
            const s_val = std.mem.span(v);
            if (std.fmt.parseInt(u32, s_val, 10)) |parsed| single_max = @min(parsed, slab.max_group_rows) else |_| {}
        }
        if (d.rows <= single_max) {
            d.groups = 1;
            d.start = .{ 0, 0 };
            d.count = .{ d.rows, 0 };
        }
    }
    try state.beforeRound(s, in.e, in.cs, in.rings, &d);
    return d;
}

fn publish(s: *Side, in: *const In, d: *const slab.Desc) void {
    in.rd.r = d.rows;
    in.rd.want = @intCast(d.want);
    in.rd.head = in.head;
    s.epoch = d.epoch;
    s.mem.publish(d.*);
}

/// An Engram layer's first row in the host's buffers: the two layers' reads are in flight together.
fn firstRow(j: usize) usize {
    return j * slab.max_rows;
}

/// Both Engram layers' reads submitted, both ranks' columns (round.engramAhead's, whose halves the ranks read).
fn startReads(eh: *prompt.EngramHost, c: *const @import("../config.zig").Config, rows: round.Rows) ![slab.engram_layers]u64 {
    const aio = eh.aio orelse return error.NoEngramQueue;
    const cols = eh.hi - eh.lo;
    const per = eh.hasher.layers * cols;
    for (rows.windows.?) |w| eh.hasher.hashes(w.seq, @intCast(rows.pos[w.row]), w.n, eh.hashes[w.row * per ..][0 .. w.n * per]);
    const n = rows.ids.len * cols;
    var ids: [slab.engram_layers]u64 = undefined;
    for (c.engram_layers.slice(), &ids, 0..) |li, *id, j| {
        const t = eh.tables.layers.get(li) orelse return error.MissingEngramTable;
        const f0 = firstRow(j) * cols;
        for (0..rows.ids.len) |r| @memcpy(eh.flat[f0 + r * cols ..][0..cols], eh.hashes[(r * eh.hasher.layers + j) * cols ..][0..cols]);
        id.* = try aio.start(t, eh.flat[f0..][0..n], eh.w[f0 * t.row_w ..][0 .. n * t.row_w], eh.s[f0 * t.row_s ..][0 .. n * t.row_s]);
    }
    return ids;
}

/// Layer li's rows in, decoded to bf16 straight into the slab, their flag raised.
fn land(s: *Side, eh: *prompt.EngramHost, reads: *const [slab.engram_layers]u64, li: u16, j: usize, d: *const slab.Desc) !void {
    const t = eh.tables.layers.get(li).?;
    const until = nowNs() + s.mem.at(slab.Head, slab.head_off).wait_ns;
    while (!try eh.aio.?.done(reads[j])) {
        if (s.mem.failed()) return error.CollectiveFailed; // (another writer gave up: its line says why)
        if (nowNs() > until) return error.Timeout;
    }
    const cols = eh.hi - eh.lo;
    const f0 = firstRow(j) * cols;
    const out = std.mem.bytesAsSlice(u16, s.mem.span(.{ .off = slab.engram_off + j * slab.engram_step, .len = d.rows * slab.engram_row }));
    for (0..d.rows * cols) |i| engram.decodeRow(eh.w[(f0 + i) * t.row_w ..][0..t.row_w], eh.s[(f0 + i) * t.row_s ..][0..t.row_s], @alignCast(out[i * t.row_w ..][0..t.row_w]));
    s.mem.raise(slab.flagAt(.engram, 0, j), d.epoch);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

// ---- a failed round ----

pub fn why(err: anyerror) slab.Why {
    return switch (err) {
        error.Timeout => .timeout,
        error.PeerLost => .peer,
        error.Mismatch => .mismatch,
        error.CollectiveFailed => .stopped, // (whoever raised it has its own line)
        error.ReadFailed, error.RowOutOfRange => .data,
        else => .driver,
    };
}

/// A published round that cannot go on: the host's fault ends every wait, then nothing of the round runs any more.
fn giveUp(s: *Side, stream: gpu.Stream, at: slab.Fault, err: anyerror) error{CollectiveFailed} {
    var f = at;
    f.why = why(err);
    s.mem.fail(.host, f);
    if (s.card) |c| c.finish() catch {};
    s.link.finish() catch {};
    gpu.synchronizeFor(stream, 2 * s.mem.at(slab.Head, slab.head_off).wait_ns) catch {};
    return lost(s, err);
}

/// The one line of a failed round: every writer that gave up, what it waited for, the group and the layer.
fn lost(s: *Side, err: anyerror) error{CollectiveFailed} {
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    for (std.enums.values(slab.By)) |b| if (s.mem.fault(b)) |f|
        w.print("; the {s} gave up ({s}) at {s}, group {d}, layer {d}", .{ @tagName(b), std.enums.tagName(slab.Why, f.why) orelse "?", fill_api.slab.atName(f.at), f.group, f.layer }) catch {};
    std.log.warn("dsv41: rank {d}: card round {d} failed: {s}{s}", .{ s.rank, s.epoch, @errorName(err), w.buffered() });
    s.mem.fail(.host, .{ .why = why(err) }); // (no later round starts, whoever failed)
    return error.CollectiveFailed;
}

// ---- the settings ----

/// The environment serve_lib.sh gives both ranks with CARD=1 (lib and weights: rank 0 alone).
pub const Settings = struct {
    port: u16,
    /// The link threads' cores, the second cable's last: on the pair these were the fastest.
    send_cpu: u16,
    recv_cpu: u16,
    send_cpu2: u16,
    recv_cpu2: u16,
    lib: ?[:0]const u8,
    weights: ?[]const u8,
    /// TF_DS_CARD_CHECK=1, a test: each round also on today's path before it, the logits compared (Check). No start script
    /// exports it.
    check: bool,
    /// TF_DS_CARD_PREFILL=1: prompt chunks' layers 0 to 19 on the card too (fill_api.zig).
    prefill: bool = false,
    /// TF_DS_CARD_ROUNDS=0 (with TF_DS_CARD_PREFILL=1): the card reads prompt chunks only. Decode rounds stay the iGPUs' own
    /// (round.forward: Tier S, the recurrent loop and all), on the state a card chunk leaves whole on HIP (fill.zig's AT
    /// THE END); no stream ever becomes the card's (state.zig: only a card round takes one).
    rounds: bool = true,

    /// The handshake's plan text for it: ranks that differ refuse each other, and kept states of the two are apart (the
    /// disk's identity and seed take every token of it).
    pub fn plan(x: ?Settings) []const u8 {
        const v = x orelse return "";
        if (!v.rounds) return " card=1 card_prefill=1 card_rounds=0";
        if (v.prefill) return if (v.check) " card=check card_prefill=1" else " card=1 card_prefill=1";
        return if (v.check) " card=check" else " card=1";
    }

    /// The Round's buffers this configuration needs: with the card round.forward runs in the check mode alone.
    pub fn roundPart(x: ?Settings) round.Part {
        const v = x orelse return .all;
        return if (v.check or !v.rounds) .all else .card;
    }
};

fn env(name: [:0]const u8) ?[:0]const u8 {
    const v = std.mem.span(std.c.getenv(name) orelse return null);
    return if (v.len == 0) null else v;
}

fn flag(name: [:0]const u8) !bool {
    const v = env(name) orelse return false;
    if (std.mem.eql(u8, v, "0")) return false;
    return if (std.mem.eql(u8, v, "1")) true else refused("{s} takes 0 or 1, not {s}", .{ name, v });
}

fn number(name: [:0]const u8) !?u16 {
    const v = env(name) orelse return null;
    return std.fmt.parseInt(u16, v, 10) catch refused("{s} is not a number this takes: {s}", .{ name, v });
}

/// LOOP_PASSES as loop.zig reads it (0 when unset or not a number).
fn loopPasses() usize {
    return std.fmt.parseInt(usize, env("LOOP_PASSES") orelse return 0, 10) catch 0;
}

fn refused(comptime fmt: []const u8, args: anytype) error{BadSetting} {
    std.log.warn("dsv41: CARD=1: " ++ fmt, args);
    return error.BadSetting;
}

/// TF_DS_CARD: null when unset, empty or 0, and then nothing else is read but TF_DS_CARD_PREFILL, which needs it.
pub fn settings(control_port: u16) !?Settings {
    const prefill = try flag("TF_DS_CARD_PREFILL");
    if (!try flag("TF_DS_CARD")) return if (prefill) refused("TF_DS_CARD_PREFILL=1 needs TF_DS_CARD=1", .{}) else null;
    const rounds = if (env("TF_DS_CARD_ROUNDS")) |v| !std.mem.eql(u8, v, "0") else true;
    if (!rounds and !prefill) return refused("TF_DS_CARD_ROUNDS=0 leaves the card nothing to do without TF_DS_CARD_PREFILL=1", .{});
    if (!rounds and try flag("TF_DS_CARD_CHECK")) return refused("TF_DS_CARD_ROUNDS=0 cannot run with TF_DS_CARD_CHECK", .{});
    return .{
        .port = try number("TF_DS_CARD_PORT") orelse control_port +% 32,
        .send_cpu = try number("TF_DS_CARD_SEND_CPU") orelse 2,
        .recv_cpu = try number("TF_DS_CARD_RECV_CPU") orelse 3,
        .send_cpu2 = try number("TF_DS_CARD_SEND_CPU2") orelse 4,
        .recv_cpu2 = try number("TF_DS_CARD_RECV_CPU2") orelse 5,
        .lib = env("TF_DS_CARD_LIB"),
        .weights = env("TF_DS_CARD_WEIGHTS"),
        .check = try flag("TF_DS_CARD_CHECK"),
        .prefill = prefill,
        .rounds = rounds,
    };
}

/// What cannot run with the card, one message each, before the weights load (m: its settings read, nothing opened).
pub fn conflicts(m: *const Model, o: *const model.Options) error{BadSetting}!void {
    const x = m.card_set orelse return;
    if (gpu.backend != .hip or o.world != 2) return refused("only a TP2 pair of HIP builds runs it", .{});
    if (o.round_rows > slab.max_rows) return refused("a round has at most {d} rows, not TF_DS_ROUND_ROWS={d}", .{ slab.max_rows, o.round_rows });
    if (o.streams > api.max_streams) return refused("at most {d} streams, not {d}", .{ api.max_streams, o.streams });
    if (!prompt.replay_floor) return refused("it needs TF_DS_REPLAY_FLOOR=1", .{});
    if (env("TF_DS_EDIT") != null) return refused("the card's weight file has no edits: TF_DS_EDIT must be empty", .{});
    // The card's rounds run the stock 40 layers: with the loop adapter loaded they would answer as LOOP_PASSES=0 does and
    // say nothing (CP-10c: thinking replies of LOOP_PASSES=2 and 0 with CARD=1 had the same bytes).
    if (x.rounds and loopPasses() > 1) {
        const ignore = if (env("TF_DS_CARD_LOOP")) |v| std.mem.eql(u8, v, "ignore") else false;
        if (!ignore) return refused("the card's rounds do not run the recurrent loop yet: LOOP_PASSES must be 0 (TF_DS_CARD_LOOP=ignore serves the stock model's rounds beside it, for tests)", .{});
        std.log.warn("dsv41: CARD=1: TF_DS_CARD_LOOP=ignore: the card's rounds run without the loop adapter, as LOOP_PASSES=0 would", .{});
    }
    const reads_hip = [_]struct { bool, []const u8 }{
        .{ m.head_argmax == .check, "TF_DS_HEAD_ARGMAX=check" },
        .{ m.tile_select == .check, "TF_DS_INDEX_TILE_SELECT=check" },
        .{ m.round_index == .check, "TF_DS_ROUND_INDEX_ROWS=check" },
        .{ m.split_keys == .check, "TF_DS_INDEX_SPLIT_KEYS=check" },
        .{ m.round_engram == .check, "TF_DS_ROUND_ENGRAM_ROWS=check" },
        .{ m.dense_fuse == .check, "TF_DS_DENSE_FUSE=check" },
        .{ m.window_dir != null, "TF_DS_WINDOW_LOGITS" },
        .{ o.phase_timer, "a profile by phase" },
    };
    if (x.rounds) for (reads_hip) |c| if (c[0]) return refused("{s} reads the iGPUs' own rounds, and there are none", .{c[1]});
    if (x.prefill) try prefillConflicts(m, &x);
    if (o.open_link == null or x.prefill and o.open_fill_link == null) return refused("this build has no card link", .{});
    if (o.rank != 0) return;
    if (o.open_card == null or x.prefill and o.open_fill_card == null) return refused("this build has no card kernels (zig build native-hip -Dcard-nvcc=..)", .{});
    if (x.lib == null or x.weights == null) return refused("TF_DS_CARD_LIB and TF_DS_CARD_WEIGHTS must name libcuda and the card's weight file", .{});
    if (o.engram_dir == null) return refused("rank 0 needs the Engram tables (TF_DS_ENGRAM)", .{});
}

/// What TF_DS_CARD_PREFILL=1 cannot run with, beyond the card's own list (which has the profile by phase and the window's
/// logits). In the order that names a wrong setting first.
fn prefillConflicts(m: *const Model, x: *const Settings) error{BadSetting}!void {
    if (x.check) return refused("TF_DS_CARD_PREFILL=1 cannot run with TF_DS_CARD_CHECK", .{});
    if (m.index_rows == .check) return refused("TF_DS_CARD_PREFILL=1 cannot run with TF_DS_PREFILL_INDEX_ROWS=check, which reads the iGPUs' own prompt chunks", .{});
    if (m.prefill_chunk > fill_api.slab.max_rows) return refused("TF_DS_CARD_PREFILL=1 takes prompt chunks of {d} rows, not TF_DS_PREFILL_CHUNK_ROWS={d}", .{ fill_api.slab.max_rows, m.prefill_chunk });
    if (!fill_api.built) return refused("TF_DS_CARD_PREFILL=1 is not built yet", .{});
}

// ---- a rank's part, from Model.open to Model.close ----

pub const Join = struct {
    side: Side,
    pinned: gpu.HostBuffer, // the slab, registered with HIP
    eh: prompt.EngramHost = undefined, // rank 0: both ranks' columns
    aio: ?*engram_aio.Aio = null, // and their queue
    map: []align(std.heap.page_size_min) const u8 = &.{}, // rank 0: the cache file's pages that hold the embedding
    check: ?Check = null,
    /// A round is queued and settle has not run.
    live: bool = false,
    published: bool = false, // the round of the verify in hand, or the last one
    hung: bool = false,

    /// The last step of Model.open, on both ranks at once: rank 1 waits for rank 0's word that the card is open. A rank 0
    /// that fails closes the control link, which ends that wait at once.
    pub fn open(m: *Model, o: *const model.Options, x: *const Settings) !*Join {
        if (gpu.backend != .hip) return error.NoCard;
        for (m.w.layers) |l| if (l.shared) |sh| if (sh.w2.dense != 0) return refused("layer {d} has a dense shared expert, which the card has no kernel for", .{l.idx});
        const c = &m.cfg;
        const gpa = m.gpa;
        const limits = try @import("../tcp_coll.zig").settingsFromEnv(o.port);
        const j = try gpa.create(Join);
        errdefer gpa.destroy(j);
        var mem = try api.Slab.map();
        errdefer mem.unmap();
        mem.init(o.rank, limits.gpu_wait_ns);
        j.* = .{ .side = undefined, .pinned = gpu.HostBuffer.register(m.ctx.d, mem.mem) catch |err| {
            std.log.warn("dsv41: CARD=1: HIP does not register {d} MiB of host memory ({s}): is the memlock limit unlimited?", .{ slab.bytes >> 20, @errorName(err) });
            return err;
        } };
        errdefer j.pinned.free();
        j.side = .{ .gpa = gpa, .rank = o.rank, .mem = mem, .hip = try j.pinned.device(), .kernels = try igpu.load(m.kit), .link = undefined, .card = null };
        const graphs_off = (if (std.c.getenv("TF_DS_CARD_GRAPHS")) |v| v[0] == '0' and v[1] == 0 else false) or
            (if (std.c.getenv("TF_DS_CARD_IGPU_GRAPHS")) |v| v[0] == '0' and v[1] == 0 else false);
        if (!graphs_off) {
            const ig = try gpa.create(igpu.Graphs);
            ig.* = igpu.Graphs.init(gpa);
            j.side.igpu_graphs = ig;
        }
        errdefer if (j.side.igpu_graphs) |p| {
            const ig = igpu.Graphs.fromOpaque(p);
            ig.deinit();
            gpa.destroy(ig);
            j.side.igpu_graphs = null;
        };

        const control = m.fan.links[0] orelse return error.NoControlLink;
        const name = try rank_cache.find(gpa, m.io, m.cache_dir, o.rank, o.world);
        defer gpa.free(name);
        var why_not: cache.Why = .{};
        const print = cache.fingerprint(gpa, m.io, m.cache_file, &m.ix, @intCast(o.rank), .of(c.*), &why_not) catch |err| {
            std.log.warn("dsv41: CARD=1: rank {d}'s cache cannot be compared with the card's file ({s}): {s}", .{ o.rank, @errorName(err), why_not.text() });
            return err;
        };
        const own: Source = .{ .key = try cache.sourceKey(name, @intCast(o.rank)), .print = std.mem.toBytes(print) };
        if (o.rank != 0) try control.send(std.mem.asBytes(&own));
        errdefer j.closeRank0();
        if (o.rank == 0) {
            var theirs: Source = undefined;
            try peerFrame(control, std.mem.asBytes(&theirs), "rank 1's cache key", fan.link_wait_s);
            try j.mapEmbedding(m);
            j.side.card = try o.open_card.?(gpa, m.io, mem, &.{
                .lib = x.lib.?,
                .weights = x.weights.?,
                .key = try std.mem.concat(m.host.allocator(), u8, &.{ &own.key, &theirs.key }),
                .streams = m.streams,
                .pool = m.pool_cap,
                .context = m.context_cap,
                .tables = m.kit_dir,
                .print = print,
                .print1 = std.mem.bytesToValue(u64, &theirs.print),
            });
        } else {
            const eh = &(m.eh orelse return error.NoEngramTables);
            j.eh = try prompt.EngramHost.init(m.host.allocator(), c, eh.hasher, eh.tables, eh.pool, 0, 1, slab.engram_layers * slab.max_rows);
            for (c.engram_layers.slice()) |li| {
                const t = eh.tables.layers.get(li) orelse return error.MissingEngramTable;
                if ((j.eh.hi - j.eh.lo) * t.row_w != slab.engram_k) return error.EngramShape;
            }
            // two layers of 2 x 24 reads a row
            j.aio = try engram_aio.Aio.init(gpa, m.io, 2048);
            j.eh.aio = j.aio;
        }
        errdefer if (j.side.card) |k| k.close();
        // after the card: its start checks run rounds of their own in the slab
        var word = card_open;
        if (o.rank == 0) try control.send(&word) else {
            try peerFrame(control, &word, "rank 0's card", fan.link_wait_s);
            if (!std.mem.eql(u8, &word, &card_open)) return error.Mismatch;
        }
        const identity = try std.fmt.allocPrint(m.host.allocator(), "kit_sha256={s} {s}", .{ m.kit.manifest_sha256, m.plan_text });
        j.side.link = try o.open_link.?(gpa, m.io, mem, &.{ .rank = o.rank, .ip = o.master, .ip2 = limits.stripe, .port = x.port, .identity = identity, .progress_ns = limits.opt.progress_ns, .send_cpu = x.send_cpu, .recv_cpu = x.recv_cpu, .send_cpu2 = x.send_cpu2, .recv_cpu2 = x.recv_cpu2 });
        errdefer j.side.link.close();
        if (x.check) {
            j.check = .{ .hip = if (o.rank == 0) try gpa.alloc(f32, slab.max_rows * slab.vocab) else &.{} };
            std.log.warn("dsv41: TF_DS_CARD_CHECK=1: a test: every round runs twice, on the iGPUs and then on the card", .{});
        }
        std.log.info("dsv41: CARD=1: rank {d}'s {s} with the card, link on port {d}, waits end after {d} s", .{ o.rank, if (x.rounds) "decode rounds run" else "prompt chunks alone run (TF_DS_CARD_ROUNDS=0: the rounds are the iGPUs' own)", x.port, limits.gpu_wait_ns / std.time.ns_per_s });
        return j;
    }

    /// Model.close, its stream idle.
    pub fn close(j: *Join) void {
        const gpa = j.side.gpa;
        if (j.live) settle(&j.side) catch {}; // (stop raised the fault)
        if (j.check) |*x| x.deinit(gpa);
        if (j.side.igpu_graphs) |p| {
            const ig = igpu.Graphs.fromOpaque(p);
            std.log.info("dsv41: card igpu graphs (rank {d}): captured={d} replayed={d} kept={d}", .{ j.side.rank, ig.captured, ig.replayed, ig.map.count() });
            ig.deinit();
            gpa.destroy(ig);
            j.side.igpu_graphs = null;
        }
        j.side.link.close();
        if (j.side.card) |k| k.close();
        j.closeRank0();
        j.pinned.free();
        j.side.mem.unmap();
        gpa.destroy(j);
    }

    /// After a failure (Model.contextFailed): this rank's stream does not come to its end, so nothing may wait for it.
    /// The failed move or round has waited its whole limit already.
    pub fn stuck(j: *Join, stream: gpu.Stream) bool {
        if (!j.side.mem.failed()) return false;
        if (!j.hung) gpu.synchronizeFor(stream, std.time.ns_per_s) catch {
            j.hung = true;
        };
        return j.hung;
    }

    fn closeRank0(j: *Join) void {
        if (j.aio) |a| a.deinit();
        if (j.map.len > 0) std.posix.munmap(j.map);
    }

    /// The token embedding in rank 0's cache file, read ahead (the kernel may drop its pages again).
    fn mapEmbedding(j: *Join, m: *const Model) !void {
        const e = m.ix.get("embed.weight|None") orelse return error.NoEmbedding;
        if (e.dtype != .bf16 or e.dim(0) != slab.vocab or e.dim(1) != slab.hidden or e.bytes != slab.vocab * slab.x_row) return error.BadEmbedding;
        const from = std.mem.alignBackward(u64, e.offset, std.heap.page_size_min);
        const skip: usize = @intCast(e.offset - from);
        j.map = try std.posix.mmap(null, skip + e.bytes, .{ .READ = true }, .{ .TYPE = .PRIVATE, .POPULATE = true }, m.cache_file.handle, from);
        j.side.embed = @alignCast(std.mem.bytesAsSlice(u16, j.map[skip..]));
    }

    fn inputs(j: *Join, m: *Model, rows: round.Rows) In {
        return .{ .e = &m.eng, .rd = &m.rd, .ch = &m.ch, .cs = &m.caches, .rings = m.rings, .rows = rows, .head = m.rd.head, .context_cap = m.context_cap, .eh = if (j.side.rank == 1) &j.eh else null, .taps = m.dr != null };
    }

    /// In round.forward's place: the round queued.
    pub fn queue(j: *Join, m: *Model, rows: round.Rows) !void {
        j.published = false;
        const in = j.inputs(m, rows);
        if (j.check) |*x| try x.before(&j.side, m, &in);
        try if (j.side.rank == 0) forward(&j.side, &in) else follow(&j.side, &in);
        j.live = true;
        j.published = true;
    }

    /// Once the engine's stream has passed the round, before any result is read.
    pub fn finish(j: *Join, m: *Model, rows: round.Rows) !void {
        j.live = false;
        try settle(&j.side);
        if (j.check) |*x| try x.after(&j.side, m, rows);
    }

    /// verify's error: from publish on it ends the pair, whatever it was (the drafter's rings may be half written, and the
    /// other rank does not know). The fault goes first, so that what the round still waits for ends by itself.
    pub fn verifyFailed(j: *Join, m: *Model, err: anyerror) anyerror {
        if (!j.published or err == error.CollectiveFailed and j.side.mem.failed() and !j.live) return err;
        if (!j.live) return lost(&j.side, err);
        j.live = false;
        return giveUp(&j.side, m.stream, .{ .why = .driver }, err);
    }

    /// Model.close's first step, before it waits for the stream.
    pub fn stop(j: *Join) void {
        if (j.live) j.side.mem.fail(.host, .{ .why = .closed });
    }

    /// In Model.fullHeadGather's place: rank 0's full logits on the device and on the host.
    pub fn logits(j: *Join, m: *Model, rows: round.Rows) !void {
        if (j.side.card == null) return;
        const in = j.inputs(m, rows);
        try fullLogits(&j.side, &in);
        try m.stream.synchronize();
        @memcpy(std.mem.sliceAsBytes(m.logits[0 .. rows.ids.len * slab.vocab]), j.side.mem.span(.{ .off = slab.logits_off, .len = rows.ids.len * slab.logits_row }));
    }
};

/// Rank 1's first frame: its cache, for the card's file, which was made from both ranks'.
const Source = extern struct { key: [20]u8, print: [8]u8 };

/// Rank 0's frame to rank 1 once the card is open.
const card_open = "card open".*;

/// The peer's next frame on the control link, while the ranks open: exactly out.len bytes, the whole of it within limit_s.
pub fn peerFrame(l: @import("../link.zig").Link, out: []u8, what: []const u8, limit_s: u32) !void {
    const until = nowNs() + @as(u64, limit_s) * std.time.ns_per_s;
    var len: [4]u8 = undefined;
    for ([_][]u8{ &len, out }, 0..) |part, k| {
        if (k == 1 and std.mem.readInt(u32, &len, .little) != out.len) return error.Mismatch;
        var got: usize = 0;
        while (got < part.len) {
            const n = std.c.recv(l.fd, part.ptr + got, part.len - got, std.c.MSG.DONTWAIT);
            if (n > 0) {
                got += @intCast(n);
                continue;
            }
            if (n == 0 or switch (std.c.errno(n)) {
                .AGAIN, .INTR => false,
                else => true,
            }) {
                std.log.warn("dsv41: CARD=1: the other rank ended while this one waited for {s}: its log says why", .{what});
                return error.PeerDown;
            }
            const now = nowNs();
            if (now >= until) {
                std.log.warn("dsv41: CARD=1: waited {d} s for {s}", .{ limit_s, what });
                return error.Timeout;
            }
            var p = [1]std.c.pollfd{.{ .fd = l.fd, .events = std.c.POLL.IN, .revents = 0 }};
            _ = std.c.poll(&p, 1, @intCast((until - now) / std.time.ns_per_ms + 1));
        }
    }
}

/// TF_DS_CARD_CHECK: a round on today's path from the card's own state, then the card's, and rank 0 compares their
/// logits. HIP goes first, so that the buffers keep the card's results; its rows past the round's start are rewritten
/// whenever the card's state comes back (Slot.hip_to stays at the start).
const Check = struct {
    hip: []f32,
    rounds: u32 = 0,
    past: u32 = 0,

    /// 4 x the distance of the exact answer from production's in the captured rounds (tools/dsv41-cuda/chain/capture.py: at
    /// most 9.6e-3), and a flipped token's lead at most twice the largest change seen there (0.25).
    const most_nrmse = 4 * 9.6e-3;
    const most_lead = 2 * 0.25;

    fn deinit(x: *Check, gpa: std.mem.Allocator) void {
        if (x.hip.len > 0) std.log.info("dsv41: TF_DS_CARD_CHECK: {d} of {d} rounds past the bounds", .{ x.past, x.rounds });
        gpa.free(x.hip);
    }

    fn before(x: *Check, s: *Side, m: *Model, in: *const In) !void {
        _ = try prepare(s, in);
        for (in.rows.windows.?) |w| try state.beforeSave(s, in.e, in.cs, in.rings, @intCast(if (in.rows.slots) |v| v[w.row] else 0), if (s.rank == 0) @intCast(in.rows.pos[w.row]) else 0);
        in.rd.head = .full;
        defer in.rd.head = in.head;
        try round.forward(in.e, in.rd, in.ch, in.cs, in.rings, if (m.eh) |*eh| eh else null, &.{}, in.rows, in.context_cap, null, null);
        try m.stream.synchronize();
        try m.coll.check();
        if (s.rank == 0) try gpu.copyD2H(in.e.d, std.mem.sliceAsBytes(x.hip[0 .. in.rows.ids.len * slab.vocab]), in.rd.logits);
    }

    fn after(x: *Check, s: *Side, m: *Model, rows: round.Rows) !void {
        const c = s.card orelse return;
        const n = rows.ids.len;
        c.logits(n) catch |err| return lost(s, err);
        x.compare(@alignCast(std.mem.bytesAsSlice(f32, s.mem.span(.{ .off = slab.logits_off, .len = n * slab.logits_row }))), n, s.epoch, m.rd.head);
    }

    fn compare(x: *Check, card: []const f32, n: usize, epoch: u32, head: round.HeadMode) void {
        var worst: f64 = 0;
        var flips: usize = 0;
        var bad: usize = 0;
        for (0..n) |r| {
            const v = measure(x.hip[r * slab.vocab ..][0..slab.vocab], card[r * slab.vocab ..][0..slab.vocab]);
            worst = @max(worst, v.nrmse);
            flips += @intFromBool(v.flip);
            bad += @intFromBool(!(v.nrmse <= most_nrmse) or !(v.lead <= most_lead)); // (a NaN is past them)
        }
        x.rounds += 1;
        x.past += @intFromBool(bad > 0);
        std.log.info("dsv41: TF_DS_CARD_CHECK: round {d} ({s}, {d} rows): {s}, {d} rows past the bounds; logits differ by {e:.2} at most, {d} other first tokens", .{ epoch, @tagName(head), n, if (bad == 0) "GOOD" else "BAD", bad, worst, flips });
    }

    /// nrmse: |card - hip| / |hip|. lead: hip's logit of its own first token over that of the card's.
    fn measure(hip: []const f32, card: []const f32) struct { nrmse: f64, lead: f64, flip: bool } {
        var d2: f64 = 0;
        var h2: f64 = 0;
        var a: usize = 0;
        var b: usize = 0;
        for (hip, card, 0..) |h, k, i| {
            const diff = @as(f64, k) - h;
            d2 += diff * diff;
            h2 += @as(f64, h) * h;
            if (h > hip[a]) a = i;
            if (k > card[b]) b = i;
        }
        return .{ .nrmse = @sqrt(d2 / h2), .lead = @as(f64, hip[a]) - hip[b], .flip = a != b };
    }
};

test "the check's measure: a small change passes, a flip counts by production's lead, a NaN is past the bounds" {
    const hip = [_]f32{ 1, 10, 9.9, -3 };
    const near = Check.measure(&hip, &.{ 1, 9.85, 9.9, -3 });
    try std.testing.expect(near.flip and near.nrmse < Check.most_nrmse and near.lead < Check.most_lead);
    const far = Check.measure(&hip, &.{ 11, 10, 9.9, -3 });
    try std.testing.expect(far.flip and far.lead == 9 and far.nrmse > Check.most_nrmse);
    try std.testing.expect(!(Check.measure(&hip, &.{ std.math.nan(f32), 10, 9.9, -3 }).nrmse <= Check.most_nrmse));
}
