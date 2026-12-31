//! Prompt chunks with the card in the engine: what Model holds (Model.card_fill; null with TF_DS_CARD_PREFILL off, and then
//! nothing of this runs) and what model.zig and lanes.zig call. fill_api.zig has the parts and the ORDER of a chunk; this is
//! the program that runs it, the same on both ranks but for the card, which rank 0 has.
//!
//! WHICH CHUNKS. Rank 0 decides (eligible), and the frame's kind tells rank 1, which checks the same numbers again
//! (fill_slab.describe): 1,024 to 2,048 rows from an even position, at most the window's 128 of them for the decoder, no
//! picture in the prompt, no cut-in. Every other chunk is fillChunk's, before or after one of these in the same prompt.
//!
//! THREADS. The engine's thread makes every driver and link call. One thread a chunk (Feed) copies the embedding rows and the
//! Engram rows into the slab as they are read and raises their flags: it touches host memory only. So the launches of the
//! whole chunk are queued at once, and neither a full queue nor a late read can hold up the other.
//!
//! WAITS. A take that waits holds the whole integrated GPU: no other stream's kernel runs until the wait ends. So nothing a
//! take waits for may need that GPU, or lie behind the take on its stream:
//!   - the card's xf needs the state (lend: over before publish), the embedding and Engram rows (Feed and the link: CPU), and
//!     the partials of the layer before, whose gives are queued on both ranks before the take that needs them;
//!   - what the ranks' iGPUs still owe each other when a chunk starts (the gathers of a HIP chunk's layers or of layers 20 to 39)
//!     is earlier on the same streams: the takes start after it, and a gather's other half is the CPU's;
//!   - the decoder's gathers and HIP's side of mirror are behind the chunk's last take; mirror ends with the stream idle, so
//!     another chunk, a round, a saved state or the disk begins with no take left.
//!
//! AT THE END of run the card and the link are idle, HIP's state of the stream is whole on both ranks (fill_state.zig), and the
//! engine's stream has passed all that touches the slab; only layers 20 to 39 may still run, as after fillChunk.
//!
//! A FAULT. Whoever gives up writes it in the fill slab, where every wait of the chunk sees it. The host then carries it to
//! the rounds' slab (no round starts after it, Model.contextFailed looks there), waits until nothing runs, within the
//! limits (an Engram read that does not end is left behind, and then nothing is freed), logs one line and returns error.CollectiveFailed, which ends the pair.
const std = @import("std");
const gpu = @import("gpu");
const api = @import("fill_api.zig");
const base_api = @import("api.zig");
const state = @import("fill_state.zig");
const rounds = @import("forward.zig");
const prompt = @import("../prompt.zig");
const engram_prefetch = @import("../engram_prefetch.zig");
const fan = @import("../fan.zig");
const model = @import("../model.zig");
const igpu = @import("fill_igpu.zig");

const HotMapFile = struct {
    const experts: usize = 384;
    const layers: usize = 40;
    const header_bytes: usize = 64;
    const table_bytes: usize = layers * experts * 2;
    const DropHot = extern struct {
        pick: u64,
        wts: u64,
        hot: u64,
        rows: u32,
        max_hot: u32,
    };

    fn parseHeader(buf: []const u8) !struct { pack_id: u64 } {
        if (buf.len < header_bytes) return error.BadHotMap;
        if (!std.mem.eql(u8, buf[0..8], "TFP5M301")) return error.BadHotMap;
        const l = std.mem.readInt(u32, buf[12..16], .little);
        const e = std.mem.readInt(u32, buf[16..20], .little);
        if (l != layers or e != experts) return error.BadHotMap;
        return .{ .pack_id = std.mem.readInt(u64, buf[24..32], .little) };
    }

    fn countHot(table: []const u8) !usize {
        if (table.len != table_bytes) return error.BadHotMap;
        var n: usize = 0;
        var i: usize = 0;
        while (i < table.len) : (i += 2) {
            const v = std.mem.readInt(i16, table[i..][0..2], .little);
            if (v >= 1) n += 1;
        }
        return n;
    }
};
const slab = api.slab;
const Chunk = api.Chunk;
const Model = model.Model;

pub const Join = struct {
    side: api.Side,
    pinned: gpu.HostBuffer = undefined, // the slab, registered with HIP
    feed: Feed = .{},
    fill_hot_drop_shared: bool = false,
    fill_hot_max: u32 = 6,
    fill_hot_map: ?gpu.DeviceBuffer = null,
    fill_drop_hot: ?gpu.Function = null,

    /// In Model.open after card_rounds.Join.open (m.card is there), on both ranks at once: rank 1 waits for rank 0's word
    /// that the card has the prompt kernels and their memory.
    pub fn open(m: *Model, o: *const model.Options) !*Join {
        if (gpu.backend != .hip) return error.NoCard;
        const rd = m.card orelse return error.NoCard;
        const eh = if (m.eh) |*x| x else return refused("it needs the Engram tables on both ranks", .{});
        for (m.cfg.engram_layers.slice()) |li| if ((eh.hi - eh.lo) * (eh.tables.layers.get(li) orelse return error.MissingEngramTable).row_w != slab.eg_k) return error.EngramShape;
        if (m.ch.cap < slab.part_rows) return refused("a part has {d} rows, the prompt's buffers {d}", .{ slab.part_rows, m.ch.cap });
        if (m.cfg.layers != 2 * slab.layers) return refused("the model has {d} layers", .{m.cfg.layers});
        const gpa = m.gpa;
        const j = try gpa.create(Join);
        errdefer gpa.destroy(j);
        var mem = try api.Fill.map(o.rank);
        errdefer mem.unmap();
        const wait_ns = rd.side.mem.at(slab_head, slab.head_off).wait_ns;
        mem.init(o.rank, wait_ns);
        j.* = .{ .side = undefined, .pinned = gpu.HostBuffer.register(m.ctx.d, mem.s.mem) catch |err| {
            std.log.warn("dsv41: CARD_PREFILL=1: HIP does not register {d} MiB of host memory ({s}): is the memlock limit unlimited?", .{ mem.s.mem.len >> 20, @errorName(err) });
            return err;
        } };
        errdefer j.pinned.free();
        j.side = .{ .base = &rd.side, .mem = mem, .hip = try j.pinned.device(), .kernels = try igpu.load(m.kit), .link = undefined, .card = null };
        const control = m.fan.links[0] orelse return error.NoControlLink;
        var word = card_open;
        if (o.rank == 0) {
            j.side.card = try (o.open_fill_card orelse return error.NoCard)(gpa, m.io, rd.side.card orelse return error.NoCard, mem);
            errdefer j.side.card.?.close();
            try control.send(&word);
        } else {
            try rounds.peerFrame(control, &word, "rank 0's prompt kernels on the card", fan.link_wait_s);
            if (!std.mem.eql(u8, &word, &card_open)) return error.Mismatch;
        }
        errdefer if (j.side.card) |k| k.close();
        j.side.link = try (o.open_fill_link orelse return error.NoCard)(rd.side.link, mem);
        if (comptime gpu.backend == .hip) {
            if (std.c.getenv("TF_DS_CARD_FILL_HOT")) |fv| {
                const sv = std.mem.span(fv);
                if (std.mem.eql(u8, sv, "shared")) {
                    j.fill_hot_drop_shared = true;
                    j.fill_hot_max = 0;
                    var zeros: [HotMapFile.experts * 2]u8 = @splat(0);
                    j.fill_hot_map = try gpu.DeviceBuffer.fromHost(m.ctx.d, &zeros);
                    j.fill_drop_hot = (try gpu.Kernel("card.fill_drop_hot", HotMapFile.DropHot).bind(m.kit, &.{})).f;
                    std.log.info("dsv41: CARD_PREFILL=1: rank {d}: TF_DS_CARD_FILL_HOT=shared (iGPUs drop shared expert; card runs it)", .{o.rank});
                } else if (std.mem.eql(u8, sv, "1") or std.mem.eql(u8, sv, "all")) {
                    j.fill_hot_drop_shared = true;
                    if (std.c.getenv("TF_DS_CARD_FILL_MAX_HOT")) |mv| {
                        j.fill_hot_max = std.math.clamp(std.fmt.parseInt(u32, std.mem.span(mv), 10) catch 6, 1, 6);
                    }
                    if (std.c.getenv("TF_DS_CARD_HOT_MAP")) |mp| {
                        const fd = std.c.open(mp, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
                        if (fd < 0) return refused("TF_DS_CARD_HOT_MAP cannot open {s}", .{std.mem.span(mp)});
                        defer _ = std.c.close(fd);
                        var bytes: [HotMapFile.header_bytes + HotMapFile.table_bytes]u8 = undefined;
                        var got: usize = 0;
                        while (got < bytes.len) {
                            const rc = std.c.read(fd, bytes[got..].ptr, bytes.len - got);
                            if (rc <= 0) return refused("TF_DS_CARD_HOT_MAP truncated", .{});
                            got += @intCast(rc);
                        }
                        const head = HotMapFile.parseHeader(bytes[0..HotMapFile.header_bytes]) catch return refused("TF_DS_CARD_HOT_MAP bad header", .{});
                        const table = bytes[HotMapFile.header_bytes..];
                        const n_hot = HotMapFile.countHot(table) catch return refused("TF_DS_CARD_HOT_MAP bad table", .{});
                        j.fill_hot_map = try gpu.DeviceBuffer.fromHost(m.ctx.d, table);
                        j.fill_drop_hot = (try gpu.Kernel("card.fill_drop_hot", HotMapFile.DropHot).bind(m.kit, &.{})).f;
                        std.log.info("dsv41: CARD_PREFILL=1: rank {d}: TF_DS_CARD_FILL_HOT=all pack {x:0>16} ({d} hot experts, max_hot={d})", .{ o.rank, head.pack_id, n_hot, j.fill_hot_max });
                    } else {
                        std.log.warn("dsv41: CARD_PREFILL=1: rank {d}: TF_DS_CARD_FILL_HOT={s} without TF_DS_CARD_HOT_MAP; shared-only", .{ o.rank, sv });
                    }
                }
            }
        }
        std.log.info("dsv41: CARD_PREFILL=1: rank {d}: layers 0 to {d} of prompt chunks of {d} rows and more run on the card, {d} MiB of host memory, waits end after {d} s", .{ o.rank, slab.layers - 1, slab.min_rows, mem.s.mem.len >> 20, wait_ns / std.time.ns_per_s });
        return j;
    }

    /// In Model.close before m.card's, the stream idle.
    pub fn close(j: *Join) void {
        const gpa = j.side.base.gpa;
        if (j.side.card) |k| k.close();
        if (j.fill_hot_map) |*b| b.free();
        j.pinned.free();
        j.side.mem.unmap();
        gpa.destroy(j);
    }

    /// Rank 0, for each chunk (Lanes.chunkBegin): whether it goes to the card; the frame's kind tells rank 1, which refuses a
    /// chunk that does not fit. plain: the prompt has no image rows and the pass is no cut-in.
    pub fn eligible(_: *const Join, start: usize, n: usize, replay: usize, plain: bool) bool {
        return slab.fits(start, n, replay, plain);
    }

    /// In Model.fillChunk's place, with its arguments and its result: the whole chunk, layers 20 to 39 on HIP included.
    /// pre_read orders the iGPUs' own Engram gathers, of which a card chunk has none.
    pub fn run(j: *Join, m: *Model, seq: []const i32, start: usize, n: usize, replay: usize, _: bool) !bool {
        return j.runWith(Hip, m, seq, start, n, replay);
    }

    /// H: the iGPU's steps and the state's moves (Hip; a test's recorder).
    pub fn runWith(j: *Join, comptime H: type, m: *Model, seq: []const i32, start: usize, n: usize, replay: usize) !bool {
        const s = &j.side;
        // what can be refused, the same on both ranks; nothing has changed yet
        const base = m.caches.cap - m.view.cap; // (Caches.view)
        if (seq.len != start + n or m.ch.spans.len != 0 or start + n > m.view.cap) return error.BadChunk;
        for (seq[start..]) |id| if (id < 0 or id >= slab_base.vocab) return error.BadChunk;
        const eh = if (m.eh) |*x| x else return error.NoEngramTables;
        var c = try slab.describe(m.fill_slot, base, start, n, replay);
        if (s.mem.s.failed() or s.base.mem.failed()) return lost(s, error.CollectiveFailed);

        const prof = fillProfOn();
        const t0 = if (prof) std.Io.Timestamp.now(m.io, .awake).nanoseconds else 0;
        try m.coll.configureProducerPoll(n);
        try H.lend(j, m, base, start);
        const t_lend = if (prof) std.Io.Timestamp.now(m.io, .awake).nanoseconds else 0;
        s.epoch +%= 1;
        c.epoch = s.epoch;
        s.mem.publish(c);
        return j.published(H, m, eh, seq, &c, prof, t0, t_lend) catch |err| return j.giveUp(m, err);
    }

    fn fillProfOn() bool {
        const S = struct {
            var v: ?bool = null;
        };
        if (S.v == null) S.v = if (std.c.getenv("TF_DS_CARD_FILL_PROFILE")) |x| std.mem.eql(u8, std.mem.span(x), "1") else false;
        return S.v.?;
    }

    fn published(j: *Join, comptime H: type, m: *Model, eh: *prompt.EngramHost, seq: []const i32, c: *const Chunk, prof: bool, t0: i96, t_lend: i96) !bool {
        const s = &j.side;
        var sh: prompt.Shared = .{};
        try s.link.begin(c);
        if (s.card) |k| try k.begin(c);
        j.feed.start(s, m, eh, seq, c);
        var watch: Watch = .{ .s = s, .c = c.*, .io = m.io };
        if (prof) watch.start();
        defer if (prof) watch.report();

        // the iGPU's stream: every wait in it ends by the card, the link's threads and the feed, none by what is queued behind
        const ch = &m.ch;
        ch.pending = false;
        for (0..slab.layers) |l| for (0..c.parts) |p| {
            part(ch, c, p);
            try H.take(j, m, c, p, l);
            try H.moe(j, m, l);
            try H.give(j, m, c, p, l);
        };
        for (0..c.parts) |p| {
            part(ch, c, p);
            try H.take(j, m, c, p, slab.layers);
            try H.keyStore(m, &sh);
        }
        const decoder = c.back_count > 0;
        if (decoder) {
            // the chunk is now its rows from `replay` on, as prompt.replayCut leaves it
            ch.start = @intCast(c.start + c.back_first);
            ch.n = c.back_count;
            try H.back(j, m, c);
            // layer 20's attention needs nothing of the mirror (pool 20 and ring 20 only): it runs beside it
            try H.attention(m, &sh, slab.layers, @intCast(c.replay));
        }

        // the card and the link done, then HIP's state of the encoder; its last wait passes the last take, give and back
        // (in this order: after a wait that failed the card's rows may be torn, and only these checks keep them from use)
        try s.link.finish();
        if (s.card) |k| {
            try k.finish();
            try k.check();
        }
        try j.feed.join(m.io, j.limit());
        if (s.mem.s.failed()) return error.CollectiveFailed;
        const t_enc = if (prof) std.Io.Timestamp.now(m.io, .awake).nanoseconds else 0;
        try H.mirror(j, m, @intCast(c.base), @intCast(c.start), @intCast(c.start + c.rows));
        if (s.mem.s.failed()) return error.CollectiveFailed; // (the iGPU's own line: its kernels are done now)
        const t_mir = if (prof) std.Io.Timestamp.now(m.io, .awake).nanoseconds else 0;
        j.feed.next(m, eh, seq, c);
        if (!decoder) {
            if (prof) {
                std.log.info("dsv41: fill_profile: rank {d} rows={d} parts={d} start={d} back=0: lend={d:.1}ms enc={d:.1}ms mirror={d:.1}ms total={d:.1}ms", .{
                    s.base.rank, c.rows, c.parts, c.start,
                    @as(f64, @floatFromInt(t_lend - t0)) / 1e6,
                    @as(f64, @floatFromInt(t_enc - t_lend)) / 1e6,
                    @as(f64, @floatFromInt(t_mir - t_enc)) / 1e6,
                    @as(f64, @floatFromInt(t_mir - t0)) / 1e6,
                });
            }
            return false;
        }
        for (slab.layers..2 * slab.layers) |l| {
            if (l > slab.layers) try H.attention(m, &sh, l, @intCast(c.replay));
            try H.ffn(m, l);
        }
        try H.head(m, seq);
        if (prof) {
            m.stream.synchronize() catch {};
            const t_dec = std.Io.Timestamp.now(m.io, .awake).nanoseconds;
            std.log.info("dsv41: fill_profile: rank {d} rows={d} parts={d} start={d} back={d}: lend={d:.1}ms enc={d:.1}ms mirror={d:.1}ms dec20_39={d:.1}ms total={d:.1}ms", .{
                s.base.rank, c.rows, c.parts, c.start, c.back_count,
                @as(f64, @floatFromInt(t_lend - t0)) / 1e6,
                @as(f64, @floatFromInt(t_enc - t_lend)) / 1e6,
                @as(f64, @floatFromInt(t_mir - t_enc)) / 1e6,
                @as(f64, @floatFromInt(t_dec - t_mir)) / 1e6,
                @as(f64, @floatFromInt(t_dec - t0)) / 1e6,
            });
        }
        return true;
    }

    fn part(ch: *prompt.Chunk, c: *const Chunk, p: usize) void {
        const r = c.part(p);
        ch.start = @intCast(c.start + r.first);
        ch.n = r.n;
    }

    /// Both ranks, before a pause's rounds (fill_pause): nothing of a chunk runs any more on the card, the link or this rank's
    /// stream. run leaves nothing on the card or the link, and its caller synchronizes the stream next.
    pub fn settle(j: *Join, _: *Model) !void {
        std.debug.assert(j.feed.thread == null);
        if (j.side.mem.s.failed()) return error.CollectiveFailed;
    }

    /// Model.fillBegin (a new prompt, a resumed pass) and whatever else writes a slot's encoder rows on HIP.
    pub fn forget(j: *Join, slot: usize) void {
        state.forget(&j.side, slot);
    }

    fn limit(j: *const Join) u64 {
        return j.side.mem.s.at(slab_head, slab.head_off).wait_ns;
    }

    /// A published chunk that cannot go on: the host's fault, in both slabs before anything is waited for, ends every wait; then
    /// nothing of the chunk runs any more. But an Engram read that does not end: its thread is left behind after the limit, and
    /// the rank ends as with a stream that does not (Model.contextFailed: nothing is freed, nothing waits).
    fn giveUp(j: *Join, m: *Model, err: anyerror) error{CollectiveFailed} {
        const s = &j.side;
        s.mem.s.fail(.host, .{ .why = rounds.why(err) });
        _ = slab.carry(s.mem.s, s.base.mem);
        if (s.card) |k| k.finish() catch {};
        s.link.finish() catch {};
        j.feed.join(m.io, j.limit()) catch {};
        if (j.feed.thread != null) {
            m.card.?.hung = true;
            std.log.warn("dsv41: rank {d}: prompt chunk {d}: an Engram read did not end within {d} s", .{ s.base.rank, s.epoch, j.limit() / std.time.ns_per_s });
        }
        gpu.synchronizeFor(m.stream, 2 * j.limit()) catch {};
        return lost(s, err);
    }
};

const slab_base = base_api.slab;
const slab_head = slab_base.Head;

/// TF_DS_CARD_FILL_PROFILE=1: a thread that clocks this rank's own turn at each (part, layer): from x in the slab to this
/// rank's partial in it (the iGPU's take, experts and give). It reads flags only.
const Watch = struct {
    s: *api.Side,
    c: Chunk,
    io: std.Io,
    thread: ?std.Thread = null,
    stop: std.atomic.Value(bool) = .init(false),
    ns: u64 = 0,
    most: u64 = 0,
    n: u64 = 0,

    fn start(w: *Watch) void {
        w.thread = std.Thread.spawn(.{}, run, .{w}) catch null;
    }

    fn run(w: *Watch) void {
        const own: slab.Region = if (w.s.base.rank == 0) .own0 else .own1;
        const mem = w.s.mem.s;
        for (0..slab.layers) |l| for (0..w.c.parts) |p| {
            var t: [2]?std.Io.Timestamp = .{ null, null };
            while (t[1] == null) {
                if (w.stop.load(.acquire) or mem.failed()) return;
                const now = std.Io.Timestamp.now(w.io, .awake);
                if (t[0] == null and mem.isUp(slab.flagAt(.xf, p, l), w.c.epoch)) t[0] = now;
                if (mem.isUp(slab.flagAt(own, p, l), w.c.epoch)) t[1] = now;
                std.atomic.spinLoopHint();
            }
            if (t[0]) |x| {
                const d: u64 = @intCast(x.durationTo(t[1].?).nanoseconds);
                w.ns += d;
                w.most = @max(w.most, d);
                w.n += 1;
            }
        };
    }

    fn report(w: *Watch) void {
        w.stop.store(true, .release);
        if (w.thread) |th| th.join();
        if (w.n > 0) std.log.info("dsv41: fill_profile: rank {d} start={d}: x -> this rank's partial: {d:.2} ms a (part, layer), the longest {d:.2}, of {d}", .{
            w.s.base.rank, w.c.start, @as(f64, @floatFromInt(w.ns)) / 1e6 / @as(f64, @floatFromInt(w.n)), @as(f64, @floatFromInt(w.most)) / 1e6, w.n,
        });
    }
};

/// Rank 0's frame to rank 1 once the card has its prompt kernels.
const card_open = "card fill".*;

fn refused(comptime fmt: []const u8, args: anytype) error{BadSetting} {
    std.log.warn("dsv41: CARD_PREFILL=1: " ++ fmt, args);
    return error.BadSetting;
}

/// The one line of a failed chunk: every writer that gave up, what it waited for, the part and the layer; and the rounds'
/// slab told (fill_slab.carry), so that no round starts either.
fn lost(s: *api.Side, err: anyerror) error{CollectiveFailed} {
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    for (std.enums.values(slab_base.By)) |b| if (s.mem.s.fault(b)) |f|
        w.print("; the {s} gave up ({s}) at {s}, part {d}, layer {d}", .{ @tagName(b), std.enums.tagName(slab_base.Why, f.why) orelse "?", slab.atName(f.at), f.group, f.layer }) catch {};
    std.log.warn("dsv41: rank {d}: prompt chunk {d} on the card failed: {s}{s}", .{ s.base.rank, s.epoch, @errorName(err), w.buffered() });
    s.mem.s.fail(.host, .{ .why = rounds.why(err) });
    _ = slab.carry(s.mem.s, s.base.mem);
    return error.CollectiveFailed;
}

/// The engine's own steps of a chunk, on m.ch: queued on the stream, none waits.
const Hip = struct {
    fn lend(j: *Join, m: *Model, base: usize, upto: usize) !void {
        return state.lend(&j.side, &m.eng, &m.caches, m.rings, m.fill_slot, base, upto);
    }
    fn mirror(j: *Join, m: *Model, base: usize, from: usize, to: usize) !void {
        return state.mirror(&j.side, &m.eng, &m.caches, m.rings, m.fill_slot, base, from, to);
    }
    fn take(j: *Join, m: *Model, c: *const Chunk, p: usize, l: usize) !void {
        return igpu.take(&j.side.kernels, m.stream, j.side.hip, c, p, l, m.ch.x);
    }
    fn moe(j: *Join, m: *Model, l: usize) !void {
        if (j.fill_hot_drop_shared) {
            const hm = if (j.fill_hot_map) |b| (if (j.fill_hot_max == 0) b.ptr else b.ptr + l * HotMapFile.experts * 2) else 0;
            return prompt.moeCardFill(&m.eng, &m.ch, l, hm, j.fill_drop_hot, j.fill_hot_max, true);
        }
        return prompt.moe(&m.eng, &m.ch, l);
    }
    fn give(j: *Join, m: *Model, c: *const Chunk, p: usize, l: usize) !void {
        return igpu.give(&j.side.kernels, m.stream, j.side.hip, c, j.side.base.rank, p, l, m.ch.moeOut(&m.eng));
    }
    fn keyStore(m: *Model, sh: *prompt.Shared) !void {
        return prompt.cutKeyStore(&m.eng, &m.ch, &m.view, sh, slab.layers);
    }
    /// The decoder's rows into the chunk, and their positions.
    fn back(j: *Join, m: *Model, c: *const Chunk) !void {
        const ch = &m.ch;
        try igpu.back(&j.side.kernels, m.stream, j.side.hip, c, ch.h, ch.pre);
        for (m.host_pos[0..ch.n], ch.start..) |*p, at| p.* = @intCast(at);
        ch.pos = ch.pos0;
        try prompt.upload(&m.eng, ch.pos, m.host_pos.ptr, ch.n * 8);
    }
    /// Layer l up to its attention's partial, as Model.fillWhole runs it.
    fn attention(m: *Model, sh: *prompt.Shared, l: usize, floor: usize) !void {
        const e = &m.eng;
        const ch = &m.ch;
        try prompt.attnMixes(e, ch, l);
        if (m.dr != null) if (std.mem.indexOfScalar(u16, m.cfg.dspark_taps.slice(), @intCast(l))) |k| try prompt.tap(e, ch, k); // (after the mixes, U52)
        return prompt.attention(e, ch, &m.view, sh, l, m.ring_view[l], floor, l == slab.layers);
    }
    fn ffn(m: *Model, l: usize) !void {
        const e = &m.eng;
        const ch = &m.ch;
        try prompt.gather(e, ch, ch.attnOut(e), ch.ga, .at(.prompt_attn, l));
        try prompt.ffnMixes(e, ch, l);
        try prompt.moe(e, ch, l);
        try prompt.gather(e, ch, ch.moeOut(e), ch.gm, .at(.prompt_moe, l));
        prompt.endLayer(ch);
    }
    fn head(m: *Model, seq: []const i32) !void {
        const e = &m.eng;
        const ch = &m.ch;
        try m.dumpWindow(ch, seq);
        try prompt.head(e, ch);
        if (m.dr) |*dr| {
            const dw = m.cfg.hidden;
            for (0..m.cfg.dspark_taps.slice().len) |k| try e.ops.copyRows(e.s, prompt.tapRows(e, ch, k), dw * 2, dr.at + k * dw * 2, dr.taps_w * 2, dw * 2, ch.n);
            try dr.absorb(e, ch, &m.dpool.?, m.fill_slot, dr.at, ch.n, ch.start);
        }
    }
};

/// The host's rows of a chunk into the slab: on rank 0 the embedding rows and its hash columns' Engram rows, on rank 1 its own.
/// The Engram rows come from the engine's read-ahead (the ring, or without it the thread fillChunk uses), as fillChunk's do.
const Feed = struct {
    thread: ?std.Thread = null, // after a join that gave up: left behind
    over: std.atomic.Value(bool) = .init(false), // the thread's last word
    c: Chunk = undefined,
    err: ?anyerror = null,
    ring: ?*engram_prefetch.Ring = null, // the rows come from it (null: from eh.ahead_rows)
    ahead: ?std.Thread = null, // the read-ahead the chunk before started

    /// Never fails: without a thread the rows are read here, before anything is queued on the iGPU.
    fn start(f: *Feed, s: *api.Side, m: *Model, eh: *prompt.EngramHost, seq: []const i32, c: *const Chunk) void {
        f.* = .{ .ahead = m.ahead, .c = c.* };
        m.ahead = null;
        m.ahead_planned = false;
        m.pre_engram = null; // (a HIP chunk's projection of these rows, in buffers this chunk uses)
        f.thread = std.Thread.spawn(.{}, run, .{ f, s, m, eh, seq }) catch null;
        if (f.thread == null) run(f, s, m, eh, seq);
    }

    /// Up to limit_ns, then error.Timeout with the thread left as it is (a read cannot be called back).
    fn join(f: *Feed, io: std.Io, limit_ns: u64) !void {
        if (f.thread) |th| {
            const t0 = std.Io.Timestamp.now(io, .awake).nanoseconds;
            while (!f.over.load(.acquire)) {
                if (std.Io.Timestamp.now(io, .awake).nanoseconds - t0 > limit_ns) return error.Timeout;
                std.Io.sleep(io, .fromMicroseconds(50), .awake) catch {};
            }
            th.join();
        }
        f.thread = null;
        if (f.err) |err| return err;
    }

    /// Where the rows come from: the ring when it reads this very pass; else the job the chunk before started for these rows;
    /// else they are read now. eh's rows count for nothing without such a job: another prompt's of the same range look alike.
    fn source(f: *Feed, m: *Model, eh: *prompt.EngramHost, seq: []const i32) void {
        const at: usize = @intCast(f.c.start);
        const n: usize = f.c.rows;
        const job = f.ahead != null;
        if (m.eprefetch) |r| {
            f.wait();
            if (m.fill_seq.len >= seq.len and m.fill_seq.ptr == seq.ptr) {
                if (r.ensureStarted(eh, m.eng.c, prompt.engramPrefetchRead, m.fill_seq, at, n)) {
                    if (r.hasSubchunk(at, n)) f.ring = r;
                } else |_| {}
            }
            if (f.ring != null) return;
            r.stop(); // (its thread reads through the same buffers)
        }
        if (job and eh.ahead_start == at and eh.ahead_n == n) return;
        f.wait();
        ready(eh, at, n);
    }

    fn wait(f: *Feed) void {
        if (f.ahead) |th| th.join();
        f.ahead = null;
    }

    /// The chunk after this one read ahead, once this one's rows are out of the buffers. The ring goes on by itself.
    fn next(f: *Feed, m: *Model, eh: *prompt.EngramHost, seq: []const i32, c: *const Chunk) void {
        const end = seq.len;
        if (m.fill_seq.len <= end or m.fill_seq.ptr != seq.ptr) return;
        m.ahead_planned = true;
        if (f.ring != null) return;
        const n = @min(c.rows, m.fill_seq.len - end);
        ready(eh, end, n);
        m.ahead = std.Thread.spawn(.{}, prompt.engramReadAheadAll, .{ eh, m.eng.c, m.fill_seq[0 .. end + n], end, n }) catch null;
    }

    fn ready(eh: *prompt.EngramHost, start_: usize, n: usize) void {
        eh.ahead_start = start_;
        eh.ahead_n = n;
        eh.ahead_ready = .{ false, false };
        eh.ahead_err = null;
    }

    fn run(f: *Feed, s: *api.Side, m: *Model, eh: *prompt.EngramHost, seq: []const i32) void {
        defer f.over.store(true, .release);
        var layer: usize = 0;
        f.rows(s, m, eh, seq, &f.c, &layer) catch |err| {
            f.err = err;
            const own: slab.Region = if (s.base.rank == 0) .eg0 else .eg1;
            s.mem.s.fail(.host, .{ .why = .data, .at = own.at(), .layer = @intCast(slab.engram_at[layer]) });
        };
    }

    fn rows(f: *Feed, s: *api.Side, m: *Model, eh: *prompt.EngramHost, seq: []const i32, c: *const Chunk, layer: *usize) !void {
        const at: usize = @intCast(c.start);
        const n: usize = c.rows;
        defer f.wait();
        if (s.base.rank == 0) for (0..c.parts) |p| {
            const r = c.part(p);
            const to = s.mem.bytesAt(c, .emb, p, 0);
            for (seq[at + r.first ..][0..r.n], 0..) |id, i| @memcpy(to[i * slab.x_row ..][0..slab.x_row], std.mem.sliceAsBytes(s.base.embed[@as(usize, @intCast(id)) * slab.hidden ..][0..slab.hidden]));
            s.mem.s.raise(slab.flagAt(.emb, p, 0), c.epoch);
        };
        const own: slab.Region = if (s.base.rank == 0) .eg0 else .eg1;
        f.source(m, eh, seq);
        for (0..slab.engram_layers) |j| {
            layer.* = j;
            const from: []const u16 = if (f.ring) |r| try r.waitLayer(at, n, j) else blk: {
                f.wait();
                if (eh.ahead_err) |err| return err;
                if (!eh.ahead_ready[j]) prompt.engramReadAhead(eh, m.eng.c, seq, at, n, j);
                if (eh.ahead_err) |err| return err;
                break :blk eh.ahead_rows[j];
            };
            if (from.len < n * slab.eg_k) return error.EngramShape;
            for (0..c.parts) |p| {
                if (s.mem.s.failed()) return; // (another writer gave up: its line says why)
                const r = c.part(p);
                @memcpy(s.mem.bytesAt(c, own, p, j), std.mem.sliceAsBytes(from[r.first * slab.eg_k ..][0 .. r.n * slab.eg_k]));
                s.mem.s.raise(slab.flagAt(own, p, j), c.epoch);
            }
            if (f.ring) |r| r.consumeLayer(at + n, j);
        }
    }
};
