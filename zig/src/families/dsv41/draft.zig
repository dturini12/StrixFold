//! The DSpark drafter of the served lane's concurrent decoder (dspark.py's Drafter, DraftPool and BatchDraftGraph as
//! multi.py runs them) on one TP rank: the streams' window rings in one pool, the target's taps absorbed into them
//! (absorb after a prompt chunk; absorb_many of every drafting stream's window rows after a round's forward, the served
//! TF_DS_EAGER_ABSORB), and N streams' drafts and confidences from one pass: BatchDraftGraph._body with
//! TF_DS_DRAFT_FUSED and the hc switch (the three stages, each sublayer's post fused into the next mixes; q's RMSNorm
//! writing wq_b's rotated rows and q's RoPE in wq_b's epilogue; the block rows' keys normed and roped, stored nowhere;
//! the sparse attention over the stream's 128 newest absorbed positions and its own block rows; wo_a's epilogue
//! rotating wo_b's rows; the MoE at top 3 of the routed experts and the shared one), the Markov loop (markov.py: the
//! vocabulary split over the ranks, the bias rows of 256 frequent tokens cached, each step's bests gathered) and the
//! confidence head (one fp32 GEMV as torch issues it). The served L2 prefetch forks move no bytes and are left out
//! unless TF_DS_DRAFT_PREFETCH forks the rounds' prefetch (round.Round.prefetch) under the stages' gathers; the
//! RDMA gathers are NCCL all-gathers (the same bytes).
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");
const weights = @import("weights.zig");
const plan = @import("plan.zig");
const tri_basic = @import("tri_basic.zig");
const tri_hc = @import("tri_hc.zig");
const tri_norm = @import("tri_norm.zig");
const tri = @import("tri.zig");
const tri_attn = @import("tri_attn.zig");
const tri_markov = @import("tri_markov.zig");
const tri_aux = @import("tri_aux.zig");
const coll = @import("coll.zig");
const exl3_linear = @import("exl3_linear.zig");
const exl3_experts = @import("exl3_experts.zig");
const markov_tokens = @import("markov_tokens.zig");
const short_vocab = @import("short_vocab.zig");
const draft2d = @import("draft2d.zig");
const round = @import("round.zig");
const index_rows = @import("prefill_index_rows.zig");
pub const scheduler_costs = @import("scheduler_costs.zig");

const Engine = prompt.Engine;
const two2d = prompt.two2d;
const Chunk = prompt.Chunk;

/// MultiDecoder's stream slots in the served lane (--parallel 4): the pool's streams.
pub const max_streams = 16; // the most streams any stream setting (Model.streams) gives the pool
/// The served pool's streams when unset (--parallel 4); the four-node lane serves 16.
pub const default_streams = 4;
/// A pass's rows at most: every stream's block (four streams: 20). Past kernels.decode_rows() (16 rows: four streams) the MoE gate is a
/// cuBLAS matmul with the plain routing and the attention one split (its pick list padded to 16 columns of -1).
pub const max_rows = max_streams * 5; // every stream of the pool, a five-row block each
/// kernels.decode_rows(): the row-invariant decode kernels' rows at most.
/// sparse_attn's pick list of a single-split call: padded with -1 to a multiple of 16 entries.
const pick_pad = 16;
/// dspark.py: ring_size = window + 16.
pub const ring_extra = 16;
/// The stages (DSpark blocks) and a stream's block rows at most.
pub const max_stages = 4;
pub const max_block = 8;
/// absorb_many's rows at most: every drafting stream's verify window (16 rows a round).
pub const max_absorb = 48; // a round's drafting rows at most (round.max_rows)

/// DraftPool: one ring plane a stage, bf16 [slots * ring, head_dim]; slot s's rows [s * ring, (s + 1) * ring). Positions
/// below `absorbed[s]` are in slot s's rings.
pub const Pool = struct {
    rings: [max_stages]u64 = @splat(0),
    stages: usize,
    slots: usize,
    ring: usize,
    hd: usize,
    absorbed: [max_streams]usize = @splat(0),

    /// Zeros (torch.zeros), as the served pool starts.
    pub fn init(e: *const Engine, a: *prompt.Arena, slots: usize) !Pool {
        const ds = e.w.dspark orelse return error.NoDrafter;
        if (ds.blocks.len > max_stages or slots > max_streams) return error.DrafterTooLarge;
        var p: Pool = .{ .stages = ds.blocks.len, .slots = slots, .ring = e.c.window + ring_extra, .hd = e.c.head_dim };
        for (0..p.stages) |j| {
            p.rings[j] = try a.take(p.planeBytes());
            try prompt.fill(e, p.rings[j], 0, p.planeBytes());
        }
        return p;
    }

    pub fn planeBytes(p: *const Pool) usize {
        return p.slots * p.ring * p.hd * 2;
    }

    /// Slot s's rows of stage j's plane (DraftPool.views[s].rings[j]).
    pub fn view(p: *const Pool, j: usize, s: usize) u64 {
        return p.rings[j] + s * p.ring * p.hd * 2;
    }
};

/// The points of a pass a checker sees, in the order the served build's recorder takes them (stage j: layer
/// layers + j): each stage's attention input rows and its stage's ring plane, its partial and gather, the MoE's input
/// rows, partial and gather; the streams and pre after the stages; the head's logits (this rank's columns); the drafts.
pub const Point = enum { attn_in, attn_ring, attn_out, attn_gather, moe_in, moe_out, moe_gather, stages_h, stages_pre, local, markov };

/// A checker of a pass's buffers between its steps (synchronized first by the checker): false stops the pass.
pub const Probe = struct {
    ctx: *anyopaque,
    at: *const fn (ctx: *anyopaque, what: Point, stage: usize, dev: u64) anyerror!bool,
    /// A layer harness's re-anchoring (tf-dsv41-layer --anchor), as round.Probe's: before stage `stage` it may write
    /// reference streams over h (bf16 [R, hc, D]) and the carried pre-mix over pre (fp32 [R, hc]); true drops the
    /// pending post.
    anchor: ?*const fn (ctx: *anyopaque, stage: usize, h: u64, pre: u64) anyerror!bool = null,

    fn check(pb: ?Probe, what: Point, stage: usize, dev: u64) !void {
        const p = pb orelse return;
        if (!try p.at(p.ctx, what, stage, dev)) return error.DraftMismatch;
    }

    fn reanchor(pb: ?Probe, stage: usize, h: u64, pre: u64) !bool {
        const p = pb orelse return false;
        const f = p.anchor orelse return false;
        return f(p.ctx, stage, h, pre);
    }
};

/// TF_DS_DRAFT_HEAD_ROWS: the pass's collapse, norm and head on the rows the Markov loop and the confidence head read
/// (each stream's first `steps` of its block) in place of every block row. Each row's bits are the whole head's: no
/// kernel of the three mixes rows, and a pass whose whole head takes exl3.glinear's wide blocks (another accumulation)
/// keeps it. So the drafts and confidences are the same too. `check` runs both heads and both Markov loops and compares
/// the logits', drafts' and confidences' bytes.
pub const HeadRows = enum {
    off,
    on,
    check,

    pub fn parse(value: ?[]const u8) error{BadSetting}!HeadRows {
        const v = value orelse return .off;
        if (std.mem.eql(u8, v, "0")) return .off;
        if (std.mem.eql(u8, v, "1")) return .on;
        if (std.mem.eql(u8, v, "check")) return .check;
        return error.BadSetting;
    }

    /// exl3.hip EXL3_WIDE_MIN: from this many rows glinear sums a row by WMMA, below it by dot products (other bits).
    const wide_min = 64;

    /// A stream's rows in the head of a pass of `steps` steps over N blocks of n rows; n: the whole head.
    fn block(m: HeadRows, N: usize, n: usize, steps: usize) usize {
        return if (m == .off or N * n >= wide_min) n else @min(n, steps);
    }
};

/// The first (stream, step) row that differs between a whole head's rows [N, n] and the trimmed ones [N, block], both
/// rows of `bytes` bytes; null: none.
fn headRowDiff(whole: []const u8, trimmed: []const u8, bytes: usize, N: usize, n: usize, block: usize) ?[2]usize {
    for (0..N) |i| for (0..block) |j| {
        const w = whole[(i * n + j) * bytes ..][0..bytes];
        const t = trimmed[(i * block + j) * bytes ..][0..bytes];
        if (!std.mem.eql(u8, w, t)) return .{ i, j };
    };
    return null;
}

/// aux.draft_conf over its rows, a lane each.
pub fn confRows(t: tri.Tri, f: gpu.Function, a: tri_aux.DraftConfArgs) !void {
    const n: usize = @intCast(a.n_rows);
    return t.runHipBlock("aux.draft_conf", f, .{ tri.cdiv(n, tri_aux.draft_conf_block), 1, 1 }, tri_aux.draft_conf_block, a);
}

/// TF_DS_DRAFT_PREFETCH: unset or "0" off; "1" the next weights under each stage's two gathers; "2" also a stage's wo_a and
/// wo_b behind wq_b, as the rounds do.
pub const PrefetchMode = enum {
    off,
    gathers,
    all,

    pub fn parse(value: ?[]const u8) error{BadSetting}!PrefetchMode {
        const v = value orelse return .off;
        if (std.mem.eql(u8, v, "0")) return .off;
        if (std.mem.eql(u8, v, "1")) return .gathers;
        if (std.mem.eql(u8, v, "2")) return .all;
        return error.BadSetting;
    }
};

/// TF_DS_DRAFT_CLOCK, TF_DS_DRAFT_MARGIN: unset or "0" off, "1" on, anything else refused.
pub fn switchSetting(v: ?[]const u8) error{BadSetting}!bool {
    return tri_markov.racePartsSetting(v);
}

/// Whether a rank asked for TF_DS_DRAFT_MARGIN runs with it: a TP2 drafter and a kit with the race's _top2 kernels, else
/// the confidences alone. Known before the peers' handshake, which compares it (coll.Identity.draft_margin): a rank
/// without it gathers a zero where the other reads a runner-up.
pub fn marginMode(asked: bool, drafts: bool, world: u32, ax: *const tri_aux.Aux) bool {
    return asked and drafts and world == 2 and ax.markov_race != null and ax.markov_race_top2 != null and
        ax.markov_race_part_top2 != null and ax.markov_race_finish_top2 != null and ax.markov_margin != null;
}

/// TF_DS_DRAFT_CLOCK=1: each pass's GPU time by phase, from clock kernels on the pass's stream (in its graph too), for
/// a stderr line a pass. A phase's time runs from the clock before it to its own, summed over the stages.
pub const Clock = struct {
    pub const Phase = enum(u8) { start, attn, gather_attn, moe, gather_moe, head, markov, conf };
    const phases = @typeInfo(Phase).@"enum".field_names;
    const cap = 4 * max_stages + 8; // the start, four a stage, the head, the Markov loop, the confidences
    const words = 1 + 2 * cap;

    buf: u64, // u64 [words]: the count, then each clock and its phase (ops.gpuClock)
    us: [phases.len]f64 = @splat(0), // the last pass's

    fn mark(k: ?Clock, e: *const Engine, ph: Phase) !void {
        const c = k orelse return;
        try e.ops.gpuClock(e.s, c.buf, @backingInt(ph), ph == .start, cap);
    }

    /// The clocks a pass left (a host copy of `buf`) into `us`.
    fn read(k: *Clock, h: *const [words]u64) void {
        k.us = @splat(0);
        for (1..@max(1, @min(h[0], cap))) |i| {
            const tag = h[2 + 2 * i] & 0xff;
            if (tag < phases.len) k.us[tag] += @as(f64, @floatFromInt(h[1 + 2 * i] -% h[1 + 2 * (i - 1)])) / 1e3;
        }
    }

    pub const line_max = 512;

    /// A pass's line: its streams, Markov steps, rows through the stages and the head, each stream's asked depth (rank 0;
    /// rank 1 knows the steps alone), the call's wall time and the phases' GPU time.
    pub fn line(k: *const Clock, buf: []u8, rank: u32, streams: usize, steps: usize, rows: usize, head_rows: usize, asked: []const usize, ms: f64) ![]const u8 {
        var w: std.Io.Writer = .fixed(buf);
        try w.print("{{\"draft_pass\": {{\"rank\": {d}, \"streams\": {d}, \"steps\": {d}, \"rows\": {d}, \"head_rows\": {d}, \"asked\": [", .{ rank, streams, steps, rows, head_rows });
        for (asked, 0..) |a, i| try w.print("{s}{d}", .{ if (i == 0) "" else ", ", a });
        try w.print("], \"ms\": {d:.3}, \"us\": {{", .{ms});
        for (phases[1..], k.us[1..], 0..) |name, us, i| try w.print("{s}\"{s}\": {d:.1}", .{ if (i == 0) "" else ", ", name, us });
        try w.writeAll("}}}");
        return w.buffered();
    }
};

/// An absorb_many item: a drafting stream's slot, its window rows' taps (bf16 [n, taps * D], contiguous rows) and the
/// window's first position.
pub const Item = struct { slot: usize, taps: u64, n: usize, start: usize };

/// The per-step gather of the Markov loop's bests: [world, rows, 4] fp32 into dst.
const MarkovGather = struct {
    e: *const Engine,
    dst: u64,

    fn run(ctx: *anyopaque, send: u64, rows: usize, step: usize) anyerror!u64 {
        const g: *MarkovGather = @ptrCast(@alignCast(ctx));
        try g.e.gatherF32(send, g.dst, rows * 4, .at(.draft_markov, step));
        return g.dst;
    }
};

/// A drafting stream's sampling key (tri_aux.MarkovKey); a pass given keys draws with aux.markov_race.
pub const SampleKey = tri_aux.MarkovKey;

/// The drafter pass's CUDA graphs (BatchDraftGraph), one a (streams, steps, race, short list), which fix its head's
/// rows too: every pointer it reads is fixed and every per-pass value (ids, positions, slots, the pick lists, the
/// keys) is uploaded ahead of the replay.
pub const PassGraphs = struct {
    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(Key, gpu.graph.Exec) = .empty,

    pub const Key = struct { streams: u32, steps: u32, race: bool = false, short: bool = false };

    pub fn init(gpa: std.mem.Allocator) PassGraphs {
        return .{ .gpa = gpa };
    }

    pub fn deinit(g: *PassGraphs) void {
        var it = g.map.valueIterator();
        while (it.next()) |x| x.deinit();
        g.map.deinit(g.gpa);
        g.* = undefined;
    }

    pub fn count(g: *const PassGraphs) usize {
        return g.map.count();
    }

    fn run(g: *PassGraphs, dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, N: usize, steps: usize, race: bool) !void {
        const key: Key = .{ .streams = @intCast(N), .steps = @intCast(steps), .race = race, .short = dr.on_list };
        if (g.map.getPtr(key)) |x| return x.launchOn(e.s);
        try gpu.graph.beginCapture(e.s, .thread_local);
        dr.body(e, ch, pool, N, steps, race, null) catch |err| {
            if (gpu.graph.endCapture(e.s)) |got| {
                var x = got;
                x.deinit();
            } else |_| {}
            return err;
        };
        var graph = try gpu.graph.endCapture(e.s);
        defer graph.deinit();
        var exec = try graph.instantiate();
        errdefer exec.deinit();
        try g.map.put(g.gpa, key, exec);
        try exec.launchOn(e.s);
    }
};

pub const Drafter = struct {
    ds: weights.DSpark,
    n: usize, // a stream's block rows: [token, noise x (n - 1)]
    noise: i64,
    topk: usize,
    slots_moe: usize, // the MoE's slots a row: top-k routed and the shared expert
    taps_w: usize, // the taps' row width: taps * D
    // the pass's index rows (int64, max_rows a row: ids, positions, window positions, ring bases, zeros, -1), bidx
    // [max_rows, n] (each row's stream's block rows; a single-split pass's padded to 16 columns of -1), wlo int64 [1] =
    // 0 (Model._zero)
    rows: u64,
    bidx: u64,
    wlo: u64,
    // the streams and the mHC state
    h: u64,
    h_alt: u64,
    x: u64,
    part: u64,
    pre: u64,
    pre_a: u64,
    pre_f: u64,
    post: u64,
    comb: u64,
    // attention
    qa: u64,
    ykv: u64,
    qr: u64,
    xhq: u64, // fp16 [R, q_lora]: wq_b's rotated input rows (the RMSNorm writes them)
    q: u64,
    kvb: u64, // bf16 [R, head_dim]: the block rows' keys
    o: u64,
    pm_: u64,
    pl_: u64,
    po_: u64,
    u: u64,
    xb: u64, // fp16 [R, wo_b.k]: wo_b's rotated input rows (wo_a's epilogue writes them)
    pa: u64,
    ga: u64,
    // MoE
    gl: u64,
    xf: u64, // fp32 [R, D]: a wide pass's rows for the gate's cuBLAS matmul
    gate_f: [max_stages]u64, // fp32 [experts, D]: each stage's gate widened (gate_w.float())
    pick: u64,
    mw: u64,
    pm: u64,
    gm: u64,
    xsd: exl3_experts.DecodeScratch,
    xs: exl3_experts.Scratch, // a pass of EXACT_ROWS rows or more (13+ streams): the chunk path on a scratch of its own (d48)
    // the head
    xc: u64, // bf16 [R, D]: the collapsed streams (pre-norm: the confidence head reads them)
    xn: u64,
    local: u64, // fp32 [R, this rank's vocabulary columns]
    // the Markov loop
    mk: tri_markov.Markov,
    msc: tri_markov.Scratch,
    mg: u64, // fp32 [world, max_streams, 4]: a step's gathered bests
    keys: u64, // tri_aux.MarkovKey [max_streams]: a sampled pass's keys (aux.markov_race reads them)
    race_parts: ?tri_markov.RaceParts = null, // TF_DS_MARKOV_RACE_PARTS: a sampled pass's race over a row's tiles
    out: u64, // int64 [max_streams, n + 1]: each stream's last token, then its drafts
    // the confidence head
    embs: u64, // bf16 [max_rows, rank]: the Markov embedding rows of the tokens each step read
    xcf: u64, // fp32 [max_rows, D]
    ef: u64, // fp32 [max_rows, rank]
    conf_in: u64, // fp32 [max_rows, D + rank]
    confw: u64, // fp32 [D + rank]: the head's weight widened (conf.float())
    conf: u64, // fp32 [max_rows]
    conf_kernel: ?gpu.Function = null, // TF_DS_DRAFT_CONF: aux.draft_conf in place of hipBLAS and the copies before it
    conf_lib: ?u64 = null, // its check: hipBLAS's confidences, fp32 [max_rows] laid out as conf
    conf_checked: u64 = 0, // check: the passes compared so far
    // absorbs: the taps rows (one item's or the items' cat), main_proj's rows, main_x, each stage's wkv rows, the
    // keys' normed rows (kv_norm_rope's out, not read), positions and ring rows
    at: u64,
    ay: u64,
    ax: u64,
    ak: [max_stages]u64,
    ao: u64,
    apos: u64,
    arows: u64,
    owed: ?tri_hc.Owed = null, // the last mix's coefficients, still to compute (tri_hc.late_rows): settled in gatherBegin
    late: bool = false, // whether this pass's mixes behind a gather leave theirs owed
    pf: ?*round.Round = null, // TF_DS_DRAFT_PREFETCH: the rounds' prefetch stream, forked under the stages' gathers
    pf_wo: bool = false, // =2: and behind wq_b, the stage's wo_a and wo_b
    head_mode: HeadRows = .off, // TF_DS_DRAFT_HEAD_ROWS
    head_checked: u64 = 0, // check: the trimmed passes compared so far
    margin: ?tri_markov.RaceMargin = null, // TF_DS_DRAFT_MARGIN: every pass races, and keeps each draft's margin
    clock: ?Clock = null, // TF_DS_DRAFT_CLOCK: the passes' GPU time by phase
    short: ?*short_vocab.Short = null, // TF_DS_DRAFT_VOCAB: the head and the Markov loop on a list of tokens
    on_list: bool = false, // whether this pass takes it (Model.pass sets it: rank 0's choice)
    // the pass's graphs (BatchDraftGraph: one a streams and steps; null: eager)
    graphs: ?*PassGraphs = null,
    // the last pass on the host: each stream's drafts and confidences (`steps` of them)
    streams: usize = 0,
    steps: usize = 0,
    head_rows: usize = 0, // the rows its head ran on
    drafts: [max_streams][max_block]i64 = undefined,
    confs: [max_streams][max_block]f32 = undefined,
    margins: [max_streams][max_block]f32 = undefined, // the race's best value less the runner-up's; NaN: not measured

    /// Every buffer for passes of up to max_rows rows and absorbs of up to a ring of rows; the Markov loop's cached
    /// bias rows (Markov.fill, at load as served) for rank s.rank of s.world.
    pub fn init(e: *const Engine, a: *prompt.Arena, sp: plan.Split) !Drafter {
        const c = e.c;
        const ds = e.w.dspark orelse return error.NoDrafter;
        if (ds.blocks.len > max_stages or c.dspark_block > max_block or c.dspark_block == 0) return error.DrafterTooLarge;
        const d = c.hidden;
        const hc = c.hc;
        const hd = c.head_dim;
        const R = max_rows;
        const b0 = ds.blocks[0];
        const hl = b0.wq_b.n / hd; // the blocks' heads (TP2's on a 2D node too: TP2 inside the pair)
        var dr: Drafter = undefined;
        dr.ds = ds;
        dr.n = c.dspark_block;
        dr.noise = c.dspark_noise;
        dr.topk = c.draft_top_k;
        dr.slots_moe = c.draft_top_k + 1;
        dr.taps_w = c.dspark_taps.slice().len * d;
        dr.streams = 0;
        dr.steps = 0;
        dr.graphs = null;
        dr.race_parts = null;
        dr.margin = null;
        dr.clock = null;
        dr.short = null;
        dr.on_list = false;
        dr.pf = null;
        dr.owed = null;
        dr.late = false;
        dr.head_mode = .off;
        dr.head_checked = 0;
        dr.conf_kernel = null;
        dr.conf_lib = null;
        dr.conf_checked = 0;
        dr.head_rows = 0;
        dr.rows = try a.take(6 * R * 8);
        dr.bidx = try a.take(R * pick_pad * 8);
        dr.wlo = try a.take(8);
        try prompt.fill(e, dr.wlo, 0, 8);
        dr.h = try a.take(R * hc * d * 2);
        dr.h_alt = try a.take(R * hc * d * 2);
        dr.x = try a.take(R * d * 2);
        dr.part = try a.take(R * tri_basic.hc_blocks * 32 * 4);
        dr.pre = try a.take(R * hc * 4);
        dr.pre_a = try a.take(R * hc * 4);
        dr.pre_f = try a.take(R * hc * 4);
        dr.post = try a.take(R * hc * 4);
        dr.comb = try a.take(R * hc * hc * 4);
        dr.qa = try a.take(R * b0.wq_a.n * 2);
        dr.ykv = try a.take(R * hd * 2);
        dr.qr = try a.take(R * b0.wq_a.n * 2);
        dr.xhq = try a.take(R * b0.wq_b.k * 2);
        dr.q = try a.take(R * hl * hd * 2);
        dr.kvb = try a.take(R * hd * 2);
        dr.o = try a.take(R * hl * hd * 2);
        dr.pm_ = try a.take(R * hl * tri_attn.attn_splits * 4);
        dr.pl_ = try a.take(R * hl * tri_attn.attn_splits * 4);
        dr.po_ = try a.take(R * hl * tri_attn.attn_splits * hd * 4);
        dr.u = try a.take(R * b0.groups * b0.wo_a[0].n * 2);
        dr.xb = try a.take(R * b0.wo_b.k * 2);
        dr.pa = try a.take(R * d * 4);
        dr.ga = try a.take(e.world * R * d * 4);
        const ne: usize = b0.experts.count - 1;
        dr.gl = try a.take(@max(16 * (d / 256), R) * ne * 4);
        dr.xf = try a.take(R * d * 4);
        dr.gate_f = @splat(0);
        for (ds.blocks, 0..) |lay, j| {
            dr.gate_f[j] = try a.take(ne * d * 4);
            try e.ops.f16ToF32(e.s, lay.gate_w, dr.gate_f[j], ne * d);
        }
        dr.pick = try a.take(R * dr.slots_moe * 4);
        dr.mw = try a.take(R * dr.slots_moe * 4);
        dr.pm = try a.take(R * d * 4);
        dr.gm = try a.take(e.world * R * d * 4);
        // Model._moe_scratch(("moe", top-k + 1, the stages' experts, decode)): one decode scratch of their own
        dr.xsd = try prompt.decodeScratch(e, a, b0.experts, dr.slots_moe);
        dr.xsd.split_rows = e.experts_split.drafter;
        {
            const ex = b0.experts;
            const sz = exl3_experts.Scratch.sizes(R, dr.slots_moe, ex.dims, ex.width, ex.count);
            dr.xs.rows = R;
            dr.xs.slots = dr.slots_moe;
            inline for (.{ "xg", "xu", "xd", "z", "no_y", "ids", "count", "counts", "members", "work_gu", "work_d", "order", "jobs", "meta" }, 0..) |f, j| {
                @field(dr.xs, f) = try a.take(sz[j]);
            }
        }
        dr.xc = try a.take(R * d * 2);
        dr.xn = try a.take(R * d * 2);
        dr.local = try a.take(R * e.w.head.n * 4);
        // the Markov loop: every token's slot -1 (none), then the cached rows of the first 256 frequent tokens
        const none = try a.take(c.vocab * 4);
        try gpu.fill32Async(e.d, e.s.handle, none, 0xffffffff, c.vocab);
        dr.mk = if (two2d(e)) |tw| try draft2d.markov(c.*, tw, ds.markov_head, ds.markov_embed, none) else try tri_markov.Markov.init(c.*, sp, ds.markov_head, ds.markov_embed, none);
        const k = markov_tokens.cached.len;
        const tok = try a.take(k * 8);
        try prompt.upload(e, tok, &markov_tokens.cached, k * 8);
        const cache = try a.take(k * dr.mk.cols * 2);
        const slot = try a.take(c.vocab * 4);
        {
            const host = try std.heap.page_allocator.alloc(i32, c.vocab);
            defer std.heap.page_allocator.free(host);
            @memset(host, -1);
            for (markov_tokens.cached, 0..) |t, j| host[@intCast(t)] = @intCast(j);
            try prompt.upload(e, slot, host.ptr, c.vocab * 4);
            try e.s.synchronize(); // (the host table is freed next)
        }
        try dr.mk.fill(e.t, tok, k, cache, slot);
        dr.msc = .{
            .pv = try a.take(max_streams * dr.mk.n_part * 4),
            .pi = try a.take(max_streams * dr.mk.n_part * 4),
            .send = try a.take(max_streams * 4 * 4),
            .stage = try a.take(max_streams * dr.mk.cols * 2),
        };
        try prompt.fill(e, dr.msc.send, 0, max_streams * 4 * 4);
        dr.mg = try a.take(dr.mk.world * max_streams * 4 * 4);
        dr.keys = try a.take(max_streams * @sizeOf(SampleKey));
        dr.out = try a.take(max_streams * (max_block + 1) * 8);
        // the confidence head
        const rank = c.markov_rank;
        dr.embs = try a.take(R * rank * 2);
        dr.xcf = try a.take(R * d * 4);
        dr.ef = try a.take(R * rank * 4);
        dr.conf_in = try a.take(R * (d + rank) * 4);
        dr.confw = try a.take((d + rank) * 4);
        try e.ops.f16ToF32(e.s, ds.conf, dr.confw, d + rank);
        dr.conf = try a.take(R * 4);
        // absorbs
        const ring = c.window + ring_extra;
        dr.at = try a.take(ring * dr.taps_w * 2);
        dr.ay = try a.take(ring * d * 2);
        dr.ax = try a.take(ring * d * 2);
        dr.ak = @splat(0);
        for (0..ds.blocks.len) |j| dr.ak[j] = try a.take(ring * hd * 2);
        dr.ao = try a.take(ring * hd * 2);
        dr.apos = try a.take(ring * 8);
        dr.arows = try a.take(ring * 8);
        return dr;
    }

    fn row(dr: *const Drafter, i: usize) u64 {
        return dr.rows + i * max_rows * 8;
    }

    /// Drafter.absorb into slot `slot`'s view: the target's taps rows of positions start .. start + n - 1 (bf16
    /// [n, taps * D], contiguous) into every stage's ring, the last ring rows of them: main_x = RMSNorm(main_proj @
    /// taps), each stage's wkv of it normed and roped into its ring row (position % ring).
    pub fn absorb(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *Pool, slot: usize, taps: u64, n: usize, start: usize) !void {
        if (n == 0 or slot >= pool.slots) return error.BadAbsorb;
        const keep = @min(n, pool.ring);
        if (keep > 128) return notPorted(@src()); // main_proj's prompt GEMM (the served lane's replay keeps 128 rows)
        const first = start + n - keep;
        var pos: [max_absorb * 9]i64 = undefined;
        var rows: [max_absorb * 9]i64 = undefined;
        for (0..keep) |r| {
            pos[r] = @intCast(first + r);
            rows[r] = @intCast((first + r) % pool.ring);
        }
        try prompt.upload(e, dr.apos, &pos, keep * 8);
        try prompt.upload(e, dr.arows, &rows, keep * 8);
        try dr.mainKeys(e, ch, taps + (n - keep) * dr.taps_w * 2, keep);
        for (dr.ds.blocks, 0..) |lay, j| {
            try tri_norm.kvNormRope(e.t, dr.ak[j], lay.kv_norm, e.plain.cos, e.plain.sin, dr.apos, pool.view(j, slot), pool.ring, dr.arows, e.c.eps, true, e.c.rope_dim, dr.ao, keep, e.c.head_dim);
        }
        pool.absorbed[slot] = start + n;
    }

    /// Drafter.absorb_many: every item's rows in one pass over the pool's planes (ring row slot * ring + position %
    /// ring); the caller sets each slot's `absorbed` (eager: the kept length, known after sampling).
    pub fn absorbMany(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, items: []const Item) !void {
        var n: usize = 0;
        var pos: [max_absorb]i64 = undefined;
        var rows: [max_absorb]i64 = undefined;
        for (items) |it| {
            if (it.slot >= pool.slots or n + it.n > max_absorb) return error.BadAbsorb;
            try e.ops.copyRows(e.s, it.taps, dr.taps_w * 2, dr.at + n * dr.taps_w * 2, dr.taps_w * 2, dr.taps_w * 2, it.n);
            for (0..it.n) |r| {
                const p = it.start + r;
                pos[n + r] = @intCast(p);
                rows[n + r] = @intCast(it.slot * pool.ring + p % pool.ring);
            }
            n += it.n;
        }
        if (n == 0) return;
        try prompt.upload(e, dr.apos, &pos, n * 8);
        try prompt.upload(e, dr.arows, &rows, n * 8);
        try dr.mainKeys(e, ch, dr.at, n);
        for (dr.ds.blocks, 0..) |lay, j| {
            try tri_norm.kvNormRope(e.t, dr.ak[j], lay.kv_norm, e.plain.cos, e.plain.sin, dr.apos, pool.rings[j], pool.slots * pool.ring, dr.arows, e.c.eps, true, e.c.rope_dim, dr.ao, n, e.c.head_dim);
        }
    }

    /// main_x = RMSNorm(main_proj @ taps) of n rows, then every stage's wkv of it (stage_kv: one group).
    fn mainKeys(dr: *Drafter, e: *const Engine, ch: *const Chunk, taps: u64, n: usize) !void {
        const c = e.c;
        const d = c.hidden;
        const hd = c.head_dim;
        try prompt.grouped(e, ch, n, &.{dr.ds.main_proj}, &.{taps}, &.{dr.taps_w}, &.{dr.ay}, &.{d}, &.{.bf16});
        try tri_basic.rmsnorm(e.t, dr.ay, d, dr.ds.main_norm, dr.ax, d, c.eps, n, d);
        const S = dr.ds.blocks.len;
        var ls: [max_stages]weights.Linear = undefined;
        var xs: [max_stages]u64 = undefined;
        var ldxs: [max_stages]usize = undefined;
        var ldos: [max_stages]usize = undefined;
        var types: [max_stages]exl3_linear.DType = undefined;
        for (dr.ds.blocks, 0..) |lay, j| {
            ls[j] = lay.wkv;
            xs[j] = dr.ax;
            ldxs[j] = d;
            ldos[j] = hd;
            types[j] = .bf16;
        }
        try prompt.grouped(e, ch, n, ls[0..S], xs[0..S], ldxs[0..S], dr.ak[0..S], ldos[0..S], types[0..S]);
    }

    /// Whether a pass can draw with the streams' keys: the kit's aux.markov_race over a gathered Markov loop.
    pub fn races(dr: *const Drafter, e: *const Engine) bool {
        const ax = e.t.aux orelse return false;
        return ax.markov_race != null and dr.mk.races();
    }

    /// TF_DS_MARKOV_RACE_PARTS=1, before any pass is captured: a kit without the kernels keeps aux.markov_race.
    pub fn useRaceParts(dr: *Drafter, e: *const Engine) void {
        const ax: tri_aux.Aux = if (e.t.aux) |x| x.* else .{};
        if (ax.markov_race_part != null and ax.markov_race_finish != null) {
            dr.race_parts = .{ .part = ax.markov_race_part.?, .finish = ax.markov_race_finish.? };
            std.log.info("dsv41: TF_DS_MARKOV_RACE_PARTS=1: the drafter's sampled Markov step runs over a row's tiles", .{});
        } else std.log.warn("dsv41: TF_DS_MARKOV_RACE_PARTS=1: the kit has no aux.markov_race_part, keeping aux.markov_race", .{});
    }

    /// marginMode's kernels, before any pass is captured. The peer was told this rank keeps margins: one that cannot
    /// fails its open, it does not fall back.
    pub fn useMargin(dr: *Drafter, e: *const Engine, a: *prompt.Arena) !void {
        const ax: tri_aux.Aux = if (e.t.aux) |x| x.* else .{};
        if (!marginMode(true, true, @intCast(e.world), &ax) or !dr.races(e)) {
            std.log.err("dsv41: TF_DS_DRAFT_MARGIN=1: the drafter's Markov loop cannot keep the margins the handshake named", .{});
            return error.BadSetting;
        }
        dr.margin = .{
            .race = ax.markov_race_top2.?,
            .part = ax.markov_race_part_top2.?,
            .finish = ax.markov_race_finish_top2.?,
            .margin = ax.markov_margin.?,
            .pr = try a.take(max_streams * dr.mk.n_part * 4),
            .out = try a.take(max_streams * max_block * 4),
        };
        std.log.info("dsv41: TF_DS_DRAFT_MARGIN=1: draft depths from the confidences and the drafts' race margins", .{});
    }

    /// TF_DS_DRAFT_PREFETCH=1 or 2, before any pass is captured: needs the rounds' prefetch (`rd`'s stream, TF_DS_L2_PREFETCH).
    pub fn usePrefetch(dr: *Drafter, e: *const Engine, rd: *round.Round, mode: PrefetchMode) !void {
        if (mode == .off) return;
        if (rd.pf == null or two2d(e) != null) return error.BadSetting; // (Model.open names it)
        dr.pf = rd;
        dr.pf_wo = mode == .all;
        std.log.info("dsv41: TF_DS_DRAFT_PREFETCH={s}: the drafter's stages prefetch the next weights under their gathers{s}", if (dr.pf_wo) .{ "2", ", their output linears behind wq_b" } else .{ "1", "" });
    }

    /// The prefetch under stage j's attention gather: what its MoE half reads first (the rounds' set after wo_b).
    fn warmMoe(dr: *Drafter, e: *const Engine, j: usize, R: usize) !void {
        const rd = dr.pf orelse return;
        const c = e.c;
        const lay = dr.ds.blocks[j];
        const gate = @as(u64, lay.experts.count - 1) * c.hidden;
        // past decode_rows rows the gate reads its fp32 copy (moe)
        const gw: [2]u64 = if (R <= tri.decode_rows) .{ lay.gate_w, gate * 2 } else .{ dr.gate_f[j], gate * 4 };
        const fw, const left = round.warmMix(lay.hc_ffn[0], c, round.prefetch_budget / 2, dr.late);
        try rd.prefetch(e, &.{ fw, gw, lay.experts.shared_gate, lay.experts.shared_up, lay.experts.shared_down }, left, true);
    }

    /// The prefetch under stage j's MoE gather: the next stage's attention mix and input linears, after the last the head.
    fn warmNext(dr: *Drafter, e: *const Engine, j: usize) !void {
        const rd = dr.pf orelse return;
        if (j + 1 == dr.ds.blocks.len) return rd.prefetch(e, &.{if (dr.on_list) dr.short.?.first() else round.linearBytes(e.w.head)}, round.prefetch_budget, true);
        const nx = dr.ds.blocks[j + 1];
        const fw, const left = round.warmMix(nx.hc_attn[0], e.c, round.prefetch_budget, dr.late);
        try rd.prefetch(e, &.{ fw, round.linearBytes(nx.wq_a), round.linearBytes(nx.wkv), round.linearBytes(nx.wq_b) }, left, true);
    }

    /// The prefetch behind stage j's wq_b: its wo_a and wo_b (the rounds' first launch of a layer).
    fn warmOut(dr: *Drafter, e: *const Engine, j: usize) !void {
        const rd = dr.pf orelse return;
        if (!dr.pf_wo) return;
        const lay = dr.ds.blocks[j];
        var r: [5][2]u64 = @splat(.{ 0, 0 });
        for (lay.wo_a[0..lay.groups], 0..) |wo, i| r[i] = round.linearBytes(wo);
        r[4] = round.linearBytes(lay.wo_b);
        // (the peer may be on its way to this stage's gather: a failed fork ends the pair, as under a gather)
        rd.prefetch(e, &r, round.prefetch_budget, false) catch |err| {
            std.log.warn("draft: the prefetch fork behind stage {d}'s wq_b failed ({s}); collectives aborted", .{ j, @errorName(err) });
            e.comm.abort(.device_fault);
            return error.CollectiveFailed;
        };
    }

    /// A stage's gather, its waiting prefetch forked between the gather's stage and collect.
    fn gather(dr: *Drafter, e: *const Engine, src: u64, dst: u64, count: usize, site: coll.Site) !void {
        if (dr.pf) |rd| return rd.gatherPf(e, src, dst, count, site);
        return e.gatherF32(src, dst, count, site);
    }

    /// The begin half of `gather`, for a gather whose end is fused into the kernel behind it.
    pub fn gatherBegin(dr: *Drafter, e: *const Engine, src: u64, dst: u64, count: usize, site: coll.Site) !coll.Coll.Pending {
        const p = if (dr.pf) |rd| try rd.gatherBeginPf(e, src, dst, count, site) else try e.comm.gatherBegin(site, src, dst, count, .f32, e.s);
        try round.settleBegun(e, &dr.owed);
        return p;
    }

    /// TF_DS_DRAFT_HEAD_ROWS, before any pass is captured. The check keeps its second head past the whole one's rows and
    /// its second drafts in the later half of `out`: up to 8 streams.
    pub fn useHeadRows(dr: *Drafter, mode: HeadRows, streams: usize) !void {
        if (mode == .check and streams > max_streams / 2) {
            std.log.err("dsv41: TF_DS_DRAFT_HEAD_ROWS=check takes at most {d} streams, not {d}", .{ max_streams / 2, streams });
            return error.BadSetting;
        }
        dr.head_mode = mode;
        if (mode != .off) std.log.info("dsv41: TF_DS_DRAFT_HEAD_ROWS={s}: the drafter's head runs on the rows its Markov steps read", .{if (mode == .check) "check" else "1"});
    }

    /// TF_DS_DRAFT_CONF, before any pass is captured. Without the kernel (a CUDA build, an older kit) or at other widths
    /// than it is built for, 1 keeps the library's product and check is refused.
    pub fn useConfKernel(dr: *Drafter, e: *const Engine, a: *prompt.Arena, mode: index_rows.Mode) !void {
        if (mode == .off) return;
        const f = if (e.t.aux) |x| x.draft_conf else null;
        if (f == null or e.c.hidden != tri_aux.conf_d or e.c.markov_rank != tri_aux.conf_rank) {
            if (mode == .check) {
                std.log.err("dsv41: TF_DS_DRAFT_CONF=check: no aux.draft_conf in the kit for this drafter", .{});
                return error.BadSetting;
            }
            return std.log.warn("dsv41: TF_DS_DRAFT_CONF=1: no aux.draft_conf in the kit for this drafter, keeping hipBLAS", .{});
        }
        if (mode == .check) dr.conf_lib = try a.take(max_rows * 4);
        dr.conf_kernel = f;
        std.log.info("dsv41: TF_DS_DRAFT_CONF={s}: the drafter's confidences from aux.draft_conf", .{if (mode == .check) "check" else "1"});
    }

    /// TF_DS_DRAFT_CLOCK=1, before any pass is captured: a kit without the clock kernel runs without the lines.
    pub fn useClock(dr: *Drafter, e: *const Engine, a: *prompt.Arena) !void {
        if (e.ops.gpu_clock == null) return std.log.warn("dsv41: TF_DS_DRAFT_CLOCK=1: the kit has no clock kernel, no drafter pass times", .{});
        dr.clock = .{ .buf = try a.take(Clock.words * 8) };
        std.log.info("dsv41: TF_DS_DRAFT_CLOCK=1: a line a drafter pass with its GPU time by phase", .{});
    }

    /// The last pass's TF_DS_DRAFT_CLOCK line on stderr (nothing when off); `asked`: each stream's asked depth.
    pub fn logPass(dr: *const Drafter, rank: u32, asked: []const usize, ms: f64) void {
        const k = &(dr.clock orelse return);
        var b: [Clock.line_max]u8 = undefined;
        const text = k.line(&b, rank, dr.streams, dr.steps, dr.streams * dr.n, dr.head_rows, asked, ms) catch return;
        std.debug.print("{s}\n", .{text});
    }

    /// BatchDraftGraph.run for N streams (tokens at positions q0 in slots): each stream's `steps` drafts and their
    /// confidences into drafts / confs; rings hold positions before q0; `keys` (races()) draw each stream's drafts.
    pub fn pass(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize, keys: ?[]const SampleKey, probe: ?Probe) !void {
        const N = tokens.len;
        const n = dr.n;
        const R = N * n;
        if (N == 0 or N > max_streams or R > max_rows or q0.len != N or slots.len != N) return notPorted(@src());
        if (steps == 0 or steps > n) return error.BadDraftPass;
        if (dr.head_mode == .check and N > max_streams / 2) return error.BadDraftPass; // (its buffers: useHeadRows)
        const race = if (keys) |k| blk: {
            if (k.len != N) return error.BadDraftPass;
            break :blk dr.races(e);
        } else false;
        if (dr.on_list and (dr.short == null or probe != null or dr.head_mode == .check)) return error.BadDraftPass;
        if (race) try prompt.upload(e, dr.keys, keys.?.ptr, N * @sizeOf(SampleKey));
        if (dr.on_list) {
            // its steps always race: without the streams' keys, for the best score
            const best: [max_streams]SampleKey = @splat(.{});
            if (!race) try prompt.upload(e, dr.keys, &best, N * @sizeOf(SampleKey));
            try dr.short.?.load(e);
        }
        // _body's index rows: ids [token, noise ...], positions q0 + j, window positions q0 - 1, ring bases
        var hv: [6 * max_rows]i64 = @splat(0);
        var hb: [max_rows * pick_pad]i64 = @splat(-1);
        const bw: usize = if (R > tri.decode_rows) pick_pad else n; // the pick list's columns
        for (0..N) |i| {
            if (slots[i] < 0 or slots[i] >= pool.slots) return error.BadSlot;
            for (0..n) |j| {
                const r = i * n + j;
                hv[0 * max_rows + r] = if (j == 0) tokens[i] else dr.noise;
                hv[1 * max_rows + r] = q0[i] + @as(i64, @intCast(j));
                hv[2 * max_rows + r] = q0[i] - 1;
                hv[3 * max_rows + r] = slots[i] * @as(i64, @intCast(pool.ring));
                hv[4 * max_rows + r] = 0;
                hv[5 * max_rows + r] = -1;
                for (0..n) |k| hb[r * bw + k] = @intCast(i * n + k);
            }
        }
        try prompt.upload(e, dr.rows, &hv, hv.len * 8);
        try prompt.upload(e, dr.bidx, &hb, R * bw * 8);
        // the Markov loop's out [N, steps + 1]: each stream's last token first
        const ts = steps + 1;
        var ho: [max_streams * (max_block + 1)]i64 = @splat(0);
        for (0..N) |i| ho[i * ts] = tokens[i];
        try prompt.upload(e, dr.out, &ho, N * ts * 8);
        const block = if (probe == null) dr.head_mode.block(N, n, steps) else n; // a probe reads the whole head
        if (dr.graphs != null and probe == null) try dr.graphs.?.run(dr, e, ch, pool, N, steps, race) else try dr.body(e, ch, pool, N, steps, race, probe);
        // one host read: the drafts, the confidences and (TF_DS_DRAFT_MARGIN) the margins
        try e.s.synchronize();
        var hc: [max_streams * max_block]f32 = undefined;
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(ho[0 .. N * ts]), dr.out);
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(hc[0 .. N * steps]), dr.conf);
        var hm: [max_streams * max_block]f32 = @splat(std.math.nan(f32));
        if (race) if (dr.margin) |mg| try gpu.copyD2H(e.d, std.mem.sliceAsBytes(hm[0 .. N * steps]), mg.out);
        for (0..N) |i| for (0..steps) |j| {
            dr.drafts[i][j] = ho[i * ts + 1 + j];
            dr.confs[i][j] = hc[i * steps + j];
            dr.margins[i][j] = hm[i * steps + j];
        };
        dr.streams = N;
        dr.steps = steps;
        dr.head_rows = N * block;
        if (dr.head_mode == .check and block < n) try dr.checkHead(e, N, block, ts);
        if (dr.conf_lib != null) try dr.checkConf(e, N * steps, dr.head_mode == .check and block < n);
        if (dr.clock) |*k| {
            var h: [Clock.words]u64 = undefined;
            try gpu.copyD2H(e.d, std.mem.sliceAsBytes(&h), k.buf);
            k.read(&h);
        }
    }

    /// The pass's device work for N streams of `steps` drafts, from the rows' embeddings to the confidence head (its
    /// inputs uploaded, a sampled pass's keys too): what a pass graph captures; `race` draws the steps with the keys.
    fn body(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, N: usize, steps: usize, race: bool, probe: ?Probe) !void {
        const c = e.c;
        const t = e.t;
        const n = dr.n;
        const R = N * n;
        const d = c.hidden;
        try Clock.mark(dr.clock, e, .start);
        // a failed pass drops a prefetch waiting for its gather and joins the forked ones (before its capture ends)
        errdefer if (dr.pf) |rd| {
            rd.pf_pending = null;
            rd.joinPrefetch(e) catch {};
            rd.pf_out = false;
        };
        // the streams: every row's token embedding in each stream, pre (1, 0, 0, 0)
        try tri_basic.embedInit(t, e.w.embed, dr.row(0), dr.h, dr.pre, R, d, c.hc);
        // _stages_fused
        var h = dr.h;
        var spare = dr.h_alt;
        var pre = dr.pre;
        var pre_f = dr.pre_f;
        var pending: ?u64 = null;
        var pending_fold: ?PendingFold = null;
        const can_fold = probe == null and e.ring == null and two2d(e) == null and e.comm.canFold();
        const can_fold_hcpre2 = can_fold and tri_hc.fold_mix;
        dr.owed = null;
        errdefer dr.owed = null; // a pass that fails leaves none
        dr.late = can_fold_hcpre2 and tri_hc.lateAt(R);
        for (dr.ds.blocks, 0..) |lay, j| {
            if (try Probe.reanchor(probe, j, h, pre)) {
                pending = null;
                pending_fold = null;
            }
            h = try dr.mix(e, h, &spare, &pending, &pending_fold, lay.hc_attn, pre, lay.attn_norm, dr.pre_a, R);
            try Probe.check(probe, .attn_in, j, dr.x);
            try Probe.check(probe, .attn_ring, j, pool.rings[j]);
            try dr.attention(e, ch, pool, j, R);
            try Clock.mark(dr.clock, e, .attn);
            const attn_own = e.sendOf(dr.pa, dr.ga, R * d * 4);
            try Probe.check(probe, .attn_out, j, attn_own);
            if (can_fold_hcpre2) {
                try dr.warmMoe(e, j, R);
                pending_fold = .{ .p = try dr.gatherBegin(e, attn_own, dr.ga, R * d, .at(.draft_attn, j)), .own = attn_own, .recv = dr.ga };
                pending = null;
            } else {
                if (two2d(e)) |tw| try tw.pairGather(e, dr.pa, dr.ga, R, d, 4) else {
                    try dr.warmMoe(e, j, R);
                    try dr.gather(e, attn_own, dr.ga, R * d, .at(.draft_attn, j));
                }
                try Probe.check(probe, .attn_gather, j, dr.ga);
                pending = dr.ga;
            }
            if (!can_fold_hcpre2) try Clock.mark(dr.clock, e, .gather_attn);
            h = try dr.mix(e, h, &spare, &pending, &pending_fold, lay.hc_ffn, dr.pre_a, lay.ffn_norm, pre_f, R);
            if (can_fold_hcpre2) try Clock.mark(dr.clock, e, .gather_attn); // (with its fused mix)
            try Probe.check(probe, .moe_in, j, dr.x);
            try dr.moe(e, j, R);
            try Clock.mark(dr.clock, e, .moe);
            const moe_own = e.sendOf(dr.pm, dr.gm, R * d * 4);
            try Probe.check(probe, .moe_out, j, moe_own);
            if (two2d(e)) |tw| {
                try tw.pairGather(e, dr.pm, dr.gm, R, d, 4);
                try Probe.check(probe, .moe_gather, j, dr.gm);
                pending = dr.gm;
            } else if (j + 1 == dr.ds.blocks.len and can_fold) {
                try dr.warmNext(e, j);
                const p = try dr.gatherBegin(e, moe_own, dr.gm, R * d, .at(.draft_moe, j));
                if (!try e.comm.gatherEndHcPost(p, moe_own, h, h, dr.post, dr.comb, R, d, e.s)) {
                    try e.comm.gatherEnd(p, e.s);
                    try tri_basic.hcPost(t, dr.gm, h, dr.post, dr.comb, h, e.world, R, d);
                }
                pending = null;
            } else if (can_fold_hcpre2) {
                try dr.warmNext(e, j);
                pending_fold = .{ .p = try dr.gatherBegin(e, moe_own, dr.gm, R * d, .at(.draft_moe, j)), .own = moe_own, .recv = dr.gm };
                pending = null;
            } else {
                try dr.warmNext(e, j);
                try dr.gather(e, moe_own, dr.gm, R * d, .at(.draft_moe, j));
                try Probe.check(probe, .moe_gather, j, dr.gm);
                pending = dr.gm;
            }
            try Clock.mark(dr.clock, e, .gather_moe); // (the last stage's with its fused post)
            std.mem.swap(u64, &pre, &pre_f);
        }
        if (pending) |gp| try tri_basic.hcPost(t, gp, h, dr.post, dr.comb, h, e.world, R, d);
        const S = dr.ds.blocks.len;
        try Probe.check(probe, .stages_h, S, h);
        try Probe.check(probe, .stages_pre, S, pre);
        // the head on every row (this rank's columns: the Markov loop scores them without a gather), or on each stream's
        // first `steps` rows alone (TF_DS_DRAFT_HEAD_ROWS; its check: on both, the trimmed rows after the whole ones)
        const block = if (probe == null) dr.head_mode.block(N, n, steps) else n;
        const check = block < n and dr.head_mode == .check;
        if (block == n or check) {
            try tri_basic.collapse(t, h, pre, dr.xc, R, d);
            try tri_basic.rmsnorm(t, dr.xc, d, dr.ds.norm, dr.xn, d, c.eps, R, d);
            if (dr.on_list) try dr.short.?.head(t, dr.xn, R) else try prompt.grouped(e, ch, R, &.{e.w.head}, &.{dr.xn}, &.{d}, &.{dr.local}, &.{e.w.head.n}, &.{.f32});
        }
        const at: usize = if (check) R else 0; // the first row of the head the steps and the confidences read
        const xc = dr.xc + at * d * 2;
        const local = dr.local + at * e.w.head.n * 4;
        if (block < n) {
            const xn = dr.xn + at * d * 2;
            if (N == 1) {
                try tri_basic.collapse(t, h, pre, xc, block, d);
            } else {
                // every row collapsed (one small launch) into the norm's buffer, then the streams' rows packed
                try tri_basic.collapse(t, h, pre, xn, R, d);
                try e.ops.copyRows(e.s, xn, n * d * 2, xc, block * d * 2, block * d * 2, N);
            }
            try tri_basic.rmsnorm(t, xc, d, dr.ds.norm, xn, d, c.eps, N * block, d);
            if (dr.on_list) try dr.short.?.head(t, xn, N * block) else try prompt.grouped(e, ch, N * block, &.{e.w.head}, &.{xn}, &.{d}, &.{local}, &.{e.w.head.n}, &.{.f32});
        }
        try Clock.mark(dr.clock, e, .head);
        try Probe.check(probe, .local, S, dr.local);
        // the Markov loop: out [N, steps + 1], each stream's last token first
        const ts = steps + 1;
        var g: MarkovGather = .{ .e = e, .dst = dr.mg };
        const rc: ?tri_markov.Race = if (race) .{ .f = t.aux.?.markov_race.?, .keys = dr.keys, .parts = dr.race_parts, .margin = dr.margin } else null;
        if (check) {
            // the whole head's drafts beside them, from the same last tokens
            try e.ops.copyRows(e.s, dr.out, N * ts * 8, dr.wholeOut(), N * ts * 8, N * ts * 8, 1);
            try dr.mk.steps(t, dr.local, dr.wholeOut(), ts, N, n, steps, dr.msc, .{ .ctx = &g, .run = MarkovGather.run }, rc);
        }
        const gather_bests: tri_markov.Gather = .{ .ctx = &g, .run = MarkovGather.run };
        if (dr.on_list) {
            try dr.short.?.steps(t, &dr.mk, dr.keys, dr.msc.send, dr.out, ts, N, block, steps, gather_bests, if (race) dr.margin else null);
        } else try dr.mk.steps(t, local, dr.out, ts, N, block, steps, dr.msc, gather_bests, rc);
        try Clock.mark(dr.clock, e, .markov);
        try Probe.check(probe, .markov, S, dr.out);
        if (check) try dr.confidences(e, ch, dr.xc, n, dr.wholeOut(), dr.wholeConf(), N, steps);
        try dr.confidences(e, ch, xc, block, dr.out, dr.conf, N, steps);
        try Clock.mark(dr.clock, e, .conf);
        if (dr.pf) |rd| try rd.joinPrefetch(e); // (a graph ends with its every stream joined)
    }

    /// The confidence head into conf fp32 [N * steps]: [xc (fp32), the embedding rows the steps read (fp32)] @ conf^T, a
    /// stream's first steps rows of its `block` in xc, the tokens of `out` [N, steps + 1]. (pub: the GPU test runs it.)
    pub fn confidences(dr: *Drafter, e: *const Engine, ch: *const Chunk, xc: u64, block: usize, out: u64, conf: u64, N: usize, steps: usize) !void {
        const f = dr.conf_kernel orelse return dr.confLibrary(e, ch, xc, block, out, conf, N, steps);
        if (dr.conf_lib) |lib| try dr.confLibrary(e, ch, xc, block, out, lib + (conf - dr.conf), N, steps);
        try gpu.fill8Async(e.d, e.s.handle, ch.invalid, 0, 4);
        try confRows(e.t, f, .{
            .xc = xc, .emb = dr.ds.markov_embed, .tok = out, .w = dr.confw, .out = conf, .invalid = ch.invalid,
            .n_rows = @intCast(N * steps), .steps = @intCast(steps), .block = @intCast(block), .vocab = @intCast(e.c.vocab),
        });
    }

    /// The same by hipBLAS on fp32 copies of the rows (TF_DS_DRAFT_CONF off).
    fn confLibrary(dr: *Drafter, e: *const Engine, ch: *const Chunk, xc: u64, block: usize, out: u64, conf: u64, N: usize, steps: usize) !void {
        const c = e.c;
        const d = c.hidden;
        const ts = steps + 1;
        const rank = c.markov_rank;
        const w = d + rank;
        try gpu.fill8Async(e.d, e.s.handle, ch.invalid, 0, 4);
        for (0..N) |i| {
            try e.ops.gatherRows(e.s, dr.ds.markov_embed, c.vocab, out + i * ts * 8, dr.embs + i * steps * rank * 2, rank * 2, steps, ch.invalid);
            try e.ops.toF32(e.s, xc + i * block * d * 2, dr.xcf + i * steps * d * 4, steps * d);
        }
        try e.ops.toF32(e.s, dr.embs, dr.ef, N * steps * rank);
        try e.ops.copyRows(e.s, dr.xcf, d * 4, dr.conf_in, w * 4, d * 4, N * steps);
        try e.ops.copyRows(e.s, dr.ef, rank * 4, dr.conf_in + d * 4, w * 4, rank * 4, N * steps);
        try e.blas.xv(dr.conf_in, dr.confw, conf, N * steps, w);
    }

    /// TF_DS_DRAFT_CONF=check, after a synchronized pass: the kernel's confidences are hipBLAS's bytes, `whole`: the whole
    /// head's too. A difference, or a comparison that cannot run, ends the pair: either rank can meet it.
    fn checkConf(dr: *Drafter, e: *const Engine, rows: usize, whole: bool) !void {
        dr.compareConf(e, rows, whole) catch |err| {
            std.log.err("dsv41: TF_DS_DRAFT_CONF=check: {d} rows: {s}", .{ rows, @errorName(err) });
            e.comm.abort(.device_fault);
            return error.CollectiveFailed;
        };
        dr.conf_checked += 1;
        if (dr.conf_checked == 1 or dr.conf_checked % 256 == 0) std.log.info("dsv41: TF_DS_DRAFT_CONF=check: {d} passes equal hipBLAS's (last: {d} rows)", .{ dr.conf_checked, rows });
    }

    fn compareConf(dr: *const Drafter, e: *const Engine, rows: usize, whole: bool) !void {
        const at = [_]u64{ dr.conf, dr.wholeConf() };
        for (at[0..if (whole) 2 else 1]) |conf| {
            var a: [max_rows]u32 = undefined;
            var b: [max_rows]u32 = undefined;
            try gpu.copyD2H(e.d, std.mem.sliceAsBytes(a[0..rows]), conf);
            try gpu.copyD2H(e.d, std.mem.sliceAsBytes(b[0..rows]), dr.conf_lib.? + (conf - dr.conf));
            for (a[0..rows], b[0..rows], 0..) |x, y, r| if (x != y) {
                std.log.err("dsv41: TF_DS_DRAFT_CONF=check: row {d}: {x:0>8}, hipBLAS {x:0>8}", .{ r, x, y });
                return error.ConfidencesDiffer;
            };
        }
    }

    /// check: where the whole head's confidences go, the later half of `conf`.
    fn wholeConf(dr: *const Drafter) u64 {
        return dr.conf + max_rows / 2 * 4;
    }

    /// check: where the whole head's drafts go, the later half of `out`.
    fn wholeOut(dr: *const Drafter) u64 {
        return dr.out + max_streams / 2 * (max_block + 1) * 8;
    }

    /// check, after a synchronized pass: the trimmed head's logits (this rank's columns), the drafts and the confidences
    /// are the whole one's bytes. A difference, or a comparison that cannot run, ends the pair: either rank can meet it.
    fn checkHead(dr: *Drafter, e: *const Engine, N: usize, block: usize, ts: usize) !void {
        dr.compareHeads(e, N, block, ts) catch |err| {
            std.log.err("dsv41: TF_DS_DRAFT_HEAD_ROWS=check: {d} streams, {d} steps: {s}", .{ N, block, @errorName(err) });
            e.comm.abort(.device_fault);
            return error.CollectiveFailed;
        };
        dr.head_checked += 1;
        if (dr.head_checked == 1 or dr.head_checked % 256 == 0) std.log.info("dsv41: TF_DS_DRAFT_HEAD_ROWS=check: {d} trimmed passes equal the whole head's (last: {d} streams, {d} of {d} rows)", .{ dr.head_checked, N, N * block, N * dr.n });
    }

    fn compareHeads(dr: *Drafter, e: *const Engine, N: usize, block: usize, ts: usize) !void {
        const R = N * dr.n;
        const row_bytes: usize = @as(usize, e.w.head.n) * 4;
        const gpa = std.heap.page_allocator;
        const host = try gpa.alloc(u8, (R + N * block) * row_bytes);
        defer gpa.free(host);
        try gpu.copyD2H(e.d, host, dr.local);
        if (headRowDiff(host[0 .. R * row_bytes], host[R * row_bytes ..], row_bytes, N, dr.n, block) != null) return error.HeadRowsDiffer;
        inline for (.{ .{ i64, dr.out, dr.wholeOut(), N * ts, error.DraftsDiffer }, .{ u32, dr.conf, dr.wholeConf(), N * block, error.ConfidencesDiffer } }) |x| {
            var a: [max_streams * (max_block + 1)]x[0] = undefined;
            var b: [max_streams * (max_block + 1)]x[0] = undefined;
            try gpu.copyD2H(e.d, std.mem.sliceAsBytes(a[0..x[3]]), x[1]);
            try gpu.copyD2H(e.d, std.mem.sliceAsBytes(b[0..x[3]]), x[2]);
            if (!std.mem.eql(x[0], a[0..x[3]], b[0..x[3]])) return x[4];
        }
    }

    pub const PendingFold = struct { p: coll.Coll.Pending, own: u64, recv: u64 };

    /// pre_mix of _stages_fused: hc_pre2 of the streams h with the pending gathered partials posted in (into the spare
    /// buffer, which becomes the streams; no side stream in the drafter); returns the streams.
    pub fn mix(dr: *Drafter, e: *const Engine, h: u64, spare: *u64, pending: *?u64, pending_fold: *?PendingFold, params: [3]u64, pre_in: u64, norm: u64, pre_out: u64, R: usize) !u64 {
        const c = e.c;
        if (pending_fold.*) |pf| {
            pending_fold.* = null;
            const h_out = spare.*;
            if (tri_hc.lateAt(R) and try e.comm.gatherEndHcRow(pf.p, pf.own, h, h_out, dr.post, dr.comb, pre_in, norm, dr.x, c.eps, R, c.hidden, e.s)) {
                spare.* = h;
                dr.owed = .{ .src = h_out, .fn_w = params[0], .scale = params[1], .base = params[2], .pre_out = pre_out, .post = dr.post, .comb = dr.comb, .part = dr.part, .rows = R };
                return h_out;
            }
            if (try e.comm.gatherEndHcMixPart(pf.p, pf.own, h, h_out, dr.post, dr.comb, params[0], dr.part, R, c.hidden, e.s)) {
                spare.* = h;
                return tri_hc.hcPre2Finish(e.t, h_out, params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, null, R, c.hidden);
            }
            try e.comm.gatherEnd(pf.p, e.s);
            const out = try tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, .{ .gathered = pf.recv, .world = e.world, .h_out = h_out }, null, R, c.hidden);
            spare.* = h;
            return out;
        }
        if (pending.*) |gp| {
            const out = try tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, .{ .gathered = gp, .world = e.world, .h_out = spare.* }, null, R, c.hidden);
            pending.* = null;
            spare.* = h;
            return out;
        }
        return tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, null, null, R, c.hidden);
    }

    /// BatchDraftGraph._attention (fused): stage j's attention partial pa [R, D] fp32 from its mixed rows x.
    fn attention(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, j: usize, R: usize) !void {
        const c = e.c;
        const t = e.t;
        const lay = dr.ds.blocks[j];
        const hd = c.head_dim;
        const rd = c.rope_dim;
        const hl = lay.wq_b.n / hd; // the block's heads (TP2's on a 2D node too)
        const rope = e.plain; // a window-only stage (Model._cs: ratio 0)
        const pos = dr.row(1);
        // attn_in(comp=False): wq_a and wkv, one group
        try prompt.grouped(e, ch, R, &.{ lay.wq_a, lay.wkv }, &.{ dr.x, dr.x }, &.{ c.hidden, c.hidden }, &.{ dr.qa, dr.ykv }, &.{ lay.wq_a.n, hd }, &.{ .bf16, .bf16 });
        // q_proj with rope (rot_q): q's RMSNorm writes wq_b's rotated rows; wq_b's epilogue applies q's RoPE
        const rot = [_]tri_norm.Rot{.{ .suh = lay.wq_b.suh, .h = dr.xhq }};
        try tri_norm.rmsnormRot(t, dr.qa, lay.wq_a.n, lay.q_norm, c.eps, &rot, dr.qr, lay.wq_a.n, R, lay.wq_a.n);
        var qc = [_]exl3_linear.Call{.{ .layer = lay.wq_b, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = dr.xhq, .y = dr.q, .ldy = @intCast(lay.wq_b.n), .y_dtype = .bf16, .counters = 0, .rope = .{ .cos = rope.cos, .sin = rope.sin, .pos = pos, .hd = @intCast(hd), .rd = @intCast(rd) } }};
        try prompt.groupedRotated(e, ch, R, &qc);
        try dr.warmOut(e, j);
        // the block rows' keys: normed and roped, stored nowhere (ring row -1)
        const plane_rows = pool.slots * pool.ring;
        try tri_norm.kvNormRope(t, dr.ykv, lay.kv_norm, rope.cos, rope.sin, pos, pool.rings[j], plane_rows, dr.row(5), c.eps, true, rd, dr.kvb, R, hd);
        // each row sees its stream's 128 newest absorbed positions (to q0 - 1) and every block row of its stream
        try tri_attn.sparseAttn(t, .{
            .q = dr.q,
            .out = dr.o,
            .rows = R,
            .h = hl,
            .hd = hd,
            .sink = lay.sink,
            .wsrc = pool.rings[j],
            .wsrc_rows = plane_rows,
            .wlo = dr.wlo,
            .ring = true,
            .comp = .{ .bf16 = dr.kvb },
            .idx = dr.bidx,
            .n_idx = dr.n,
            .pos = dr.row(2),
            .scale = prompt.scale(hd),
            .window = c.window,
            .wbase = dr.row(3),
            .cbase = dr.row(4),
            .ring_rows = pool.ring,
            .parts = .{ .pm = dr.pm_, .pl = dr.pl_, .po = dr.po_ },
        });
        try tri_norm.ropeHeads(t, dr.o, rope.cos, rope.sin, pos, rd, true, R, hl, hd);
        // wo_ab: wo_a's inputs rotated from o's column blocks, its epilogue writing wo_b's rotated rows; wo_b (fp32)
        var calls: [exl3_linear.gmax]exl3_linear.Call = undefined;
        const uw = lay.groups * lay.wo_a[0].n;
        const gw = hl * hd / lay.groups;
        var col: usize = 0;
        var off: usize = 0;
        for (lay.wo_a[0..lay.groups], 0..) |wo, gi| {
            calls[gi] = .{ .layer = wo, .x = dr.o + gi * gw * 2, .ldx = @intCast(hl * hd), .x_dtype = .bf16, .xh = ch.gxh + off * 2, .y = dr.u + col * 2, .ldy = @intCast(uw), .y_dtype = .bf16, .counters = try prompt.counterOf(ch, wo), .rot = .{ .suh = lay.wo_b.suh, .xh = dr.xb, .ldr = @intCast(lay.wo_b.k), .off = @intCast(col) } };
            col += wo.n;
            off += R * wo.k;
        }
        try exl3_linear.rotMany(e.lin, e.s, calls[0..lay.groups], R, true);
        // (on HIP the attention gather's own block: an in-place gather, Engine.sendOf)
        try prompt.groupedPair(e, ch, R, calls[0..lay.groups], .{ .layer = lay.wo_b, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = dr.xb, .y = e.sendOf(dr.pa, dr.ga, R * c.hidden * 4), .ldy = @intCast(lay.wo_b.n), .y_dtype = .f32, .counters = 0 });
    }

    /// Model.moe(lay, x, topk) of a pass's rows: the gate's chunk sums (rowmm_gate; past decode_rows rows the gate's fp32
    /// matmul), the routing at the stages' top-k with the shared expert in every row's last slot, the routed experts'
    /// decode path on the stages' own scratch.
    fn moe(dr: *Drafter, e: *const Engine, j: usize, R: usize) !void {
        const c = e.c;
        const lay = dr.ds.blocks[j];
        const ne: usize = lay.experts.count - 1;
        var kc: usize = 0;
        if (R <= tri.decode_rows) {
            kc = try tri_norm.rowmmGate(e.t, dr.x, c.hidden, lay.gate_w, dr.gl, R, c.hidden, ne);
        } else {
            // x.float() @ gate_w.float().t() through cuBLAS, then the plain routing
            try e.ops.toF32(e.s, dr.x, dr.xf, R * c.hidden);
            try e.blas.xwT(dr.xf, dr.gate_f[j], dr.gl, R, c.hidden, ne);
        }
        try tri_norm.route(e.t, dr.gl, kc, lay.gate_b, dr.topk, c.routed_scaling, lay.experts.count - 1, dr.pick, dr.mw, R, ne, dr.slots_moe);
        // routed(): fewer than EXACT_ROWS rows take the decode window's fused path, more the chunk's (13+ streams)
        // (on HIP the MoE gather's own block: an in-place gather, Engine.sendOf)
        const pm = e.sendOf(dr.pm, dr.gm, R * c.hidden * 4);
        if (R < exl3_experts.exact_rows) return exl3_experts.decode(e.ex, e.s, lay.experts, dr.xsd, dr.x, c.hidden, dr.pick, dr.mw, pm, R, c.swiglu_limit);
        try exl3_experts.prompt(e.ex, e.s, lay.experts, dr.xs, dr.x, c.hidden, dr.pick, dr.mw, pm, R, c.swiglu_limit);
    }
};

/// MultiDecoder._depth: the most drafts a stream verifies in a round of `live` streams (TF_DS_PARALLEL_DEPTH unset:
/// 5, 5, 3, 3), at most the engine's drafts and the rows a stream may take of a round (max_rows / live - 1).
pub fn depth(live: usize, drafts: usize, round_rows: usize) usize {
    const by = [_]usize{ 5, 5, 3, 3 };
    const k = by[@min(live, by.len) - 1];
    return @min(@min(k, drafts), (round_rows / @max(live, 1)) -| 1);
}

/// The batched pass's Markov steps for N drafting streams (BatchDraftGraph's `steps` under the served "conf" policy):
/// as deep as any round with N or more live streams may verify.
pub fn passSteps(n_streams: usize, slots: usize, drafts: usize, round_rows: usize, block: usize) usize {
    var s: usize = 0;
    var live = n_streams;
    while (live <= slots) : (live += 1) s = @max(s, depth(live, drafts, round_rows));
    return @max(1, @min(block, s));
}

/// The served ROUND_MS table (TF_DS_ROUND_MS unset): a round's forward ms by its rows, and DRAFT_MS: GB10's (Spark),
/// a reference, never an AMD measurement (scheduler_costs.zig).
pub const round_ms = scheduler_costs.spark_round_ms;
pub const draft_ms = scheduler_costs.spark_draft_ms;

/// MultiDecoder._choose_k: the k in 0 .. kmax with the most expected tokens a millisecond (1 + the prefix survivals'
/// sum, survival the sigmoid of each confidence, over the round's cost in `profile` with the other streams at their
/// table depth), in Python's float64 arithmetic (libm's exp, as Python's math.exp calls it); the first best wins.
/// Every caller names its profile: the measured one (Model.costs) or, replaying a recorded GB10 run, scheduler_costs.spark.
pub fn chooseK(conf: []const f32, kmax: usize, live: usize, drafts: usize, round_rows: usize, profile: scheduler_costs.Profile) !usize {
    if (live == 0 or live > max_streams or round_rows == 0 or round_rows > max_absorb) return error.BadDraftSelection;
    const others = (live - 1) * (depth(live, drafts, round_rows) + 1);
    return profile.choose(conf, kmax, live, others);
}

test "chooseK on the GB10 profile is the served _choose_k it replaced" {
    // the served loop and table as they stood before scheduler_costs.zig, kept here as the reference
    const served = struct {
        const table_ms = [_]f64{ 30.0, 35.2, 39.9, 44.9, 48.6, 52.1, 55.6, 59.1, 62.7, 66.3, 69.6, 72.9, 75.5, 78.2, 81.3, 84.4, 87.5, 90.6, 93.7, 96.8, 99.9, 103.0, 106.1, 109.2 };
        const pass_ms: f64 = 3.5;
        extern "c" fn exp(x: f64) f64;
        fn k(conf: []const f32, kmax: usize, live: usize, drafts: usize, round_rows: usize) usize {
            const others = (live - 1) * (depth(live, drafts, round_rows) + 1);
            var best: usize = 0;
            var best_v: f64 = -1.0;
            var surv: f64 = 1.0;
            var exp_tokens: f64 = 1.0;
            for (0..kmax + 1) |kk| {
                if (kk > 0) {
                    surv *= 1.0 / (1.0 + exp(-@as(f64, conf[kk - 1])));
                    exp_tokens += surv;
                }
                const rows = @min(table_ms.len, others + kk + 1);
                const v = exp_tokens * @as(f64, @floatFromInt(live)) / (table_ms[rows - 1] + pass_ms);
                if (v > best_v) {
                    best = kk;
                    best_v = v;
                }
            }
            return best;
        }
    };
    var x: u64 = 0x9E3779B97F4A7C15;
    var conf: [5]f32 = undefined;
    for (0..2000) |t| {
        for (&conf) |*c| {
            x = x *% 6364136223846793005 +% 1442695040888963407;
            c.* = @as(f32, @floatFromInt(@as(i32, @intCast(x >> 52)) - 2048)) / 256.0; // -8 .. 8
        }
        const live = 1 + t % 4;
        const rows: usize = if (t % 3 == 0) 48 else 16;
        const kmax = @min(depth(live, 5, rows), 5);
        try std.testing.expectEqual(served.k(&conf, kmax, live, 5, rows), try chooseK(&conf, kmax, live, 5, rows, scheduler_costs.spark));
    }
}

test "draft depths and pass steps as multi.py takes them" {
    // 16-row rounds, 5 drafts: 5 alone or beside one other stream, 3 at three or four
    try std.testing.expectEqual(@as(usize, 5), depth(1, 5, 16));
    try std.testing.expectEqual(@as(usize, 5), depth(2, 5, 16));
    try std.testing.expectEqual(@as(usize, 3), depth(3, 5, 16));
    try std.testing.expectEqual(@as(usize, 3), depth(4, 5, 16));
    try std.testing.expectEqual(@as(usize, 5), passSteps(1, 4, 5, 16, 5));
    try std.testing.expectEqual(@as(usize, 5), passSteps(2, 4, 5, 16, 5));
    try std.testing.expectEqual(@as(usize, 3), passSteps(3, 4, 5, 16, 5));
    try std.testing.expectEqual(@as(usize, 3), passSteps(4, 4, 5, 16, 5));
}

test "TF_DS_DRAFT_PREFETCH: each stage's gather forks the next weights between its begin and end; off, the plain gather" {
    if (gpu.backend != .hip) return error.SkipZigTest; // the fake runtime below is HIP's
    const F = struct {
        var log: [32]u8 = undefined;
        var n: usize = 0;
        var driver: gpu.Driver = undefined;
        fn push(k: u8) void {
            log[n] = k;
            n += 1;
        }
        fn record(_: gpu.abi.Event, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            push('R');
            return 0;
        }
        fn wait(_: gpu.abi.Stream, _: gpu.abi.Event, _: c_uint) callconv(.c) gpu.abi.Result {
            push('W');
            return 0;
        }
        var last: @import("ops.zig").Prefetch = undefined;
        var fail = false;
        var plain: usize = 0; // launches whose argument bytes hold Prefetch.mode 0
        fn launch(_: gpu.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: gpu.abi.Stream, args: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
            last = @as(*const @import("ops.zig").Prefetch, @ptrCast(@alignCast(args.?[0].?))).*;
            plain += @intFromBool(last.mode == 0);
            push('L');
            return 0;
        }
        fn all(_: *anyopaque, _: gpu.Stream, _: coll.Site, _: u64, _: u64, _: usize) coll.Error!void {
            push('G');
        }
        fn begin(_: *anyopaque, _: gpu.Stream, _: coll.Site, _: u64, _: u64, _: usize) coll.Error!void {
            push('B');
        }
        fn end(_: *anyopaque, _: gpu.Stream) coll.Error!void {
            push('E');
        }
        fn abort(_: *anyopaque, _: coll.Reason) void {
            push('A');
        }
        fn close(_: *anyopaque) void {}
        fn before(_: gpu.Function, _: gpu.Config, _: *const gpu.Args) gpu.Error!void {
            if (fail) return error.OutOfDeviceMemory;
        }
        fn expect(want: []const u8) !void {
            defer n = 0;
            try std.testing.expectEqualStrings(want, log[0..n]);
        }
    };
    const saved = gpu.launch.before;
    defer gpu.launch.before = saved;
    gpu.launch.before = F.before;
    F.driver.api.hipEventRecord = F.record;
    F.driver.api.hipStreamWaitEvent = F.wait;
    F.driver.api.hipModuleLaunchKernel = F.launch;
    const d = &F.driver;
    var fk: u8 = 0;
    const vt: coll.Coll.VTable = .{ .all_gather = F.all, .abort = F.abort, .close = F.close, .gather_begin = F.begin, .gather_end = F.end };
    const cm: coll.Coll = .{ .ptr = &fk, .vtable = &vt, .rank = 0, .world = 2, .capturable = true };
    var o: @import("ops.zig").Ops = undefined;
    o.l2_prefetch = .{ .d = d, .handle = @ptrFromInt(0x90) };
    var c: @import("config.zig").Config = undefined;
    c.hidden = 5120;
    c.hc = 4;
    const lin = struct {
        fn f(words: u64, k: u32, n: u32) weights.Linear {
            return .{ .words = words, .suh = 0, .svh = 0, .k = k, .n = n, .k2 = 8 };
        }
    }.f;
    var w: weights.Weights = undefined;
    w.head = lin(0x9000_0000, 5120, 64640);
    var blocks: [2]weights.Layer = .{ .{ .idx = 40, .ratio = 0 }, .{ .idx = 41, .ratio = 0 } };
    for (&blocks, 0..) |*b, i| {
        const at = 0x1000_0000 * @as(u64, i + 1);
        b.hc_attn[0] = at;
        b.hc_ffn[0] = at + 0x100_0000;
        b.wq_a = lin(at + 0x200_0000, 5120, 1280);
        b.wkv = lin(at + 0x300_0000, 5120, 512);
        b.wq_b = lin(at + 0x400_0000, 1280, 16384);
        b.groups = 4;
        for (b.wo_a[0..4], 0..) |*wo, g| wo.* = lin(at + 0x900_0000 + 0x10_0000 * @as(u64, g), 4096, 1024);
        b.wo_b = lin(at + 0xa00_0000, 4096, 5120);
        b.gate_w = at + 0x500_0000;
        b.experts.count = 257;
        b.experts.shared_gate = .{ at + 0x600_0000, 1 << 20 };
        b.experts.shared_up = .{ at + 0x700_0000, 1 << 20 };
        b.experts.shared_down = .{ at + 0x800_0000, 1 << 20 };
    }
    var e: Engine = undefined;
    e.s = .{ .d = d, .handle = @ptrFromInt(0x10) };
    e.comm = &cm;
    e.ops = &o;
    e.c = &c;
    e.w = &w;
    e.ring = null;
    e.two = null;
    var rd: round.Round = undefined;
    rd.pf = null;
    rd.pf_out = false;
    rd.pf_pending = null;
    rd.owed = null;
    var dr: Drafter = undefined;
    dr.owed = null;
    dr.late = false;
    dr.ds.blocks = &blocks;
    dr.gate_f = @splat(0xf000_0000);
    dr.pf = null;
    dr.pf_wo = false;

    // off: nothing waits, the plain gathers
    try dr.warmMoe(&e, 0, 5);
    try dr.warmOut(&e, 0);
    try dr.gather(&e, 0x5000, 0x6000, 96, .at(.draft_attn, 0));
    try dr.warmNext(&e, 0);
    try dr.gather(&e, 0x5000, 0x6000, 96, .at(.draft_moe, 0));
    try F.expect("GG");
    // on without the rounds' prefetch: refused
    try std.testing.expectError(error.BadSetting, dr.usePrefetch(&e, &rd, .gathers));
    try dr.usePrefetch(&e, &rd, .off);
    try std.testing.expect(dr.pf == null);

    rd.pf = .{ .d = d, .handle = @ptrFromInt(0x20) };
    rd.pf_fork = .{ .d = d, .handle = @ptrFromInt(0x30) };
    rd.pf_join = .{ .d = d, .handle = @ptrFromInt(0x40) };
    try dr.usePrefetch(&e, &rd, .gathers);
    try dr.warmOut(&e, 0); // 1: nothing behind wq_b
    try F.expect("");
    // the MoE half's weights under the attention gather: the gate as the kernel of that row count reads it
    for ([_]usize{ 16, 20 }) |R| {
        try dr.warmMoe(&e, 1, R);
        const a = rd.pf_pending.?;
        // (the fp32 gate leaves the 8 MiB no room for all three of the shared expert's)
        try std.testing.expectEqual(@as(c_int, if (R == 16) 5 else 4), a.n);
        try std.testing.expectEqual(blocks[1].hc_ffn[0], a.ptr[0]);
        try std.testing.expectEqual(if (R == 16) blocks[1].gate_w else dr.gate_f[1], a.ptr[1]);
        try std.testing.expectEqual(@as(u64, 256 * 5120) * @as(u64, if (R == 16) 2 else 4), a.bytes[1]);
        try std.testing.expectEqual(blocks[1].experts.shared_gate[0], a.ptr[2]);
        try F.expect("");
        try dr.gather(&e, 0x5000, 0x6000, 96, .at(.draft_attn, 1));
        try F.expect("BRWLRE");
    }
    // TF_COLL_FOLD_LATE: without the mixing weights, whose mix runs a gather later, and with that much less in all
    dr.late = true;
    for ([_]bool{ true, false }, [_]u64{ round.prefetch_budget / 2, round.prefetch_budget }) |moe_half, budget| {
        try if (moe_half) dr.warmMoe(&e, 1, 16) else dr.warmNext(&e, 0);
        var all: u64 = 0;
        for (rd.pf_pending.?.bytes) |b| all += b;
        try std.testing.expect(all <= budget - round.hcFnBytes(&c));
        try std.testing.expectEqual(if (moe_half) blocks[1].gate_w else blocks[1].wq_a.words, rd.pf_pending.?.ptr[0]);
        rd.pf_pending = null;
    }
    dr.late = false;
    // the next stage's under a MoE gather, at most the rounds' budget; the head's first bytes under the last one
    try dr.warmNext(&e, 0);
    var sum: u64 = 0;
    for (rd.pf_pending.?.bytes) |b| sum += b;
    try std.testing.expect(sum <= round.prefetch_budget);
    try std.testing.expectEqual(blocks[1].hc_attn[0], rd.pf_pending.?.ptr[0]);
    try std.testing.expectEqual(blocks[1].wq_a.words, rd.pf_pending.?.ptr[1]);
    try dr.gather(&e, 0x5000, 0x6000, 96, .at(.draft_moe, 0));
    try F.expect("BRWLRE");
    try dr.warmNext(&e, 1);
    try std.testing.expectEqual(@as(c_int, 1), rd.pf_pending.?.n);
    try std.testing.expectEqual(w.head.words, rd.pf_pending.?.ptr[0]);
    try std.testing.expectEqual(round.prefetch_budget, rd.pf_pending.?.bytes[0]);
    // (the last stage's folded gather begins and ends apart)
    _ = try rd.gatherBeginPf(&e, 0x5000, 0x6000, 96, .at(.draft_moe, 1));
    try F.expect("BRWLR");
    try std.testing.expectEqual(@as(usize, 4), F.plain); // every fork above
    try rd.joinPrefetch(&e);
    try F.expect("W");
    try std.testing.expect(!rd.pf_out and rd.pf_pending == null);
    // 2: wo_a and wo_b at once behind wq_b, at most the rounds' budget, no gather waited for; the gathers as under 1
    try dr.usePrefetch(&e, &rd, .all);
    try dr.warmOut(&e, 0);
    try F.expect("RWLR");
    try std.testing.expectEqual(blocks[0].wo_a[0].words, F.last.ptr[0]);
    try std.testing.expectEqual(blocks[0].wo_b.words, F.last.ptr[4]);
    try std.testing.expectEqual(@as(c_int, 5), F.last.n);
    sum = 0;
    for (F.last.bytes[0..5]) |b| sum += b;
    try std.testing.expect(sum <= round.prefetch_budget);
    try std.testing.expect(rd.pf_out and rd.pf_pending == null);
    try dr.warmMoe(&e, 0, 5);
    try dr.gather(&e, 0x5000, 0x6000, 96, .at(.draft_attn, 0));
    try F.expect("BRWLRE");
    try rd.joinPrefetch(&e);
    try F.expect("W");
    // a fork that fails behind wq_b ends the pair: the peer may already wait in the stage's gather
    F.fail = true;
    defer F.fail = false;
    try std.testing.expectError(error.CollectiveFailed, dr.warmOut(&e, 0));
    try F.expect("RWA");
}

test "TF_COLL_FOLD_HCPRE2: a drafter pass's fold leaves the finish and the streams of the two launches; refused, it is them" {
    const gpa = std.testing.allocator;
    var c: @import("config.zig").Config = undefined;
    c.hidden = 5120;
    c.hc = 4;
    c.eps = 1e-20;
    c.hc_eps = 1e-6;
    c.hc_iters = 20;
    var f: round.FoldFake = .{};
    const cm = f.comm();
    var e: Engine = undefined;
    e.c = &c;
    e.s = undefined;
    e.comm = &cm;
    e.world = 2;
    var dr: Drafter = undefined;
    dr.x = 0x10_0000;
    dr.post = 0x20_0000;
    dr.comb = 0x30_0000;
    dr.part = 0x40_0000;
    const params: [3]u64 = .{ 0x50_0000, 0x60_0000, 0x70_0000 };
    const h: u64 = 0x80_0000;
    const other: u64 = 0x90_0000;
    const own: u64 = 0xa0_0000;
    for ([_]usize{ 5, 10, 15, 20 }) |R| { // a pass's rows: five a stream
        var logs: [3]tri.Log = @splat(.{ .gpa = gpa });
        defer for (&logs) |*l| l.deinit();
        for (&logs, 0..) |*l, form| {
            e.t = .{ .log = l };
            var spare = other;
            var pending: ?u64 = null;
            var pending_fold: ?Drafter.PendingFold = null;
            f.takes = form == 1;
            const p = try cm.gatherBegin(.at(.draft_attn, 0), own, own, R * 5120, .f32, e.s);
            if (form == 0) {
                try cm.gatherEnd(p, e.s);
                pending = own;
            } else pending_fold = .{ .p = p, .own = own, .recv = own };
            const out = try dr.mix(&e, h, &spare, &pending, &pending_fold, params, 0xb0_0000, 0xc0_0000, 0xd0_0000, R);
            try std.testing.expectEqual(other, out);
            try std.testing.expectEqual(h, spare);
            try std.testing.expect(pending == null and pending_fold == null);
            try f.expect(([_][]const u8{ "BE", "BF", "BFE" })[form]);
        }
        try std.testing.expectEqualStrings("_hc_mix_part", logs[0].items.items[0].name);
        try round.FoldFake.sameLaunches(&logs[0], 1, &logs[1]);
        try round.FoldFake.sameLaunches(&logs[0], 0, &logs[2]);
    }
}

test "TF_DS_DRAFT_PREFETCH: 0, 1, 2, unset off, anything else refused" {
    try std.testing.expectEqual(PrefetchMode.off, try PrefetchMode.parse(null));
    try std.testing.expectEqual(PrefetchMode.off, try PrefetchMode.parse("0"));
    try std.testing.expectEqual(PrefetchMode.gathers, try PrefetchMode.parse("1"));
    try std.testing.expectEqual(PrefetchMode.all, try PrefetchMode.parse("2"));
    for ([_][]const u8{ "", "3", "on", "2 " }) |v| try std.testing.expectError(error.BadSetting, PrefetchMode.parse(v));
}

test "TF_DS_DRAFT_HEAD_ROWS: the setting, a stream's head rows, and the check's row comparison" {
    try std.testing.expectEqual(HeadRows.off, try HeadRows.parse(null));
    try std.testing.expectEqual(HeadRows.off, try HeadRows.parse("0"));
    try std.testing.expectEqual(HeadRows.on, try HeadRows.parse("1"));
    try std.testing.expectEqual(HeadRows.check, try HeadRows.parse("check"));
    for ([_][]const u8{ "", "2", "on" }) |v| try std.testing.expectError(error.BadSetting, HeadRows.parse(v));
    for (1..6) |steps| {
        try std.testing.expectEqual(@as(usize, 5), HeadRows.off.block(4, 5, steps)); // off: every row, whatever the steps
        for ([_]usize{ 1, 4, 12 }) |N| try std.testing.expectEqual(steps, HeadRows.on.block(N, 5, steps));
        for ([_]usize{ 13, 16 }) |N| try std.testing.expectEqual(@as(usize, 5), HeadRows.on.block(N, 5, steps)); // 65 rows
        try std.testing.expectEqual(steps, HeadRows.check.block(4, 5, steps));
    }
    // the check's rows and drafts fit beside the whole head's at its most streams
    try std.testing.expect(max_streams / 2 * (5 + 4) <= max_rows);
    try std.testing.expect(max_streams / 2 * 4 <= max_rows / 2);
    // 3 streams of 5 rows, 3 bytes a row, 2 of them kept
    var whole: [45]u8 = undefined;
    for (&whole, 0..) |*b, i| b.* = @intCast(i);
    var kept: [18]u8 = undefined;
    for (0..3) |i| @memcpy(kept[i * 6 ..][0..6], whole[i * 15 ..][0..6]);
    try std.testing.expectEqual(@as(?[2]usize, null), headRowDiff(&whole, &kept, 3, 3, 5, 2));
    kept[11] ^= 1; // stream 1's row 1
    try std.testing.expectEqual(@as(?[2]usize, .{ 1, 1 }), headRowDiff(&whole, &kept, 3, 3, 5, 2));
}

test "TF_DS_DRAFT_CLOCK: a pass's clocks summed by phase, one JSON line a pass" {
    try std.testing.expect(!try switchSetting(null));
    try std.testing.expect(!try switchSetting("0"));
    try std.testing.expect(try switchSetting("1"));
    try std.testing.expectError(error.BadSetting, switchSetting("yes"));
    var k: Clock = .{ .buf = 0 };
    var h: [Clock.words]u64 = @splat(0);
    // three stages: 100 us attention, 20 gather, 50 experts, 10 gather each; then head 1400, Markov 300, conf 5
    const P = Clock.Phase;
    const marks = [_]struct { P, u64 }{
        .{ .start, 0 },
        .{ .attn, 100 }, .{ .gather_attn, 20 }, .{ .moe, 50 }, .{ .gather_moe, 10 },
        .{ .attn, 100 }, .{ .gather_attn, 20 }, .{ .moe, 50 }, .{ .gather_moe, 10 },
        .{ .attn, 100 }, .{ .gather_attn, 20 }, .{ .moe, 50 }, .{ .gather_moe, 10 },
        .{ .head, 1400 }, .{ .markov, 300 }, .{ .conf, 5 },
    };
    try std.testing.expect(marks.len <= Clock.cap);
    var t: u64 = 7_000_000;
    h[0] = marks.len;
    for (marks, 0..) |m, i| {
        t += m[1] * 1000;
        h[1 + 2 * i] = t;
        h[2 + 2 * i] = @backingInt(m[0]);
    }
    k.read(&h);
    var b: [Clock.line_max]u8 = undefined;
    try std.testing.expectEqualStrings(
        "{\"draft_pass\": {\"rank\": 0, \"streams\": 4, \"steps\": 4, \"rows\": 20, \"head_rows\": 16, \"asked\": [4, 2, 3, 1], \"ms\": 6.125, " ++
            "\"us\": {\"attn\": 300.0, \"gather_attn\": 60.0, \"moe\": 150.0, \"gather_moe\": 30.0, \"head\": 1400.0, \"markov\": 300.0, \"conf\": 5.0}}}",
        try k.line(&b, 0, 4, 4, 20, 16, &.{ 4, 2, 3, 1 }, 6.125),
    );
    // no clock written: zeros; every stream of the largest pool and slow phases fit the line
    h[0] = 0;
    k.read(&h);
    try std.testing.expectEqual(@as(f64, 0), k.us[@backingInt(P.head)]);
    k.us = @splat(9_999_999.9);
    _ = try k.line(&b, 1, max_streams, 5, max_rows, max_rows, &@as([max_streams]usize, @splat(5)), 99999.999);
}

/// error.NotPortedYet with its site on stderr (a request that reaches a path the port lacks names it in the log).
fn notPorted(src: std.builtin.SourceLocation) error{NotPortedYet} {
    std.debug.print("{{\"not_ported\": \"{s}:{d}\"}}\n", .{ src.file, src.line });
    return error.NotPortedYet;
}
