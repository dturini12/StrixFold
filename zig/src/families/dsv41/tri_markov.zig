//! markov.py's Markov loop of the DSpark drafter (_bias, _score, _finish, _pick) and exl3/prefill.py's prompt GEMM
//! (_gemm), each launched as its Python wrapper launches it.
const std = @import("std");
const gpu = @import("gpu");
const tri = @import("tri.zig");
const config = @import("config.zig");
const Config = config.Config;
const Split = @import("plan.zig").Split;
const aot = gpu.aot;
const Tri = tri.Tri;
const u = tri.u;
const p = aot.ptr;
const tri_aux = @import("tri_aux.zig");
const sampling = @import("sampling.zig");

/// markov.BN: vocabulary entries a dot (V / world is a multiple of it).
pub const bn = 64;
/// markov.SUB: dots a bias program, one after another.
pub const sub = 4;
/// markov.BC: vocabulary entries a scoring program.
pub const bc = 1024;
/// markov.NP: rows a launch at most (tl.dot's smallest N); a step's rows are its streams.
pub const np = 16;
/// markov.CACHE_ROWS: the cached bias rows (TF_DS_MARKOV_CACHE unset in the served lane: 256).
pub const cache_rows = 256;

fn ci(name: []const u8, v: usize) aot.Const {
    return aot.ci(name, @intCast(v));
}

fn int(name: []const u8, v: usize) aot.Arg {
    return aot.int(name, @intCast(v));
}

/// Markov._scratch(N): pv fp32 and pi int32 [N, n_part], send fp32 [N, 4] (zeroed), the staging rows fp16 [N, cols].
pub const Scratch = struct { pv: u64, pi: u64, send: u64, stage: u64 };

/// comm.gather for steps: every rank's (value, index) bests [rows, 4] fp32 gathered at step `step`; returns the
/// [world, rows, 4] address.
pub const Gather = struct {
    ctx: *anyopaque,
    run: *const fn (ctx: *anyopaque, send: u64, rows: usize, step: usize) anyerror!u64,
};

/// A sampled pass's draws (HIP): aux.markov_race and the rows' keys (tri_aux.MarkovKey [rows], on the device).
pub const Race = struct {
    f: gpu.Function,
    keys: u64,
    parts: ?RaceParts = null, // the race over a row's tiles instead (TF_DS_MARKOV_RACE_PARTS), the same bits
    margin: ?RaceMargin = null, // the same race, one workgroup or tiles as `parts` says, that keeps the runner-up too
};

/// aux.markov_race_part and aux.markov_race_finish.
pub const RaceParts = struct { part: gpu.Function, finish: gpu.Function };

/// TF_DS_DRAFT_MARGIN: the races that keep the runner-up (the same winners), then each step's margins of the ranks'
/// gathered bests; pr fp32 [rows, n_part]: the tiles' runner-ups, out fp32 [rows, steps]: the pass's margins.
pub const RaceMargin = struct { race: gpu.Function, part: gpu.Function, finish: gpu.Function, margin: gpu.Function, pr: u64, out: u64 };

/// TF_DS_MARKOV_RACE_PARTS: unset or "0" off, "1" on, anything else refused.
pub fn racePartsSetting(v: ?[]const u8) error{BadSetting}!bool {
    const s = v orelse return false;
    if (std.mem.eql(u8, s, "0")) return false;
    if (std.mem.eql(u8, s, "1")) return true;
    return error.BadSetting;
}

/// aux.markov_race's launch: a row a workgroup.
pub fn race(t: Tri, f: gpu.Function, a: tri_aux.MarkovRaceArgs) !void {
    return t.runHipBlock("aux.markov_race", f, .{ @intCast(a.n_rows), 1, 1 }, tri_aux.markov_race_block, a);
}

/// aux.markov_race over the compute units: a workgroup a tile of a row (its best into pv / pi), then a workgroup a row.
pub fn raceParts(t: Tri, f: RaceParts, a: tri_aux.MarkovRacePartsArgs) !void {
    try t.runHipBlock("aux.markov_race_part", f.part, .{ @intCast(a.n_part), @intCast(a.a.n_rows), 1 }, tri_aux.markov_race_part_block, a);
    try t.runHipBlock("aux.markov_race_finish", f.finish, .{ @intCast(a.a.n_rows), 1, 1 }, tri_aux.markov_race_finish_block, a);
}

/// raceParts that keeps the runner-ups.
pub fn racePartsTop2(t: Tri, f: RaceMargin, a: tri_aux.MarkovRacePartsArgs) !void {
    const b: tri_aux.MarkovRaceTop2Args = .{ .p = a, .pr = f.pr };
    try t.runHipBlock("aux.markov_race_part_top2", f.part, .{ @intCast(a.n_part), @intCast(a.a.n_rows), 1 }, tri_aux.markov_race_part_block, b);
    try t.runHipBlock("aux.markov_race_finish_top2", f.finish, .{ @intCast(a.a.n_rows), 1, 1 }, tri_aux.markov_race_finish_block, b);
}

/// aux.markov_margin's launch: step i of n rows' margins from the gathered bests g [world, n, 4] into f.out [n, count].
pub fn raceMargin(t: Tri, f: RaceMargin, g: u64, world: usize, n: usize, count: usize, i: usize) !void {
    const a: tri_aux.MarkovMarginArgs = .{ .g = g, .out = f.out + 4 * i, .o_stride = @intCast(count), .n_rows = @intCast(n), .world = @intCast(world) };
    return t.runHipBlock("aux.markov_margin", f.margin, .{ tri.cdiv(n, tri_aux.markov_margin_block), 1, 1 }, tri_aux.markov_margin_block, a);
}

extern "c" fn logf(x: f32) f32;
extern "c" fn log1pf(x: f32) f32;

/// aux.markov_race's fp32 Gumbel draw of the key bits (sampling.keyBits): -log(-log(u)) of the sampler's own u.
pub fn raceGumbel(bits: u64) f32 {
    const a = bits >> 11;
    const e: f32 = if (a < (1 << 52))
        -logf((@as(f32, @floatFromInt(a)) + 0.5) * 0x1p-53)
    else
        -log1pf(-(@as(f32, @floatFromInt((1 << 53) - a - (a & 1))) * 0x1p-53));
    return -logf(e);
}

/// _score's order of two (value, token): a NaN above everything, then the larger value, ties to the lower token.
fn raceBetter(v: f32, i: u32, bv: f32, bi: u32) bool {
    const n1 = v != v;
    const n2 = bv != bv;
    return (n1 and (!n2 or i < bi)) or (!n1 and !n2 and (v > bv or (v == bv and i < bi)));
}

/// The best (value, token) of distinct tokens and the runner-up's value, the second in raceBetter's order: the _top2
/// kernels' rule and, over the ranks' bests, aux.markov_margin's.
pub const Top2 = struct {
    v: f32 = -std.math.inf(f32),
    i: u32 = std.math.maxInt(u32),
    r: f32 = -std.math.inf(f32),

    /// t with the best and runner-up of other tokens (another tile's, another rank's).
    pub fn join(t: *Top2, o: Top2) void {
        if (raceBetter(o.v, o.i, t.v, t.i)) {
            t.r = upper(t.v, o.r); // (before v: an initializer of t.* would read the new one)
            t.v = o.v;
            t.i = o.i;
        } else t.r = upper(t.r, o.v);
    }

    /// What the depth rule reads: how far ahead the best is; NaN (no margin) for a NaN best or a row all -inf.
    pub fn margin(t: Top2) f32 {
        return t.v - t.r;
    }

    fn upper(a: f32, b: f32) f32 {
        return if (a != a or a > b) a else b;
    }
};

/// raceRow with the runner-up: send's (value, token, runner-up) of the _top2 kernels.
pub fn raceRowTop2(lg: []const f32, bias: []const f16, key: tri_aux.MarkovKey, position: u64, id0: u32) Top2 {
    var t: Top2 = .{};
    for (lg, bias, 0..) |l, b, c| {
        const score = l + @as(f32, b);
        const id = id0 + @as(u32, @intCast(c));
        t.join(.{ .v = if (key.inv_t > 0) score * key.inv_t + raceGumbel(sampling.keyBits(key.seed, position, id)) else score, .i = id });
    }
    if (t.i == std.math.maxInt(u32)) t.i = id0;
    return t;
}

/// aux.markov_race's pick of one row on the host, the statement of its rule and its GPU test's reference.
pub fn raceRow(lg: []const f32, bias: []const f16, key: tri_aux.MarkovKey, position: u64, id0: u32) struct { f32, u32 } {
    var bv = -std.math.inf(f32);
    var bi: u32 = std.math.maxInt(u32);
    for (lg, bias, 0..) |l, b, c| {
        const score = l + @as(f32, b);
        const id = id0 + @as(u32, @intCast(c));
        const v = if (key.inv_t > 0) score * key.inv_t + raceGumbel(sampling.keyBits(key.seed, position, id)) else score;
        if (raceBetter(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }
    return .{ bv, if (bi == std.math.maxInt(u32)) id0 else bi };
}

/// markov.Markov: one drafter's Markov loop on one rank: the head rows it scores, the cached bias rows, every token's slot.
pub const Markov = struct {
    head: u64, // markov_head [V, rank] fp16
    emb: u64, // markov_embed [V, rank] bf16
    none: u64, // int32 [V], every entry -1: the slot table before fill
    slot: u64, // int32 [V]: a token's cached row, -1 none
    cache: u64 = 0, // fp16 [rows, cols]: the cached bias rows (fill)
    world: usize,
    rank_dim: usize,
    split: bool,
    n_cols: usize,
    segs: usize,
    seg0: usize,
    cols: usize,
    b_tiles: usize,
    s_tiles: usize,
    n_part: usize,
    bp: usize,
    // the head's logits one row of lg_w columns a row (a 2D node's quarter, draft2d.zig); 0: TP2's [segs, rows, n_cols]
    lg_w: usize = 0,

    /// Markov.__init__'s geometry for rank s.rank of s.world (head and emb [V, rank]); fill then makes the cached rows.
    pub fn init(c: Config, s: Split, head: u64, emb: u64, none: u64) !Markov {
        const world: usize = s.world;
        // TF_DS_MARKOV_SPLIT unset in the served lane: each rank scores its own vocabulary part whenever TP > 1
        const split = world > 1;
        const n_cols = c.vocab / world;
        if (n_cols * world != c.vocab or n_cols % bn != 0) return error.VocabSplit;
        const segs: usize = if (split) 1 else world;
        const s_tiles: usize = tri.cdiv(n_cols, bc);
        return .{
            .head = head,
            .emb = emb,
            .none = none,
            .slot = none,
            .world = world,
            .rank_dim = c.markov_rank,
            .split = split,
            .n_cols = n_cols,
            .segs = segs,
            .seg0 = if (split) s.rank else 0,
            .cols = segs * n_cols,
            .b_tiles = tri.cdiv(n_cols, bn * sub),
            .s_tiles = s_tiles,
            .n_part = s_tiles * segs,
            .bp = tri.pow2(s_tiles * segs),
        };
    }

    /// Markov.bias: _bias for n rows (tokens tok[r * t_stride] int64) into out [n, cols] fp16 (row stride o_row), each row whose token has no slot.
    pub fn bias(m: Markov, t: Tri, tok: u64, t_stride: usize, slot: u64, out: u64, o_row: usize, n: usize) !void {
        try t.run("_bias", .{ u(m.b_tiles), u(m.segs), 1 }, &.{
            p("TOK", "*i64", tok),      int("t_stride", t_stride), p("SLOT", "*i32", slot), p("EMB", "*bf16", m.emb),
            p("HEAD", "*fp16", m.head), p("OUT", "*fp16", out),    int("o_row", o_row),     int("n_rows", n),
            int("n_cols", m.n_cols),    int("seg0", m.seg0),
        }, &.{ ci("BN", bn), ci("SUB", sub), ci("RANK", m.rank_dim), ci("NP", np), t.pdlConst() });
    }

    /// Markov.fill: k tokens' rows (tok int64 [k]) into cache fp16 [max(k, 1), cols], NP a launch, slots none; slot int32 [V] (tok[j] -> j) is the caller's.
    pub fn fill(m: *Markov, t: Tri, tok: u64, k: usize, cache: u64, slot: u64) !void {
        var r0: usize = 0;
        while (r0 < k) : (r0 += np) try m.bias(t, tok + 8 * r0, 1, m.none, cache + 2 * r0 * m.cols, m.cols, @min(np, k - r0));
        m.cache = cache;
        m.slot = slot;
    }

    /// Markov.local_best: step i of out [N, steps + 1] int64 (row stride ts) on this rank's columns: out[:, i + 1], or the returned send [N, 4] (split).
    pub fn localBest(m: Markov, t: Tri, lg: u64, out: u64, ts: usize, n: usize, block: usize, i: usize, sc: Scratch) !?u64 {
        if (n > np) return error.TooManyRows;
        const nc = m.n_cols;
        const lw = if (m.lg_w != 0) m.lg_w else nc; // the logits' row width
        const l_seg = if (m.lg_w != 0) nc else n * block * nc; // a segment's offset in them
        const tok = out + 8 * i;
        try m.bias(t, tok, ts, m.slot, sc.stage, m.cols, n);
        try t.run("_score", .{ u(m.s_tiles), u(m.segs), 1 }, &.{
            p("LG", "*fp32", lg + 4 * i * lw), int("l_seg", l_seg),       int("l_row", block * lw),     p("TOK", "*i64", tok),
            int("t_stride", ts),               p("SLOT", "*i32", m.slot), p("CACHE", "*fp16", m.cache), int("c_row", m.cols),
            p("STAGE", "*fp16", sc.stage),     int("s_row", m.cols),      p("PV", "*fp32", sc.pv),      p("PI", "*i32", sc.pi),
            int("n_rows", n),                  int("n_cols", nc),         int("seg0", m.seg0),          int("n_part", m.n_part),
        }, &.{ ci("BC", bc), t.pdlConst() });
        try t.run("_finish", .{ u(n), 1, 1 }, &.{
            p("PV", "*fp32", sc.pv), p("PI", "*i32", sc.pi),      int("n_part", m.n_part),            p("OUT", "*i64", out + 8 * (i + 1)),
            int("o_stride", ts),     p("SEND", "*fp32", sc.send), int("send", @intFromBool(m.split)),
        }, &.{ ci("BP", m.bp), t.pdlConst() });
        return if (m.split) sc.send else null;
    }

    /// Whether a pass's steps can use aux.markov_race: this rank scores its own columns and gathers its bests.
    pub fn races(m: Markov) bool {
        return m.split and m.segs == 1 and m.lg_w == 0;
    }

    /// localBest for a pass with sampled streams: a sampled row's best by score / its draft temperature plus its draw.
    pub fn raceBest(m: Markov, t: Tri, rc: Race, lg: u64, out: u64, ts: usize, n: usize, block: usize, i: usize, sc: Scratch) !u64 {
        if (n > np) return error.TooManyRows;
        if (!m.races()) return error.BadDraftPass;
        const nc = m.n_cols;
        const tok = out + 8 * i;
        try m.bias(t, tok, ts, m.slot, sc.stage, m.cols, n);
        const a: tri_aux.MarkovRaceArgs = .{
            .lg = lg + 4 * i * nc,          .tok = tok,                  .slot = m.slot,              .cache = m.cache,
            .stage = sc.stage,              .keys = rc.keys,             .send = sc.send,             .l_row = @intCast(block * nc),
            .t_stride = @intCast(ts),       .c_row = @intCast(m.cols),   .s_row = @intCast(m.cols),   .n_rows = @intCast(n),
            .n_cols = @intCast(nc),         .id0 = @intCast(m.seg0 * nc), .step = @intCast(i),
        };
        if (rc.margin) |f| {
            if (rc.parts != null) try racePartsTop2(t, f, .{ .a = a, .pv = sc.pv, .pi = sc.pi, .n_part = @intCast(m.n_part) }) else try t.runHipBlock("aux.markov_race_top2", f.race, .{ @intCast(n), 1, 1 }, tri_aux.markov_race_block, a);
        } else if (rc.parts) |f| try raceParts(t, f, .{ .a = a, .pv = sc.pv, .pi = sc.pi, .n_part = @intCast(m.n_part) }) else try race(t, rc.f, a);
        return sc.send;
    }

    /// Markov.pick: out[:, i + 1] (out [N, steps + 1] int64, row stride ts) from every rank's (value, index) bests g [world, N, 4] fp32.
    pub fn pick(_: Markov, t: Tri, g: u64, world: usize, out: u64, ts: usize, n: usize, i: usize) !void {
        try t.run("_pick", .{ u(n), 1, 1 }, &.{ p("G", "*fp32", g), int("n_rows", n), p("OUT", "*i64", out + 8 * (i + 1)), int("o_stride", ts) }, &.{ ci("WORLD", world), t.pdlConst() });
    }

    /// Markov.steps: out [N, count + 1] int64 (out[:, 0] the last tokens) -> out[:, 1:] the drafts, each step's bests gathered over the ranks before its pick; `rc`: raceBest's.
    pub fn steps(m: Markov, t: Tri, lg: u64, out: u64, ts: usize, n: usize, block: usize, count: usize, sc: Scratch, gather: Gather, rc: ?Race) !void {
        for (0..count) |i| {
            const send = if (rc) |r| try m.raceBest(t, r, lg, out, ts, n, block, i, sc) else (try m.localBest(t, lg, out, ts, n, block, i, sc) orelse continue);
            const g = try gather.run(gather.ctx, send, n, i);
            try m.pick(t, g, m.world, out, ts, n, i);
            if (rc) |r| if (r.margin) |f| try raceMargin(t, f, g, m.world, n, count, i);
        }
    }
};

/// prefill.HAD_SCALE: 1 / sqrt(128).
pub const had_scale: f32 = 0.08838834764831845;
/// prefill.BN: a GEMM program's columns, one Hadamard block.
pub const gemm_bn = 128;

/// The prompt GEMM's output dtype: the caller's out tensor's.
pub const OutType = enum { bf16, fp32 };

/// prefill.matmul's _gemm after the extension's rot_in (xh fp16 [M, K]) and unpack (wq fp16 [K, N]): out [M, N] (row stride os) = (xh wq) H SCALE svh + bias.
pub fn matmul(t: Tri, xh: u64, wq: u64, h: u64, svh: u64, bias: ?u64, out: u64, out_type: OutType, os: usize, m: usize, k: usize, n: usize) !void {
    // TF_EXL3_PREFILL_TILES unset in the served lane: tiles() is 128 rows, a 32-wide K step, 8 warps, 4 stages and groups of 8 for every shape
    const bm = 128;
    const bk = 32;
    const group = 8;
    const ty: []const u8 = switch (out_type) {
        .bf16 => "*bf16",
        .fp32 => "*fp32",
    };
    try t.run("_gemm", .{ tri.cdiv(m, bm) * u(n / gemm_bn), 1, 1 }, &.{
        p("X", "*fp16", xh),                 p("W", "*fp16", wq), p("H", "*bf16", h), p("SVH", "*fp16", svh),
        p("BIAS", "*fp16", bias orelse svh), p("OUT", ty, out),   int("M", m),        int("o_stride", os),
    }, &.{ ci("K", k), ci("N", n), ci("BM", bm), ci("BK", bk), ci("GROUP", group), ci("HAS_BIAS", @intFromBool(bias != null)), aot.cf("SCALE", had_scale) });
}

// -- conformance with the recorded launches ----------------------------------------------------------------------

const Case = tri.Case;

/// The recording's lane: TP2 over the two GB10s.
const tp = 2;
/// A device address for a tensor the checked launch does not take.
const elsewhere: u64 = 0x7e00_0000_0000;

/// Our checkpoint's config.json (vocabulary, Markov rank, DSpark block).
fn modelConfig() !Config {
    var why: config.Why = .{};
    return config.parse(std.testing.allocator, config.test_config, &why);
}

/// The Markov of the case's rank.
fn markovOf(cfg: Config, c: Case, head: u64, emb: u64, none: u64) !Markov {
    return Markov.init(cfg, .{ .rank = @intCast(c.v.get("rank").?.integer), .world = tp }, head, emb, none);
}

fn dtype(c: Case, tensor: []const u8) []const u8 {
    return c.v.get("tensors").?.object.get(tensor).?.array.items[0].string;
}

test "Markov bias rows (fill at load, each step's staging rows) launch as recorded" {
    try tri.conform("_bias", struct {
        fn call(t: Tri, c: Case) !void {
            const cfg = try modelConfig();
            var m = try markovOf(cfg, c, c.ptr("HEAD"), c.ptr("EMB"), c.ptr("SLOT"));
            // fill's launch at r0 reads tok[r0:] (TOK) into cache[r0] (OUT): the first launch of a fill of TOK's tokens
            if (std.mem.eql(u8, c.v.get("phase").?.string, "init")) return m.fill(t, c.ptr("TOK"), c.dim("TOK", 0), c.ptr("OUT"), elsewhere);
            m.slot = c.ptr("SLOT");
            // a step's bias reads out[:, i] (TOK) and nothing else of the step's own: step 0 of out = TOK
            const sc: Scratch = .{ .pv = elsewhere, .pi = elsewhere, .send = elsewhere, .stage = c.ptr("OUT") };
            _ = try m.localBest(t, elsewhere, c.ptr("TOK"), c.stride("TOK", 0), c.dim("TOK", 0), cfg.dspark_block, 0, sc);
        }
    }.call);
}

test "Markov scoring launches as recorded" {
    try tri.conform("_score", struct {
        fn call(t: Tri, c: Case) !void {
            const cfg = try modelConfig();
            var m = try markovOf(cfg, c, elsewhere, elsewhere, elsewhere);
            m.slot = c.ptr("SLOT");
            m.cache = c.ptr("CACHE");
            const n = c.dim("TOK", 0);
            const nc = cfg.vocab / tp;
            // LG is lg.view(-1)[i * nc:] of the drafter head's [N block, nc] logits: its length gives the step i
            const i = n * cfg.dspark_block - c.dim("LG", 0) / nc;
            const sc: Scratch = .{ .pv = c.ptr("PV"), .pi = c.ptr("PI"), .send = elsewhere, .stage = c.ptr("STAGE") };
            _ = try m.localBest(t, c.ptr("LG") - 4 * i * nc, c.ptr("TOK") - 8 * i, c.stride("TOK", 0), n, cfg.dspark_block, i, sc);
        }
    }.call);
}

test "Markov step finish launches as recorded" {
    try tri.conform("_finish", struct {
        fn call(t: Tri, c: Case) !void {
            const cfg = try modelConfig();
            const m = try markovOf(cfg, c, elsewhere, elsewhere, elsewhere);
            // the finish writes out[:, i + 1] (OUT) and takes nothing else of the step's own: step 0 of out = OUT less a column
            const sc: Scratch = .{ .pv = c.ptr("PV"), .pi = c.ptr("PI"), .send = c.ptr("SEND"), .stage = elsewhere };
            _ = try m.localBest(t, elsewhere, c.ptr("OUT") - 8, c.stride("OUT", 0), c.dim("OUT", 0), cfg.dspark_block, 0, sc);
        }
    }.call);
}

test "Markov pick launches as recorded" {
    try tri.conform("_pick", struct {
        fn call(t: Tri, c: Case) !void {
            const m = try markovOf(try modelConfig(), c, elsewhere, elsewhere, elsewhere);
            // out[:, i + 1] is OUT: step 0 of out = OUT less a column
            try m.pick(t, c.ptr("G"), c.dim("G", 0), c.ptr("OUT") - 8, c.stride("OUT", 0), c.dim("OUT", 0), 0);
        }
    }.call);
}

test "the EXL3 prompt GEMM launches as recorded" {
    try tri.conform("_gemm", struct {
        fn call(t: Tri, c: Case) !void {
            const out_type: OutType = if (std.mem.eql(u8, dtype(c, "OUT"), "float32")) .fp32 else .bf16;
            // the model's EXL3 linears carry no bias (weights.Linear): matmul passes svh as BIAS
            try matmul(t, c.ptr("X"), c.ptr("W"), c.ptr("H"), c.ptr("SVH"), null, c.ptr("OUT"), out_type, c.stride("OUT", 0), c.dim("OUT", 0), c.dim("X", 1), c.dim("OUT", 1));
        }
    }.call);
}

test "steps: each step's bias, score and finish, then the pick of the ranks' gathered bests" {
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const cfg = try modelConfig();
    const m = try Markov.init(cfg, .{ .rank = 1, .world = tp }, elsewhere, elsewhere, elsewhere);
    const Ranks = struct {
        gathered: u64 = 0,
        fn run(ctx: *anyopaque, send: u64, rows: usize, step: usize) anyerror!u64 {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            try std.testing.expectEqual(@as(u64, 0x7c00_0000_0200), send);
            try std.testing.expectEqual(@as(usize, 3), rows);
            try std.testing.expectEqual(@as(usize, r.gathered), step); // the step, for the collective's site
            r.gathered += 1;
            return 0x7d00_0000_0000 + 0x1000 * r.gathered;
        }
    };
    var ranks: Ranks = .{};
    const out: u64 = 0x7b00_0000_0000;
    const sc: Scratch = .{ .pv = 0x7c00_0000_0000, .pi = 0x7c00_0000_0100, .send = 0x7c00_0000_0200, .stage = 0x7c00_0000_0300 };
    try m.steps(.{ .log = &log }, elsewhere, out, 4, 3, cfg.dspark_block, 3, sc, .{ .ctx = &ranks, .run = Ranks.run }, null);
    try std.testing.expectEqual(@as(u64, 3), ranks.gathered);
    try std.testing.expectEqual(@as(usize, 12), log.items.items.len);
    const names = [_][]const u8{ "_bias", "_score", "_finish", "_pick" };
    for (log.items.items, 0..) |k, j| {
        try std.testing.expectEqualStrings(names[j % 4], k.name);
        if (j % 4 != 3) continue;
        try std.testing.expectEqual(0x7d00_0000_0000 + 0x1000 * @as(u64, j / 4 + 1), k.args[0].value.ptr.addr);
        try std.testing.expectEqual(out + 8 * @as(u64, j / 4 + 1), k.args[2].value.ptr.addr);
    }
}

test "a sampled pass's steps: each step's bias, the race at its position, then the pick of the ranks' gathered bests" {
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const cfg = try modelConfig();
    var m = try Markov.init(cfg, .{ .rank = 1, .world = tp }, elsewhere, elsewhere, 0x7a00_0000_0000);
    m.cache = 0x7a00_0000_1000;
    try std.testing.expect(m.races());
    const Ranks = struct {
        gathered: u64 = 0,
        fn run(ctx: *anyopaque, send: u64, rows: usize, step: usize) anyerror!u64 {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            try std.testing.expectEqual(@as(u64, 0x7c00_0000_0200), send);
            try std.testing.expectEqual(@as(usize, 3), rows);
            try std.testing.expectEqual(@as(usize, r.gathered), step);
            r.gathered += 1;
            return 0x7d00_0000_0000 + 0x1000 * r.gathered;
        }
    };
    var ranks: Ranks = .{};
    const out: u64 = 0x7b00_0000_0000;
    const lg: u64 = 0x7900_0000_0000;
    const keys: u64 = 0x7800_0000_0000;
    const sc: Scratch = .{ .pv = 0x7c00_0000_0000, .pi = 0x7c00_0000_0100, .send = 0x7c00_0000_0200, .stage = 0x7c00_0000_0300 };
    const f: gpu.Function = undefined; // the log takes the launch
    try m.steps(.{ .log = &log }, lg, out, 4, 3, cfg.dspark_block, 3, sc, .{ .ctx = &ranks, .run = Ranks.run }, .{ .f = f, .keys = keys });
    try std.testing.expectEqual(@as(u64, 3), ranks.gathered);
    try std.testing.expectEqual(@as(usize, 9), log.items.items.len);
    const names = [_][]const u8{ "_bias", "aux.markov_race", "_pick" };
    const nc = cfg.vocab / tp;
    for (log.items.items, 0..) |k, j| {
        try std.testing.expectEqualStrings(names[j % 3], k.name);
        const i = j / 3;
        if (j % 3 != 1) continue;
        try std.testing.expectEqual([3]u32{ 3, 1, 1 }, k.grid);
        try std.testing.expectEqual(@as(u32, tri_aux.markov_race_block), k.block);
        const a = log.hipArgs(tri_aux.MarkovRaceArgs, j);
        // step i: its block row's logits, the tokens the last step picked, this rank's half of the vocabulary
        try std.testing.expectEqual(lg + 4 * i * nc, a.lg);
        try std.testing.expectEqual(out + 8 * i, a.tok);
        try std.testing.expectEqual(@as(i64, @intCast(cfg.dspark_block * nc)), a.l_row);
        try std.testing.expectEqual(@as(i64, 4), a.t_stride);
        try std.testing.expectEqual(m.slot, a.slot);
        try std.testing.expectEqual(m.cache, a.cache);
        try std.testing.expectEqual(sc.stage, a.stage);
        try std.testing.expectEqual(keys, a.keys);
        try std.testing.expectEqual(sc.send, a.send);
        try std.testing.expectEqual(@as(i32, 3), a.n_rows);
        try std.testing.expectEqual(@as(i32, @intCast(nc)), a.n_cols);
        try std.testing.expectEqual(@as(i32, @intCast(nc)), a.id0);
        try std.testing.expectEqual(@as(i32, @intCast(i)), a.step);
    }
    // a single rank (no gather to hand the bests to) keeps the Triton steps
    const one = try Markov.init(cfg, .{ .rank = 0, .world = 1 }, elsewhere, elsewhere, elsewhere);
    try std.testing.expect(!one.races());
}

test "steps over trimmed head rows (TF_DS_DRAFT_HEAD_ROWS): the row strides alone change, greedy and sampled" {
    const cfg = try modelConfig();
    var m = try Markov.init(cfg, .{ .rank = 1, .world = tp }, elsewhere, elsewhere, 0x7a00_0000_0000);
    m.cache = 0x7a00_0000_1000;
    const Ranks = struct {
        fn run(_: *anyopaque, send: u64, _: usize, _: usize) anyerror!u64 {
            return send;
        }
    };
    var ranks: u8 = 0;
    const gather: Gather = .{ .ctx = &ranks, .run = Ranks.run };
    const sc: Scratch = .{ .pv = 0x7c00_0000_0000, .pi = 0x7c00_0000_0100, .send = 0x7c00_0000_0200, .stage = 0x7c00_0000_0300 };
    const lg: u64 = 0x7900_0000_0000;
    const nc = cfg.vocab / tp;
    const f: gpu.Function = undefined; // the log takes the launch
    for ([_]?Race{ null, .{ .f = f, .keys = 0x7800_0000_0000 } }) |rc| for (1..cfg.dspark_block + 1) |steps_n| for ([_]usize{ cfg.dspark_block, steps_n }) |block| {
        var log: tri.Log = .{ .gpa = std.testing.allocator };
        defer log.deinit();
        try m.steps(.{ .log = &log }, lg, 0x7b00_0000_0000, steps_n + 1, 4, block, steps_n, sc, gather, rc);
        var i: usize = 0;
        for (log.items.items, 0..) |k, j| {
            // stream r's row of step i at [r * block + i], within the head's 4 * block rows
            const at: u64, const l_row: i64 = if (rc != null and std.mem.eql(u8, k.name, "aux.markov_race")) blk: {
                const a = log.hipArgs(tri_aux.MarkovRaceArgs, j);
                break :blk .{ a.lg, a.l_row };
            } else if (std.mem.eql(u8, k.name, "_score")) .{ k.args[0].value.ptr.addr, k.args[2].value.i32 } else continue;
            try std.testing.expectEqual(lg + 4 * i * nc, at);
            try std.testing.expectEqual(@as(i64, @intCast(block * nc)), @as(i64, l_row));
            try std.testing.expect(3 * block + i < 4 * block);
            i += 1;
        }
        try std.testing.expectEqual(steps_n, i);
    };
}

test "TF_DS_MARKOV_RACE_PARTS: values 0 and 1 only, unset off" {
    try std.testing.expect(!try racePartsSetting(null));
    try std.testing.expect(!try racePartsSetting("0"));
    try std.testing.expect(try racePartsSetting("1"));
    for ([_][]const u8{ "", "2", "on" }) |v| try std.testing.expectError(error.BadSetting, racePartsSetting(v));
}

test "a sampled step over a row's tiles: the race's own arguments, the tiles' bests in the scratch, then their reduce" {
    var one: tri.Log = .{ .gpa = std.testing.allocator };
    defer one.deinit();
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const cfg = try modelConfig();
    var m = try Markov.init(cfg, .{ .rank = 1, .world = tp }, elsewhere, elsewhere, 0x7a00_0000_0000);
    m.cache = 0x7a00_0000_1000;
    const Ranks = struct {
        fn run(_: *anyopaque, send: u64, _: usize, _: usize) anyerror!u64 {
            return send;
        }
    };
    var ranks: u8 = 0;
    const gather: Gather = .{ .ctx = &ranks, .run = Ranks.run };
    const sc: Scratch = .{ .pv = 0x7c00_0000_0000, .pi = 0x7c00_0000_0100, .send = 0x7c00_0000_0200, .stage = 0x7c00_0000_0300 };
    const f: gpu.Function = undefined; // the log takes the launch
    try m.steps(.{ .log = &one }, 0x7900_0000_0000, 0x7b00_0000_0000, 4, 3, cfg.dspark_block, 3, sc, gather, .{ .f = f, .keys = 0x7800_0000_0000 });
    try m.steps(.{ .log = &log }, 0x7900_0000_0000, 0x7b00_0000_0000, 4, 3, cfg.dspark_block, 3, sc, gather, .{ .f = f, .keys = 0x7800_0000_0000, .parts = .{ .part = f, .finish = f } });
    try std.testing.expectEqual(@as(usize, 12), log.items.items.len);
    // the tiles cover the rank's columns
    try std.testing.expect(m.n_part * bc >= m.n_cols and (m.n_part - 1) * bc < m.n_cols);
    const names = [_][]const u8{ "_bias", "aux.markov_race_part", "aux.markov_race_finish", "_pick" };
    for (log.items.items, 0..) |k, j| {
        try std.testing.expectEqualStrings(names[j % 4], k.name);
        if (j % 4 != 1 and j % 4 != 2) continue;
        const part = j % 4 == 1;
        try std.testing.expectEqual(if (part) [3]u32{ @intCast(m.n_part), 3, 1 } else [3]u32{ 3, 1, 1 }, k.grid);
        try std.testing.expectEqual(@as(u32, if (part) tri_aux.markov_race_part_block else tri_aux.markov_race_finish_block), k.block);
        const a = log.hipArgs(tri_aux.MarkovRacePartsArgs, j);
        try std.testing.expectEqual(one.hipArgs(tri_aux.MarkovRaceArgs, j / 4 * 3 + 1), a.a);
        try std.testing.expectEqual(sc.pv, a.pv);
        try std.testing.expectEqual(sc.pi, a.pi);
        try std.testing.expectEqual(@as(i32, @intCast(m.n_part)), a.n_part);
    }
}

test "a pass that keeps margins (TF_DS_DRAFT_MARGIN): the _top2 race's arguments, then each step's margins of the gathered bests" {
    const cfg = try modelConfig();
    var m = try Markov.init(cfg, .{ .rank = 1, .world = tp }, elsewhere, elsewhere, 0x7a00_0000_0000);
    m.cache = 0x7a00_0000_1000;
    const Ranks = struct {
        fn run(_: *anyopaque, _: u64, _: usize, step: usize) anyerror!u64 {
            return 0x7d00_0000_0000 + 0x1000 * @as(u64, step);
        }
    };
    var ranks: u8 = 0;
    const gather: Gather = .{ .ctx = &ranks, .run = Ranks.run };
    const sc: Scratch = .{ .pv = 0x7c00_0000_0000, .pi = 0x7c00_0000_0100, .send = 0x7c00_0000_0200, .stage = 0x7c00_0000_0300 };
    const f: gpu.Function = undefined; // the log takes the launch
    const mg: RaceMargin = .{ .race = f, .part = f, .finish = f, .margin = f, .pr = 0x7c00_0000_0400, .out = 0x7c00_0000_0500 };
    for ([_]?RaceParts{ null, .{ .part = f, .finish = f } }) |parts| {
        var stock: tri.Log = .{ .gpa = std.testing.allocator };
        defer stock.deinit();
        var log: tri.Log = .{ .gpa = std.testing.allocator };
        defer log.deinit();
        try m.steps(.{ .log = &stock }, 0x7900_0000_0000, 0x7b00_0000_0000, 4, 3, cfg.dspark_block, 3, sc, gather, .{ .f = f, .keys = 0x7800_0000_0000, .parts = parts });
        try m.steps(.{ .log = &log }, 0x7900_0000_0000, 0x7b00_0000_0000, 4, 3, cfg.dspark_block, 3, sc, gather, .{ .f = f, .keys = 0x7800_0000_0000, .parts = parts, .margin = mg });
        const was: []const []const u8 = if (parts == null) &.{ "_bias", "aux.markov_race", "_pick" } else &.{ "_bias", "aux.markov_race_part", "aux.markov_race_finish", "_pick" };
        const names: []const []const u8 = if (parts == null) &.{ "_bias", "aux.markov_race_top2", "_pick", "aux.markov_margin" } else &.{ "_bias", "aux.markov_race_part_top2", "aux.markov_race_finish_top2", "_pick", "aux.markov_margin" };
        try std.testing.expectEqual(3 * was.len, stock.items.items.len);
        try std.testing.expectEqual(3 * names.len, log.items.items.len);
        for (log.items.items, 0..) |k, j| {
            const i = j / names.len;
            const at = j % names.len;
            try std.testing.expectEqualStrings(names[at], k.name);
            if (at + 1 == names.len) {
                try std.testing.expectEqual([3]u32{ 1, 1, 1 }, k.grid);
                try std.testing.expectEqual(@as(u32, tri_aux.markov_margin_block), k.block);
                try std.testing.expectEqual(tri_aux.MarkovMarginArgs{ .g = 0x7d00_0000_0000 + 0x1000 * @as(u64, i), .out = mg.out + 4 * i, .o_stride = 3, .n_rows = 3, .world = tp }, log.hipArgs(tri_aux.MarkovMarginArgs, j));
                continue;
            }
            // every launch before it: the switch-off one's grid, block and arguments
            const b = i * was.len + at;
            try std.testing.expectEqualStrings(was[at], stock.items.items[b].name);
            try std.testing.expectEqual(stock.items.items[b].grid, k.grid);
            try std.testing.expectEqual(stock.items.items[b].block, k.block);
            if (at == 0 or at + 2 == names.len) continue;
            if (parts == null) {
                try std.testing.expectEqual(stock.hipArgs(tri_aux.MarkovRaceArgs, b), log.hipArgs(tri_aux.MarkovRaceArgs, j));
            } else {
                const a = log.hipArgs(tri_aux.MarkovRaceTop2Args, j);
                try std.testing.expectEqual(stock.hipArgs(tri_aux.MarkovRacePartsArgs, b), a.p);
                try std.testing.expectEqual(mg.pr, a.pr);
            }
        }
    }
}

test "the runner-up: the second value in the race's order, the same over any split of the row between ranks and tiles" {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    var prng: std.Random.DefaultPrng = .init(20261223);
    const rnd = prng.random();
    var lg: [96]f32 = undefined;
    var bias: [96]f16 = undefined;
    for (0..400) |case| {
        for (&lg) |*x| x.* = @floatFromInt(rnd.intRangeAtMost(i32, -20, 20)); // ties too
        for (&bias) |*x| x.* = @floatFromInt(rnd.intRangeAtMost(i32, -2, 2));
        switch (case % 8) {
            5 => lg[rnd.uintLessThan(usize, 96)] = nan,
            6 => @memset(&lg, -inf),
            7 => { // one finite column
                @memset(&lg, -inf);
                lg[rnd.uintLessThan(usize, 96)] = 1;
            },
            else => {},
        }
        const key: tri_aux.MarkovKey = .{ .seed = case, .position = 7, .inv_t = if (case % 2 == 0) 0 else 1.25 };
        const whole = raceRowTop2(&lg, &bias, key, 9, 1000);
        // the winner is raceRow's; the runner-up is raceRow's best with the winner's column gone
        const best = raceRow(&lg, &bias, key, 9, 1000);
        try std.testing.expectEqual(best[1], whole.i);
        try std.testing.expectEqual(@as(u32, @bitCast(best[0])), @as(u32, @bitCast(whole.v)));
        const w = whole.i - 1000;
        const left = raceRow(lg[0..w], bias[0..w], key, 9, 1000);
        const right = raceRow(lg[w + 1 ..], bias[w + 1 ..], key, 9, whole.i + 1);
        const second = if (raceBetter(left[0], left[1], right[0], right[1])) left[0] else right[0];
        try std.testing.expect(second == whole.r or (std.math.isNan(second) and std.math.isNan(whole.r)));
        // two ranks' halves, and four tiles, joined
        for ([_]usize{ 48, 24 }) |part| {
            var t: Top2 = .{};
            var c: usize = 0;
            while (c < 96) : (c += part) t.join(raceRowTop2(lg[c..][0..part], bias[c..][0..part], key, 9, @intCast(1000 + c)));
            try std.testing.expectEqual(whole.i, t.i);
            try std.testing.expectEqual(@as(u32, @bitCast(whole.v)), @as(u32, @bitCast(t.v)));
            try std.testing.expect(t.r == whole.r or (std.math.isNan(t.r) and std.math.isNan(whole.r)));
        }
        switch (case % 8) {
            5, 6 => try std.testing.expect(std.math.isNan(whole.margin())), // no margin: the confidence alone
            7 => try std.testing.expect(std.math.isPositiveInf(whole.margin())),
            else => try std.testing.expect(whole.margin() >= 0),
        }
    }
    // the losing rank's best above the winning rank's runner-up, and the other way
    var t: Top2 = .{ .v = 5, .i = 3, .r = 1 };
    t.join(.{ .v = 4, .i = 70000, .r = 3.5 });
    try std.testing.expectEqual(@as(f32, 1), t.margin());
    t = .{ .v = 2, .i = 3, .r = 1 };
    t.join(.{ .v = 5, .i = 70000, .r = 3 });
    try std.testing.expectEqual(@as(f32, 2), t.margin());
}

test "raceGumbel is the sampler's draw of the same key bits" {
    // the sampler's -log(-log(uniform)) in float64, over the uniform's whole range and the key's ordinary bits
    const edge = [_]u64{ 0, 1 << 11, (1 << 62) - 1, 1 << 62, (1 << 63) - (1 << 11), 1 << 63, (1 << 63) + (1 << 11), std.math.maxInt(u64) - (1 << 11), std.math.maxInt(u64) };
    for (edge) |bits| {
        const want = -@log(-@log(@as(f64, @floatFromInt(bits >> 11)) * 0x1p-53 + 0x1p-54));
        // (the last value's uniform rounds to 1: +inf, there and here)
        if (std.math.isInf(want)) try std.testing.expect(std.math.isPositiveInf(raceGumbel(bits))) else try std.testing.expectApproxEqAbs(want, @as(f64, raceGumbel(bits)), 1e-5 * @max(1.0, @abs(want)));
    }
    try std.testing.expect(std.math.isPositiveInf(raceGumbel(std.math.maxInt(u64))));
    for (0..20000) |i| {
        const bits = sampling.keyBits(0x1234_5678_9abc, 100000 + i / 100, i);
        const want = -@log(-@log(sampling.uniform(0x1234_5678_9abc, 100000 + i / 100, i)));
        try std.testing.expectApproxEqAbs(want, @as(f64, raceGumbel(bits)), 1e-5 * @max(1.0, @abs(want)));
    }
}

test "raceRow: the served sampler's token on the same scores, the greedy token without a key" {
    const n = 48; // a row the sampler takes whole (top_k 48: every token a candidate)
    var lg: [n]f32 = undefined;
    var bias: [n]f16 = undefined;
    var sum: [n]f32 = undefined;
    var x: u64 = 0x9E3779B97F4A7C15;
    var compared: usize = 0;
    for (0..500) |r| {
        for (&lg, &bias, &sum) |*l, *b, *s| {
            x = x *% 6364136223846793005 +% 1442695040888963407;
            l.* = @as(f32, @floatFromInt(@as(i32, @intCast(x >> 44)) - (1 << 19))) / 131072.0; // -4 .. 4
            x = x *% 6364136223846793005 +% 1442695040888963407;
            b.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(x >> 52)) - 2048)) / 2048.0); // -1 .. 1
            s.* = l.* + @as(f32, b.*);
        }
        const position: u64 = 5000 + r;
        const seed: u64 = 77 + r;
        // a greedy row: sampling.argmax of the scores
        const g = raceRow(&lg, &bias, .{}, position, 0);
        try std.testing.expectEqual(@as(u32, @intCast(sampling.argmax(&sum))), g[1]);
        try std.testing.expectEqual(sum[g[1]], g[0]);
        for ([_]f64{ 1.0, 0.7, 0.25 }) |temp| {
            for ([_]u32{ 0, 64640 }) |id0| {
                // a row whose two best are nearer than the fp32 draw's error may go either way
                var best = -std.math.inf(f64);
                var second = best;
                var at: u32 = 0;
                for (sum, 0..) |v, c| {
                    const sc = @as(f64, v) / temp - @log(-@log(sampling.uniform(seed, position, @as(u64, id0) + c)));
                    if (sc > best) {
                        second = best;
                        best = sc;
                        at = id0 + @as(u32, @intCast(c));
                    } else if (sc > second) second = sc;
                }
                if (best - second < 1e-3) continue;
                const got = raceRow(&lg, &bias, .{ .seed = seed, .position = position, .inv_t = @floatCast(1.0 / temp) }, position, id0);
                try std.testing.expectEqual(at, got[1]);
                try std.testing.expectApproxEqAbs(best, @as(f64, got[0]), 1e-3);
                compared += 1;
                // on token ids from 0 that is the served sampler's draw
                if (id0 == 0) try std.testing.expectEqual(@as(i64, at), try sampling.sampleRow(&sum, position, .{ .seed = seed, .temperature = temp, .top_k = n, .top_p = 1.0 }));
            }
        }
    }
    try std.testing.expect(compared > 2800);
    // _score's order, which a greedy row beside sampled ones must keep: a NaN first, then the larger, then the first
    const nan = std.math.nan(f32);
    @memset(&bias, 0);
    for (&lg, 0..) |*l, c| l.* = @floatFromInt(c % 7);
    lg[20] = 100;
    try std.testing.expectEqual(@as(u32, 20), raceRow(&lg, &bias, .{}, 9, 0)[1]);
    lg[17] = nan;
    lg[31] = nan;
    const g = raceRow(&lg, &bias, .{}, 9, 1000);
    try std.testing.expectEqual(@as(u32, 1017), g[1]);
    try std.testing.expect(std.math.isNan(g[0]));
    try std.testing.expectEqual(@as(u32, 1017), raceRow(&lg, &bias, .{ .seed = 1, .position = 9, .inv_t = 1 }, 9, 1000)[1]);
    lg[17] = 6;
    lg[31] = 6;
    lg[20] = 6;
    try std.testing.expectEqual(@as(u32, 6), raceRow(&lg, &bias, .{}, 9, 0)[1]); // 6, 13, 17, 20, ... tie at 6
}
