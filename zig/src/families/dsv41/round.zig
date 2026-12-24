//! A decode round on one TP rank: the served build's RoundDecoder (rounds.py) for the rows of one or more streams' windows,
//! with the served switches (hc fused with the Sinkhorn half deferred and the posted mixes' dots on it; glue, rot_q,
//! rot_attn, rot_wob, idx, comp, rowmm on; hc_rot and SHARED_OVERLAP off): the rows' streams from their token ids
//! (embed_init), then a stretch at a time (cut before each Engram layer) every layer's attention mixes with the last
//! sublayer's post fused in, its DSpark tap, attention (_attention2 and _kv_idx: the q norm with the window KV into the
//! ring and the rotations folded in, q's RoPE in wq_b's epilogue, the compressor and the indexer, the sparse attention
//! whose merge applies the inverse RoPE and rotates wo_a's inputs, wo_a's epilogue rotating wo_b's), its gather, the
//! FFN mixes, the MoE and its gather; a stretch's last post alone; the head on every row. The served side streams (the
//! Sinkhorn half, the L2 prefetches) run in this stream's order here, the RDMA gathers are NCCL all-gathers (the same
//! bytes), and the round's index arithmetic (rounds.py _ix: integer ops on the positions and the stream's extent) is
//! made on the host. A node of the four-node 2D split takes its column parts and their exchanges through round2d.zig's
//! hooks (Engine.two).
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");
const weights = @import("weights.zig");
const tri = @import("tri.zig");
const tri_basic = @import("tri_basic.zig");
const tri_hc = @import("tri_hc.zig");
const tri_norm = @import("tri_norm.zig");
const tri_attn = @import("tri_attn.zig");
const tri_aux = @import("tri_aux.zig");
const tri_index = @import("tri_index.zig");
const exl3_linear = @import("exl3_linear.zig");
const exl3_experts = @import("exl3_experts.zig");
const dense = @import("dense.zig");
const round2d = @import("round2d.zig");
const exl3_experts2d = @import("exl3_experts2d.zig");
const engram = @import("engram.zig");
const exact = @import("exact.zig");
const ops_mod = @import("ops.zig");
const coll = @import("coll.zig");
const sampling = @import("sampling.zig");
const index_rows = @import("prefill_index_rows.zig");
const index_keys = @import("index_keys.zig");

const Engine = prompt.Engine;
const two2d = prompt.two2d;
const Chunk = prompt.Chunk;
const Caches = prompt.Caches;

/// kernels.ROUND_ROWS (TF_DS_ROUND_ROWS unset: TF_DS_DECODE_ROWS, 16): a round's rows at most.
pub const max_rows = 48; // the most rows any round-row setting (Engine.round_rows) gives a round
/// The served round-row bound when TF_DS_ROUND_ROWS is unset (kernels.DECODE_ROWS); the four-node lane serves 48.
pub const default_rows = 16;
/// graph.py BUCKET_MIN (TF_DS_BUCKET_MIN unset).
pub const bucket_min = 1024;
/// The window ring's rows a slot (model.py: window + RING_EXTRA).
const ring_extra = prompt.ring_extra;
/// The compressor's positional store's rows a slot (model.py RAW).
const raw_rows = prompt.raw_rows;

/// graph.py bucket_for: the context bucket of a round whose deepest row sees n positions, in a pool of `cap`.
pub fn bucketFor(n: usize, cap: usize) usize {
    var b: usize = bucket_min;
    while (b < n) b *= 2;
    return @min(b, @max(cap, bucket_min));
}

/// The points a round exchanges or ends with, in the order the served build's recorder sees them (a checker's hook).
/// (route_in: the gate's chunk sums the routing read, fp32 [R, kc, E] (kc = tri_norm.gateParts; 0: logits [R, E]);
/// route_pick / route_wts: its picks (int32) and weights (fp32), [R, slots] with the shared expert last)
pub const Point = enum { engram_proj, engram_gather, attn_in, attn_out, attn_gather, moe_in, moe_out, route_in, route_pick, route_wts, moe_gather, head_cols, head_gather, logits, taps };

/// A checker of a round's buffers between its steps (synchronized first by the checker): false stops the round.
pub const Probe = struct {
    ctx: *anyopaque,
    at: *const fn (ctx: *anyopaque, what: Point, layer: usize, dev: u64) anyerror!bool,
    /// A layer harness's re-anchoring (tf-dsv41-layer --anchor): before layer `layer` it may write reference streams
    /// over h (bf16 [R, hc, D]) and the carried pre-mix over pre (fp32 [R, hc]); true drops the pending post, so the
    /// layer starts from the reference.
    anchor: ?*const fn (ctx: *anyopaque, layer: usize, h: u64, pre: u64) anyerror!bool = null,
    /// A layer harness's dump of a buffer no checked point holds (tf-dsv41-layer --dump): `name`, the engine's shape and
    /// dtype (an index layer's selection).
    put: ?*const fn (ctx: *anyopaque, name: []const u8, layer: usize, dev: u64, shape: []const i64, dtype: []const u8) anyerror!void = null,

    fn check(pb: ?Probe, what: Point, layer: usize, dev: u64) !void {
        const p = pb orelse return;
        if (!try p.at(p.ctx, what, layer, dev)) return error.RoundMismatch;
    }

    fn dump(pb: ?Probe, name: []const u8, layer: usize, dev: u64, shape: []const i64, dtype: []const u8) !void {
        const p = pb orelse return;
        const f = p.put orelse return;
        try f(p.ctx, name, layer, dev, shape, dtype);
    }

    fn reanchor(pb: ?Probe, layer: usize, h: u64, pre: u64) !bool {
        const p = pb orelse return false;
        const f = p.anchor orelse return false;
        return f(p.ctx, layer, h, pre);
    }
};

/// A round's rows: token ids at positions pos. One stream's (consecutive positions) in pool slot 0 with its extent [base,
/// end) of positions; or a concurrent round's (MultiDecoder: several streams' windows, each window's rows contiguous):
/// each row's pool slot and its stream's extent, and each window's first row with its stream's ids through the window.
pub const Rows = struct {
    ids: []const i64,
    pos: []const i64,
    base: i64 = 0,
    end: i64 = 0,
    slots: ?[]const i64 = null,
    bases: ?[]const i64 = null,
    ends: ?[]const i64 = null,
    windows: ?[]const Window = null,
    /// TF_DS_HEAD_ARGMAX sampled rounds: the candidates a half sends a row (0: the head mode is not .candidates).
    want: u32 = 0,

    fn slotOf(r: Rows, i: usize) i64 {
        return if (r.slots) |v| v[i] else 0;
    }
    fn baseOf(r: Rows, i: usize) i64 {
        return if (r.bases) |v| v[i] else r.base;
    }
    fn endOf(r: Rows, i: usize) i64 {
        return if (r.ends) |v| v[i] else r.end;
    }
};

/// A window of a concurrent round: its first row, its rows, its stream's ids through the window (Engram's n-grams).
pub const Window = struct { row: usize, n: usize, seq: []const i32 };

/// TF_DS_HEAD_ARGMAX: how a round's head ends; full = the logits gather, the rest exchange the halves' small results.
pub const HeadMode = enum(u8) { full = 0, argmax = 1, check = 2, candidates = 3, check_candidates = 4 };

/// A rank's half-argmax pair (glue_argmax_half's 8-byte output, head_merge's input); a candidate pair shares it.
pub const HeadPair = extern struct { v: f32, id: u32 };

/// A sampled round's candidate row: a u64 flag, then `sampling.max_candidates` (value, id) pairs, padded to 16 bytes.
pub const cand_slots = sampling.max_candidates;
pub const cand_stride = 8 + cand_slots * @sizeOf(HeadPair) + 8;

/// Host copy of tf_ds_glue_argmax_half: a half's first largest, a NaN never larger; `first` marks vocab 0's half.
pub fn halfArgmax(row: []const f32, first: bool) HeadPair {
    var bv: f32 = -std.math.inf(f32);
    var bi: u32 = 0x7fffffff;
    for (row, 0..) |v, i| {
        if (v == v and (v > bv or (v == bv and i < bi))) {
            bv = v;
            bi = @intCast(i);
        }
    }
    if (first and row.len > 0 and row[0] != row[0]) return .{ .v = row[0], .id = 0 };
    return .{ .v = bv, .id = bi };
}

/// Host copy of tf_ds_glue_head_merge: the ranks' half pairs into out[0..rows] -- argmaxRows' answer over the halves.
pub fn mergeHalfArgmax(pairs: []const HeadPair, rows: usize, world: usize, half: usize, out: []u32) void {
    for (0..rows) |r| {
        const v0 = pairs[r].v;
        if (v0 != v0) {
            out[r] = 0;
            continue;
        }
        var bv = v0;
        var bi: u32 = pairs[r].id;
        for (1..world) |k| {
            const p = pairs[k * rows + r];
            const id: u32 = @intCast(k * half + @as(usize, p.id));
            if (p.v > bv or (p.v == bv and id < bi)) {
                bv = p.v;
                bi = id;
            }
        }
        out[r] = bi;
    }
}

/// A candidate row's flag: nonzero when rank 0's half held a NaN among topCandidates' first `want` values.
pub fn candFlag(recv: []const u8, rank: usize, rows: usize, r: usize) u64 {
    const off = (rank * rows + r) * cand_stride;
    return std.mem.readInt(u64, recv[off..][0..8], .little);
}

/// A candidate row's j-th (value, local id) pair.
pub fn candPair(recv: []const u8, rank: usize, rows: usize, r: usize, j: usize) HeadPair {
    const off = (rank * rows + r) * cand_stride + 8 + j * @sizeOf(HeadPair);
    const bits = std.mem.readInt(u32, recv[off..][0..4], .little);
    const id = std.mem.readInt(u32, recv[off + 4 ..][0..4], .little);
    return .{ .v = @bitCast(bits), .id = id };
}

/// The host's merge of the ranks' per-half candidate lists: the `want` largest by sampling.before, as topCandidates'.
pub fn mergeCandidates(recv: []const u8, rows: usize, r: usize, world: usize, half: usize, want: usize, values: []f32, ids: []i64) usize {
    std.debug.assert(values.len >= want and ids.len >= want and want <= cand_slots);
    var n: usize = 0;
    for (0..world) |rank| {
        for (0..want) |j| {
            const p = candPair(recv, rank, rows, r, j);
            if (p.id == std.math.maxInt(u32)) continue; // an unused pair
            const gid: i64 = @intCast(rank * half + p.id);
            if (n == want and !sampling.before(p.v, gid, values[want - 1], ids[want - 1])) continue;
            var pos: usize = if (n < want) n else want - 1;
            while (pos > 0 and sampling.before(p.v, gid, values[pos - 1], ids[pos - 1])) : (pos -= 1) {
                values[pos] = values[pos - 1];
                ids[pos] = ids[pos - 1];
            }
            values[pos] = p.v;
            ids[pos] = gid;
            if (n < want) n += 1;
        }
    }
    return n;
}

/// The index tensors rounds.py's _ix makes from a round's inputs, by row (int64 [R] each, gi [R, 2]).
const Glue = enum(u8) { wslot, wbase, cbase1, ctarget1, gpos1, vis1, cbase2, ctarget2, gpos2, vis2, rslot, gi };
const glue_n = @as(usize, @backingInt(Glue.gi)) + 2; // gi (the last) takes two
/// The glue a split selection reads, again from the rank's first row on: the kit's variants want 16-byte alignment.
const own_glue = [_]Glue{ .cbase1, .vis1, .cbase2, .vis2 };

/// The least (rows / 2) * (bucket / 2) that splits: 2 rows past 128K positions, 4 past 64K, 8 past 32K, 16 past 16K.
const split_min_work = 128 << 10;

/// This rank's rows in all of a round's index layers, from Graphs.Key's fields alone; null: no split.
fn indexSplit(e: *const Engine, rows: usize, bucket: usize) !?index_rows.Plan {
    if (e.round_index == .off or rows < 2) return null;
    if (bucket <= e.c.candidate_blocks * e.c.candidate_block or rows / 2 * (bucket / 2) < split_min_work) return null;
    return try index_rows.Plan.init(rows, evenRows(e.round_rows), e.comm.rank);
}

/// The own_glue rows of a round's glue `hg`.
fn setOwnGlue(hg: []i64, own: index_rows.Plan) void {
    for (own_glue, glue_n..) |k, at| {
        const all = hg[@as(usize, @backingInt(k)) * max_rows ..][0..max_rows];
        @memcpy(hg[at * max_rows ..][0 .. own.end - own.first], all[own.first..own.end]);
    }
}

/// What a round that splits by keys reads beside own_glue (the glue's last rows): each row's first pool row and visible
/// keys in this rank's part, and its cut. Every layer it applies to has ratio 2 (splitsKeys).
const KeyGlue = enum(u8) { base, vis, cut };
const key_glue_n = @typeInfo(KeyGlue).@"enum".field_names.len;

/// The key_glue rows of a round's glue `hg` (`R` rows, from its cbase2 and vis2).
fn setKeyGlue(hg: []i64, R: usize, rank: usize) void {
    const row = struct {
        fn f(buf: []i64, at: usize, n: usize) []i64 {
            return buf[at * max_rows ..][0..n];
        }
    }.f;
    const at = glue_n + own_glue.len;
    index_keys.parts(rank, row(hg, @backingInt(Glue.cbase2), R), row(hg, @backingInt(Glue.vis2), R), row(hg, at, R), row(hg, at + 1, R), row(hg, at + 2, R));
}

const ref_glue_bytes = 2 * max_rows * 8;

/// Whether a round of `rows` rows splits its index layers before the candidate source by keys (TF_DS_INDEX_SPLIT_KEYS):
/// one answer for both ranks, from Graphs.Key's fields. The other index layers keep the row split, which it needs.
fn keysOn(e: *const Engine, own: ?index_rows.Plan, rows: usize, bucket: usize) bool {
    return e.split_keys != .off and own != null and index_keys.takes(rows, bucket / 2);
}

/// Whether index layer li of this round is split by keys: the candidate source must return its best blocks, and the
/// layers after it score that pool.
fn splitsKeys(e: *const Engine, rd: *const Round, li: usize) bool {
    return rd.by_keys and li < e.c.candidate_source and e.w.layers[li].ratio == 2;
}

/// The fewest rows a round exchanges its Engram rows at: a 1-row round saves 70 KB a layer, about what the second gather
/// costs, and keeps the projections' gather.
const engram_rows_min = 2;

/// Whether a round of `rows` rows runs its Engram layers by engramByRows: one answer for both ranks, from Graphs.Key's rows.
fn engramRowsOn(e: *const Engine, rows: usize) bool {
    return e.round_engram != .off and rows >= engram_rows_min;
}

/// R rounded up to even: a row of R int64 at that stride starts 16-byte aligned.
fn evenRows(r: usize) usize {
    return (r + 1) & ~@as(usize, 1);
}

/// A round's buffers for up to max_rows rows (Python allocates them a round; their contents never carry over).
pub const Round = struct {
    r: usize = 0,
    bucket: usize = 0,
    glue: u64, // int64 [glue_n + own_glue.len, max_rows]
    // RoundDecoder.inputs: one int64 buffer of five rows (ids, positions, slots, the extent's base and end). The
    // served [5, R] puts the positions R * 8 bytes in, 16-byte aligned at even R only. Here each row is R rounded up
    // to even, so they always are: the HIP Triton kit holds the aligned variants of the kernels that read them (a
    // pointer's alignment is a specialization, not the math)
    inputs: u64,
    ids: u64 = 0,
    pos: u64 = 0,
    zero: u64, // int64 [1] = 0: m._zero, sparse_attn's WLO in ring mode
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
    qa: u64, // bf16 [R, q_lora]
    ykv: u64, // bf16 [R, head_dim]
    ckv: u64, // the compressor's kv projection: bf16 (ratio 1) or fp32 [R, head_dim]
    cgate: u64, // fp32 [R, head_dim]
    qr: u64, // bf16 [R, q_lora]
    kout: u64, // bf16 [R, head_dim]: q_kv_norm's KV rows
    xhq: u64, // fp16 [wq_b, idx_wq_b][R, q_lora]: their rotated input rows (q_proj's group buffers)
    q: u64, // bf16 [R, heads, head_dim]
    iq: u64, // bf16 [R, index_heads, index_head_dim]
    iq4: u64, // its fp4_qd bytes
    iw: u64, // bf16 [R, index_heads]
    keys: u64, // int64 [R, nb]
    score: u64, // fp32 [R, nb]
    cand: u64, // u8 [R, nb / candidate_block]
    has_cand: bool = false,
    // past candidate_blocks blocks (TF_DS_CAND_ONLY, served on): the candidate source's block maxima, their top blocks
    // and the pool as block ids (int32 [R, candidate_blocks], -1 none) the later layers score alone
    bmax: u64, // fp32 [R, nb / candidate_block]
    pidx: u64, // int64 [R, candidate_blocks]
    cblk: u64, // int32 [R, candidate_blocks]
    has_cblk: bool = false,
    cidx: u64, // int64 [R rounded up to even, index_topk]
    own: ?index_rows.Plan = null, // this round's split of the index selection (indexSplit)
    by_keys: bool = false, // its layers before the candidate source split by keys instead (keysOn)
    kbest: u64 = 0, // TF_DS_INDEX_SPLIT_KEYS: int64 [2, R, index_topk], the ranks' best keys (gathered in place)
    dec_ref: u64 = 0, // TF_DS_INDEX_DEC=check: int64 [index layers, 2, R, index_topk], then the pools [2, R, dec_pool] (decRef)
    tile_ref: u64 = 0, // TF_DS_INDEX_TILE_SELECT=check: int64 [index layers, 2 forms, tpos | ids, R, index_topk] (tileRef)
    cidx_ref: u64 = 0, // TF_DS_ROUND_INDEX_ROWS=check or TF_DS_INDEX_SPLIT_KEYS=check: int64 [index layers, 2, R, index_topk] (cidxRef)
    kk: usize = 0,
    ktop: u64, // int64 [R, index_topk]: torch's top-k values
    tmax: u64, // int64 [R, nb / 64]: each 64-key tile's largest key (past TOPK_FUSED_MAX keys)
    pbufs: tri_index.PrunedBufs, // topk_select_pruned's tpos [R, k], cand [R, k * 64] and every [R]
    kvg: u64, // fp32 [R, 2, head_dim]: the group's positional-store rows
    sg: u64,
    lat2: u64, // bf16 [R, head_dim]: the pair's weighted sum
    lat: u64, // bf16 [R, head_dim]: the compressed latent
    ikp: u64, // bf16 [R, index_head_dim]: idx_wk's projection
    ik: u64, // bf16 [R, index_head_dim]: the index key
    o: u64, // bf16 [R, heads, head_dim]
    pm_: u64, // fp32 [R, heads, 8]: the split keys' partials
    pl_: u64,
    po_: u64, // fp32 [R, heads, 8, head_dim]
    xhwo: u64, // fp16 [wo_a group][R, K]: wo_a's rotated input rows (the merge writes them)
    xb: u64, // fp16 [R, wo_b.k]: wo_b's rotated input rows (wo_a's epilogue writes them)
    u: u64, // bf16 [R, groups * o_lora]
    pa: u64, // fp32 [R, D]
    ga: u64, // fp32 [world, R, D]
    // MoE
    gl: u64, // fp32 [R, D / 256, experts]: the gate's chunk sums
    pick: u64, // int32 [R, slots]
    mw: u64, // fp32 [R, slots]
    // a block whose shared expert runs alone (weights.Layer.shared; zero when none does): the routed slots' picks and
    // weights [R, slots - 1], its gate / up (fp32 [R, I]) and their activation (bf16 [R, I])
    pick_r: u64 = 0,
    mw_r: u64 = 0,
    sh_g: u64 = 0,
    sh_u: u64 = 0,
    sh_h: u64 = 0,
    sh_y: u64 = 0, // an edited shared down's rows before their edit (fp32 [R, D]; zero when no block is edited)
    pm: u64, // fp32 [R, D]
    gm: u64, // fp32 [world, R, D]
    // Engram
    e_in: u64, // bf16 [R, cols * engram_head_dim]: the rows read for this rank's hash columns
    ek: u64, // fp32 [R, engram_wkv.n]
    ekg: u64, // fp32 [world, R, engram_wkv.n]
    ekv: u64, // bf16 [R, engram_wkv.n]
    ekv_ref: u64 = 0, // TF_DS_ROUND_ENGRAM_ROWS=check: bf16 [Engram layers, 2, R, engram_wkv.n] (ekvRef)
    // the head and the taps
    xc: u64, // bf16 [R, D]
    hl: u64, // fp32 [R, columns]
    hg: u64, // fp32 [world, R, columns]
    logits: u64, // fp32 [R, world * columns]: the rows' logits, the ranks' columns in rank order
    // TF_DS_HEAD_ARGMAX: the pairs' gather [world, R] (8 B a row) and its send buffer; amax = the merge's u32 [R] out
    hp: u64,
    hpair: u64,
    // TF_DS_HEAD_ARGMAX sampled rounds: the candidates' send buffer and their gather; want = each half's top count
    hc: u64,
    hcr: u64,
    want: u8,
    head: HeadMode,
    amax: u64,
    taps: u64, // bf16 [R, taps * D]
    // wo_a's suh concatenated a layer (wo_a_rot: torch.cat of the slices' suh, cached on the layer)
    wo_suh: []u64,
    sink: tri_hc.Sink,
    // the mixes' side work (their dots and the Sinkhorn: useSide) on a stream of its own, joined at the next mix
    side: ?gpu.Stream = null,
    join: ?gpu.Event = null,
    side_out: bool = false,
    // the paced L2 prefetch (usePrefetch): the next kernels' weights touched into L2 on a stream of its own
    pf: ?gpu.Stream = null,
    pf_fork: ?gpu.Event = null,
    pf_join: ?gpu.Event = null,
    pf_out: bool = false,
    owed: ?tri_hc.Owed = null, // the last mix's coefficients, still to compute (tri_hc.late_rows): settled in gatherBeginPf
    late_to: usize = 0, // this stretch's end where its mixes behind a gather leave theirs owed, else 0
    pf_pending: ?ops_mod.Prefetch = null, // a gather site's prefetch waiting for its gather's stage (gatherPf)
    // the attention side stream (useAttnSide, TF_DS_ATTN_SIDE): a compressed layer's kv source work beside q's linears
    cside: ?gpu.Stream = null,
    cfork: ?gpu.Event = null,
    cjoin: ?gpu.Event = null,
    fuse_ref: u64 = 0, // TF_DS_DENSE_FUSE=check: fp32 [layers, 2, round rows, D]: wo_b's rows of the fused launch, then of the two
    cgz: u64 = 0, // its split-K partials (the indexer keys' linear: ch.gz is wq_b's meanwhile)
    timer: ?*PhaseTimer = null, // eager rounds' GPU time by phase (a profile)
    // a profile's GPU clocks a round (Model.useClock): at the forward's start, then before and after each stretch
    // a profile's kernel launches by the phase they end in (eager rounds: in a graph only its capture launches)
    launches: [32]u64 = @splat(0),
    launch_mark: u64 = 0,
    clk_layers: bool = false, // a clock at each layer's end alone (tag 64 + the layer), TF_DS_CLOCK_MARKS=2
    clk_marks: bool = false,
    clk_ratio: ?u8 = null, // phase clocks only in the layers of this compress ratio (TF_DS_CLOCK_MARKS=3: ratio 2)
    cur_ratio: u8 = 0, // the layer a stretch is on (its compress ratio) // clocks at every phase mark too (Model.useClock(true)), not only around the stretches
    clk: u64 = 0, // [1 + 2 * max_clocks] u64: the count, then each clock and its phase (PhaseTimer.Phase or clock_*)

    /// Where the round writes its attention partial and the MoE's [r, D] (fp32): pa / pm, or on HIP their gathers' own
    /// blocks (Engine.sendOf: in-place gathers); the gathers send from the same place.
    fn attnOut(rd: *const Round, e: *const Engine) u64 {
        return e.sendOf(rd.pa, rd.ga, rd.r * e.c.hidden * 4);
    }
    fn moeOut(rd: *const Round, e: *const Engine) u64 {
        return e.sendOf(rd.pm, rd.gm, rd.r * e.c.hidden * 4);
    }

    pub fn init(e: *const Engine, a: *prompt.Arena, gpa: std.mem.Allocator, context_cap: usize) !Round {
        const c = e.c;
        const w = e.w;
        const R = e.round_rows;
        if (R < default_rows or R > max_rows) return error.BadRoundRows;
        const d = c.hidden;
        const hc = c.hc;
        const hd = c.head_dim;
        const hl = e.heads();
        const l0 = w.layers[0];
        const nb_max = bucketFor(context_cap, context_cap); // (a stream reaches context_cap positions at most)
        var rd: Round = undefined;
        rd.r = 0;
        // the profile's clocks off until Model.useClock (rd starts undefined: a field default does not apply)
        rd.launches = @splat(0);
        rd.launch_mark = 0;
        rd.clk_layers = false;
        rd.clk_marks = false;
        rd.clk_ratio = null;
        rd.cur_ratio = 0;
        rd.clk = 0;
        rd.bucket = 0;
        rd.has_cand = false;
        rd.kk = 0;
        rd.glue = try a.take((glue_n + own_glue.len + @as(usize, if (e.split_keys != .off) key_glue_n else 0)) * max_rows * 8); // glue rows at max_rows apart
        rd.inputs = try a.take(5 * evenRows(R) * 8);
        rd.ids = rd.inputs;
        rd.pos = rd.inputs;
        rd.zero = try a.take(8);
        try prompt.fill(e, rd.zero, 0, 8);
        rd.h = try a.take(R * hc * d * 2);
        rd.h_alt = try a.take(R * hc * d * 2);
        rd.x = try a.take(R * d * 2);
        rd.part = try a.take(R * tri_basic.hc_blocks * 32 * 4);
        const hc_cnt = try a.take(64 * 4); // _hc_fused's arrival counters (tri_hc.Sink.cnt), zero; launches leave them zero
        try prompt.fill(e, hc_cnt, 0, 64 * 4);
        if (std.c.getenv("TF_HC_FUSE")) |v| tri_hc.fuse = std.mem.eql(u8, std.mem.span(v), "1"); // every rank alike (default off)
        rd.pre = try a.take(R * hc * 4);
        rd.pre_a = try a.take(R * hc * 4);
        rd.pre_f = try a.take(R * hc * 4);
        rd.post = try a.take(R * hc * 4);
        rd.comb = try a.take(R * hc * hc * 4);
        rd.qa = try a.take(R * c.q_lora * 2);
        rd.ykv = try a.take(R * hd * 2);
        rd.ckv = try a.take(R * hd * 4);
        rd.cgate = try a.take(R * hd * 4);
        rd.qr = try a.take(R * c.q_lora * 2);
        rd.kout = try a.take(R * hd * 2);
        rd.xhq = try a.take(2 * R * c.q_lora * 2);
        rd.q = try a.take(R * hl * hd * 2);
        rd.iq = try a.take(R * c.index_heads * c.index_head_dim * 2);
        rd.iq4 = try a.take(R * c.index_heads * c.index_head_dim * 2);
        rd.iw = try a.take(R * c.index_heads * 2);
        rd.keys = try a.take(R * nb_max * 8);
        rd.score = try a.take(R * nb_max * 4);
        rd.cand = try a.take(R * (nb_max / c.candidate_block + 1));
        rd.bmax = try a.take(R * (nb_max / c.candidate_block + 1) * 4);
        rd.pidx = try a.take(R * c.candidate_blocks * 8);
        rd.cblk = try a.take(R * c.candidate_blocks * 4);
        rd.has_cblk = false;
        rd.cidx = try a.take(evenRows(R) * c.index_topk * 8);
        rd.own = null;
        rd.by_keys = false;
        rd.kbest = if (e.split_keys != .off) try a.take(2 * R * c.index_topk * 8) else 0;
        rd.cidx_ref = 0;
        rd.dec_ref = 0;
        rd.tile_ref = 0;
        if (e.round_index == .check or e.split_keys == .check or e.index_dec == .check or e.tile_select == .check) {
            var n: usize = 0;
            for (w.layers) |lay| n += @intFromBool(lay.idx_wq_b != null);
            if (e.round_index == .check or e.split_keys == .check) rd.cidx_ref = try a.take(n * 2 * R * c.index_topk * 8 + ref_glue_bytes);
            if (e.tile_select == .check) rd.tile_ref = try a.take(n * 4 * R * c.index_topk * 8);
            if (e.index_dec == .check) rd.dec_ref = try a.take(n * 2 * R * c.index_topk * 8 + 2 * R * decPool(c));
        }
        rd.fuse_ref = if (e.dense_fuse == .check) try a.take(w.layers.len * 2 * R * c.hidden * 4) else 0;
        rd.ktop = try a.take(R * c.index_topk * 8);
        rd.tmax = try a.take(R * (nb_max / tri_index.tile + 1) * 8);
        rd.pbufs = .{ .tpos = try a.take(R * c.index_topk * 8), .cand = try a.take(R * c.index_topk * tri_index.tile * 8), .every = try a.take(R * 8) };
        {
            // topk_select_pruned's `every`: a visible count past every tile position (torch.full, each call)
            var ev: [max_rows]i64 = @splat(tri_index.every_vis);
            try prompt.upload(e, rd.pbufs.every, &ev, R * 8);
        }
        rd.kvg = try a.take(R * 2 * hd * 4);
        var cgz: usize = 1;
        for (w.layers) |lay| if (lay.idx_wk) |iwk| {
            cgz = @max(cgz, exl3_linear.zFloats(&.{iwk}, R));
        };
        rd.cgz = try a.take(cgz * 4);
        rd.sg = try a.take(R * 2 * hd * 4);
        rd.lat2 = try a.take(R * hd * 2);
        rd.lat = try a.take(R * hd * 2);
        rd.ikp = try a.take(R * c.index_head_dim * 2);
        rd.ik = try a.take(R * c.index_head_dim * 2);
        rd.o = try a.take(R * hl * hd * 2);
        rd.pm_ = try a.take(R * hl * tri_attn.attn_splits * 4);
        rd.pl_ = try a.take(R * hl * tri_attn.attn_splits * 4);
        rd.po_ = try a.take(R * hl * tri_attn.attn_splits * hd * 4);
        var wo_k: usize = 0;
        for (l0.wo_a[0..l0.groups]) |wo| wo_k += wo.k;
        rd.xhwo = try a.take(R * wo_k * 2);
        rd.xb = try a.take(R * l0.wo_b.k * 2);
        rd.u = try a.take(R * l0.groups * l0.wo_a[0].n * 2);
        rd.pa = try a.take(R * d * 4);
        rd.ga = try a.take(e.world * R * d * 4);
        rd.gl = try a.take(R * (d / 256) * c.experts * 4);
        rd.pick = try a.take(R * e.slots() * 4);
        rd.mw = try a.take(R * e.slots() * 4);
        rd.pm = try a.take(R * d * 4);
        rd.gm = try a.take(e.world * R * d * 4);
        rd.pick_r = 0;
        rd.mw_r = 0;
        rd.sh_g = 0;
        rd.sh_u = 0;
        rd.sh_h = 0;
        rd.sh_y = 0;
        for (w.layers) |lay| {
            const sh = lay.shared orelse continue;
            rd.pick_r = try a.take(R * (e.slots() - 1) * 4);
            rd.mw_r = try a.take(R * (e.slots() - 1) * 4);
            rd.sh_g = try a.take(R * sh.w1.n * 4);
            rd.sh_u = try a.take(R * sh.w3.n * 4);
            rd.sh_h = try a.take(R * sh.w1.n * 2);
            break;
        }
        // an edited down's rows before their edit (prompt.SharedBufs.y)
        for (w.layers) |lay| if (lay.shared) |sh| if (sh.edit != null) {
            rd.sh_y = try a.take(R * d * 4);
            break;
        };
        rd.e_in = 0;
        rd.ek = 0;
        rd.ekg = 0;
        rd.ekv = 0;
        rd.ekv_ref = 0;
        for (w.layers) |lay| {
            const ew = lay.engram_wkv orelse continue;
            rd.e_in = try a.take(R * ew.k * 2);
            const en = if (two2d(e)) |tw| tw.engramWidth() else ew.n; // the summed projection's width (2D: both pairs')
            rd.ek = try a.take(R * ew.n * 4);
            rd.ekg = try a.take(e.world * R * en * 4);
            rd.ekv = try a.take(R * en * 2);
            if (e.round_engram == .check) rd.ekv_ref = try a.take(c.engram_layers.slice().len * 2 * R * en * 2);
            break;
        }
        rd.xc = try a.take(R * d * 2);
        const hh = if (two2d(e)) |tw| tw.hw[0] + tw.hw[1] else w.head.n; // a rank's vocabulary half (2D: both pairs' parts)
        rd.hl = try a.take(R * w.head.n * 4);
        rd.hg = try a.take(e.world * R * hh * 4);
        rd.logits = try a.take(R * e.world * hh * 4);
        rd.hp = try a.take(R * 8);
        rd.hpair = try a.take(e.world * R * 8);
        rd.hc = try a.take(R * cand_stride);
        rd.hcr = try a.take(e.world * R * cand_stride);
        rd.want = 0;
        rd.head = .full;
        rd.amax = 0;
        rd.taps = try a.take(R * @max(c.dspark_taps.slice().len, 1) * d * 2);
        // wo_a_rot's suh: the slices' suh one after another (torch.cat's bytes)
        rd.wo_suh = try gpa.alloc(u64, w.layers.len);
        for (w.layers, 0..) |lay, li| {
            var k: usize = 0;
            for (lay.wo_a[0..lay.groups]) |wo| k += wo.k;
            const dst = try a.take(k * 2);
            var off: usize = 0;
            for (lay.wo_a[0..lay.groups]) |wo| {
                try gpu.copyD2DAsync(e.d, e.s.handle, dst + off * 2, wo.suh, wo.k * 2);
                off += wo.k;
            }
            rd.wo_suh[li] = dst;
        }
        var ev = try gpu.Event.init(e.d, false);
        errdefer ev.deinit();
        // the Sinkhorn half's side stream is this stream (useSide gives it one of its own): its launches keep their
        // order and plain (no-PDL) launches
        rd.sink = .{ .s = e.s, .fork = ev, .cnt = hc_cnt };
        rd.side = null;
        rd.join = null;
        rd.side_out = false;
        rd.pf = null;
        rd.pf_fork = null;
        rd.pf_join = null;
        rd.pf_out = false;
        rd.owed = null;
        rd.late_to = 0;
        rd.pf_pending = null;
        rd.cside = null;
        rd.cfork = null;
        rd.cjoin = null;
        rd.timer = null;
        return rd;
    }

    /// The mixes' side work (the dots of the stored streams and the Sinkhorn) on a stream of its own, as the served
    /// build runs it: forked behind each mix's finish, joined before the next mix reads what it wrote. Its kernels and
    /// their inputs are the same, so the bytes are.
    pub fn useSide(rd: *Round, e: *const Engine) !void {
        if (tri_hc.inline_mix) return error.HcInlineHasNoSide; // (TF_DS_HC_INLINE: no side work is left)
        if (rd.side != null) return;
        var s = try gpu.Stream.init(e.d, true);
        errdefer s.deinit();
        rd.join = try gpu.Event.init(e.d, false);
        rd.side = s;
        rd.sink.s = s;
    }

    pub fn dropSide(rd: *Round, e: *const Engine) void {
        if (rd.join) |*j| j.deinit();
        if (rd.side) |*s| s.deinit();
        rd.join = null;
        rd.side = null;
        rd.sink.s = e.s;
    }

    /// TF_DS_ATTN_SIDE: a compressed layer's kv source work and the indexer's weights on a side stream; same bytes.
    pub fn useAttnSide(rd: *Round, e: *const Engine) !void {
        if (rd.cside != null) return;
        var s = try gpu.Stream.init(e.d, true);
        errdefer s.deinit();
        var f = try gpu.Event.init(e.d, false);
        errdefer f.deinit();
        rd.cjoin = try gpu.Event.init(e.d, false);
        rd.cfork = f;
        rd.cside = s;
    }

    pub fn dropAttnSide(rd: *Round) void {
        if (rd.cfork) |*x| x.deinit();
        if (rd.cjoin) |*x| x.deinit();
        if (rd.cside) |*s| s.deinit();
        rd.cfork = null;
        rd.cjoin = null;
        rd.cside = null;
    }

    /// The paced L2 prefetch, as the served build's trace shows it: three launches a layer on a stream of its own, each
    /// touching the next kernels' weights into L2 while the current ones run (after the q/kv linears: wo_a and wo_b;
    /// after wo_b: the router; after the experts: the next layer's input linears). It writes nothing.
    pub fn usePrefetch(rd: *Round, e: *const Engine) !void {
        if (rd.pf != null) return;
        var s = try gpu.Stream.init(e.d, true);
        errdefer s.deinit();
        rd.pf_fork = try gpu.Event.init(e.d, false);
        rd.pf_join = try gpu.Event.init(e.d, false);
        rd.pf = s;
    }

    pub fn dropPrefetch(rd: *Round) void {
        if (rd.pf_fork) |*x| x.deinit();
        if (rd.pf_join) |*x| x.deinit();
        if (rd.pf) |*s| s.deinit();
        rd.pf_fork = null;
        rd.pf_join = null;
        rd.pf = null;
    }

    /// These ranges touched into L2 behind the work queued so far, on the prefetch stream.
    /// One paced L2 prefetch launch on its stream: `ranges` in order, the last one cut where the launch reaches `budget`
    /// bytes (the served launches move at most 16 MiB, 8 MiB behind wo_b).
    pub fn prefetch(rd: *Round, e: *const Engine, ranges: []const [2]u64, budget: u64, at_gather: bool) !void {
        if (rd.pf == null) return;
        var a: ops_mod.Prefetch = .{};
        var left = budget;
        for (ranges) |r| {
            if (r[1] == 0 or a.n == 16 or left == 0) continue;
            const take = @min(r[1], left);
            a.ptr[@intCast(a.n)] = r[0];
            a.bytes[@intCast(a.n)] = take;
            a.n += 1;
            left -= take;
        }
        if (a.n == 0) return;
        if (at_gather and two2d(e) == null and !gatherUsesRing(e)) {
            if (rd.pf_pending != null) return error.PrefetchPending;
            rd.pf_pending = a; // forked by gatherPf, between the gather's stage and collect
            return;
        }
        try rd.forkPrefetch(e, a);
    }

    fn forkPrefetch(rd: *Round, e: *const Engine, a: ops_mod.Prefetch) !void {
        const s = rd.pf.?;
        try rd.pf_fork.?.record(e.s);
        try s.wait(rd.pf_fork.?);
        try e.ops.l2Prefetch(s, a);
        try rd.pf_join.?.record(s);
        rd.pf_out = true;
    }

    /// Begins a site's gather and forks any deferred prefetch behind its stage; a failed fork aborts the collectives.
    pub fn gatherBeginPf(rd: *Round, e: *const Engine, src: u64, dst: u64, count: usize, site: coll.Site) !coll.Coll.Pending {
        const a = rd.pf_pending;
        rd.pf_pending = null;
        const p = try e.comm.gatherBegin(site, src, dst, count, .f32, e.s);
        if (a) |pf| rd.forkPrefetch(e, pf) catch |err| {
            std.log.warn("round: the prefetch fork in {s} {d}'s begun gather failed ({s}); collectives aborted", .{ @tagName(site.phase), site.layer, @errorName(err) });
            e.comm.abort(.device_fault);
            return error.CollectiveFailed;
        };
        try settleBegun(e, &rd.owed);
        return p;
    }

    /// A site's gather, a deferred prefetch forked between its stage and collect; a failed fork aborts the collectives.
    pub fn gatherPf(rd: *Round, e: *const Engine, src: u64, dst: u64, count: usize, site: coll.Site) !void {
        if (rd.pf_pending == null) return e.gatherF32(src, dst, count, site);
        const p = try rd.gatherBeginPf(e, src, dst, count, site);
        try e.comm.gatherEnd(p, e.s);
    }

    /// The main stream waits for the prefetches forked so far (a stretch ends joined: its graph's every stream).
    pub fn joinPrefetch(rd: *Round, e: *const Engine) !void {
        if (rd.pf_pending != null) return error.PrefetchPending; // a deferred fork never met its gather
        if (!rd.pf_out) return;
        try e.s.wait(rd.pf_join.?);
        rd.pf_out = false;
    }

    pub const max_clocks = 512;
    pub const clock_start = 250; // the forward's start
    pub const clock_wait = 251; // before a stretch: the GPU waiting on the host since the last clock
    pub const clock_tail = 252; // after a stretch: its work past its last phase

    /// A clock kernel on the main stream (captured into a graph like any kernel, its slot fixed by the round's order).
    fn clock(rd: *Round, e: *const Engine, ph: u8) !void {
        if (rd.clk == 0) return;
        try e.ops.gpuClock(e.s, rd.clk, ph, ph == clock_start, max_clocks);
    }

    fn mark(rd: *Round, e: *const Engine, p: PhaseTimer.Phase) !void {
        if (rd.clk != 0 and rd.clk_marks and (rd.clk_ratio == null or rd.clk_ratio.? == rd.cur_ratio)) {
            const now = gpu.launch.count;
            rd.launches[@intFromEnum(p)] += now -% rd.launch_mark;
            rd.launch_mark = now;
            try rd.clock(e, @intFromEnum(p));
        }
        if (rd.timer) |t| try t.mark(e.s, p);
    }

    /// The main stream waits for the side work forked so far.
    fn joinSide(rd: *Round, e: *const Engine) !void {
        if (!rd.side_out) return;
        try e.s.wait(rd.join.?);
        rd.side_out = false;
    }

    fn g(rd: *const Round, k: Glue) u64 {
        return rd.glue + @as(u64, @backingInt(k)) * max_rows * 8;
    }

    fn fuseRef(rd: *const Round, e: *const Engine, li: usize, which: usize) u64 {
        return rd.fuse_ref + (2 * li + which) * e.round_rows * e.c.hidden * 4;
    }

    /// g of an own_glue row, from this rank's first row on.
    fn ownG(rd: *const Round, k: Glue) u64 {
        return rd.glue + @as(u64, glue_n + std.mem.indexOfScalar(Glue, &own_glue, k).?) * max_rows * 8;
    }

    /// A key_glue row.
    fn keyG(rd: *const Round, k: KeyGlue) u64 {
        return rd.glue + @as(u64, glue_n + own_glue.len + @backingInt(k)) * max_rows * 8;
    }

    /// Index layer li's block `which` of dec_ref (0: Triton's ids of this rank's rows, 1: aux.index_dec's).
    fn decRef(rd: *const Round, e: *const Engine, li: usize, which: usize) u64 {
        var n: usize = 0;
        for (e.w.layers[0..li]) |lay| n += @intFromBool(lay.idx_wq_b != null);
        return rd.dec_ref + (2 * n + which) * e.round_rows * e.c.index_topk * 8;
    }

    /// Index layer li's block of tile_ref: form 0 _topk_sel's, 1 the top-k's; what 0 the tiles (tpos), 1 the final ids.
    fn tileRef(rd: *const Round, e: *const Engine, li: usize, form: usize, what: usize) u64 {
        var n: usize = 0;
        for (e.w.layers[0..li]) |lay| n += @intFromBool(lay.idx_wq_b != null);
        return rd.tile_ref + (4 * n + 2 * form + what) * e.round_rows * e.c.index_topk * 8;
    }

    /// The candidate source's pools of the same two runs, after the ids.
    fn decPoolRef(rd: *const Round, e: *const Engine, which: usize) u64 {
        return rd.decRef(e, e.w.layers.len, 0) + which * e.round_rows * decPool(e.c);
    }

    /// Index layer li's block `which` of cidx_ref (0: every row selected here, 1: the round's cidx).
    fn cidxRef(rd: *const Round, e: *const Engine, li: usize, which: usize) u64 {
        var n: usize = 0;
        for (e.w.layers[0..li]) |lay| n += @intFromBool(lay.idx_wq_b != null);
        return rd.cidx_ref + (2 * n + which) * e.round_rows * e.c.index_topk * 8;
    }

    /// rowsRef's glue, after the ids: row 0 its first pool rows, 1 its visible keys.
    fn refGlue(rd: *const Round, e: *const Engine, which: usize) u64 {
        return rd.cidxRef(e, e.w.layers.len, 0) + which * max_rows * 8;
    }

    /// Engram layer li's block `which` of ekv_ref (0: the projections' gather's sum, 1: the rows exchange's).
    fn ekvRef(rd: *const Round, e: *const Engine, li: usize, which: usize) !u64 {
        const j = std.mem.indexOfScalar(u16, e.c.engram_layers.slice(), @intCast(li)) orelse return error.NotAnEngramLayer;
        return rd.ekv_ref + (2 * j + which) * e.round_rows * e.w.layers[li].engram_wkv.?.n * 2;
    }

    /// Where an Engram layer's own rows are read into: engramByRows gathers them in place, so straight into this rank's
    /// block of ekg; the projections' gather takes them from e_in (the check mode, which runs both, reads them into both).
    fn engramIn(rd: *const Round, e: *const Engine, li: usize, k: usize) !u64 {
        if (!engramRowsOn(e, rd.r)) return rd.e_in;
        if (k != e.w.layers[li].engram_wkv.?.k) return error.EngramShape;
        return rd.ekg + e.comm.rank * rd.r * k * 2;
    }
};

/// rounds.py _ix's tensors for these rows (each row's slot and extent), made on the host and uploaded in one copy.
fn setGlue(e: *const Engine, rd: *Round, rows: Rows) !void {
    const R = rows.ids.len;
    var hg: [(glue_n + own_glue.len + key_glue_n) * max_rows]i64 = @splat(0);
    const rs: i64 = @intCast(e.c.window + ring_extra);
    const raw: i64 = raw_rows;
    for (0..R) |i| {
        const p = rows.pos[i];
        const at = struct {
            fn f(buf: []i64, k: Glue, r: usize) *i64 {
                return &buf[@as(usize, @backingInt(k)) * max_rows + r];
            }
        }.f;
        const slot = rows.slotOf(i);
        const base = rows.baseOf(i);
        // wbase = slot * RS, wslot = wbase + pos % RS
        at(&hg, .wbase, i).* = slot * rs;
        at(&hg, .wslot, i).* = slot * rs + @mod(p, rs);
        // ratio 1: cbase = base, ctarget = cbase + pos, gpos = pos, vis = pos + 1
        at(&hg, .cbase1, i).* = base;
        at(&hg, .ctarget1, i).* = base + p;
        at(&hg, .gpos1, i).* = p;
        at(&hg, .vis1, i).* = p + 1;
        // ratio 2: groups = pos // 2, target = groups if the group is complete else the extent's last row (scratch)
        const cb2 = @divFloor(base, 2);
        const groups = @divFloor(p, 2);
        const scratch = @divFloor(rows.endOf(i), 2) - 1 - cb2;
        at(&hg, .cbase2, i).* = cb2;
        at(&hg, .ctarget2, i).* = cb2 + (if (@mod(p + 1, 2) == 0) groups else scratch);
        at(&hg, .gpos2, i).* = groups * 2;
        at(&hg, .vis2, i).* = @divFloor(p + 1, 2);
        // rslot = slot * RAW + pos % RAW; gi = rbase + (groups * 2 + [0, 1]) % RAW, rbase = slot * RAW
        at(&hg, .rslot, i).* = slot * raw + @mod(p, raw);
        const gi0 = @as(usize, @backingInt(Glue.gi)) * max_rows;
        hg[gi0 + 2 * i] = slot * raw + @mod(groups * 2, raw);
        hg[gi0 + 2 * i + 1] = slot * raw + @mod(groups * 2 + 1, raw);
    }
    if (rd.own) |own| setOwnGlue(&hg, own);
    if (rd.by_keys) setKeyGlue(&hg, R, e.comm.rank);
    const n_glue: usize = if (rd.by_keys) glue_n + own_glue.len + key_glue_n else if (rd.own != null) glue_n + own_glue.len else glue_n;
    try prompt.upload(e, rd.glue, &hg, n_glue * max_rows * 8);
    // RoundDecoder.set: [ids, pos, slots, base, end] in one copy, each row evenRows(R) long (16-byte aligned)
    const rp = evenRows(R);
    var in: [5 * evenRows(max_rows)]i64 = @splat(0);
    for (0..R) |i| {
        in[i] = rows.ids[i];
        in[rp + i] = rows.pos[i];
        in[2 * rp + i] = rows.slotOf(i);
        in[3 * rp + i] = rows.baseOf(i);
        in[4 * rp + i] = rows.endOf(i);
    }
    try prompt.upload(e, rd.inputs, &in, 5 * rp * 8);
    rd.ids = rd.inputs;
    rd.pos = rd.inputs + rp * 8;
}

/// The layer's RoPE table rows (model.py _cs: the compressed table for a compressed layer).
fn ropeOf(e: *const Engine, lay: weights.Layer) prompt.Rope {
    return if (lay.ratio != 0) e.compressed else e.plain;
}

/// _attention2 with _kv_idx (kv_done: q_kv_norm wrote the window KV), the served switches, xh none (hc_rot off): the
/// layer's attention partial pa [R, D] fp32 from its mixed rows x.
fn attention(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, sh: *prompt.Shared, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const t = e.t;
    const R = rd.r;
    const hd = c.head_dim;
    const rd_dim = c.rope_dim;
    const hl = e.heads();
    const ratio: usize = lay.ratio;
    const rope = ropeOf(e, lay);
    const ring = rings[li];
    const ring_rows = c.window + ring_extra;
    const pos = rd.pos;
    // attn_in: wq_a, wkv and (a kv source of a compressed layer) the compressor's, one group
    const has_comp = ratio != 0 and lay.comp_wkv != null;
    const ck_dt: exl3_linear.DType = if (ratio == 1) .bf16 else .f32;
    {
        var ls: [4]weights.Linear = undefined;
        var outs: [4]u64 = undefined;
        var lds: [4]usize = undefined;
        var dts: [4]exl3_linear.DType = undefined;
        var n: usize = 0;
        ls[n] = lay.wq_a;
        outs[n] = rd.qa;
        lds[n] = lay.wq_a.n;
        dts[n] = .bf16;
        n += 1;
        ls[n] = lay.wkv;
        outs[n] = rd.ykv;
        lds[n] = hd;
        dts[n] = .bf16;
        n += 1;
        if (has_comp) {
            ls[n] = lay.comp_wkv.?;
            outs[n] = rd.ckv;
            lds[n] = hd;
            dts[n] = ck_dt;
            n += 1;
            if (lay.comp_wgate) |cg| {
                ls[n] = cg;
                outs[n] = rd.cgate;
                lds[n] = hd;
                dts[n] = .f32;
                n += 1;
            }
        }
        const xs = [_]u64{ rd.x, rd.x, rd.x, rd.x };
        const ldxs = [_]usize{ c.hidden, c.hidden, c.hidden, c.hidden };
        try prompt.grouped(e, ch, R, ls[0..n], xs[0..n], ldxs[0..n], outs[0..n], lds[0..n], dts[0..n]);
    }
    try rd.mark(e, .a_in);
    // the indexer's top-k takes every entry it scans (short contexts): its selection needs no scores
    const has_idx = ratio != 0 and lay.idx_wq_b != null;
    const nb: usize = if (ratio != 0) rd.bucket / ratio else 0;
    const idx_all = has_idx and li != c.candidate_source and nb <= c.index_topk;
    const need_iq = has_idx and !idx_all;
    // TF_DS_ATTN_SIDE: the compressor's chain and indexer weights on a side stream, joined before the indexer
    const comp_side = rd.cside != null and ratio != 0 and lay.comp_wkv != null;
    if (comp_side) {
        const side = rd.cside.?;
        try rd.cfork.?.record(e.s);
        try side.wait(rd.cfork.?);
        var es = e.*;
        es.s = side;
        es.t.stream = side;
        try compressKv(&es, rd, ch, cs, rd.cgz, lay, li, rope);
        sh.kv_layer = li;
        if (need_iq) try tri_norm.rowmmWts(es.t, rd.x, c.hidden, lay.idx_proj_h, exact.indexScale(c.index_head_dim, c.index_heads), rd.iw, R, c.hidden, c.index_heads);
        try rd.cjoin.?.record(side);
    }
    // q_proj with kv (rot_q): q's RMSNorm writes wq_b's (and the indexer wq_b's) rotated rows and the window KV into
    // the ring in one launch; wq_b's epilogue applies q's RoPE
    {
        var rot: [2]tri_norm.Rot = undefined;
        var calls: [2]exl3_linear.Call = undefined;
        var n: usize = 0;
        const qls = [_]?weights.Linear{ lay.wq_b, if (need_iq) lay.idx_wq_b else null };
        const outs = [_]u64{ rd.q, rd.iq };
        for (qls) |ol| {
            const l = ol orelse continue;
            const xh = rd.xhq + n * R * c.q_lora * 2;
            rot[n] = .{ .suh = l.suh, .h = xh };
            calls[n] = .{ .layer = l, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = xh, .y = outs[n], .ldy = @intCast(l.n), .y_dtype = .bf16, .counters = 0 };
            if (n == 0) calls[n].rope = .{ .cos = rope.cos, .sin = rope.sin, .pos = pos, .hd = @intCast(hd), .rd = @intCast(rd_dim) };
            n += 1;
        }
        try tri_norm.qKvNorm(t, rd.qa, lay.wq_a.n, lay.q_norm, c.eps, rot[0..n], rd.ykv, lay.kv_norm, rope.cos, rope.sin, pos, ring, ring_rows, rd.g(.wslot), true, rd_dim, rd.qr, rd.kout, R, lay.wq_a.n, hd);
        try prompt.groupedRotated(e, ch, R, calls[0..n]);
    }
    // the prefetch: this layer's wo_a and wo_b behind q's linears
    {
        var r: [5][2]u64 = @splat(.{ 0, 0 });
        for (lay.wo_a[0..lay.groups], 0..) |wo, j| r[j] = linearBytes(wo);
        r[4] = linearBytes(lay.wo_b);
        try rd.prefetch(e, &r, prefetch_budget, false);
    }
    try rd.mark(e, .a_q);
    // _kv_idx: the compressor's caches (a kv source) and the indexer's selection
    var comp: tri_attn.Comp = .none;
    var cbase: ?u64 = null;
    if (ratio != 0) {
        const cb_k: Glue = if (ratio == 1) .cbase1 else .cbase2;
        cbase = rd.g(cb_k);
        if (comp_side) {
            try e.s.wait(rd.cjoin.?);
        } else if (lay.comp_wkv != null) {
            try compressKv(e, rd, ch, cs, ch.gz, lay, li, rope);
            sh.kv_layer = li;
        }
        const src = sh.kv_layer orelse return error.NoKvSource;
        const vis = rd.g(if (ratio == 1) .vis1 else .vis2);
        if (idx_all) {
            // topk_indices of every scanned key is 0 .. nb - 1 whatever the scores, then the visible mask (on the
            // device: no host round trip in the round)
            if (nb > 512) return notPorted(@src());
            try e.ops.iotaVis(e.s, vis, rd.cidx, nb, R);
            rd.kk = nb;
        } else if (lay.idx_wq_b != null) {
            const ih = c.index_heads;
            const id = c.index_head_dim;
            try tri_norm.ropeHeads(t, rd.iq, rope.cos, rope.sin, pos, rd_dim, false, R, ih, id);
            try tri_attn.fp4QdP2(t, rd.iq, rd.iq4, R * ih * id);
            if (!comp_side) try tri_norm.rowmmWts(t, rd.x, c.hidden, lay.idx_proj_h, exact.indexScale(c.index_head_dim, c.index_heads), rd.iw, R, c.hidden, ih);
            rd.kk = try indexIds(e, rd, cs, li, src, nb);
        }
        comp = .{ .fp4 = .{ .codes = cs.comp_codes[src], .scales = cs.comp_scales[src] } };
    }
    try rd.mark(e, .a_idx);
    // rot_attn: the merge applies the inverse RoPE and writes wo_a's rotated input rows; wo_ab with its fold
    const gk = lay.wo_a[0].k;
    try tri_attn.sparseAttn(t, .{
        .q = rd.q,
        .out = rd.o,
        .rows = R,
        .h = hl,
        .hd = hd,
        .sink = lay.sink,
        .wsrc = ring,
        .wsrc_rows = ring_rows,
        .wlo = rd.zero,
        .ring = true,
        .comp = comp,
        .idx = if (ratio != 0) rd.cidx else 0,
        .n_idx = if (ratio != 0) rd.kk else 0,
        .pos = pos,
        .scale = prompt.scale(hd),
        .window = c.window,
        .wbase = rd.g(.wbase),
        .cbase = cbase,
        .ring_rows = ring_rows,
        .rot = .{ .cos = rope.cos, .sin = rope.sin, .rd = rd_dim, .suh = rd.wo_suh[li], .xh = rd.xhwo, .gh = gk / hd },
        .parts = .{ .pm = rd.pm_, .pl = rd.pl_, .po = rd.po_ },
    });
    try rd.mark(e, .a_core);
    var calls: [exl3_linear.gmax]exl3_linear.Call = undefined;
    const uw = lay.groups * lay.wo_a[0].n;
    var col: usize = 0;
    var off: usize = 0;
    // a dense wo_b (weights.Linear.dense) reads u as it is: wo_a's epilogue rotates no rows for it
    const dense_wo_b = lay.wo_b.dense != 0;
    if ((dense_wo_b or lay.wo_b_edit != null) and two2d(e) != null) return error.NotPortedYet;
    for (lay.wo_a[0..lay.groups], 0..) |wo, gi| {
        const rot: ?exl3_linear.RotOut = if (two2d(e)) |tw| round2d.woRot(tw, lay, col) else if (dense_wo_b) null else .{ .suh = lay.wo_b.suh, .xh = rd.xb, .ldr = @intCast(lay.wo_b.k), .off = @intCast(col) };
        calls[gi] = .{ .layer = wo, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = rd.xhwo + off * 2, .y = rd.u + col * 2, .ldy = @intCast(uw), .y_dtype = .bf16, .counters = 0, .rot = rot };
        col += wo.n;
        off += R * wo.k;
    }
    const wo_b: exl3_linear.Call = .{ .layer = lay.wo_b, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = rd.xb, .y = rd.attnOut(e), .ldy = @intCast(lay.wo_b.n), .y_dtype = .f32, .counters = 0 };
    if (e.dense_fuse != .off and two2d(e) == null and !dense_wo_b) {
        // TF_DS_DENSE_FUSE: wo_a and wo_b as one launch (the prefetch above stays ahead of both)
        if (e.dense_fuse == .check) try fuseCheck(e, rd, ch, li, calls[0..lay.groups], wo_b) else try prompt.groupedPair(e, ch, R, calls[0..lay.groups], wo_b);
        try rd.mark(e, .a_woa);
        try rd.mark(e, .a_x);
    } else {
        try prompt.groupedRotated(e, ch, R, calls[0..lay.groups]);
        try rd.mark(e, .a_woa);
        if (two2d(e)) |tw| try round2d.woExchange(tw, e, rd.xb, R); // 2D: the column partner's half of wo_b's input rows
        try rd.mark(e, .a_x);
        if (dense_wo_b) {
            try dense.gemv(e.dk orelse return error.NoDenseKernels, e.s, lay.wo_b, rd.u, uw, rd.attnOut(e), c.hidden, R, false);
        } else {
            var cb_call = [_]exl3_linear.Call{wo_b};
            try prompt.groupedRotated(e, ch, R, &cb_call);
        }
    }
    // an edited wo_b (edit.zig): this rank's partial rows edited in place, before the gather sums them
    if (lay.wo_b_edit) |ed| try dense.edit(e.dk orelse return error.NoDenseKernels, e.s, ed, rd.attnOut(e), c.hidden, rd.attnOut(e), c.hidden, c.hidden, R, false);
    // the prefetch behind wo_b: the ffn mix's weights, the router, the shared expert's gate
    const fw, const left = warmMix(lay.hc_ffn[0], c, prefetch_budget / 2, li < rd.late_to);
    try rd.prefetch(e, &.{ fw, .{ lay.gate_w, @as(u64, c.experts) * c.hidden * 2 }, lay.experts.shared_gate, lay.experts.shared_up, lay.experts.shared_down }, left, true);
}

/// TF_DS_DENSE_FUSE=check: the fused launch first, on poisoned wo_b inputs (a program that did not wait would read them),
/// then the two launches, whose rows the round goes on with; both runs' wo_b rows are kept for checkDenseFuse.
fn fuseCheck(e: *const Engine, rd: *const Round, ch: *const Chunk, li: usize, calls: []exl3_linear.Call, wo_b: exl3_linear.Call) !void {
    const row = wo_b.layer.n * 4;
    const f = exl3_linear.pairKernel(e.lin, calls, wo_b, rd.r) orelse return prompt.groupedPair(e, ch, rd.r, calls, wo_b);
    try prompt.fill(e, rd.xb, 0xff, rd.r * wo_b.layer.k * 2);
    try prompt.fusedPair(e, ch, f, rd.r, calls, wo_b);
    try e.ops.copyRows(e.s, wo_b.y, row, rd.fuseRef(e, li, 0), row, row, rd.r);
    try prompt.groupedRotated(e, ch, rd.r, calls);
    var l = [_]exl3_linear.Call{wo_b};
    try prompt.groupedRotated(e, ch, rd.r, &l);
    try e.ops.copyRows(e.s, wo_b.y, row, rd.fuseRef(e, li, 1), row, row, rd.r);
}

var fuse_checked: bool = false; // the first round compared has been logged

/// TF_DS_DENSE_FUSE=check, after a synchronized round: every fused layer's wo_b rows against the two launches'.
pub fn checkDenseFuse(e: *const Engine, rd: *const Round) !void {
    if (rd.r > exl3_linear.pair_rows) return; // two launches: nothing to compare
    var layers: usize = 0;
    const n = rd.r * e.c.hidden * 4;
    const a = std.heap.page_allocator;
    const got = try a.alloc(u8, n);
    defer a.free(got);
    const want = try a.alloc(u8, n);
    defer a.free(want);
    for (e.w.layers, 0..) |lay, li| {
        if (exl3_linear.pairOf(e.lin, lay.wo_a[0..lay.groups], lay.wo_b) == null) continue;
        layers += 1;
        try gpu.copyD2H(e.d, got, rd.fuseRef(e, li, 0));
        try gpu.copyD2H(e.d, want, rd.fuseRef(e, li, 1));
        const i = std.mem.indexOfDiff(u8, want, got) orelse continue;
        std.log.err("dsv41: TF_DS_DENSE_FUSE=check: rank {d} layer {d} row {d} of {d} column {d}: the fused launch differs from wo_a then wo_b", .{ e.comm.rank, li, i / (e.c.hidden * 4), rd.r, i % (e.c.hidden * 4) / 4 });
        e.comm.abort(.device_fault);
        return error.DenseFuseMismatch;
    }
    if (!fuse_checked) std.log.info("dsv41: TF_DS_DENSE_FUSE=check: rank {d}: {d} layers of a {d}-row round equal", .{ e.comm.rank, layers, rd.r });
    fuse_checked = true;
}

/// Index layer li's ids of every row into rd.cidx (int64 [R, k]), a split round's gathered from both ranks; returns k.
fn indexIds(e: *const Engine, rd: *Round, cs: *const Caches, li: usize, src: usize, nb: usize) !usize {
    const R = rd.r;
    const vis: Glue = if (e.w.layers[li].ratio == 1) .vis1 else .vis2;
    const cbase: Glue = if (e.w.layers[li].ratio == 1) .cbase1 else .cbase2;
    const own = rd.own orelse return indexSelectOwn(e, rd, cs, li, src, nb, rd.g(vis), rd.g(cbase), 0, R, rd.cidx);
    const by_keys = splitsKeys(e, rd, li);
    const check = e.round_index == .check or (by_keys and e.split_keys == .check);
    if (check) {
        // under TF_DS_INDEX_DEC=check the reference is Triton's: its rows are more than the rank's own, which that check covers
        var ax: tri_aux.Aux = undefined;
        const ref = if (e.index_dec == .check) tritonIndex(e, &ax) else e.*;
        if (by_keys) try rowsRef(e, rd, cs, li, src, nb) else _ = try indexSelect(&ref, rd, cs, li, src, nb, rd.g(vis), rd.g(cbase), 0, R, rd.cidxRef(e, li, 0));
    }
    const row = @min(e.c.index_topk, nb) * 8;
    const mine = rd.cidx + own.first * row;
    const kk = if (by_keys) try indexByKeys(e, rd, cs, li, src, nb) else try indexSelectOwn(e, rd, cs, li, src, nb, rd.ownG(vis), rd.ownG(cbase), own.first, own.end - own.first, mine);
    if (!by_keys) try e.comm.allGather(.at(.round_index, li), mine, rd.cidx, own.wire_rows * kk, .i64, e.s);
    if (check) try e.ops.copyRows(e.s, rd.cidx, row, rd.cidxRef(e, li, 1), row, row, R);
    return kk;
}

/// The reference of a layer split by keys: what the row split gives. Both ranks' rows here, each part in a call of its own
/// row count, which picks its kernels (aux.index_dec or Triton) as that rank's call would.
fn rowsRef(e: *const Engine, rd: *Round, cs: *const Caches, li: usize, src: usize, nb: usize) !void {
    const row = e.c.index_topk * 8;
    for (0..2) |rank| {
        const p = try index_rows.Plan.init(rd.r, evenRows(e.round_rows), rank);
        const n = p.end - p.first;
        var at = [2]u64{ rd.g(.cbase2), rd.g(.vis2) };
        // rank 1's from an aligned copy, as its own_glue
        if (p.first > 0) for (&at, 0..) |*x, i| {
            try e.ops.copyRows(e.s, x.* + p.first * 8, n * 8, rd.refGlue(e, i), n * 8, n * 8, 1);
            x.* = rd.refGlue(e, i);
        };
        _ = try indexSelect(e, rd, cs, li, src, nb, at[1], at[0], p.first, n, rd.cidxRef(e, li, 0) + p.first * row);
    }
}

/// indexIds of a layer split by keys: this rank's part of every row scored (as many keys a row whatever the rows' depths:
/// the launches depend on the rows and bucket alone), its best keys exchanged, both ranks' merged into rd.cidx.
fn indexByKeys(e: *const Engine, rd: *Round, cs: *const Caches, li: usize, src: usize, nb: usize) !usize {
    const c = e.c;
    const R = rd.r;
    const n = index_keys.width(nb);
    const kk = c.index_topk;
    const k: tri_index.IndexK = .{ .fp4 = .{ .codes = cs.idx_codes[src], .scales = cs.idx_scales[src] } };
    const top: tri_index.TopK = .{ .top = rd.ktop, .ctx = @ptrCast(@constCast(e)), .run = prompt.torchTopk, .tiles = e.tile_select != .off };
    const bytes = R * kk * 8;
    const mine = rd.kbest + e.comm.rank * bytes;
    try tri_index.indexKeys(e.t, rd.iq4, k, rd.iw, rd.keyG(.vis), n, rd.keyG(.base), null, c.candidate_block, rd.tmax, kk, rd.keys, R, c.index_heads, c.index_head_dim);
    try tri_index.topkKeysPruned(e.t, rd.keys, n, rd.tmax, kk, mine, rd.pbufs, top, R, n);
    try e.comm.allGather(.at(.round_index_keys, li), mine, rd.kbest, R * kk, .i64, e.s);
    try tri_index.topkMerge(e.t, rd.kbest, rd.kbest + bytes, rd.keyG(.cut), rd.g(.vis2), kk, rd.cidx, R);
    return kk;
}

/// Bytes a row of the candidate source's pool: its block ids, or the block mask of a bucket the pool covers.
fn decPool(c: *const @import("config.zig").Config) usize {
    return c.candidate_blocks * 4;
}

/// Whether aux.index_dec scores index layer li's `rows` rows over nb keys: the layers after the candidate source read its
/// pool, which Triton keeps.
fn decLayer(e: *const Engine, li: usize, rows: usize, nb: usize) bool {
    return li <= e.c.candidate_source and tri_index.decTakes(e.t, rows, nb);
}

/// e with the index scoring left to Triton (`aux`: its kernels, the caller's to hold).
fn tritonIndex(e: *const Engine, aux: *tri_aux.Aux) Engine {
    var et = e.*;
    if (e.t.aux) |x| {
        aux.* = x.*;
        aux.index_dec = null;
        et.t.aux = aux;
    }
    return et;
}

/// indexSelect; under TF_DS_INDEX_DEC=check a layer aux.index_dec takes runs on Triton first, both runs' ids (and the
/// candidate source's pools) kept for checkIndexDec.
fn indexSelectOwn(e: *const Engine, rd: *Round, cs: *const Caches, li: usize, src: usize, nb: usize, vis: u64, cbase: u64, first: usize, rows: usize, out: u64) !usize {
    if (e.index_dec != .check or !decLayer(e, li, rows, nb)) return indexSelect(e, rd, cs, li, src, nb, vis, cbase, first, rows, out);
    var aux: tri_aux.Aux = undefined;
    const et = tritonIndex(e, &aux);
    var kk: usize = 0;
    for ([_]*const Engine{ &et, e }, 0..) |x, which| {
        kk = try indexSelect(x, rd, cs, li, src, nb, vis, cbase, first, rows, out);
        try e.ops.copyRows(e.s, out, kk * 8, rd.decRef(e, li, which), kk * 8, kk * 8, rows);
        if (li != e.c.candidate_source) continue;
        const pool = if (rd.has_cblk) decPool(e.c) else nb / e.c.candidate_block;
        const at = if (rd.has_cblk) rd.cblk else rd.cand;
        try e.ops.copyRows(e.s, at + first * pool, pool, rd.decPoolRef(e, which), pool, pool, rows);
    }
    return kk;
}

/// topkSelectPruned of rd.keys; under TF_DS_INDEX_TILE_SELECT=check a layer it changes selects with _topk_sel first, then
/// over poisoned tiles and ids with the top-k, both runs' kept for checkTileSelect.
fn selectPruned(e: *const Engine, rd: *const Round, li: usize, nb: usize, kk: usize, vis: u64, out: u64, top: tri_index.TopK, rows: usize) !void {
    if (e.tile_select != .check or !tri_index.tileTakes(nb, kk)) return tri_index.topkSelectPruned(e.t, rd.keys, nb, rd.tmax, kk, vis, out, rd.pbufs, top, rows, nb);
    const row = kk * 8;
    for ([_]bool{ false, true }, 0..) |tiles, form| {
        var x = top;
        x.tiles = tiles;
        for ([_]u64{ rd.pbufs.tpos, out }) |at| try prompt.fill(e, at, 0x55, rows * row);
        try tri_index.topkSelectPruned(e.t, rd.keys, nb, rd.tmax, kk, vis, out, rd.pbufs, x, rows, nb);
        for ([_]u64{ rd.pbufs.tpos, out }, 0..) |at, what| try e.ops.copyRows(e.s, at, row, rd.tileRef(e, li, form, what), row, row, rows);
    }
}

/// Index layer li's selection for `rows` rows from row `first` on (vis and cbase start there) into out; returns k.
fn indexSelect(e: *const Engine, rd: *Round, cs: *const Caches, li: usize, src: usize, nb: usize, vis: u64, cbase: u64, first: usize, rows: usize, out: u64) !usize {
    const c = e.c;
    const t = e.t;
    const ih = c.index_heads;
    const id = c.index_head_dim;
    const k: tri_index.IndexK = .{ .fp4 = .{ .codes = cs.idx_codes[src], .scales = cs.idx_scales[src] } };
    const iq4 = rd.iq4 + first * ih * id * 2;
    const iw = rd.iw + first * ih * 2;
    const cblk = rd.cblk + first * c.candidate_blocks * 4;
    const cand_mask = rd.cand + first * (nb / c.candidate_block);
    const kk = @min(c.index_topk, nb);
    const pow2 = kk & (kk - 1) == 0;
    const after_src = c.candidate_source < li;
    const top: tri_index.TopK = .{ .top = rd.ktop, .ctx = @ptrCast(@constCast(e)), .run = prompt.torchTopk, .tiles = e.tile_select != .off };
    if (pow2 and after_src and rd.has_cblk) {
        // past the pool's width: the pool's blocks scored alone (the same keys there; the -inf keys elsewhere
        // left out: the same top-k), then the selection
        const nblk = c.candidate_blocks;
        try tri_index.indexKeysCand(t, iq4, k, iw, vis, nb, cblk, nblk, nblk, c.candidate_block, cbase, rd.keys, rows, ih, id);
        try tri_index.topkSelect(t, rd.keys, nblk * c.candidate_block, kk, vis, out, top, rows, nblk * c.candidate_block);
    } else if (pow2 and li != c.candidate_source) {
        // scores -> (the pool's mask) -> top-k keys in one launch, then the selection
        if (after_src and nb > c.candidate_blocks * c.candidate_block) return error.NoCandidatePool;
        const cand: ?tri_index.Cand = if (after_src) (if (rd.has_cand) .{ .mask = cand_mask, .stride = nb / c.candidate_block } else return error.NoCandidatePool) else null;
        if (nb > tri_index.topk_fused_max) {
            // long buckets: each 64-key tile's maximum too; topk_select_pruned (the k best tiles, or torch's
            // top-k of every key when there are no more tiles than k)
            try tri_index.indexKeys(t, iq4, k, iw, vis, nb, cbase, cand, c.candidate_block, rd.tmax, kk, rd.keys, rows, ih, id);
            try selectPruned(e, rd, li, nb, kk, vis, out, top, rows);
        } else {
            try tri_index.indexKeys(t, iq4, k, iw, vis, nb, cbase, cand, c.candidate_block, null, kk, rd.keys, rows, ih, id);
            try tri_index.topkSelect(t, rd.keys, nb, kk, vis, out, top, rows, nb);
        }
    } else if (pow2 and li == c.candidate_source) {
        // the candidate source: the scores, the pool from them, then their keys' top-k
        try tri_index.indexScore(t, iq4, k, iw, vis, nb, rd.score, cbase, false, null, false, rows, ih, id);
        const cb = c.candidate_block;
        if (nb > c.candidate_blocks * cb) {
            // _candidate_blocks: the block maxima (the newest pinned), their candidate_blocks best (ties to the
            // lower block, ascending), those with a finite maximum as block ids, the rest -1
            const nbk = (nb + cb - 1) / cb;
            try e.ops.blockMax(e.s, rd.score, nb, nb, cb, vis, rd.bmax, nbk, rows);
            try e.ops.topkIndices(e.s, rd.bmax, nbk, rows, nbk, c.candidate_blocks, rd.pbufs.every, rd.pidx);
            try e.ops.poolPick(e.s, rd.bmax, nbk, nbk, rd.pidx, c.candidate_blocks, 0, 0, cblk, rows);
            rd.has_cblk = true;
        } else {
            if (nb % cb != 0) return notPorted(@src()); // _candidates' padded path (buckets are whole blocks)
            try e.ops.candFast(e.s, rd.score, nb, nb / cb, cb, vis, cand_mask, nb / cb, rows);
            rd.has_cand = true;
        }
        if (nb > tri_index.topk_fused_max) {
            try tri_index.scoreKeys(t, rd.score, rd.tmax, rd.keys, rows, nb);
            try selectPruned(e, rd, li, nb, kk, vis, out, top, rows);
        } else {
            try tri_index.scoreKeys(t, rd.score, null, rd.keys, rows, nb);
            try tri_index.topkSelect(t, rd.keys, nb, kk, vis, out, top, rows, nb);
        }
    } else return notPorted(@src()); // the scores' topk_indices path (a top-k of no power of two)
    return kk;
}

/// TF_DS_ROUND_INDEX_ROWS=check (every index layer) or TF_DS_INDEX_SPLIT_KEYS=check (the layers split by keys), after a
/// synchronized round: the split's ids against this rank's own selection of every row (split by keys: rowsRef's).
pub fn checkIndexRows(e: *const Engine, rd: *const Round) !void {
    if (rd.own == null) return;
    const kk = e.c.index_topk;
    const a = std.heap.page_allocator;
    const want = try a.alloc(i64, rd.r * kk);
    defer a.free(want);
    const got = try a.alloc(i64, rd.r * kk);
    defer a.free(got);
    var layers: usize = 0;
    for (e.w.layers, 0..) |lay, li| {
        const by_keys = splitsKeys(e, rd, li);
        if (lay.idx_wq_b == null or !(e.round_index == .check or (by_keys and e.split_keys == .check))) continue;
        layers += @intFromBool(by_keys);
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(want), rd.cidxRef(e, li, 0));
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(got), rd.cidxRef(e, li, 1));
        const i = std.mem.indexOfDiff(i64, want, got) orelse continue;
        std.log.err("dsv41: {s}=check: rank {d} layer {d} row {d} of {d} slot {d}: the split gives {d}, the reference {d}", .{ if (by_keys) "TF_DS_INDEX_SPLIT_KEYS" else "TF_DS_ROUND_INDEX_ROWS", e.comm.rank, li, i / kk, rd.r, i % kk, got[i], want[i] });
        e.comm.abort(.device_fault);
        return error.IndexRowsMismatch;
    }
    if (!keys_checked and layers > 0) {
        std.log.info("dsv41: TF_DS_INDEX_SPLIT_KEYS: rank {d}: {d} layers of a {d}-row round equal the row split's", .{ e.comm.rank, layers, rd.r });
        keys_checked = true;
    }
}

var keys_checked: bool = false; // the first round compared has been logged

/// TF_DS_INDEX_DEC=check, after a synchronized round: aux.index_dec's ids and candidate pools against Triton's.
pub fn checkIndexDec(e: *const Engine, rd: *const Round) !void {
    const rows = if (rd.own) |o| o.end - o.first else rd.r;
    const a = std.heap.page_allocator;
    if (tri_index.decFellBack()) {
        // both runs were Triton's: nothing was compared
        std.log.err("dsv41: TF_DS_INDEX_DEC=check: rank {d}: a launch found no exact Triton variant (the warning above) and stayed on Triton", .{e.comm.rank});
        e.comm.abort(.device_fault);
        return error.IndexDecMismatch;
    }
    for (e.w.layers, 0..) |lay, li| {
        if (lay.idx_wq_b == null) continue;
        const nb = rd.bucket / lay.ratio;
        if (!decLayer(e, li, rows, nb)) continue;
        if (!try sameRows(e, a, li, "TF_DS_INDEX_DEC=check", "id", rd.decRef(e, li, 0), rd.decRef(e, li, 1), rows, e.c.index_topk * 8, 8)) return error.IndexDecMismatch;
        if (li != e.c.candidate_source) continue;
        const ids = nb > e.c.candidate_blocks * e.c.candidate_block;
        if (!try sameRows(e, a, li, "TF_DS_INDEX_DEC=check", "pool", rd.decPoolRef(e, 0), rd.decPoolRef(e, 1), rows, if (ids) decPool(e.c) else nb / e.c.candidate_block, if (ids) 4 else 1)) return error.IndexDecMismatch;
    }
}

var tile_checked: bool = false; // the first round compared has been logged

/// TF_DS_INDEX_TILE_SELECT=check, after a synchronized round: the top-k's tiles and final ids against _topk_sel's.
pub fn checkTileSelect(e: *const Engine, rd: *const Round) !void {
    const rows = if (rd.own) |o| o.end - o.first else rd.r;
    var layers: usize = 0;
    for (e.w.layers, 0..) |lay, li| {
        // (the layers after the candidate source score its pool: no tiles)
        if (lay.idx_wq_b == null or li > e.c.candidate_source or !tri_index.tileTakes(rd.bucket / lay.ratio, e.c.index_topk)) continue;
        layers += 1;
        for ([_][]const u8{ "tile", "id" }, 0..) |what, j| {
            if (!try sameRows(e, std.heap.page_allocator, li, "TF_DS_INDEX_TILE_SELECT=check", what, rd.tileRef(e, li, 0, j), rd.tileRef(e, li, 1, j), rows, e.c.index_topk * 8, 8)) return error.TileSelectMismatch;
        }
    }
    if (!tile_checked and layers > 0) {
        std.log.info("dsv41: TF_DS_INDEX_TILE_SELECT=check: rank {d}: {d} layers of its {d} rows equal", .{ e.comm.rank, layers, rows });
        tile_checked = true;
    }
}

/// Whether a check's two kept blocks are equal; a difference is logged and aborts the collectives.
fn sameRows(e: *const Engine, a: std.mem.Allocator, li: usize, check: []const u8, what: []const u8, want_at: u64, got_at: u64, rows: usize, row: usize, item: usize) !bool {
    const want = try a.alloc(u8, rows * row);
    defer a.free(want);
    const got = try a.alloc(u8, rows * row);
    defer a.free(got);
    try gpu.copyD2H(e.d, want, want_at);
    try gpu.copyD2H(e.d, got, got_at);
    const i = std.mem.indexOfDiff(u8, want, got) orelse return true;
    std.log.err("dsv41: {s}: rank {d} layer {d} row {d} of its {d}: {s} {d} differs between the new kernels and Triton's", .{ check, e.comm.rank, li, i / row, rows, what, i % row / item });
    e.comm.abort(.device_fault);
    return false;
}

/// A compressed layer's kv source (compressor latent, indexer keys) rotated and stored to the FP4 caches, on e's stream
fn compressKv(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, gz: u64, lay: weights.Layer, li: usize, rope: prompt.Rope) !void {
    const c = e.c;
    const t = e.t;
    const R = rd.r;
    const hd = c.head_dim;
    const rd_dim = c.rope_dim;
    const ratio: usize = lay.ratio;
    if (ratio == 1) {
        try tri_basic.rmsnorm(t, rd.ckv, hd, lay.comp_norm, rd.lat, hd, c.eps, R, hd);
    } else if (ratio == 2) {
        // rk[rslot] = kv, rs[rslot] = score; the group's two rows back (rk[gi], rs[gi]); the pair's softmax-
        // weighted sum to bf16 (torch's ops: exact.compress2's bytes), then the RMSNorm (Triton's)
        try e.ops.scatterRows(e.s, rd.ckv, hd * 4, rd.g(.rslot), cs.raw_kv[li], hd * 4, hd * 4, R);
        try e.ops.scatterRows(e.s, rd.cgate, hd * 4, rd.g(.rslot), cs.raw_score[li], hd * 4, hd * 4, R);
        try gpu.fill8Async(e.d, e.s.handle, ch.invalid, 0, 4);
        try e.ops.gatherRows(e.s, cs.raw_kv[li], cs.slots * raw_rows, rd.g(.gi), rd.kvg, hd * 4, 2 * R, ch.invalid);
        try e.ops.gatherRows(e.s, cs.raw_score[li], cs.slots * raw_rows, rd.g(.gi), rd.sg, hd * 4, 2 * R, ch.invalid);
        try e.exact.compress2(e.s, rd.kvg, rd.sg, rd.lat2, R, hd);
        try tri_basic.rmsnorm(t, rd.lat2, hd, lay.comp_norm, rd.lat, hd, c.eps, R, hd);
    } else return notPorted(@src());
    const ctarget = rd.g(if (ratio == 1) .ctarget1 else .ctarget2);
    const gpos = rd.g(if (ratio == 1) .gpos1 else .gpos2);
    if (lay.idx_wk) |iwk| {
        const id = c.index_head_dim;
        try prompt.groupedZ(e, ch, gz, R, &.{iwk}, &.{rd.lat}, &.{hd}, &.{rd.ikp}, &.{id}, &.{.bf16});
        try tri_basic.rmsnorm(t, rd.ikp, id, lay.idx_k_norm, rd.ik, id, c.eps, R, id);
        try tri_norm.ropeHeads(t, rd.ik, rope.cos, rope.sin, gpos, rd_dim, false, R, 1, id);
        try tri_attn.fp4Store(t, rd.ik, id, cs.idx_codes[li], cs.idx_scales[li], ctarget, R, id, 32, false);
    }
    // the latent rotated in place (it is not read again), then stored
    try tri_norm.ropeHeads(t, rd.lat, rope.cos, rope.sin, gpos, rd_dim, false, R, 1, hd);
    try tri_attn.fp4Store(t, rd.lat, hd, cs.comp_codes[li], cs.comp_scales[li], ctarget, R, hd, 16, true);
}

/// Model.moe of a decode window (shared_side off: SHARED_OVERLAP unset in the served lane): the gate's chunk sums
/// (rowmm_gate), the routing with the shared expert in every row's last slot, the routed experts' decode path.
fn moe(e: *const Engine, rd: *Round, ch: *const Chunk, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const R = rd.r;
    const sl = e.slots();
    const kc = try tri_norm.rowmmGate(e.t, rd.x, c.hidden, lay.gate_w, rd.gl, R, c.hidden, c.experts);
    // the shared expert's id, in every row's last slot: the table's last entry, or past it when it runs alone
    try tri_norm.route(e.t, rd.gl, kc, lay.gate_b, c.top_k, c.routed_scaling, lay.experts.count - @intFromBool(lay.shared == null), rd.pick, rd.mw, R, c.experts, sl);
    try rd.mark(e, .m_rt);
    if (lay.shared) |sh| {
        // the routed slots through the table, then the shared expert alone added after them (its weight-1 slot last)
        if (two2d(e) != null) return error.NotPortedYet;
        try prompt.compactSlots(e, rd.pick, rd.mw, rd.pick_r, rd.mw_r, sl, R);
        var xsd = ch.xsd;
        xsd.slots = sl - 1;
        xsd.split_rows = e.experts_split.layers;
        try exl3_experts.decode(e.ex, e.s, lay.experts, xsd, rd.x, c.hidden, rd.pick_r, rd.mw_r, rd.moeOut(e), R, c.swiglu_limit);
        try prompt.sharedExpert(e, ch, sh, rd.x, R, .{ .g = rd.sh_g, .u = rd.sh_u, .h = rd.sh_h, .y = rd.sh_y }, rd.moeOut(e), true);
    } else if (two2d(e)) |tw| {
        // 2D (round2d.experts, the profile's marks between): gate / up, the intermediate's exchange, down
        try exl3_experts2d.decodeGateUp(e.ex, e.s, lay.experts, ch.xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, R, c.swiglu_limit);
        try rd.mark(e, .m_gu);
        try tw.catRank(e, ch.xsd.xd, tw.xd_full, R * ch.xsd.slots, tw.gu, 2);
        try rd.mark(e, .m_x);
        try exl3_experts2d.decodeDown(e.ex, e.s, lay.experts, ch.xsd, tw.xd_full, rd.pick, rd.mw, rd.pm, R);
    } else {
        var xsd = ch.xsd;
        xsd.split_rows = e.experts_split.layers;
        try exl3_experts.decode(e.ex, e.s, lay.experts, xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.moeOut(e), R, c.swiglu_limit);
    }
    // the prefetch behind the experts: the next layer's attention mix and input linears (an Engram layer: the first
    // 4 MiB of its wkv), after the last layer the head
    if (li + 1 < e.w.layers.len) {
        const nx = e.w.layers[li + 1];
        if (nx.engram_wkv) |ew| {
            try rd.prefetch(e, &.{if (engramRowsOn(e, R)) prompt.halfWords(ew, e.comm.rank) else linearBytes(ew)}, prefetch_budget / 4, true);
        } else {
            const fw, const left = warmMix(nx.hc_attn[0], c, prefetch_budget, li + 1 < rd.late_to);
            try rd.prefetch(e, &.{ fw, linearBytes(nx.wq_a), linearBytes(nx.wkv), if (nx.comp_wkv) |x| linearBytes(x) else .{ 0, 0 }, if (nx.comp_wgate) |x| linearBytes(x) else .{ 0, 0 }, linearBytes(nx.wq_b) }, left, true);
        }
    } else try rd.prefetch(e, &.{linearBytes(e.w.head)}, prefetch_budget, true);
}

/// An EXL3 linear's words: their first byte and length (k * n values of k2 / 2 bits); a dense one's bf16 weight.
pub fn linearBytes(l: weights.Linear) [2]u64 {
    if (l.dense != 0) return .{ l.dense, @as(u64, l.k) * l.n * 2 };
    return .{ l.words, @as(u64, l.k) * l.n * l.k2 / 16 };
}

/// A paced prefetch launch's most bytes (the served launch trace: 16 MiB; 8 MiB behind wo_b, 4 MiB before an Engram
/// layer).
pub const prefetch_budget: u64 = 16 << 20;

/// An mHC mix's weights hc_*_fn: fp32 [24, hc * d].
pub fn hcFnBytes(c: anytype) u64 {
    return 24 * @as(u64, c.hc) * c.hidden * 4;
}

/// A round's GPU time by phase (tf-dsv41-lanes --profile 2): a timing event on the main stream at each phase's end,
/// the elapsed times read after the round. Eager rounds only (in a graph the events would be captured).
pub const PhaseTimer = struct {
    pub const Phase = enum(u8) { start, embed, engram, mix_attn, attn, gather_a, mix_ffn, moe, gather_m, post, head, a_in, a_q, a_idx, a_core, a_woa, a_x, m_rt, m_gu, m_x };
    pub const phases = @typeInfo(Phase).@"enum".field_names;
    const max_marks = 1024;
    events: []gpu.Event,
    phase: [max_marks]Phase = undefined,
    n: usize = 0,
    ms: [phases.len]f64 = @splat(0),
    rounds: u64 = 0,
    gpa: std.mem.Allocator,

    pub fn init(gpa: std.mem.Allocator, d: *const gpu.Driver) !PhaseTimer {
        const ev = try gpa.alloc(gpu.Event, max_marks);
        var made: usize = 0;
        errdefer {
            for (ev[0..made]) |*x| x.deinit();
            gpa.free(ev);
        }
        for (ev) |*x| {
            x.* = try gpu.Event.init(d, true);
            made += 1;
        }
        return .{ .events = ev, .gpa = gpa };
    }

    pub fn deinit(t: *PhaseTimer) void {
        for (t.events) |*x| x.deinit();
        t.gpa.free(t.events);
    }

    pub fn mark(t: *PhaseTimer, s: gpu.Stream, p: Phase) !void {
        if (t.n == max_marks) return;
        try t.events[t.n].record(s);
        t.phase[t.n] = p;
        t.n += 1;
    }

    /// The round's marks read: each phase's time is from the mark before it to its own.
    pub fn finish(t: *PhaseTimer) !void {
        if (t.n == 0) return;
        try t.events[t.n - 1].synchronize();
        for (1..t.n) |i| t.ms[@backingInt(t.phase[i])] += try gpu.Event.elapsedMs(t.events[i - 1], t.events[i]);
        t.n = 0;
        t.rounds += 1;
    }
};

/// What a stretch of a round leaves the next on the host: the stream buffers' roles, the taps written, the latest kv
/// source and selection, the indexer's pool flags and k. Every round starts from the same roles (the buffers' contents
/// never carry over), so a stretch's launches and what it leaves depend on its rows and bucket alone.
const Carry = struct {
    h: u64,
    spare: u64,
    pre: u64,
    pre_f: u64,
    ntap: usize = 0,
    sh: prompt.Shared = .{},
    kk: usize = 0,
    has_cand: bool = false,
    has_cblk: bool = false,
};

/// Whether gatherF32 may take a configured RDMA ring (CUDA); a gather site's prefetch then forks at once.
fn gatherUsesRing(e: *const Engine) bool {
    return gpu.features.verbs_rdma and e.ring != null;
}

/// The rounds' stretches as CUDA graphs (the served graph.py: one capture a rows and context bucket, the round cut
/// before each Engram layer, whose rows the host reads between the stretches): a stretch is captured the first time
/// its (rows, bucket, stretch) comes up and replayed after, with what it leaves. The same launches with the same
/// arguments as the eager round, so the same bytes.
pub const Graphs = struct {
    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(Key, Entry) = .empty,
    /// Since open: stretches captured, stretches run from a capture, stretches run eagerly in a forced-eager round.
    captured: u64 = 0,
    replayed: u64 = 0,
    eager: u64 = 0,
    rounds: u64 = 0,
    /// TF_DS_GRAPHS_EAGER=N (every rank alike): every Nth round runs its stretches eagerly instead of from their graphs
    /// (0: never), the check that the eager path leaves the state the graphs do.
    eager_every: u64 = 0,
    split: u64 = 0, // rounds whose index selection the ranks split (TF_DS_ROUND_INDEX_ROWS), since open
    split_keys: u64 = 0, // those of them whose layers before the candidate source split by keys (TF_DS_INDEX_SPLIT_KEYS), since open
    engram_rows: u64 = 0, // rounds that exchanged their Engram rows (TF_DS_ROUND_ENGRAM_ROWS), since open

    pub const Key = struct { rows: u32, bucket: u64, stretch: u32, head: u8 = 0, want: u8 = 0 };
    const Entry = struct { exec: gpu.graph.Exec, start: Carry, end: Carry };

    pub fn init(gpa: std.mem.Allocator) Graphs {
        return .{ .gpa = gpa };
    }

    pub fn deinit(g: *Graphs) void {
        var it = g.map.valueIterator();
        while (it.next()) |en| en.exec.deinit();
        g.map.deinit(g.gpa);
        g.* = undefined;
    }

    /// The captured stretches.
    pub fn count(g: *const Graphs) usize {
        return g.map.count();
    }

    fn run(g: *Graphs, key: Key, e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, cy: *Carry, li: usize, end: usize) !void {
        if (g.map.getPtr(key)) |en| {
            if (!std.meta.eql(en.start, cy.*)) return error.GraphStateMismatch;
            try en.exec.launchOn(e.s);
            g.replayed += 1;
            cy.* = en.end;
            rd.kk = cy.kk;
            rd.has_cand = cy.has_cand;
            rd.has_cblk = cy.has_cblk;
            return;
        }
        const start = cy.*;
        try gpu.graph.beginCapture(e.s, .thread_local);
        stretch(e, rd, ch, cs, rings, cy, li, end, null) catch |err| {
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
        try g.map.put(g.gpa, key, .{ .exec = exec, .start = start, .end = cy.* });
        g.captured += 1;
        try exec.launchOn(e.s);
    }
};

/// A round of these rows through every layer and the head: rd.logits [R, vocab] and rd.taps. The caches (ring, the
/// compressed rows, the positional store) are the prompt's, extended by the rows; eh: the Engram host (the rows' n-grams
/// hashed from `seq`, the whole sequence's ids through the rows'). With `graphs` each stretch runs as its graph and a
/// probe sees only the round's end (its logits and taps).
pub fn forward(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, eh: ?*prompt.EngramHost, seq: []const i32, rows: Rows, context_cap: usize, probe: ?Probe, graphs: ?*Graphs) !void {
    const w = e.w;
    const R = rows.ids.len;
    if (R == 0 or R > e.round_rows or rows.pos.len != R) return error.BadRound;
    rd.r = R;
    rd.want = @intCast(@min(rows.want, std.math.maxInt(u8)));
    // kernels.round_rows(): up to the round's bound its rows take the row-invariant decode kernels
    const bound = tri.decode_rows;
    tri.decode_rows = e.round_rows;
    defer tri.decode_rows = bound;
    var deepest: usize = 0;
    for (rows.pos) |p| deepest = @max(deepest, @as(usize, @intCast(p)) + 1);
    rd.bucket = bucketFor(deepest, context_cap);
    rd.has_cand = false;
    rd.has_cblk = false;
    rd.kk = 0;
    rd.own = try indexSplit(e, R, rd.bucket);
    rd.by_keys = keysOn(e, rd.own, R, rd.bucket);
    // a failed round's deferred ranges dropped (host metadata, never launched)
    rd.pf_pending = null;
    try setGlue(e, rd, rows);
    var cy: Carry = .{ .h = rd.h, .spare = rd.h_alt, .pre = rd.pre, .pre_f = rd.pre_f };
    // the round's Engram reads, every layer's at once (AIO): hashed and submitted once the first stretch is issued
    // (its GPU time covers the reads), landed on the host before each Engram layer's stretch
    var ah: Ahead = .{};
    var ahead = e.c.engram_layers.slice().len == 0;
    // the stretches: cut before each Engram layer (TF_DS_ENGRAM_SPLIT on), its rows read on the host before it
    var li: usize = 0;
    var sn: u32 = 0;
    try rd.clock(e, Round.clock_start);
    rd.launch_mark = gpu.launch.count;
    // a forced-eager round (TF_DS_GRAPHS_EAGER): its stretches run as they would without graphs
    const eager = if (graphs) |g| g.eager_every > 0 and g.rounds % g.eager_every == g.eager_every - 1 else false;
    if (graphs) |g| g.rounds += 1;
    if (graphs) |g| g.split += @intFromBool(rd.own != null);
    if (graphs) |g| g.split_keys += @intFromBool(rd.by_keys);
    if (graphs) |g| g.engram_rows += @intFromBool(engramRowsOn(e, R));
    while (li < w.layers.len) : (sn += 1) {
        var end = li + 1;
        while (end < w.layers.len and w.layers[end].engram_wkv == null) end += 1;
        if (w.layers[li].engram_wkv != null) {
            if (!ahead) try engramAhead(e, eh orelse return error.NoEngramTables, seq, rows, &ah);
            ahead = true;
            try engramLand(e, rd, eh orelse return error.NoEngramTables, &ah, li);
        }
        try rd.clock(e, Round.clock_wait);
        if (graphs != null and !eager) {
            // the two head gathers are different bytes: different graphs (the key), never one replayed for the other
            const head: u8 = if (probe != null or two2d(e) != null) 0 else @intFromEnum(rd.head);
            // a candidate round's kernel launch carries `want`, so its captures are keyed by it too
            const want: u8 = if (head == @intFromEnum(HeadMode.candidates) or head == @intFromEnum(HeadMode.check_candidates)) rd.want else 0;
            try graphs.?.run(.{ .rows = @intCast(R), .bucket = rd.bucket, .stretch = sn, .head = head, .want = want }, e, rd, ch, cs, rings, &cy, li, end);
        } else {
            try stretch(e, rd, ch, cs, rings, &cy, li, end, probe);
            if (graphs) |g| g.eager += 1;
        }
        try rd.clock(e, Round.clock_tail);
        if (!ahead) try engramAhead(e, eh orelse return error.NoEngramTables, seq, rows, &ah);
        ahead = true;
        li = end;
    }
    if (graphs != null) {
        try Probe.check(probe, .logits, w.layers.len, rd.logits);
        if (cy.ntap > 0) try Probe.check(probe, .taps, w.layers.len, rd.taps);
    }
}

/// Layers li .. end of a round (the first stretch starts with the rows' streams, the last ends with the head), from
/// what the stretch before left (cy), which it updates. No host step: the Engram rows are uploaded already (Round.engramIn).
fn stretch(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, cy: *Carry, li: usize, end: usize, probe: ?Probe) !void {
    const c = e.c;
    const w = e.w;
    const t = e.t;
    const R = rd.r;
    const d = c.hidden;
    if (li == 0) {
        try rd.mark(e, .start);
        try tri_basic.embedInit(t, w.embed, rd.ids, cy.h, cy.pre, R, d, c.hc);
        try rd.mark(e, .embed);
    }
    var sh = cy.sh;
    var h = cy.h;
    var spare = cy.spare;
    var pre = cy.pre;
    var pre_f = cy.pre_f;
    var ntap = cy.ntap;
    var pending: ?u64 = null;
    var pending_fold: ?PendingFold = null;
    const can_fold = probe == null and rd.timer == null and two2d(e) == null and e.ring == null and e.comm.canFold();
    const can_fold_hcpre2 = can_fold and !rd.clk_layers and tri_hc.fold_mix;
    rd.owed = null;
    errdefer rd.owed = null; // a stretch that fails leaves none: the drafter's next pass gathers through this round too
    rd.late_to = if (can_fold_hcpre2 and tri_hc.lateAt(R)) end else 0;
    for (li..end) |l| {
        const lay = w.layers[l];
        rd.cur_ratio = lay.ratio;
        if (try Probe.reanchor(probe, l, h, pre)) {
            pending = null;
            pending_fold = null;
        }
        if (lay.engram_wkv) |ew| {
            if (pending_fold) |pf| {
                try rd.joinSide(e);
                if (!try e.comm.gatherEndHcPost(pf.p, pf.own, h, h, rd.post, rd.comb, R, d, e.s)) {
                    try e.comm.gatherEnd(pf.p, e.s);
                    try tri_basic.hcPost(t, pf.recv, h, rd.post, rd.comb, h, e.world, R, d);
                }
                pending_fold = null;
            } else if (pending) |gp| {
                try tri_basic.hcPost(t, gp, h, rd.post, rd.comb, h, e.world, R, d);
                pending = null;
            }
            if (!engramRowsOn(e, R)) {
                try engramWhole(e, rd, ch, l, ew, rd.ekv, can_fold, probe);
            } else {
                try engramByRows(e, rd, ch, l, ew);
                if (e.round_engram == .check) {
                    // the round goes on with ekv; the projections' gather reuses ekg, which nothing reads any more
                    try e.ops.copyRows(e.s, rd.ekv, ew.n * 2, try rd.ekvRef(e, l, 1), ew.n * 2, ew.n * 2, R);
                    try engramWhole(e, rd, ch, l, ew, try rd.ekvRef(e, l, 0), can_fold, null);
                }
            }
            try tri_basic.engramGate(t, h, rd.ekv, lay.engram_qk, spare, c.eps, R, d);
            std.mem.swap(u64, &h, &spare);
            try rd.mark(e, .engram);
        }
        // the attention mixes, the pending post fused in (pre_mix)
        h = try mix(e, rd, h, &spare, &pending, &pending_fold, lay.hc_attn, pre, lay.attn_norm, rd.pre_a, R);
        try rd.mark(e, .mix_attn);
        if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(l)) != null) {
            // one launch a tap, straight into its block of the taps buffer
            try tri_basic.tap(t, h, rd.taps + ntap * d * 2, c.dspark_taps.slice().len * d, R, d);
            ntap += 1;
        }
        try Probe.check(probe, .attn_in, l, rd.x);
        try attention(e, rd, ch, cs, rings, &sh, l);
        try rd.mark(e, .attn);
        try Probe.check(probe, .attn_out, l, rd.attnOut(e));
        // an index layer's selection: int64 [R, kk], -1 past each row's visible entries
        if (lay.ratio != 0 and lay.idx_wq_b != null and rd.kk > 0) try Probe.dump(probe, "Ref.indexer.cidx", l, rd.cidx, &.{ @intCast(R), @intCast(rd.kk) }, "int64");
        if (can_fold_hcpre2) {
            pending_fold = .{ .p = try rd.gatherBeginPf(e, rd.attnOut(e), rd.ga, R * d, .at(.round_attn, l)), .own = rd.attnOut(e), .recv = rd.ga };
            pending = null;
        } else {
            if (two2d(e)) |tw| try tw.quarters(e, rd.pa, rd.ga, R, tw.ow, 4) else try rd.gatherPf(e, rd.attnOut(e), rd.ga, R * d, .at(.round_attn, l));
            try rd.mark(e, .gather_a);
            try Probe.check(probe, .attn_gather, l, rd.ga);
            pending = rd.ga;
        }
        h = try mix(e, rd, h, &spare, &pending, &pending_fold, lay.hc_ffn, rd.pre_a, lay.ffn_norm, pre_f, R);
        try rd.mark(e, .mix_ffn);
        try Probe.check(probe, .moe_in, l, rd.x);
        try moe(e, rd, ch, l);
        try rd.mark(e, .moe);
        try Probe.check(probe, .moe_out, l, rd.moeOut(e));
        try Probe.check(probe, .route_in, l, rd.gl);
        try Probe.check(probe, .route_pick, l, rd.pick);
        try Probe.check(probe, .route_wts, l, rd.mw);
        if (can_fold and !rd.clk_layers and (can_fold_hcpre2 or l + 1 == end or w.layers[l + 1].engram_wkv != null)) {
            pending_fold = .{ .p = try rd.gatherBeginPf(e, rd.moeOut(e), rd.gm, R * d, .at(.round_moe, l)), .own = rd.moeOut(e), .recv = rd.gm };
            pending = null;
        } else {
            if (two2d(e)) |tw| try tw.quarters(e, rd.pm, rd.gm, R, tw.dw, 4) else try rd.gatherPf(e, rd.moeOut(e), rd.gm, R * d, .at(.round_moe, l));
            try rd.mark(e, .gather_m);
            if (rd.clk_layers) try rd.clock(e, @intCast(64 + l));
            try Probe.check(probe, .moe_gather, l, rd.gm);
            pending = rd.gm;
        }
        std.mem.swap(u64, &pre, &pre_f);
    }
    std.debug.assert(rd.owed == null); // (every gather of the stretch settled the mix before it)
    try rd.joinSide(e); // (a stretch ends joined: the post reads the side work's post and comb)
    if (pending_fold) |pf| {
        if (!try e.comm.gatherEndHcPost(pf.p, pf.own, h, h, rd.post, rd.comb, R, d, e.s)) {
            try e.comm.gatherEnd(pf.p, e.s);
            try tri_basic.hcPost(t, pf.recv, h, rd.post, rd.comb, h, e.world, R, d);
        }
        pending_fold = null;
    } else if (pending) |gp| {
        try tri_basic.hcPost(t, gp, h, rd.post, rd.comb, h, e.world, R, d);
    }
    try rd.joinPrefetch(e);
    try rd.mark(e, .post);
    cy.* = .{ .h = h, .spare = spare, .pre = pre, .pre_f = pre_f, .ntap = ntap, .sh = sh, .kk = rd.kk, .has_cand = rd.has_cand, .has_cblk = rd.has_cblk };
    if (end < w.layers.len) return;
    // the head on every row: the logits, the ranks' columns in rank order (g.permute(1, 0, 2))
    try tri_basic.collapseNorm(t, h, pre, w.norm, rd.xc, c.eps, R, d);
    const hn: usize = w.head.n;
    const hl = e.sendOf(rd.hl, rd.hg, R * hn * 4);
    try prompt.grouped(e, ch, R, &.{w.head}, &.{rd.xc}, &.{d}, &.{hl}, &.{hn}, &.{.f32});
    try Probe.check(probe, .head_cols, w.layers.len, hl);
    const hh = if (two2d(e)) |tw| tw.hw[0] + tw.hw[1] else hn; // a rank's vocabulary half (2D: both pairs' quarters)
    // a probe or the 2D split reads (or writes) the full logits: they keep the full gather whatever the round's mode
    const head_mode: HeadMode = if (probe != null or two2d(e) != null) .full else rd.head;
    if (head_mode == .full or head_mode == .check or head_mode == .check_candidates) {
        if (two2d(e)) |tw| {
            try tw.quarters(e, hl, rd.hg, R, tw.hw, 4);
            try Probe.check(probe, .head_gather, w.layers.len, rd.hg);
            for (0..e.world) |k| try e.ops.copyRows(e.s, rd.hg + k * R * hh * 4, hh * 4, rd.logits + k * hh * 4, e.world * hh * 4, hh * 4, R);
        } else if (R > 1 and can_fold) {
            const p = try e.comm.gatherBegin(.at(.round_head, w.layers.len), hl, rd.hg, R * hn, .f32, e.s);
            if (!try e.comm.gatherEndHeadRows(p, hl, rd.logits, R, hh * 4, e.s)) {
                try e.comm.gatherEnd(p, e.s);
                for (0..e.world) |k| try e.ops.copyRows(e.s, rd.hg + k * R * hh * 4, hh * 4, rd.logits + k * hh * 4, e.world * hh * 4, hh * 4, R);
            }
        } else {
            try e.gatherF32(hl, rd.hg, R * hn, .at(.round_head, w.layers.len));
            try Probe.check(probe, .head_gather, w.layers.len, rd.hg);
            for (0..e.world) |k| try e.ops.copyRows(e.s, rd.hg + k * R * hh * 4, hh * 4, rd.logits + k * hh * 4, e.world * hh * 4, hh * 4, R);
        }
    }
    if (head_mode == .argmax or head_mode == .check) {
        // TF_DS_HEAD_ARGMAX: hl as a (value, id) pair a row, gathered (8 B a row), merged into amax as argmaxRows would
        if (e.world != 2) return notPorted(@src());
        const pair = e.sendOf(rd.hp, rd.hpair, R * 8);
        try e.ops.argmaxHalf(e.s, hl, hn, hn, R, pair, e.comm.rank == 0);
        try e.comm.allGather(.at(.round_head_amax, w.layers.len), pair, rd.hpair, R, .u64, e.s);
        try e.ops.headMerge(e.s, rd.hpair, R, e.world, hh, rd.amax);
    }
    if (head_mode == .candidates or head_mode == .check_candidates) {
        // TF_DS_HEAD_ARGMAX sampled rows: the half's top `want` (value, id) pairs, gathered (528 B a row at want 64)
        if (e.world != 2 or rd.want == 0) return notPorted(@src());
        const send = e.sendOf(rd.hc, rd.hcr, R * cand_stride);
        try e.ops.headTopk(e.s, hl, hn, hn, R, e.comm.rank == 0, rd.want, send, cand_stride);
        try e.comm.allGather(.at(.round_head_cand, w.layers.len), send, rd.hcr, R * cand_stride / 8, .u64, e.s);
    }
    try rd.mark(e, .head);
    if (head_mode == .full or head_mode == .check or head_mode == .check_candidates) try Probe.check(probe, .logits, w.layers.len, rd.logits);
    if (ntap > 0) try Probe.check(probe, .taps, w.layers.len, rd.taps);
}

/// Engram layer l's sum of the ranks' projections into out (bf16 [R, N]): this rank's rows through its whole projection,
/// the fp32 projections gathered (N fp32 a row), added in rank order and rounded.
fn engramWhole(e: *const Engine, rd: *Round, ch: *const Chunk, l: usize, ew: weights.Linear, out: u64, can_fold: bool, probe: ?Probe) !void {
    const R = rd.r;
    const ek = e.sendOf(rd.ek, rd.ekg, R * ew.n * 4);
    try prompt.grouped(e, ch, R, &.{ew}, &.{rd.e_in}, &.{ew.k}, &.{ek}, &.{ew.n}, &.{.f32});
    try Probe.check(probe, .engram_proj, l, ek);
    const en = if (two2d(e)) |tw| tw.engramWidth() else ew.n;
    if (two2d(e)) |tw| {
        try tw.quarters(e, ek, rd.ekg, R, tw.ew, 4);
        try Probe.check(probe, .engram_gather, l, rd.ekg);
        if (e.world != 2) return notPorted(@src());
        try e.ops.add2Bf16(e.s, rd.ekg, rd.ekg + R * en * 4, out, R * en);
    } else if (can_fold) {
        const p = try e.comm.gatherBegin(.at(.round_engram, l), ek, rd.ekg, R * ew.n, .f32, e.s);
        if (!try e.comm.gatherEndAdd2Bf16(p, ek, out, R * en, e.s)) {
            try e.comm.gatherEnd(p, e.s);
            try e.ops.add2Bf16(e.s, rd.ekg, rd.ekg + R * en * 4, out, R * en);
        }
    } else {
        try e.gatherF32(ek, rd.ekg, R * ew.n, .at(.round_engram, l));
        try Probe.check(probe, .engram_gather, l, rd.ekg);
        if (e.world != 2) return notPorted(@src());
        try e.ops.add2Bf16(e.s, rd.ekg, rd.ekg + R * en * 4, out, R * en);
    }
}

/// engramWhole's sum into ekv by the prompt pass's scheme (prompt.engramHalves with engramPeerLoad): the ranks' rows
/// gathered (K bf16 a row), each rank's column half of both ranks' projections computed here and summed in rank order, the
/// halves of the sum gathered (N / 2 bf16 a row). The same kernels on the same bytes, so the same bits. ekg [2, R, N] fp32
/// holds it all: the rows of both ranks and the peer's projection in its first half, the sums' gather in its second.
/// This rank's rows are in its block of the rows' gather already (Round.engramIn).
fn engramByRows(e: *const Engine, rd: *Round, ch: *const Chunk, l: usize, ew: weights.Linear) !void {
    if (e.world != 2) return notPorted(@src());
    const R = rd.r;
    const r: usize = e.comm.rank;
    const half: usize = ew.n / 2;
    const row = ew.k * 2; // bytes
    const mine = rd.ekg + r * R * row;
    const other = rd.ekg + std.mem.alignForward(usize, 2 * R * row, 256);
    const sums = rd.ekg + R * ew.n * 4;
    if (other + R * half * 4 > sums) return error.EngramShape;
    // the rows cross while this rank projects its own
    const p = try e.comm.gatherBegin(.at(.round_engram_rows, l), mine, rd.ekg, R * ew.k, .bf16, e.s);
    prompt.engramHalfRows(e, ch, R, l, r, mine, rd.ek) catch |err| {
        std.log.warn("round: a launch inside {s} {d}'s begun gather failed ({s}); collectives aborted", .{ @tagName(p.site.phase), l, @errorName(err) });
        e.comm.abort(.device_fault);
        return error.CollectiveFailed;
    };
    try e.comm.gatherEnd(p, e.s);
    try prompt.engramHalfRows(e, ch, R, l, 1 - r, rd.ekg + (1 - r) * R * row, other);
    const own = sums + r * R * half * 2;
    if (r == 0) try e.ops.add2Bf16(e.s, rd.ek, other, own, R * half) else try e.ops.add2Bf16(e.s, other, rd.ek, own, R * half);
    // the halves side by side a row, folded into the gather's end where the transport can (COLL_FOLD)
    const q = try e.comm.gatherBegin(.at(.round_engram_sums, l), own, sums, R * half, .bf16, e.s);
    if (!try e.comm.gatherEndHeadRows(q, own, rd.ekv, R, half * 2, e.s)) {
        try e.comm.gatherEnd(q, e.s);
        for (0..2) |k| try e.ops.copyRows(e.s, sums + k * R * half * 2, half * 2, rd.ekv + k * half * 2, ew.n * 2, half * 2, R);
    }
}

/// TF_DS_ROUND_ENGRAM_ROWS=check, after a synchronized round: the rows exchange's sums against the projections' gather's.
pub fn checkEngramRows(e: *const Engine, rd: *const Round) !void {
    if (!engramRowsOn(e, rd.r)) return;
    const a = std.heap.page_allocator;
    for (e.c.engram_layers.slice()) |li| {
        const n: usize = e.w.layers[li].engram_wkv.?.n;
        const want = try a.alloc(u16, rd.r * n);
        defer a.free(want);
        const got = try a.alloc(u16, rd.r * n);
        defer a.free(got);
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(want), try rd.ekvRef(e, li, 0));
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(got), try rd.ekvRef(e, li, 1));
        const i = std.mem.indexOfDiff(u16, want, got) orelse continue;
        std.log.err("dsv41: TF_DS_ROUND_ENGRAM_ROWS=check: rank {d} layer {d} row {d} of {d} column {d}: the rows exchange gives 0x{x:0>4}, the projections' gather 0x{x:0>4}", .{ e.comm.rank, li, i / n, rd.r, i % n, got[i], want[i] });
        e.comm.abort(.device_fault);
        return error.CollectiveFailed; // (lanes.broken: this rank ends, and its peer with it)
    }
}

/// The last mix's coefficients behind a begun gather's stage; the peer may already wait in that gather, so a launch that
/// fails ends the pair.
pub fn settleBegun(e: *const Engine, owed: *?tri_hc.Owed) !void {
    tri_hc.Owed.settle(owed, e.t, e.c) catch |err| {
        std.log.warn("dsv41: a mix's coefficients behind a begun gather failed ({s}); collectives aborted", .{@errorName(err)});
        e.comm.abort(.device_fault);
        return error.CollectiveFailed;
    };
}

/// The mixing weights at the head of the prefetch under the gather in front of their mix, and what is left of that
/// launch's budget: none of them where the mix runs a gather later (`late`).
pub fn warmMix(fn_w: u64, c: anytype, budget: u64, late: bool) struct { [2]u64, u64 } {
    const n = hcFnBytes(c);
    return if (late) .{ .{ 0, 0 }, budget - n } else .{ .{ fn_w, n }, budget };
}

pub const PendingFold = struct { p: coll.Coll.Pending, own: u64, recv: u64 };

/// rounds.py pre_mix: hc_pre2 of the streams h with the pending gathered partials posted in (into the spare buffer,
/// which becomes the streams), the Sinkhorn half deferred to the side stream (this one); returns the streams.
pub fn mix(e: *const Engine, rd: *Round, h: u64, spare: *u64, pending: *?u64, pending_fold: *?PendingFold, params: [3]u64, pre_in: u64, norm: u64, pre_out: u64, R: usize) !u64 {
    const c = e.c;
    try rd.joinSide(e);
    defer if (rd.side) |s| if (rd.join.?.record(s)) {
        rd.side_out = true;
    } else |_| {};
    const sink = mixSink(rd.sink); // TF_DS_HC_INLINE: none, so the mixes then _hc_finish_s with its Sinkhorn half
    if (pending_fold.*) |pf| {
        pending_fold.* = null;
        const h_out = spare.*;
        if (sink) |sk| {
            if (tri_hc.hcDotsOn(c.hidden) and try e.comm.gatherEndHcPost(pf.p, pf.own, h, h_out, rd.post, rd.comb, R, c.hidden, e.s)) {
                spare.* = h;
                return tri_hc.hcPre2PostDone(e.t, h_out, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, sk, R, c.hidden);
            }
        } else {
            if (tri_hc.lateAt(R) and try e.comm.gatherEndHcRow(pf.p, pf.own, h, h_out, rd.post, rd.comb, pre_in, norm, rd.x, c.eps, R, c.hidden, e.s)) {
                spare.* = h;
                rd.owed = .{ .src = h_out, .fn_w = params[0], .scale = params[1], .base = params[2], .pre_out = pre_out, .post = rd.post, .comb = rd.comb, .part = rd.part, .rows = R };
                return h_out;
            }
            if (try e.comm.gatherEndHcMixPart(pf.p, pf.own, h, h_out, rd.post, rd.comb, params[0], rd.part, R, c.hidden, e.s)) {
                spare.* = h;
                return tri_hc.hcPre2Finish(e.t, h_out, params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, null, R, c.hidden);
            }
        }
        try e.comm.gatherEnd(pf.p, e.s);
        const out = try tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, .{ .gathered = pf.recv, .world = e.world, .h_out = h_out }, sink, R, c.hidden);
        spare.* = h;
        return out;
    }
    if (pending.*) |gp| {
        const out = try tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, .{ .gathered = gp, .world = e.world, .h_out = spare.* }, sink, R, c.hidden);
        pending.* = null;
        spare.* = h;
        return out;
    }
    return tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, null, sink, R, c.hidden);
}

/// The `sink` a round's mixes hand hcPre2: the round's, or none with tri_hc.inline_mix (TF_DS_HC_INLINE).
fn mixSink(sink: tri_hc.Sink) ?tri_hc.Sink {
    return if (tri_hc.inline_mix) null else sink;
}

/// A round's Engram reads, ahead of the stretches that use them: every window's n-grams hashed once (all the Engram
/// layers), each layer's ids in its own part of the host buffers (two layers in flight); with AIO every layer's reads
/// go out at the round's start, else each layer's when its stretch comes (the reader pool).
const Ahead = struct { ids: [2]u64 = .{ 0, 0 }, aio: bool = false, R: usize = 0 };

/// Layer slot j's first row in the Engram host's buffers (a round's rows of each Engram layer apart).
fn aheadRow(j: usize) usize {
    return j * max_rows;
}

fn engramAhead(e: *const Engine, eh: *prompt.EngramHost, seq: []const i32, rows: Rows, ah: *Ahead) !void {
    const c = e.c;
    const R = rows.ids.len;
    const cols = eh.hasher.cols();
    const k = eh.hi - eh.lo;
    const one = [_]Window{.{ .row = 0, .n = R, .seq = seq }};
    const windows = rows.windows orelse &one;
    if (c.engram_layers.slice().len > 2 or eh.flat.len < 2 * max_rows * k) return error.EngramShape;
    const t0 = stamp(eh);
    for (windows) |w| {
        const start: usize = @intCast(rows.pos[w.row]);
        if (w.row + w.n > R or w.seq.len < start + w.n) return error.ShortSequence;
        const per = eh.hasher.layers * cols;
        eh.hasher.hashes(w.seq, start, w.n, eh.hashes[w.row * per .. (w.row + w.n) * per]);
    }
    ah.* = .{ .aio = eh.aio != null, .R = R };
    for (c.engram_layers.slice(), 0..) |li, j| {
        const tbl = eh.tables.layers.get(li) orelse return error.MissingEngramTable;
        const f0 = aheadRow(j) * k;
        for (0..R) |r| {
            for (0..k) |q| eh.flat[f0 + r * k + q] = eh.hashes[(r * eh.hasher.layers + j) * cols + eh.lo + q];
        }
        if (eh.aio) |aio| ah.ids[j] = try aio.start(tbl, eh.flat[f0..][0 .. R * k], eh.w[f0 * tbl.row_w ..][0 .. R * k * tbl.row_w], eh.s[f0 * tbl.row_s ..][0 .. R * k * tbl.row_s]);
    }
    if (eh.io != null) eh.t_hash += stamp(eh) - t0;
}

/// Layer li's Engram rows of the round's rows (Engram.hashes of each row's stream's ids through the row, this rank's
/// columns, the tables' FP8 rows decoded to bf16 as Engram._decode does) into rd.e_in: their reads landed (or made
/// now), decoded, uploaded (Round.engramIn).
fn engramLand(e: *const Engine, rd: *Round, eh: *prompt.EngramHost, ah: *const Ahead, li: usize) !void {
    const c = e.c;
    const j = std.mem.indexOfScalar(u16, c.engram_layers.slice(), @intCast(li)) orelse return error.NotAnEngramLayer;
    const tbl = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
    const k = eh.hi - eh.lo;
    const f0 = aheadRow(j) * k;
    const m = ah.R * k;
    const t1 = stamp(eh);
    if (ah.aio) {
        try eh.aio.?.wait(ah.ids[j]);
    } else try eh.pool.gather(tbl, eh.flat[f0..][0..m], eh.w[f0 * tbl.row_w ..][0 .. m * tbl.row_w], eh.s[f0 * tbl.row_s ..][0 .. m * tbl.row_s]);
    const t2 = stamp(eh);
    const w0 = f0 * tbl.row_w;
    const s0 = f0 * tbl.row_s;
    for (0..m) |i| engram.decodeRow(eh.w[w0 + i * tbl.row_w ..][0..tbl.row_w], eh.s[s0 + i * tbl.row_s ..][0..tbl.row_s], eh.rows[w0 + i * tbl.row_w ..][0..tbl.row_w]);
    const t3 = stamp(eh);
    try prompt.upload(e, try rd.engramIn(e, li, m * tbl.row_w / rd.r), eh.rows[w0..].ptr, m * tbl.row_w * 2);
    if (e.round_engram == .check and engramRowsOn(e, rd.r)) try prompt.upload(e, rd.e_in, eh.rows[w0..].ptr, m * tbl.row_w * 2);
    if (eh.io != null) {
        eh.t_read += t2 - t1;
        eh.t_decode += t3 - t2;
        eh.t_upload += stamp(eh) - t3;
        eh.calls += 1;
    }
}

/// The host clock (ns) when the Engram host keeps time (0 when it does not).
fn stamp(eh: *const prompt.EngramHost) u64 {
    const io = eh.io orelse return 0;
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
}

test "context buckets as graph.py makes them" {
    try std.testing.expectEqual(@as(usize, 1024), bucketFor(1, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), bucketFor(2230, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), bucketFor(4096, 1 << 20));
    try std.testing.expectEqual(@as(usize, 8192), bucketFor(4097, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), bucketFor(5000, 4096));
}

/// error.NotPortedYet with its site on stderr (a request that reaches a path the port lacks names it in the log).
fn notPorted(src: std.builtin.SourceLocation) error{NotPortedYet} {
    std.debug.print("{{\"not_ported\": \"{s}:{d}\"}}\n", .{ src.file, src.line });
    return error.NotPortedYet;
}

test "TF_DS_HC_INLINE: a round's mixes hand hcPre2 no sink, and the side stream is refused" {
    const sk: tri_hc.Sink = .{ .s = undefined, .fork = undefined, .cnt = 0x40 };
    try std.testing.expectEqual(@as(u64, 0x40), mixSink(sk).?.cnt); // off: the round's sink, as before
    tri_hc.inline_mix = true;
    defer tri_hc.inline_mix = false;
    try std.testing.expect(mixSink(sk) == null);
    // refused before it reads the round or the engine
    var rd: Round = undefined;
    try std.testing.expectError(error.HcInlineHasNoSide, rd.useSide(undefined));
}

test "TF_DS_HEAD_ARGMAX: the halves' argmax and their merge take argmaxRows' choice" {
    const half = 41;
    const world = 2;
    const vocab = world * half;
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const rows = 11;
    var x: [rows][vocab]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(20261210);
    for (&x) |*r| {
        for (r) |*v| v.* = rng.random().floatNorm(f32) * 8;
    }
    x[1][5] = 7.0;
    x[1][half + 9] = 7.0; // equal maxima across the halves: the lower id
    x[2][half - 1] = -3.0;
    x[2][half] = -3.0; // equal at the boundary
    @memset(&x[3], -1.0);
    x[3][3] = -0.0;
    x[3][7] = 0.0; // -0.0 before +0.0: equal, the first
    x[4][0] = nan;
    x[4][half + 1] = 1e9; // a leading NaN: 0, whatever the rest
    x[5][11] = nan;
    x[5][half + 4] = nan; // NaNs never win
    @memset(&x[6], -inf); // all -inf: 0
    @memset(&x[7], nan); // all NaN: 0
    x[8][12] = inf;
    x[8][half + 2] = inf; // +inf twice: the lower id
    @memset(&x[9], 3.5); // all equal: 0
    @memset(x[10][half..], nan); // rank 1's half all NaN: nothing from it can win
    var pairs: [world * rows]HeadPair = undefined; // [rank, rows]
    for (0..rows) |r| {
        pairs[r] = halfArgmax(x[r][0..half], true);
        pairs[rows + r] = halfArgmax(x[r][half..], false);
    }
    var got: [rows]u32 = undefined;
    mergeHalfArgmax(&pairs, rows, world, half, &got);
    for (0..rows) |r| try std.testing.expectEqual(@as(u32, @intCast(sampling.argmax(&x[r]))), got[r]);
}

test "candidate merge: the per-half top lists' union is topCandidates' first want, and draws as sampleRow" {
    const half = 97;
    const world = 2;
    const vocab = world * half;
    const want = 64; // >= every top_k + margin the test draws with
    const rows = 5;
    var x: [rows][vocab]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(20261210);
    for (&x) |*row| {
        for (row) |*v| v.* = rng.random().floatNorm(f32) * 8;
    }
    x[1][3] = 7.0;
    x[1][4] = 7.0; // ties inside a half
    x[2][half - 1] = -3.0;
    x[2][half] = -3.0; // equal at the boundary: the lower global id
    x[3][half + 2] = 9.0; // the top on rank 1
    @memset(&x[4], -1.0);
    x[4][5] = -0.0;
    x[4][6] = 0.0; // -0.0 == +0.0: the lower id
    var recv: [world * rows * cand_stride]u8 = @splat(0);
    for (0..rows) |r| {
        for (0..world) |rank| {
            var cv: [sampling.max_candidates]f32 = undefined;
            var ci: [sampling.max_candidates]i64 = undefined;
            const n = sampling.topCandidates(x[r][rank * half ..][0..half], want, &cv, &ci);
            const base = (rank * rows + r) * cand_stride;
            for (0..want) |j| {
                const off = base + 8 + j * @sizeOf(HeadPair);
                const v: f32 = if (j < n) cv[j] else -std.math.inf(f32);
                const id: u32 = if (j < n) @intCast(ci[j]) else std.math.maxInt(u32);
                std.mem.writeInt(u32, recv[off..][0..4], @bitCast(v), .little);
                std.mem.writeInt(u32, recv[off + 4 ..][0..4], id, .little);
            }
        }
        var values: [sampling.max_candidates]f32 = undefined;
        var ids: [sampling.max_candidates]i64 = undefined;
        const n = mergeCandidates(&recv, rows, r, world, half, want, &values, &ids);
        var ev: [sampling.max_candidates]f32 = undefined;
        var ei: [sampling.max_candidates]i64 = undefined;
        const en = sampling.topCandidates(&x[r], want, &ev, &ei);
        try std.testing.expectEqual(en, n);
        for (0..n) |j| {
            try std.testing.expectEqual(ei[j], ids[j]);
            try std.testing.expectEqual(@as(u32, @bitCast(ev[j])), @as(u32, @bitCast(values[j])));
        }
        for ([_]usize{ 1, 5, 20, 56 }) |top_k| {
            const s: sampling.Sampling = .{ .seed = 0xabc + top_k, .temperature = 0.6, .top_k = top_k, .top_p = 0.95 };
            const pos: u64 = 400 + 3 * r;
            try std.testing.expectEqual(try sampling.sampleRow(&x[r], pos, s), sampling.chooseCandidates(values[0..n], ids[0..n], pos, s));
        }
    }
}

/// A transport for the mixes' tests: B begin, E end, F the fold and R the input row it takes (or refuses), P the post at
/// a stretch's end, A abort, in order; the operands kept.
pub const FoldFake = struct {
    log: [32]u8 = undefined,
    n: usize = 0,
    takes: bool = true,
    row_takes: bool = true,
    row: [10]u64 = undefined,
    fails: bool = false,
    got: [9]u64 = undefined,

    fn of(p: *anyopaque) *FoldFake {
        return @ptrCast(@alignCast(p));
    }
    fn push(f: *FoldFake, k: u8) void {
        f.log[f.n] = k;
        f.n += 1;
    }
    fn all(p: *anyopaque, _: gpu.Stream, _: coll.Site, _: u64, _: u64, _: usize) coll.Error!void {
        of(p).push('G');
    }
    fn begin(p: *anyopaque, _: gpu.Stream, _: coll.Site, _: u64, _: u64, _: usize) coll.Error!void {
        of(p).push('B');
    }
    fn end(p: *anyopaque, _: gpu.Stream) coll.Error!void {
        of(p).push('E');
    }
    fn fold(p: *anyopaque, _: gpu.Stream, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, fn_w: u64, part: u64, rows: usize, d: usize) coll.Error!bool {
        const f = of(p);
        f.push('F');
        if (f.fails) return error.PeerLost;
        f.got = .{ own, h_in, h_out, post, comb, fn_w, part, rows, d };
        return f.takes;
    }
    fn hcRow(p: *anyopaque, _: gpu.Stream, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, pre_in: u64, norm: u64, out: u64, eps: f32, rows: usize, _: usize) coll.Error!bool {
        const f = of(p);
        f.push('R');
        if (f.fails) return error.PeerLost;
        f.row = .{ own, h_in, h_out, post, comb, pre_in, norm, out, @as(u32, @bitCast(eps)), rows };
        return f.row_takes;
    }
    fn hcPost(p: *anyopaque, _: gpu.Stream, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) coll.Error!bool {
        of(p).push('P');
        return true;
    }
    fn abort(p: *anyopaque, _: coll.Reason) void {
        of(p).push('A');
    }
    fn close(_: *anyopaque) void {}
    const vt: coll.Coll.VTable = .{ .all_gather = all, .abort = abort, .close = close, .gather_begin = begin, .gather_end = end, .gather_end_hc_mix_part = fold, .gather_end_hc_row = hcRow, .gather_end_hc_post = hcPost };

    pub fn comm(f: *FoldFake) coll.Coll {
        return .{ .ptr = f, .vtable = &vt, .rank = 0, .world = 2, .capturable = true };
    }

    /// The order so far, then empty.
    pub fn expect(f: *FoldFake, want: []const u8) !void {
        defer f.n = 0;
        try std.testing.expectEqualStrings(want, f.log[0..f.n]);
    }

    /// The launches of `one` are those of `two` from the `skip`th on, argument for argument.
    pub fn sameLaunches(two: *const tri.Log, skip: usize, one: *const tri.Log) !void {
        try std.testing.expectEqual(two.items.items.len, one.items.items.len + skip);
        for (two.items.items[skip..], one.items.items) |x, y| {
            try std.testing.expectEqualStrings(x.name, y.name);
            try std.testing.expectEqual(x.grid, y.grid);
            try std.testing.expectEqualDeep(x.args, y.args);
            try std.testing.expectEqualDeep(x.consts, y.consts);
        }
    }
};

test "TF_COLL_FOLD_HCPRE2: a round's fold leaves the finish and the streams of the two launches; refused, it is them; failed, it ends the round" {
    const gpa = std.testing.allocator;
    const was = tri_hc.inline_mix;
    defer tri_hc.inline_mix = was;
    tri_hc.inline_mix = true;
    var c: @import("config.zig").Config = undefined;
    c.hidden = 5120;
    c.hc = 4;
    c.eps = 1e-20;
    c.hc_eps = 1e-6;
    c.hc_iters = 20;
    var f: FoldFake = .{};
    const cm = f.comm();
    var e: Engine = undefined;
    e.c = &c;
    e.s = undefined;
    e.comm = &cm;
    e.world = 2;
    var rd: Round = undefined;
    rd.side = null;
    rd.side_out = false;
    rd.x = 0x10_0000;
    rd.post = 0x20_0000;
    rd.comb = 0x30_0000;
    rd.part = 0x40_0000;
    const params: [3]u64 = .{ 0x50_0000, 0x60_0000, 0x70_0000 };
    const h: u64 = 0x80_0000;
    const other: u64 = 0x90_0000;
    const own: u64 = 0xa0_0000;
    for (1..max_rows + 1) |R| {
        var logs: [3]tri.Log = @splat(.{ .gpa = gpa });
        defer for (&logs) |*l| l.deinit();
        for (&logs, 0..) |*l, form| {
            e.t = .{ .log = l };
            var spare = other;
            var pending: ?u64 = null;
            var pending_fold: ?PendingFold = null;
            f.takes = form == 1;
            const p = try cm.gatherBegin(.at(.round_attn, 0), own, own, R * 5120, .f32, e.s);
            if (form == 0) {
                try cm.gatherEnd(p, e.s);
                pending = own;
            } else pending_fold = .{ .p = p, .own = own, .recv = own };
            const out = try mix(&e, &rd, h, &spare, &pending, &pending_fold, params, 0xb0_0000, 0xc0_0000, 0xd0_0000, R);
            try std.testing.expectEqual(other, out);
            try std.testing.expectEqual(h, spare);
            try std.testing.expect(pending == null and pending_fold == null);
            try f.expect(([_][]const u8{ "BE", "BF", "BFE" })[form]);
            if (form == 1) try std.testing.expectEqual([9]u64{ own, h, other, rd.post, rd.comb, params[0], rd.part, R, 5120 }, f.got);
        }
        try std.testing.expectEqualStrings("_hc_mix_part", logs[0].items.items[0].name);
        try FoldFake.sameLaunches(&logs[0], 1, &logs[1]);
        try FoldFake.sameLaunches(&logs[0], 0, &logs[2]);
        // the transport fails while the fold is launched: the error goes up, nothing is launched after it
        var l: tri.Log = .{ .gpa = gpa };
        defer l.deinit();
        e.t = .{ .log = &l };
        var spare = other;
        var pending: ?u64 = null;
        var pending_fold: ?PendingFold = .{ .p = try cm.gatherBegin(.at(.round_attn, 0), own, own, R * 5120, .f32, e.s), .own = own, .recv = own };
        f.fails = true;
        defer f.fails = false;
        try std.testing.expectError(error.PeerLost, mix(&e, &rd, h, &spare, &pending, &pending_fold, params, 0xb0_0000, 0xc0_0000, 0xd0_0000, R));
        try std.testing.expectEqual(@as(usize, 0), l.items.items.len);
        try f.expect("BF");
    }
}

test "TF_COLL_FOLD_LATE: from its row count on a mix behind a gather leaves its coefficients to the next gather, a round's and a drafter pass's" {
    const gpa = std.testing.allocator;
    const Drafter = @import("draft.zig").Drafter;
    const was = .{ tri_hc.inline_mix, tri_hc.late_rows };
    defer tri_hc.inline_mix, tri_hc.late_rows = was;
    tri_hc.inline_mix = true;
    tri_hc.late_rows = 3;
    var c: @import("config.zig").Config = undefined;
    c.hidden = 5120;
    c.hc = 4;
    c.eps = 1e-20;
    c.hc_eps = 1e-6;
    c.hc_iters = 20;
    var f: FoldFake = .{};
    const cm = f.comm();
    var e: Engine = undefined;
    e.c = &c;
    e.s = undefined;
    e.comm = &cm;
    e.world = 2;
    var rd: Round = undefined;
    rd.side = null;
    rd.side_out = false;
    rd.pf_pending = null;
    rd.owed = null;
    var dr: Drafter = undefined;
    dr.pf = null;
    dr.owed = null;
    inline for (.{ &rd, &dr }) |x| {
        x.x = 0x10_0000;
        x.post = 0x20_0000;
        x.comb = 0x30_0000;
        x.part = 0x40_0000;
    }
    const own: u64 = 0xa0_0000;
    const pres = [2]u64{ 0xb0_0000, 0xd0_0000 };
    inline for (.{ &rd, &dr }) |x| for (1..21) |R| {
        const round_ = @TypeOf(x) == *Round;
        if (round_ and R > max_rows) continue;
        var l: tri.Log = .{ .gpa = gpa };
        defer l.deinit();
        e.t = .{ .log = &l };
        var h: u64 = 0x80_0000;
        var spare: u64 = 0x90_0000;
        var pending: ?u64 = null;
        const sites = 3;
        for (0..sites) |i| {
            const fw = 0x50_0000 + 0x100 * @as(u64, i);
            const p = if (round_) try x.gatherBeginPf(&e, own, own, R * 5120, .at(.round_attn, 0)) else try x.gatherBegin(&e, own, own, R * 5120, .at(.draft_attn, 0));
            try std.testing.expect(x.owed == null); // settled behind the stage, before the gather ends
            const h0 = h;
            const out = spare;
            if (round_) {
                var pf: ?PendingFold = .{ .p = p, .own = own, .recv = own };
                h = try mix(&e, x, h, &spare, &pending, &pf, .{ fw, 0x60_0000, 0x70_0000 }, pres[i % 2], 0xc0_0000, pres[1 - i % 2], R);
            } else {
                var pf: ?Drafter.PendingFold = .{ .p = p, .own = own, .recv = own };
                h = try x.mix(&e, h, &spare, &pending, &pf, .{ fw, 0x60_0000, 0x70_0000 }, pres[i % 2], 0xc0_0000, pres[1 - i % 2], R);
            }
            try std.testing.expect(h == out and spare == h0);
            try std.testing.expectEqual(R >= 3, x.owed != null);
            if (R >= 3) try std.testing.expectEqual([10]u64{ own, h0, out, x.post, x.comb, pres[i % 2], 0xc0_0000, x.x, @as(u32, @bitCast(c.eps)), R }, f.row);
        }
        // the stretch's last gather settles the last mix before its post
        _ = if (round_) try x.gatherBeginPf(&e, own, own, R * 5120, .at(.round_moe, 0)) else try x.gatherBegin(&e, own, own, R * 5120, .at(.draft_moe, 0));
        try std.testing.expect(x.owed == null);
        try f.expect(if (R >= 3) "BRBRBRB" else "BFBFBFB");
        if (R < 3) {
            for (l.items.items) |it| try std.testing.expectEqualStrings("_hc_finish_s", it.name);
            try std.testing.expectEqual(@as(usize, sites), l.items.items.len);
            continue;
        }
        // what each left: hcCoef's two launches, on the streams that site stored
        var want: tri.Log = .{ .gpa = gpa };
        defer want.deinit();
        for (0..sites) |i| try tri_hc.hcCoef(.{ .log = &want }, if (i % 2 == 0) 0x90_0000 else 0x80_0000, 0x50_0000 + 0x100 * @as(u64, i), 0x60_0000, 0x70_0000, c.eps, c.hc_eps, c.hc_iters, pres[1 - i % 2], x.post, x.comb, x.part, R, 5120);
        try std.testing.expectEqualStrings("_hc_mix_part", want.items.items[0].name);
        try std.testing.expectEqualStrings("_hc_sinkhorn", want.items.items[1].name);
        try FoldFake.sameLaunches(&want, 0, &l);
    };
    // the transport refuses the row: the fold, nothing owed; it fails: the error goes up, nothing owed or launched
    var l: tri.Log = .{ .gpa = gpa };
    defer l.deinit();
    e.t = .{ .log = &l };
    for ([_]bool{ false, true }) |fails| {
        f.row_takes = false;
        f.fails = fails;
        var spare: u64 = 0x90_0000;
        var pending: ?u64 = null;
        var pf: ?PendingFold = .{ .p = try rd.gatherBeginPf(&e, own, own, 4 * 5120, .at(.round_attn, 0)), .own = own, .recv = own };
        const got = mix(&e, &rd, 0x80_0000, &spare, &pending, &pf, .{ 0x50_0000, 0x60_0000, 0x70_0000 }, pres[0], 0xc0_0000, pres[1], 4);
        if (fails) try std.testing.expectError(error.PeerLost, got) else try std.testing.expectEqual(@as(u64, 0x90_0000), try got);
        try f.expect(if (fails) "BR" else "BRF");
        try std.testing.expect(rd.owed == null);
        try std.testing.expectEqual(@as(usize, 1), l.items.items.len);
    }
    // the weights a late mix reads are not in the prefetch before it, nor is their room given to others
    const n = hcFnBytes(&c);
    const on, const left = warmMix(0x50_0000, &c, prefetch_budget, false);
    const off, const less = warmMix(0x50_0000, &c, prefetch_budget, true);
    try std.testing.expect(on[0] == 0x50_0000 and on[1] == n and left == prefetch_budget and off[1] == 0 and less == prefetch_budget - n);
}

test "a gather site's deferred prefetch must meet its gather before the stretch joins" {
    // refused before it reads the engine or the prefetch stream
    var rd: Round = undefined;
    rd.pf_pending = .{};
    try std.testing.expectError(error.PrefetchPending, rd.joinPrefetch(undefined));
}

test "a gather site's prefetch forks between its gather's begin and end; a failed fork aborts the begun gather" {
    if (gpu.backend != .hip) return error.SkipZigTest; // the fake runtime below is HIP's
    const F = struct {
        const Ev = struct { k: u8, a: usize = 0, b: usize = 0 };
        var log: [32]Ev = undefined;
        var n: usize = 0;
        var fail: bool = false;
        var driver: gpu.Driver = undefined;
        fn push(k: u8, a: usize, b: usize) void {
            log[n] = .{ .k = k, .a = a, .b = b };
            n += 1;
        }
        fn h(x: ?*anyopaque) usize {
            return if (x) |q| @intFromPtr(q) else 0;
        }
        fn record(ev: gpu.abi.Event, st: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            push('R', h(ev), h(st));
            return 0;
        }
        fn wait(st: gpu.abi.Stream, ev: gpu.abi.Event, _: c_uint) callconv(.c) gpu.abi.Result {
            push('W', h(st), h(ev));
            return 0;
        }
        var mode: c_int = -1; // the last launch's Prefetch.mode, from its argument bytes
        fn launch(f: gpu.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, st: gpu.abi.Stream, args: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
            mode = @as(*const ops_mod.Prefetch, @ptrCast(@alignCast(args.?[0].?))).mode;
            push('L', h(st), h(f));
            return 0;
        }
        fn before(_: gpu.Function, _: gpu.Config, _: *const gpu.Args) gpu.Error!void {
            if (fail) return error.OutOfDeviceMemory; // a GPU failure lanes.zig does not count as the pair's
        }
        fn gather(_: *anyopaque, _: gpu.Stream, site: coll.Site, _: u64, _: u64, bytes: usize) coll.Error!void {
            push('G', site.layer, bytes);
        }
        fn begin(_: *anyopaque, _: gpu.Stream, site: coll.Site, _: u64, _: u64, bytes: usize) coll.Error!void {
            push('B', site.layer, bytes);
        }
        fn end(_: *anyopaque, _: gpu.Stream) coll.Error!void {
            push('E', 0, 0);
        }
        fn abort(_: *anyopaque, r: coll.Reason) void {
            push('A', @intFromEnum(r), 0);
        }
        fn close(_: *anyopaque) void {}
        fn expect(want: []const Ev) !void {
            defer n = 0;
            try std.testing.expectEqual(want.len, n);
            for (want, log[0..n]) |x, y| try std.testing.expectEqual(x, y);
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
    const vt: coll.Coll.VTable = .{ .all_gather = F.gather, .abort = F.abort, .close = F.close, .gather_begin = F.begin, .gather_end = F.end };
    const c: coll.Coll = .{ .ptr = &fk, .vtable = &vt, .rank = 0, .world = 2, .capturable = true };
    var o: ops_mod.Ops = undefined;
    o.l2_prefetch = .{ .d = d, .handle = @ptrFromInt(0x90) };
    var e: Engine = undefined;
    e.s = .{ .d = d, .handle = @ptrFromInt(0x10) }; // the main stream
    e.comm = &c;
    e.ops = &o;
    e.ring = null;
    e.two = null;
    var rd: Round = undefined;
    rd.pf = .{ .d = d, .handle = @ptrFromInt(0x20) }; // the prefetch stream, its fork (0x30) and join (0x40) events
    rd.pf_fork = .{ .d = d, .handle = @ptrFromInt(0x30) };
    rd.pf_join = .{ .d = d, .handle = @ptrFromInt(0x40) };
    rd.pf_out = false;
    rd.pf_pending = null;
    rd.owed = null;
    const ranges = [_][2]u64{ .{ 0x1000, 6 << 20 }, .{ 0x2000, 4 << 20 }, .{ 0, 0 }, .{ 0x3000, 1 << 20 } };

    // a gather site: nothing launched yet, the ranges packed (the budget cuts the second); a second one refused
    try rd.prefetch(&e, &ranges, 8 << 20, true);
    try F.expect(&.{});
    try std.testing.expectEqual(@as(u32, 2), @as(u32, @intCast(rd.pf_pending.?.n)));
    try std.testing.expectEqual(@as(u64, 2 << 20), rd.pf_pending.?.bytes[1]);
    try std.testing.expectError(error.PrefetchPending, rd.prefetch(&e, &ranges, 8 << 20, true));
    // its gather: begin, the fork (main -> prefetch stream), the launch, the join recorded, end; then the join
    try rd.gatherPf(&e, 0x5000, 0x6000, 96, .at(.round_attn, 7));
    try std.testing.expect(rd.pf_pending == null and rd.pf_out);
    try std.testing.expectEqual(@as(c_int, 0), F.mode); // plain loads
    F.mode = -1;
    try rd.joinPrefetch(&e);
    try F.expect(&.{ .{ .k = 'B', .a = 7, .b = 384 }, .{ .k = 'R', .a = 0x30, .b = 0x10 }, .{ .k = 'W', .a = 0x20, .b = 0x30 }, .{ .k = 'L', .a = 0x20, .b = 0x90 }, .{ .k = 'R', .a = 0x40, .b = 0x20 }, .{ .k = 'E' }, .{ .k = 'W', .a = 0x10, .b = 0x40 } });
    try std.testing.expect(!rd.pf_out);
    // no prefetch waiting: the plain gather; the wq_b site (not a gather site) forks at once
    try rd.gatherPf(&e, 0x5000, 0x6000, 96, .at(.round_moe, 7));
    try rd.prefetch(&e, &ranges, 16 << 20, false);
    try std.testing.expectEqual(@as(c_int, 0), F.mode);
    try F.expect(&.{ .{ .k = 'G', .a = 7, .b = 384 }, .{ .k = 'R', .a = 0x30, .b = 0x10 }, .{ .k = 'W', .a = 0x20, .b = 0x30 }, .{ .k = 'L', .a = 0x20, .b = 0x90 }, .{ .k = 'R', .a = 0x40, .b = 0x20 } });
    try rd.joinPrefetch(&e);
    F.n = 0;

    // the fork's launch fails inside the begun gather: the collectives aborted (device_fault), no end, the pair's error
    try rd.prefetch(&e, &ranges, 8 << 20, true);
    F.fail = true;
    defer F.fail = false;
    try std.testing.expectError(error.CollectiveFailed, rd.gatherPf(&e, 0x5000, 0x6000, 96, .at(.round_moe, 9)));
    try F.expect(&.{ .{ .k = 'B', .a = 9, .b = 384 }, .{ .k = 'R', .a = 0x30, .b = 0x10 }, .{ .k = 'W', .a = 0x20, .b = 0x30 }, .{ .k = 'A', .a = @intFromEnum(coll.Reason.device_fault) } });
    try std.testing.expect(rd.pf_pending == null);
}

test "TF_DS_ROUND_INDEX_ROWS: the split is one answer for both ranks from the rows and bucket, never at one row" {
    var c: @import("config.zig").Config = undefined;
    c.candidate_blocks = 2048;
    c.candidate_block = 8;
    var comms: [2]coll.Coll = undefined;
    var e: [2]Engine = undefined;
    for (&comms, &e, 0..) |*cm, *x, rank| {
        cm.rank = @intCast(rank);
        x.c = &c;
        x.comm = cm;
        x.round_rows = default_rows;
    }
    for ([_]index_rows.Mode{ .off, .split, .check }) |mode| {
        for (&e) |*x| x.round_index = mode;
        for (1..default_rows + 1) |rows| {
            // the least bucket that splits
            const least: usize = if (rows < 2) std.math.maxInt(usize) else if (rows < 4) 262144 else if (rows < 8) 131072 else if (rows < 16) 65536 else 32768;
            for ([_]usize{ 1024, 16384, 32768, 65536, 131072, 262144, 524288, 1048527 }) |bucket| {
                const a = try indexSplit(&e[0], rows, bucket);
                const b = try indexSplit(&e[1], rows, bucket);
                const on = mode != .off and bucket >= least;
                try std.testing.expect((a != null) == on and (b != null) == on);
                if (!on) continue;
                try std.testing.expect(a.?.first == 0 and a.?.end == b.?.first and b.?.end == rows and b.?.end > b.?.first);
                try std.testing.expect(a.?.wire_rows == b.?.wire_rows and b.?.first == a.?.wire_rows);
            }
        }
    }
}

test "TF_DS_ROUND_INDEX_ROWS: a rank's own glue is its rows of the round's, 16-byte aligned" {
    var rd: Round = undefined;
    rd.glue = 0x10000;
    for (2..default_rows + 1) |rows| for (0..2) |rank| {
        const own = try index_rows.Plan.init(rows, default_rows, rank);
        var hg: [(glue_n + own_glue.len) * max_rows]i64 = undefined;
        for (&hg, 0..) |*x, i| x.* = @intCast(i);
        setOwnGlue(&hg, own);
        for (hg[0 .. glue_n * max_rows], 0..) |x, i| try std.testing.expectEqual(@as(i64, @intCast(i)), x);
        for (own_glue) |k| {
            try std.testing.expectEqual(@as(u64, 0), rd.ownG(k) % 16);
            const full = (rd.g(k) - rd.glue) / 8 + own.first;
            const mine = (rd.ownG(k) - rd.glue) / 8;
            try std.testing.expectEqualSlices(i64, hg[full..][0 .. own.end - own.first], hg[mine..][0 .. own.end - own.first]);
        }
    };
}

test "TF_DS_ROUND_INDEX_ROWS: a split layer launches the full selection's kernels on its own rows, then gathers in place" {
    if (gpu.backend != .hip) return error.SkipZigTest; // the fake runtime below is HIP's
    const F = struct {
        const Op = struct { f: usize, rows: c_uint, col: bool };
        var log: *tri.Log = undefined;
        var ops: [64]Op = undefined;
        var n: usize = 0;
        var gathers: usize = 0;
        var at: usize = 0; // the Triton and aux launches before the last gather
        var site: coll.Site = undefined;
        var send: u64 = 0;
        var recv: u64 = 0;
        var bytes: usize = 0;
        var driver: gpu.Driver = undefined;
        fn launch(f: gpu.abi.Function, x: c_uint, y: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: gpu.abi.Stream, _: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
            // block_max and copy16 have a row a grid y, the others one a grid x
            const h = @intFromPtr(f.?);
            ops[n] = .{ .f = h, .rows = if (h == 0x100 or h == 0x500) y else x, .col = h == 0x500 };
            n += 1;
            return 0;
        }
        fn gather(_: *anyopaque, _: gpu.Stream, s: coll.Site, a: u64, b: u64, len: usize) coll.Error!void {
            gathers += 1;
            at = log.items.items.len;
            site = s;
            send = a;
            recv = b;
            bytes = len;
        }
        fn variant(_: []const u8, _: []const gpu.aot.Arg, _: []const gpu.aot.Const) ?[]const u8 {
            return "5c6113a3773f4480b662656be757dcdbcf95c7cc730de6613c88ab4b08b0d560"; // one the side table has
        }
        var fills: usize = 0;
        fn memset(_: ?*anyopaque, _: u8, _: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            fills += 1;
            return 0;
        }
        fn abort(_: *anyopaque, _: coll.Reason) void {}
        fn close(_: *anyopaque) void {}
    };
    const saved = gpu.launch.before;
    defer gpu.launch.before = saved;
    gpu.launch.before = null;
    F.driver.api.hipModuleLaunchKernel = F.launch;
    F.driver.api.hipMemsetD8Async = F.memset;
    const d = &F.driver;
    const gpa = std.testing.allocator;
    var c: @import("config.zig").Config = undefined;
    c.index_heads = 32;
    c.index_head_dim = 128;
    c.index_topk = 512;
    c.candidate_source = 1;
    c.candidate_blocks = 2048;
    c.candidate_block = 8;
    // an index layer before the candidate source, the source, one that scores its pool
    var layers: [3]weights.Layer = undefined;
    for (&layers, [_]u8{ 2, 1, 1 }) |*lay, ratio| {
        lay.ratio = ratio;
        lay.idx_wq_b = @as(weights.Linear, undefined);
    }
    var w: weights.Weights = undefined;
    w.layers = &layers;
    var o: ops_mod.Ops = undefined;
    o.block_max = .{ .d = d, .handle = @ptrFromInt(0x100) };
    o.topk_indices = .{ .d = d, .handle = @ptrFromInt(0x200) };
    o.pool_pick = .{ .d = d, .handle = @ptrFromInt(0x300) };
    o.topk_i64 = .{ .d = d, .handle = @ptrFromInt(0x400) };
    o.copy16 = .{ .d = d, .handle = @ptrFromInt(0x500) };
    var cs: Caches = undefined;
    cs.idx_codes = @splat(0x7000_0000);
    cs.idx_scales = @splat(0x7000_0000);
    const aux: tri_aux.Aux = .{ .topk_i64_tiles = @as(gpu.Function, undefined) }; // (a logging Tri launches nothing)
    const vt: coll.Coll.VTable = .{ .all_gather = F.gather, .abort = F.abort, .close = F.close };
    var fk: u8 = 0;
    var rd: Round = undefined;
    rd.by_keys = false;
    // 16-byte aligned buffers, 1 GiB apart
    var next: u64 = 1 << 40;
    inline for (.{ "glue", "iq4", "iw", "keys", "score", "cand", "bmax", "pidx", "cblk", "cidx", "cidx_ref", "dec_ref", "tile_ref", "ktop", "tmax" }) |name| {
        @field(rd, name) = next;
        next += 1 << 30;
    }
    rd.pbufs = .{ .tpos = next, .cand = next + (1 << 30), .every = next + (2 << 30) };
    // (the last bucket is a context cap that is no power of two)
    for ([_]usize{ 262144, 1048527 }) |bucket| for (2..default_rows + 1) |rows| for (0..2) |rank| {
        const cm: coll.Coll = .{ .ptr = &fk, .vtable = &vt, .rank = @intCast(rank), .world = 2, .capturable = true };
        var e: Engine = undefined;
        e.s = .{ .d = d, .handle = null };
        e.comm = &cm;
        e.ops = &o;
        e.c = &c;
        e.w = &w;
        e.round_rows = default_rows;
        e.split_keys = .off;
        rd.r = rows;
        for (0..layers.len) |li| {
            const nb = bucket / layers[li].ratio;
            var logs: [3]tri.Log = undefined;
            var ops: [3][64]F.Op = undefined;
            var ns: [3]usize = undefined;
            for (&logs, [_]index_rows.Mode{ .off, .split, .check }, 0..) |*l, mode, i| {
                l.* = .{ .gpa = gpa };
                F.log = l;
                F.n = 0;
                F.gathers = 0;
                e.t = .{ .log = l, .aux = &aux };
                e.round_index = mode;
                e.index_dec = .off;
                e.tile_select = .off;
                rd.own = try indexSplit(&e, rows, bucket);
                rd.has_cand = false;
                rd.has_cblk = li == 2;
                try std.testing.expectEqual(@as(usize, 512), try indexIds(&e, &rd, &cs, li, li, nb));
                try std.testing.expectEqual(li != 0, rd.has_cblk);
                try std.testing.expectEqual(@as(usize, @intFromBool(mode != .off)), F.gathers);
                ops[i] = F.ops;
                ns[i] = F.n;
                if (mode == .off) continue;
                // in place, after the layer's last selection launch
                const own = rd.own.?;
                try std.testing.expectEqual(l.items.items.len, F.at);
                try std.testing.expect(F.site.phase == .round_index and F.site.layer == li);
                try std.testing.expectEqual(own.wire_rows * 512 * 8, F.bytes);
                try std.testing.expectEqual(rd.cidx, F.recv);
                try std.testing.expectEqual(F.recv + rank * F.bytes, F.send);
            }
            defer for (&logs) |*l| l.deinit();
            const full = logs[0].items.items;
            const half = logs[1].items.items;
            const own = rd.own.?;
            const mine: u32 = @intCast(own.end - own.first);
            // the same kernels, constexprs and scalars, every pointer aligned: the full selection's variants
            try std.testing.expectEqual(full.len, half.len);
            for (full, half) |a, b| {
                try std.testing.expectEqualStrings(a.name, b.name);
                try std.testing.expectEqualDeep(a.consts, b.consts);
                try std.testing.expect(a.grid[0] == rows and b.grid[0] == mine and a.grid[1] == b.grid[1]);
                try std.testing.expectEqual(a.args.len, b.args.len);
                for (a.args, b.args) |x, y| switch (x.value) {
                    .ptr => |p| {
                        try std.testing.expectEqualStrings(p.ty, y.value.ptr.ty);
                        try std.testing.expect(p.addr % 16 == 0 and y.value.ptr.addr % 16 == 0);
                        const row: ?u64 = if (std.mem.eql(u8, x.name, "Q")) 32 * 128 * 2 else if (std.mem.eql(u8, x.name, "Wt")) 32 * 2 else if (std.mem.eql(u8, x.name, "CBLK")) 2048 * 4 else null;
                        if (row) |bytes| try std.testing.expectEqual(p.addr + own.first * bytes, y.value.ptr.addr);
                        if (p.addr == rd.g(.vis1)) try std.testing.expectEqual(rd.ownG(.vis1), y.value.ptr.addr);
                        if (p.addr == rd.g(.vis2)) try std.testing.expectEqual(rd.ownG(.vis2), y.value.ptr.addr);
                        if (p.addr == rd.g(.cbase1)) try std.testing.expectEqual(rd.ownG(.cbase1), y.value.ptr.addr);
                        if (p.addr == rd.g(.cbase2)) try std.testing.expectEqual(rd.ownG(.cbase2), y.value.ptr.addr);
                    },
                    else => try std.testing.expectEqualDeep(x.value, y.value),
                };
            }
            try std.testing.expectEqual(ns[0], ns[1]);
            for (ops[0][0..ns[0]], ops[1][0..ns[1]]) |a, b| try std.testing.expect(a.f == b.f and a.rows == rows and b.rows == mine);
            // check: the full selection, the split one, the ids kept beside it
            try std.testing.expectEqual(full.len + half.len, logs[2].items.items.len);
            try std.testing.expectEqual(ns[0] + ns[1] + 1, ns[2]);
            try std.testing.expect(ops[2][ns[2] - 1].col and ops[2][ns[2] - 1].rows == rows);
            // TF_DS_INDEX_TILE_SELECT, split and whole: _topk_sel's place taken by topk_i64 (0x400) and _topk_finish on the
            // rows the rank selects; check: today's form, the new one, tiles and ids of both kept
            for ([_]?index_rows.Plan{ null, own }, [_][]const tri.Log.Kept{ full, half }, [_]usize{ ns[0], ns[1] }) |plan, was, n0| for ([_]index_rows.Mode{ .split, .check }) |tiles| {
                var l: tri.Log = .{ .gpa = gpa };
                defer l.deinit();
                F.log = &l;
                F.n = 0;
                F.fills = 0;
                e.d = d;
                e.t = .{ .log = &l, .aux = &aux };
                e.round_index = if (plan != null) .split else .off;
                e.tile_select = tiles;
                defer e.tile_select = .off;
                rd.own = plan;
                rd.has_cand = false;
                rd.has_cblk = li == 2;
                _ = try indexIds(&e, &rd, &cs, li, li, nb);
                const takes = li != 2 and bucket == 262144;
                const twice = takes and tiles == .check;
                const got = l.items.items;
                try std.testing.expectEqual(was.len + @as(usize, if (twice) 2 else 0), got.len);
                for (was[0 .. was.len - 2], got[0 .. was.len - 2]) |x, y| try std.testing.expectEqualStrings(x.name, y.name);
                const last = got[got.len - 2 ..];
                try std.testing.expectEqualStrings(if (takes) "_topk_finish" else was[was.len - 2].name, last[0].name);
                try std.testing.expectEqualStrings(was[was.len - 1].name, last[1].name);
                if (twice) for (was[was.len - 2 ..], got[was.len - 2 ..][0..2]) |x, y| try std.testing.expectEqualStrings(x.name, y.name);
                try std.testing.expectEqual(n0 + @as(usize, if (twice) 5 else @intFromBool(takes)), F.n);
                try std.testing.expectEqual(@as(usize, if (twice) 4 else 0), F.fills);
                if (!takes) continue;
                const mr: usize = if (plan) |x| x.end - x.first else rows;
                var topks: usize = 0;
                for (F.ops[0..F.n]) |x| if (x.f == 0x400) {
                    topks += 1;
                    try std.testing.expectEqual(mr, x.rows);
                };
                try std.testing.expectEqual(@as(usize, 1), topks);
            };
            rd.own = own;
            // TF_DS_INDEX_DEC on the split round: aux.index_dec by this rank's rows, not the round's; the pool's layer never
            for ([_]index_rows.Mode{ .split, .check }) |dec| {
                var l: tri.Log = .{ .gpa = gpa, .hash_hook = F.variant };
                defer l.deinit();
                const dec_aux: tri_aux.Aux = .{ .topk_i64_tiles = aux.topk_i64_tiles, .index_dec = @as(gpu.Function, undefined), .index_dec_rows = 4 };
                F.log = &l;
                F.n = 0;
                F.gathers = 0;
                e.t = .{ .log = &l, .aux = &dec_aux };
                e.round_index = .split;
                e.index_dec = dec;
                rd.own = own;
                rd.has_cand = false;
                rd.has_cblk = li == 2;
                try std.testing.expectEqual(@as(usize, 512), try indexIds(&e, &rd, &cs, li, li, nb));
                const takes = li != 2 and mine >= 4;
                const twice = takes and dec == .check;
                const got = l.items.items;
                try std.testing.expectEqual(half.len * (if (twice) @as(usize, 2) else 1), got.len);
                const last = got[got.len - half.len ..];
                for (half, last, 0..) |x, y, j| try std.testing.expectEqualStrings(if (j == 0 and takes) "aux.index_dec" else x.name, y.name);
                if (twice) for (half, got[0..half.len]) |x, y| try std.testing.expectEqualStrings(x.name, y.name);
                try std.testing.expectEqual(@as(usize, 1), F.gathers);
                // check: each run's ids kept, and the source's pool
                const copies: usize = if (!twice) 0 else if (li == 1) 4 else 2;
                try std.testing.expectEqual(ns[1] * (if (twice) @as(usize, 2) else 1) + copies, F.n);
                if (!takes) continue;
                const at = l.hipArgs(tri_aux.DecIndexArgs, got.len - half.len);
                try std.testing.expectEqual(@as(i32, @intCast(mine)), at.rows);
                try std.testing.expectEqual(rd.iq4 + own.first * 32 * 128 * 2, at.q);
                try std.testing.expectEqual(rd.iw + own.first * 32 * 2, at.w);
                try std.testing.expectEqual(if (li == 0) rd.ownG(.cbase2) else rd.ownG(.cbase1), at.base);
                try std.testing.expectEqual(if (li == 0) rd.ownG(.vis2) else rd.ownG(.vis1), at.vis);
            }
            // with both checks on, the full reference is Triton's whatever its rows, then this rank's rows as above
            var l: tri.Log = .{ .gpa = gpa, .hash_hook = F.variant };
            defer l.deinit();
            const dec_aux: tri_aux.Aux = .{ .topk_i64_tiles = aux.topk_i64_tiles, .index_dec = @as(gpu.Function, undefined), .index_dec_rows = 4 };
            F.log = &l;
            F.n = 0;
            e.t = .{ .log = &l, .aux = &dec_aux };
            e.round_index = .check;
            e.index_dec = .check;
            rd.own = own;
            rd.has_cblk = li == 2;
            _ = try indexIds(&e, &rd, &cs, li, li, nb);
            for (full, l.items.items[0..full.len]) |x, y| try std.testing.expect(std.mem.eql(u8, x.name, y.name) and x.grid[0] == y.grid[0]);
            var hip: usize = 0;
            for (l.items.items) |x| hip += @intFromBool(std.mem.eql(u8, x.name, "aux.index_dec"));
            try std.testing.expectEqual(@as(usize, @intFromBool(li != 2 and mine >= 4)), hip);
            e.index_dec = .off;
        }
    };
}

test "TF_DS_INDEX_SPLIT_KEYS: one answer for both ranks from the rows and bucket, only where the rows split" {
    var c: @import("config.zig").Config = undefined;
    c.candidate_blocks = 2048;
    c.candidate_block = 8;
    var cm: coll.Coll = undefined;
    var e: Engine = undefined;
    e.c = &c;
    e.comm = &cm;
    e.round_rows = max_rows;
    for ([_]index_rows.Mode{ .off, .split, .check }) |rows_mode| for ([_]index_rows.Mode{ .off, .split, .check }) |mode| for (1..max_rows + 1) |rows| {
        e.round_index = rows_mode;
        e.split_keys = mode;
        for ([_]usize{ 1024, 65536, 131072, 262144, 300000, 524288, 1048527, 1048576 }) |bucket| {
            const on = rows_mode != .off and mode != .off and rows >= 3 and rows <= 16 and (bucket == 262144 or bucket == 524288);
            for (0..2) |rank| {
                cm.rank = @intCast(rank);
                try std.testing.expectEqual(on, keysOn(&e, try indexSplit(&e, rows, bucket), rows, bucket));
            }
        }
    };
}

test "TF_DS_INDEX_SPLIT_KEYS: the key glue of a long and a short stream, on both ranks; the rest of the glue stays" {
    const total = (glue_n + own_glue.len + key_glue_n) * max_rows;
    var rd: Round = undefined;
    rd.glue = 0x10000;
    const R = 5;
    const base = [R]i64{ 0, 0, 0, 262144, 262144 };
    const vis = [R]i64{ 139000, 139000, 139001, 50, 51 };
    for (0..2) |rank| {
        var hg: [total]i64 = undefined;
        for (&hg, 0..) |*x, i| x.* = @intCast(i);
        @memcpy(hg[@as(usize, @backingInt(Glue.cbase2)) * max_rows ..][0..R], &base);
        @memcpy(hg[@as(usize, @backingInt(Glue.vis2)) * max_rows ..][0..R], &vis);
        const was = hg;
        setKeyGlue(&hg, R, rank);
        const n = (glue_n + own_glue.len) * max_rows;
        try std.testing.expectEqualSlices(i64, was[0..n], hg[0..n]);
        // the long stream's rows share the cut of its deepest; the short one is under a tile: rank 1 has none of it
        const cut = 69504; // 139,001 / 2 up to a tile edge
        const want = [3][R]i64{
            if (rank == 0) base else .{ cut, cut, cut, 262144 + 64, 262144 + 64 },
            if (rank == 0) .{ cut, cut, cut, 50, 51 } else .{ 139000 - cut, 139000 - cut, 139001 - cut, 0, 0 },
            .{ cut, cut, cut, 64, 64 },
        };
        for ([_]KeyGlue{ .base, .vis, .cut }, want) |k, x| {
            const at = (rd.keyG(k) - rd.glue) / 8;
            try std.testing.expect(rd.keyG(k) % 16 == 0 and at >= n and at + max_rows <= total);
            try std.testing.expectEqualSlices(i64, &x, hg[at..][0..R]);
        }
    }
}

test "TF_DS_INDEX_SPLIT_KEYS: a layer scores half as wide for every row, gathers the best keys in place and merges them" {
    if (gpu.backend != .hip) return error.SkipZigTest; // the fake runtime below is HIP's
    const F = struct {
        const Gather = struct { site: coll.Site, send: u64, recv: u64, bytes: usize, at: usize };
        var log: *tri.Log = undefined;
        var gathers: [4]Gather = undefined;
        var n: usize = 0;
        var fail_launch = false;
        var fail_gather = false;
        var driver: gpu.Driver = undefined;
        fn launch(_: gpu.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: gpu.abi.Stream, _: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
            return 0;
        }
        fn before(_: gpu.Function, _: gpu.Config, _: *const gpu.Args) gpu.Error!void {
            if (fail_launch) return error.OutOfDeviceMemory;
        }
        fn gather(_: *anyopaque, _: gpu.Stream, s: coll.Site, a: u64, b: u64, len: usize) coll.Error!void {
            gathers[n] = .{ .site = s, .send = a, .recv = b, .bytes = len, .at = log.items.items.len };
            n += 1;
            if (fail_gather) return error.PeerLost;
        }
        fn variant(_: []const u8, _: []const gpu.aot.Arg, _: []const gpu.aot.Const) ?[]const u8 {
            return "5c6113a3773f4480b662656be757dcdbcf95c7cc730de6613c88ab4b08b0d560"; // one the side table has
        }
        fn abort(_: *anyopaque, _: coll.Reason) void {}
        fn close(_: *anyopaque) void {}
        fn ptrOf(x: tri.Log.Kept, name: []const u8) u64 {
            for (x.args) |a| if (std.mem.eql(u8, a.name, name)) return a.value.ptr.addr;
            unreachable;
        }
    };
    const saved = gpu.launch.before;
    defer gpu.launch.before = saved;
    gpu.launch.before = F.before;
    F.driver.api.hipModuleLaunchKernel = F.launch;
    const d = &F.driver;
    const gpa = std.testing.allocator;
    var c: @import("config.zig").Config = undefined;
    c.index_heads = 32;
    c.index_head_dim = 128;
    c.index_topk = 512;
    c.candidate_source = 1;
    c.candidate_blocks = 2048;
    c.candidate_block = 8;
    var layers: [3]weights.Layer = undefined;
    for (&layers, [_]u8{ 2, 1, 1 }) |*lay, ratio| {
        lay.ratio = ratio;
        lay.idx_wq_b = @as(weights.Linear, undefined);
    }
    var w: weights.Weights = undefined;
    w.layers = &layers;
    var o: ops_mod.Ops = undefined;
    inline for (.{ "block_max", "topk_indices", "pool_pick", "topk_i64", "copy16", "strided" }) |name| @field(o, name) = .{ .d = d, .handle = @ptrFromInt(0x100) };
    var cs: Caches = undefined;
    cs.idx_codes = @splat(0x7000_0000);
    cs.idx_scales = @splat(0x7000_0000);
    const f: gpu.Function = undefined; // (a logging Tri launches nothing)
    const aux: tri_aux.Aux = .{ .topk_i64_tiles = f, .topk_keys_tiles = f, .topk_merge = f };
    const dec_aux: tri_aux.Aux = .{ .topk_i64_tiles = f, .topk_keys_tiles = f, .topk_merge = f, .index_dec = f, .index_dec_rows = 3 };
    const vt: coll.Coll.VTable = .{ .all_gather = F.gather, .abort = F.abort, .close = F.close };
    var fk: u8 = 0;
    var rd: Round = undefined;
    var next: u64 = 1 << 40;
    inline for (.{ "glue", "iq4", "iw", "keys", "score", "cand", "bmax", "pidx", "cblk", "cidx", "cidx_ref", "dec_ref", "tile_ref", "ktop", "tmax", "kbest" }) |name| {
        @field(rd, name) = next;
        next += 1 << 30;
    }
    rd.pbufs = .{ .tpos = next, .cand = next + (1 << 30), .every = next + (2 << 30) };
    // (the last two are context caps: past 262,144 keys a row, by rows)
    for ([_]usize{ 262144, 524288, 1048527, 1048576 }) |bucket| for (2..default_rows + 1) |rows| for (0..2) |rank| {
        const by = rows >= 3 and bucket <= 524288;
        const cm: coll.Coll = .{ .ptr = &fk, .vtable = &vt, .rank = @intCast(rank), .world = 2, .capturable = true };
        var e: Engine = undefined;
        e.s = .{ .d = d, .handle = null };
        e.d = d;
        e.comm = &cm;
        e.ops = &o;
        e.c = &c;
        e.w = &w;
        e.round_rows = default_rows;
        e.round_index = .split;
        e.index_dec = .off;
        e.tile_select = .off;
        rd.r = rows;
        rd.own = try indexSplit(&e, rows, bucket);
        for (0..layers.len) |li| {
            const nb = bucket / layers[li].ratio;
            // off, 1, check, then 1 and check with INDEX_DEC=1
            var logs: [5]tri.Log = undefined;
            var gathers: [5]F.Gather = undefined;
            for (&logs, &gathers, [_]index_rows.Mode{ .off, .split, .check, .split, .check }, 0..) |*l, *g, mode, i| {
                l.* = .{ .gpa = gpa, .hash_hook = F.variant };
                F.log = l;
                F.n = 0;
                e.t = .{ .log = l, .aux = if (i < 3) &aux else &dec_aux };
                e.index_dec = if (i < 3) .off else .split;
                e.split_keys = mode;
                rd.by_keys = keysOn(&e, rd.own, rows, bucket);
                try std.testing.expectEqual(mode != .off and by, rd.by_keys);
                rd.has_cand = false;
                rd.has_cblk = li == 2;
                try std.testing.expectEqual(@as(usize, 512), try indexIds(&e, &rd, &cs, li, li, nb));
                try std.testing.expectEqual(@as(usize, 1), F.n); // one gather either way
                g.* = F.gathers[0];
            }
            defer for (&logs) |*l| l.deinit();
            e.index_dec = .off;
            const was = logs[0].items.items;
            if (li != 0 or !by) {
                // the row split, launch for launch
                for (logs[1..3], gathers[1..3]) |*l, g| {
                    try std.testing.expectEqualDeep(was, l.items.items);
                    try std.testing.expectEqualDeep(gathers[0], g);
                }
                continue;
            }
            const n = index_keys.width(nb);
            for ([_]usize{ 1, 2, 3, 4 }) |i| {
                const all = logs[i].items.items;
                // check: the row split's launches come first, both ranks' (three each)
                const check = i % 2 == 0;
                try std.testing.expectEqual(@as(usize, if (check) 10 else 4), all.len);
                if (check) for (0..2) |of| {
                    // the kernels and rows that rank launches with the switch off
                    var l: tri.Log = .{ .gpa = gpa, .hash_hook = F.variant };
                    defer l.deinit();
                    var its = cm;
                    its.rank = @intCast(of);
                    var off = e;
                    off.comm = &its;
                    off.t = .{ .log = &l, .aux = if (i < 3) &aux else &dec_aux };
                    off.index_dec = if (i < 3) .off else .split;
                    off.split_keys = .off;
                    F.log = &l;
                    F.n = 0;
                    const own = rd.own;
                    defer rd.own = own;
                    rd.own = try indexSplit(&off, rows, bucket);
                    rd.by_keys = false;
                    defer rd.by_keys = true;
                    _ = try indexIds(&off, &rd, &cs, li, li, nb);
                    const n_of = rd.own.?.end - rd.own.?.first;
                    const by_dec = i > 2 and n_of >= 3;
                    const at = [2]u64{ if (of == 0) rd.g(.cbase2) else rd.refGlue(&e, 0), if (of == 0) rd.g(.vis2) else rd.refGlue(&e, 1) };
                    try std.testing.expect(at[0] % 16 == 0 and at[1] % 16 == 0);
                    try std.testing.expectEqualStrings(if (by_dec) "aux.index_dec" else "_index_score", l.items.items[0].name);
                    try std.testing.expectEqual(@as(usize, 3), l.items.items.len);
                    for (l.items.items, all[3 * of ..][0..3]) |x, y| {
                        try std.testing.expectEqualStrings(x.name, y.name);
                        try std.testing.expectEqualDeep(x.consts, y.consts);
                        try std.testing.expectEqual(x.grid, y.grid);
                    }
                    if (by_dec) {
                        var x = l.hipArgs(tri_aux.DecIndexArgs, 0);
                        x.base = at[0];
                        x.vis = at[1];
                        x.cand = at[1]; // (this and cblk: unread without a pool, set to vis)
                        x.cblk = at[1];
                        try std.testing.expectEqual(x, logs[i].hipArgs(tri_aux.DecIndexArgs, 3 * of));
                    } else {
                        const y = all[3 * of];
                        try std.testing.expect(F.ptrOf(y, "KB") == at[0] and F.ptrOf(y, "VIS") == at[1]);
                        try std.testing.expectEqual(F.ptrOf(l.items.items[0], "Q"), F.ptrOf(y, "Q"));
                    }
                };
                const got = all[all.len - 4 ..];
                try std.testing.expectEqualStrings(if (i > 2) "aux.index_dec" else "_index_score", got[0].name);
                try std.testing.expectEqualStrings("aux.topk_keys_tiles", got[2].name);
                try std.testing.expectEqualStrings("aux.topk_merge", got[3].name);
                const g = gathers[i];
                try std.testing.expectEqual(all.len - 1, g.at); // between the best keys and the merge
                try std.testing.expect(g.site.phase == .round_index_keys and g.site.layer == li);
                try std.testing.expectEqual(rows * 512 * 8, g.bytes);
                try std.testing.expect(g.recv == rd.kbest and g.send == rd.kbest + rank * g.bytes);
                const best = logs[i].hipArgs(tri_aux.TopkTilesArgs, all.len - 2);
                try std.testing.expectEqual(tri_aux.TopkTilesArgs{ .keys = rd.keys, .tpos = rd.pbufs.tpos, .vis = 0, .out = g.send, .ks = @intCast(n), .rows = @intCast(rows), .n = @intCast(n), .k = 512 }, best);
                const merge = logs[i].hipArgs(tri_aux.TopkMergeArgs, all.len - 1);
                try std.testing.expectEqual(tri_aux.TopkMergeArgs{ .lo = rd.kbest, .hi = rd.kbest + g.bytes, .cut = rd.keyG(.cut), .vis = rd.g(.vis2), .out = rd.cidx, .rows = @intCast(rows), .k = 512 }, merge);
            }
            // the scores: every row, half the keys, this rank's bases and visible counts, the full selection's variant
            const score = logs[1].items.items[0];
            const full = logs[2].items.items[0];
            try std.testing.expectEqualDeep(full.consts, score.consts);
            try std.testing.expectEqual([3]u32{ @intCast(rows), @intCast(n / 64), 1 }, score.grid);
            for (full.args, score.args) |x, y| switch (x.value) {
                .ptr => |q| try std.testing.expect(std.mem.eql(u8, q.ty, y.value.ptr.ty) and y.value.ptr.addr % 16 == 0),
                // Triton has a variant of its own for a count off a multiple of 16, with other bits
                .i32 => |v| try std.testing.expectEqual(@mod(v, 16) == 0, @mod(y.value.i32, 16) == 0),
                else => {},
            };
            try std.testing.expect(F.ptrOf(full, "VIS") == rd.g(.vis2) and F.ptrOf(full, "KB") == rd.g(.cbase2));
            try std.testing.expect(F.ptrOf(score, "VIS") == rd.keyG(.vis) and F.ptrOf(score, "KB") == rd.keyG(.base));
            const dec = logs[3].hipArgs(tri_aux.DecIndexArgs, 0);
            try std.testing.expect(dec.rows == rows and dec.n == n and dec.vis == rd.keyG(.vis) and dec.base == rd.keyG(.base) and dec.q == rd.iq4);
            // a failed launch before the exchange (the tiles' top-k is the driver's here): the error, no gather, as the
            // row split; a failed gather: no merge
            for ([_]index_rows.Mode{ .off, .split }) |mode| {
                e.split_keys = mode;
                rd.by_keys = mode != .off;
                e.tile_select = .split;
                defer e.tile_select = .off;
                for ([_]bool{ true, false }) |launch| {
                    const takes = (if (mode == .off) nb else n) >= 2048 * 64;
                    if (launch and !takes) continue; // (no driver launch in this selection)
                    var l: tri.Log = .{ .gpa = gpa };
                    defer l.deinit();
                    F.log = &l;
                    F.n = 0;
                    F.fail_launch = launch;
                    F.fail_gather = !launch;
                    defer F.fail_launch = false;
                    defer F.fail_gather = false;
                    e.t = .{ .log = &l, .aux = &aux };
                    const r = indexIds(&e, &rd, &cs, li, li, nb);
                    if (launch) {
                        try std.testing.expectError(error.OutOfDeviceMemory, r);
                        try std.testing.expectEqual(@as(usize, 0), F.n);
                    } else {
                        try std.testing.expectError(error.PeerLost, r);
                        try std.testing.expectEqual(l.items.items.len, F.gathers[0].at);
                    }
                }
            }
        }
    };
}

test "TF_DS_INDEX_SPLIT_KEYS: a replayed graph's second round reads its own streams' key glue, nothing of the first's" {
    if (gpu.backend != .hip) return error.SkipZigTest; // the fake runtime below is HIP's
    const abi = gpu.abi;
    const F = struct {
        fn capturing(_: abi.Stream, out: *abi.CaptureStatus) callconv(.c) abi.Result {
            out.* = .none;
            return 0;
        }
        fn copy(dst: ?*anyopaque, src: ?*anyopaque, n: usize, _: abi.Stream) callconv(.c) abi.Result {
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
            return 0;
        }
        fn record(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
        fn query(_: abi.Event) callconv(.c) abi.Result {
            return 0;
        }
    };
    const cap = 1048527;
    var driver: gpu.Driver = undefined;
    driver.api.hipStreamIsCapturing = F.capturing;
    driver.api.hipMemcpyHtoDAsync = F.copy;
    driver.api.hipEventRecord = F.record;
    driver.api.hipEventQuery = F.query;
    var pinned: [32 << 10]u8 align(16) = undefined;
    var st: gpu.Staging = .{ .d = &driver, .ring = .{ .d = &driver, .bytes = &pinned }, .events = undefined };
    for (&st.events, &st.free_events, 0..) |*ev, *free, i| {
        ev.* = .{ .d = &driver, .handle = null };
        free.* = i;
    }
    st.free_len = st.events.len;
    var c: @import("config.zig").Config = undefined;
    c.window = 128;
    c.candidate_blocks = 2048;
    c.candidate_block = 8;
    var e: Engine = undefined;
    e.d = &driver;
    e.s = .{ .d = &driver, .handle = null };
    e.staging = &st;
    e.c = &c;
    e.round_rows = max_rows;
    e.round_index = .split;
    e.split_keys = .split;
    const ids = [_]i64{ 1, 2, 3, 4, 5 };
    // the same 5 rows and 512K bucket: a long stream then a short one; then another long one behind another short one.
    // Between them a 2-row round, whose glue (split by rows) is shorter
    const first: Rows = .{ .ids = &ids, .pos = &.{ 400000, 400001, 400002, 60, 61 }, .slots = &.{ 0, 0, 0, 1, 1 }, .bases = &.{ 0, 0, 0, 524288, 524288 }, .ends = &.{ 524288, 524288, 524288, 532480, 532480 } };
    const between: Rows = .{ .ids = ids[0..2], .pos = &.{ 300000, 300001 }, .end = 524288 };
    const second: Rows = .{ .ids = &ids, .pos = &.{ 2000, 2001, 300007, 300008, 300009 }, .slots = &.{ 3, 3, 2, 2, 2 }, .bases = &.{ 532480, 532480, 8192, 8192, 8192 }, .ends = &.{ 540672, 540672, 532480, 532480, 532480 } };
    const Set = struct {
        fn round(x: *const Engine, rd: *Round, rows: Rows) !void {
            var deepest: usize = 0;
            for (rows.pos) |p| deepest = @max(deepest, @as(usize, @intCast(p)) + 1);
            rd.r = rows.ids.len;
            rd.bucket = bucketFor(deepest, cap);
            rd.own = try indexSplit(x, rd.r, rd.bucket);
            rd.by_keys = keysOn(x, rd.own, rd.r, rd.bucket);
            try setGlue(x, rd, rows);
        }
    };
    const total = (glue_n + own_glue.len + key_glue_n) * max_rows;
    for (0..2) |rank| {
        var cm: coll.Coll = undefined;
        cm.rank = @intCast(rank);
        e.comm = &cm;
        var used: [total]i64 align(16) = @splat(-7);
        var fresh: [total]i64 align(16) = @splat(-9);
        var in: [5 * evenRows(max_rows)]i64 align(16) = undefined;
        var rd: Round = undefined;
        rd.glue = @intFromPtr(&used);
        rd.inputs = @intFromPtr(&in);
        try Set.round(&e, &rd, first);
        try std.testing.expect(rd.by_keys);
        const key = .{ rd.r, rd.bucket };
        const at = .{ rd.keyG(.base), rd.keyG(.vis), rd.keyG(.cut) };
        const was = used;
        try Set.round(&e, &rd, between);
        try std.testing.expect(rd.own != null and !rd.by_keys);
        try Set.round(&e, &rd, second);
        // the same graph (Graphs.Key) and addresses, other values
        try std.testing.expect(rd.by_keys);
        try std.testing.expectEqual(key, .{ rd.r, rd.bucket });
        try std.testing.expectEqual(at, .{ rd.keyG(.base), rd.keyG(.vis), rd.keyG(.cut) });
        const keys = (glue_n + own_glue.len) * max_rows;
        const cut = 75008; // 150,005 / 2 up to a tile edge
        const short = 512; // 1,001 / 2 up to a tile edge
        const cb = [5]i64{ 266240, 266240, 4096, 4096, 4096 };
        const vis = [5]i64{ 1000, 1001, 150004, 150004, 150005 };
        const cuts = [5]i64{ short, short, cut, cut, cut };
        for (0..5) |r| {
            const o: i64 = if (rank == 0) 0 else cuts[r];
            try std.testing.expectEqual(cb[r] + o, used[keys + r]);
            try std.testing.expectEqual(if (rank == 0) cuts[r] else vis[r] - cuts[r], used[keys + max_rows + r]);
            try std.testing.expectEqual(cuts[r], used[keys + 2 * max_rows + r]);
            try std.testing.expect(was[keys + 2 * max_rows + r] != cuts[r]);
        }
        // every glue row is written: what a round on untouched memory has
        rd.glue = @intFromPtr(&fresh);
        try Set.round(&e, &rd, second);
        try std.testing.expectEqualSlices(i64, &fresh, &used);
        try std.testing.expect(std.mem.indexOfScalar(i64, &fresh, -9) == null);
    }
}

test "TF_DS_ROUND_ENGRAM_ROWS: the rows exchange from 2 rows on, its own rows read straight into the gather" {
    const li = 1;
    var c: @import("config.zig").Config = undefined;
    c.engram_layers = .{};
    c.engram_layers.items[0] = li;
    c.engram_layers.len = 1;
    var layers: [2]weights.Layer = undefined;
    layers[li].engram_wkv = .{ .words = 0x1000, .suh = 0x2000, .svh = 0x3000, .k = 3072, .n = 25600, .k2 = 12 };
    var w: weights.Weights = undefined;
    w.layers = &layers;
    var e: Engine = undefined;
    e.c = &c;
    e.w = &w;
    e.round_rows = default_rows;
    var rd: Round = undefined;
    rd.e_in = 0x10000;
    rd.ekg = 0x20000;
    rd.ekv_ref = 0x30000;
    var cm: coll.Coll = undefined;
    e.comm = &cm;
    for ([_]index_rows.Mode{ .off, .split, .check }) |mode| for (0..2) |rank| for (1..default_rows + 1) |rows| {
        e.round_engram = mode;
        cm.rank = @intCast(rank);
        rd.r = rows;
        const on = mode != .off and rows >= 2;
        try std.testing.expectEqual(on, engramRowsOn(&e, rows));
        const at = if (on) rd.ekg + rank * rows * 3072 * 2 else rd.e_in;
        try std.testing.expectEqual(at, try rd.engramIn(&e, li, 3072));
    };
    try std.testing.expectEqual(rd.ekv_ref + default_rows * 25600 * 2, try rd.ekvRef(&e, li, 1));
    // the rank's own half of the words, which the prefetch before the layer touches
    const whole = linearBytes(layers[li].engram_wkv.?);
    try std.testing.expectEqual([2]u64{ whole[0], whole[1] / 2 }, prompt.halfWords(layers[li].engram_wkv.?, 0));
    try std.testing.expectEqual([2]u64{ whole[0] + whole[1] / 2, whole[1] / 2 }, prompt.halfWords(layers[li].engram_wkv.?, 1));
}

/// Two ranks' Engram layer on host memory: each rank's launches and gathers are recorded as its calls make them, then run
/// in lockstep by stand-ins of the kernels that read and write exactly the arguments' addresses. A begun gather leaves
/// the peer's block of recv poisoned until its end.
const EngramSim = struct {
    const Op = union(enum) {
        kernel: struct { f: usize, y: u32, args: gpu.Args },
        begin: struct { site: coll.Site, send: u64, recv: u64, bytes: usize },
        end,
        end_add: struct { own: u64, out: u64, count: usize },
        end_rows: struct { own: u64, out: u64, rows: usize, row_bytes: usize },
    };
    const rot = 0x100;
    const lin = 0x200;
    const add = 0x300;
    const copy = 0x400;
    const strided = 0x500;
    var ops: [2]std.ArrayList(Op) = .{ .empty, .empty };
    var rank: usize = 0;
    var fold = false;
    var wire: usize = 0; // a rank's bytes sent
    var aborts: usize = 0;
    var driver: gpu.Driver = undefined;

    fn accept(_: gpu.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: gpu.abi.Stream, _: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
        return 0;
    }
    fn push(o: Op) void {
        ops[rank].append(std.testing.allocator, o) catch @panic("out of memory");
    }
    fn launch(f: gpu.Function, cfg: gpu.launch.Config, a: *const gpu.Args) gpu.Error!void {
        push(.{ .kernel = .{ .f = @intFromPtr(f.handle.?), .y = cfg.grid.y, .args = a.* } });
    }
    fn begin(_: *anyopaque, _: gpu.Stream, s: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!void {
        push(.{ .begin = .{ .site = s, .send = send, .recv = recv, .bytes = bytes } });
    }
    fn end(_: *anyopaque, _: gpu.Stream) coll.Error!void {
        push(.end);
    }
    fn gather(p: *anyopaque, s: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!void {
        try begin(p, s, site, send, recv, bytes);
        try end(p, s);
    }
    fn endAdd(_: *anyopaque, _: gpu.Stream, own: u64, out: u64, count: usize) coll.Error!bool {
        if (fold) push(.{ .end_add = .{ .own = own, .out = out, .count = count } });
        return fold;
    }
    fn endRows(_: *anyopaque, _: gpu.Stream, own: u64, out: u64, rows: usize, row_bytes: usize) coll.Error!bool {
        if (fold) push(.{ .end_rows = .{ .own = own, .out = out, .rows = rows, .row_bytes = row_bytes } });
        return fold;
    }
    fn abort(_: *anyopaque, _: coll.Reason) void {
        aborts += 1;
    }
    fn close(_: *anyopaque) void {}
    const vt: coll.Coll.VTable = .{ .all_gather = gather, .abort = abort, .close = close, .gather_begin = begin, .gather_end = end, .gather_end_add2_bf16 = endAdd, .gather_end_head_rows = endRows };

    fn at(comptime T: type, p: u64) [*]T {
        return @ptrFromInt(p);
    }
    fn arg(comptime T: type, a: *const gpu.Args) *align(8) const T {
        return @ptrCast(@alignCast(&a.storage));
    }
    fn addRows(a: [*]const f32, b: [*]const f32, out: [*]u16, n: usize) void {
        for (0..n) |i| {
            const u: u32 = @bitCast(a[i] + b[i]);
            out[i] = @truncate((u +% 0x7fff +% (u >> 16 & 1)) >> 16); // (finite values: nearest, ties to even)
        }
    }
    /// A kernel's stand-in: an output depends on every input it should, and on its own column block's words alone.
    fn kernel(f: usize, a: *const gpu.Args) !void {
        switch (f) {
            rot => {
                const g = arg(exl3_linear.RArgs, a);
                for (g.l[0..@intCast(g.n)]) |l| for (0..@intCast(g.M)) |r| for (0..@intCast(l.K)) |k| {
                    at(u16, l.xh)[r * @as(usize, @intCast(l.K)) + k] = (at(u16, l.x)[r * @as(usize, @intCast(l.ldx)) + k] ^ at(u16, l.suh)[k]) *% 0x6255;
                };
            },
            lin => {
                const g = arg(exl3_linear.GArgs, a);
                for (g.l[0..@intCast(g.n)]) |l| {
                    try std.testing.expect(l.SK == 1 and l.counters != 0);
                    const n: usize = @intCast(l.N);
                    const words: usize = @intCast(l.stride_nb);
                    for (0..@intCast(g.M)) |r| {
                        const row = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(at(u16, l.xh)[r * @as(usize, @intCast(l.ldx)) ..][0..@intCast(l.K)]));
                        for (0..n / 128) |nb| {
                            const t = at(u32, l.T)[nb * words ..][0..words];
                            const tile = std.hash.Wyhash.hash(row, std.mem.sliceAsBytes(t[0..16])) ^ std.hash.Wyhash.hash(row, std.mem.sliceAsBytes(t[words - 16 ..]));
                            for (0..128) |j| {
                                const h = (tile +% at(u16, l.svh)[nb * 128 + j]) *% (0x9e3779b97f4a7c15 +% 2 * j);
                                const v: f32 = @floatFromInt(@as(i32, @truncate(@as(i64, @bitCast(h)) >> 32)));
                                at(f32, l.y)[r * @as(usize, @intCast(l.ldy)) + nb * 128 + j] = std.math.ldexp(v, -@as(i32, @intCast(h & 31)));
                            }
                        }
                    }
                }
            },
            add => {
                const g = arg([4]u64, a);
                addRows(at(f32, g[0]), at(f32, g[1]), at(u16, g[2]), g[3]);
            },
            else => return error.UnexpectedKernel,
        }
    }

    /// Both ranks' recorded work: each up to a gather's end, then the two ends.
    fn run() !void {
        const gpa = std.testing.allocator;
        defer for (&ops) |*l| l.clearRetainingCapacity();
        var i: [2]usize = .{ 0, 0 };
        wire = 0;
        while (true) {
            var sent: [2][]u8 = undefined;
            var begun: [2]@FieldType(Op, "begin") = undefined;
            var n: usize = 0;
            defer for (sent[0..n]) |s| gpa.free(s);
            for (0..2) |k| {
                var open = false;
                while (i[k] < ops[k].items.len) : (i[k] += 1) switch (ops[k].items[i[k]]) {
                    .kernel => |x| if (x.f == copy) {
                        // copy_rows16: (src, src stride, dst, dst stride, words of 16 bytes), a row a grid y
                        const g = arg([5]u64, &x.args);
                        for (0..x.y) |r| @memcpy(at(u8, g[2] + r * g[3] * 16)[0 .. g[4] * 16], at(u8, g[0] + r * g[1] * 16)[0 .. g[4] * 16]);
                    } else try kernel(x.f, &x.args),
                    .begin => |b| {
                        try std.testing.expect(!open);
                        open = true;
                        begun[k] = b;
                        sent[k] = try gpa.dupe(u8, at(u8, b.send)[0..b.bytes]);
                        n = k + 1;
                        if (k == 0) wire += b.bytes;
                        @memcpy(at(u8, b.recv + k * b.bytes)[0..b.bytes], sent[k]);
                        @memset(at(u8, b.recv + (1 - k) * b.bytes)[0..b.bytes], 0xa5);
                    },
                    else => break,
                };
                try std.testing.expectEqual(open, i[k] < ops[k].items.len);
            }
            if (i[0] == ops[0].items.len) return std.testing.expectEqual(ops[1].items.len, i[1]);
            try std.testing.expect(i[1] < ops[1].items.len);
            // the two ranks at one site with one size
            try std.testing.expect(std.meta.eql(begun[0].site, begun[1].site) and begun[0].bytes == begun[1].bytes);
            for (0..2) |k| {
                const peer = sent[1 - k];
                switch (ops[k].items[i[k]]) {
                    .end => @memcpy(at(u8, begun[k].recv + (1 - k) * peer.len)[0..peer.len], peer),
                    .end_add => |x| {
                        try std.testing.expectEqual(peer.len, x.count * 4);
                        const p = @intFromPtr(peer.ptr);
                        const buf = try gpa.alloc(f32, x.count);
                        defer gpa.free(buf);
                        @memcpy(std.mem.sliceAsBytes(buf), at(u8, p)[0..peer.len]);
                        if (k == 0) addRows(at(f32, x.own), buf.ptr, at(u16, x.out), x.count) else addRows(buf.ptr, at(f32, x.own), at(u16, x.out), x.count);
                    },
                    .end_rows => |x| {
                        try std.testing.expect(peer.len == x.rows * x.row_bytes and x.row_bytes % 16 == 0 and (x.own | x.out) % 16 == 0);
                        for (0..x.rows) |r| for (0..2) |q| {
                            const from = if (q == k) at(u8, x.own)[0..peer.len] else peer;
                            @memcpy(at(u8, x.out + (2 * r + q) * x.row_bytes)[0..x.row_bytes], from[r * x.row_bytes ..][0..x.row_bytes]);
                        };
                    },
                    else => unreachable,
                }
                i[k] += 1;
            }
        }
    }
};

test "TF_DS_ROUND_ENGRAM_ROWS: both ranks' rows exchange gives the projections' gather's bytes at 2 to 16 rows" {
    if (gpu.backend != .hip) return error.SkipZigTest; // the kernels' stand-ins hook HIP launches
    const S = EngramSim;
    const saved = gpu.launch.before;
    defer gpu.launch.before = saved;
    gpu.launch.before = S.launch;
    defer for (&S.ops) |*l| {
        l.deinit(std.testing.allocator);
        l.* = .empty;
    };
    S.driver.api.hipModuleLaunchKernel = S.accept;
    const d = &S.driver;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var rng = std.Random.DefaultPrng.init(20261223);
    const li = 1;
    const K = 1024;
    const N = 8192;
    const k2 = 12;
    const R = default_rows;
    var c: @import("config.zig").Config = undefined;
    c.engram_layers = .{};
    c.engram_layers.items[0] = li;
    c.engram_layers.len = 1;
    var kernels: exl3_linear.Kernels = .{ .module = undefined, .rot_many = .{ .d = d, .handle = @ptrFromInt(S.rot) }, .kit_owned = true };
    kernels.glinear[k2][exl3_linear.codebook_mul1][1] = .{ .d = d, .handle = @ptrFromInt(S.lin) };
    var o: ops_mod.Ops = undefined;
    o.add2_bf16 = .{ .d = d, .handle = @ptrFromInt(S.add) };
    o.copy16 = .{ .d = d, .handle = @ptrFromInt(S.copy) };
    o.strided = .{ .d = d, .handle = @ptrFromInt(S.strided) };
    var fk: u8 = 0;
    const guard = 4096;
    const canary: u8 = 0x5c;
    var layers: [2][2]weights.Layer = undefined;
    var ws: [2]weights.Weights = undefined;
    var comms: [2]coll.Coll = undefined;
    var e: [2]Engine = undefined;
    var rd: [2]Round = undefined;
    const ch = try a.alloc(Chunk, 2);
    var ekg: [2][]u8 = undefined;
    var ins: [2][]u8 = undefined;
    for (0..2) |k| {
        // the rank's K slice of the layer: every byte its own
        const st = exl3_linear.strides(.{ .words = 0, .suh = 0, .svh = 0, .k = K, .n = N, .k2 = k2 });
        const words = try a.alignedAlloc(u8, .fromByteUnits(256), N / 128 * @as(usize, @intCast(st[1])) * 4);
        const suh = try a.alignedAlloc(u8, .fromByteUnits(256), K * 2);
        const svh = try a.alignedAlloc(u8, .fromByteUnits(256), N * 2);
        for ([_][]u8{ words, suh, svh }) |b| rng.random().bytes(b);
        layers[k][li].engram_wkv = .{ .words = @intFromPtr(words.ptr), .suh = @intFromPtr(suh.ptr), .svh = @intFromPtr(svh.ptr), .k = K, .n = N, .k2 = k2 };
        ws[k] = undefined;
        ws[k].layers = &layers[k];
        comms[k] = .{ .ptr = &fk, .vtable = &S.vt, .rank = @intCast(k), .world = 2, .capturable = true };
        const x = &e[k];
        x.* = undefined;
        x.d = d;
        x.s = .{ .d = d, .handle = null };
        x.c = &c;
        x.w = &ws[k];
        x.world = 2;
        x.two = null;
        x.comm = &comms[k];
        x.lin = &kernels;
        x.ops = &o;
        x.round_rows = R;
        ch[k].gxh = @intFromPtr((try a.alignedAlloc(u8, .fromByteUnits(256), R * K * 2)).ptr);
        ch[k].gz = 0;
        ch[k].counters[0] = .{ .words = @intFromPtr(words.ptr), .ptr = 0x40 };
        ch[k].n_counters = 1;
        rd[k] = undefined;
        ins[k] = try a.alignedAlloc(u8, .fromByteUnits(256), R * K * 2);
        rng.random().bytes(ins[k]);
        ekg[k] = try a.alignedAlloc(u8, .fromByteUnits(256), 2 * R * N * 4 + guard);
        rd[k].e_in = @intFromPtr(ins[k].ptr);
        rd[k].ek = @intFromPtr((try a.alignedAlloc(u8, .fromByteUnits(256), R * N * 4)).ptr);
        rd[k].ekg = @intFromPtr(ekg[k].ptr);
        rd[k].ekv = @intFromPtr((try a.alignedAlloc(u8, .fromByteUnits(256), R * N * 2)).ptr);
    }
    // what engramPeerLoad leaves: the peer's strips and svh of this rank's columns, with the peer's suh
    for (0..2) |k| {
        const pl = layers[1 - k][li].engram_wkv.?;
        const half = prompt.halfWords(pl, k);
        e[k].engram_peer = .{ .{ .words = half[0], .suh = pl.suh, .svh = pl.svh + k * N, .k = K, .n = N / 2, .k2 = k2, .plan_n = N }, null };
        try std.testing.expect(prompt.engramRoundRows(&e[k], li));
    }
    const want = try a.alloc(u8, R * N * 2);
    for ([_]bool{ false, true }) |fold| for (2..R + 1) |rows| {
        S.fold = fold;
        for (0..2) |k| {
            rd[k].r = rows;
            e[k].round_engram = .off;
            S.rank = k;
            @memset(ekg[k], canary);
            try engramWhole(&e[k], &rd[k], &ch[k], li, layers[k][li].engram_wkv.?, rd[k].ekv, fold, null);
        }
        try S.run();
        try std.testing.expectEqual(rows * N * 4, S.wire);
        const got = [2][]const u8{ S.at(u8, rd[0].ekv)[0 .. rows * N * 2], S.at(u8, rd[1].ekv)[0 .. rows * N * 2] };
        try std.testing.expectEqualSlices(u8, got[0], got[1]);
        @memcpy(want[0..got[0].len], got[0]);
        for (0..2) |k| {
            e[k].round_engram = .split;
            S.rank = k;
            @memset(ekg[k], canary);
            @memset(@constCast(got[k]), 0);
            @memcpy(S.at(u8, try rd[k].engramIn(&e[k], li, K))[0 .. rows * K * 2], ins[k][0 .. rows * K * 2]);
            try engramByRows(&e[k], &rd[k], &ch[k], li, layers[k][li].engram_wkv.?);
        }
        try S.run();
        try std.testing.expectEqual(rows * (K * 2 + N / 2 * 2), S.wire);
        for (0..2) |k| {
            try std.testing.expectEqualSlices(u8, want[0..got[k].len], got[k]);
            for (ekg[k][2 * rows * N * 4 ..][0..guard]) |b| try std.testing.expectEqual(canary, b);
        }
    };
    // a launch that fails inside the rows' begun gather aborts the collectives: the peer is not left waiting
    kernels.glinear[k2][exl3_linear.codebook_mul1][1] = null;
    S.aborts = 0;
    S.rank = 0;
    try std.testing.expectError(error.CollectiveFailed, engramByRows(&e[0], &rd[0], &ch[0], li, layers[0][li].engram_wkv.?));
    try std.testing.expectEqual(@as(usize, 1), S.aborts);
    // no peer projection, a dense layer or one with split-K partials: refused, never projected with the wrong words
    const peer = e[0].engram_peer;
    e[0].engram_peer = .{ null, null };
    try std.testing.expect(!prompt.engramRoundRows(&e[0], li));
    try std.testing.expectError(error.NoEngramPeer, prompt.engramHalfRows(&e[0], &ch[0], 2, li, 1, rd[0].ekg, rd[0].ek));
    e[0].engram_peer = peer;
    e[0].engram_peer[0].?.plan_n = 1024;
    try std.testing.expect(!prompt.engramRoundRows(&e[0], li));
    e[0].engram_peer = peer;
    layers[0][li].engram_wkv.?.dense = 1;
    try std.testing.expect(!prompt.engramRoundRows(&e[0], li));
}
