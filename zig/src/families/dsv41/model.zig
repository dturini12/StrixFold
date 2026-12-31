//! One TP rank of DeepSeek-V4.1-Flash loaded for serving: the weights, kernels, caches and buffers the layer gate sets
//! up (layer_main.zig), for a pool of draft.max_streams streams (MultiDecoder's slots: each stream's window rings,
//! positional stores and drafter rings in its slot, its compressed rows in its extent of one shared plane), and the
//! primitives a lane round runs on them. Both ranks run the same primitives in the same order (lanes.zig sends them
//! to rank 1): a prompt's chunks into its stream's slot and extent (fill), one round over every stream's window and
//! the windows' taps absorbed (verify), and the drafter's batched pass (pass). Every primitive is the gates' own code
//! path (prompt.zig, round.zig, draft.zig) with no checks.
const std = @import("std");
const gpu = @import("gpu");
const Config = @import("config.zig").Config;
const rank_cache = @import("rank_cache.zig");
const weights = @import("weights.zig");
const prompt = @import("prompt.zig");
const prompt_tiles = @import("prompt_tiles.zig");
const prompt2d = @import("prompt2d.zig");
const round = @import("round.zig");
const card_api = @import("card/api.zig");
const card_state = @import("card/state.zig");
const prefill_kl = @import("prefill_kl.zig");
const card_rounds = @import("card/forward.zig");
const card_fill = @import("card/fill.zig");
const fill_api = @import("card/fill_api.zig");
const draft = @import("draft.zig");
const short_vocab = @import("short_vocab.zig");
const engram = @import("engram.zig");
const engram_io = @import("engram_io.zig");
const engram_cache = @import("engram_cache.zig");
const engram_aio = @import("engram_aio.zig");
const engram_prefetch = @import("engram_prefetch.zig");
const exl3_prefill = @import("exl3_prefill.zig");
const exl3_linear = @import("exl3_linear.zig");
const dense = @import("dense.zig");
const edit_mod = @import("edit.zig");
const exl3_experts = @import("exl3_experts.zig");
const ops_mod = @import("ops.zig");
const exact = @import("exact.zig");
const blas = @import("blas.zig");
const comm_mod = @import("comm.zig");
const coll = @import("coll.zig");
const index_rows = @import("prefill_index_rows.zig");
const index_keys = @import("index_keys.zig");
const tri_index = @import("tri_index.zig");
const fan_mod = @import("fan.zig");
/// HIP builds: kernel sets from the AMD kit (CUDA builds never reference it).
const hip_load = @import("hip_load.zig");
const tri_aux = @import("tri_aux.zig");
const tri_markov = @import("tri_markov.zig");
const tri_hc = @import("tri_hc.zig");
const link = @import("link.zig");
const ring2d = @import("ring2d.zig");
const rdma = @import("rdma.zig");

/// One startup phase in the rank log: wall seconds, and GiB/s when it moved weights.
fn logPhase(io: std.Io, t0: std.Io.Timestamp, name: []const u8, bytes: u64) void {
    const ns: u64 = @intCast(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds);
    const secs = @as(f64, @floatFromInt(ns)) / 1e9;
    if (bytes > 0) {
        const gib = @as(f64, @floatFromInt(bytes)) / (1 << 30);
        std.log.info("startup: {s}: {d:.2} s ({d:.1} GiB, {d:.1} GiB/s)", .{ name, secs, gib, if (ns > 0) gib / secs else 0 });
    } else std.log.info("startup: {s}: {d:.2} s", .{ name, secs });
}

/// What a served request may carry (ADAPTER.md D13): text, or text with images when the vision tower is opened. The
/// checkpoint's config.json is never changed: a text model keeps its vision_config and simply never opens the tower.
pub const Modalities = enum { text, text_image };
/// CUDA keeps serving images when the checkpoint has a tower; HIP serves text unless asked (TF_DS_MODALITIES).
pub const default_modalities: Modalities = if (gpu.backend == .cuda and gpu.features.vision) .text_image else .text;

/// CUDA-only state (gpu.features): NCCL behind the collectives, the four-node split, its RDMA rings. Empty on HIP.
const Nccl = if (gpu.backend == .cuda) comm_mod.Comm else void;
const TwoNode = if (gpu.features.world4) prompt2d.Two else void;
const Rings2d = if (gpu.features.world4 and gpu.features.verbs_rdma) ring2d.Rings else void;
const HipKit = if (gpu.backend == .hip) *gpu.Kit else void;

/// The served prompt chunk (TF_DS_PREFILL_CHUNK): a prompt runs in chunks that start at its multiples.
pub const chunk_rows = 2048;

/// The version of lanes.zig's frames, rank 0 to rank 1 (the handshake compares it): 2 fill_chunk's read-ahead plan;
/// 3 pass draft keys; 5 a pass may pause; 6 fill_begin's pictures; 7 fill_resume; 8 verify's head mode; 9 its want.
pub const frame_protocol = 9;

/// The prompt chunk buffers' rows: one of `prefill_chunk`, or two halves when chunks split (TF_DS_PREFILL_SPLIT).
pub fn chunkCapsFor(split_min: usize, prefill_chunk: usize) [2]usize {
    return if (split_min > 0) .{ prefill_chunk / 2, prefill_chunk / 2 } else .{ prefill_chunk, 0 };
}

/// The prompt chunk buffers' rows at default chunk_rows (2048).
pub fn chunkCaps(split_min: usize) [2]usize {
    return chunkCapsFor(split_min, chunk_rows);
}

/// Active prefill width (TF_DS_PREFILL_CHUNK_ROWS): 2048 (default) or 4096 (two 2048-row split halves).
pub fn prefillChunkFrom(v: ?[]const u8) error{BadSetting}!usize {
    const s = v orelse return chunk_rows;
    if (s.len == 0) return chunk_rows;
    const n = std.fmt.parseInt(usize, s, 10) catch return error.BadSetting;
    if (n != 2048 and n != 4096) return error.BadSetting;
    return n;
}

/// TF_DS_HEAD_ARGMAX: 1/unset = greedy rounds exchange half argmaxes; 0 = full gather; check = both and compare.
pub const HeadArgmax = enum { on, off, check };

pub fn headArgmaxFrom(v: ?[]const u8) error{BadSetting}!HeadArgmax {
    const s = v orelse return .on;
    if (s.len == 0 or std.mem.eql(u8, s, "1")) return .on;
    if (std.mem.eql(u8, s, "0")) return .off;
    if (std.mem.eql(u8, s, "check")) return .check;
    return error.BadSetting;
}

/// The most positions one stream reaches in a pool of `pool` (Options.context; 0: the pool), at most the pool.
pub fn contextCap(pool: usize, context: usize) error{BadPool}!usize {
    if (pool == 0) return error.BadPool;
    if (context == 0) return pool;
    if (context > pool) return error.BadPool;
    return context;
}

test "the context defaults to the pool and never exceeds it" {
    try std.testing.expectEqual(@as(usize, 8192), try contextCap(8192, 0));
    try std.testing.expectEqual(@as(usize, 1048527), try contextCap(2097152, 1048527));
    try std.testing.expectEqual(@as(usize, 8192), try contextCap(8192, 8192));
    try std.testing.expectError(error.BadPool, contextCap(8192, 8193));
    try std.testing.expectError(error.BadPool, contextCap(0, 0));
}
/// The pool's streams (--parallel 4).
pub const max_streams = draft.max_streams;
/// The pool's streams when unset (--parallel 4).
pub const max_streams_default = draft.default_streams;
/// The RDMA ring's slot (the served 4.25 MiB: a 16-row round's logits half fits).
pub const ring_bytes = 4456448;
/// A request's image tokens at most when unset (four pictures of a whole span).
pub const image_rows_default = 4096;
/// The least cap: one picture of a whole span (picture.zig).
pub const image_rows_min = 1024;
/// The largest cap (vision.md's --vision-image-tokens ceiling): 640 MiB of device memory per rank.
pub const image_rows_max = 65536;

/// A request's image tokens at most, from TF_DS_IMAGE_TOKENS / --image-tokens (unset: image_rows_default); HIP only.
pub fn imageRowsFrom(v: ?[]const u8, hip: bool) error{ BadImageTokens, ImageTokensNeedHip }!usize {
    const t = v orelse return image_rows_default;
    if (!hip) return error.ImageTokensNeedHip;
    const n = std.fmt.parseInt(usize, t, 10) catch return error.BadImageTokens;
    if (n < image_rows_min or n > image_rows_max) return error.BadImageTokens;
    return n;
}

/// The rows between states kept inside replies: the window, so a pass that resumes one begins with 128 rows at least.
pub const reply_rows = 128;

comptime {
    std.debug.assert(chunk_rows % reply_rows == 0 and reply_rows % 4 == 0); // (4: the compressor's groups)
}

/// What TF_DS_REPLY_STATES takes, for a start that refuses its value (either rank).
pub const reply_states_help = "TF_DS_REPLY_STATES: 0 or empty (prompt states only) or 1 (states inside replies too), the same on both ranks";

/// Options.reply_states from TF_DS_REPLY_STATES: unset, empty or "0" off, "1" on.
pub fn replyStatesFrom(v: ?[]const u8) error{BadReplyStates}!bool {
    const t = v orelse return false;
    if (t.len == 0 or std.mem.eql(u8, t, "0")) return false;
    if (std.mem.eql(u8, t, "1")) return true;
    return error.BadReplyStates;
}

test "TF_DS_REPLY_STATES: unset, empty and 0 are off, 1 is on, anything else is refused" {
    for ([_]?[]const u8{ null, "", "0" }) |v| try std.testing.expect(!try replyStatesFrom(v));
    try std.testing.expect(try replyStatesFrom("1"));
    for ([_][]const u8{ "2", "on", " 1", "01" }) |v| try std.testing.expectError(error.BadReplyStates, replyStatesFrom(v));
}

test "TF_DS_IMAGE_TOKENS: 4096 unless set, 1024 .. 65536, and only on HIP" {
    try std.testing.expectEqual(@as(usize, 4096), try imageRowsFrom(null, true));
    try std.testing.expectEqual(@as(usize, 4096), try imageRowsFrom(null, false));
    try std.testing.expectEqual(@as(usize, 32768), try imageRowsFrom("32768", true));
    try std.testing.expectEqual(@as(usize, 1024), try imageRowsFrom("1024", true));
    try std.testing.expectEqual(@as(usize, 65536), try imageRowsFrom("65536", true));
    for ([_][]const u8{ "1023", "65537", "0", "32k", "", "-4096" }) |v| try std.testing.expectError(error.BadImageTokens, imageRowsFrom(v, true));
    try std.testing.expectError(error.ImageTokensNeedHip, imageRowsFrom("32768", false));
}

pub const Options = struct {
    model_dir: []const u8, // config.json
    cache_dir: []const u8, // the lane's per-rank weight file (TF_DS_RANK_CACHE)
    kit_dir: []const u8, // a gate dir's layout: aot/, cubins/, rope-{plain,compressed}-{cos,sin}.f32, engram.json
    aot_dir: ?[]const u8 = null, // the recorded Triton set (aot.json and its cubins; null: kit_dir/aot)
    rank: u32,
    world: u32,
    master: [4]u8,
    port: u16,
    engram_dir: ?[]const u8 = null, // the Engram tables (none: a checkpoint without Engram layers)
    token_map: ?[]const u8 = null, // the compressed token map (the lane's JSON cache)
    pool: usize = 1 << 18, // positions of the streams' shared plane (their extents together)
    // one stream's most positions (--context; 0: the pool): the RoPE rows, chunk keys and context buckets
    context: usize = 0,
    drafts: bool = true, // load the DSpark drafter
    rdma_devices: ?[]const u8 = null, // the decode gathers over RDMA on these devices (comma separated), else NCCL: TP2's
    // ring (rdma.zig), or at world 4 the 2D split's decode-size exchanges over its rings (ring2d.zig)
    rdma_kernels: ?[]const u8 = null, // world 4: the rings' kernels' image (rdma_gather.cu's fatbin; null: the embedded one)
    graphs: bool = false, // the rounds' stretches as CUDA graphs (round.Graphs)
    side: bool = false, // the mixes' side work on a stream of its own (round.Round.useSide)
    prefetch: bool = false, // the paced L2 prefetch (round.Round.usePrefetch)
    attn_side: bool = false, // a compressed layer's kv source work beside q's linears (round.Round.useAttnSide)
    engram_aio: bool = false, // a round's Engram reads by Linux AIO on O_DIRECT (else the reader pool)
    phase_timer: bool = false, // usePhaseTimer may be called (lanes' --profile 2): a timed chunk runs its halves apart,
    // so the pair handshake compares it
    arena_bytes: usize = 0, // the device arena's first block (0: it grows from 256 MiB blocks as the buffers ask)
    round_rows: usize = round.default_rows, // a round's rows at most (TF_DS_ROUND_ROWS; the four-node lane's 48)
    streams: usize = draft.default_streams, // the pool's streams (--parallel; the four-node lane's 16)
    round_ms: ?[]const f64 = null, // the lane core's round costs by rows (TF_DS_ROUND_MS; null: the served ROUND_MS)
    draft_ms: f64 = draft.draft_ms, // a drafter pass's cost, measured with round_ms on the same backend (TF_DS_DRAFT_MS)
    vision_bias: ?[]const u8 = null, // gate_bias_vl.safetensors (null: the kit's vision/): the image-span routing bias
    modalities: Modalities = default_modalities, // .text: the image routing bias is never loaded (native.zig: the tower)
    image_rows: usize = image_rows_default, // HIP: a request's image rows at most, img_buf's size (TF_DS_IMAGE_TOKENS)
    open_coll: ?coll.Open = null, // the collectives' transport (HIP: w-link's TCP; null on CUDA: NCCL over the links)
    hip_kit: ?[]const u8 = null, // HIP: the AMD kit (manifest.json); null: kit_dir/hip
    disk: bool = false, // sf-disk on (disk.zig): the handshake's plan says " disk=1", so both ranks must agree
    reply_states: bool = false, // prompt states kept inside replies too (TF_DS_REPLY_STATES; the plan's " reply_states=1")
    open_card: ?card_api.OpenCard = null, // TF_DS_CARD=1: rank 0's card (null: a build without its kernels)
    open_link: ?card_api.OpenLink = null, // and the ranks' second connection, on both ranks
    open_fill_card: ?fill_api.OpenCard = null, // TF_DS_CARD_PREFILL=1: the card's side of prompt chunks (rank 0)
    open_fill_link: ?fill_api.OpenLink = null, // and that connection's, on both ranks
};

pub const Model = struct {
    /// What host readback Model.verify prepares right after round.forward (overlapped with drafter absorbMany).
    pub const VerifyRead = enum { none, argmax, logits, candidates };

    gpa: std.mem.Allocator,
    host: std.heap.ArenaAllocator, // allocations that live as long as the model
    io: std.Io,
    ctx: *const gpu.Context,
    stream: gpu.Stream,
    cfg: Config,
    rank: u32,
    world: u32,
    streams: usize, // the pool's streams (Options.streams)
    round_ms: []const f64, // the lane core's round costs by rows (Options.round_ms, else draft.round_ms)
    draft_ms: f64, // a drafter pass's cost (Options.draft_ms): with round_ms, the profile lanes and chooseK use
    pool_cap: usize,
    context_cap: usize, // the most positions one stream reaches (Options.context; at most pool_cap)
    cache_dir: std.Io.Dir,
    cache_file: std.Io.File,
    ix: rank_cache.Index,
    w: weights.Weights,
    fan: fan_mod.Fan,
    nccl: Nccl, // CUDA: the communicator behind `coll`
    coll: coll.Coll, // the TP collectives the engine calls
    coll_timer: coll.Timer, // TF_DS_COLL_TIME on rank 0: coll.timer points here (off: coll.timer null, this unused)
    staging: gpu.Staging, // host bytes to the device (prompt.upload)
    kit: HipKit, // HIP: the AMD kit every kernel comes from
    aux_which: tri_aux.Which = tri_aux.Which.triton, // HIP: TF_DS_AUX, which Triton launches take w-tri's HIP kernels
    aux: tri_aux.Aux = .{}, // their kernels (Engine.t.aux)
    dk: ?dense.Kernels = null, // HIP: dense.hip's kernels, when the kit has them (Engine.dk)
    edit_id: []const u8 = "", // TF_DS_EDIT's file (edit.zig): its SHA-256's first 16 hex characters, "" when none
    rdma_mod: ?gpu.Module = null, // the RDMA kernels (TP2's ring or world 4's rings)
    ring: ?*prompt.Ring = null,
    set: gpu.aot.Set,
    pf: exl3_prefill.Kernels,
    lg: exl3_linear.Kernels,
    exk: exl3_experts.Kernels,
    ops: ops_mod.Ops,
    ex: exact.Exact,
    rope_buf: gpu.DeviceBuffer,
    arena: prompt.Arena,
    eng: prompt.Engine,
    ch: prompt.Chunk,
    // TF_DS_PREFILL_SPLIT: a chunk's second half (fillSplit; ch then holds the first), and the fewest rows of a first
    // half worth splitting for (0: off)
    ch2: ?prompt.Chunk = null,
    split_min: usize = 0,
    // TF_DS_ENGRAM_ROWS=0: fillSplit's Engram phase 0 moves the fp32 projections of the peer's columns, as before the
    // rows exchange (prompt.engramPeerLoad; the same bits either way)
    engram_rows: bool = true,
    engram_pipe: bool = false, // TF_DS_ENGRAM_PIPE (WS5): overlap Engram phase-0/phase-1 gathers with full attn/MoE steps
    engram_prefetch: bool = false, // TF_DS_ENGRAM_PREFETCH (WS4): continuous 3-slot background Engram prefetch ring
    index_rows: index_rows.Mode = .off,
    index_min_keys: usize = index_rows.default_min_keys,
    split_zip: bool = true, // TF_DS_PREFILL_SPLIT_ZIP=0: the halves one after the other (fillWhole), to compare with
    prefill_chunk: usize = chunk_rows, // TF_DS_PREFILL_CHUNK_ROWS: 2048 (default) or 4096
    draft_vocab: u64 = 0, // TF_DS_DRAFT_VOCAB: the order's hash (0: off)
    draft_margin: bool = false, // TF_DS_DRAFT_MARGIN as this rank runs it (draft.marginMode; the handshake compares it)
    head_argmax: HeadArgmax = .on, // TF_DS_HEAD_ARGMAX: greedy decode rounds' head exchange (HIP TP2; round.HeadMode)
    tile_select: index_rows.Mode = .off, // TF_DS_INDEX_TILE_SELECT: decode rounds' index tiles by the top-k (HIP; same bits, not in the plan)
    engram_readahead: bool = false, // TF_DS_ENGRAM_READAHEAD: an Engram row's scale page asked for before its weight is read
    experts_split: exl3_experts.SplitRows = .{}, // TF_DS_EXPERTS_SPLIT_ROWS: expert launches by row count (HIP; same bits, not in the plan)
    draft_head: draft.HeadRows = .off, // TF_DS_DRAFT_HEAD_ROWS: the drafter's head on the rows its steps read
    dense_kernel: bool = false, // TF_DS_DENSE_KERNEL: the dense linears on kernels of fewer registers (HIP)
    dense_fuse: exl3_linear.FuseMode = .off, // TF_DS_DENSE_FUSE: a decode window's wo_a and wo_b in one launch (HIP TP2)
    round_index: index_rows.Mode = .off, // TF_DS_ROUND_INDEX_ROWS: decode rounds' index selection split by rows (HIP TP2)
    split_keys: index_rows.Mode = .off, // TF_DS_INDEX_SPLIT_KEYS: that split by keys in the layers before the candidate source (index_keys.zig)
    round_engram: index_rows.Mode = .off, // TF_DS_ROUND_ENGRAM_ROWS: decode rounds exchange the Engram rows (HIP TP2)
    index_dec: bool = false, // TF_DS_INDEX_DEC: decode rounds' index scoring on aux.index_dec (HIP)
    index_dec_rows: usize = tri_index.dec_rows_default, // TF_DS_INDEX_DEC_ROWS: from this many rows a rank's call
    moe_atomic: bool = false, // TF_DS_PREFILL_MOE_ATOMIC (opt-in, default off): fused fp32 atomicAdd in down_atomic; NOT bit-exact with the combine path and NOT run-to-run deterministic (the workgroups' add order varies)
    // TF_DS_WINDOW_LOGITS=DIR (every rank alike): the replay window's teacher-forced logits of each prompt, written by
    // rank 0 (dumpWindow); the head's columns and their gather for 16 rows, and the prompts dumped so far
    window_dir: ?[]const u8 = null,
    window_l: ?gpu.DeviceBuffer = null,
    window_g: ?gpu.DeviceBuffer = null,
    window_k: usize = 0,
    prefill_kl: ?prefill_kl.Run = null, // TF_DS_PREFILL_KL, a test (both ranks alike)
    card_set: ?card_rounds.Settings = null, // TF_DS_CARD: decode rounds on rank 0's card (both ranks; null: off)
    card: ?*card_rounds.Join = null,
    card_fill: ?*card_fill.Join = null, // TF_DS_CARD_PREFILL: prompt chunks' first layers on it too (null: off)
    caches: prompt.Caches,
    blas: blas.Blas,
    rings: []u64, // each layer's window rings, max_streams slots
    ring_view: []u64, // a filling stream's slot of them
    rd: round.Round,
    graphs: ?round.Graphs = null,
    pgraphs: ?draft.PassGraphs = null, // the drafter pass as CUDA graphs (with graphs)
    dpool: ?draft.Pool = null,
    dr: ?draft.Drafter = null,
    short: ?short_vocab.Short = null, // TF_DS_DRAFT_VOCAB: the drafter's list of tokens
    tables: ?engram_io.Tables = null,
    epool: ?*engram_io.Pool = null,
    ecache: ?*engram_cache.RowCache = null, // TF_DS_ENGRAM_ROW_CACHE_MIB: the prompt chunks' Engram rows kept dense
    aio: ?*engram_aio.Aio = null,
    paio: ?*engram_aio.Aio = null,
    eprefetch: ?*engram_prefetch.Ring = null, // the prompt chunks' Engram reads, on a ring of their own
    eh: ?prompt.EngramHost = null,
    host_pos: []i64,
    ids64: []i64,
    vocab: usize,
    logits: []f32, // round.max_rows rows of logits on the host (backed by pinned logits_buf)
    logits_buf: ?gpu.HostBuffer = null, // pinned host logits buffer for async D2H overlapped with absorbMany
    cand_buf: ?gpu.HostBuffer = null, // TF_DS_HEAD_ARGMAX sampled rows: the gathered candidates [world, R], pinned
    cand_fell_back: bool = false, // a rank 0 half held a NaN among the first `want` values: the round ran the full path
    amax: u64, // u32 [round.max_rows]: device address of mapped amax_buf (roundArgmax)
    amax_buf: ?gpu.HostBuffer = null, // mapped (HIP: coherent) host buffer written directly by argmaxRows
    // TF_DS_HEAD_ARGMAX=check: argmaxRows on the full logits, compared with the halves' merge each round
    amax_ref: u64 = 0,
    amax_ref_buf: ?gpu.HostBuffer = null,
    ev_head: ?gpu.Event = null, // recorded after round.forward + readback, before absorbMany
    read_ready: VerifyRead = .none, // set by verify when ev_head completed argmax or logits readback
    // the stream a fill is running: its slot and its view of the caches (its extent from base)
    fill_slot: usize = 0,
    // the prompt a fill's chunks come from (the caller's, set for the fill) and the thread reading the next chunk's
    // Engram rows during this one (fillChunk), joined before the prompt can change (joinAhead)
    fill_seq: []const i32 = &.{},
    ahead: ?std.Thread = null,
    // the chunk before this one planned this chunk's Engram rows read-ahead (set where it plans it, whether or not its
    // thread started; cleared by joinAhead and by the chunk taking it): the same on every rank, so fillSplit decides
    // the order of its collectives on it, never on the thread's progress
    ahead_planned: bool = false,
    pre_engram: ?struct {
        seq_ptr: [*]const i32,
        start: usize,
        n: usize,
        s: usize,
        li: usize,
        tq: [2]u64,
    } = null,
    view: prompt.Caches = undefined,
    // the filling prompt's image spans and their rows (setImages; cleared by fillBegin)
    spans: std.ArrayList(prompt.Span) = .empty,
    img_buf: ?gpu.DeviceBuffer = null,
    snap_spare: ?gpu.DeviceBuffer = null, // a dropped kept state's buffer for the next one (snapTake; reply states only)
    snap_reuse: bool = false, // Options.reply_states
    image_rows: usize = image_rows_default, // Options.image_rows (imageRowsCap)
    // profiling (lanes' --profile): the last round's forward and absorb, synchronized apart (ns)
    prof: bool = false,
    timer: ?*round.PhaseTimer = null, // a profile's GPU time by phase (eager rounds)
    ptimer: ?*round.PhaseTimer = null, // the same for prompt chunks (fills), a chunk a 'round'
    phase_timer: bool = false, // Options.phase_timer: the handshake said this rank may time its phases
    t_enqueue: u64 = 0, // the host's time to issue the forward (the GPU idle before it)
    // Model.useClock: the rounds' GPU clock gaps summed (ns; gap i = clock i + 1 - clock i: the forward's start to
    // the first stretch, then each stretch, then the wait before the next), and the rounds counted
    clk_ph: [256]u64 = @splat(0), // by the phase of the clock that ends it
    clk_cnt: [256]u64 = @splat(0),
    clk_rounds: u64 = 0,
    t_forward: u64 = 0,
    t_absorb: u64 = 0,
    // sf-disk's identity (disk.zig): the handshake's plan text and the inputs beyond the bundle
    plan_text: []const u8 = "",
    kit_dir: []const u8 = "",
    engram_dir: ?[]const u8 = null,
    token_map: ?[]const u8 = null,
    // world 4: the 2D split's exchanges (prompt2d.zig, TP4's), with the RDMA rings when asked
    two: ?TwoNode = null,
    rdma_rings: ?Rings2d = null,

    /// Loads rank o.rank's weights from the lane's rank cache, links the ranks (rank 0 listens on o.port), opens NCCL
    /// and sets up every buffer. Needs `ctx` current on this thread.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const gpu.Context, o: Options) !*Model {
        if (o.world != 2 and o.world != 4) return error.BadWorld; // TP2, or the four-node 2D split (prompt2d.zig)
        if (o.world == 4 and !gpu.features.world4) return error.BadWorld; // the 2D split is CUDA's
        if (o.rdma_devices != null and !gpu.features.verbs_rdma) return error.NoVerbsRdma;
        if (o.prefetch and gpu.backend != .hip and !gpu.features.l2_prefetch) return error.NoL2Prefetch;
        if (o.modalities == .text_image and !gpu.features.vision) return error.VisionUnsupported;
        if (o.image_rows < image_rows_min or o.image_rows > image_rows_max) return error.BadImageTokens;
        const t_all = std.Io.Timestamp.now(io, .awake);
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.* = undefined;
        m.gpa = gpa;
        m.aux_which = tri_aux.Which.triton;
        m.aux = .{};
        m.dk = null;
        m.edit_id = ""; // (m.* is undefined: field defaults do not apply)
        m.ahead = null; // read by the first prompt chunk (joined if set), with ahead_planned and fill_seq (#86)
        m.ahead_planned = false;
        m.fill_seq = &.{};
        if (std.c.getenv("TF_DS_REPLAY_FLOOR")) |v| prompt.replay_floor = std.mem.eql(u8, std.mem.span(v), "1"); // every rank alike
        m.index_rows = try index_rows.Mode.parse(if (std.c.getenv("TF_DS_PREFILL_INDEX_ROWS")) |v| std.mem.span(v) else null);
        if (m.index_rows != .off and (gpu.backend != .hip or o.world != 2)) return error.BadSetting;
        m.spans = .empty;
        m.img_buf = null;
        m.logits_buf = null;
        m.amax_buf = null;
        m.amax_ref = 0;
        m.amax_ref_buf = null;
        m.ev_head = null;
        m.read_ready = .none;
        m.snap_spare = null;
        m.host = std.heap.ArenaAllocator.init(gpa);
        errdefer m.host.deinit();
        const a = m.host.allocator();
        m.io = io;
        m.ctx = ctx;
        m.rank = o.rank;
        m.world = o.world;
        m.plan_text = "";
        m.kit_dir = try a.dupe(u8, o.kit_dir);
        m.engram_dir = if (o.engram_dir) |e| try a.dupe(u8, e) else null;
        m.token_map = if (o.token_map) |t| try a.dupe(u8, t) else null;
        if (o.streams == 0 or o.streams > max_streams) return error.BadStreams;
        m.streams = o.streams;
        const profile: draft.scheduler_costs.Profile = .{ .round_ms = o.round_ms orelse &draft.round_ms, .draft_ms = o.draft_ms };
        try profile.validate();
        m.round_ms = try a.dupe(f64, profile.round_ms);
        m.draft_ms = profile.draft_ms;
        m.pool_cap = o.pool;
        m.context_cap = try contextCap(o.pool, o.context);
        m.fill_slot = 0;
        m.prof = false;
        m.timer = null;
        m.ptimer = null;
        m.t_enqueue = 0;
        m.t_forward = 0;
        m.t_absorb = 0;
        m.clk_ph = @splat(0);
        m.clk_cnt = @splat(0);
        m.clk_rounds = 0;
        m.dpool = null;
        m.dr = null;
        m.short = null;
        m.tables = null;
        m.epool = null;
        m.aio = null;
        m.paio = null;
        m.ecache = null; // (m starts undefined: without a row cache the prompt reads would follow a stale pointer)
        m.eprefetch = null;
        m.eh = null;
        m.rdma_mod = null;
        m.ring = null;
        m.graphs = null;
        m.pgraphs = null;
        m.two = null;
        m.rdma_rings = null;
        m.ch2 = null;
        // every rank alike (the plan text carries it)
        m.split_min = if (std.c.getenv("TF_DS_PREFILL_SPLIT")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch return error.BadSetting else 0;
        m.split_zip = if (std.c.getenv("TF_DS_PREFILL_SPLIT_ZIP")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        m.prefill_chunk = try prefillChunkFrom(if (std.c.getenv("TF_DS_PREFILL_CHUNK_ROWS")) |v| std.mem.span(v) else null);
        m.index_rows = try index_rows.Mode.parse(if (std.c.getenv("TF_DS_PREFILL_INDEX_ROWS")) |v| std.mem.span(v) else null);
        if (m.index_rows != .off and (gpu.backend != .hip or o.world != 2)) return error.BadSetting;
        m.index_min_keys = try index_rows.parseMinKeys(if (std.c.getenv("TF_DS_PREFILL_INDEX_MIN_KEYS")) |v| std.mem.span(v) else null);
        m.moe_atomic = if (std.c.getenv("TF_DS_PREFILL_MOE_ATOMIC")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else false;
        if (m.moe_atomic and (gpu.backend != .hip or o.world != 2)) {
            std.log.err("dsv41: TF_DS_PREFILL_MOE_ATOMIC=1 is supported on TP2 HIP builds only", .{});
            return error.BadSetting;
        }
        m.engram_rows = if (std.c.getenv("TF_DS_ENGRAM_ROWS")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        m.engram_pipe = if (std.c.getenv("TF_DS_ENGRAM_PIPE")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else (gpu.backend == .hip and o.world == 2);
        if (m.engram_pipe and (gpu.backend != .hip or o.world != 2)) m.engram_pipe = false;
        m.engram_prefetch = if (std.c.getenv("TF_DS_ENGRAM_PREFETCH")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else (gpu.backend == .hip);
        m.tile_select = try index_rows.Mode.parse(if (std.c.getenv("TF_DS_INDEX_TILE_SELECT")) |v| std.mem.span(v) else null);
        if (m.tile_select != .off and gpu.backend != .hip) {
            std.log.err("dsv41: TF_DS_INDEX_TILE_SELECT needs a HIP build", .{});
            return error.BadSetting;
        }
        m.experts_split = exl3_experts.SplitRows.parse(if (std.c.getenv("TF_DS_EXPERTS_SPLIT_ROWS")) |v| std.mem.span(v) else null) catch {
            std.log.err("dsv41: TF_DS_EXPERTS_SPLIT_ROWS is 0 or L,D: the least rows of the 3-bit layers and of the drafter, each 0 (never) to {d}", .{exl3_experts.exact_rows - 1});
            return error.BadSetting;
        };
        if (m.experts_split.on() and (gpu.backend != .hip or o.world != 2)) {
            std.log.err("dsv41: TF_DS_EXPERTS_SPLIT_ROWS needs a TP2 HIP build", .{});
            return error.BadSetting;
        }
        if (m.experts_split.idle(if (std.c.getenv("TF_DS_EXPERTS_FUSED")) |v| std.mem.span(v) else null)) {
            std.log.err("dsv41: TF_DS_EXPERTS_FUSED=0 splits the experts at every row count: TF_DS_EXPERTS_SPLIT_ROWS must be 0", .{});
            return error.BadSetting;
        }
        m.engram_readahead = readaheadFrom(if (std.c.getenv("TF_DS_ENGRAM_READAHEAD")) |v| std.mem.span(v) else null) catch |err| {
            std.log.err("dsv41: TF_DS_ENGRAM_READAHEAD must be empty, 0 or 1", .{});
            return err;
        };
        m.draft_head = draft.HeadRows.parse(if (std.c.getenv("TF_DS_DRAFT_HEAD_ROWS")) |v| std.mem.span(v) else null, gpu.backend == .hip) catch |err| {
            std.log.err("dsv41: TF_DS_DRAFT_HEAD_ROWS is 0, or on a HIP build 1 or check", .{});
            return err;
        };
        const draft_prefetch = draft.PrefetchMode.parse(if (std.c.getenv("TF_DS_DRAFT_PREFETCH")) |v| std.mem.span(v) else null, gpu.backend == .hip) catch |err| {
            std.log.err("dsv41: TF_DS_DRAFT_PREFETCH is 0, or on a HIP build 1 or 2", .{});
            return err;
        };
        const draft_conf = try index_rows.Mode.parse(if (std.c.getenv("TF_DS_DRAFT_CONF")) |v| std.mem.span(v) else null);
        // TF_DS_HEAD_ARGMAX: the greedy rounds' head exchange (HIP TP2; elsewhere the full gather is the only path)
        m.head_argmax = try headArgmaxFrom(if (std.c.getenv("TF_DS_HEAD_ARGMAX")) |v| std.mem.span(v) else null);
        if (gpu.backend != .hip or o.world != 2) {
            if (m.head_argmax == .check) {
                std.log.err("dsv41: TF_DS_HEAD_ARGMAX=check needs a TP2 HIP build", .{});
                return error.BadSetting;
            }
            m.head_argmax = .off;
        }
        m.dense_fuse = try exl3_linear.FuseMode.parse(if (std.c.getenv("TF_DS_DENSE_FUSE")) |v| std.mem.span(v) else null);
        if (m.dense_fuse != .off and (gpu.backend != .hip or o.world != 2)) {
            std.log.err("dsv41: TF_DS_DENSE_FUSE needs a TP2 HIP build", .{});
            return error.BadSetting;
        }
        m.round_index = try index_rows.Mode.parse(if (std.c.getenv("TF_DS_ROUND_INDEX_ROWS")) |v| std.mem.span(v) else null);
        if (m.round_index != .off and (gpu.backend != .hip or o.world != 2)) {
            std.log.err("dsv41: TF_DS_ROUND_INDEX_ROWS needs a TP2 HIP build", .{});
            return error.BadSetting;
        }
        m.split_keys = try index_rows.Mode.parse(if (std.c.getenv("TF_DS_INDEX_SPLIT_KEYS")) |v| std.mem.span(v) else null);
        if (m.split_keys != .off and m.round_index == .off) {
            std.log.err("dsv41: TF_DS_INDEX_SPLIT_KEYS needs TF_DS_ROUND_INDEX_ROWS, whose split the other rounds and layers keep", .{});
            return error.BadSetting;
        }
        m.dense_kernel = exl3_linear.denseKernelSetting(if (std.c.getenv("TF_DS_DENSE_KERNEL")) |v| std.mem.span(v) else null) catch |e| {
            std.log.err("dsv41: TF_DS_DENSE_KERNEL must be 0 or 1", .{});
            return e;
        };
        if (m.dense_kernel and gpu.backend != .hip) {
            std.log.err("dsv41: TF_DS_DENSE_KERNEL needs a HIP build", .{});
            return error.BadSetting;
        }
        m.index_dec = try tri_markov.racePartsSetting(if (std.c.getenv("TF_DS_INDEX_DEC")) |v| std.mem.span(v) else null);
        m.index_dec_rows = try tri_index.decRowsSetting(if (std.c.getenv("TF_DS_INDEX_DEC_ROWS")) |v| std.mem.span(v) else null);
        if (m.index_dec and gpu.backend != .hip) {
            std.log.err("dsv41: TF_DS_INDEX_DEC needs a HIP build", .{});
            return error.BadSetting;
        }
        m.round_engram = try index_rows.Mode.parse(if (std.c.getenv("TF_DS_ROUND_ENGRAM_ROWS")) |v| std.mem.span(v) else null);
        if (m.round_engram != .off and (gpu.backend != .hip or o.world != 2 or m.split_min == 0 or !m.split_zip or !m.engram_rows)) {
            std.log.err("dsv41: TF_DS_ROUND_ENGRAM_ROWS needs a TP2 HIP build with the prompt pass's rows exchange (TF_DS_PREFILL_SPLIT > 0, TF_DS_PREFILL_SPLIT_ZIP and TF_DS_ENGRAM_ROWS not 0), whose peer projections it uses", .{});
            return error.BadSetting;
        }
        // TF_DS_HC_INLINE, before identity builds the plan text that carries it: the value the rounds run with
        _ = try resolveHcInline();
        _ = try resolveCollFoldHcPre2();
        m.phase_timer = o.phase_timer;
        const race_parts = try tri_markov.racePartsSetting(if (std.c.getenv("TF_DS_MARKOV_RACE_PARTS")) |v| std.mem.span(v) else null);
        m.draft_margin = try tri_markov.racePartsSetting(if (std.c.getenv("TF_DS_DRAFT_MARGIN")) |v| std.mem.span(v) else null);
        const draft_arms = short_vocab.Arms.parse(if (std.c.getenv("TF_DS_DRAFT_VOCAB")) |v| std.mem.span(v) else null) catch |err| {
            std.log.err("dsv41: TF_DS_DRAFT_VOCAB takes 0 or a multiple of 64 from {d} to {d}, or a comma list of up to 16 of these", .{ short_vocab.least_size, short_vocab.most_size });
            return err;
        };
        m.image_rows = o.image_rows;
        m.snap_reuse = o.reply_states;
        m.window_dir = if (std.c.getenv("TF_DS_WINDOW_LOGITS")) |v| std.mem.span(v) else null;
        m.window_l = null;
        m.window_g = null;
        m.window_k = 0;
        m.prefill_kl = null;
        m.card = null;
        m.card_fill = null;
        m.card_set = try card_rounds.settings(o.port);
        try card_rounds.conflicts(m, &o);
        const d = ctx.d;
        m.cfg = try Config.read(a, io, o.model_dir);
        if (try prefill_kl.settings(m.cfg.layers / 2, o.disk)) |set| m.prefill_kl = .{ .set = set };
        const c = &m.cfg;
        m.stream = try gpu.Stream.init(d, true);
        errdefer m.stream.deinit();
        // 32 MiB: a split prompt half's Engram rows (n x the projection's K bf16, 6 MiB at 1,024 rows) go up in one
        // piece behind the queued GPU work; a 4 MiB ring cut them into 2 MiB pieces whose third waited for the first to be
        // copied, i.e. for the whole queued step, with the host blocked and the GPU then idle (rank 1 trace on 7aa9b40:
        // 1-8 ms before the second half's early Engram projection)
        m.staging = try gpu.Staging.init(d, 32 << 20);
        errdefer m.staging.deinit();
        // HIP: the AMD kit first (ADAPTER.md 7.4: every code object checked against its manifest, every kernel this
        // configuration reaches resolved), so a refused kit fails before the weights load, and its manifest's hash is
        // there for the peers' handshake
        const t_kit = std.Io.Timestamp.now(io, .awake);
        if (gpu.backend == .hip) {
            const caps = try ctx.caps();
            m.kit = try gpu.Kit.open(gpa, io, d, o.hip_kit orelse try std.fs.path.join(a, &.{ o.kit_dir, "hip" }), caps.archName(), m.kitFeatures(&o, c.engram_layers.slice().len > 0));
            m.aux_which = try tri_aux.Which.fromEnv();
        }
        errdefer if (gpu.backend == .hip) m.kit.deinit();
        logPhase(io, t_kit, "kit and code objects", 0);

        // before identity, which carries it, and before the transport opens, which binds its kernel only when it is on
        try resolveCollFoldLate(gpu.backend == .hip and m.kit.find("coll.collect_hc_row", &.{}) != null);

        // the weights (and the DSpark blocks) from the lane's rank cache
        const t_cache = std.Io.Timestamp.now(io, .awake);
        m.cache_dir = try std.Io.Dir.cwd().openDir(io, o.cache_dir, .{ .iterate = true });
        errdefer m.cache_dir.close(io);
        const cache_name = try rank_cache.find(a, io, m.cache_dir, o.rank, o.world);
        m.ix = try rank_cache.open(gpa, io, m.cache_dir, cache_name);
        errdefer m.ix.deinit();
        m.cache_file = try m.cache_dir.openFile(io, cache_name, .{});
        errdefer m.cache_file.close(io);
        logPhase(io, t_cache, "rank cache find, open and validate", 0);
        const sp = try fan_mod.split(o.rank, o.world);
        // TF_DS_EDIT: an edit of blocks' wo_b and shared w2 outputs (edit.zig), loaded with the weights; not on 2D
        var edits: ?edit_mod.File = null;
        defer if (edits) |*x| x.close(io);
        if (std.c.getenv("TF_DS_EDIT")) |v| if (std.mem.span(v).len > 0) {
            if (sp.pair != null) return error.NotPortedYet;
            edits = try edit_mod.File.open(gpa, io, std.mem.span(v));
            try edits.?.check(c.layers, c.hidden);
            m.edit_id = try a.dupe(u8, edits.?.sha256[0..16]);
        };
        const t_w = std.Io.Timestamp.now(io, .awake);
        m.w = try weights.load(gpa, d, .{ .cache = .{ .file = m.cache_file, .index = &m.ix, .io = io } }, c.*, sp, o.drafts, if (edits) |*x| x else null);
        errdefer m.w.deinit();
        logPhase(io, t_w, "weights load", m.w.bytes);
        if (o.drafts and m.w.dspark == null) return error.NoDrafter;

        // TF_DS_DRAFT_MARGIN's mode, settled before the handshake compares it
        var margin_kernels: ?tri_markov.MarginKernels = null;
        if (m.draft_margin) {
            if (gpu.backend == .hip) margin_kernels = try hip_load.marginKernels(m.kit);
            m.draft_margin = draft.marginMode(true, o.drafts, o.world, margin_kernels != null);
            if (!m.draft_margin) std.log.warn("dsv41: TF_DS_DRAFT_MARGIN=1: no TP2 drafter or no aux.markov_race_top2 in the kit, draft depths from the confidences alone", .{});
        }

        // TF_DS_DRAFT_VOCAB's order, whose hash the handshake compares
        var draft_lists: ?short_vocab.Lists = if (draft_arms) |arms| try m.draftLists(o, arms) else null;
        errdefer if (draft_lists) |*l| l.deinit();
        m.draft_vocab = if (draft_lists) |*l| l.order.hash else 0;

        // the ranks' links (rank 0 listens: rank 1 retries its connect while rank 0 loads), then the collectives: a
        // transport handed in (HIP: w-link's host-staged TCP, after the peers' handshake on coll.Identity), else NCCL
        // over the links
        const t_coll = std.Io.Timestamp.now(io, .awake);
        m.fan = try fan_mod.Fan.open(io, o.master, o.port, o.rank, o.world);
        errdefer m.fan.close();
        if (o.open_coll) |open_coll| {
            var plan: [plan_text_max]u8 = undefined;
            const id = try m.identity(o, &plan);
            m.plan_text = try a.dupe(u8, id.plan);
            m.coll = try open_coll(gpa, io, ctx, if (gpu.backend == .hip) m.kit else null, &m.fan, &id);
        } else if (gpu.backend == .cuda) {
            m.nccl = try comm_mod.Comm.fromFan(&m.fan, o.rank, o.world);
            m.coll = m.nccl.coll();
        } else return error.NoCollective;
        errdefer m.coll.close();
        logPhase(io, t_coll, "collectives bootstrap and handshake", 0);
        if (o.graphs and !m.coll.capturable) return error.GraphsNeedCapturableCollective;
        if (tri_hc.late_rows != 0 and !m.coll.canHcRow()) {
            std.log.err("dsv41: " ++ tri_hc.late_env ++ "={d} needs a device proxy (TF_COLL_KIND=proxy or rdma)", .{tri_hc.late_rows});
            return error.BadSetting;
        }
        // TF_DS_COLL_TIME (coll.Timer): every rank checks the value, rank 0 times its calls (lanes logs them)
        if (try coll.Timer.parseMode(if (std.c.getenv("TF_DS_COLL_TIME")) |v| std.mem.span(v) else null)) |mode| {
            if (o.graphs) return error.CollTimeNeedsEagerRounds; // a replayed graph makes no host call to time
            if (o.rank == 0) {
                m.coll_timer = .{ .mode = mode };
                m.coll.timer = &m.coll_timer;
            }
        }
        // TP2: the decode gathers' RDMA ring (both ranks connect before either returns)
        if (gpu.features.verbs_rdma and sp.pair == null and o.rdma_devices != null) {
            const list = o.rdma_devices.?;
            if (!gpu.kernels.available) return error.NoKernelImages;
            m.rdma_mod = try gpu.Module.load(d, gpu.kernels.dsv41_rdma);
            var devices: std.ArrayList([]const u8) = .empty;
            var it = std.mem.splitScalar(u8, list, ',');
            while (it.next()) |dev| try devices.append(a, dev);
            m.ring = try openRing(gpa, d, try rdma.Kernels.load(m.rdma_mod.?), devices.items, o.rank, &m.coll, m.stream);
        }
        errdefer if (gpu.features.verbs_rdma) if (m.ring) |r| r.destroy(gpa);
        errdefer if (m.rdma_mod) |*x| x.unload();

        const t_kern = std.Io.Timestamp.now(io, .awake);
        if (gpu.backend == .cuda) {
            // kernels: the recorded Triton set, the served extension cubins, the torch-op images
            m.set = try gpu.aot.Set.load(gpa, io, d, ctx.device, o.aot_dir orelse try std.fs.path.join(a, &.{ o.kit_dir, "aot" }));
            errdefer m.set.deinit();
            m.pf = try exl3_prefill.Kernels.load(d, try readKit(a, io, o.kit_dir, "linear.cubin"));
            errdefer m.pf.unload();
            m.lg = try exl3_linear.Kernels.load(d, try readKit(a, io, o.kit_dir, "linear_grouped.cubin"));
            errdefer m.lg.unload();
            m.exk = try exl3_experts.Kernels.load(d, try readKit(a, io, o.kit_dir, "experts.cubin"), try readKit(a, io, o.kit_dir, "experts_cb.cubin"), exl3_linear.codebook_mul1);
            errdefer m.exk.unload();
            if (!gpu.kernels.available) return error.NoKernelImages;
            m.ops = try ops_mod.Ops.load(d, gpu.kernels.torch_pointwise, gpu.kernels.torch_movement, gpu.kernels.dsv41_ops);
            errdefer m.ops.unload();
            m.ex = try exact.Exact.load(d, gpu.kernels.dsv41_torch);
        } else {
            // from the kit opened above: the Triton variants and the helpers, never resolved mid-request
            const caps = try ctx.caps();
            m.set = try gpu.aot.Set.fromKit(gpa, m.kit);
            errdefer m.set.deinit();
            m.ops = try hip_load.ops(m.kit, caps.wall_clock_hz);
            m.ex = try hip_load.exact(m.kit);
            m.pf = try hip_load.exl3Prefill(m.kit);
            try m.bindDense();
            m.exk = try hip_load.exl3Experts(m.kit);
            m.aux = try hip_load.aux(m.kit, m.aux_which);
            if (m.split_keys != .off and !tri_index.keySplitTakes(.{ .set = &m.set, .stream = m.stream, .aux = &m.aux }, index_keys.width(index_keys.min_keys), c.index_topk)) {
                std.log.err("dsv41: TF_DS_INDEX_SPLIT_KEYS needs a kit with aux.topk_keys_tiles and aux.topk_merge and index in TF_DS_AUX", .{});
                return error.BadSetting;
            }
            if (m.index_dec) {
                if (m.aux.index_dec == null) {
                    std.log.err("dsv41: TF_DS_INDEX_DEC needs a kit with aux.index_dec and index in TF_DS_AUX", .{});
                    return error.BadSetting;
                }
                m.aux.index_dec_rows = m.index_dec_rows;
                if (comptime gpu.backend == .hip) for (m.set.variants) |*v| {
                    if (!std.mem.eql(u8, v.t.@"fn", "_index_score") or tri_index.decKnows(v.t.hash)) continue;
                    std.log.err("dsv41: TF_DS_INDEX_DEC: the kit's _index_score variant '{s}' is not in fixtures/index_fma_sides.json (a kit built by another Triton: run tools/dsv41-hip/tri/fma_sides.py on it)", .{v.t.hash});
                    return error.BadSetting;
                };
            }
            var nb: [32]u8 = undefined;
            std.log.info("dsv41: w-tri's HIP kernels in place of Triton: {s} (TF_DS_AUX)", .{m.aux_which.name(&nb)});
            // every specialization these weights reach, now rather than at its first launch (the sets hold only the
            // kit's functions: the set's errdefer above is all there is to undo)
            try hip_load.coverage(&m.w, &m.pf, &m.lg, &m.exk);
            if (m.experts_split.on()) std.log.info("dsv41: TF_DS_EXPERTS_SPLIT_ROWS={d},{d}: gate / up and down in two launches from so many rows in the 3-bit layers, in the drafter (0: never)", .{ m.experts_split.layers, m.experts_split.drafter });
            if (m.tile_select != .off) std.log.info("dsv41: TF_DS_INDEX_TILE_SELECT={s}: decode rounds pick {d} to {d} index tiles with aux.topk_i64", .{ if (m.tile_select == .check) "check" else "1", tri_index.tile_select_min, tri_index.topk_fused_max });
            if (m.dense_fuse != .off) try hip_load.densePairs(&m.w, &m.lg);
            m.dk = try hip_load.dense(m.kit);
        }
        errdefer m.unloadKernels();
        logPhase(io, t_kern, "kernel sets and coverage", 0);
        // the paced L2 prefetch needs its kernel: CUDA's tf_ds_l2_prefetch_kernel, on HIP the kit's exl3.l2_prefetch
        // (a touch into the 32 MB memory-side cache); a kit without it refuses TF_DS_L2_PREFETCH here
        if (o.prefetch and m.ops.l2_prefetch == null) return error.NoL2Prefetch;
        // a checkpoint with dense projections (a fine-tuned pack's wo_b / shared w2, the 1214 pack's indexer wk /
        // Engram wkv) needs dense.hip's kernels: refused here, not at its first round (a CUDA build has none)
        for (m.w.layers) |lay| if ((lay.wo_b.dense != 0 or (lay.shared != null and lay.shared.?.w2.dense != 0) or
            (lay.idx_wk != null and lay.idx_wk.?.dense != 0) or (lay.engram_wkv != null and lay.engram_wkv.?.dense != 0) or
            (lay.comp_wkv != null and lay.comp_wkv.?.dense != 0) or (lay.comp_wgate != null and lay.comp_wgate.?.dense != 0)) and m.dk == null)
        {
            std.log.err("layer {d} has a dense projection and the kit has no dense.gemv / dense.swiglu", .{lay.idx});
            return error.MissingKernel;
        };
        // an edited projection (TF_DS_EDIT) needs dense.hip's edit too (a kit built before it has none)
        var n_edits: usize = 0;
        for (m.w.layers) |lay| {
            const edited = lay.wo_b_edit != null or (if (lay.shared) |sh| sh.edit != null else false);
            n_edits += @as(usize, @intFromBool(lay.wo_b_edit != null)) + @intFromBool(if (lay.shared) |sh| sh.edit != null else false);
            if (edited and (m.dk == null or m.dk.?.edit == null)) {
                std.log.err("layer {d} is edited (TF_DS_EDIT) and the kit has no dense.edit", .{lay.idx});
                return error.MissingKernel;
            }
        }
        if (m.edit_id.len > 0) std.log.info("dsv41: TF_DS_EDIT {s}: {d} projections edited", .{ m.edit_id, n_edits });

        // the RoPE tables (the served build's bits: torch CPU pow and polar) for every position a stream reaches
        const t_rope = std.Io.Timestamp.now(io, .awake);
        const half = c.rope_dim / 2;
        const rope_rows = m.context_cap + round.max_rows + 1;
        m.rope_buf = try gpu.DeviceBuffer.alloc(d, 4 * rope_rows * half * 4);
        errdefer m.rope_buf.free();
        {
            const part = try gpa.alloc(u8, rope_rows * half * 4);
            defer gpa.free(part);
            for ([_][]const u8{ "rope-plain-cos.f32", "rope-plain-sin.f32", "rope-compressed-cos.f32", "rope-compressed-sin.f32" }, 0..) |name, j| {
                var f = try std.Io.Dir.cwd().openFile(io, try std.fs.path.join(a, &.{ o.kit_dir, name }), .{});
                defer f.close(io);
                // a table of fewer rows than the context
                if (try f.readPositionalAll(io, part, 0) != part.len) return error.ShortRopeTable;
                try m.rope_buf.upload(j * part.len, part);
            }
        }
        const tbl = rope_rows * half * 4;
        const rope: prompt.Rope = .{ .cos = m.rope_buf.ptr, .sin = m.rope_buf.ptr + tbl };
        const rope_c: prompt.Rope = .{ .cos = m.rope_buf.ptr + 2 * tbl, .sin = m.rope_buf.ptr + 3 * tbl };
        logPhase(io, t_rope, "rope tables", @intCast(m.rope_buf.len));

        const t_setup = std.Io.Timestamp.now(io, .awake);
        m.arena = try prompt.Arena.init(d, o.arena_bytes);
        m.arena.communication = &m.coll; // error-unwind also drains staged DMA before freeing its GPU source/destination
        errdefer m.arena.deinit();
        // world 4 (layer_main's setup): the 2D exchanges' buffers, and with rdma_devices their rings (whose infos go
        // round over NCCL world 4)
        errdefer if (gpu.features.world4 and gpu.features.verbs_rdma) if (m.rdma_rings) |*x| x.close(gpa);
        if (gpu.features.world4 and sp.pair != null) {
            m.two = try prompt2d.Two.init(c, &m.w, &m.arena, sp, m.prefill_chunk);
            if (o.rdma_devices) |devs| {
                const image: []const u8 = if (o.rdma_kernels) |path|
                    try std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(1 << 26), .@"16", null)
                else if (gpu.kernels.available) gpu.kernels.dsv41_rdma else return error.NoRdmaKernels;
                m.rdma_mod = try gpu.Module.load(d, image);
                var devices: std.ArrayList([]const u8) = .empty;
                var dit = std.mem.splitScalar(u8, devs, ',');
                while (dit.next()) |x| try devices.append(a, x);
                m.rdma_rings = try ring2d.Rings.open(gpa, d, try rdma.Kernels.load(m.rdma_mod.?), devices.items, o.rank, .{ .max_bytes = ring_bytes, .gid_index = try rdma.servedGidIndex() }, &m.nccl, m.stream);
                m.two.?.rings = &m.rdma_rings.?;
            }
        }
        if (m.index_rows != .off and !m.coll.directBuffers()) {
            std.log.err("TF_DS_PREFILL_INDEX_ROWS requires DMA-BUF RDMA on both ranks", .{});
            return error.BadSetting;
        }
        if (gpu.backend == .hip and o.world == 2) {
            if (!tri_hc.coll_fold_hcpre2) {
                std.log.info("dsv41: COLL_FOLD_HCPRE2=0 (unfused gatherEnd + hcPre2)", .{});
            } else if (m.coll.canFold()) {
                const has_mix = m.kit.find("coll.collect_hc_mix_part", &.{}) != null;
                const has_post = m.kit.find("coll.collect_hc_post", &.{}) != null;
                if ((tri_hc.inline_mix and !has_mix) or (!tri_hc.inline_mix and !has_post) or (o.drafts and !has_mix)) {
                    std.log.warn("dsv41: COLL_FOLD_HCPRE2 enabled but kit lacks {s}; falling back to unfused gatherEnd + hcPre2", .{if (!has_mix) "coll.collect_hc_mix_part" else "coll.collect_hc_post"});
                } else {
                    std.log.info("dsv41: COLL_FOLD_HCPRE2 active ({s})", .{if (tri_hc.inline_mix) "coll.collect_hc_mix_part" else "coll.collect_hc_post"});
                }
            }
        }
        m.eng = .{ .d = d, .s = m.stream, .t = .{ .set = &m.set, .stream = m.stream, .aux = if (gpu.backend == .hip) &m.aux else null }, .blas = undefined, .comm = &m.coll, .pf = &m.pf, .lin = &m.lg, .ex = &m.exk, .ops = &m.ops, .exact = &m.ex, .c = c, .w = &m.w, .world = sp.world, .plain = rope, .compressed = rope_c, .ring = m.ring, .two = if (gpu.features.world4) (if (m.two) |*t| t else null) else null, .staging = &m.staging, .dk = if (m.dk) |*k| k else null, .moe_atomic = m.moe_atomic, .index_rows = m.index_rows, .index_min_keys = m.index_min_keys, .tile_select = m.tile_select, .experts_split = m.experts_split, .dense_fuse = m.dense_fuse, .round_index = m.round_index, .round_engram = m.round_engram, .split_keys = m.split_keys };
        m.eng.round_rows = o.round_rows;
        // split prefill: two halves in the space of one whole chunk (TP2 only; an Engram layer past the replay cut would
        // need fillSplit's Engram steps after it)
        if (m.split_min > 0) {
            if (m.two != null) return error.SplitNeedsTp2;
            for (c.engram_layers.slice()) |l| if (l >= c.layers / 2) return error.SplitEngramPastCut;
        }
        const caps = chunkCapsFor(m.split_min, m.prefill_chunk); // (the handshake's chunk_caps)
        // a chunk's compressed keys are its stream's (to the context); the caches hold every stream's extent (the pool)
        m.ch = try prompt.Chunk.init(&m.eng, &m.arena, caps[0], m.context_cap);
        // the second half shares step-local scratch with the first (halves run sequentially on one stream)
        if (caps[1] > 0) m.ch2 = try prompt.Chunk.initSharing(&m.eng, &m.arena, caps[1], m.context_cap, &m.ch);
        m.caches = try prompt.Caches.init(&m.eng, &m.arena, o.pool, m.streams);
        m.blas = try blas.Blas.open(m.stream, m.ch.blas_ws);
        errdefer m.blas.close();
        m.eng.blas = &m.blas;
        m.rings = try a.alloc(u64, c.layers);
        m.ring_view = try a.alloc(u64, c.layers);
        for (m.rings) |*r| {
            r.* = try m.arena.take(m.streams * m.eng.ringBytes());
            try gpu.fill8Async(d, m.stream.handle, r.*, 0, m.streams * m.eng.ringBytes());
        }
        const part = card_rounds.Settings.roundPart(m.card_set);
        m.rd = try round.Round.init(&m.eng, &m.arena, a, m.context_cap, part); // buckets to the context
        // without them what follows (the drafter's) fills less than half of a 256 MiB block
        if (part == .card) m.arena.block = 128 << 20;
        if (o.graphs) {
            m.graphs = round.Graphs.init(gpa);
            if (std.c.getenv("TF_DS_GRAPHS_EAGER")) |v| m.graphs.?.eager_every = std.fmt.parseInt(u64, std.mem.span(v), 10) catch return error.BadSetting;
        }
        if (o.side) try m.rd.useSide(&m.eng);
        if (o.prefetch) try m.rd.usePrefetch(&m.eng);
        if (o.attn_side) try m.rd.useAttnSide(&m.eng);
        if (o.drafts) {
            m.dpool = try draft.Pool.init(&m.eng, &m.arena, m.streams);
            m.dr = try draft.Drafter.init(&m.eng, &m.arena, sp);
            if (race_parts) m.dr.?.useRaceParts(&m.eng);
            try m.dr.?.useHeadRows(m.draft_head, m.streams);
            try m.dr.?.useConfKernel(&m.eng, &m.arena, draft_conf);
            m.dr.?.usePrefetch(&m.eng, &m.rd, draft_prefetch) catch |err| {
                std.log.err("dsv41: TF_DS_DRAFT_PREFETCH needs TF_DS_L2_PREFETCH=1 (rank 1: --prefetch 1) on TP2", .{});
                return err;
            };
            if (m.draft_margin) try m.dr.?.useMargin(&m.eng, &m.arena, margin_kernels.?);
            if (draft_lists) |l| {
                const t_list = std.Io.Timestamp.now(io, .awake);
                const at = m.arena.used;
                m.short = try short_vocab.Short.init(&m.eng, &m.arena, short_vocab.Kernels.of(&m.aux).?, l, draft_arms.?, o.rank);
                try m.short.?.fill(&m.eng, &m.ch);
                const stray = try m.short.?.check(&m.eng, &m.ch);
                m.dr.?.short = &m.short.?;
                logPhase(io, t_list, "the drafter's list: an int8 copy of the head", m.arena.used - at);
                std.log.info("dsv41: TF_DS_DRAFT_VOCAB: the drafter scores up to {d} tokens a rank (the chats' own {d} at most); the copy's logits stray {d:.4}", .{ m.short.?.cap, l.room, stray });
            }
            if (o.graphs) {
                m.pgraphs = draft.PassGraphs.init(gpa);
                m.dr.?.graphs = &m.pgraphs.?;
            }
        }
        logPhase(io, t_setup, "pool, prompt, round and drafter setup", 0);
        const t_sync = std.Io.Timestamp.now(io, .awake);
        try m.stream.synchronize();
        try ctx.synchronize(); // the setup's legacy-stream copies too
        logPhase(io, t_sync, "warm-up sync", 0);

        // Engram on the host: the compressed token map, the multipliers, the tables and 64 readers
        const t_engram = std.Io.Timestamp.now(io, .awake);
        if (o.engram_dir) |edir| {
            const map_text = try std.Io.Dir.cwd().readFileAlloc(io, o.token_map orelse return error.NoTokenMap, a, .limited(1 << 26));
            const map = try std.json.parseFromSliceLeaky([]i32, a, map_text, .{});
            const EngramJson = struct { multipliers: [][]i64 };
            const ej_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ o.kit_dir, "engram.json" }), a, .limited(1 << 26));
            const ej = try std.json.parseFromSliceLeaky(EngramJson, a, ej_text, .{ .ignore_unknown_fields = true });
            var mult: [engram.max_layers][engram.max_ngram]i64 = @splat(@splat(0));
            for (ej.multipliers, 0..) |row, l| for (row, 0..) |v, k| {
                mult[l][k] = v;
            };
            m.tables = try engram_io.Tables.open(gpa, io, edir);
            m.epool = try engram_io.Pool.init(gpa, io, 64);
            m.epool.?.readahead = m.engram_readahead;
            if (m.engram_readahead) std.log.info("dsv41: TF_DS_ENGRAM_READAHEAD=1: an Engram row's scale page is asked for before its weight is read", .{});
            m.eh = try prompt.EngramHost.init(a, c, engram.Hasher.init(c.*, map, mult), &m.tables.?, m.epool.?, sp.rank, sp.world, m.prefill_chunk);
            if (try rowCacheMib()) |mib| {
                m.ecache = try engramCache(gpa, io, &m.tables.?, c, mib, m.prefill_chunk * (m.eh.?.hi - m.eh.?.lo));
                std.log.info("engram row cache: {d} MiB, {d} rows of {d} bytes", .{ mib, m.ecache.?.sets * 8, m.ecache.?.slot });
            }
            m.eh.?.rcache = m.ecache;
            if (o.engram_aio) {
                // a round's reads, 2 x 12 x its rows at most: 1,024 slots for each 16 rows of the round-row setting
                m.aio = try engram_aio.Aio.init(gpa, io, 1024 * ((o.round_rows + 15) / 16));
                m.eh.?.aio = m.aio;
                // a prompt chunk's reads (2 x 12 x 2,048 at most): a ring of 4,096 slots (32 MiB), 1,024 rows a batch
                m.paio = try engram_aio.Aio.init(gpa, io, 4096);
                m.eh.?.paio = m.paio;
            }
            if (m.engram_prefetch and c.engram_layers.slice().len > 0) {
                const t0 = m.tables.?.layers.get(@intCast(c.engram_layers.slice()[0])) orelse return error.MissingEngramTable;
                const row_u16 = (m.eh.?.hi - m.eh.?.lo) * t0.row_w;
                m.eprefetch = try engram_prefetch.Ring.init(gpa, io, m.prefill_chunk, row_u16, c.engram_layers.slice().len, m.eh.?.trace_io, m.rank);
                m.eh.?.prefetch = m.eprefetch;
            }
        } else if (c.engram_layers.slice().len > 0) return error.NoEngramTables;
        logPhase(io, t_engram, "engram tables", 0);

        // a vision checkpoint's image routing bias (without it a prompt with images is refused; text runs as ever)
        if (gpu.features.vision and c.vision and o.modalities == .text_image) {
            const path = o.vision_bias orelse try std.fs.path.join(a, &.{ o.kit_dir, "vision", "gate_bias_vl.safetensors" });
            // HIP: both ranks need it (a rank without it would refuse the spans its peer routes): none starts without
            m.loadVisionBias(path) catch |err| if (gpu.backend == .hip or o.vision_bias != null or err != error.FileNotFound) return if (err == error.FileNotFound) error.NoVisionKit else err;
            // HIP: a request's image rows at most (Options.image_rows), at open: an image prompt allocates nothing
            if (gpu.backend == .hip) m.img_buf = try gpu.DeviceBuffer.alloc(m.ctx.d, m.image_rows * c.hidden * 2);
        }

        // fillSplit's Engram rows exchange: the peer's projection of this rank's columns (both ranks alike)
        if (m.split_min > 0 and m.split_zip and m.engram_rows and m.eh != null and prompt.engramHalves(&m.eng)) try prompt.engramPeerLoad(&m.eng, &m.arena);
        if (part == .card) std.log.info("dsv41: CARD=1: rank {d}: {d} bytes of the iGPUs' own round's buffers not allocated; the arena holds {d} bytes in {d} reserved", .{ o.rank, m.rd.left_out, m.arena.used, m.arena.reserved });
        // a layer without one (a dense engram_wkv: LibertAI's 1214 pack) keeps the projections' gather on both ranks
        if (m.round_engram != .off) for (c.engram_layers.slice()) |li| {
            if (prompt.engramRoundRows(&m.eng, li)) {
                std.log.info("dsv41: TF_DS_ROUND_ENGRAM_ROWS: Engram layer {d} exchanges its rows", .{li});
            } else std.log.warn("dsv41: TF_DS_ROUND_ENGRAM_ROWS: Engram layer {d} keeps the projections' gather: no peer projection a decode round can use", .{li});
        };
        m.host_pos = try a.alloc(i64, m.prefill_chunk);
        m.ids64 = try a.alloc(i64, m.prefill_chunk);
        m.vocab = sp.world * (if (gpu.features.world4) (if (m.two) |t| t.hw[0] + t.hw[1] else m.w.head.n) else m.w.head.n); // 2D: both pairs' parts
        m.amax_buf = if (comptime gpu.backend == .hip)
            try gpu.HostBuffer.allocFlags(d, round.max_rows * 4, .{ .mapped = true, .coherent = true })
        else
            try gpu.HostBuffer.allocMapped(d, round.max_rows * 4);
        errdefer if (m.amax_buf) |*b| {
            b.free();
            m.amax_buf = null;
        };
        m.amax = try m.amax_buf.?.device();
        if (m.head_argmax == .check) {
            m.amax_ref_buf = if (comptime gpu.backend == .hip)
                try gpu.HostBuffer.allocFlags(d, round.max_rows * 4, .{ .mapped = true, .coherent = true })
            else
                try gpu.HostBuffer.allocMapped(d, round.max_rows * 4);
            m.amax_ref = try m.amax_ref_buf.?.device();
            errdefer if (m.amax_ref_buf) |*b| {
                b.free();
                m.amax_ref_buf = null;
            };
        }
        m.ev_head = try gpu.Event.init(d, false);
        errdefer if (m.ev_head) |*ev| {
            ev.deinit();
            m.ev_head = null;
        };
        m.logits_buf = try gpu.HostBuffer.alloc(d, round.max_rows * m.vocab * @sizeOf(f32));
        errdefer if (m.logits_buf) |*b| {
            b.free();
            m.logits_buf = null;
        };
        m.logits = m.logits_buf.?.slice(f32);
        m.cand_buf = try gpu.HostBuffer.alloc(d, round.max_rows * sp.world * round.cand_stride);
        errdefer if (m.cand_buf) |*b| {
            b.free();
            m.cand_buf = null;
        };
        m.cand_fell_back = false;
        if (m.card_set) |*x| m.card = try card_rounds.Join.open(m, &o, x);
        errdefer if (m.card) |x| x.close();
        if (m.card_set) |x| if (x.prefill) {
            m.card_fill = try card_fill.Join.open(m, &o);
        };
        logPhase(io, t_all, "model open (ready)", m.w.bytes);
        return m;
    }

    pub fn close(m: *Model) void {
        if (m.card) |x| x.stop();
        m.joinAhead();
        m.stream.synchronize() catch {};
        if (m.card_fill) |x| x.close();
        if (m.card) |x| x.close();
        m.coll.releaseDevices(); // QPs/MRs must stop before any device allocation can be freed.
        if (m.ev_head) |*ev| ev.deinit();
        if (m.amax_buf) |*b| b.free();
        if (m.amax_ref_buf) |*b| b.free();
        if (m.logits_buf) |*b| b.free();
        if (m.cand_buf) |*b| b.free();
        if (m.img_buf) |*b| b.free();
        if (m.snap_spare) |*b| b.free();
        if (m.prefill_kl) |*x| x.close();
        if (m.window_l) |*b| b.free();
        if (m.window_g) |*b| b.free();
        m.spans.deinit(m.gpa);
        if (m.graphs) |*g| g.deinit();
        if (m.pgraphs) |*g| g.deinit();
        if (m.timer) |t| {
            t.deinit();
            m.gpa.destroy(t);
        }
        if (m.ptimer) |t| {
            t.deinit();
            m.gpa.destroy(t);
        }
        m.rd.dropSide(&m.eng);
        m.rd.dropPrefetch();
        m.rd.dropAttnSide();
        if (m.short) |*s| s.deinit();
        if (m.eprefetch) |r| r.deinit();
        if (m.aio) |x| x.deinit();
        if (m.paio) |x| x.deinit();
        if (m.ecache) |x| x.deinit();
        if (m.epool) |p| p.deinit(m.gpa);
        if (m.tables) |*t| t.close();
        if (gpu.features.world4 and gpu.features.verbs_rdma) if (m.rdma_rings) |*r| r.close(m.gpa);
        m.blas.close();
        m.arena.deinit();
        m.rope_buf.free();
        m.unloadKernels();
        if (gpu.features.verbs_rdma) if (m.ring) |r| {
            r.stop();
            r.destroy(m.gpa);
        };
        if (m.rdma_mod) |*x| x.unload();
        m.coll.close();
        m.fan.close();
        m.w.deinit();
        m.cache_file.close(m.io);
        m.ix.deinit();
        m.cache_dir.close(m.io);
        if (gpu.backend == .hip) m.kit.deinit();
        m.staging.deinit();
        m.stream.deinit();
        m.host.deinit();
        m.gpa.destroy(m);
    }

    /// Every kernel set this rank holds, in reverse load order (on HIP the sets' functions are the kit's: their unload
    /// leaves its modules, which close() releases last).
    fn unloadKernels(m: *Model) void {
        m.ex.unload();
        m.ops.unload();
        m.exk.unload();
        m.lg.unload();
        m.pf.unload();
        m.set.deinit();
    }

    /// What this configuration needs of the AMD kit (card.hip's kernels on both ranks, with the card only).
    fn kitFeatures(m: *const Model, o: *const Options, has_engram: bool) gpu.kit.Features {
        return .{ .drafts = o.drafts, .engram = has_engram, .graphs = o.graphs, .vision = o.modalities == .text_image and o.rank == 0, .card = m.card_set != null };
    }

    /// This rank's side of the peers' handshake (coll.Identity): the kit, the modalities, and the settings that decide
    /// which collectives it issues and their sizes, as text in `buf`.
    fn identity(m: *const Model, o: Options, buf: []u8) !coll.Identity {
        var id: coll.Identity = .{ .rank = o.rank, .world = o.world, .kit_abi = 0, .kit_sha256 = @splat('0'), .modalities = @intFromEnum(o.modalities), .plan = "", .draft_margin = m.draft_margin, .draft_vocab = m.draft_vocab };
        if (gpu.backend == .hip) {
            id.kit_abi = gpu.kit.abi_version;
            id.kit_sha256 = m.kit.manifest_sha256;
        }
        // (not the rank caches: each rank's file name carries its own content key, rank{r}of{w}-<key>.bin, so no part
        // of it is common to the ranks; the inputs' one bundle is checked per box against its pinned manifest hash,
        // serve.conf BUNDLE_SHA256)
        var nb: [32]u8 = undefined;
        // and the served launch's identity (serve_lib.sh hands both ranks the same values; "-" off a served launch): the
        // deployed commit, the inputs bundle's manifest hash (the checkpoint's config, tokenizer and chat template, the
        // rank caches) and serve.conf's hash, each a 16-hex prefix; the KV caches' formats; strict mode
        const strict = if (gpu.backend == .hip) m.kit.strict else false;
        var ob: [128]u8 = undefined;
        id.plan = try planText(buf, .{
            .drafts = o.drafts,
            .engram = m.cfg.engram_layers.slice().len > 0,
            .graphs = o.graphs,
            .pool = o.pool,
            .context = m.context_cap,
            .streams = o.streams,
            .round_rows = o.round_rows,
            .replay_floor = prompt.replay_floor,
            .aux = m.aux_which.name(&nb),
            .gather = try gatherOrderFor(&ob, m.split_min, m.split_zip, m.phase_timer, m.prefill_chunk),
            .engram_rows = m.engram_rows,
            .deploy = launchId("TF_DS_DEPLOY"),
            .bundle = launchId("TF_DS_BUNDLE"),
            .conf = launchId("TF_DS_CONF"),
            .strict = strict,
            .disk = o.disk,
            .edit = m.edit_id,
            .hc_inline = tri_hc.inline_mix,
            .coll_fold_hcpre2 = tri_hc.coll_fold_hcpre2,
            .coll_fold_late = tri_hc.late_rows,
            .image_rows = o.image_rows,
            .moe_atomic = m.moe_atomic,
            .index_rows = m.index_rows,
            .index_min_keys = m.index_min_keys,
            .engram_pipe = m.engram_pipe,
            .reply_states = o.reply_states,
            .hipblaslt = if (gpu.backend == .hip) try @import("hipblaslt.zig").solutionFromEnv() orelse 0 else 0,
            .vision = if (o.modalities == .text_image) visionId(if (std.c.getenv("TF_DS_VISION_ID")) |v| std.mem.span(v) else null) else "",
            .head_argmax = m.head_argmax,
            .draft_head = m.draft_head,
            .round_index = m.round_index,
            .split_keys = m.split_keys,
            .round_engram = m.round_engram,
            .index_dec = m.index_dec,
            .index_dec_rows = m.index_dec_rows,
            .card = card_rounds.Settings.plan(m.card_set),
            .prefill_kl = if (m.prefill_kl) |*x| x.set.text else "",
        });
        return id;
    }

    /// TF_DS_HC_INLINE into tri_hc.inline_mix, before identity puts it in the plan text: the one value the rounds run.
    fn resolveHcInline() error{BadSetting}!bool {
        tri_hc.inline_mix = try tri_hc.inlineSetting(if (std.c.getenv(tri_hc.inline_env)) |v| std.mem.span(v) else null);
        return tri_hc.inline_mix;
    }

    /// TF_DS_COLL_FOLD_HCPRE2 into tri_hc.coll_fold_hcpre2, before identity puts it in the plan text.
    fn resolveCollFoldHcPre2() error{BadSetting}!bool {
        tri_hc.coll_fold_hcpre2 = try tri_hc.collFoldHcPre2Setting(if (std.c.getenv(tri_hc.coll_fold_hcpre2_env)) |v| std.mem.span(v) else null);
        return tri_hc.coll_fold_hcpre2;
    }

    /// The dense linears' kernels from the kit, as TF_DS_DENSE_KERNEL says; logs how many layers take the new ones.
    pub fn bindDense(m: *Model) !void {
        m.lg = hip_load.exl3Linear(m.kit, m.dense_kernel) catch |e| {
            if (e == error.NoDenseForm) std.log.err("dsv41: TF_DS_DENSE_KERNEL=1: the kit has not all of its exl3.glinear_r, _rp and exl3.glinear_pair_r, _rp: rebuild it", .{});
            return e;
        };
        if (!m.dense_kernel) return;
        const n = hip_load.denseForms(&m.w);
        std.log.info("dsv41: TF_DS_DENSE_KERNEL=1: {d} dense linears of {d} of the {d} layers (the drafter's too){s} on exl3.glinear_rp up to {d} rows and exl3.glinear_r above", .{ n.linears, n.layers, n.of, if (n.head) " and the head" else "", exl3_linear.low_rows });
    }

    /// TF_COLL_FOLD_LATE into tri_hc.late_rows, after the two settings it needs; refused beside TF_DS_COLL_TIME.
    fn resolveCollFoldLate(has_kernel: bool) error{BadSetting}!void {
        tri_hc.late_rows = 0;
        // rank 0 alone would time its gathers, and a timed gather is not folded
        const timed = try coll.Timer.parseMode(if (std.c.getenv("TF_DS_COLL_TIME")) |v| std.mem.span(v) else null) != null;
        tri_hc.late_rows = tri_hc.lateSetting(if (std.c.getenv(tri_hc.late_env)) |v| std.mem.span(v) else null, has_kernel, timed) catch |err| {
            std.log.warn("dsv41: " ++ tri_hc.late_env ++ " takes 0 or a row count from 1 to 64, and needs " ++ tri_hc.inline_env ++ "=1, " ++ tri_hc.coll_fold_hcpre2_env ++ " on, a kit with coll.collect_hc_row and TF_DS_COLL_TIME off", .{});
            return err;
        };
        if (tri_hc.late_rows != 0) std.log.info("dsv41: " ++ tri_hc.late_env ++ "={d}: from that many rows on a mix's coefficients are computed during the next gather", .{tri_hc.late_rows});
    }

    pub const PlanParts = struct {
        drafts: bool,
        engram: bool,
        graphs: bool,
        pool: usize,
        context: usize = 0, // " context=N" after pool= only when below the pool (0: the pool)
        streams: usize,
        round_rows: usize,
        replay_floor: bool,
        aux: []const u8,
        gather: []const u8,
        engram_rows: bool,
        deploy: []const u8,
        bundle: []const u8,
        conf: []const u8,
        strict: bool,
        disk: bool, // sf-disk: " disk=1" at the end, only when on (the text is the stock one when off)
        edit: []const u8 = "", // TF_DS_EDIT's file by its hash: " edit=<16 hex>" at the end, only when set
        hc_inline: bool = false, // TF_DS_HC_INLINE (tri_hc.inline_mix): " hc_inline=1" after edit=, only when on
        image_rows: usize = image_rows_default, // " image_tokens=N" after hc_inline=, only when not the default
        index_rows: index_rows.Mode = .off,
        index_min_keys: usize = index_rows.default_min_keys,
        engram_pipe: bool = false,
        moe_atomic: bool = false, // TF_DS_PREFILL_MOE_ATOMIC: " prefill_moe_atomic=1" when on (opt-in, default off; not run-to-run deterministic)
        reply_states: bool = false, // TF_DS_REPLY_STATES: " reply_states=1" before head_argmax, only when on
        hipblaslt: i32 = 0, // TF_DS_HIPBLASLT's solution: " hipblaslt=N" after reply_states=, only when set (another prompt GEMM kernel)
        vision: []const u8 = "", // text_image: TF_DS_VISION_ID (serve_lib.sh: the routing bias's and the tower sidecar's hashes) as " vision=<id>"
        head_argmax: HeadArgmax = .on, // TF_DS_HEAD_ARGMAX: " head_argmax=0|check" after it, only when not the default
        draft_head: draft.HeadRows = .off, // TF_DS_DRAFT_HEAD_ROWS: " draft_head_rows=check" last (it gathers twice; 1 changes no gather)
        coll_fold_hcpre2: bool = true, // TF_DS_COLL_FOLD_HCPRE2: " coll_fold_hcpre2=0" only when off
        round_index: index_rows.Mode = .off, // TF_DS_ROUND_INDEX_ROWS: " round_index_rows=1|check" after it, only when on
        split_keys: index_rows.Mode = .off, // TF_DS_INDEX_SPLIT_KEYS: " index_split_keys=1|check" last, only when on
        coll_fold_late: usize = 0, // TF_COLL_FOLD_LATE (tri_hc.late_rows): " coll_fold_late=N" last, only when on
        round_engram: index_rows.Mode = .off, // TF_DS_ROUND_ENGRAM_ROWS: " round_engram_rows=1|check" last, only when on
        index_dec: bool = false, // TF_DS_INDEX_DEC: " index_dec=1" and " index_dec_rows=N" last, only when on
        index_dec_rows: usize = tri_index.dec_rows_default,
        card: []const u8 = "", // TF_DS_CARD: " card=1" (a test: " card=check") last, only when on; then " card_prefill=1"
        prefill_kl: []const u8 = "", // TF_DS_PREFILL_KL, a test: " prefill_kl=<its list>" after it, only when set
    };

    pub const plan_text_max = 848 + " prefill_kl=".len + prefill_kl.most_text; // the longest planText, every optional setting in it

    /// The handshake's plan text (identity), in `buf`.
    pub fn planText(buf: []u8, p: PlanParts) ![]u8 {
        var cb: [32]u8 = undefined;
        const ctx = if (p.context != 0 and p.context != p.pool) try std.fmt.bufPrint(&cb, " context={d}", .{p.context}) else "";
        var ib: [32]u8 = undefined;
        const img = if (p.image_rows != image_rows_default) try std.fmt.bufPrint(&ib, " image_tokens={d}", .{p.image_rows}) else "";
        var mk_buf: [40]u8 = undefined;
        const mk_tok = if (p.index_rows != .off and p.index_min_keys != index_rows.default_min_keys)
            try std.fmt.bufPrint(&mk_buf, " prefill_index_min_keys={d}", .{p.index_min_keys})
        else
            "";
        var fb: [32]u8 = undefined;
        const late = if (p.coll_fold_late != 0) try std.fmt.bufPrint(&fb, " coll_fold_late={d}", .{p.coll_fold_late}) else "";
        const ha = switch (p.head_argmax) {
            .on => "",
            .off => " head_argmax=0",
            .check => " head_argmax=check",
        };
        const re = switch (p.round_engram) {
            .off => "",
            .split => " round_engram_rows=1",
            .check => " round_engram_rows=check",
        };
        const ri = switch (p.round_index) {
            .off => "",
            .split => " round_index_rows=1",
            .check => " round_index_rows=check",
        };
        const sk = switch (p.split_keys) {
            .off => "",
            .split => " index_split_keys=1",
            .check => " index_split_keys=check",
        };
        var lb: [32]u8 = undefined;
        const lt = if (p.hipblaslt != 0) try std.fmt.bufPrint(&lb, " hipblaslt={d}", .{p.hipblaslt}) else "";
        // (two parts: a format call takes 32 arguments at most)
        const a = try std.fmt.bufPrint(buf, "drafts={} engram={} graphs={} pool={d}{s} streams={d} round_rows={d} chunk_rows={d} replay_floor={} aux={s} {s} engram_rows={} deploy={s} bundle={s} conf={s} kv={s} strict={}", .{
            p.drafts,       p.engram, p.graphs, p.pool,        ctx,      p.streams, p.round_rows, chunk_rows,
            p.replay_floor, p.aux,    p.gather, p.engram_rows, p.deploy, p.bundle,  p.conf,       kv_format,
            p.strict,
        });
        var db: [40]u8 = undefined;
        const dec = if (p.index_dec) try std.fmt.bufPrint(&db, " index_dec=1 index_dec_rows={d}", .{p.index_dec_rows}) else "";
        const b = try std.fmt.bufPrint(buf[a.len..], "{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}", .{
            if (p.disk) " disk=1" else "", if (p.edit.len > 0) " edit=" else "", p.edit,
            if (p.hc_inline) " hc_inline=1" else "",
            img,
            p.index_rows.suffix(), mk_tok, if (p.engram_pipe) " engram_pipe=1" else "", if (p.moe_atomic) " prefill_moe_atomic=1" else "",
            if (p.reply_states) " reply_states=1" else "",
            lt,
            if (p.vision.len > 0) " vision=" else "", p.vision,
            ha,
            if (p.draft_head == .check) " draft_head_rows=check" else "",
            if (!p.coll_fold_hcpre2) " coll_fold_hcpre2=0" else "",
            ri,
            sk,
            late,
            re,
            dec,
            p.card,
            if (p.prefill_kl.len > 0) " prefill_kl=" else "", p.prefill_kl,
        });
        return buf[0 .. a.len + b.len];
    }

    /// The settings that decide the order of a prompt chunk's gathers, for the handshake (two ranks that differ in them
    /// would issue the same gathers in different orders, which the wire sees as a stall or a Mismatch only later): the
    /// split, the zip, the chunk buffers' rows, the phase timer (a timed chunk runs its halves apart) and the frames'
    /// protocol.
    pub fn gatherOrderFor(buf: []u8, split_min: usize, split_zip: bool, phase_timer: bool, prefill_chunk: usize) ![]u8 {
        const caps = chunkCapsFor(split_min, prefill_chunk);
        return std.fmt.bufPrint(buf, "prefill_split={d} prefill_zip={} chunk_caps={d}/{d} phase_timer={} frames={d}", .{ split_min, split_zip, caps[0], caps[1], phase_timer, frame_protocol });
    }

    pub fn gatherOrder(buf: []u8, split_min: usize, split_zip: bool, phase_timer: bool) ![]u8 {
        return gatherOrderFor(buf, split_min, split_zip, phase_timer, chunk_rows);
    }

    /// The KV caches' formats (fixed in this build): the window rings bf16 after an FP8 quant-dequant, the compressed
    /// latents and the indexer's keys FP4 with scales.
    const kv_format = "win-fp8qd,cmp-fp4,idx-fp4";

    /// A launch identity from the environment (launchWord).
    fn launchId(name: [*:0]const u8) []const u8 {
        return launchWord(if (std.c.getenv(name)) |v| std.mem.span(v) else null);
    }

    /// TF_DS_VISION_ID (serve_lib.sh: "<bias 16 hex>-<sidecar SHA256SUMS 16 hex>"): at most 33 characters up to the
    /// first space, "-" when unset or empty (a text_image launch outside serve_lib.sh).
    fn visionId(v: ?[]const u8) []const u8 {
        const s = v orelse return "-";
        const end = @min(33, std.mem.indexOfScalar(u8, s, ' ') orelse s.len);
        return if (end == 0) "-" else s[0..end];
    }

    /// At most 16 characters up to the first space (one key=value token of the plan), "-" when unset or empty.
    fn launchWord(v: ?[]const u8) []const u8 {
        const s = v orelse return "-";
        const end = @min(16, std.mem.indexOfScalar(u8, s, ' ') orelse s.len);
        return if (end == 0) "-" else s[0..end];
    }

    /// TP2's RDMA ring for the decode gathers: created on both ranks, the queue-pair infos exchanged over NCCL,
    /// connected, and started once both are (an all-gather as the barrier).
    pub fn openRing(gpa: std.mem.Allocator, d: *const gpu.Driver, k: rdma.Kernels, devices: []const []const u8, rank: u32, comm: *const coll.Coll, stream: gpu.Stream) !*rdma.Ring {
        if (comm.world != 2) return error.NotTwoRanks;
        const r = try rdma.Ring.create(gpa, d, k, devices, rank, 2, .{ .max_bytes = ring_bytes, .gid_index = try rdma.servedGidIndex() });
        errdefer r.destroy(gpa);
        const per = @sizeOf(rdma.Info);
        const mine = [2]rdma.Info{ r.info(0), r.info(1) };
        var dev = try gpu.DeviceBuffer.alloc(d, 3 * 2 * per);
        defer dev.free();
        try dev.upload(0, std.mem.sliceAsBytes(&mine));
        try comm.allGather(.at(.ring_setup, 0), dev.ptr, dev.ptr + 2 * per, 2 * per, .u8, stream);
        try stream.synchronize();
        var all: [2][2]rdma.Info = undefined;
        try dev.download(2 * per, std.mem.sliceAsBytes(&all));
        try r.connect(&.{ all[0][rank], all[1][rank] });
        // every queue pair ready on both ranks before either sends
        try comm.allGather(.at(.ring_setup, 1), dev.ptr, dev.ptr + 2 * per, 1, .u8, stream);
        try stream.synchronize();
        try r.start();
        return r;
    }

    fn readKit(a: std.mem.Allocator, io: std.Io, kit: []const u8, name: []const u8) ![]const u8 {
        return std.Io.Dir.cwd().readFileAllocOptions(io, try std.fs.path.join(a, &.{ kit, "cubins", name }), a, .limited(1 << 28), .@"16", null);
    }

    /// The link to the other rank (rank 0's to rank 1, rank 1's to rank 0).
    pub fn peer(m: *const Model) link.Link {
        return m.fan.links[0].?;
    }

    /// Rank 0's links to its followers: rank 1's, or ranks 1-3's on the four-node split.
    pub fn followers(m: *const Model) []const ?link.Link {
        return m.fan.links[0 .. m.world - 1];
    }

    /// Whether this rank's device failed for good: a call saw a sticky fault (gpu.health) or the stream's query fails.
    /// The card as the decode rounds' device: null without it, and with TF_DS_CARD_ROUNDS=0, where it reads prompt chunks
    /// only and the rounds are the iGPUs' own.
    fn roundCard(m: *const Model) ?*card_rounds.Join {
        const x = m.card orelse return null;
        return if (m.card_set.?.rounds) x else null;
    }

    pub fn contextFailed(m: *Model) bool {
        if (gpu.health() != null) return true;
        _ = m.stream.done() catch return true;
        if (m.card) |x| return x.stuck(m.stream);
        return false;
    }

    pub fn drafting(m: *const Model) bool {
        return m.dr != null;
    }

    // -- the primitives (both ranks, in the same order) ----------------------------------------------------------

    /// A stream's prompt is about to fill pool slot `slot`, its compressed rows in its extent from position `base`.
    /// Wait for the next chunk's Engram read-ahead, if one runs (before the prompt it reads changes or goes).
    pub fn joinAhead(m: *Model) void {
        if (m.eprefetch) |r| r.stop();
        if (m.ahead) |th| m.joinEngram(th);
        m.ahead = null;
        m.ahead_planned = false;
        m.pre_engram = null;
    }

    /// CPU join intervals may overlap queued GPU work; the profiler intersects them with GPU idle intervals.
    fn joinEngram(m: *Model, th: std.Thread) void {
        const trace = if (m.eh) |*eh| eh.trace_io else false;
        const t0 = if (trace) coll.Timer.nowNs() else 0;
        th.join();
        if (trace) std.log.info("prefill_io join rank={d} start={d} rows={d} begin_ns={d} end_ns={d}", .{
            m.rank, m.eh.?.ahead_start, m.eh.?.ahead_n, t0, coll.Timer.nowNs(),
        });
    }

    /// Whether the chunk at `start` of n rows has its Engram rows planned by the chunk before (a split chunk then reads
    /// its first Engram layer's rows a layer early, which moves that layer's gathers). Rank 0 sends it with the chunk:
    /// a rank's own plan is reset by the frames it gets between chunks and would order the gathers differently.
    pub fn preRead(m: *const Model, start: usize, n: usize) bool {
        if (!m.ahead_planned) return false;
        if (m.eprefetch) |r| if (r.covers(start, n)) return true;
        return m.eh != null and m.eh.?.ahead_start == start and m.eh.?.ahead_n == n;
    }

    /// A kept prompt state's own bytes (the prompt cache's snapshots; the compressed plane stays in the stream's
    /// extent): one slot's window ring of every layer and positional stores of every ratio-2 layer.
    pub fn snapBytes(m: *const Model) usize {
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        var n: usize = m.rings.len * m.eng.ringBytes();
        for (m.caches.raw_kv[0..m.eng.c.layers], m.caches.raw_score[0..m.eng.c.layers]) |k, sc| {
            if (k != 0) n += pb;
            if (sc != 0) n += pb;
        }
        return n;
    }

    /// A kept state's buffer: with reply states the last dropped one (a free mid-decode waits for the device).
    pub fn snapTake(m: *Model) !gpu.DeviceBuffer {
        if (m.snap_spare) |b| {
            m.snap_spare = null;
            return b;
        }
        return gpu.DeviceBuffer.alloc(m.ctx.d, m.snapBytes());
    }

    pub fn snapGive(m: *Model, b: *gpu.DeviceBuffer) void {
        if (m.snap_reuse and m.snap_spare == null) m.snap_spare = b.* else b.free();
    }

    /// Slot `slot`'s own state into `buf` (save: true) or back from it, in the stream's order (no wait): with the
    /// extent's compressed rows, the state a prompt pass stands in at a chunk end.
    pub fn snapCopy(m: *Model, slot: usize, buf: u64, save: bool) !void {
        const rb = m.eng.ringBytes();
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        var at = buf;
        for (m.rings) |r| {
            try m.copyState(r + slot * rb, at, rb, save);
            at += rb;
        }
        for (m.caches.raw_kv[0..m.eng.c.layers], m.caches.raw_score[0..m.eng.c.layers]) |k, sc| {
            for ([_]u64{ k, sc }) |live| if (live != 0) {
                try m.copyState(live + slot * pb, at, pb, save);
                at += pb;
            };
        }
    }

    /// The compressed rows of positions [0, at) of the extent at `from` copied into the extent at `to` (a kept prompt
    /// resumed in another extent while a live stream holds its own), in the stream's order: every kv-source layer's
    /// codes and scales and its index keys, the rows view() places at those positions.
    pub fn copyExtent(m: *Model, from: usize, to: usize, at: usize) !void {
        const c = m.eng.c;
        const cs = &m.caches;
        for (m.eng.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            if (from % r != 0 or to % r != 0 or at % r != 0) return error.BadView;
            const n = at / r;
            try m.copySpan(cs.comp_codes[i], from / r, to / r, n, c.head_dim / 2);
            try m.copySpan(cs.comp_scales[i], from / r, to / r, n, c.head_dim / 16);
            if (lay.idx_wk != null) {
                try m.copySpan(cs.idx_codes[i], from / r, to / r, n, c.index_head_dim / 2);
                try m.copySpan(cs.idx_scales[i], from / r, to / r, n, c.index_head_dim / 32);
            }
        }
    }

    fn copySpan(m: *Model, plane: u64, from: usize, to: usize, n: usize, row: usize) !void {
        const d = m.ctx.d;
        try gpu.copyD2DAsync(d, m.stream.handle, plane + to * row, plane + from * row, n * row);
    }

    fn copyState(m: *Model, live: u64, kept: u64, bytes: usize, save: bool) !void {
        const d = m.ctx.d;
        const dst = if (save) kept else live;
        const src = if (save) live else kept;
        try gpu.copyD2DAsync(d, m.stream.handle, dst, src, bytes);
    }

    /// Each layer's gate_bias_vl (f32 [experts], the checkpoint's extra file) on the device: Gate.forward's bias at
    /// image-span positions.
    fn loadVisionBias(m: *Model, path: []const u8) !void {
        const core = @import("core");
        var f = try core.safetensors.File.open(m.gpa, m.io, path);
        defer f.close(m.io);
        var nb: [64]u8 = undefined;
        for (m.w.layers, 0..) |*lay, i| {
            const t = f.get(try std.fmt.bufPrint(&nb, "layers.{d}.ffn.gate.bias_vl", .{i})) orelse return error.MissingVisionBias;
            if (!t.is(.f32, &.{m.cfg.experts})) return error.BadVisionBias;
            const dst = try m.arena.take(t.bytes.len);
            const tmp = try m.gpa.dupe(u8, t.bytes); // (a copy out of the file mapping first: see vit.zig)
            defer m.gpa.free(tmp);
            try gpu.copyH2D(m.ctx.d, dst, tmp);
            lay.gate_b_vl = dst;
        }
    }

    /// A request's image rows at most (HIP: what its open reserved, Options.image_rows; CUDA grows its buffer instead).
    pub fn imageRowsCap(m: *const Model) ?usize {
        return if (gpu.backend == .hip) m.image_rows else null;
    }

    /// The filling prompt's image spans (absolute positions, in order) and their rows bf16 [tokens, hidden] from the
    /// host, after fillBegin and before its chunks.
    pub fn setImages(m: *Model, spans: []const prompt.Span, rows: []const u8) !void {
        if (rows.len > 0) {
            if (m.img_buf == null or m.img_buf.?.len < rows.len) {
                if (m.imageRowsCap() != null) return error.TooManyImageRows; // HIP never reallocates (both ranks alike)
                if (m.img_buf) |*b| b.free();
                m.img_buf = null;
                m.img_buf = try gpu.DeviceBuffer.alloc(m.ctx.d, rows.len);
            }
            // after the work already queued (it may read the previous prompt's rows), then a blocking copy: the
            // caller's rows may go once this returns
            try m.stream.synchronize();
            try gpu.copyH2D(m.ctx.d, m.img_buf.?.ptr, rows);
        }
        try m.setSpans(spans);
    }

    /// The filling prompt's image spans over the rows already in img_buf (a pass resumed after a cut-in; setImages).
    pub fn setSpans(m: *Model, spans: []const prompt.Span) !void {
        m.spans.clearRetainingCapacity();
        try m.spans.appendSlice(m.gpa, spans);
        m.ch.spans = m.spans.items;
        m.ch.img_rows = if (m.img_buf) |b| b.ptr else 0;
    }

    pub fn fillBegin(m: *Model, slot: usize, base: usize) !void {
        if (slot >= m.streams) return error.BadSlot;
        m.spans.clearRetainingCapacity();
        m.ch.spans = &.{};
        m.pre_engram = null;
        m.view = try m.caches.view(&m.eng, slot, base);
        for (m.rings, m.ring_view) |r, *v| v.* = r + slot * m.eng.ringBytes();
        m.fill_slot = slot;
        if (m.card) |x| card_state.hipOwns(&x.side, slot);
        if (m.card_fill) |x| x.forget(slot);
    }

    /// Whether the prompt's chunk goes to the card (rank 0 asks; the frame's kind says it to rank 1). Never with
    /// TF_DS_CARD_PREFILL off. plain: no image rows in the prompt, no cut-in.
    pub fn cardTakes(m: *const Model, start: usize, n: usize, replay: usize, plain: bool) bool {
        const x = m.card_fill orelse return false;
        if (m.prefill_kl) |*k| if (k.onHip(start)) return false;
        return x.eligible(start, n, replay, plain);
    }

    /// fillChunk on either rank, on the card when its frame says so.
    pub fn fillEither(m: *Model, on_card: bool, seq: []const i32, start: usize, n: usize, replay: usize, pre_read: bool) !bool {
        if (!on_card) return m.fillChunk(seq, start, n, replay, pre_read);
        const x = m.card_fill orelse return error.NoCard;
        return x.run(m, seq, start, n, replay, pre_read);
    }

    /// The prompt's chunk of n rows from position `start` (seq: the stream's ids through the chunk's end) through every
    /// layer with the served bounded replay (replay = the prompt's length - the window: an encoder-only chunk stops at
    /// the decoder's first layer). A chunk that reaches the head leaves the logits of its last row in ch.head_g and,
    /// drafting, its DSpark taps absorbed into the slot's drafter rings. True when it reached the head. pre_read: rank
    /// 0's preRead for this chunk, which its frame carries to every rank (it orders a split chunk's Engram gathers).
    pub fn fillChunk(m: *Model, seq: []const i32, start: usize, n: usize, replay: usize, pre_read: bool) !bool {
        if (n == 0 or n > m.prefill_chunk or seq.len != start + n) return error.BadChunk;
        try m.coll.configureProducerPoll(n);
        if (m.prefill_kl) |*x| x.begin(start, n, m.ch.spans.len > 0);
        if (m.split_min > 0) {
            const s = splitAt(n, replay -| start, m.ch.cap, m.ch2.?.cap) orelse 0;
            if (s >= m.split_min or n > m.ch.cap) {
                if (s == 0) return error.ChunkTooLong;
                if (m.ptimer == null and m.split_zip) return m.fillSplit(seq, start, n, s, replay, pre_read);
                // a profile times the halves one after the other, each with fillChunk's phases (and without the zip
                // they run so, for comparing its results)
                _ = try m.fillWhole(seq[0 .. start + s], start, s, replay);
                return m.fillWhole(seq, start + s, n - s, replay);
            }
        }
        return m.fillWhole(seq, start, n, replay);
    }

    /// TF_DS_PREFILL_KL, a test: after a chunk of a forced text, on either path and both ranks, the encoder's state it left on
    /// HIP. (A chunk on the card has mirrored it by then.)
    pub fn readState(m: *Model, on_card: bool, start: usize, n: usize) !void {
        const x = if (m.prefill_kl) |*x| x else return;
        if (!x.takes()) return;
        try m.stream.synchronize();
        try x.after(&m.eng, &m.view, m.ring_view, m.rank, on_card, start, n);
    }

    /// Where fillSplit cuts a chunk of n rows whose first `enc` rows are before the replay cut: near n / 2, the first
    /// half encoder-only (<= enc) and each half within its chunk's rows; on a multiple of 128 rows (the window) when
    /// one fits, else of 4 (the compressor's ratio; even, so the second half's cut keeps its parity and the positions
    /// view after it stays 16-byte aligned). Null when no cut fits.
    fn splitAt(n: usize, enc: usize, cap_a: usize, cap_b: usize) ?usize {
        const hi = @min(enc, cap_a);
        const lo = n -| cap_b;
        const mid = @min(n / 2, hi);
        if (mid / 128 * 128 >= lo and mid / 128 * 128 > 0) return mid / 128 * 128;
        if (mid / 4 * 4 >= lo and mid / 4 * 4 > 0) return mid / 4 * 4;
        const up = (lo + 3) / 4 * 4;
        return if (up > 0 and up <= hi) up else null;
    }

    /// fillChunk on one Chunk (m.ch), every gather in place.
    fn fillWhole(m: *Model, seq: []const i32, start: usize, n: usize, replay: usize) !bool {
        m.pre_engram = null;
        const e = &m.eng;
        const c = e.c;
        const ch = &m.ch;
        // an image position's id is negative in the sequence (its n-grams dead for Engram): its embedding's id is the
        // image token's, which its span row then replaces
        const image_id: i64 = if (c.image_token) |t| t else 0;
        for (0..n) |j| m.ids64[j] = if (seq[start + j] < 0) image_id else seq[start + j];
        var shared: prompt.Shared = .{};
        const pt = m.ptimer;
        if (pt) |t| try t.mark(m.stream, .start);
        try prompt.begin(e, ch, m.ids64[0..n], start, m.host_pos);
        if (ch.spans.len > 0) try prompt.embedSpans(e, ch);
        if (pt) |t| try t.mark(m.stream, .embed);
        const taps = m.dr != null;
        var floor: usize = 0;
        var kv_done: ?usize = null;
        // Engram rows read ahead on a thread while the GPU runs the layers before them (the served reader pool's
        // overlap): continuous 3-slot ring when available, else single-chunk read-ahead thread.
        var ahead: ?std.Thread = m.ahead;
        m.ahead = null;
        m.ahead_planned = false;
        defer if (ahead) |th| m.joinEngram(th);
        var ring_active = false;
        if (m.eh) |*eh| {
            if (m.eprefetch) |r| {
                if (ahead) |th| {
                    m.joinEngram(th);
                    ahead = null;
                }
                if (m.fill_seq.len >= start + n and m.fill_seq.ptr == seq.ptr) {
                    r.ensureStarted(eh, c, prompt.engramPrefetchRead, m.fill_seq, start, n) catch {
                        r.stop();
                    };
                    ring_active = r.hasSubchunk(start, n);
                    if (ring_active) m.ahead_planned = (start + n < m.fill_seq.len);
                } else {
                    r.stop();
                }
            }
            if (!ring_active) {
                if (ahead != null and (eh.ahead_start != start or eh.ahead_n != n)) {
                    m.joinEngram(ahead.?);
                    ahead = null;
                }
                if (ahead == null) {
                    eh.ahead_start = start;
                    eh.ahead_n = n;
                    eh.ahead_ready = .{ false, false };
                    eh.ahead_err = null;
                    ahead = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, c, seq, start, n, @as(usize, 0) }) catch null;
                }
            }
        }
        for (0..c.layers) |li| {
            if (m.prefill_kl) |*x| if (x.changes(li)) {
                try m.stream.synchronize();
                try x.apply(e, ch, li, m.ring_view[li]);
            };
            if (li == c.layers / 2) {
                if (!try prompt.replayCut(e, ch, &m.view, &shared, li, replay, m.host_pos)) {
                    // encoder-only: no synchronize either (as at the chunk's end below), so the next chunk's host steps
                    // run while this one's last layers do; the profile alone waits
                    if (pt) |t| {
                        try m.stream.synchronize();
                        try t.finish();
                    }
                    return false;
                }
                floor = replay;
                kv_done = li;
            }
            if (e.w.layers[li].engram_wkv != null) {
                const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                if (ahead) |th| {
                    m.joinEngram(th);
                    ahead = null;
                }
                if (eh.ahead_err) |err| return err;
                try prompt.engramApply(e, ch, eh, li, seq);
                if (!ring_active) {
                    const j = std.mem.indexOfScalar(u16, c.engram_layers.slice(), @intCast(li)).?;
                    const ne = @min(2, c.engram_layers.slice().len);
                    if (j + 1 < ne) {
                        if (!eh.ahead_ready[j + 1])
                            ahead = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, c, seq, start, n, j + 1 }) catch null;
                    } else if (m.fill_seq.len > start + n and m.fill_seq.ptr == seq.ptr) {
                        // the next chunk's rows while this one's layers run
                        const nn = @min(n, m.fill_seq.len - start - n);
                        eh.ahead_start = start + n;
                        eh.ahead_n = nn;
                        eh.ahead_ready = .{ false, false };
                        eh.ahead_err = null;
                        m.ahead_planned = true;
                        m.ahead = std.Thread.spawn(.{}, prompt.engramReadAheadAll, .{ eh, c, m.fill_seq[0 .. start + n + nn], start + n, nn }) catch null;
                    }
                }
                if (pt) |t| try t.mark(m.stream, .engram);
            }
            try prompt.attnMixes(e, ch, li);
            // a DSpark tap reads the streams after the layer's Engram (_forward_k's order), once the mixes have posted
            // the pending MoE gather into them, as a round takes it: the prompt's arithmetic is then the same whether or
            // not the drafter is loaded (a tap before the mixes posted on its own, which the fused mixes do not match bit
            // for bit, U52)
            if (taps) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, ch, j);
            if (pt) |t| try t.mark(m.stream, .mix_attn);
            try prompt.attention(e, ch, &m.view, &shared, li, m.ring_view[li], floor, kv_done != null and kv_done.? == li);
            if (pt) |t| try t.mark(m.stream, .attn);
            try prompt.gather(e, ch, ch.attnOut(e), ch.ga, .at(.prompt_attn, li));
            if (pt) |t| try t.mark(m.stream, .gather_a);
            try prompt.ffnMixes(e, ch, li);
            if (pt) |t| try t.mark(m.stream, .mix_ffn);
            try prompt.moe(e, ch, li);
            if (pt) |t| try t.mark(m.stream, .moe);
            try prompt.gather(e, ch, ch.moeOut(e), ch.gm, .at(.prompt_moe, li));
            if (pt) |t| try t.mark(m.stream, .gather_m);
            prompt.endLayer(ch);
        }
        try m.dumpWindow(ch, seq);
        try prompt.head(e, ch);
        if (pt) |t| try t.mark(m.stream, .head);
        if (m.dr) |*dr| {
            // its taps (the tap layers side by side) into the slot's drafter rings
            const dw = c.hidden;
            for (0..c.dspark_taps.slice().len) |j| try e.ops.copyRows(e.s, prompt.tapRows(e, ch, j), dw * 2, dr.at + j * dw * 2, dr.taps_w * 2, dw * 2, ch.n);
            try dr.absorb(e, ch, &m.dpool.?, m.fill_slot, dr.at, ch.n, ch.start);
        }
        // no synchronize: the next chunk's host steps (its first Engram layer's hashing, table reads and decode, ~0.14 s
        // at 2,048 rows) run while this chunk's kernels do; readers of the results (the prompt's logits) synchronize.
        // The profile (--profile 2) times a chunk to its end, so it alone waits.
        if (pt) |t| {
            try m.stream.synchronize();
            try t.finish();
        }
        return true;
    }

    /// fillSplit, once both halves' Engram rows of layer li are uploaded: the next Engram layer's rows, or the next
    /// chunk's, may be read now (on a thread).
    fn engramAheadNext(m: *Model, li: usize, seq: []const i32, start: usize, n: usize, ahead: *?std.Thread) !void {
        const c = m.eng.c;
        const eh = &m.eh.?;
        const j = std.mem.indexOfScalar(u16, c.engram_layers.slice(), @intCast(li)).?;
        const ne = @min(2, c.engram_layers.slice().len);
        if (j + 1 < ne) {
            if (!eh.ahead_ready[j + 1])
                ahead.* = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, c, seq, start, n, j + 1 }) catch null;
        } else if (m.fill_seq.len > start + n and m.fill_seq.ptr == seq.ptr) {
            const nn = @min(n, m.fill_seq.len - start - n);
            eh.ahead_start = start + n;
            eh.ahead_n = nn;
            eh.ahead_ready = .{ false, false };
            eh.ahead_err = null;
            m.ahead_planned = true;
            m.ahead = std.Thread.spawn(.{}, prompt.engramReadAheadAll, .{ eh, c, m.fill_seq[0 .. start + n + nn], start + n, nn }) catch null;
        }
    }

    /// A chunk as two halves zipped layer by layer (TF_DS_PREFILL_SPLIT): rows [start, start + s) in m.ch, always
    /// encoder-only (s <= replay - start), and [start + s, start + n) in m.ch2. Every step of a half (its Engram rows,
    /// its gate and attention, its FFN) is followed by the other half's previous gather's end and its own gather's begin
    /// (coll.Coll.gatherBegin / gatherEnd), so each gather moves while the GPU runs the other half's next step; the
    /// steps of a layer run A then B, which keeps the caches' and rings' order. At the replay cut the first half stops
    /// and the second runs on alone as fillWhole does. The rows are fillWhole's (as two chunks of s and n - s rows).
    fn fillSplit(m: *Model, seq: []const i32, start: usize, n: usize, s: usize, replay: usize, pre_read: bool) !bool {
        const e = &m.eng;
        const c = e.c;
        const hs = [2]*prompt.Chunk{ &m.ch, &m.ch2.? };
        const image_id: i64 = if (c.image_token) |t| t else 0;
        for (0..n) |j| m.ids64[j] = if (seq[start + j] < 0) image_id else seq[start + j];
        hs[1].spans = hs[0].spans;
        hs[1].img_rows = hs[0].img_rows;
        try prompt.begin(e, hs[0], m.ids64[0..s], start, m.host_pos[0..s]);
        try prompt.begin(e, hs[1], m.ids64[s..n], start + s, m.host_pos[s..n]);
        for (hs) |ch| if (ch.spans.len > 0) try prompt.embedSpans(e, ch);
        var sh: [2]prompt.Shared = .{ .{}, .{} };
        const taps = m.dr != null;
        // Whole chunk's Engram rows read ahead via continuous 3-slot ring or fallback thread (pre_read moves L1 early).
        m.ahead_planned = false;
        var ahead: ?std.Thread = m.ahead;
        m.ahead = null;
        defer if (ahead) |th| m.joinEngram(th);
        var ring_active = false;
        if (m.eh) |*eh| {
            if (m.eprefetch) |r| {
                if (ahead) |th| {
                    m.joinEngram(th);
                    ahead = null;
                }
                if (m.fill_seq.len >= start + n and m.fill_seq.ptr == seq.ptr) {
                    r.ensureStarted(eh, c, prompt.engramPrefetchRead, m.fill_seq, start, n) catch {
                        r.stop();
                    };
                    ring_active = r.hasSubchunk(start, n);
                    if (ring_active) m.ahead_planned = (start + n < m.fill_seq.len);
                } else {
                    r.stop();
                }
            }
            if (!ring_active) {
                if (ahead != null and (eh.ahead_start != start or eh.ahead_n != n)) {
                    m.joinEngram(ahead.?);
                    ahead = null;
                }
                if (ahead == null) {
                    eh.ahead_start = start;
                    eh.ahead_n = n;
                    eh.ahead_ready = .{ false, false };
                    eh.ahead_err = null;
                    ahead = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, c, seq, start, n, @as(usize, 0) }) catch null;
                }
            }
        }
        // Primary pending hidden gather (`pend`) plus per-half side Engram gathers (`pend_e[0..2]`).
        // With inflight=3, a side Engram gather stays live across attention/MoE and is drained only right before
        // engramSum or engramGate reads its destination buffer (or before queuing another gather for the same half).
        const Unpack = prompt_tiles.Unpack;
        var pend: ?coll.Coll.Pending = null;
        var pend_e: [2]?coll.Coll.Pending = .{ null, null };
        var pend_unpack: ?Unpack = null;
        const Zip = struct {
            fn flush(en: *const prompt.Engine, p: *?coll.Coll.Pending, u: *?Unpack) !void {
                if (p.*) |q| {
                    try en.comm.gatherEnd(q, en.s);
                    p.* = null;
                }
                try prompt_tiles.flushUnpack(en, u);
            }
            fn flushHalfSide(en: *const prompt.Engine, pe: *[2]?coll.Coll.Pending, hi: usize) !void {
                if (pe[hi]) |qe| {
                    try en.comm.gatherEnd(qe, en.s);
                    pe[hi] = null;
                }
            }
            fn flushAllSide(en: *const prompt.Engine, pe: *[2]?coll.Coll.Pending) !void {
                for (0..2) |hi| try flushHalfSide(en, pe, hi);
            }
            fn flushAll(en: *const prompt.Engine, p: *?coll.Coll.Pending, pe: *[2]?coll.Coll.Pending, u: *?Unpack) !void {
                try flush(en, p, u);
                try flushAllSide(en, pe);
            }
            fn queueSide(en: *const prompt.Engine, p: *?coll.Coll.Pending, pe: *[2]?coll.Coll.Pending, hi: usize, u: *?Unpack, site: coll.Site, x: prompt.EngramXchg) !void {
                // Only this half's previous Engram gather shares its buffer; the other half's ekg is disjoint.
                try flushHalfSide(en, pe, hi);
                if (p.*) |q| {
                    if (en.comm.canQueue(q, site.phase, x.send, x.recv, x.count, x.dtype, en.s)) {
                        pe[hi] = try en.comm.gatherBegin(site, x.send, x.recv, x.count, x.dtype, en.s);
                        return;
                    }
                } else {
                    const other = pe[1 - hi];
                    if (other == null or en.comm.canQueue(other.?, site.phase, x.send, x.recv, x.count, x.dtype, en.s)) {
                        pe[hi] = try en.comm.gatherBegin(site, x.send, x.recv, x.count, x.dtype, en.s);
                        return;
                    }
                }
                // Capacity or non-bulk fallback: drain older pending gathers, then start this side Engram gather.
                try flushAll(en, p, pe, u);
                pe[hi] = try en.comm.gatherBegin(site, x.send, x.recv, x.count, x.dtype, en.s);
            }
            fn next(en: *const prompt.Engine, p: *?coll.Coll.Pending, pe: *[2]?coll.Coll.Pending, u: *?Unpack, site: coll.Site, src: u64, dst: u64, count: usize, dtype: coll.DType) !void {
                // Disjoint DMA tickets overlap whenever bulk queue has a free slot; only drain side Engram if capacity is full.
                if (p.*) |q| {
                    if (en.comm.canQueue(q, site.phase, src, dst, count, dtype, en.s)) {
                        const next_pending = try en.comm.gatherBegin(site, src, dst, count, dtype, en.s);
                        try en.comm.gatherEnd(q, en.s);
                        try prompt_tiles.flushUnpack(en, u);
                        p.* = next_pending;
                        return;
                    }
                }
                try flush(en, p, u);
                if (pe[0] != null or pe[1] != null) {
                    const ref = pe[0] orelse pe[1].?;
                    if (!en.comm.canQueue(ref, site.phase, src, dst, count, dtype, en.s)) {
                        try flushAllSide(en, pe);
                    }
                }
                p.* = try en.comm.gatherBegin(site, src, dst, count, dtype, en.s);
            }
            fn nextHidden(en: *const prompt.Engine, ch: *const prompt.Chunk, p: *?coll.Coll.Pending, pe: *[2]?coll.Coll.Pending, u: *?Unpack, site: coll.Site, src: u64, dst: u64) !void {
                const count = ch.n * en.c.hidden;
                try next(en, p, pe, u, site, src, dst, count, .f32);
            }
            fn hasSide(pe: [2]?coll.Coll.Pending) bool {
                return pe[0] != null or pe[1] != null;
            }
            fn sideCount(pe: [2]?coll.Coll.Pending) usize {
                return @as(usize, @intFromBool(pe[0] != null)) + @as(usize, @intFromBool(pe[1] != null));
            }
        };
        const cut = c.layers / 2;
        var tq: [2]u64 = .{ 0, 0 }; // a profile's Engram clocks (engramRows to engramGate)
        const halves = prompt.engramHalves(e); // the Engram exchange in two column-half gathers (TP2 on HIP)
        const engram_pipe = halves and e.comm.directBuffers() and m.engram_pipe;
        const EarlyEngram = struct {
            // halves: a half's Engram rows of layer li (the next layer's: they depend on the tokens only) uploaded and
            // projected, then its phase-0 gather begun (the step before's gather ends); the pending MoE post waits for
            // layer li itself
            fn rows(mm: *Model, eh: *prompt.EngramHost, ahead_: *?std.Thread, ch: *prompt.Chunk, li: usize, sq: []const i32, t: *u64, p: *?coll.Coll.Pending, pe: *[2]?coll.Coll.Pending, u: *?Unpack) !void {
                const en = &mm.eng;
                if (ahead_.*) |th| {
                    mm.joinEngram(th);
                    ahead_.* = null;
                }
                if (eh.ahead_err) |err| return err;
                t.* = try prompt.engramRows(en, ch, eh, li, sq, true, false);
                const x = prompt.engramXchg(en, ch, li, 0);
                try Zip.next(en, p, pe, u, .at(.prompt_engram, li), x.send, x.recv, x.count, x.dtype);
            }
            fn rowsSide(mm: *Model, eh: *prompt.EngramHost, ahead_: *?std.Thread, ch: *prompt.Chunk, hi: usize, li: usize, sq: []const i32, t: *u64, p: *?coll.Coll.Pending, pe: *[2]?coll.Coll.Pending, u: *?Unpack) !void {
                const en = &mm.eng;
                if (ahead_.*) |th| {
                    mm.joinEngram(th);
                    ahead_.* = null;
                }
                if (eh.ahead_err) |err| return err;
                t.* = try prompt.engramRows(en, ch, eh, li, sq, true, false);
                const x = prompt.engramXchg(en, ch, li, 0);
                try Zip.queueSide(en, p, pe, hi, u, .at(.prompt_engram, li), x);
            }
        };
        var early_rows: usize = std.math.maxInt(usize); // legacy early-rows tracker (when !engram_pipe)
        var pipe_phase0_done: usize = std.math.maxInt(usize); // Engram layer whose phase-0 gathers were queued early
        var pipe_phase1_done: usize = std.math.maxInt(usize); // Engram layer whose phase-1 gathers were queued early
        for (0..cut) |li| {
            if (m.prefill_kl) |*x| if (x.changes(li)) {
                try Zip.flushAll(e, &pend, &pend_e, &pend_unpack);
                try m.stream.synchronize();
                for (hs) |ch| try x.apply(e, ch, li, m.ring_view[li]);
            };
            const lay = e.w.layers[li];
            // Overlap phase-0 and phase-1 Engram gathers in side tickets alongside hidden gathers.
            const pipe_rows_at_0 = engram_pipe and li == 0 and pre_read and cut > 1 and e.w.layers[1].engram_wkv != null;
            const pipe_rows_at_moe = engram_pipe and li + 2 < cut and e.w.layers[li + 2].engram_wkv != null and
                (pre_read or li + 2 != c.engram_layers.slice()[0]);
            const early = !engram_pipe and halves and li + 1 < cut and e.w.layers[li + 1].engram_wkv != null and
                (pre_read or li + 1 != c.engram_layers.slice()[0]);
            if (lay.engram_wkv) |ew| {
                if (pipe_phase1_done != li) {
                    const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                    if (early_rows != li and pipe_phase0_done != li) {
                        if (ahead) |th| {
                            m.joinEngram(th);
                            ahead = null;
                        }
                        if (eh.ahead_err) |err| return err;
                        const pre_hit = if (m.pre_engram) |pe| (halves and pe.seq_ptr == seq.ptr and pe.start == start and pe.n == n and pe.s == s and pe.li == li) else false;
                        const pre_tq = if (pre_hit) m.pre_engram.?.tq else .{ 0, 0 };
                        if (pre_hit) m.pre_engram = null;
                        for (hs, &tq, 0..) |ch, *t, hi| {
                            if (pre_hit) {
                                try prompt.engramPost(e, ch);
                                t.* = pre_tq[hi];
                            } else {
                                t.* = try prompt.engramRows(e, ch, eh, li, seq, halves, true);
                            }
                            if (halves) {
                                const x = prompt.engramXchg(e, ch, li, 0);
                                try Zip.next(e, &pend, &pend_e, &pend_unpack, .at(.prompt_engram, li), x.send, x.recv, x.count, x.dtype);
                            } else try Zip.next(e, &pend, &pend_e, &pend_unpack, .at(.prompt_engram, li), ch.engramOut(e, ew.n), ch.ekg, ch.n * ew.n, .f32);
                        }
                        if (!ring_active) try m.engramAheadNext(li, seq, start, n, &ahead);
                    }
                    // halves: each half's bf16 sums once its phase-0 gather has ended, then their gather
                    if (halves) for (hs, 0..) |ch, hi| {
                        try Zip.flushHalfSide(e, &pend_e, hi);
                        try prompt.engramSum(e, ch, li);
                        const x = prompt.engramXchg(e, ch, li, 1);
                        try Zip.next(e, &pend, &pend_e, &pend_unpack, .at(.prompt_engram, li), x.send, x.recv, x.count, x.dtype);
                    };
                }
            }
            const pre_l1 = pipe_rows_at_0 and if (m.pre_engram) |pe| (pe.seq_ptr == seq.ptr and pe.start == start and pe.n == n and pe.s == s and pe.li == 1) else false;
            const pre_l1_tq = if (pre_l1) m.pre_engram.?.tq else .{ 0, 0 };
            if (pipe_rows_at_0) m.pre_engram = null;
            for (hs, &sh, &tq, 0..) |ch, *shh, *t, hi| {
                if (pipe_rows_at_0) {
                    // Stagger hs[0] and hs[1] phase-0 L1 Engram across L0 halves so at most one L1 side ticket is active at a time.
                    if (pre_l1) {
                        t.* = pre_l1_tq[hi];
                        const x = prompt.engramXchg(e, ch, 1, 0);
                        try Zip.queueSide(e, &pend, &pend_e, hi, &pend_unpack, .at(.prompt_engram, 1), x);
                    } else {
                        const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                        try EarlyEngram.rowsSide(m, eh, &ahead, ch, hi, 1, seq, t, &pend, &pend_e, &pend_unpack);
                    }
                    if (hi == 1) {
                        if (!ring_active) try m.engramAheadNext(1, seq, start, n, &ahead);
                        pipe_phase0_done = 1;
                    }
                }
                if (lay.engram_wkv != null) {
                    // Drain only this half's side Engram gather right before engramGate reads its buffer.
                    try Zip.flushHalfSide(e, &pend_e, hi);
                    if (halves) try prompt.engramPost(e, ch); // (the early rows left the pending MoE post for here)
                    try prompt.engramGate(e, ch, &m.eh.?, li, if (halves) .halves else .whole, t);
                }
                try prompt.attnMixes(e, ch, li);
                // Only the second half reaches the decoder; its taps may share the step-local scratch.
                if (taps and hi == 1) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, ch, j);
                // Keep prompt_tiles enabled even when a side Engram ticket is in flight if the bulk queue can overlap them.
                const attn_tiled = blk: {
                    const split_idx = (try prompt.indexRowPlan(e, ch, li)) != null;
                    if (Zip.hasSide(pend_e) and split_idx) {
                        const ref = pend_e[0] orelse pend_e[1].?;
                        if (Zip.sideCount(pend_e) > 1 or (pend != null and !e.comm.canQueue(ref, .prompt_index, ch.cidx, ch.cidx, ch.n * 256, .i64, e.s))) {
                            try Zip.flushAllSide(e, &pend_e);
                        }
                    }
                    if (try prompt_tiles.attention(e, ch, &m.view, shh, li, m.ring_view[li], &pend, &pend_unpack)) break :blk true;
                    break :blk false;
                };
                if (!attn_tiled) {
                    if (Zip.hasSide(pend_e) and (try prompt.indexRowPlan(e, ch, li)) != null) {
                        // Drain side gathers only if queue cannot hold pend + side + prompt_index simultaneously.
                        const ref = pend_e[0] orelse pend_e[1].?;
                        if (Zip.sideCount(pend_e) > 1 or (pend != null and !e.comm.canQueue(ref, .prompt_index, ch.cidx, ch.cidx, ch.n * 256, .i64, e.s))) {
                            try Zip.flushAllSide(e, &pend_e);
                        }
                    }
                    try prompt.attentionPreparePending(e, ch, &m.view, shh, li, m.ring_view[li], 0, false, &pend);
                    if (pend == null) try prompt_tiles.flushUnpack(e, &pend_unpack);
                    const lay_a = e.w.layers[li];
                    if (prompt.two2d(e)) |t2| try t2.woB(e, ch, lay_a) else {
                        try prompt.attentionOutputRange(e, ch, li, 0, ch.n);
                        if (lay_a.wo_b_edit) |ed| try dense.edit(e.dk orelse return error.NoDenseKernels, e.s, ed, ch.attnOut(e), e.c.hidden, ch.attnOut(e), e.c.hidden, e.c.hidden, ch.n, false);
                    }
                    try Zip.nextHidden(e, ch, &pend, &pend_e, &pend_unpack, .at(.prompt_attn, li), ch.attnOut(e), ch.ga);
                }
            }
            // Evaluated AFTER pipe_rows_at_0 so L1 pipelines phase-1 behind L0 MoE too.
            const pipe_sum_at_moe = engram_pipe and li + 1 < cut and e.w.layers[li + 1].engram_wkv != null and
                pipe_phase0_done == li + 1;
            if (early) {
                try EarlyEngram.rows(m, &m.eh.?, &ahead, hs[0], li + 1, seq, &tq[0], &pend, &pend_e, &pend_unpack);
                early_rows = li + 1;
            }
            for (hs, 0..) |ch, hi| {
                if (pipe_rows_at_moe) {
                    const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                    try EarlyEngram.rowsSide(m, eh, &ahead, ch, hi, li + 2, seq, &tq[hi], &pend, &pend_e, &pend_unpack);
                    if (hi == 1) {
                        if (!ring_active) try m.engramAheadNext(li + 2, seq, start, n, &ahead);
                        pipe_phase0_done = li + 2;
                    }
                } else if (pipe_sum_at_moe) {
                    // Drain only this half's phase-0 gather immediately before engramSum reads ch.ekg.
                    try Zip.flushHalfSide(e, &pend_e, hi);
                    try prompt.engramSum(e, ch, li + 1);
                    const x = prompt.engramXchg(e, ch, li + 1, 1);
                    try Zip.queueSide(e, &pend, &pend_e, hi, &pend_unpack, .at(.prompt_engram, li + 1), x);
                    if (hi == 1) pipe_phase1_done = li + 1;
                }
                try prompt.ffnMixes(e, ch, li);
                if (try prompt_tiles.moe(e, ch, li, &pend, &pend_unpack)) {
                    // tiled moe queued gm and drained prior pend while keeping side Engram alive
                } else {
                    try prompt.moe(e, ch, li);
                    try Zip.nextHidden(e, ch, &pend, &pend_e, &pend_unpack, .at(.prompt_moe, li), ch.moeOut(e), ch.gm);
                }
                prompt.endLayer(ch);
                if (early and hi == 0) {
                    try EarlyEngram.rows(m, &m.eh.?, &ahead, hs[1], li + 1, seq, &tq[1], &pend, &pend_e, &pend_unpack);
                    if (!ring_active) try m.engramAheadNext(li + 1, seq, start, n, &ahead);
                }
            }
        }
        // A's cut (its layer-cut mixes and kv source: A's own gathered rows only) while B's last MoE gather moves
        const a_past = try prompt.replayCut(e, hs[0], &m.view, &sh[0], cut, replay, m.host_pos[0..s]);
        // Overlap next chunk's rank-local L1 engramRows (~10.6 ms GEMMs) with B's final L19 MoE RDMA gather!
        // Safe because replayCut(hs[1]) never reads or writes hs[0..1].ek / hs[0..1].ekg, and engramRows is rank-local.
        m.pre_engram = null;
        if (!a_past and engram_pipe and cut > 1 and e.w.layers[1].engram_wkv != null and
            hs[0].spans.len == 0 and m.fill_seq.ptr == seq.ptr and start + n < replay and
            start + n < m.fill_seq.len)
        {
            if (m.eh) |*eh| if (m.eprefetch) |ring| {
                const next_start = start + n;
                const next_n = @min(n, m.fill_seq.len - next_start);
                if (splitAt(next_n, replay -| next_start, hs[0].cap, hs[1].cap)) |next_s| {
                    if ((next_s >= m.split_min or next_n > hs[0].cap) and ring.isLayerReady(next_start, next_n, 0)) {
                        const save0_start = hs[0].start;
                        const save0_n = hs[0].n;
                        const save1_start = hs[1].start;
                        const save1_n = hs[1].n;
                        defer {
                            hs[0].start = save0_start;
                            hs[0].n = save0_n;
                            hs[1].start = save1_start;
                            hs[1].n = save1_n;
                        }
                        hs[0].start = next_start;
                        hs[0].n = next_s;
                        hs[1].start = next_start + next_s;
                        hs[1].n = next_n - next_s;
                        const next_seq = m.fill_seq[0 .. next_start + next_n];
                        const t0 = try prompt.engramRows(e, hs[0], eh, 1, next_seq, true, false);
                        const t1 = try prompt.engramRows(e, hs[1], eh, 1, next_seq, true, false);
                        m.pre_engram = .{ .seq_ptr = m.fill_seq.ptr, .start = next_start, .n = next_n, .s = next_s, .li = 1, .tq = .{ t0, t1 } };
                    }
                }
            };
        }
        try Zip.flushAll(e, &pend, &pend_e, &pend_unpack);
        if (a_past) return error.SplitPastReplay;
        const ch = hs[1];
        if (!try prompt.replayCut(e, ch, &m.view, &sh[1], cut, replay, m.host_pos[s..n])) return false;
        for (cut..c.layers) |li| {
            try prompt.attnMixes(e, ch, li);
            if (taps) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, ch, j); // (after the mixes, U52)
            try prompt.attention(e, ch, &m.view, &sh[1], li, m.ring_view[li], replay, li == cut);
            try prompt.gather(e, ch, ch.attnOut(e), ch.ga, .at(.prompt_attn, li));
            try prompt.ffnMixes(e, ch, li);
            try prompt.moe(e, ch, li);
            try prompt.gather(e, ch, ch.moeOut(e), ch.gm, .at(.prompt_moe, li));
            prompt.endLayer(ch);
        }
        try m.dumpWindow(ch, seq);
        try prompt.head(e, ch);
        // the prompt's logits where promptLogits reads them (shared on split chunks)
        if (m.ch.head_g != ch.head_g) try gpu.copyD2DAsync(e.d, e.s.handle, m.ch.head_g, ch.head_g, e.world * e.w.head.n * 4);
        if (m.dr) |*dr| {
            const dw = c.hidden;
            for (0..c.dspark_taps.slice().len) |j| try e.ops.copyRows(e.s, prompt.tapRows(e, ch, j), dw * 2, dr.at + j * dw * 2, dr.taps_w * 2, dw * 2, ch.n);
            try dr.absorb(e, ch, &m.dpool.?, m.fill_slot, dr.at, ch.n, ch.start);
        }
        return true;
    }

    /// TF_DS_WINDOW_LOGITS=DIR: before the head, every row the chunk took through the decoder (the replay window) gets
    /// its logits, 16 rows at a time as a round's head (a collective: every rank runs it); rank 0 writes
    /// DIR/<k>-<start>-<n>.bin: u32 n, u32 vocab, u64 start, i32 ids[n + 1] (the rows' tokens and the one after them,
    /// -1 past the prompt), f32 logits[n][vocab] in vocabulary order. For comparing two settings teacher-forced.
    /// TF_DS_PREFILL_KL takes the same rows' logits, on rank 0 to its sink and no file.
    pub fn dumpWindow(m: *Model, ch: *prompt.Chunk, seq: []const i32) !void {
        if (m.window_dir == null and m.prefill_kl == null) return;
        const e = &m.eng;
        const hn = e.w.head.n;
        const world = e.world;
        const vocab = world * hn;
        const n = ch.n;
        const d = m.ctx.d;
        if (m.window_l == null) m.window_l = try gpu.DeviceBuffer.alloc(d, 16 * hn * 4);
        if (m.window_g == null) m.window_g = try gpu.DeviceBuffer.alloc(d, world * 16 * hn * 4);
        const head_bytes = 16 + (n + 1) * 4;
        const bytes = try m.gpa.alignedAlloc(u8, .@"4", head_bytes + n * vocab * 4);
        defer m.gpa.free(bytes);
        const logits = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(bytes[head_bytes..])));
        const blk = try m.gpa.alloc(f32, world * 16 * hn);
        defer m.gpa.free(blk);
        var r0: usize = 0;
        while (r0 < n) : (r0 += 16) {
            const rows = @min(16, n - r0);
            try prompt.windowLogits(e, ch, r0, rows, try m.window_l.?.at(0), try m.window_g.?.at(0));
            try m.stream.synchronize();
            try gpu.copyD2H(d, std.mem.sliceAsBytes(blk[0 .. world * rows * hn]), try m.window_g.?.at(0));
            for (0..rows) |r| for (0..world) |k| {
                @memcpy(logits[(r0 + r) * vocab + k * hn ..][0..hn], blk[(k * rows + r) * hn ..][0..hn]);
            };
        }
        if (m.rank == 0) if (m.prefill_kl) |*x| if (x.sink) |k| try k.take(k.ctx, ch.start, n, logits);
        const dir = m.window_dir orelse return;
        m.window_k += 1;
        if (m.rank != 0) return;
        std.mem.writeInt(u32, bytes[0..4], @intCast(n), .little);
        std.mem.writeInt(u32, bytes[4..8], @intCast(vocab), .little);
        std.mem.writeInt(u64, bytes[8..16], ch.start, .little);
        for (0..n + 1) |i| {
            const p = ch.start + i;
            const id: i32 = if (p < seq.len) seq[p] else -1;
            std.mem.writeInt(i32, bytes[16 + i * 4 ..][0..4], id, .little);
        }
        var name: [256]u8 = undefined;
        const path = try std.fmt.bufPrint(&name, "{s}/{d:0>3}-{d}-{d}.bin", .{ dir, m.window_k, ch.start, n });
        try std.Io.Dir.cwd().writeFile(m.io, .{ .sub_path = path, .data = bytes });
    }

    /// The prompt's logits (its last row's, the ranks' columns in rank order) after a fill's last chunk.
    pub fn promptLogits(m: *const Model) u64 {
        return m.ch.head_g;
    }

    /// One round over every stream's window (rows.windows, each with its stream's slot and extent), then each window
    /// whose stream drafts has its rows' taps absorbed into its slot's drafter rings at its positions (the served
    /// eager absorb: rows past the ones the round keeps sit where the drafter never reads, and the next window
    /// overwrites them). absorb[i]: window i's stream drafts. `read`: the overlapped readback; `head`: round.HeadMode.
    pub fn verify(m: *Model, rows: round.Rows, absorb: []const bool, read: VerifyRead, head: round.HeadMode) !void {
        return m.verifyRound(rows, absorb, read, head) catch |err| if (m.roundCard()) |x| x.verifyFailed(m, err) else err;
    }

    fn verifyRound(m: *Model, rows: round.Rows, absorb: []const bool, read: VerifyRead, head: round.HeadMode) !void {
        const e = &m.eng;
        const R = rows.ids.len;
        m.read_ready = .none;
        m.cand_fell_back = false;
        // TF_DS_HEAD_ARGMAX: off forces the full gather; check runs each path beside its halves' merge
        m.rd.head = if (m.head_argmax == .off) .full else switch (head) {
            .argmax => if (m.head_argmax == .check) .check else .argmax,
            .candidates => if (m.head_argmax == .check) .check_candidates else .candidates,
            else => head,
        };
        m.rd.want = @intCast(@min(rows.want, std.math.maxInt(u8)));
        m.rd.amax = m.amax;
        if (m.prof) try m.stream.synchronize(); // (the GPU idle, so the issue time shows whether the host keeps it fed)
        const t0 = m.now();
        if (m.roundCard()) |x| try x.queue(m, rows) else try round.forward(e, &m.rd, &m.ch, &m.caches, m.rings, if (m.eh) |*x| x else null, &.{}, rows, m.context_cap, null, if (m.graphs) |*g| g else null);
        // check mode: argmaxRows over the full logits (the check's reference), after the round's own head work
        if (m.rd.head == .check) try m.ops.argmaxRows(m.stream, m.rd.logits, m.vocab, m.vocab, R, m.amax_ref);
        if (m.prof) {
            m.t_enqueue = m.now() - t0;
            try m.stream.synchronize();
            m.t_forward = m.now() - t0;
            if (m.timer) |t| try t.finish();
            if (m.rd.clk != 0) {
                var h: [1 + 2 * round.Round.max_clocks]u64 = undefined;
                const d = m.ctx.d;
                try gpu.copyD2H(d, std.mem.sliceAsBytes(&h), m.rd.clk);
                const n = @min(h[0], round.Round.max_clocks);
                for (1..n) |i| {
                    const tag = h[2 + 2 * i] & 0xff;
                    m.clk_ph[tag] += h[1 + 2 * i] -% h[1 + 2 * (i - 1)];
                    m.clk_cnt[tag] += 1;
                }
                m.clk_rounds += 1;
            }
        }
        // `read` (non-profiling, not .none): the readback is enqueued before absorbMany; ev_head's sync overlaps it.
        const cand = m.rd.head == .candidates or m.rd.head == .check_candidates;
        const overlap = !m.prof and (read != .none or cand) and m.ev_head != null;
        if (overlap) {
            if (cand) {
                const bytes = R * e.world * round.cand_stride;
                const dev: gpu.DeviceBuffer = .{ .d = m.ctx.d, .ptr = m.rd.hcr, .len = bytes };
                try dev.downloadAsync(0, m.cand_buf.?.bytes[0..bytes], m.stream.handle);
            }
            switch (read) {
                .none, .candidates => {},
                .argmax => if (m.rd.head == .full) try m.ops.argmaxRows(m.stream, m.rd.logits, m.vocab, m.vocab, R, m.amax), // (else the round's head wrote it)
                .logits => {
                    const bytes = R * m.vocab * @sizeOf(f32);
                    const dev: gpu.DeviceBuffer = .{ .d = m.ctx.d, .ptr = m.rd.logits, .len = bytes };
                    try dev.downloadAsync(0, m.logits_buf.?.bytes[0..bytes], m.stream.handle);
                },
            }
            try m.ev_head.?.record(m.stream);
        }
        const t1 = m.now();
        if (m.dr) |*dr| {
            const wins = rows.windows orelse return error.BadRound;
            var items: [max_streams]draft.Item = undefined;
            var n: usize = 0;
            for (wins, absorb) |win, yes| {
                if (!yes) continue;
                items[n] = .{ .slot = @intCast(rows.slots.?[win.row]), .taps = m.rd.taps + win.row * dr.taps_w * 2, .n = win.n, .start = @intCast(rows.pos[win.row]) };
                n += 1;
            }
            if (n > 0) try dr.absorbMany(e, &m.ch, &m.dpool.?, items[0..n]);
        }
        if (overlap) {
            try m.ev_head.?.synchronize();
        } else {
            try m.stream.synchronize();
        }
        if (m.roundCard()) |x| try x.finish(m, rows);
        // a gather inside the round that gave up (a captured proxy gather past its deadline: its stretch ran on with
        // the peer's half missing) fails the round here, before any of its logits are read
        try m.coll.check();
        if (m.rd.head == .check) try m.checkHeadArgmax(R);
        if (m.tile_select == .check) try round.checkTileSelect(e, &m.rd);
        if (m.dense_fuse == .check) try round.checkDenseFuse(e, &m.rd);
        if (m.round_index == .check or m.split_keys == .check) try round.checkIndexRows(e, &m.rd);
        if (m.round_engram == .check) try round.checkEngramRows(e, &m.rd);
        if (cand) {
            // TF_DS_HEAD_ARGMAX sampled rows: candidates to the host; a rank-0 NaN flag falls back to the full gather
            if (!overlap) {
                const bytes = R * e.world * round.cand_stride;
                try gpu.copyD2H(m.ctx.d, m.cand_buf.?.bytes[0..bytes], m.rd.hcr);
            }
            var flagged = false;
            for (0..e.world) |k| {
                for (0..R) |r| {
                    if (round.candFlag(m.cand_buf.?.bytes, k, R, r) != 0) flagged = true;
                }
            }
            if (flagged) {
                m.cand_fell_back = true;
                if (m.rd.head == .candidates) {
                    if (m.roundCard()) |x| try x.logits(m, rows) else try m.fullHeadGather(R);
                } else if (!(overlap and read == .logits)) {
                    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(m.logits[0..R * m.vocab]), m.rd.logits);
                }
            }
        }
        if (overlap and read != .none) m.read_ready = read else if (m.cand_fell_back) m.read_ready = .logits;
        if (m.prof) m.t_absorb = m.now() - t1;
    }

    /// TF_DS_HEAD_ARGMAX's sampled rows on a rank-0 NaN flag: this round's full head gather, then its rows on the host.
    fn fullHeadGather(m: *Model, R: usize) !void {
        const e = &m.eng;
        try m.rd.hasAll();
        if (e.world != 2) return error.NotPortedYet;
        const hn = e.w.head.n;
        const hl = e.sendOf(m.rd.hl, m.rd.hg, R * hn * @sizeOf(f32));
        try e.gatherF32(hl, m.rd.hg, R * hn, .at(.round_head, e.w.layers.len));
        for (0..e.world) |k| try e.ops.copyRows(e.s, m.rd.hg + k * R * hn * 4, hn * 4, m.rd.logits + k * hn * 4, e.world * hn * 4, hn * 4, R);
        try m.stream.synchronize();
        try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(m.logits[0 .. R * m.vocab]), m.rd.logits);
    }

    /// TF_DS_HEAD_ARGMAX=check: the halves' merged tokens against argmaxRows' on the full logits; a difference fatal.
    fn checkHeadArgmax(m: *Model, R: usize) !void {
        const got = m.amax_buf.?.slice(u32)[0..R];
        const want = m.amax_ref_buf.?.slice(u32)[0..R];
        for (got, want, 0..) |g, w, r| {
            if (g == w) continue;
            std.log.err("dsv41: TF_DS_HEAD_ARGMAX=check: row {d}: the halves' merge gives {d}, argmaxRows on the full logits {d}", .{ r, g, w });
            return error.HeadArgmaxMismatch;
        }
    }

    /// The scheduler's cost profile (lane admission and draft depth): the measured one when TF_DS_ROUND_MS /
    /// TF_DS_DRAFT_MS give it, else GB10's reference.
    pub fn costs(m: *const Model) draft.scheduler_costs.Profile {
        return .{ .round_ms = m.round_ms, .draft_ms = m.draft_ms };
    }

    /// The rounds' GPU clocks (a profile): the forward's start and each stretch's ends, for its gaps.
    pub fn useClock(m: *Model, marks: u8) !void {
        if (marks != 0 and m.roundCard() != null) return error.ClockNeedsIgpuRounds;
        m.rd.clk_marks = marks == 1 or marks == 3;
        m.rd.clk_ratio = if (marks == 3) 2 else null;
        m.rd.clk_layers = marks == 2 or marks == 3;
        if (m.rd.clk == 0) m.rd.clk = try m.arena.take((1 + 2 * round.Round.max_clocks) * 8);
    }

    /// The rounds' GPU time by phase (eager rounds; --profile 2): a timer on the round.
    pub fn usePhaseTimer(m: *Model) !void {
        if (!m.phase_timer) return error.PhaseTimerNotInHandshake; // (Options.phase_timer at open)
        if (m.timer != null) return;
        const t = try m.gpa.create(round.PhaseTimer);
        errdefer m.gpa.destroy(t);
        t.* = try round.PhaseTimer.init(m.gpa, m.ctx.d);
        m.timer = t;
        const pt = try m.gpa.create(round.PhaseTimer);
        errdefer m.gpa.destroy(pt);
        pt.* = try round.PhaseTimer.init(m.gpa, m.ctx.d);
        m.ptimer = pt;
        m.rd.timer = t;
    }

    /// The monotonic clock (ns).
    pub fn now(m: *const Model) u64 {
        return @intCast(std.Io.Timestamp.now(m.io, .awake).nanoseconds);
    }

    /// The round's logits, R rows of the vocabulary, on the host (after verify).
    /// The round's greedy tokens, R rows (the device's argmax of the round's logits, as sampling.argmax), on the host.
    pub fn roundArgmax(m: *Model, R: usize) ![]const u32 {
        if (m.read_ready == .argmax) {
            m.read_ready = .none;
            return m.amax_buf.?.slice(u32)[0..R];
        }
        if (m.rd.head != .full) { // TF_DS_HEAD_ARGMAX: the round's head merged the halves' argmax into amax
            try m.stream.synchronize();
            return m.amax_buf.?.slice(u32)[0..R];
        }
        try m.ops.argmaxRows(m.stream, m.rd.logits, m.vocab, m.vocab, R, m.amax);
        try m.stream.synchronize();
        return m.amax_buf.?.slice(u32)[0..R];
    }

    pub fn roundLogits(m: *Model, R: usize) ![]const f32 {
        if (m.rd.head != .full and m.rd.head != .check_candidates and !m.cand_fell_back) return error.NoFullLogits; // (the round's head took a halves' path and gathered no logits)
        if (m.read_ready == .logits) {
            m.read_ready = .none;
            return m.logits[0 .. R * m.vocab];
        }
        const d = m.ctx.d;
        try m.stream.synchronize();
        try gpu.copyD2H(d, std.mem.sliceAsBytes(m.logits[0 .. R * m.vocab]), m.rd.logits);
        return m.logits[0 .. R * m.vocab];
    }

    /// TF_DS_HEAD_ARGMAX's sampled round candidates: the recv buffer [world, R] rows of round.cand_stride bytes.
    pub fn roundCandidates(m: *Model, R: usize) ![]const u8 {
        if (m.rd.head != .candidates and m.rd.head != .check_candidates) return error.NoCandidates;
        return m.cand_buf.?.bytes[0 .. R * m.eng.world * round.cand_stride];
    }

    /// The round's effective head mode (TF_DS_HEAD_ARGMAX=off forces .full; =check runs both paths).
    pub fn headMode(m: *const Model) round.HeadMode {
        return m.rd.head;
    }

    /// Whether a candidate round's rank 0 half held a NaN in the first `want` values: verify ran the full gather.
    pub fn headFellBack(m: *const Model) bool {
        return m.cand_fell_back;
    }

    /// Row `r` of the round's logits on the host (after verify): a constrained greedy row whose argmax its grammar refused.
    pub fn roundLogitsRow(m: *Model, r: usize) ![]const f32 {
        if (m.rd.head != .full and m.rd.head != .check_candidates and !m.cand_fell_back) return error.NoFullLogits;
        const d = m.ctx.d;
        try m.stream.synchronize();
        const V = m.vocab;
        try gpu.copyD2H(d, std.mem.sliceAsBytes(m.logits[r * V ..][0..V]), m.rd.logits + r * V * @sizeOf(f32));
        return m.logits[r * V ..][0..V];
    }

    /// The prompt's logits on the host (after a fill's last chunk).
    pub fn promptLogitsHost(m: *Model) ![]const f32 {
        const d = m.ctx.d;
        try m.stream.synchronize();
        try m.coll.check();
        try gpu.copyD2H(d, std.mem.sliceAsBytes(m.logits[0..m.vocab]), m.ch.head_g);
        return m.logits[0..m.vocab];
    }

    /// Whether a pass may carry the streams' sampling keys (draft.Drafter.races); both ranks run one kit.
    pub fn draftRaces(m: *const Model) bool {
        return if (m.dr) |*dr| dr.races(&m.eng) else false;
    }

    /// TF_DS_DRAFT_VOCAB's lists: the order from TF_DS_DRAFT_VOCAB_FILE. What cannot run it is refused, not left out: the
    /// peer would score another list.
    fn draftLists(m: *Model, o: Options, arms: short_vocab.Arms) !short_vocab.Lists {
        const c = &m.cfg;
        const able = gpu.backend == .hip and o.world == 2 and o.drafts and c.hidden == tri_aux.short_d and c.markov_rank == tri_aux.short_rank;
        if (!able or short_vocab.Kernels.of(&try hip_load.aux(m.kit, m.aux_which)) == null) {
            std.log.err("dsv41: TF_DS_DRAFT_VOCAB needs a TP2 HIP build with the drafter and a kit with aux.short_head5", .{});
            return error.BadSetting;
        }
        if (m.draft_head == .check) {
            std.log.err("dsv41: TF_DS_DRAFT_VOCAB does not run beside TF_DS_DRAFT_HEAD_ROWS=check, which compares the full head's rows", .{});
            return error.BadSetting;
        }
        if (std.c.getenv("TF_COLL_BULK")) |v| if (std.mem.eql(u8, std.mem.span(v), "rdma_dmabuf")) {
            // the copy is made at load through gathers into a passing buffer, which that transport has not registered
            std.log.err("dsv41: TF_DS_DRAFT_VOCAB does not run with TF_COLL_BULK=rdma_dmabuf", .{});
            return error.BadSetting;
        };
        const path = if (std.c.getenv("TF_DS_DRAFT_VOCAB_FILE")) |v| std.mem.span(v) else "";
        const text = std.Io.Dir.cwd().readFileAlloc(m.io, path, m.gpa, .limited(1 << 24)) catch |err| {
            std.log.err("dsv41: TF_DS_DRAFT_VOCAB: cannot read the order TF_DS_DRAFT_VOCAB_FILE={s} ({s})", .{ path, @errorName(err) });
            return error.BadSetting;
        };
        defer m.gpa.free(text);
        var order = short_vocab.Order.parse(m.gpa, c.vocab, text, arms) catch |err| {
            std.log.err("dsv41: TF_DS_DRAFT_VOCAB: {s} is no order of token ids below {d}, each once and {d} at least beside ids 0 to 2 and those from 128000 ({s})", .{ path, c.vocab, arms.most(), @errorName(err) });
            return err;
        };
        errdefer order.deinit(m.gpa);
        return short_vocab.Lists.init(m.gpa, order, arms, tri_aux.short_room);
    }

    /// The drafter's batched pass for N streams: each one's pending token at position q0 in its slot (its rings hold
    /// its positions below q0), `steps` drafts each on the host; `keys` (draftRaces()) draw each stream's drafts;
    /// `on_list`: over the list the pass's Lists made (rank 0's choose, rank 1's follow), not the vocabulary.
    pub fn pass(m: *Model, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize, keys: ?[]const draft.SampleKey, on_list: bool) !void {
        if (m.dr == null) return error.NoDrafter;
        const dr = &m.dr.?;
        const pool = &m.dpool.?;
        for (q0, slots) |q, s| pool.absorbed[@intCast(s)] = @intCast(q);
        dr.on_list = on_list;
        try dr.pass(&m.eng, &m.ch, pool, tokens, q0, slots, steps, keys, null);
        try m.coll.check(); // (the pass read its drafts back: the stream is synchronized)
    }
};

test "a split keeps the first half encoder-only and both halves within their chunks" {
    try std.testing.expectEqual(@as(?usize, 1024), Model.splitAt(2048, 2048, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, 1024), Model.splitAt(2048, 1920, 1024, 1024)); // the prompt's last chunk
    try std.testing.expectEqual(@as(?usize, 1004), Model.splitAt(2010, 1882, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, 1024), Model.splitAt(2047, 1919, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, 384), Model.splitAt(800, 2048, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, 72), Model.splitAt(200, 72, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, null), Model.splitAt(2048, 900, 1024, 1024)); // the second half cannot fit
}

test "a launch identity is one plan token of at most 16 characters" {
    try std.testing.expectEqualStrings("-", Model.launchWord(null));
    try std.testing.expectEqualStrings("-", Model.launchWord(""));
    try std.testing.expectEqualStrings("dcaaee0c2178", Model.launchWord("dcaaee0c2178"));
    try std.testing.expectEqualStrings("243b984d1069b190", Model.launchWord("243b984d1069b190e762b3f9eaf12c90"));
    try std.testing.expectEqualStrings("abc", Model.launchWord("abc def"));
}

test "the handshake names what orders a prompt chunk's gathers: split, zip, chunk rows, phase timer, frames" {
    var b: [128]u8 = undefined;
    const frames = std.fmt.comptimePrint("{d}", .{frame_protocol});
    try std.testing.expectEqualStrings("prefill_split=256 prefill_zip=true chunk_caps=1024/1024 phase_timer=false frames=" ++ frames, try Model.gatherOrder(&b, 256, true, false));
    try std.testing.expectEqualStrings("prefill_split=0 prefill_zip=true chunk_caps=2048/0 phase_timer=true frames=" ++ frames, try Model.gatherOrder(&b, 0, true, true));
    try std.testing.expectEqualStrings("prefill_split=256 prefill_zip=true chunk_caps=2048/2048 phase_timer=false frames=" ++ frames, try Model.gatherOrderFor(&b, 256, true, false, 4096));
    try std.testing.expectEqual(@as(usize, 2048), try prefillChunkFrom(null));
    try std.testing.expectEqual(@as(usize, 2048), try prefillChunkFrom(""));
    try std.testing.expectEqual(@as(usize, 2048), try prefillChunkFrom("2048"));
    try std.testing.expectEqual(@as(usize, 4096), try prefillChunkFrom("4096"));
    for ([_][]const u8{ "0", "1024", "3072", "8192", "abc" }) |v| try std.testing.expectError(error.BadSetting, prefillChunkFrom(v));
}

test "with reply states a dropped kept state's buffer serves the next one; without them it is freed" {
    var m: Model = undefined;
    m.snap_spare = null;
    m.snap_reuse = true;
    var b: gpu.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 }; // (address 0: a free calls no driver)
    m.snapGive(&b);
    try std.testing.expect(m.snap_spare != null);
    const again = try m.snapTake();
    try std.testing.expect(again.len == 0 and m.snap_spare == null);
    m.snap_reuse = false;
    m.snapGive(&b);
    try std.testing.expect(m.snap_spare == null);
}

test "TF_DS_ENGRAM_READAHEAD: unset, empty and 0 are off, 1 is on, anything else is refused" {
    for ([_]?[]const u8{ null, "", "0" }) |v| try std.testing.expect(!try readaheadFrom(v));
    try std.testing.expect(try readaheadFrom("1"));
    for ([_][]const u8{ "2", "on", "check", "01", " 1" }) |v| try std.testing.expectError(error.BadSetting, readaheadFrom(v));
}

test "TF_DS_COLL_FOLD_HCPRE2: unset/empty/1 keeps stock plan, 0 changes handshake plan, bad refused" {
    try std.testing.expect(try tri_hc.collFoldHcPre2Setting(null));
    try std.testing.expect(try tri_hc.collFoldHcPre2Setting(""));
    try std.testing.expect(try tri_hc.collFoldHcPre2Setting("1"));
    try std.testing.expect(!try tri_hc.collFoldHcPre2Setting("0"));
    try std.testing.expectError(error.BadSetting, tri_hc.collFoldHcPre2Setting("yes"));
    const gather = "gather=rdma:0:1024:1";
    const stock = "drafts=true engram=true graphs=false pool=8192 streams=1 round_rows=16 chunk_rows=2048 replay_floor=false aux=hip " ++
        "gather=rdma:0:1024:1" ++
        " engram_rows=true deploy=70cfb8c bundle=c178a012 conf=abcd kv=win-fp8qd,cmp-fp4,idx-fp4 strict=true";
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = false, .pool = 8192, .streams = 1, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = gather, .engram_rows = true, .deploy = "70cfb8c", .bundle = "c178a012", .conf = "abcd", .strict = true, .disk = false };
    var buf: [512]u8 = undefined;
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p));
    p.coll_fold_hcpre2 = false;
    try std.testing.expectEqualStrings(stock ++ " coll_fold_hcpre2=0", try Model.planText(&buf, p));
    // TF_COLL_FOLD_LATE: ranks that differ in the row count, or in whether they have one, differ in the text
    p.coll_fold_hcpre2 = true;
    for ([_]usize{ 3, 4, 64 }, [_][]const u8{ "3", "4", "64" }) |n, s| {
        p.coll_fold_late = n;
        var want: [512]u8 = undefined;
        try std.testing.expectEqualStrings(try std.fmt.bufPrint(&want, "{s} coll_fold_late={s}", .{ stock, s }), try Model.planText(&buf, p));
    }
}

test "TF_COLL_FOLD_LATE beside TF_DS_COLL_TIME is refused on whichever rank has both, before the ranks meet" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const was = .{ tri_hc.coll_fold_hcpre2, tri_hc.inline_mix, tri_hc.late_rows };
    defer tri_hc.coll_fold_hcpre2, tri_hc.inline_mix, tri_hc.late_rows = was;
    defer _ = env.unsetenv(tri_hc.late_env);
    defer _ = env.unsetenv("TF_DS_COLL_TIME");
    tri_hc.coll_fold_hcpre2 = true;
    tri_hc.inline_mix = true;
    for ([_][*:0]const u8{ "", "0", "1", "sync" }, 0..) |time, i| for ([_][*:0]const u8{ "0", "3" }, [_]usize{ 0, 3 }) |late, n| {
        _ = env.setenv("TF_DS_COLL_TIME", time, 1);
        _ = env.setenv(tri_hc.late_env, late, 1);
        const refused = i >= 2 and n != 0;
        if (refused) try std.testing.expectError(error.BadSetting, Model.resolveCollFoldLate(true)) else try Model.resolveCollFoldLate(true);
        try std.testing.expectEqual(if (refused) 0 else n, tri_hc.late_rows);
    };
}

test "TF_DS_HEAD_ARGMAX: unset/1 is the default (stock plan), 0 and check change the handshake's plan" {
    try std.testing.expectEqual(HeadArgmax.on, try headArgmaxFrom(null));
    try std.testing.expectEqual(HeadArgmax.on, try headArgmaxFrom(""));
    try std.testing.expectEqual(HeadArgmax.on, try headArgmaxFrom("1"));
    try std.testing.expectEqual(HeadArgmax.off, try headArgmaxFrom("0"));
    try std.testing.expectEqual(HeadArgmax.check, try headArgmaxFrom("check"));
    try std.testing.expectError(error.BadSetting, headArgmaxFrom("2"));
    try std.testing.expectError(error.BadSetting, headArgmaxFrom("on"));
    var gb: [128]u8 = undefined;
    const gather = try Model.gatherOrder(&gb, 256, true, false);
    const stock = "drafts=true engram=true graphs=false pool=8192 streams=1 round_rows=16 chunk_rows=2048 replay_floor=false aux=hip prefill_split=256 prefill_zip=true chunk_caps=1024/1024 phase_timer=false frames=" ++
        std.fmt.comptimePrint("{d}", .{frame_protocol}) ++
        " engram_rows=true deploy=70cfb8c bundle=c178a012 conf=abcd kv=win-fp8qd,cmp-fp4,idx-fp4 strict=true";
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = false, .pool = 8192, .streams = 1, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = gather, .engram_rows = true, .deploy = "70cfb8c", .bundle = "c178a012", .conf = "abcd", .strict = true, .disk = false };
    var buf: [512]u8 = undefined;
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p)); // the default: today's text, byte for byte
    p.head_argmax = .off;
    try std.testing.expectEqualStrings(stock ++ " head_argmax=0", try Model.planText(&buf, p));
    p.head_argmax = .check;
    try std.testing.expectEqualStrings(stock ++ " head_argmax=check", try Model.planText(&buf, p));
    // TF_DS_DRAFT_HEAD_ROWS: only the check orders gathers of its own
    p.head_argmax = .on;
    p.draft_head = .on;
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p));
    p.draft_head = .check;
    try std.testing.expectEqualStrings(stock ++ " draft_head_rows=check", try Model.planText(&buf, p));
    // TF_DS_ROUND_INDEX_ROWS: nothing when off (above), last when on
    p.draft_head = .off;
    p.head_argmax = .check;
    p.round_index = .split;
    try std.testing.expectEqualStrings(stock ++ " head_argmax=check round_index_rows=1", try Model.planText(&buf, p));
    p.head_argmax = .on;
    p.round_index = .check;
    try std.testing.expectEqualStrings(stock ++ " round_index_rows=check", try Model.planText(&buf, p));
    // TF_DS_INDEX_SPLIT_KEYS: ranks that differ in it would stall a gather: the last word when on, nothing when off
    p.split_keys = .split;
    try std.testing.expectEqualStrings(stock ++ " round_index_rows=check index_split_keys=1", try Model.planText(&buf, p));
    p.split_keys = .check;
    try std.testing.expectEqualStrings(stock ++ " round_index_rows=check index_split_keys=check", try Model.planText(&buf, p));
    p.split_keys = .off;
    // TF_DS_ROUND_ENGRAM_ROWS: nothing when off (above), last when on
    p.round_index = .off;
    p.head_argmax = .check;
    p.round_engram = .split;
    try std.testing.expectEqualStrings(stock ++ " head_argmax=check round_engram_rows=1", try Model.planText(&buf, p));
    p.head_argmax = .on;
    p.round_engram = .check;
    try std.testing.expectEqualStrings(stock ++ " round_engram_rows=check", try Model.planText(&buf, p));
    // TF_DS_INDEX_DEC: nothing when off, whatever the rows
    p.round_engram = .off;
    p.index_dec_rows = 3;
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p));
    p.index_dec = true;
    try std.testing.expectEqualStrings(stock ++ " index_dec=1 index_dec_rows=3", try Model.planText(&buf, p));
}

test "the handshake's plan text is the stock one with sf-disk off, and says disk=1, edit= and image_tokens= only when set" {
    var gb: [128]u8 = undefined;
    const gather = try Model.gatherOrder(&gb, 256, true, false);
    // the stock format, byte for byte (frames= is the protocol number: the disk frames do not change it)
    const stock = "drafts=true engram=true graphs=false pool=8192 streams=1 round_rows=16 chunk_rows=2048 replay_floor=false aux=hip prefill_split=256 prefill_zip=true chunk_caps=1024/1024 phase_timer=false frames=" ++
        std.fmt.comptimePrint("{d}", .{frame_protocol}) ++
        " engram_rows=true deploy=70cfb8c bundle=c178a012 conf=abcd kv=win-fp8qd,cmp-fp4,idx-fp4 strict=true";
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = false, .pool = 8192, .streams = 1, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = gather, .engram_rows = true, .deploy = "70cfb8c", .bundle = "c178a012", .conf = "abcd", .strict = true, .disk = false };
    var buf: [512]u8 = undefined;
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p));
    p.disk = true;
    try std.testing.expectEqualStrings(stock ++ " disk=1", try Model.planText(&buf, p));
    // a context at the pool is the stock layout; below it, the ranks compare it
    p.disk = false;
    p.context = 8192;
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p));
    p.context = 4096;
    const split = try Model.planText(&buf, p);
    try std.testing.expect(std.mem.indexOf(u8, split, "pool=8192 context=4096 streams=1 ") != null);
    // an edited launch names its edit file's hash after disk=1, so peers and sf-disk tell it from the unedited pack
    p.context = 0;
    p.disk = true;
    p.edit = "0123456789abcdef";
    try std.testing.expectEqualStrings(stock ++ " disk=1 edit=0123456789abcdef", try Model.planText(&buf, p));
    // a cap other than the default comes last, so peers that reserved different image rows refuse each other at start
    p.image_rows = image_rows_default;
    try std.testing.expectEqualStrings(stock ++ " disk=1 edit=0123456789abcdef", try Model.planText(&buf, p));
    p.image_rows = 32768;
    try std.testing.expectEqualStrings(stock ++ " disk=1 edit=0123456789abcdef image_tokens=32768", try Model.planText(&buf, p));
    p.disk = false;
    p.edit = "";
    try std.testing.expectEqualStrings(stock ++ " image_tokens=32768", try Model.planText(&buf, p));
    // states kept inside replies come after it, only when on
    p.reply_states = true;
    try std.testing.expectEqualStrings(stock ++ " image_tokens=32768 reply_states=1", try Model.planText(&buf, p));
    p.image_rows = image_rows_default;
    try std.testing.expectEqualStrings(stock ++ " reply_states=1", try Model.planText(&buf, p));
    p.reply_states = false;
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p));
    try std.testing.expect(!@hasField(Options, "disk") or (Options{ .model_dir = "", .cache_dir = "", .kit_dir = "", .rank = 0, .world = 2, .master = .{ 0, 0, 0, 0 }, .port = 0 }).disk == false);
}

test "the longest plan text, every optional setting in it, fits Model.open's buffer" {
    var gb: [128]u8 = undefined;
    const id16 = "0123456789abcdef";
    var buf: [Model.plan_text_max]u8 = undefined;
    const text = try Model.planText(&buf, .{
        .drafts = false,
        .engram = false,
        .graphs = false,
        .pool = 16777216,
        .context = 10485760,
        .streams = max_streams,
        .round_rows = 48,
        .replay_floor = false,
        .aux = "index,hc,gate,idxw,rope", // (all six are "hip")
        .gather = try Model.gatherOrder(&gb, chunk_rows, false, false),
        .engram_rows = false,
        .deploy = id16,
        .bundle = id16,
        .conf = id16,
        .strict = false,
        .disk = true,
        .edit = id16,
        .hc_inline = true,
        .image_rows = image_rows_max,
        .index_rows = .check,
        .index_min_keys = 16777216,
        .engram_pipe = true,
        .moe_atomic = true,
        .reply_states = true,
        .hipblaslt = std.math.maxInt(i32),
        .vision = "0123456789abcdef-0123456789abcdef",
        .head_argmax = .check,
        .draft_head = .check,
        .coll_fold_hcpre2 = false,
        .round_index = .check,
        .split_keys = .check,
        .coll_fold_late = 64,
        .prefill_kl = &@as([prefill_kl.most_text]u8, @splat('-')),
        .round_engram = .check,
        .index_dec = true,
        .index_dec_rows = 16,
        .card = " card=1 card_prefill=1",
    });
    try std.testing.expect(std.mem.endsWith(u8, text, " disk=1 edit=" ++ id16 ++ " hc_inline=1 image_tokens=65536 prefill_index_rows=check prefill_index_min_keys=16777216 engram_pipe=1 prefill_moe_atomic=1 reply_states=1 hipblaslt=2147483647 vision=0123456789abcdef-0123456789abcdef head_argmax=check draft_head_rows=check coll_fold_hcpre2=0 round_index_rows=check index_split_keys=check coll_fold_late=64 round_engram_rows=check index_dec=1 index_dec_rows=16 card=1 card_prefill=1 prefill_kl=" ++ @as([prefill_kl.most_text]u8, @splat('-'))));
}

test "TF_DS_HC_INLINE is resolved before any Round: off keeps the stock plan and namespace, on changes both" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    defer _ = env.unsetenv(tri_hc.inline_env);
    defer tri_hc.inline_mix = false;
    const di = @import("disk_identity.zig");
    var gb: [128]u8 = undefined;
    const gather = try Model.gatherOrder(&gb, 256, true, false);
    const stock = "drafts=true engram=true graphs=true pool=8192 streams=4 round_rows=16 chunk_rows=2048 replay_floor=false aux=hip prefill_split=256 prefill_zip=true chunk_caps=1024/1024 phase_timer=false frames=" ++
        std.fmt.comptimePrint("{d}", .{frame_protocol}) ++
        " engram_rows=true deploy=70cfb8c bundle=c178a012 conf=abcd kv=win-fp8qd,cmp-fp4,idx-fp4 strict=false disk=1";
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = true, .pool = 8192, .streams = 4, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = gather, .engram_rows = true, .deploy = "70cfb8c", .bundle = "c178a012", .conf = "abcd", .strict = false, .disk = true };
    // what Model.open does before identity (no Round), then the plan text identity builds from that same variable
    var ob: [512]u8 = undefined;
    var nb: [512]u8 = undefined;
    _ = env.unsetenv(tri_hc.inline_env);
    tri_hc.inline_mix = true; // (a stale value: the resolution overwrites it)
    try std.testing.expect(!try Model.resolveHcInline());
    try std.testing.expect(!tri_hc.inline_mix);
    p.hc_inline = tri_hc.inline_mix;
    const off = try Model.planText(&ob, p);
    try std.testing.expectEqualStrings(stock, off); // off: today's text, byte for byte
    _ = env.setenv(tri_hc.inline_env, "0", 1);
    try std.testing.expect(!try Model.resolveHcInline());
    _ = env.setenv(tri_hc.inline_env, "1", 1);
    try std.testing.expect(try Model.resolveHcInline());
    try std.testing.expect(tri_hc.inline_mix);
    p.hc_inline = tri_hc.inline_mix;
    const on = try Model.planText(&nb, p);
    try std.testing.expectEqualStrings(stock ++ " hc_inline=1", on);
    // a value other than 0 or 1 is refused, and leaves the variable as it was
    _ = env.setenv(tri_hc.inline_env, "yes", 1);
    try std.testing.expectError(error.BadSetting, Model.resolveHcInline());
    _ = env.setenv(tri_hc.inline_env, "", 1);
    try std.testing.expectError(error.BadSetting, Model.resolveHcInline());
    try std.testing.expect(tri_hc.inline_mix);
    // sf-disk's namespace and chain seed (conf= dropped from both): the two settings never share a directory or a chain
    const a = std.testing.allocator;
    var parts: di.Parts = .{ .rank = 0, .world = 2, .deploy = "70cfb8c", .bundle = "c178a012", .kit_sha256 = "k", .hip_runtime = 1, .arch = "gfx1151", .plan = off, .engram = "none", .token_map = "none", .ds_kit = "d", .window = 128, .snap_bytes = 1, .planes = "" };
    const id_off = try di.identityText(a, parts);
    defer a.free(id_off);
    const seed_off = try di.seedText(a, parts);
    defer a.free(seed_off);
    try std.testing.expect(std.mem.indexOf(u8, id_off, "hc_inline") == null);
    parts.plan = on;
    const id_on = try di.identityText(a, parts);
    defer a.free(id_on);
    const seed_on = try di.seedText(a, parts);
    defer a.free(seed_on);
    try std.testing.expect(!std.mem.eql(u8, id_off, id_on));
    try std.testing.expect(!std.mem.eql(u8, seed_off, seed_on));
    try std.testing.expect(std.mem.indexOf(u8, id_on, "\nplan.hc_inline=1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, seed_on, "\nplan.hc_inline=1\n") != null);
    // the namespace's directory name (pd.namespaceOf) differs too
    const pd = @import("core").prompt_disk;
    try std.testing.expect(!std.mem.eql(u8, &pd.namespaceOf(id_off), &pd.namespaceOf(id_on)));
}

/// TF_DS_ENGRAM_READAHEAD: 1: on; unset, empty or 0: off.
fn readaheadFrom(v: ?[]const u8) error{BadSetting}!bool {
    const s = v orelse return false;
    if (s.len == 0 or std.mem.eql(u8, s, "0")) return false;
    return if (std.mem.eql(u8, s, "1")) true else error.BadSetting;
}

/// TF_DS_ENGRAM_ROW_CACHE_MIB: the dense Engram row cache's MiB on this rank; unset, empty or 0: none.
fn rowCacheMib() !?usize {
    const v = std.mem.span(std.c.getenv("TF_DS_ENGRAM_ROW_CACHE_MIB") orelse return null);
    if (v.len == 0) return null;
    const mib = std.fmt.parseInt(usize, v, 10) catch return error.BadSetting;
    if (mib > 1 << 16) return error.BadSetting;
    return if (mib == 0) null else mib;
}

/// The row cache for the prompt Engram layers' tables (the widest rows), gathers of up to `cap` rows.
fn engramCache(gpa: std.mem.Allocator, io: std.Io, tables: *const engram_io.Tables, c: *const Config, mib: usize, cap: usize) !*engram_cache.RowCache {
    var rw: usize = 0;
    var rs: usize = 0;
    for (c.engram_layers.slice()[0..@min(2, c.engram_layers.slice().len)]) |li| {
        const t = tables.layers.get(li) orelse return error.MissingEngramTable;
        rw = @max(rw, t.row_w);
        rs = @max(rs, t.row_s);
    }
    return engram_cache.RowCache.init(gpa, io, mib << 20, rw, rs, cap);
}

test "TF_DS_CARD_PREFILL: with it off the plan, the disk's namespace and its seed are the card's own bytes; on, all three differ" {
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = true, .pool = 1048576, .streams = 8, .round_rows = 16, .replay_floor = true, .aux = "hip", .gather = "zip", .engram_rows = true, .deploy = "d", .bundle = "b", .conf = "c", .strict = false, .disk = true };
    const head = "drafts=true engram=true graphs=true pool=1048576 streams=8 round_rows=16 chunk_rows=2048 replay_floor=true aux=hip zip engram_rows=true deploy=d bundle=b conf=c kv=win-fp8qd,cmp-fp4,idx-fp4 strict=false disk=1";
    var set: card_rounds.Settings = .{ .port = 1, .send_cpu = 2, .recv_cpu = 3, .send_cpu2 = 4, .recv_cpu2 = 5, .lib = null, .weights = null, .check = false };
    var bufs: [3][Model.plan_text_max]u8 = undefined;
    var texts: [3][]u8 = undefined;
    for (&bufs, &texts, [_]?card_rounds.Settings{ null, set, blk: {
        set.prefill = true;
        break :blk set;
    } }, [_][]const u8{ head, head ++ " card=1", head ++ " card=1 card_prefill=1" }) |*b, *x, s, want| {
        p.card = card_rounds.Settings.plan(s);
        x.* = try Model.planText(b, p);
        try std.testing.expectEqualStrings(want, x.*);
    }
    const di = @import("disk_identity.zig");
    const a = std.testing.allocator;
    var parts: di.Parts = .{ .rank = 0, .world = 2, .deploy = "d", .bundle = "b", .kit_sha256 = "k", .hip_runtime = 1, .arch = "gfx1151", .plan = texts[1], .engram = "none", .token_map = "none", .ds_kit = "d", .window = 128, .snap_bytes = 1, .planes = "" };
    inline for (.{ di.identityText, di.seedText }) |f| {
        parts.plan = texts[1];
        const off = try f(a, parts);
        defer a.free(off);
        parts.plan = texts[2];
        const on = try f(a, parts);
        defer a.free(on);
        // the one line more, and nothing else
        const line = "plan.card_prefill=1\n";
        const at = std.mem.indexOf(u8, on, line).?;
        try std.testing.expect(std.mem.indexOf(u8, off, "prefill") == null and std.mem.endsWith(u8, on[0..at], "plan.card=1\n"));
        try std.testing.expect(std.mem.eql(u8, on[0..at], off[0..at]) and std.mem.eql(u8, on[at + line.len ..], off[at..]));
    }
}

test "split index rows leave the original plan intact when off and isolate both enabled modes" {
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = true, .pool = 1048576, .streams = 8, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = "zip", .engram_rows = true, .deploy = "candidate", .bundle = "same", .conf = "same", .strict = false, .disk = true };
    var a: [1024]u8 = undefined;
    var b: [1024]u8 = undefined;
    const off = try Model.planText(&a, p);
    try std.testing.expect(std.mem.indexOf(u8, off, "prefill_index_rows") == null);
    p.index_rows = .split;
    const split = try Model.planText(&b, p);
    try std.testing.expect(std.mem.startsWith(u8, split, off));
    try std.testing.expect(std.mem.endsWith(u8, split, " prefill_index_rows=1"));
    p.index_rows = .check;
    const check = try Model.planText(&b, p);
    try std.testing.expect(std.mem.startsWith(u8, check, off));
    try std.testing.expect(std.mem.endsWith(u8, check, " prefill_index_rows=check"));
    p.index_rows = .off;
    p.engram_pipe = true;
    const epipe = try Model.planText(&b, p);
    try std.testing.expect(std.mem.endsWith(u8, epipe, " engram_pipe=1"));
    p.engram_pipe = false;
    p.moe_atomic = true;
    const matom = try Model.planText(&b, p);
    try std.testing.expect(std.mem.endsWith(u8, matom, " prefill_moe_atomic=1"));
    _ = engram_prefetch;
}

test "the kit's card kernels are asked for with the card on, on either rank, and only then" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var m: Model = undefined;
    var o: Options = undefined;
    o.drafts = true;
    o.graphs = true;
    o.modalities = .text_image;
    for ([_]u32{ 0, 1 }) |rank| {
        o.rank = @intCast(rank);
        m.card_set = null;
        const off = m.kitFeatures(&o, true);
        m.card_set = .{ .port = 29652, .send_cpu = 2, .recv_cpu = 3, .send_cpu2 = 4, .recv_cpu2 = 5, .lib = null, .weights = null, .check = false };
        var on = m.kitFeatures(&o, true);
        try std.testing.expect(!off.card and on.card and off.vision == (rank == 0));
        on.card = false;
        try std.testing.expectEqual(off, on);
    }
}

test "the plan text names TF_DS_HIPBLASLT's solution and the vision files' hashes only when set" {
    var gb: [128]u8 = undefined;
    var buf: [Model.plan_text_max]u8 = undefined;
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = true, .pool = 8192, .streams = 4, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = try Model.gatherOrder(&gb, chunk_rows, false, false), .engram_rows = true, .deploy = "a", .bundle = "b", .conf = "c", .strict = false, .disk = true };
    const stock = try std.testing.allocator.dupe(u8, try Model.planText(&buf, p));
    defer std.testing.allocator.free(stock);
    try std.testing.expect(std.mem.indexOf(u8, stock, "hipblaslt") == null and std.mem.indexOf(u8, stock, "vision") == null);
    p.hipblaslt = 1251;
    var want: [Model.plan_text_max]u8 = undefined;
    try std.testing.expectEqualStrings(try std.fmt.bufPrint(&want, "{s} hipblaslt=1251", .{stock}), try Model.planText(&buf, p));
    p.vision = Model.visionId("0123456789abcdef-fedcba9876543210 rest");
    try std.testing.expect(std.mem.endsWith(u8, try Model.planText(&buf, p), " hipblaslt=1251 vision=0123456789abcdef-fedcba9876543210"));
    p.hipblaslt = 0;
    p.vision = Model.visionId(null);
    try std.testing.expect(std.mem.endsWith(u8, try Model.planText(&buf, p), " vision=-"));
}
