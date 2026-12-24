//! w-tri's HIP kernels in place of Triton launches and hipBLAS GEMMs (HIP builds; TF_DS_AUX, default hip):
//!   aux.sparse_attn  for _sparse_attn_part: split partials (the Triton merge kernels unchanged) or one pass
//!   aux.index_rows   for the indexer's scores without a base or candidates (_index_score_rows; _index_score of a
//!                    prompt chunk of at most 16 rows)
//!   aux.hc_mix_pf    for _hc_mix_pf at every row count (a token's bits never depend on the chunk it landed in:
//!                    chunked prefill and kept prefixes; Triton's lead at 32-128 rows is at most 38 us a call)
//!   aux.gate_logits  (gate) for a prompt chunk's router gate past decode_rows rows: x bf16 . gate_w fp16^T into fp32
//!                    logits from the weight as stored, in place of toF32 + f16ToF32 + the hipBLAS sgemm (within
//!                    gamma(5120) of fp64, as the sgemm)
//!   aux.gate_logits  (idxw, its ne = 32 build) for the indexer's head weights past decode_rows rows: x . weights_proj^T
//!                    from the fp16 weight, in place of toF32 + the hipBLAS sgemm on the fp32 copy
//!   aux.rope_heads   (rope) for _rope_heads at every row count: _rope_heads' bits
//! A shape a kernel does not take keeps its Triton launch or GEMM (tri_attn.sparseAttn, tri_index.indexScore,
//! tri_hc.hcMixPf, tri_norm.gateLogits, tri_norm.ropeHeads ask first). The by-value arguments are abi.h's structs
//! (hip_load.zig checks the layouts). CUDA builds never set Tri.aux.
const std = @import("std");
const gpu = @import("gpu");

/// tf_ds_aux_attn_args. flags: 1 ring, 2 compressed keys, 4 packed FP4, 8 one pass, 16 per-row bases.
pub const AttnArgs = extern struct {
    q: u64,
    wsrc: u64,
    wlo: u64,
    comp: u64,
    csc: u64,
    idx: u64,
    pos: u64,
    pm: u64,
    pl: u64,
    po: u64,
    sink: u64,
    out: u64,
    rbase: u64,
    cbase: u64,
    ring_size: i32,
    n_idx: i32,
    rows: i32,
    heads: i32,
    win: i32,
    splits: i32,
    flags: i32,
    pad0: i32 = 0,
    scale: f32,
    pad1: i32 = 0,
};

/// tf_ds_aux_index_args. flags: 1 int64 keys, 2 (with keys) tile maxima into tmax.
pub const IndexArgs = extern struct { q: u64, k: u64, ks: u64, w: u64, vis: u64, out: u64, tmax: u64, rows: i32, n: i32, nt: i32, flags: i32 };

/// tf_ds_aux_index_dec_args (112 B; aux.index_dec). flags: the dec_* bits below. cand and cblk are aux.index_dec_cand's and
/// the candidate mask's, which no round launches (Triton keeps both): vis stands in.
pub const DecIndexArgs = extern struct { q: u64, k: u64, ks: u64, w: u64, vis: u64, base: u64, out: u64, tmax: u64, cand: u64, cblk: u64, rows: i32, n: i32, nt: i32, flags: i32, cs: i32 = 0, cb: i32 = 8, cbs: i32 = 0, nout: i32 = 0 };

/// tf_ds_aux_hc_mix_args. flags: 1 posted (xo written), 2 write MALL-hot pre-collapse cc to out using pre_in.
pub const HcMixArgs = extern struct { x: u64, xo: u64, g: u64, post: u64, comb: u64, @"fn": u64, part: u64, rs: i64, rows: i32, world: i32, flags: i32, pad0: i32 = 0, pre_in: u64 = 0, out: u64 = 0 };

/// tf_ds_aux_hc_finish_args: 0-ULP HIP replacement for Triton _hc_finish (flags bit 0: read MALL-hot cc from out).
pub const HcFinishArgs = extern struct { x: u64, part: u64, base: u64, scale: u64, pre_in: u64, nw: u64, out: u64, pre_out: u64, post: u64, comb: u64, eps: f32, hc_eps: f32, rows: i32, iters: i32, flags: i32 = 0, pad0: i32 = 0 };

/// tf_ds_aux_hc_partial_args: 0-ULP row-tiled HIP replacement for Triton _hc_partial (32 rows/WG).
pub const HcPartialArgs = extern struct { x: u64, @"fn": u64, part: u64, rows: i32, pad0: i32 = 0 };

/// tf_ds_aux_topk_tiles_args: fused tile-gather + topk_i64 + finish for topkSelectPruned (k <= 512).
pub const TopkTilesArgs = extern struct { keys: u64, tpos: u64, vis: u64, out: u64, ks: i64, rows: i32, n: i32, k: i32, pad0: i32 = 0 };
pub const topk_tiles_block = 1024;
pub const topk_tiles_max_k = 512;

/// tf_ds_aux_topk_merge_args: two ranks' best keys lo, hi int64 [rows, k] into the row's ids (tri_index.topkMerge).
pub const TopkMergeArgs = extern struct { lo: u64, hi: u64, cut: u64, vis: u64, out: u64, rows: i32, k: i32 };

/// tf_ds_aux_gate_args: out fp32 [rows, ne] = x bf16 [rows, 5120] . w fp16 [ne, 5120]^T. flags 0.
pub const GateArgs = extern struct { x: u64, w: u64, out: u64, rows: i32, ne: i32, flags: i32 = 0, pad0: i32 = 0 };

/// tf_ds_aux_rope_heads_args: x bf16 [rows, h, hd] rotated in place on its last rd dims. flags: 1 inverse.
pub const RopeHeadsArgs = extern struct { x: u64, cos: u64, sin: u64, pos: u64, rows: i32, h: i32, hd: i32, rd: i32, flags: i32, pad0: i32 = 0 };

/// tf_ds_markov_key: a row's sampling seed, its first draft's position and 1 / its draft temperature (0: greedy).
pub const MarkovKey = extern struct { seed: u64 = 0, position: u64 = 0, inv_t: f32 = 0, pad0: u32 = 0 };

/// tf_ds_aux_markov_race_args: each row's best (value, token, 0, 0) of score * inv_t + its Gumbel draw into send.
pub const MarkovRaceArgs = extern struct { lg: u64, tok: u64, slot: u64, cache: u64, stage: u64, keys: u64, send: u64, l_row: i64, t_stride: i64, c_row: i64, s_row: i64, n_rows: i32, n_cols: i32, id0: i32, step: i32 };

/// aux.markov_race's block: a row a workgroup.
pub const markov_race_block = 1024;

/// tf_ds_aux_markov_race_parts_args: the race over n_part tiles a row; pv fp32 and pi int32 are [n_rows, n_part].
pub const MarkovRacePartsArgs = extern struct { a: MarkovRaceArgs, pv: u64, pi: u64, n_part: i32, pad0: i32 = 0 };
pub const markov_race_part_block = 256;
pub const markov_race_finish_block = 64;

/// tf_ds_aux_markov_race_top2_args: the tiles' race with their runner-ups, pr fp32 [n_rows, n_part] (TF_DS_DRAFT_MARGIN).
pub const MarkovRaceTop2Args = extern struct { p: MarkovRacePartsArgs, pr: u64 };
/// tf_ds_aux_markov_margin_args: each row's margin of the ranks' gathered bests g fp32 [world, n_rows, 4] into out.
pub const MarkovMarginArgs = extern struct { g: u64, out: u64, o_stride: i64, n_rows: i32, world: i32 };
pub const markov_margin_block = 32;

/// tf_ds_aux_draft_conf_args: n_rows = streams * steps confidences into out; stream i's step j reads xc bf16 row
/// i * block + j, the embedding row of tok[i * (steps + 1) + j] and w fp32 [conf_d + conf_rank] (TF_DS_DRAFT_CONF).
pub const DraftConfArgs = extern struct { xc: u64, emb: u64, tok: u64, w: u64, out: u64, invalid: u64, n_rows: i32, steps: i32, block: i32, vocab: i32 };
pub const draft_conf_block = 32;
/// The widths aux.draft_conf is built for.
pub const conf_d = 5120;
pub const conf_rank = 256;

/// The drafter's list of tokens (aux_short.hip, TF_DS_DRAFT_VOCAB; short_vocab.zig): abi.h's TF_DS_SHORT_* sizes.
pub const short_d = 5120;
pub const short_group = 64;
pub const short_rank = 256;
pub const short_row = 5280;
pub const short_room = 4096;
pub const ShortList = extern struct { base: i32 = 0, extra: i32 = 0, pad0: i32 = 0, pad1: i32 = 0, rows: [short_room]i32 = @splat(0) };
pub const ShortCopyArgs = extern struct { g: u64, ids: u64, w: u64, group: i32, rows: i32, half: i32, pad0: i32 = 0 };
pub const ShortXArgs = extern struct { x: u64, q: u64, qs: u64, n_rows: i32, pad0: i32 = 0 };
pub const ShortHeadArgs = extern struct { list: u64, w: u64, x: u64, xs: u64, out: u64, o_row: i64 };
pub const ShortRaceArgs = extern struct { lg: u64, tok: u64, keys: u64, head: u64, emb: u64, list: u64, ids: u64, pv: u64, pi: u64, pr: u64, l_row: i64, t_stride: i64, n_rows: i32, n_part: i32, step: i32, pad0: i32 = 0 };
pub const short_block = 256; // the copy's, the heads' and the race's threads a workgroup, and the race's entries
pub const short_x_block = 96;
pub const short_head_tokens = 32; // entries a workgroup of a head

/// Fast HIP MoE router (aux.route_parts): replaces Triton _route_parts (kc > 0) and _route (kc == 0) for ne <= 512.
pub const RoutePartsArgs = extern struct {
    s: u64,
    bias: u64,
    pick: u64,
    wts: u64,
    scale: f32,
    shared_id: i32,
    ne: i32,
    topk: i32,
    slots: i32,
    kc: i32,
};
pub const route_parts_block = 256;
pub const route_parts_max_ne = 512;

/// The kernels' compiled shapes (registry.json's specs) and limits.
pub const attn_heads = 32;
pub const attn_hd = 512;
pub const attn_window = 128;
/// aux.sparse_attn reads at most this many picks a row (it clamps, so a longer list keeps the Triton launch).
pub const attn_max_idx = 512;
pub const index_heads = 32;
pub const index_dim = 128;
/// aux.index_rows: rows a workgroup, and about this many workgroups in all (grid y splits the key tiles).
pub const index_rows_wg = 8;
pub const index_target_wgs = 240;
/// DecIndexArgs.flags: int64 keys, their tile maxima, dead tiles leave their keys unwritten, base [rows] is read; bits 8
/// to 15 the fma sides of the Triton variant it replaces (tri_index.fmaSides).
pub const dec_keys: i32 = 1;
pub const dec_tmax: i32 = 2;
pub const dec_dead_pad: i32 = 8;
pub const dec_has_base: i32 = 32;
pub const dec_sides_shift: u5 = 8;
pub const hc_d = 5120;
pub const hc_nb = 40;
/// aux.hc_mix_pf: rows a workgroup, and the column blocks of a row group.
pub const hc_rows_wg = 32;
pub const hc_cols = 10;
/// aux.gate_logits: the row width both builds are compiled for; the router build's experts a workgroup (ne a multiple
/// of it) and rows a workgroup; the indexer build's ne, rows a workgroup and block.
pub const gate_d = 5120;
pub const gate_bn = 64;
pub const gate_rows_wg = 128;
pub const gate32_ne = 32;
pub const gate32_rows_wg = 32;
pub const gate32_block = 128;
/// aux.rope_heads: pairs a thread (rd a multiple of 2 x this; 16-byte loads of x, cos and sin).
pub const rope_pairs = 4;

/// Which of them take their HIP kernel (the field names are TF_DS_AUX's list items).
pub const Which = struct {
    attn: bool = true,
    index: bool = true,
    hc: bool = true,
    gate: bool = true,
    idxw: bool = true,
    rope: bool = true,

    pub const triton: Which = .{ .attn = false, .index = false, .hc = false, .gate = false, .idxw = false, .rope = false };

    /// TF_DS_AUX's value: hip (all), triton (none), or a comma list of attn, index, hc, gate, idxw, rope (those on HIP).
    pub fn parse(spec: []const u8) error{BadSetting}!Which {
        if (std.mem.eql(u8, spec, "hip")) return .{};
        if (std.mem.eql(u8, spec, "triton")) return triton;
        var w = triton;
        var it = std.mem.splitScalar(u8, spec, ',');
        while (it.next()) |item| {
            var known = false;
            inline for (@typeInfo(Which).@"struct".field_names) |f| if (std.mem.eql(u8, item, f)) {
                @field(w, f) = true;
                known = true;
            };
            if (!known) return error.BadSetting;
        }
        return w;
    }

    /// TF_DS_AUX from the environment (unset: hip).
    pub fn fromEnv() error{BadSetting}!Which {
        const v = std.c.getenv("TF_DS_AUX") orelse return .{};
        return parse(std.mem.span(v));
    }

    /// The selection as the handshake's plan and the logs name it: hip, triton, or the HIP ones listed (buf: 32 bytes).
    pub fn name(w: Which, buf: []u8) []const u8 {
        if (std.meta.eql(w, Which{})) return "hip";
        if (std.meta.eql(w, triton)) return "triton";
        var n: usize = 0;
        inline for (@typeInfo(Which).@"struct".field_names) |f| if (@field(w, f)) {
            if (n > 0) {
                buf[n] = ',';
                n += 1;
            }
            @memcpy(buf[n..][0..f.len], f);
            n += f.len;
        };
        return buf[0..n];
    }
};

/// The bound kernels (null: that launch stays Triton, or the GEMM hipBLAS).
pub const Aux = struct {
    attn: ?gpu.Function = null,
    index: ?gpu.Function = null,
    index_dec: ?gpu.Function = null, // aux.index_dec: a decode round's scores or keys, bit for bit _index_score's
    index_dec_rows: usize = 0, // TF_DS_INDEX_DEC: the least rows of a call that take it (0: none)
    hc_mix: ?gpu.Function = null,
    hc_finish: ?gpu.Function = null, // 0-ULP HIP _hc_finish (single X pass, 10-VGPR cc cache)
    hc_partial: ?gpu.Function = null, // 0-ULP row-tiled HIP _hc_partial (32 rows/WG)
    topk_i64_tiles: ?gpu.Function = null, // fused tile-gather + topk_i64 + finish (k <= 512)
    topk_keys_tiles: ?gpu.Function = null, // the same gather and top-k, the keys themselves by column (tri_index.topkKeysPruned)
    topk_merge: ?gpu.Function = null, // two ranks' best keys into a row's ids (tri_index.topkMerge)
    gate: ?gpu.Function = null, // aux.gate_logits, ne a multiple of 64 (the router)
    gate32: ?gpu.Function = null, // aux.gate_logits, ne = 32 (the indexer's head weights)
    rope: ?gpu.Function = null,
    route_parts: ?gpu.Function = null, // fast HIP MoE router (kc > 0 or kc == 0, ne <= 512)
    markov_race: ?gpu.Function = null, // the drafter's Markov step of a sampled pass (tri_markov.raceBest; no Triton form)
    markov_race_part: ?gpu.Function = null, // the same step over a row's tiles (TF_DS_MARKOV_RACE_PARTS), then
    markov_race_finish: ?gpu.Function = null, // the tiles' reduce
    markov_race_top2: ?gpu.Function = null, // the three with the runner-up's value too (TF_DS_DRAFT_MARGIN)
    markov_race_part_top2: ?gpu.Function = null,
    markov_race_finish_top2: ?gpu.Function = null,
    markov_margin: ?gpu.Function = null, // the ranks' bests and runner-ups into each row's margin
    draft_conf: ?gpu.Function = null, // the drafter's confidence product, hipBLAS's bits (TF_DS_DRAFT_CONF)
    short_copy: ?gpu.Function = null, // the drafter's head and Markov step on a list of tokens (TF_DS_DRAFT_VOCAB)
    short_x: ?gpu.Function = null,
    short_head5: ?gpu.Function = null,
    short_head10: ?gpu.Function = null,
    short_race_part: ?gpu.Function = null,
};

/// aux.index_rows' grid: groups of 8 rows by key-tile ranges, about 240 workgroups in all.
pub fn indexGrid(rows: usize, nt: usize) [3]u32 {
    const groups = (rows + index_rows_wg - 1) / index_rows_wg;
    const splits = @max(1, @min(nt, index_target_wgs / groups));
    return .{ @intCast(groups), @intCast(splits), 1 };
}

/// aux.hc_mix_pf's grid: 10 column blocks a group of 32 rows.
pub fn hcGrid(rows: usize) [3]u32 {
    return .{ @intCast(hc_cols * ((rows + hc_rows_wg - 1) / hc_rows_wg)), 1, 1 };
}

/// aux.hc_partial's grid: 40 blocks a group of 32 rows.
pub fn hcPartialGrid(rows: usize) [3]u32 {
    return .{ @intCast(hc_nb * ((rows + hc_rows_wg - 1) / hc_rows_wg)), 1, 1 };
}

/// aux.gate_logits' grid: the router build's 128 rows by 64 experts a workgroup, or the indexer build's 32 rows.
pub fn gateGrid(rows: usize, ne: usize) [3]u32 {
    if (ne == gate32_ne) return .{ @intCast((rows + gate32_rows_wg - 1) / gate32_rows_wg), 1, 1 };
    return .{ @intCast((rows + gate_rows_wg - 1) / gate_rows_wg), @intCast(ne / gate_bn), 1 };
}

/// aux.rope_heads' grid: a thread four pairs of a row's head, 256 threads a workgroup.
pub fn ropeGrid(rows: usize, h: usize, rd: usize) [3]u32 {
    return .{ @intCast((rows * h * (rd / (2 * rope_pairs)) + 255) / 256), 1, 1 };
}

test "TF_DS_AUX: hip, triton, or the kernels listed" {
    try std.testing.expectEqual(Which{}, try Which.parse("hip"));
    try std.testing.expectEqual(Which.triton, try Which.parse("triton"));
    try std.testing.expectEqual(Which{ .attn = true, .index = false, .hc = true, .gate = false, .idxw = false, .rope = false }, try Which.parse("attn,hc"));
    try std.testing.expectEqual(Which{ .attn = true, .index = true, .hc = true, .gate = false, .idxw = false, .rope = false }, try Which.parse("attn,index,hc"));
    try std.testing.expectEqual(Which{ .attn = false, .index = false, .hc = false, .gate = true, .idxw = false, .rope = true }, try Which.parse("rope,gate"));
    try std.testing.expectError(error.BadSetting, Which.parse("attn,mla"));
    try std.testing.expectError(error.BadSetting, Which.parse(""));
    var b: [32]u8 = undefined;
    try std.testing.expectEqualStrings("index,hc,gate,idxw,rope", (Which{ .attn = false }).name(&b));
    try std.testing.expectEqualStrings("attn,index,hc", (try Which.parse("attn,index,hc")).name(&b));
    try std.testing.expectEqualStrings("hip", (Which{}).name(&b));
    try std.testing.expectEqualStrings("triton", Which.triton.name(&b));
    // the longest list (all but one) fits the 32-byte buffers the logs and the handshake name it in
    try std.testing.expectEqualStrings("attn,index,hc,gate,idxw", (Which{ .rope = false }).name(&b));
}

test "the grids follow w-tri's launches" {
    // 2048 prompt rows over 8192 keys (128 tiles): 256 groups, one range each; one row: 128 tiles over 128 ranges
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, indexGrid(2048, 128));
    try std.testing.expectEqual([3]u32{ 1, 128, 1 }, indexGrid(1, 128));
    try std.testing.expectEqual([3]u32{ 3, 80, 1 }, indexGrid(17, 128));
    try std.testing.expectEqual([3]u32{ 10, 1, 1 }, hcGrid(1));
    try std.testing.expectEqual([3]u32{ 640, 1, 1 }, hcGrid(2048));
    // the router gate: (ceil(rows / 64), ne / 128); the indexer's weights (ne 32): ceil(rows / 32)
    try std.testing.expectEqual([3]u32{ 16, 6, 1 }, gateGrid(2048, 384));
    try std.testing.expectEqual([3]u32{ 1, 6, 1 }, gateGrid(17, 384));
    try std.testing.expectEqual([3]u32{ 64, 1, 1 }, gateGrid(2048, 32));
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, gateGrid(24, 32));
    // rope_heads: rows x heads x rd / 8 threads (aux_rope.hip: ceil(rows h rd / 8 / 256))
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, ropeGrid(1, 32, 64));
    try std.testing.expectEqual([3]u32{ 2048, 1, 1 }, ropeGrid(2048, 32, 64));
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, ropeGrid(6, 1, 64));
}
