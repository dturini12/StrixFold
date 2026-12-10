//! The torch operations of the served forward that only move or widen bytes, on TensorFold's own torch-op kernels
//! (zig/kernels/cuda/torch_ops: pointwise.cu, movement.cu; ours in dsv41_ops.cu) with their development launchers'
//! geometry: `.float()` of bf16 and fp16 (exact), `.to(bf16)` of fp32 (round to nearest even), `.contiguous()` and row
//! copies, row gathers and scatters by index (`t[idx]`, `t[idx] = rows`), and the integer selections of the indexer
//! (torch's top-k of int64 keys, kernels.topk_indices). Their bytes are the same as torch's by construction; the layer
//! gate checks them.
const std = @import("std");
const gpu = @import("gpu");

/// launch_shape.h's tf_launch_blocks: a block a `threads` elements, at most 65535.
fn blocks(count: usize, threads: usize) u32 {
    return @intCast(@min((count + threads - 1) / threads, 65535));
}

/// tf_ds_l2_prefetch_kernel's argument: up to 16 device ranges (their first byte and length). `mode` is the HIP touch
/// flavour (exl3.hip: 0 plain, 1 dlc, 2 line, 3 line_dlc, 4 line256, 5 line256_dlc, 6 slc, 7 glc_slc, 8 glc, 9 nt;
/// CUDA's kernel ignores it — the trailing padding there) and changes only cache state.
pub const Prefetch = extern struct { ptr: [16]u64 = @splat(0), bytes: [16]u64 = @splat(0), n: c_int = 0, mode: c_int = 0 };

pub const Ops = struct {
    pointwise: gpu.Module,
    movement: gpu.Module,
    family: gpu.Module,
    to_f32: gpu.Function,
    f16_to_f32: gpu.Function,
    add2_bf16: gpu.Function,
    topk_i64: gpu.Function,
    topk_indices: gpu.Function,
    scatter: gpu.Function,
    cand_fast: gpu.Function,
    iota_vis: gpu.Function,
    l2_prefetch: ?gpu.Function, // NVIDIA's L2 prefetch (CUDA builds)
    block_max: gpu.Function,
    pool_pick: gpu.Function,
    apply_pool: gpu.Function,
    to_bf16: ?gpu.Function, // loaded on CUDA, never launched by the family
    strided: gpu.Function,
    gather: gpu.Function,
    copy16: gpu.Function,
    argmax_rows: gpu.Function,
    // TF_DS_HEAD_ARGMAX (HIP kit only): a rank's half argmax, (value, local id) a row, and the ranks' merge
    argmax_half: ?gpu.Function = null,
    head_merge: ?gpu.Function = null,
    head_topk: ?gpu.Function = null, // sampled rows: a rank's half's top `want` (value, local id) candidates
    gpu_clock: ?gpu.Function, // profiles only
    /// HIP: nanoseconds a tick of the device's constant wall clock in 32.32 fixed point, glue.clock's last parameter
    /// (CUDA's %globaltimer counts nanoseconds itself).
    clock_ns_q32: u64 = 0,
    /// The functions are the AMD kit's (hip_load.zig): unload leaves its modules alone.
    kit_owned: bool = false,

    /// The three images (cuda.kernels.torch_pointwise, torch_movement and dsv41_ops, or the fatbins' bytes).
    pub fn load(d: *const gpu.Driver, pointwise: []const u8, movement: []const u8, family: []const u8) !Ops {
        var pw = try gpu.Module.load(d, pointwise);
        errdefer pw.unload();
        var mv = try gpu.Module.load(d, movement);
        errdefer mv.unload();
        var fm = try gpu.Module.load(d, family);
        errdefer fm.unload();
        return .{
            .pointwise = pw,
            .movement = mv,
            .family = fm,
            .to_f32 = try pw.function("tf_bf16_to_f32_kernel"),
            .f16_to_f32 = try fm.function("tf_ds_f16_to_f32_kernel"),
            .add2_bf16 = try fm.function("tf_ds_add2_bf16_kernel"),
            .topk_i64 = try fm.function("tf_ds_topk_i64_kernel"),
            .topk_indices = try fm.function("tf_ds_topk_indices_kernel"),
            .scatter = try fm.function("tf_ds_scatter_rows_kernel"),
            .cand_fast = try fm.function("tf_ds_cand_fast_kernel"),
            .iota_vis = try fm.function("tf_ds_iota_vis_kernel"),
            .l2_prefetch = try fm.function("tf_ds_l2_prefetch_kernel"),
            .block_max = try fm.function("tf_ds_block_max_kernel"),
            .pool_pick = try fm.function("tf_ds_pool_pick_kernel"),
            .apply_pool = try fm.function("tf_ds_apply_pool_kernel"),
            .to_bf16 = try pw.function("tf_f32_to_bf16_kernel"),
            .strided = try mv.function("tf_strided_copy_kernel"),
            .gather = try mv.function("tf_gather_rows_kernel"),
            .copy16 = try fm.function("tf_ds_copy_rows16_kernel"),
            .argmax_rows = try fm.function("tf_ds_argmax_rows_kernel"),
            .gpu_clock = try fm.function("tf_ds_clock_kernel"),
        };
    }

    pub fn unload(o: *Ops) void {
        if (!o.kit_owned) {
            o.pointwise.unload();
            o.movement.unload();
            o.family.unload();
        }
        o.* = undefined;
    }

    fn go(f: gpu.Function, s: gpu.Stream, grid: usize, block: u32, args: *gpu.Args) !void {
        try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = block } }, s, args);
    }

    /// `.float()` of `count` bf16 values (exact).
    pub fn toF32(o: *const Ops, s: gpu.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: gpu.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.to_f32, s, blocks(count, 256), 256, &a);
    }

    /// `.float()` of `count` fp16 values (exact).
    pub fn f16ToF32(o: *const Ops, s: gpu.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: gpu.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.f16_to_f32, s, blocks(count, 256), 256, &a);
    }

    /// Comm.sum of two ranks' fp32 partials then `.to(bf16)`: out = bf16(g0 + g1), one fp32 add in rank order.
    pub fn add2Bf16(o: *const Ops, s: gpu.Stream, g0: u64, g1: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: gpu.Args = .{};
        a.add(g0);
        a.add(g1);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.add2_bf16, s, blocks(count, 256), 256, &a);
    }

    /// keys.topk(k, sorted=False).values of unique int64 keys [rows, n] (row stride ks) into top [rows, k], the set in no
    /// particular order (_topk_finish sorts the indices).
    pub fn topkI64(o: *const Ops, s: gpu.Stream, keys: u64, ks: usize, rows: usize, n: usize, k: usize, top: u64) !void {
        if (rows == 0) return;
        if (k > n) return error.BadTopK;
        var a: gpu.Args = .{};
        a.add(keys);
        a.add(@as(c_longlong, @intCast(ks)));
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intCast(k)));
        a.add(top);
        try gpu.launch.launch(o.topk_i64, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// kernels.topk_indices(score, k) with torch.where(top < vis, top, -1): each row's k highest fp32 scores' columns
    /// ascending (ties to the lower column), a column at or past vis[r] as -1. score [rows, n] (row stride ss), vis
    /// [rows] int64, out [rows, k] int64.
    pub fn topkIndices(o: *const Ops, s: gpu.Stream, score: u64, ss: usize, rows: usize, n: usize, k: usize, vis: u64, out: u64) !void {
        if (rows == 0) return;
        if (k > n or k > 2048) return error.BadTopK;
        var a: gpu.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intCast(k)));
        a.add(vis);
        a.add(out);
        try gpu.launch.launch(o.topk_indices, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// dst row idx[i] = src row i (`t[idx] = rows`, distinct int64 indices): `rows` rows of `bytes` bytes, src rows
    /// `src_ld` bytes apart, dst rows `dst_ld`.
    pub fn scatterRows(o: *const Ops, s: gpu.Stream, src: u64, src_ld: usize, idx: u64, dst: u64, dst_ld: usize, bytes: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(src);
        a.add(@as(c_longlong, @intCast(src_ld)));
        a.add(idx);
        a.add(dst);
        a.add(@as(c_longlong, @intCast(dst_ld)));
        a.add(@as(c_longlong, @intCast(bytes)));
        a.add(@as(c_int, @intCast(rows)));
        try go(o.scatter, s, rows, 256, &a);
    }

    /// rounds.py _candidates_fast's mask when the pool takes every block: out [rows, nb] u8 (row stride os) = the block
    /// of bsize scores (row stride ss) has a maximum above -inf, or is the row's newest, (vis - 1) // bsize.
    pub fn candFast(o: *const Ops, s: gpu.Stream, score: u64, ss: usize, nb: usize, bsize: usize, vis: u64, out: u64, os: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(nb)));
        a.add(@as(c_int, @intCast(bsize)));
        a.add(vis);
        a.add(out);
        a.add(@as(c_longlong, @intCast(os)));
        try gpu.launch.launch(o.cand_fast, .{ .grid = .{ .x = blocks(nb, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Every 128-byte line of `pf`'s ranges touched into L2 (CUDA: one block of 128 threads; HIP: the kit's
    /// exl3.l2_prefetch, `blocks` x 256, 16-byte reads that allocate in the memory-side cache); writes nothing.
    pub fn l2Prefetch(o: *const Ops, s: gpu.Stream, pf: Prefetch, nblocks: u32) !void {
        try o.l2PrefetchSel(s, pf, nblocks, 3000, default_wave_ns);
    }

    /// The served decode settings (exl3/prefetch.py): 3 us before the first wave, waves of 128 chunks of 8 KiB at 230
    /// GB/s (TF_EXL3_L2_DELAY_NS, TF_EXL3_L2_RATE_GBPS).
    const default_wave_ns: c_longlong = @intFromFloat(128.0 * 8192.0 / 230.0);

    /// The same launch with its grid and pacing explicit (round.zig TF_DS_L2_PREFETCH_BLOCKS, and the glue test's
    /// l2_prefetch: delay_ns / wave_ns 0 time the touch itself). HIP's grid is also its share of the CUs.
    pub fn l2PrefetchSel(o: *const Ops, s: gpu.Stream, pf: Prefetch, nblocks: u32, delay_ns: c_longlong, wave_ns: c_longlong) !void {
        if (pf.n == 0) return;
        var a: gpu.Args = .{};
        a.add(pf);
        a.add(delay_ns);
        a.add(wave_ns);
        const shape: gpu.launch.Config = if (gpu.backend == .hip) .{ .grid = .{ .x = @max(nblocks, 1) }, .block = .{ .x = 256 } } else .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } };
        try gpu.launch.launch(o.l2_prefetch orelse return error.NoL2Prefetch, shape, s, &a);
    }

    /// The indexer's selection of every scanned key (its top-k takes all nb): out [rows, nb] int64 = j where j <
    /// vis[r], else -1 (vis [rows] int64), on the device.
    pub fn iotaVis(o: *const Ops, s: gpu.Stream, vis: u64, out: u64, nb: usize, rows: usize) !void {
        if (rows == 0 or nb == 0) return;
        var a: gpu.Args = .{};
        a.add(vis);
        a.add(out);
        a.add(@as(c_int, @intCast(nb)));
        try gpu.launch.launch(o.iota_vis, .{ .grid = .{ .x = blocks(nb, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The candidate pool's block maxima (model.py _candidates, rounds.py _candidate_blocks): out [rows, nb] fp32 (row
    /// stride os, nb = ceil(width / bsize)) = each block's maximum of the scores [rows, width] (row stride ss; the last
    /// block padded with -inf, a NaN wins), the row's newest block (vis - 1) // bsize pinned to +inf.
    pub fn blockMax(o: *const Ops, s: gpu.Stream, score: u64, ss: usize, width: usize, bsize: usize, vis: u64, out: u64, os: usize, rows: usize) !void {
        if (rows == 0) return;
        const nb = (width + bsize - 1) / bsize;
        var a: gpu.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(width)));
        a.add(@as(c_int, @intCast(bsize)));
        a.add(vis);
        a.add(out);
        a.add(@as(c_longlong, @intCast(os)));
        a.add(@as(c_int, @intCast(nb)));
        try gpu.launch.launch(o.block_max, .{ .grid = .{ .x = blocks(nb, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The pool from each row's top blocks idx [rows, k] int64 of the block maxima bmax [rows, nb] (row stride bs):
    /// _candidates' mask u8 [rows, nb] (row stride ms; zeros but the picked blocks above -inf) and/or
    /// _candidate_blocks' list int32 [rows, k] (the block, or -1 when its maximum is not above -inf); 0 leaves one out.
    pub fn poolPick(o: *const Ops, s: gpu.Stream, bmax: u64, bs: usize, nb: usize, idx: u64, k: usize, mask: u64, ms: usize, cblk: u64, rows: usize) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(bmax);
        a.add(@as(c_longlong, @intCast(bs)));
        a.add(@as(c_int, @intCast(nb)));
        a.add(idx);
        a.add(@as(c_int, @intCast(k)));
        a.add(mask);
        a.add(@as(c_longlong, @intCast(ms)));
        a.add(cblk);
        try gpu.launch.launch(o.pool_pick, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// model.py apply_candidates, in place: -inf at every column of score [rows, width] (row stride ss) whose block of
    /// bsize the row's pool mask (u8, row stride ms) leaves out.
    pub fn applyPool(o: *const Ops, s: gpu.Stream, score: u64, ss: usize, width: usize, bsize: usize, mask: u64, ms: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(width)));
        a.add(@as(c_int, @intCast(bsize)));
        a.add(mask);
        a.add(@as(c_longlong, @intCast(ms)));
        try gpu.launch.launch(o.apply_pool, .{ .grid = .{ .x = blocks(width, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// `.to(torch.bfloat16)` of `count` fp32 values (round to nearest even).
    pub fn toBf16(o: *const Ops, s: gpu.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: gpu.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.to_bf16 orelse return error.NoKernel, s, blocks(count, 256), 256, &a);
    }

    /// `rows` rows of `bytes` bytes from src (rows `src_ld` bytes apart) to dst (rows `dst_ld` bytes apart).
    pub fn copyRows(o: *const Ops, s: gpu.Stream, src: u64, src_ld: usize, dst: u64, dst_ld: usize, bytes: usize, rows: usize) !void {
        if (rows == 0) return;
        if (src_ld < bytes or dst_ld < bytes) return error.Overlap;
        if ((src | dst | src_ld | dst_ld | bytes) % 16 == 0 and rows <= 65535) {
            // 16-byte words, a word a thread (the same bytes)
            var w: gpu.Args = .{};
            w.add(src);
            w.add(@as(u64, src_ld / 16));
            w.add(dst);
            w.add(@as(u64, dst_ld / 16));
            w.add(@as(u64, bytes / 16));
            return gpu.launch.launch(o.copy16, .{ .grid = .{ .x = blocks(bytes / 16, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &w);
        }
        var a: gpu.Args = .{};
        a.add(src);
        a.add(dst);
        // tf_strided_copy (outer, middle, inner, source_outer, source_middle, destination_outer, destination_middle):
        // a row a block
        for ([_]u64{ rows, 1, bytes, src_ld, bytes, dst_ld, bytes }) |v| a.add(v);
        try go(o.strided, s, rows, 256, &a);
    }

    /// Each row's greedy token (sampling.argmax's: the first largest, a NaN never larger, 0 when the first value is
    /// NaN): out [rows] u32 of logits [rows, n] fp32 (row stride ld floats).
    pub fn argmaxRows(o: *const Ops, s: gpu.Stream, logits: u64, ld: usize, n: usize, rows: usize, out: u64) !void {
        if (rows == 0 or n == 0) return;
        var a: gpu.Args = .{};
        a.add(logits);
        a.add(@as(u64, ld));
        a.add(@as(c_int, @intCast(n)));
        a.add(out);
        try go(o.argmax_rows, s, rows, 1024, &a);
    }

    /// TF_DS_HEAD_ARGMAX: each row's argmax over this rank's half (the same choice as argmaxRows) as an 8-byte
    /// (value f32, local id u32) pair into out [rows]; `first` marks the half that holds vocabulary index 0 (rank 0),
    /// whose row[0]-is-NaN rows report a NaN value (headMerge's token then is 0).
    pub fn argmaxHalf(o: *const Ops, s: gpu.Stream, logits: u64, ld: usize, n: usize, rows: usize, out: u64, first: bool) !void {
        if (rows == 0 or n == 0) return;
        var a: gpu.Args = .{};
        a.add(logits);
        a.add(@as(u64, ld));
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intFromBool(first)));
        a.add(out);
        try go(o.argmax_half orelse return error.NoHeadArgmaxKernel, s, rows, 1024, &a);
    }

    /// TF_DS_HEAD_ARGMAX's merge: pairs [world, rows] (rank order) of each rank's half (value, local id) into out
    /// [rows] u32, the global token argmaxRows takes over [rank 0 half | rank 1 half] (the larger value, the lower id
    /// on a tie, NaN never larger, 0 when rank 0's row[0] was NaN).
    pub fn headMerge(o: *const Ops, s: gpu.Stream, pairs: u64, rows: usize, world: usize, half: usize, out: u64) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(pairs);
        a.add(@as(u32, @intCast(rows)));
        a.add(@as(u32, @intCast(world)));
        a.add(@as(u32, @intCast(half)));
        a.add(out);
        try go(o.head_merge orelse return error.NoHeadArgmaxKernel, s, blocks(rows, 32), 32, &a);
    }

    /// TF_DS_HEAD_ARGMAX's sampled rows: each row's `want` largest non-NaN logits of this rank's half as (value f32,
    /// local id u32) pairs into out (a row stride `stride` bytes: a u64 flag at offset 0, then `want` pairs, unused
    /// pairs (-inf, 0xffffffff)); `first` marks the half that holds vocabulary index 0.
    pub fn headTopk(o: *const Ops, s: gpu.Stream, logits: u64, ld: usize, n: usize, rows: usize, first: bool, want: usize, out: u64, stride: usize) !void {
        if (rows == 0 or n == 0 or want == 0) return;
        var a: gpu.Args = .{};
        a.add(logits);
        a.add(@as(u64, ld));
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intFromBool(first)));
        a.add(@as(c_int, @intCast(want)));
        a.add(out);
        a.add(@as(u64, stride));
        try go(o.head_topk orelse return error.NoHeadTopkKernel, s, rows, 1024, &a);
    }

    /// The GPU clock (ns) into buf[i] when the stream reaches it (a profile; on HIP the wall clock scaled to ns).
    pub fn gpuClock(o: *const Ops, s: gpu.Stream, buf: u64, tag: u32, reset: bool, cap: u32) !void {
        var a: gpu.Args = .{};
        a.add(buf);
        a.add(tag);
        a.add(@as(u32, @intFromBool(reset)));
        a.add(cap);
        if (gpu.backend == .hip) a.add(o.clock_ns_q32);
        try go(o.gpu_clock orelse return error.NoClockKernel, s, 1, 32, &a);
    }

    /// dst row i = src row idx[i] (int64 indices, rows of `bytes` bytes); an index outside [0, src_rows) sets the
    /// caller's zeroed uint32 flag `invalid` and leaves that row as it was.
    pub fn gatherRows(o: *const Ops, s: gpu.Stream, src: u64, src_rows: usize, idx: u64, dst: u64, bytes: usize, rows: usize, invalid: u64) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(idx);
        a.add(@as(u64, rows));
        a.add(@as(u64, src_rows));
        a.add(@as(u64, bytes));
        a.add(invalid);
        try go(o.gather, s, rows, 256, &a);
    }
};

test "launch geometry of the development launchers" {
    try std.testing.expectEqual(@as(u32, 1), blocks(1, 256));
    try std.testing.expectEqual(@as(u32, 2), blocks(257, 256));
    try std.testing.expectEqual(@as(u32, 65535), blocks(1 << 40, 256));
}
