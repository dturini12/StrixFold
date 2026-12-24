//! tf-dsv41-hip-glue-test --kit DIR [--receipt PATH] [--only CHECK]: w-arch's glue kernels and the hipBLAS binding on the GPU (plan
//! step 6), launched through the family's own code (ops.zig's launchers bound by hip_load.zig, hipblas.zig) and compared
//! with host references that share nothing with the kernels:
//! - the casts bit for bit over every one of the 65,536 bf16 and fp16 inputs (fp16 through Zig's own conversion);
//! - add2_bf16 bit for bit against the host's IEEE fp32 add and round-to-nearest-even (ties, denormals, overflow, ±0);
//!   a NaN must stay a NaN (its payload rule is reported, ADAPTER.md 14);
//! - the row movers byte for byte, including every byte they must leave alone and the gather's invalid flag;
//! - argmax_rows against sampling.argmax, the host rule it implements (ties, NaN, ±inf, ±0, row lengths);
//! - the profile clock: count, cap, reset, order, and its nanoseconds bracketed by the host's clock;
//! - the decode index's tile selection by the top-k (TF_DS_INDEX_TILE_SELECT) against _topk_sel's and the host's;
//! - the same selection split between two ranks by keys (tri_index.topkKeysPruned, topkMerge) against the whole row's and
//!   the host's, eager and replayed over changed rows, and both forms' times with the caches swept before each launch;
//! - a gather's collect and the mHC mixes behind it in one launch (TF_COLL_FOLD_HCPRE2) against the two launches, a host
//!   thread in the peer's place: every output byte, and the ways a gather fails; TF_COLL_FOLD_LATE
//!   through the engine's own mixes and gathers (coll_late); times with --only coll_fold_times;
//! - hipBLAS's fp32 GEMMs in the family's four call shapes against an FP64 reference: every element within
//!   γ_k·Σ|x·w| (u = 2^-24), and a second run bit-identical.
//! With --cross LABEL=DIR (repeatable): another implementation's code objects (CUDA kernel names), each glue operation
//! run through the same launcher on the same inputs and compared byte for byte with glue.* (the cross-check of w-tri's
//! gfx1151-native ports and the component kit's). Run under the GPU lock (tools/dsv41-hip/run_gpu_tests.sh).

const std = @import("std");
const gpu = @import("gpu");
const dsv41 = @import("dsv41");
const ops_mod = dsv41.ops;
const hip_load = dsv41.hip_load;
const sampling = dsv41.sampling;
const Blas = dsv41.blas.Blas;

const Fail = error{CheckFailed};

const Receipt = struct {
    gpa: std.mem.Allocator,
    checks: std.ArrayList(u8) = .empty,
    passed: u32 = 0,
    failed: u32 = 0,
    detail: [2048]u8 = undefined,
    detail_len: usize = 0,
    only: ?[]const u8 = null, // --only: the one check to run

    fn note(r: *Receipt, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(r.detail[r.detail_len..], fmt, args) catch return;
        r.detail_len += s.len;
    }

    fn expect(r: *Receipt, ok: bool, comptime fmt: []const u8, args: anytype) Fail!void {
        if (ok) return;
        r.note(" FAILED: " ++ fmt, args);
        return error.CheckFailed;
    }

    fn run(r: *Receipt, name: []const u8, comptime f: anytype, ctx: anytype) !void {
        if (r.only) |o| if (!std.mem.eql(u8, o, name)) return;
        r.detail_len = 0;
        const t0 = nowNs();
        const ok = if (f(r, ctx)) |_| true else |e| blk: {
            if (e != error.CheckFailed) r.note(" error {s}", .{@errorName(e)});
            break :blk false;
        };
        r.note(" ({d} ms)", .{(nowNs() - t0) / std.time.ns_per_ms});
        if (ok) r.passed += 1 else r.failed += 1;
        std.debug.print("{s} {s}: {s}\n", .{ if (ok) "PASS" else "FAIL", name, r.detail[0..r.detail_len] });
        const sep: []const u8 = if (r.checks.items.len == 0) "" else ",\n";
        try r.checks.appendSlice(r.gpa, try std.fmt.allocPrint(r.gpa, "{s}    {{\"name\": \"{s}\", \"ok\": {}, \"detail\": \"", .{ sep, name, ok }));
        for (r.detail[0..r.detail_len]) |c| {
            if (c == '"' or c == '\\') try r.checks.append(r.gpa, '\\');
            try r.checks.append(r.gpa, if (c < 0x20) ' ' else c);
        }
        try r.checks.appendSlice(r.gpa, "\"}");
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// splitmix64
fn mix(x0: u64) u64 {
    var x = x0 +% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

const Env = struct {
    gpa: std.mem.Allocator,
    d: *const gpu.Driver,
    s: gpu.Stream,
    kit: *gpu.Kit,
    o: ops_mod.Ops,
    wall_clock_hz: u64,
};

/// A device copy of `items` (any slice).
fn upload(e: *const Env, items: anytype) !gpu.DeviceBuffer {
    return gpu.DeviceBuffer.fromHost(e.d, std.mem.sliceAsBytes(items));
}

/// The stream's work done, then `out` from `buf` at `offset` bytes.
fn download(e: *const Env, buf: gpu.DeviceBuffer, offset: usize, out: anytype) !void {
    try e.s.synchronize();
    try buf.download(offset, std.mem.sliceAsBytes(out));
}

fn isNan32(u: u32) bool {
    return u & 0x7f800000 == 0x7f800000 and u & 0x007fffff != 0;
}

fn isNan16(u: u16) bool {
    return u & 0x7f80 == 0x7f80 and u & 0x007f != 0;
}

/// fp32 bits to bf16 by round to nearest even (a non-NaN input).
fn bf16Rne(u: u32) u16 {
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// ---- the casts

/// Every bf16 pattern, then more values than the 65,535-block grid holds (the grid-stride loop's second pass).
fn bf16ToF32(r: *Receipt, e: *const Env) !void {
    const count: usize = 65535 * 256 + 4451;
    const in = try e.gpa.alloc(u16, count);
    defer e.gpa.free(in);
    for (in, 0..) |*v, i| v.* = if (i < 65536) @intCast(i) else @truncate(mix(i));
    var din = try upload(e, in);
    defer din.free();
    var dout = try gpu.DeviceBuffer.alloc(e.d, count * 4);
    defer dout.free();
    try dout.fill8(0xA5, null);
    try e.o.toF32(e.s, din.ptr, dout.ptr, count);
    const out = try e.gpa.alloc(u32, count);
    defer e.gpa.free(out);
    try download(e, dout, 0, out);
    var bad: usize = 0;
    for (in, out, 0..) |b, got, i| if (got != @as(u32, b) << 16) {
        if (bad == 0) r.note(" first difference at {d}: bf16 {x:0>4} gave {x:0>8}", .{ i, b, got });
        bad += 1;
    };
    r.note("{d} values (all 65,536 patterns incl. NaN payloads, then past the 65,535-block grid): {d} differ from the high-half rule", .{ count, bad });
    try r.expect(bad == 0, "bf16 -> fp32 is not exact", .{});
}

/// Every fp16 pattern against Zig's own fp16 -> fp32 conversion; NaN in, NaN out (payload rule reported).
fn f16ToF32(r: *Receipt, e: *const Env) !void {
    const count: usize = 65536;
    const in = try e.gpa.alloc(u16, count);
    defer e.gpa.free(in);
    for (in, 0..) |*v, i| v.* = @intCast(i);
    var din = try upload(e, in);
    defer din.free();
    var dout = try gpu.DeviceBuffer.alloc(e.d, count * 4);
    defer dout.free();
    try e.o.f16ToF32(e.s, din.ptr, dout.ptr, count);
    const out = try e.gpa.alloc(u32, count);
    defer e.gpa.free(out);
    try download(e, dout, 0, out);
    var bad: usize = 0;
    var nans: usize = 0;
    var nan_same: usize = 0;
    var subnormals: usize = 0;
    for (in, out) |b, got| {
        const want: u32 = @bitCast(@as(f32, @as(f16, @bitCast(b))));
        if (b & 0x7c00 == 0x7c00 and b & 0x03ff != 0) {
            nans += 1;
            if (!isNan32(got)) {
                if (bad == 0) r.note(" fp16 NaN {x:0>4} gave {x:0>8}", .{ b, got });
                bad += 1;
            }
            if (got == want) nan_same += 1;
            continue;
        }
        if (b & 0x7c00 == 0 and b & 0x03ff != 0) subnormals += 1;
        if (got != want) {
            if (bad == 0) r.note(" fp16 {x:0>4} gave {x:0>8}, host {x:0>8}", .{ b, got, want });
            bad += 1;
        }
    }
    r.note("all 65,536 fp16 patterns: {d} non-NaN ({d} subnormal) exact, {d} NaN stay NaN ({d} with the host's bits); {d} wrong", .{ count - nans, subnormals, nans, nan_same, bad });
    try r.expect(bad == 0, "fp16 -> fp32 is not exact", .{});
}

/// add2_bf16's inputs: the designed edge cases, then random pairs (raw bit patterns, and partial-sized values).
fn add2Inputs(gpa: std.mem.Allocator, g0: *std.ArrayList(u32), g1: *std.ArrayList(u32)) !void {
    // round-to-nearest-even at every kind of low half (exact sums: x + 0), both parities, near the top and bottom
    const highs = [_]u16{ 0x0000, 0x0001, 0x0002, 0x0080, 0x0081, 0x3f80, 0x3f81, 0x7f7e, 0x7f7f, 0x8000, 0x8001, 0x8080, 0xbf80, 0xbf81, 0xff7e, 0xff7f };
    const lows = [_]u16{ 0x0000, 0x0001, 0x7fff, 0x8000, 0x8001, 0xffff };
    for (highs) |h| for (lows) |l| {
        try g0.append(gpa, @as(u32, h) << 16 | l);
        try g1.append(gpa, 0);
    };
    for (0..4096) |i| {
        const h: u32 = @as(u32, @truncate(mix(i))) & 0xffff0000;
        if (isNan32(h | 0x8000)) continue;
        try g0.append(gpa, h | 0x8000); // a tie
        try g1.append(gpa, 0);
    }
    // denormal sums (both operands subnormal, either sign), signed zeros, overflow to infinity, inf - inf, NaN inputs
    for (0..4096) |i| {
        const x = mix(@as(u64, 1) << 56 ^ i);
        try g0.append(gpa, @as(u32, @truncate(x)) & 0x807fffff);
        try g1.append(gpa, @as(u32, @truncate(x >> 32)) & 0x807fffff);
    }
    const specials = [_][2]u32{
        .{ 0x00000000, 0x80000000 }, .{ 0x80000000, 0x80000000 }, .{ 0x80000000, 0x00000000 }, .{ 0x3f800000, 0xbf800000 },
        .{ 0x7f7fffff, 0x7f7fffff }, .{ 0xff7fffff, 0xff7fffff }, .{ 0x7f7f8000, 0x00000000 }, .{ 0x7f7f7fff, 0x00000000 },
        .{ 0x7f800000, 0x3f800000 }, .{ 0xff800000, 0x3f800000 }, .{ 0x7f800000, 0xff800000 }, .{ 0x7fc12345, 0x3f800000 },
        .{ 0x3f800000, 0xffa00001 }, .{ 0x7f800001, 0x00000000 }, .{ 0xffffffff, 0x7f800000 }, .{ 0x00800000, 0x80000001 },
    };
    for (specials) |p| {
        try g0.append(gpa, p[0]);
        try g1.append(gpa, p[1]);
    }
    // random: raw bit patterns (every exponent pairing), then fp32 partials of similar size (the reduction's case)
    for (0..1 << 21) |i| {
        const x = mix(@as(u64, 3) << 56 ^ i);
        try g0.append(gpa, @truncate(x));
        try g1.append(gpa, @truncate(x >> 32));
    }
    for (0..1 << 21) |i| {
        const x = mix(@as(u64, 5) << 56 ^ i);
        const sa: u32 = @truncate(x >> 63 << 31);
        const sb: u32 = @truncate(x >> 62 << 31);
        const ea: u32 = 127 - 20 + @as(u32, @truncate((x >> 48) % 40));
        const eb: u32 = ea + 2 - @as(u32, @truncate((x >> 56) % 5));
        // (Zig's | and & share one precedence level: the mantissa mask needs its parentheses)
        try g0.append(gpa, sa | ea << 23 | (@as(u32, @truncate(x)) & 0x7fffff));
        try g1.append(gpa, sb | eb << 23 | (@as(u32, @truncate(x >> 23)) & 0x7fffff));
    }
}

/// out = bf16(g0 + g1): the designed edge cases, then random pairs (raw bit patterns, and partial-sized values).
fn add2Bf16(r: *Receipt, e: *const Env) !void {
    var g0: std.ArrayList(u32) = .empty;
    defer g0.deinit(e.gpa);
    var g1: std.ArrayList(u32) = .empty;
    defer g1.deinit(e.gpa);
    try add2Inputs(e.gpa, &g0, &g1);
    const count = g0.items.len;
    var d0 = try upload(e, g0.items);
    defer d0.free();
    var d1 = try upload(e, g1.items);
    defer d1.free();
    var dout = try gpu.DeviceBuffer.alloc(e.d, count * 2);
    defer dout.free();
    try e.o.add2Bf16(e.s, d0.ptr, d1.ptr, dout.ptr, count);
    const out = try e.gpa.alloc(u16, count);
    defer e.gpa.free(out);
    try download(e, dout, 0, out);
    var bad: usize = 0;
    var nans: usize = 0;
    var nan_quiet_rule: usize = 0;
    var ties: usize = 0;
    var subnormal_sums: usize = 0;
    var normal_pairs: usize = 0; // both operands normal and within a factor 2^5 of each other (partials)
    for (g0.items, g1.items, out) |a, b, got| {
        const sum: f32 = @as(f32, @bitCast(a)) + @as(f32, @bitCast(b));
        const u: u32 = @bitCast(sum);
        if (isNan32(u)) {
            nans += 1;
            if (!isNan16(got)) {
                if (bad == 0) r.note(" {x:0>8} + {x:0>8} is NaN, gave {x:0>4}", .{ a, b, got });
                bad += 1;
            }
            if (got == @as(u16, @truncate(u >> 16)) | 0x40) nan_quiet_rule += 1;
            continue;
        }
        if (u & 0xffff == 0x8000) ties += 1;
        const ea = (a >> 23) & 0xff;
        const eb = (b >> 23) & 0xff;
        if (ea != 0 and eb != 0 and ea != 0xff and eb != 0xff and @max(ea, eb) - @min(ea, eb) <= 5) normal_pairs += 1;
        if (u & 0x7f800000 == 0 and u & 0x7fffff != 0) subnormal_sums += 1;
        if (got != bf16Rne(u)) {
            if (bad == 0) r.note(" {x:0>8} + {x:0>8} = {x:0>8} gave {x:0>4}, want {x:0>4}", .{ a, b, u, got, bf16Rne(u) });
            bad += 1;
        }
    }
    r.note("{d} pairs ({d} exact ties, {d} subnormal sums, {d} normal pairs of similar size): {d} wrong; {d} NaN sums stay NaN, {d} of them as (sum bits >> 16) | 0x40 (quieted, payload kept; CUDA's cvt.rn.bf16.f32 gives a canonical NaN)", .{ count, ties, subnormal_sums, normal_pairs, bad, nans, nan_quiet_rule });
    try r.expect(bad == 0, "add2_bf16 is not the fp32 add rounded to nearest even", .{});
}

// ---- the row movers

/// `n` bytes of a pattern (distinct from anything a mover writes).
fn pattern(a: std.mem.Allocator, n: usize, seed: u64) ![]u8 {
    const out = try a.alloc(u8, n);
    for (out, 0..) |*b, i| b.* = @truncate(mix(seed ^ (i *% 0x100000001b3)) >> 17);
    return out;
}

/// The first `rows` of a random permutation of [0, n).
fn distinct(a: std.mem.Allocator, n: usize, rows: usize, seed: u64) ![]i64 {
    const all = try a.alloc(i64, n);
    defer a.free(all);
    for (all, 0..) |*v, i| v.* = @intCast(i);
    for (0..rows) |i| {
        const j = i + @as(usize, @intCast(mix(seed + i) % (n - i)));
        std.mem.swap(i64, &all[i], &all[j]);
    }
    return a.dupe(i64, all[0..rows]);
}

const ScatterCase = struct { rows: usize, bytes: usize, src_ld: usize, dst_ld: usize, dst_rows: usize, src_off: usize, dst_off: usize };

fn scatterRows(r: *Receipt, e: *const Env) !void {
    const cases = [_]ScatterCase{
        // the window ring's rows (512 bf16), aligned: 16-byte words
        .{ .rows = 64, .bytes = 1024, .src_ld = 1024, .dst_ld = 1024, .dst_rows = 256, .src_off = 0, .dst_off = 0 },
        .{ .rows = 33, .bytes = 1152, .src_ld = 2048, .dst_ld = 1280, .dst_rows = 97, .src_off = 16, .dst_off = 32 },
        // unaligned rows and bases: byte copies
        .{ .rows = 37, .bytes = 1000, .src_ld = 1003, .dst_ld = 1007, .dst_rows = 61, .src_off = 3, .dst_off = 5 },
    };
    for (cases, 0..) |c, ci| {
        const src = try pattern(e.gpa, c.src_off + c.rows * c.src_ld, 11 + ci);
        defer e.gpa.free(src);
        const dst0 = try pattern(e.gpa, c.dst_off + c.dst_rows * c.dst_ld + 64, 23 + ci);
        defer e.gpa.free(dst0);
        const idx = try distinct(e.gpa, c.dst_rows, c.rows, 31 + ci);
        defer e.gpa.free(idx);
        var dsrc = try upload(e, src);
        defer dsrc.free();
        var ddst = try upload(e, dst0);
        defer ddst.free();
        var didx = try upload(e, idx);
        defer didx.free();
        try e.o.scatterRows(e.s, dsrc.ptr + c.src_off, c.src_ld, didx.ptr, ddst.ptr + c.dst_off, c.dst_ld, c.bytes, c.rows);
        const want = try e.gpa.dupe(u8, dst0);
        defer e.gpa.free(want);
        for (idx, 0..) |t, i| {
            const at = c.dst_off + @as(usize, @intCast(t)) * c.dst_ld;
            @memcpy(want[at..][0..c.bytes], src[c.src_off + i * c.src_ld ..][0..c.bytes]);
        }
        const got = try e.gpa.alloc(u8, dst0.len);
        defer e.gpa.free(got);
        try download(e, ddst, 0, got);
        const bad = std.mem.indexOfDiff(u8, got, want);
        r.note("{s}{d} rows of {d} B (ld {d}/{d}, bases +{d}/+{d}): {s}", .{ if (ci == 0) "" else "; ", c.rows, c.bytes, c.src_ld, c.dst_ld, c.src_off, c.dst_off, if (bad == null) "exact" else "DIFFERENT" });
        try r.expect(bad == null, "first wrong byte {d}", .{bad orelse 0});
    }
}

/// dst row i = src row idx[i] over the Markov embedding's real size (129,280 rows of 512 B); out-of-range indices set
/// the flag and leave their rows alone.
fn gatherRows(r: *Receipt, e: *const Env) !void {
    const src_rows: usize = 129280;
    const bytes: usize = 512;
    const rows: usize = 64;
    const src = try pattern(e.gpa, src_rows * bytes, 41);
    defer e.gpa.free(src);
    var dsrc = try upload(e, src);
    defer dsrc.free();
    const dst0 = try pattern(e.gpa, rows * bytes, 43);
    defer e.gpa.free(dst0);
    var ddst = try upload(e, dst0);
    defer ddst.free();
    var dflag = try gpu.DeviceBuffer.alloc(e.d, 4);
    defer dflag.free();
    const idx = try e.gpa.alloc(i64, rows);
    defer e.gpa.free(idx);
    for (idx, 0..) |*v, i| v.* = @intCast(mix(i + 47) % src_rows);
    idx[0] = 0;
    idx[rows - 1] = @intCast(src_rows - 1);
    for (0..2) |pass| {
        // pass 1: two indices out of range (-1 and src_rows), the rest as before
        if (pass == 1) {
            idx[5] = -1;
            idx[9] = @intCast(src_rows);
            try ddst.upload(0, dst0);
        }
        var didx = try upload(e, idx);
        defer didx.free();
        try dflag.fill32(0, null);
        try e.o.gatherRows(e.s, dsrc.ptr, src_rows, didx.ptr, ddst.ptr, bytes, rows, dflag.ptr);
        const got = try e.gpa.alloc(u8, rows * bytes);
        defer e.gpa.free(got);
        try download(e, ddst, 0, got);
        var flag: [1]u32 = undefined;
        try download(e, dflag, 0, flag[0..]);
        const want = try e.gpa.dupe(u8, dst0);
        defer e.gpa.free(want);
        for (idx, 0..) |t, i| if (t >= 0 and t < @as(i64, @intCast(src_rows))) @memcpy(want[i * bytes ..][0..bytes], src[@as(usize, @intCast(t)) * bytes ..][0..bytes]);
        const bad = std.mem.indexOfDiff(u8, got, want);
        const want_flag: u32 = if (pass == 1) 1 else 0;
        r.note("{s}{d} rows of {d} B from {d}: {s}, invalid flag {d}", .{ if (pass == 0) "" else "; with indices -1 and 129280: ", rows, bytes, src_rows, if (bad == null) "exact" else "DIFFERENT", flag[0] });
        try r.expect(bad == null and flag[0] == want_flag, "first wrong byte {d}, flag {d} (want {d})", .{ bad orelse 0, flag[0], want_flag });
    }
}

/// ops.copyRows in the draft's confidence-head shapes (16-byte words) and an unaligned one (tf_strided_copy), then the
/// strided copy's general three-level form through its bound kernel.
fn copyRows(r: *Receipt, e: *const Env) !void {
    const rows: usize = 64;
    const d: usize = 5120;
    const rank: usize = 256;
    const w = d + rank;
    const total = rows * w * 4 + 256;
    const xcf = try pattern(e.gpa, rows * d * 4, 51);
    defer e.gpa.free(xcf);
    const ef = try pattern(e.gpa, rows * rank * 4, 53);
    defer e.gpa.free(ef);
    const conf0 = try pattern(e.gpa, total, 57);
    defer e.gpa.free(conf0);
    var dx = try upload(e, xcf);
    defer dx.free();
    var de = try upload(e, ef);
    defer de.free();
    var dc = try upload(e, conf0);
    defer dc.free();
    try e.o.copyRows(e.s, dx.ptr, d * 4, dc.ptr, w * 4, d * 4, rows);
    try e.o.copyRows(e.s, de.ptr, rank * 4, dc.ptr + d * 4, w * 4, rank * 4, rows);
    const want = try e.gpa.dupe(u8, conf0);
    defer e.gpa.free(want);
    for (0..rows) |i| {
        @memcpy(want[i * w * 4 ..][0 .. d * 4], xcf[i * d * 4 ..][0 .. d * 4]);
        @memcpy(want[i * w * 4 + d * 4 ..][0 .. rank * 4], ef[i * rank * 4 ..][0 .. rank * 4]);
    }
    const got = try e.gpa.alloc(u8, total);
    defer e.gpa.free(got);
    try download(e, dc, 0, got);
    var bad = std.mem.indexOfDiff(u8, got, want);
    r.note("confidence-head rows [{d}, {d}] + [{d}, {d}] into [{d}, {d}] fp32 (words): {s}", .{ rows, d, rows, rank, rows, w, if (bad == null) "exact" else "DIFFERENT" });
    try r.expect(bad == null, "first wrong byte {d}", .{bad orelse 0});

    // unaligned: tf_strided_copy's row form (ops.copyRows' fallback)
    try dc.upload(0, conf0);
    try e.o.copyRows(e.s, dx.ptr + 3, 1001, dc.ptr + 7, 1013, 999, 37);
    @memcpy(want, conf0);
    for (0..37) |i| @memcpy(want[7 + i * 1013 ..][0..999], xcf[3 + i * 1001 ..][0..999]);
    try download(e, dc, 0, got);
    bad = std.mem.indexOfDiff(u8, got, want);
    r.note("; 37 unaligned rows of 999 B (ld 1001/1013): {s}", .{if (bad == null) "exact" else "DIFFERENT"});
    try r.expect(bad == null, "first wrong byte {d}", .{bad orelse 0});

    // the general [outer, middle, inner] form
    const K = gpu.Kernel("glue.strided_copy", hip_load.params.StridedCopy);
    const k = try K.bind(e.kit, &.{});
    try dc.upload(0, conf0);
    const p: hip_load.params.StridedCopy = .{ .src = dx.ptr + 1, .dst = dc.ptr + 2, .outer = 9, .middle = 5, .inner = 7, .src_outer = 211, .src_middle = 13, .dst_outer = 101, .dst_middle = 17 };
    try k.launch(e.s, .{ .grid = .{ .x = 9 }, .block = .{ .x = 256 } }, p);
    @memcpy(want, conf0);
    for (0..9) |g| for (0..5) |m| @memcpy(want[2 + g * 101 + m * 17 ..][0..7], xcf[1 + g * 211 + m * 13 ..][0..7]);
    try download(e, dc, 0, got);
    bad = std.mem.indexOfDiff(u8, got, want);
    r.note("; [9, 5, 7 B] with strides 211/13 -> 101/17: {s}", .{if (bad == null) "exact" else "DIFFERENT"});
    try r.expect(bad == null, "first wrong byte {d}", .{bad orelse 0});
}

// ---- argmax

fn argmaxRows(r: *Receipt, e: *const Env) !void {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const lens = [_]usize{ 129280, 1, 31, 1023, 1025, 4097 };
    var cases: usize = 0;
    for (lens) |n| {
        const rows: usize = 12;
        const ld = n + 37;
        const x = try e.gpa.alloc(f32, rows * ld);
        defer e.gpa.free(x);
        for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i64, @intCast(mix(i + n) % 2_000_001)) - 1_000_000)) / 64.0;
        const at = struct {
            fn f(row: []f32, i: usize) *f32 {
                return &row[@min(i, row.len - 1)];
            }
        }.f;
        for (0..rows) |ri| {
            const row = x[ri * ld ..][0..n];
            switch (ri) {
                0 => {}, // random
                1 => for ([_]usize{ n * 3 / 5, n / 7, n - 1 }) |i| {
                    at(row, i).* = 1e9; // a tie at three places: the first wins
                },
                2 => row[0] = nan, // a leading NaN: 0
                3 => for ([_]usize{ n / 3, n / 2, n - 1 }) |i| {
                    at(row, i).* = nan; // NaNs never win
                },
                4 => @memset(row, -inf),
                5 => @memset(row, nan),
                6 => {
                    at(row, n / 2).* = inf;
                    at(row, n / 4).* = inf;
                },
                7 => {
                    @memset(row, -1);
                    at(row, n / 3).* = -0.0;
                    at(row, n / 5).* = 0.0;
                },
                8 => row[0] = 1e9,
                9 => row[n - 1] = 1e9,
                10 => {
                    @memset(row, -inf);
                    at(row, n - 1).* = nan;
                },
                else => @memset(row, 3.5), // all equal
            }
        }
        var dx = try upload(e, x);
        defer dx.free();
        var dout = try gpu.DeviceBuffer.alloc(e.d, rows * 4);
        defer dout.free();
        try e.o.argmaxRows(e.s, dx.ptr, ld, n, rows, dout.ptr);
        var got: [12]u32 = undefined;
        try download(e, dout, 0, got[0..]);
        for (0..rows) |ri| {
            const want = sampling.argmax(x[ri * ld ..][0..n]);
            cases += 1;
            try r.expect(got[ri] == want, "n {d} row {d}: {d}, sampling.argmax {d}", .{ n, ri, got[ri], want });
        }
    }
    r.note("{d} rows (n {any}, row stride n + 37; ties, NaN first/inside/everywhere, all -inf, +inf twice, +0 before -0, ends): each equals sampling.argmax", .{ cases, lens });
}

// ---- TF_DS_HEAD_ARGMAX: the halves' argmax and their merge

fn headArgmax(r: *Receipt, e: *const Env) !void {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const half = 64640; // a TP2 rank's vocabulary columns
    const vocab = 2 * half;
    var rows: usize = 1;
    var cases: usize = 0;
    while (rows <= 16) : (rows += 1) {
        const x = try e.gpa.alloc(f32, rows * vocab);
        defer e.gpa.free(x);
        for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i64, @intCast(mix(i) % 2_000_001)) - 1_000_000)) / 64.0;
        for (0..rows) |ri| {
            const row = x[ri * vocab ..][0..vocab];
            switch (ri % 13) {
                0 => {}, // random
                1 => { // many equal maxima: the first
                    for ([_]usize{ vocab * 3 / 5, vocab / 7, vocab - 1 }) |i| row[i] = 1e9;
                },
                2 => row[0] = nan, // a leading NaN: 0, whatever the rest of the row
                3 => {
                    for ([_]usize{ vocab / 3, half + 7, vocab - 1 }) |i| row[i] = nan; // NaNs never win
                },
                4 => @memset(row, -inf),
                5 => @memset(row, nan),
                6 => {
                    row[vocab / 2] = inf;
                    row[vocab / 4] = inf;
                },
                7 => {
                    @memset(row, -1);
                    row[half / 2] = -0.0;
                    row[half / 3] = 0.0;
                },
                8 => @memset(row, 3.5),
                9 => { // equal maxima at the boundary: the lower id
                    row[half - 1] = 2e9;
                    row[half] = 2e9;
                },
                10 => { // the maximum in rank 1's first column
                    row[half - 1] = 5.0;
                    row[half] = 6.0;
                },
                11 => @memset(row[half..], nan), // rank 1's half all NaN: nothing from it can win
                else => { // ties on each side and across them
                    row[vocab / 5] = 9.0;
                    row[vocab / 3] = 9.0;
                    row[half + half / 5] = 9.0;
                },
            }
        }
        var dx = try upload(e, x);
        defer dx.free();
        var dpairs = try gpu.DeviceBuffer.alloc(e.d, 2 * rows * 8); // [rank, rows] (value, local id)
        defer dpairs.free();
        var dout = try gpu.DeviceBuffer.alloc(e.d, rows * 4);
        defer dout.free();
        var dref = try gpu.DeviceBuffer.alloc(e.d, rows * 4);
        defer dref.free();
        // each rank's own half from the same rows, then the merge, then the full row's argmaxRows as the reference
        try e.o.argmaxHalf(e.s, dx.ptr, vocab, half, rows, dpairs.ptr, true);
        try e.o.argmaxHalf(e.s, dx.ptr + @as(u64, half) * @sizeOf(f32), vocab, half, rows, dpairs.ptr + @as(u64, rows) * 8, false);
        try e.o.headMerge(e.s, dpairs.ptr, rows, 2, half, dout.ptr);
        try e.o.argmaxRows(e.s, dx.ptr, vocab, vocab, rows, dref.ptr);
        const got = try e.gpa.alloc(u32, rows);
        defer e.gpa.free(got);
        const want = try e.gpa.alloc(u32, rows);
        defer e.gpa.free(want);
        try download(e, dout, 0, got);
        try download(e, dref, 0, want);
        for (0..rows) |ri| {
            cases += 1;
            try r.expect(got[ri] == want[ri], "R {d} row {d} (case {d}): halves' merge {d}, argmaxRows {d}", .{ rows, ri, ri % 13, got[ri], want[ri] });
        }
    }
    r.note("{d} rows (R = 1..16, {d}-column halves; random, ties across and at the boundary, all equal, leading/inside/everywhere NaN, all -inf, +inf twice, +0/-0, one half all NaN): each equals argmaxRows", .{ cases, @as(usize, half) });
}


// ---- TF_DS_HEAD_ARGMAX sampled rows: a half's top candidates and the host merge

fn headSample(r: *Receipt, e: *const Env) !void {
    const round = dsv41.round;
    const nan = std.math.nan(f32);
    const half = 64640; // a TP2 rank's vocabulary columns
    const vocab = 2 * half;
    const rows = 10;
    const wants = [_]usize{ 9, 28, 64 }; // top_k 1, 20, 56 + MARGIN 8
    var cases: usize = 0;
    var rows_checked: usize = 0;
    var flagged_rows: usize = 0;
    for (wants) |want| {
        const x = try e.gpa.alloc(f32, rows * vocab);
        defer e.gpa.free(x);
        for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i64, @intCast(mix(i + want) % 2_000_001)) - 1_000_000)) / 64.0;
        for (0..rows) |ri| {
            const row = x[ri * vocab ..][0..vocab];
            switch (ri) {
                0 => {}, // random
                1 => { // equal maxima within a half
                    for ([_]usize{ vocab / 5, vocab / 3, vocab - 1 }) |i| row[i] = 1e9;
                },
                2 => { // equal at the boundary: the lower global id
                    row[half - 1] = 2e9;
                    row[half] = 2e9;
                },
                3 => { // the top candidate on rank 1
                    row[half - 1] = 5.0;
                    row[half] = 6.0;
                },
                4 => { // -0.0 and +0.0 compare equal: the lower id, both values' bits kept
                    @memset(row, -1);
                    row[half / 2] = -0.0;
                    row[half / 3] = 0.0;
                },
                5 => row[2] = nan, // in rank 0's first values: the flag (the host runs the full path)
                6 => row[20] = nan, // inside topCandidates' first `want` only for the wider wants
                7 => @memset(row[half..], nan), // rank 1's half all NaN: nothing from it can win
                8 => @memset(row, 3.5), // all equal
                9 => { // equal values at the cut, spread over both halves
                    row[want] = 9.0;
                    row[want + 1] = 9.0;
                    row[half + want] = 9.0;
                    row[half + want + 1] = 9.0;
                },
                else => unreachable,
            }
        }
        var dx = try upload(e, x);
        defer dx.free();
        const stride = round.cand_stride;
        var dout = try gpu.DeviceBuffer.alloc(e.d, 2 * rows * stride);
        defer dout.free();
        try dout.fill8(0xA5, null);
        if (e.o.head_topk == null) return r.expect(false, "the kit has no aux.head_topk", .{});
        try e.o.headTopk(e.s, dx.ptr, vocab, half, rows, true, want, dout.ptr, stride);
        try e.o.headTopk(e.s, dx.ptr + @as(u64, half) * @sizeOf(f32), vocab, half, rows, false, want, dout.ptr + @as(u64, rows) * stride, stride);
        const got = try e.gpa.alloc(u8, 2 * rows * stride);
        defer e.gpa.free(got);
        try download(e, dout, 0, got);
        for (0..rows) |ri| {
            const full_row = x[ri * vocab ..][0..vocab];
            var want_flag = false;
            for (0..want) |j| {
                if (full_row[j] != full_row[j]) want_flag = true;
            }
            const flag = round.candFlag(got, 0, rows, ri) != 0;
            cases += 1;
            try r.expect(flag == want_flag, "want {d} row {d} (case {d}): NaN flag {any}, expected {any}", .{ want, ri, ri, flag, want_flag });
            if (flag) {
                flagged_rows += 1;
                continue; // the host runs the full path: its topCandidates is the contaminated one
            }
            var values: [sampling.max_candidates]f32 = undefined;
            var ids: [sampling.max_candidates]i64 = undefined;
            const n = round.mergeCandidates(got, rows, ri, 2, half, want, &values, &ids);
            var ev: [sampling.max_candidates]f32 = undefined;
            var ei: [sampling.max_candidates]i64 = undefined;
            const ew = sampling.topCandidates(full_row, want, &ev, &ei);
            try r.expect(n == ew, "want {d} row {d}: merge has {d} candidates, topCandidates {d}", .{ want, ri, n, ew });
            for (0..@min(n, ew)) |j| {
                try r.expect(ids[j] == ei[j], "want {d} row {d} candidate {d}: id {d}, topCandidates {d}", .{ want, ri, j, ids[j], ei[j] });
                try r.expect(@as(u32, @bitCast(values[j])) == @as(u32, @bitCast(ev[j])), "want {d} row {d} candidate {d}: value differs", .{ want, ri, j });
            }
            for ([_]usize{ 1, 20, 56 }) |top_k| {
                if (top_k + sampling.margin > want) continue; // production sends max(top_k + margin) a round
                const sm: sampling.Sampling = .{ .seed = 0x5eed + top_k, .temperature = 0.6, .top_k = top_k, .top_p = 0.95 };
                const pos: u64 = 1000 + 37 * ri;
                const ct = sampling.chooseCandidates(values[0..n], ids[0..n], pos, sm);
                const ft = try sampling.sampleRow(full_row, pos, sm);
                try r.expect(ct == ft, "want {d} row {d} top_k {d}: candidates draw {d}, sampleRow {d}", .{ want, ri, top_k, ct, ft });
            }
            rows_checked += 1;
        }
    }
    // the kernel's wide case: a full half with a tie at the last wanted slot (all values equal)
    r.note("{d} rows ({d} checked, {d} NaN-flag fallbacks; wants 9/28/64, {d}-column halves; random, ties inside and across the boundary, equal at the cut, -0/+0, NaN inside/outside the first want, rank 1 all NaN, all equal): merged candidates equal topCandidates and chooseCandidates draws as sampleRow", .{ cases, rows_checked, flagged_rows, @as(usize, half) });
}

// ---- the drafter's head and Markov step on a list of tokens

/// aux_short.hip against the host: the copy and the input rows byte for byte, the logits within fp32's sums, the race's
/// picks outside the draw's error.
fn shortVocab(r: *Receipt, e: *const Env) !void {
    const tri_markov = dsv41.tri_markov;
    const tri_aux = dsv41.tri_aux;
    const ax = try hip_load.aux(e.kit, tri_aux.Which.triton);
    const k = dsv41.short_vocab.Kernels.of(&ax) orelse return r.expect(false, "the kit has no aux.short_* kernels", .{});
    const t: dsv41.tri.Tri = .{ .stream = e.s };
    const d = tri_aux.short_d;
    const group = tri_aux.short_group;
    const groups = d / group;
    const row_bytes = tri_aux.short_row;
    const half = 1024; // a rank's vocabulary
    const rows = 15; // a launch of 10 rows and one of 5
    const ts = 6;
    const base = 512;
    const extra = 45; // the list ends inside a tile and a workgroup
    const cap = 1024;
    const n_part = cap / tri_aux.short_block;
    const gpa = e.gpa;
    // this rank's rows are every other token of the whole vocabulary, from the last
    var ids: [half]i32 = undefined;
    for (&ids, 0..) |*v, i| v.* = @intCast(2 * half - 1 - 2 * i);
    const unif = struct {
        fn unif(i: usize) f32 {
            return @as(f32, @floatFromInt(@as(i64, @intCast(mix(i) % 2_000_001)) - 1_000_000)) / 1_000_000.0;
        }
    }.unif;
    const w = try gpa.alloc(f32, d * 2 * half); // [d, 2 half]: the head's columns
    defer gpa.free(w);
    for (w, 0..) |*v, i| v.* = 0.02 * unif(i);
    for (0..group) |c| w[(3 * group + c) * 2 * half + @as(usize, @intCast(ids[7]))] = 0; // a group of zeros
    const x = try gpa.alloc(u16, rows * d);
    defer gpa.free(x);
    for (x, 0..) |*v, i| v.* = @truncate(@as(u32, @bitCast(2 * unif(i + 1 << 24))) >> 16);
    @memset(x[4 * d + 5 * group ..][0..group], 0);
    var dids = try upload(e, ids[0..]);
    defer dids.free();
    var dw = try gpu.DeviceBuffer.alloc(e.d, half * row_bytes);
    defer dw.free();
    const g = try gpa.alloc(f32, group * 2 * half);
    defer gpa.free(g);
    for (0..groups) |gr| {
        // [4 pieces, 2 ranks, 16 rows, half]
        for (0..group) |c| for (0..2) |rk| {
            const to = (c / 16 * 32 + rk * 16 + c % 16) * half;
            @memcpy(g[to..][0..half], w[(gr * group + c) * 2 * half + rk * half ..][0..half]);
        };
        var dg = try upload(e, g);
        defer dg.free();
        try dsv41.short_vocab.copyRows(t, k.copy, .{ .g = dg.ptr, .ids = dids.ptr, .w = dw.ptr, .group = @intCast(gr), .rows = half, .half = half });
        try e.s.synchronize();
    }
    const copy = try gpa.alloc(u8, half * row_bytes);
    defer gpa.free(copy);
    try download(e, dw, 0, copy);
    const scale = struct {
        fn of(c: []const u8, row: usize, gr: usize) f32 {
            return @as(f16, @bitCast(std.mem.readInt(u16, c[row * row_bytes + d + 2 * gr ..][0..2], .little)));
        }
    }.of;
    const near = struct { // rounded to nearest, ties to even, as the kernels'
        fn near(v: f32) i8 {
            const f = @floor(v);
            const up = v - f > 0.5 or (v - f == 0.5 and @mod(f, 2) != 0);
            return @intFromFloat(std.math.clamp(if (up) f + 1 else f, -127, 127));
        }
    }.near;
    for (0..half) |i| for (0..groups) |gr| {
        var top: f32 = 0;
        for (0..group) |c| top = @max(top, @abs(w[(gr * group + c) * 2 * half + @as(usize, @intCast(ids[i]))]));
        const s: f32 = @as(f16, @floatCast(top / 127.0));
        const inv: f32 = if (s > 0) 1.0 / s else 0;
        var same = scale(copy, i, gr) == s;
        for (0..group) |c| same = same and @as(i8, @bitCast(copy[i * row_bytes + gr * group + c])) == near(w[(gr * group + c) * 2 * half + @as(usize, @intCast(ids[i]))] * inv);
        try r.expect(same, "copy: row {d} group {d} is not the host's", .{ i, gr });
    };
    var dx = try upload(e, x);
    defer dx.free();
    var dq = try gpu.DeviceBuffer.alloc(e.d, rows * d);
    defer dq.free();
    var dqs = try gpu.DeviceBuffer.alloc(e.d, rows * groups * 4);
    defer dqs.free();
    const list = try gpa.create(tri_aux.ShortList);
    defer gpa.destroy(list);
    list.* = .{ .base = base, .extra = extra };
    for (list.rows[0..extra], 0..) |*v, i| v.* = @intCast(half - 1 - 3 * i);
    var dlist = try upload(e, @as([]const tri_aux.ShortList, list[0..1]));
    defer dlist.free();
    const lg = try gpa.alloc(f32, rows * cap);
    defer gpa.free(lg);
    @memset(lg, -7.5);
    var dlg = try upload(e, lg);
    defer dlg.free();
    try t.runHipBlock("aux.short_x", k.x, .{ rows, 1, 1 }, tri_aux.short_x_block, tri_aux.ShortXArgs{ .x = dx.ptr, .q = dq.ptr, .qs = dqs.ptr, .n_rows = rows });
    const heads: tri_aux.ShortHeadArgs = .{ .list = dlist.ptr, .w = dw.ptr, .x = dq.ptr, .xs = dqs.ptr, .out = dlg.ptr, .o_row = cap };
    try t.runHipBlock("aux.short_head10", k.head10, .{ cap / tri_aux.short_head_tokens, 1, 1 }, tri_aux.short_block, heads);
    var five = heads;
    five.x += 10 * d;
    five.xs += 10 * groups * 4;
    five.out += 10 * cap * 4;
    try t.runHipBlock("aux.short_head5", k.head5, .{ cap / tri_aux.short_head_tokens, 1, 1 }, tri_aux.short_block, five);
    const q = try gpa.alloc(i8, rows * d);
    defer gpa.free(q);
    const qs = try gpa.alloc(f32, rows * groups);
    defer gpa.free(qs);
    try download(e, dq, 0, q);
    try download(e, dqs, 0, qs);
    try download(e, dlg, 0, lg);
    for (0..rows) |i| for (0..groups) |gr| {
        var top: f32 = 0;
        for (x[i * d + gr * group ..][0..group]) |v| top = @max(top, @abs(@as(f32, @bitCast(@as(u32, v) << 16))));
        const s = top / 127.0;
        const inv: f32 = if (s > 0) 1.0 / s else 0;
        var same = qs[i * groups + gr] == s;
        for (0..group) |c| same = same and q[i * d + gr * group + c] == near(@as(f32, @bitCast(@as(u32, x[i * d + gr * group + c]) << 16)) * inv);
        try r.expect(same, "input rows: row {d} group {d} is not the host's", .{ i, gr });
    };
    const n = base + extra;
    for (0..rows) |i| for (0..cap) |at| {
        const got = lg[i * cap + at];
        if (at >= n) {
            // (a workgroup past the list leaves its entries; the list's last one stops at its end)
            try r.expect(got == -7.5, "logits: row {d} entry {d} past the list written: {d}", .{ i, at, got });
            continue;
        }
        const row: usize = if (at < base) at else @intCast(list.rows[at - base]);
        var want: f64 = 0;
        var size: f64 = 0;
        for (0..groups) |gr| {
            var dot: i32 = 0;
            for (0..group) |c| dot += @as(i32, @as(i8, @bitCast(copy[row * row_bytes + gr * group + c]))) * q[i * d + gr * group + c];
            const part = @as(f64, @floatFromInt(dot)) * scale(copy, row, gr) * qs[i * groups + gr];
            want += part;
            size += @abs(part);
        }
        try r.expect(@abs(got - want) <= 1e-5 * size + 1e-9, "logits: row {d} entry {d}: {d}, host {d}", .{ i, at, got, want });
    };
    // the race: three streams' steps, greedy, sampled and sampled at another temperature
    const mh = try gpa.alloc(f16, 2 * half * tri_aux.short_rank);
    defer gpa.free(mh);
    for (mh, 0..) |*v, i| v.* = @floatCast(0.1 * unif(i + 1 << 25));
    const me = try gpa.alloc(u16, 2 * half * tri_aux.short_rank);
    defer gpa.free(me);
    for (me, 0..) |*v, i| v.* = @truncate(@as(u32, @bitCast(unif(i + 1 << 26))) >> 16);
    const streams = rows / 5;
    const keys = [streams]tri_aux.MarkovKey{ .{}, .{ .seed = 0x1122334455667788, .position = 4097, .inv_t = 1.0 }, .{ .seed = 7, .position = 1_048_000, .inv_t = 1.0 / 0.7 } };
    var tok: [streams * ts]i64 = undefined;
    for (&tok, 0..) |*v, i| v.* = @intCast(mix(i + 3) % (2 * half));
    var dmh = try upload(e, mh);
    defer dmh.free();
    var dme = try upload(e, me);
    defer dme.free();
    var dtok = try upload(e, tok[0..]);
    defer dtok.free();
    var dkeys = try upload(e, keys[0..]);
    defer dkeys.free();
    var dtiles = try gpu.DeviceBuffer.alloc(e.d, 3 * streams * n_part * 4);
    defer dtiles.free();
    var dsend = try gpu.DeviceBuffer.alloc(e.d, streams * 4 * 4);
    defer dsend.free();
    const tiles = streams * n_part * 4;
    for (0..5) |i| {
        try t.runHipBlock("aux.short_race_part", k.part, .{ n_part, streams, 1 }, tri_aux.short_block, tri_aux.ShortRaceArgs{
            .lg = dlg.ptr + 4 * i * cap, .tok = dtok.ptr + 8 * i, .keys = dkeys.ptr, .head = dmh.ptr, .emb = dme.ptr, .list = dlist.ptr, .ids = dids.ptr,
            .pv = dtiles.ptr, .pi = dtiles.ptr + tiles, .pr = dtiles.ptr + 2 * tiles, .l_row = 5 * cap, .t_stride = ts, .n_rows = streams, .n_part = n_part, .step = @intCast(i),
        });
        var a = std.mem.zeroes(tri_aux.MarkovRaceTop2Args);
        a.p.a.send = dsend.ptr;
        a.p.a.n_rows = streams;
        a.p.pv = dtiles.ptr;
        a.p.pi = dtiles.ptr + tiles;
        a.p.n_part = n_part;
        a.pr = dtiles.ptr + 2 * tiles;
        try t.runHipBlock("aux.markov_race_finish_top2", k.finish, .{ streams, 1, 1 }, tri_aux.markov_race_finish_block, a);
        var got: [streams * 4]f32 = undefined;
        try download(e, dsend, 0, got[0..]);
        for (keys, 0..) |key, s| {
            var best: tri_markov.Top2 = .{};
            const prev: usize = @intCast(tok[s * ts + i]);
            for (0..n) |at| {
                const row: usize = if (at < base) at else @intCast(list.rows[at - base]);
                const id: u32 = @intCast(ids[row]);
                var bias: f32 = 0;
                for (0..tri_aux.short_rank) |c| bias = @mulAdd(f32, mh[id * tri_aux.short_rank + c], @as(f32, @bitCast(@as(u32, me[prev * tri_aux.short_rank + c]) << 16)), bias);
                const score = lg[(s * 5 + i) * cap + at] + bias;
                best.join(.{ .v = if (key.inv_t > 0) score * key.inv_t + tri_markov.raceGumbel(sampling.keyBits(key.seed, key.position + i, id)) else score, .i = id });
            }
            const err: f32 = if (key.inv_t > 0) 1e-4 * @max(1.0, @abs(best.v)) else 0;
            try r.expect(@abs(got[s * 4] - best.v) <= err and @abs(got[s * 4 + 2] - best.r) <= err, "race: stream {d} step {d}: best {d}, runner-up {d}; host {d}, {d}", .{ s, i, got[s * 4], got[s * 4 + 2], best.v, best.r });
            try r.expect(got[s * 4 + 1] == @as(f32, @floatFromInt(best.i)) or best.v - best.r <= err, "race: stream {d} step {d}: token {d}, host {d}", .{ s, i, got[s * 4 + 1], best.i });
        }
    }
}

// ---- the drafter's sampled Markov step

/// aux.markov_race against tri_markov.raceRow: greedy rows exactly, sampled rows outside the fp32 draw's error.
fn markovRace(r: *Receipt, e: *const Env) !void {
    const tri_markov = dsv41.tri_markov;
    const tri_aux = dsv41.tri_aux;
    const ax = try hip_load.aux(e.kit, tri_aux.Which.triton);
    const f = ax.markov_race orelse return r.expect(false, "the kit has no aux.markov_race", .{});
    const parts: tri_markov.RaceParts = .{
        .part = ax.markov_race_part orelse return r.expect(false, "the kit has no aux.markov_race_part", .{}),
        .finish = ax.markov_race_finish orelse return r.expect(false, "the kit has no aux.markov_race_finish", .{}),
    };
    // TF_DS_DRAFT_MARGIN's: the same races with the runner-up in send[2], then the ranks' margins
    var top: tri_markov.RaceMargin = .{
        .race = ax.markov_race_top2 orelse return r.expect(false, "the kit has no aux.markov_race_top2", .{}),
        .part = ax.markov_race_part_top2 orelse return r.expect(false, "the kit has no aux.markov_race_part_top2", .{}),
        .finish = ax.markov_race_finish_top2 orelse return r.expect(false, "the kit has no aux.markov_race_finish_top2", .{}),
        .margin = ax.markov_margin orelse return r.expect(false, "the kit has no aux.markov_margin", .{}),
        .pr = 0,
        .out = 0,
    };
    const t: dsv41.tri.Tri = .{ .stream = e.s };
    const nc = 64640; // a TP2 rank's vocabulary columns
    const rows = 6;
    const block = 5;
    const ts = block + 1;
    const cached = 4;
    const lg = try e.gpa.alloc(f32, rows * block * nc);
    defer e.gpa.free(lg);
    const cache = try e.gpa.alloc(f16, cached * nc);
    defer e.gpa.free(cache);
    const stage = try e.gpa.alloc(f16, rows * nc);
    defer e.gpa.free(stage);
    const slot = try e.gpa.alloc(i32, 2 * nc);
    defer e.gpa.free(slot);
    // logits spread over 24 with a few near the top (a sampled row's draw is among them), bias rows within 2
    for (lg, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i64, @intCast(mix(i) % 3_000_001)) - 1_500_000)) / 125_000.0;
    for (0..rows * block) |q| for (0..12) |j| {
        lg[q * nc + mix(q * 131 + j) % nc] = 13.0 + @as(f32, @floatFromInt(mix(q * 977 + j) % 2001)) / 1000.0;
    };
    // _score's NaN order for a greedy and a sampled row at steps 1 and 3 (row r's step i is logits row r * block + i)
    for ([_]usize{ 2 * block + 1, 3 * block + 3 }) |q| for ([_]usize{ 40_000, 123, 64_000 }) |c| {
        lg[q * nc + c] = std.math.nan(f32);
    };
    // step 4: a sampled (cached) and a greedy (staged) row all -inf, a sampled row all NaN
    for ([_]usize{ 4, 5 }) |row| @memset(lg[(row * block + 4) * nc ..][0..nc], -std.math.inf(f32));
    @memset(lg[(0 * block + 4) * nc ..][0..nc], std.math.nan(f32));
    for (cache, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i64, @intCast(mix(i + 7) % 4001)) - 2000)) / 1000.0);
    for (stage, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i64, @intCast(mix(i + 11) % 4001)) - 2000)) / 1000.0);
    // the greedy row 5's best at step i, tied across tiles, threads and waves from column i * 1000 + 23 on
    for (0..4) |i| for ([_]usize{ 1023, 1024, 2047, 5000, 5001, nc - 1 }) |c| {
        stage[5 * nc + c] = 0;
        if (c >= i * 1000 + 23) lg[(5 * block + i) * nc + c] = 20.0;
    };
    @memset(slot, -1);
    // each row's previous token at every step: rows 1 and 4 read cached bias rows, the others their staging rows
    var tok: [rows * ts]i64 = undefined;
    for (&tok, 0..) |*v, i| v.* = @intCast(mix(i + 3) % (2 * nc));
    for ([_]usize{ 1, 4 }, 0..) |row, j| for (0..ts) |i| {
        slot[@intCast(tok[row * ts + i])] = @intCast((j + i) % cached);
    };
    for ([_]usize{ 0, 2, 3, 5 }) |row| for (0..ts) |i| {
        if (slot[@intCast(tok[row * ts + i])] >= 0) tok[row * ts + i] = @intCast((@as(usize, @intCast(tok[row * ts + i])) + 1) % (2 * nc));
    };
    const keys = [rows]tri_aux.MarkovKey{
        .{ .seed = 0x1122334455667788, .position = 4097, .inv_t = 1.0 },
        .{ .seed = 7, .position = 1_048_000, .inv_t = 1.0 / 0.7 },
        .{}, // a greedy stream beside sampled ones
        .{ .seed = 0x7fff_ffff_ffff_ffff, .position = 0, .inv_t = 4.0 },
        .{ .seed = 99, .position = 333_333, .inv_t = 0.5 },
        .{ .seed = 12345, .position = 77, .inv_t = 0 },
    };
    var dlg = try upload(e, lg);
    defer dlg.free();
    var dcache = try upload(e, cache);
    defer dcache.free();
    var dstage = try upload(e, stage);
    defer dstage.free();
    var dslot = try upload(e, slot);
    defer dslot.free();
    var dtok = try upload(e, tok[0..]);
    defer dtok.free();
    var dkeys = try upload(e, keys[0..]);
    defer dkeys.free();
    var dsend = try gpu.DeviceBuffer.alloc(e.d, rows * 4 * 4);
    defer dsend.free();
    const n_part = (nc + 1023) / 1024;
    var dpv = try gpu.DeviceBuffer.alloc(e.d, rows * n_part * 4);
    defer dpv.free();
    var dpi = try gpu.DeviceBuffer.alloc(e.d, rows * n_part * 4);
    defer dpi.free();
    var dpr = try gpu.DeviceBuffer.alloc(e.d, rows * n_part * 4);
    defer dpr.free();
    top.pr = dpr.ptr;
    var cases: usize = 0;
    var near: usize = 0;
    var nans: usize = 0;
    for ([_]u32{ 0, nc }) |id0| for (0..block) |i| {
        const sentinel: [rows * 4]f32 = @splat(-7.5);
        try dsend.upload(0, std.mem.sliceAsBytes(sentinel[0..]));
        const a: tri_aux.MarkovRaceArgs = .{
            .lg = dlg.ptr + 4 * i * nc, .tok = dtok.ptr + 8 * i, .slot = dslot.ptr, .cache = dcache.ptr, .stage = dstage.ptr, .keys = dkeys.ptr, .send = dsend.ptr,
            .l_row = block * nc, .t_stride = ts, .c_row = nc, .s_row = nc, .n_rows = rows, .n_cols = nc, .id0 = @intCast(id0), .step = @intCast(i),
        };
        try tri_markov.race(t, f, a);
        var got: [rows * 4]f32 = undefined;
        try download(e, dsend, 0, got[0..]);
        for (0..rows) |row| {
            const sl = slot[@intCast(tok[row * ts + i])];
            const bias = if (sl >= 0) cache[@as(usize, @intCast(sl)) * nc ..][0..nc] else stage[row * nc ..][0..nc];
            const row_lg = lg[(row * block + i) * nc ..][0..nc];
            const key = keys[row];
            const want = tri_markov.raceRow(row_lg, bias, key, key.position + i, id0);
            // a sampled row whose two best are within the device logs' error may go either way
            var second = -std.math.inf(f32);
            for (row_lg, bias, 0..) |l, b, c| {
                const id = id0 + @as(u32, @intCast(c));
                if (id == want[1]) continue;
                const score = l + @as(f32, b);
                const v = if (key.inv_t > 0) score * key.inv_t + tri_markov.raceGumbel(sampling.keyBits(key.seed, key.position + i, id)) else score;
                if (v > second) second = v;
            }
            cases += 1;
            const gv = got[row * 4];
            if (std.math.isNan(want[0])) {
                // a row with NaNs: the first of them, in either kind of row
                nans += 1;
                try r.expect(std.math.isNan(gv) and got[row * 4 + 1] == @as(f32, @floatFromInt(want[1])), "id0 {d} step {d} row {d}: ({d}, {d}), host NaN at {d}", .{ id0, i, row, gv, got[row * 4 + 1], want[1] });
                continue;
            }
            try r.expect(got[row * 4 + 1] >= 0 and got[row * 4 + 1] < 2 * nc, "id0 {d} step {d} row {d}: token {d} is no token", .{ id0, i, row, got[row * 4 + 1] });
            const gi: u32 = @intFromFloat(got[row * 4 + 1]);
            try r.expect(got[row * 4 + 2] == 0 and got[row * 4 + 3] == 0, "id0 {d} step {d} row {d}: send[2..] not 0", .{ id0, i, row });
            if (key.inv_t > 0) {
                try r.expect(gv == want[0] or @abs(gv - want[0]) <= 1e-4 * @max(1.0, @abs(want[0])), "id0 {d} step {d} row {d}: value {d}, host {d}", .{ id0, i, row, gv, want[0] });
                if (want[0] - second < 1e-4) {
                    near += 1;
                    continue;
                }
                try r.expect(gi == want[1], "id0 {d} step {d} row {d}: token {d}, host {d} (value {d} against {d}, runner-up {d})", .{ id0, i, row, gi, want[1], gv, want[0], second });
            } else {
                try r.expect(gi == want[1] and gv == want[0], "id0 {d} step {d} row {d} (greedy): ({d}, {d}), host ({d}, {d})", .{ id0, i, row, gv, gi, want[0], want[1] });
            }
        }
    };
    // the race over a row's tiles writes the same bytes, also at a width that ends inside a tile
    var same: usize = 0;
    for ([_]usize{ nc, 1153 }) |cols| for ([_]usize{ 1, 4, rows }) |n| for ([_]u32{ 0, nc }) |id0| for (0..block) |i| {
        const a: tri_aux.MarkovRaceArgs = .{
            .lg = dlg.ptr + 4 * i * nc, .tok = dtok.ptr + 8 * i, .slot = dslot.ptr, .cache = dcache.ptr, .stage = dstage.ptr, .keys = dkeys.ptr, .send = dsend.ptr,
            .l_row = block * nc, .t_stride = ts, .c_row = nc, .s_row = nc, .n_rows = @intCast(n), .n_cols = @intCast(cols), .id0 = @intCast(id0), .step = @intCast(i),
        };
        var got: [2][rows * 4]u32 = undefined;
        for (&got, 0..) |*g, k| {
            const sentinel: [rows * 4]f32 = @splat(-7.5);
            try dsend.upload(0, std.mem.sliceAsBytes(sentinel[0..]));
            if (k == 0) try tri_markov.race(t, f, a) else try tri_markov.raceParts(t, parts, .{ .a = a, .pv = dpv.ptr, .pi = dpi.ptr, .n_part = @intCast((cols + 1023) / 1024) });
            try download(e, dsend, 0, g[0..]);
        }
        for (0..rows) |row| {
            const w = got[0][row * 4 ..][0..4];
            const g = got[1][row * 4 ..][0..4];
            try r.expect(std.mem.eql(u32, w, g), "tiles, {d} columns, {d} rows, id0 {d} step {d} row {d}: {any}, one workgroup {any}", .{ cols, n, id0, i, row, g.*, w.* });
            same += 1;
        }
    };
    // the _top2 races, one workgroup a row and over its tiles: the winner's bytes are the race's, the runner-up the host's
    var seconds: usize = 0;
    for ([_]usize{ nc, 1153 }) |cols| for ([_]usize{ 1, rows }) |n| for ([_]u32{ 0, nc }) |id0| for (0..block) |i| {
        const a: tri_aux.MarkovRaceArgs = .{
            .lg = dlg.ptr + 4 * i * nc, .tok = dtok.ptr + 8 * i, .slot = dslot.ptr, .cache = dcache.ptr, .stage = dstage.ptr, .keys = dkeys.ptr, .send = dsend.ptr,
            .l_row = block * nc, .t_stride = ts, .c_row = nc, .s_row = nc, .n_rows = @intCast(n), .n_cols = @intCast(cols), .id0 = @intCast(id0), .step = @intCast(i),
        };
        var got: [3][rows * 4]f32 = undefined;
        for (&got, 0..) |*g, k| {
            const sentinel: [rows * 4]f32 = @splat(-7.5);
            try dsend.upload(0, std.mem.sliceAsBytes(sentinel[0..]));
            switch (k) {
                0 => try tri_markov.race(t, f, a),
                1 => try tri_markov.race(t, top.race, a),
                else => try tri_markov.racePartsTop2(t, top, .{ .a = a, .pv = dpv.ptr, .pi = dpi.ptr, .n_part = @intCast((cols + 1023) / 1024) }),
            }
            try download(e, dsend, 0, g[0..]);
        }
        try r.expect(std.mem.eql(u8, std.mem.sliceAsBytes(got[1][0..]), std.mem.sliceAsBytes(got[2][0..])), "runner-up, {d} columns, {d} rows, id0 {d} step {d}: the tiles' bytes differ from one workgroup's", .{ cols, n, id0, i });
        for (0..rows) |row| {
            const g = got[1][row * 4 ..][0..4];
            if (row >= n) {
                try r.expect(std.mem.allEqual(f32, g, -7.5), "runner-up, row {d} past {d} rows written", .{ row, n });
                continue;
            }
            const sl = slot[@intCast(tok[row * ts + i])];
            const bias = if (sl >= 0) cache[@as(usize, @intCast(sl)) * nc ..][0..cols] else stage[row * nc ..][0..cols];
            const want = tri_markov.raceRowTop2(lg[(row * block + i) * nc ..][0..cols], bias, keys[row], keys[row].position + i, id0);
            const tol: f32 = if (keys[row].inv_t > 0) 1e-4 * @max(1.0, @abs(want.r)) else 0;
            const near_r = g[2] == want.r or (std.math.isNan(g[2]) and std.math.isNan(want.r)) or
                (std.math.isFinite(want.r) and @abs(g[2] - want.r) <= tol); // (an infinite one exactly)
            try r.expect(std.mem.eql(u8, std.mem.sliceAsBytes(g[0..2]), std.mem.sliceAsBytes(got[0][row * 4 ..][0..2])) and near_r and g[3] == 0, "runner-up, {d} columns, {d} rows, id0 {d} step {d} row {d}: {any}, the race ({d}, {d}), host's runner-up {d}", .{ cols, n, id0, i, row, g.*, got[0][row * 4], got[0][row * 4 + 1], want.r });
            seconds += 1;
        }
    };
    // the margins of two ranks' gathered rows, every fifth fp32 of the output
    {
        const nan = std.math.nan(f32);
        const inf = std.math.inf(f32);
        const g = [2 * rows * 4]f32{
            5, 3, 1, 0, 2, 9, 1, 0, 4, 8, 4, 0, nan, 2, 7, 0, -inf, 0, -inf, 0, 6, 1, 2, 0, // rank 0
            4, nc + 3, 3.5, 0, 5, nc + 9, 3, 0, 4, nc + 8, 1, 0, 9, nc + 2, 8, 0, -inf, nc, -inf, 0, -inf, nc, -inf, 0, // rank 1
        };
        var dg = try upload(e, g[0..]);
        defer dg.free();
        const sentinel: [rows * 5]f32 = @splat(-7.5);
        var dm = try upload(e, sentinel[0..]);
        defer dm.free();
        top.out = dm.ptr;
        try tri_markov.raceMargin(t, top, dg.ptr, 2, rows, 5, 2);
        var got: [rows * 5]f32 = undefined;
        try download(e, dm, 0, got[0..]);
        for (0..rows) |row| {
            var w: tri_markov.Top2 = .{};
            for (0..2) |k| w.join(.{ .v = g[(k * rows + row) * 4], .i = @intFromFloat(g[(k * rows + row) * 4 + 1]), .r = g[(k * rows + row) * 4 + 2] });
            for (0..5) |c| {
                const x = got[row * 5 + c];
                const y: f32 = if (c == 2) w.margin() else -7.5;
                try r.expect(x == y or (std.math.isNan(x) and std.math.isNan(y)), "margin row {d} column {d}: {d}, host {d}", .{ row, c, x, y });
            }
        }
    }
    // its time a launch: 200 steps of four rows queued, then one wait
    const a4: tri_aux.MarkovRaceArgs = .{
        .lg = dlg.ptr, .tok = dtok.ptr, .slot = dslot.ptr, .cache = dcache.ptr, .stage = dstage.ptr, .keys = dkeys.ptr, .send = dsend.ptr,
        .l_row = block * nc, .t_stride = ts, .c_row = nc, .s_row = nc, .n_rows = 4, .n_cols = nc, .id0 = 0, .step = 0,
    };
    for (0..20) |_| try tri_markov.race(t, f, a4);
    try e.s.synchronize();
    const t0 = nowNs();
    for (0..200) |_| try tri_markov.race(t, f, a4);
    try e.s.synchronize();
    const us = @as(f64, @floatFromInt(nowNs() - t0)) / 200.0 / 1000.0;
    const p4: tri_aux.MarkovRacePartsArgs = .{ .a = a4, .pv = dpv.ptr, .pi = dpi.ptr, .n_part = n_part };
    for (0..20) |_| try tri_markov.raceParts(t, parts, p4);
    try e.s.synchronize();
    const t1 = nowNs();
    for (0..200) |_| try tri_markov.raceParts(t, parts, p4);
    try e.s.synchronize();
    const us_parts = @as(f64, @floatFromInt(nowNs() - t1)) / 200.0 / 1000.0;
    // the same with the runner-up: one workgroup a row, then the tiles
    var us_top: [2]f64 = undefined;
    for (&us_top, 0..) |*x, k| {
        for (0..220) |j| {
            if (j == 20) {
                try e.s.synchronize();
                x.* = @floatFromInt(nowNs());
            }
            if (k == 0) try tri_markov.race(t, top.race, a4) else try tri_markov.racePartsTop2(t, top, p4);
        }
        try e.s.synchronize();
        x.* = (@as(f64, @floatFromInt(nowNs())) - x.*) / 200.0 / 1000.0;
    }
    r.note("with the runner-up: {d} rows of the race's own winners and the host's runner-ups; {d:.1} us a four-row launch, {d:.1} us over the tiles", .{ seconds, us_top[0], us_top[1] });
    r.note("{d} rows of {d} columns (both vocabulary halves, steps 0-{d}, cached and staged bias rows, keys at inv_t 1, 1/0.7, 4, 0.5 and two greedy rows): greedy rows equal the host's (value, token); sampled rows' values within 1e-4 and their tokens the host's ({d} within 1e-4 of the runner-up, not compared); {d} rows with NaNs give the first NaN, _score's order; {d:.1} us a four-row launch; over a row's tiles {d} rows of the same bytes, {d:.1} us", .{ cases, nc, block - 1, near, nans, us, same, us_parts });
    try r.expect(nans == 6, "{d} rows with NaNs, 6 placed", .{nans});
}

// ---- the drafter's confidences

/// A bf16 value of row `row`, column `k` of the confidence test, by the row's kind: spread normals, subnormals, terms that
/// cancel, signed zeros, large values that overflow, infinities, NaNs of several payloads.
fn confValue(row: usize, k: usize) u16 {
    const m = mix(@as(u64, row) << 32 | k);
    const sign: u16 = @truncate(m >> 63 << 15);
    const frac: u16 = @truncate(m & 0x7f);
    const near1 = sign | @as(u16, @intCast(127 - 6 + (m >> 8) % 12)) << 7 | frac;
    return switch (row % 8) {
        0, 1 => near1,
        2 => sign | frac, // subnormal or zero
        3 => sign | @as(u16, @intCast(1 + (m >> 8) % 40)) << 7 | frac, // products and sums in the fp32 subnormals
        4 => @as(u16, @intCast(k & 1)) << 15 | 0x4080, // against the paired weights: every other term cancels the last
        5 => sign | if (m >> 20 & 3 == 0) near1 & 0x7fff else 0,
        6 => if (m >> 20 & 1023 == 0) sign | 0x7f80 else if (m >> 30 & 63 == 0) sign | 0x7f00 | frac else near1,
        else => if (m >> 20 & 2047 == 0) sign | 0x7f81 | frac else near1,
    };
}

/// aux.draft_conf against the installed hipBLAS, both through Drafter.confidences (the served launches and strides, its
/// check form: the library into conf_lib, the kernel into conf), at every streams x steps the drafter takes, on the whole
/// head's rows and on trimmed ones, eager and replayed from a graph, over poisoned outputs. Every byte, NaNs' too.
fn draftConf(r: *Receipt, e: *const Env) !void {
    const draft = dsv41.draft;
    const d = dsv41.tri_aux.conf_d;
    const rank = dsv41.tri_aux.conf_rank;
    const vocab = 1024;
    const n = 5; // the drafter's block
    const R = draft.max_rows;
    const ax = try hip_load.aux(e.kit, dsv41.tri_aux.Which.triton);
    const kernel = ax.draft_conf orelse return r.expect(false, "the kit has no aux.draft_conf", .{});
    var ws = try gpu.DeviceBuffer.alloc(e.d, Blas.workspace_bytes);
    defer ws.free();
    var b = try Blas.open(e.s, ws.ptr);
    defer b.close();
    const xc = try e.gpa.alloc(u16, R * d);
    defer e.gpa.free(xc);
    for (xc, 0..) |*v, i| v.* = confValue(i / d, i % d);
    const emb = try e.gpa.alloc(u16, vocab * rank);
    defer e.gpa.free(emb);
    for (emb, 0..) |*v, i| v.* = confValue(if (i / rank % 5 == 0) 2 else 0, i + (1 << 24));
    // the weight as served (fp16 widened), columns 2j and 2j + 1 alike, then with zeros, subnormals and large values
    var wt: [2][d + rank]f32 = undefined;
    for (&wt[0], 0..) |*v, k| v.* = @as(f16, @floatCast((@as(f32, @floatFromInt(mix(k / 2 + (1 << 40)) >> 40)) / 16777216.0 - 0.5) * 0.1));
    for (&wt[1], 0..) |*v, k| {
        const m = mix(k + (1 << 41));
        v.* = switch (m % 8) {
            0 => 0.0,
            1 => -0.0,
            2 => @bitCast(@as(u32, @truncate(m >> 32)) & 0x807fffff),
            3 => wt[0][k] * 0x1p100,
            else => wt[0][k],
        };
    }
    var dxc = try upload(e, xc);
    defer dxc.free();
    var demb = try upload(e, emb);
    defer demb.free();
    var dw = try gpu.DeviceBuffer.alloc(e.d, (d + rank) * 4);
    defer dw.free();
    var dtok = try gpu.DeviceBuffer.alloc(e.d, draft.max_streams * (n + 1) * 8);
    defer dtok.free();
    var bufs: [6]gpu.DeviceBuffer = undefined;
    for (&bufs, [_]usize{ R * rank * 2, R * d * 4, R * rank * 4, R * (d + rank) * 4, (R + 1) * 4, (R + 1) * 4 }) |*x, bytes| x.* = try gpu.DeviceBuffer.alloc(e.d, bytes);
    defer for (&bufs) |*x| x.free();
    var dinv = try gpu.DeviceBuffer.alloc(e.d, 4);
    defer dinv.free();
    var c: dsv41.Config = undefined;
    c.hidden = d;
    c.markov_rank = rank;
    c.vocab = vocab;
    var eng: dsv41.prompt.Engine = undefined;
    eng.d = e.d;
    eng.s = e.s;
    eng.t = .{ .stream = e.s, .aux = &ax };
    eng.blas = &b;
    eng.ops = &e.o;
    eng.c = &c;
    var ch: dsv41.prompt.Chunk = undefined;
    ch.invalid = dinv.ptr;
    var dr: draft.Drafter = undefined;
    dr.ds.markov_embed = demb.ptr;
    dr.embs = bufs[0].ptr;
    dr.xcf = bufs[1].ptr;
    dr.ef = bufs[2].ptr;
    dr.conf_in = bufs[3].ptr;
    dr.confw = dw.ptr;
    dr.conf = bufs[4].ptr;
    dr.conf_kernel = kernel;
    dr.conf_lib = bufs[5].ptr;

    const poison: u32 = 0xA5A5A5A5;
    var got: [2][R + 1]u32 = undefined;
    var tok: [draft.max_streams * (n + 1)]i64 = undefined;
    var shapes: usize = 0;
    var rows: usize = 0;
    var nans: usize = 0;
    for (0..2) |wk| {
        try dw.upload(0, std.mem.sliceAsBytes(wt[wk][0..]));
        for (1..draft.max_streams + 1) |N| for (1..n + 1) |steps| for ([_]usize{ n, steps }, 0..) |block, trimmed| {
            if (trimmed == 1 and steps == n) continue;
            const ts = steps + 1;
            for (tok[0 .. N * ts], 0..) |*v, i| v.* = @intCast(mix(i + 97 * N + 13 * steps) % vocab);
            try dtok.upload(0, std.mem.sliceAsBytes(tok[0 .. N * ts]));
            // eager, then a graph's two replays
            var exec: ?gpu.graph.Exec = null;
            defer if (exec) |*x| x.deinit();
            for (0..3) |k| {
                try bufs[4].fill8(0xA5, null);
                try bufs[5].fill8(0xA5, null);
                if (k == 0) try dr.confidences(&eng, &ch, dxc.ptr, block, dtok.ptr, dr.conf, N, steps) else {
                    if (k == 1) {
                        try gpu.graph.beginCapture(e.s, .thread_local);
                        try dr.confidences(&eng, &ch, dxc.ptr, block, dtok.ptr, dr.conf, N, steps);
                        var g = try gpu.graph.endCapture(e.s);
                        defer g.deinit();
                        exec = try g.instantiate();
                    }
                    try exec.?.launchOn(e.s);
                }
                for (&got, bufs[4..6]) |*g, buf| try download(e, buf, 0, g[0..]);
                for (0..R + 1) |q| {
                    if (q >= N * steps) {
                        try r.expect(got[0][q] == poison and got[1][q] == poison, "{d} streams, {d} steps: row {d} past the pass written", .{ N, steps, q });
                        continue;
                    }
                    if (got[0][q] != got[1][q]) {
                        // which of the two is the chain k = 0, 1, ... from +0
                        var acc: f32 = 0;
                        const row = q / steps * block + q % steps;
                        const t: usize = @intCast(tok[q / steps * ts + q % steps]);
                        for (0..d + rank) |i| {
                            const v = if (i < d) xc[row * d + i] else emb[t * rank + i - d];
                            acc = @mulAdd(f32, wt[wk][i], @bitCast(@as(u32, v) << 16), acc);
                        }
                        try r.expect(false, "weights {d}, {d} streams, {d} steps, block {d}, run {d}, row {d}: {x:0>8}, hipBLAS {x:0>8}, the host's chain {x:0>8}", .{ wk, N, steps, block, k, q, got[0][q], got[1][q], @as(u32, @bitCast(acc)) });
                    }
                    nans += @intFromBool(isNan32(got[0][q]));
                    rows += 1;
                }
                var flag: [1]u32 = undefined;
                try download(e, dinv, 0, flag[0..]);
                try r.expect(flag[0] == 0, "invalid set by tokens in range", .{});
            }
            shapes += 1;
        };
    }
    // a token outside the vocabulary: the flag, and a NaN in its row alone
    try dw.upload(0, std.mem.sliceAsBytes(wt[0][0..]));
    for ([_]i64{ -1, vocab }) |bad| {
        for (tok[0..12], 0..) |*v, i| v.* = @intCast(i);
        tok[4] = bad; // stream 1's step 1 of 2
        try dtok.upload(0, std.mem.sliceAsBytes(tok[0..12]));
        try dr.confidences(&eng, &ch, dxc.ptr, n, dtok.ptr, dr.conf, 4, 2);
        for (&got, bufs[4..6]) |*g, buf| try download(e, buf, 0, g[0..]);
        var flag: [1]u32 = undefined;
        try download(e, dinv, 0, flag[0..]);
        try r.expect(flag[0] == 1 and got[0][3] == 0x7fc00000, "token {d}: flag {d}, confidence {x:0>8}", .{ bad, flag[0], got[0][3] });
        for (0..8) |q| if (q != 3) try r.expect(got[0][q] == got[1][q], "token {d}: row {d} differs", .{ bad, q });
    }
    r.note("{d} shapes (1-{d} streams, 1-{d} steps, whole and trimmed heads, two weights), {d} rows eager and replayed: hipBLAS's bytes ({d} NaNs among them), nothing written past a pass, a bad token flagged; GPU us, median of 21 with the L2 cache swept before each, hipBLAS and its copies / the kernel:", .{ shapes, draft.max_streams, @as(usize, n), rows, nans });

    // its time as a pass meets it: after 64 MiB of other traffic, between two clock kernels
    var sweep = try gpu.DeviceBuffer.alloc(e.d, 64 << 20);
    defer sweep.free();
    const cap = 2;
    var dclock = try gpu.DeviceBuffer.alloc(e.d, (1 + 2 * cap) * 8);
    defer dclock.free();
    dr.conf_lib = null;
    for (tok[0 .. 4 * (n + 1)], 0..) |*v, i| v.* = @intCast(mix(i) % vocab);
    try dtok.upload(0, std.mem.sliceAsBytes(tok[0 .. 4 * (n + 1)]));
    for ([_][2]usize{ .{ 1, 1 }, .{ 1, 3 }, .{ 1, 5 }, .{ 2, 5 }, .{ 3, 5 }, .{ 4, 5 } }) |shape| {
        var us: [2]f64 = undefined;
        for (&us, 0..) |*out, k| {
            dr.conf_kernel = if (k == 0) null else kernel;
            var t: [21]u64 = undefined;
            for (0..t.len + 3) |i| {
                try gpu.fill8Async(e.d, e.s.handle, sweep.ptr, @truncate(i), 64 << 20);
                try e.o.gpuClock(e.s, dclock.ptr, 0, true, cap);
                try dr.confidences(&eng, &ch, dxc.ptr, n, dtok.ptr, dr.conf, shape[0], shape[1]);
                try e.o.gpuClock(e.s, dclock.ptr, 1, false, cap);
                var h: [1 + 2 * cap]u64 = undefined;
                try download(e, dclock, 0, h[0..]);
                if (i >= 3) t[i - 3] = h[3] - h[1]; // (the first ones load code)
            }
            std.mem.sort(u64, &t, {}, std.sort.asc(u64));
            out.* = @as(f64, @floatFromInt(t[t.len / 2])) / 1e3;
        }
        r.note(" {d} rows {d:.1} / {d:.1}{s}", .{ shape[0] * shape[1], us[0], us[1], if (shape[0] == 1 and shape[1] == 5) (if (us[1] > 80) " (over its 80 us limit)" else " (within its 80 us limit)") else "" });
    }
}

// ---- the decode index's tile selection (TF_DS_INDEX_TILE_SELECT)

const pad_key = std.math.minInt(i64);

/// _index_score's key of `score` at column c.
fn indexKey(score: f32, c: usize) i64 {
    const bits: i32 = if (score == 0) 0 else @bitCast(score);
    const ordered: i64 = if (bits < 0) bits ^ 0x7fffffff else bits;
    return ordered << 32 | @as(i64, 0xffffffff - @as(i64, @intCast(c)));
}

/// Row `kind`'s visible keys of n: whole and partial tiles, a tile more or fewer than the 512 picked, almost none, none.
fn tileVis(kind: usize, n: usize) usize {
    return switch (kind) {
        0, 5, 6, 7, 8 => n,
        1 => n - 37,
        2 => 512 * 64 + 5,
        3 => 511 * 64 + 1,
        4 => 100 * 64,
        9 => 1,
        10 => 0,
        11 => 3000,
        12 => n / 2 + 1,
        13 => 511 * 64,
        14 => n - 64,
        else => n / 2 + 33,
    };
}

/// Row `kind`'s score at column c: every key tied, eight values, 600 tiles sharing the best, sorted either way, else random.
fn tileScore(kind: usize, n: usize, c: usize) f32 {
    const h = mix(kind * 0x10001 + c * 16);
    return switch (kind) {
        5, 15 => 1.5,
        6, 4 => @floatFromInt(h % 8),
        7 => if (c % 64 == 9 and c / 64 % (n / 64 / 600) == 0) 9.0 else @as(f32, @floatFromInt(h % 4096)) / 1024.0,
        8 => @as(f32, @floatFromInt(c)) / 65536.0,
        14 => -@as(f32, @floatFromInt(c)) / 65536.0,
        else => @as(f32, @floatFromInt(h % 2_000_003)) / 250_000.0 - 1.0,
    };
}

fn indexTiles(r: *Receipt, e: *const Env) !void {
    const tri_index = dsv41.tri_index;
    const tri_aux = dsv41.tri_aux;
    const k = 512;
    const kinds = 16;
    const Top = struct {
        fn run(ctx: ?*anyopaque, _: dsv41.tri.Tri, keys: u64, ks: usize, rows: usize, n: usize, kk: usize, top: u64) anyerror!void {
            const x: *const Env = @ptrCast(@alignCast(ctx.?));
            try x.o.topkI64(x.s, keys, ks, rows, n, kk, top);
        }
    };
    var set = try gpu.aot.Set.fromKit(e.gpa, e.kit);
    defer set.deinit();
    const fused = try hip_load.aux(e.kit, .{});
    try r.expect(fused.topk_i64_tiles != null, "the kit has no aux.topk_i64_tiles", .{});
    var plain = fused;
    plain.topk_i64_tiles = null; // _gather_tiles, then the top-k of its 32,768 keys
    var small: [5]gpu.DeviceBuffer = undefined; // tpos, ktop, ids, vis, every
    for (&small) |*b| b.* = try gpu.DeviceBuffer.alloc(e.d, kinds * k * 8);
    defer for (&small) |*b| b.free();
    var cand = try gpu.DeviceBuffer.alloc(e.d, kinds * k * 64 * 8);
    defer cand.free();
    const every: [kinds]i64 = @splat(tri_index.every_vis);
    try small[4].upload(0, std.mem.sliceAsBytes(&every));
    var cases: usize = 0;
    var saved: f64 = 0;
    // 2,048 and 4,096 tiles change; 8,192 take the top-k either way (the timing's control)
    for ([_]usize{ 2048, 4096, 8192 }) |nt| {
        const n = nt * 64;
        const keys = try e.gpa.alloc(i64, kinds * n);
        defer e.gpa.free(keys);
        const tmax = try e.gpa.alloc(i64, kinds * nt);
        defer e.gpa.free(tmax);
        const want = try e.gpa.alloc([2][k]i64, kinds); // the host's tiles and ids
        defer e.gpa.free(want);
        var vis: [kinds]i64 = undefined;
        const sorted = try e.gpa.alloc(i64, nt);
        defer e.gpa.free(sorted);
        const picked = try e.gpa.alloc(i64, k * 64);
        defer e.gpa.free(picked);
        for (0..kinds) |q| {
            const v = tileVis(q, n);
            vis[q] = @intCast(v);
            const row = keys[q * n ..][0..n];
            for (0..nt) |b| {
                var m: i64 = pad_key;
                for (b * 64..b * 64 + 64) |c| {
                    // a dead tile's keys are not written (DEAD_PAD): large stale ones here
                    row[c] = if (b * 64 >= v) std.math.maxInt(i64) - @as(i64, @intCast(c)) else indexKey(if (c < v) tileScore(q, n, c) else -std.math.inf(f32), c);
                    if (b * 64 < v) m = @max(m, row[c]);
                }
                tmax[q * nt + b] = m;
            }
            @memcpy(sorted, tmax[q * nt ..][0..nt]);
            std.mem.sort(i64, sorted, {}, std.sort.desc(i64));
            for (&want[q][0], sorted[0..k]) |*w, key| w.* = 0xffffffff - (key & 0xffffffff);
            std.mem.sort(i64, &want[q][0], {}, std.sort.asc(i64));
            for (want[q][0], 0..) |pos, j| for (0..64) |c| {
                const at = @as(usize, @intCast(pos)) / 64 * 64 + c;
                picked[j * 64 + c] = if (at < n) row[at] else pad_key;
            };
            std.mem.sort(i64, picked, {}, std.sort.desc(i64));
            for (&want[q][1], picked[0..k]) |*w, key| w.* = 0xffffffff - (key & 0xffffffff);
            std.mem.sort(i64, &want[q][1], {}, std.sort.asc(i64));
            for (&want[q][1]) |*w| if (w.* >= vis[q]) {
                w.* = -1;
            };
        }
        var dk = try upload(e, keys);
        defer dk.free();
        var dt = try upload(e, tmax);
        defer dt.free();
        for ([_]*const tri_aux.Aux{ &fused, &plain }) |ax| for (1..kinds + 1) |rows| for ([_]usize{ 0, kinds - rows }) |first| {
            // every count of a rank's rows, from the first kind on and up to the last
            try small[3].upload(0, std.mem.sliceAsBytes(vis[first..][0..rows]));
            for ([_]bool{ false, true }) |tiles| {
                for (small[0..3]) |b| try b.fill8(0x55, null);
                const t: dsv41.tri.Tri = .{ .set = &set, .stream = e.s, .aux = ax };
                const top: tri_index.TopK = .{ .top = small[1].ptr, .ctx = @ptrCast(@constCast(e)), .run = Top.run, .tiles = tiles };
                try tri_index.topkSelectPruned(t, dk.ptr + first * n * 8, n, dt.ptr + first * nt * 8, k, small[3].ptr, small[2].ptr, .{ .tpos = small[0].ptr, .cand = cand.ptr, .every = small[4].ptr }, top, rows, n);
                for ([_]usize{ 0, 2 }, 0..) |b, what| {
                    var got: [kinds][k]i64 = undefined;
                    try download(e, small[b], 0, got[0..rows]);
                    for (got[0..rows], 0..) |*g, q| if (std.mem.indexOfDiff(i64, &want[first + q][what], g)) |j| {
                        try r.expect(false, "{d} tiles, {d} rows, kind {d}, {s}, consumer {s}: {s} {d} is {d}, host {d}", .{ nt, rows, first + q, if (tiles) "top-k" else "_topk_sel", if (ax == &fused) "aux" else "Triton", if (what == 0) "tile" else "id", j, g[j], want[first + q][what][j] });
                    };
                }
                cases += rows;
            }
        };
        // a decode round's own form: the selection captured 32 times, replayed; both forms in ABBA order, medians of 6
        for ([_]usize{ 1, 3, 6, 8 }) |rows| {
            try small[3].upload(0, std.mem.sliceAsBytes(vis[0..rows]));
            var ex: [2]gpu.graph.Exec = undefined;
            for (&ex, [_]bool{ false, true }) |*x, tiles| {
                const t: dsv41.tri.Tri = .{ .set = &set, .stream = e.s, .aux = &fused };
                const top: tri_index.TopK = .{ .top = small[1].ptr, .ctx = @ptrCast(@constCast(e)), .run = Top.run, .tiles = tiles };
                try gpu.graph.beginCapture(e.s, .thread_local);
                for (0..32) |_| try tri_index.topkSelectPruned(t, dk.ptr, n, dt.ptr, k, small[3].ptr, small[2].ptr, .{ .tpos = small[0].ptr, .cand = cand.ptr, .every = small[4].ptr }, top, rows, n);
                var g = try gpu.graph.endCapture(e.s);
                defer g.deinit();
                x.* = try g.instantiate();
            }
            defer for (&ex) |*x| x.deinit();
            var us: [2][6]f64 = undefined;
            for (0..7) |pass| for (0..2) |j| {
                const i = if (pass % 2 == 0) j else 1 - j;
                try e.s.synchronize();
                const t0 = nowNs();
                for (0..2) |_| try ex[i].launchOn(e.s);
                try e.s.synchronize();
                if (pass > 0) us[i][pass - 1] = @as(f64, @floatFromInt(nowNs() - t0)) / 64.0 / 1000.0; // (the first warms up)
            };
            var med: [2]f64 = undefined;
            for (&us, &med) |*u, *m| {
                std.mem.sort(f64, u, {}, std.sort.asc(f64));
                m.* = (u[2] + u[3]) / 2;
            }
            // (a line of its own: the detail buffer is short)
            std.debug.print("index_tiles time: tiles {d} rows {d} _topk_sel_us {d:.1} topk_us {d:.1} saved_us {d:.1}\n", .{ nt, rows, med[0], med[1], med[0] - med[1] });
            if (nt == 4096 and rows == 3) saved = med[0] - med[1]; // (a rank's rows of a five- or six-row round)
        }
    }
    r.note("{d} rows of tiles and ids equal the host's from both forms (ties, padding, partial tiles, 1 to 16 rows, both consumers); {d:.1} us saved at 4,096 tiles, 3 rows", .{ cases, saved });
    // for the window's gate, reached only with every byte right; the time decides the switch, not this check
    std.debug.print("GATE i bytes=ok saved4096={d:.1}\n", .{saved});
}

// ---- the decode index's selection split between the ranks by keys

const split_k = 512;
const split_rows = 16; // a round's rows at most
const split_max = 20; // the timed sets' rows
const split_poison: i64 = 0x5555555555555555;

/// Row q's visible keys of n: long and short streams side by side, cuts on, before and past a tile's and the halves' edges.
fn splitVis(q: usize, n: usize) usize {
    return switch (q) {
        0 => n,
        1 => 700, // under 512 a half
        2 => n - 37,
        3 => 1,
        4 => n / 2 + 1,
        5 => 0,
        6 => 63, // cut past the last visible key: rank 1 has none
        7 => 65,
        8 => 511,
        9 => 1024,
        10 => 1025,
        11 => n / 2,
        12 => 2 * 512 * 64 + 5,
        13 => 3000,
        14 => n - 64,
        else => n / 2 + 33,
    };
}

/// tileScore's kinds, 16 to 18 with NaNs: any bits at all; NaNs of both signs among scores; negative NaNs among -inf.
fn splitScore(kind: usize, n: usize, c: usize) f32 {
    const h: u32 = @truncate(mix(kind * 0x10001 + c * 16));
    return switch (kind) {
        16 => @bitCast(h),
        17 => if (h % 3 == 0) @bitCast(@as(u32, if (h & 8 != 0) 0xffc00001 else 0x7fc00001)) else tileScore(2, n, c),
        18 => if (h % 700 != 0) @bitCast(@as(u32, 0xffc00000)) else -std.math.inf(f32),
        else => tileScore(kind, n, c),
    };
}

fn keyColumn(key: i64) i64 {
    return 0xffffffff - (key & 0xffffffff);
}

fn byColumn(_: void, a: i64, b: i64) bool {
    return keyColumn(a) < keyColumn(b);
}

/// The 512 largest of `keys` by ascending column, padding last: a min-heap of the best so far.
fn largest(keys: []const i64, out: *[split_k]i64) void {
    @memset(out, pad_key);
    for (keys) |key| {
        if (key <= out[0]) continue;
        var i: usize = 0;
        while (true) {
            var c = 2 * i + 1;
            if (c >= split_k) break;
            if (c + 1 < split_k and out[c + 1] < out[c]) c += 1;
            if (out[c] >= key) break;
            out[i] = out[c];
            i = c;
        }
        out[i] = key;
    }
    std.mem.sort(i64, out, {}, byColumn);
}

/// Rows of n keys as index_keys leaves them for columns [first, first + n) of a wider row: dead tiles unwritten (stale keys
/// here, larger than any other), their maxima padding. best: each row's 512 best keys.
const SplitSide = struct {
    keys: []i64,
    tmax: []i64,
    best: [][split_k]i64,
    dk: gpu.DeviceBuffer,
    dt: gpu.DeviceBuffer,

    /// score: splitScore's kind of each row, at its column of the whole row (`whole` keys)
    fn init(e: *const Env, n: usize, whole: usize, first: []const usize, vis: []const usize, score: []const usize) !SplitSide {
        const nt = n / 64;
        const keys = try e.gpa.alloc(i64, vis.len * n);
        const tmax = try e.gpa.alloc(i64, vis.len * nt);
        const best = try e.gpa.alloc([split_k]i64, vis.len);
        for (vis, 0..) |v, q| {
            const live = std.mem.alignForward(usize, v, 64);
            for (0..nt) |b| {
                var top: i64 = pad_key;
                for (b * 64..b * 64 + 64) |c| {
                    const at = &keys[q * n + c];
                    if (c >= live) {
                        at.* = std.math.maxInt(i64) - @as(i64, @intCast(c));
                        continue;
                    }
                    at.* = indexKey(if (c < v) splitScore(score[q], whole, first[q] + c) else -std.math.inf(f32), c);
                    top = @max(top, at.*);
                }
                tmax[q * nt + b] = top;
            }
            largest(keys[q * n ..][0..live], &best[q]);
        }
        return .{ .keys = keys, .tmax = tmax, .best = best, .dk = try upload(e, keys), .dt = try upload(e, tmax) };
    }

    fn deinit(s: *SplitSide, e: *const Env) void {
        e.gpa.free(s.keys);
        e.gpa.free(s.tmax);
        e.gpa.free(s.best);
        s.dk.free();
        s.dt.free();
    }
};

/// Rows of n keys as both forms read them: whole, and cut into the two ranks' halves.
const SplitSet = struct {
    n: usize,
    vis: [split_max]i64 = @splat(0),
    cut: [split_max]i64 = @splat(0),
    whole: SplitSide,
    half: [2]SplitSide,

    fn init(e: *const Env, n: usize, vis: []const usize, score: []const usize) !SplitSet {
        var s: SplitSet = .{ .n = n, .whole = undefined, .half = undefined };
        var first: [2][split_max]usize = @splat(@splat(0));
        var hv: [2][split_max]usize = @splat(@splat(0));
        for (vis, 0..) |v, q| {
            s.vis[q] = @intCast(v);
            s.cut[q] = dsv41.tri_index.keySplitCut(s.vis[q]);
            first[1][q] = @intCast(s.cut[q]);
            for (&hv, 0..) |*h, rank| h[q] = @intCast(dsv41.tri_index.keySplitVis(s.vis[q], s.cut[q], rank));
        }
        s.whole = try SplitSide.init(e, n, n, first[0][0..vis.len], vis, score);
        for (&s.half, 0..) |*h, rank| h.* = try SplitSide.init(e, n / 2, n, first[rank][0..vis.len], hv[rank][0..vis.len], score);
        return s;
    }

    fn deinit(s: *SplitSet, e: *const Env) void {
        s.whole.deinit(e);
        for (&s.half) |*h| h.deinit(e);
    }

    /// `o`'s keys at this set's addresses (a captured graph's).
    fn load(s: *const SplitSet, o: *const SplitSet) !void {
        for ([_]*const SplitSide{ &s.whole, &s.half[0], &s.half[1] }, [_]*const SplitSide{ &o.whole, &o.half[0], &o.half[1] }) |to, from| {
            try to.dk.upload(0, std.mem.sliceAsBytes(from.keys));
            try to.dt.upload(0, std.mem.sliceAsBytes(from.tmax));
        }
    }
};

const SplitStep = enum { whole, lo, hi, merge };

const KeySplit = struct {
    e: *const Env,
    t: dsv41.tri.Tri,
    tpos: gpu.DeviceBuffer, // [split_max * 2, k], as ktop
    ktop: gpu.DeviceBuffer,
    glue: gpu.DeviceBuffer, // int64 [4, 40]: every, vis, cut, and vis again from the row split's second rank's first row on
    lists: gpu.DeviceBuffer, // [2 (R + 1), k]: rank 0's rows, rank 1's right behind, then a guard
    ids: [2]gpu.DeviceBuffer, // [R + 1, k]: the whole row's, the merge's

    fn runTop(ctx: ?*anyopaque, _: dsv41.tri.Tri, keys: u64, ks: usize, rows: usize, n: usize, k: usize, top: u64) anyerror!void {
        const e: *const Env = @ptrCast(@alignCast(ctx.?));
        try e.o.topkI64(e.s, keys, ks, rows, n, k, top);
    }

    fn slot(c: *const KeySplit, i: usize) u64 {
        return c.glue.ptr + i * 40 * 8;
    }

    fn setGlue(c: *const KeySplit, i: usize, v: []const i64) !void {
        try c.glue.upload(i * 40 * 8, std.mem.sliceAsBytes(v));
    }

    fn topk(c: *const KeySplit, tiles: bool) dsv41.tri_index.TopK {
        return .{ .top = c.ktop.ptr, .ctx = @ptrCast(@constCast(c.e)), .run = runTop, .tiles = tiles };
    }

    fn bufs(c: *const KeySplit) dsv41.tri_index.PrunedBufs {
        return .{ .tpos = c.tpos.ptr, .cand = 0, .every = c.glue.ptr };
    }

    /// The selection over whole rows, `rows` from `at` on, their visible counts at `vis`.
    fn whole(c: *const KeySplit, s: *const SplitSet, at: usize, rows: usize, tiles: bool, vis: u64) !void {
        try dsv41.tri_index.topkSelectPruned(c.t, s.whole.dk.ptr + at * s.n * 8, s.n, s.whole.dt.ptr + at * s.n / 64 * 8, split_k, vis, c.ids[0].ptr, c.bufs(), c.topk(tiles), rows, s.n);
    }

    fn step(c: *const KeySplit, s: *const SplitSet, at: usize, rows: usize, tiles: bool, which: SplitStep) !void {
        const h = s.n / 2;
        switch (which) {
            .whole => try c.whole(s, at, rows, tiles, c.slot(1)),
            .lo, .hi => {
                const rank: usize = @intFromBool(which == .hi);
                try dsv41.tri_index.topkKeysPruned(c.t, s.half[rank].dk.ptr + at * h * 8, h, s.half[rank].dt.ptr + at * h / 64 * 8, split_k, c.lists.ptr + rank * rows * split_k * 8, c.bufs(), c.topk(tiles), rows, h);
            },
            .merge => try dsv41.tri_index.topkMerge(c.t, c.lists.ptr, c.lists.ptr + rows * split_k * 8, c.slot(2), c.slot(1), split_k, c.ids[1].ptr, rows),
        }
    }

    /// Rows [at, at + rows) of `want` through every step, the keys read at `dev`'s addresses; each output checked right after
    /// its own launch, before the next one could write over it. graphs: each step's captured launches, replayed.
    fn pass(c: *const KeySplit, r: *Receipt, dev: *const SplitSet, want: *const SplitSet, at: usize, rows: usize, tiles: bool, graphs: ?*const [4]gpu.graph.Exec, what: []const u8) !void {
        const e = c.e;
        try c.setGlue(1, want.vis[at..][0..rows]);
        try c.setGlue(2, want.cut[at..][0..rows]);
        for ([_]gpu.DeviceBuffer{ c.tpos, c.ktop, c.lists, c.ids[0], c.ids[1] }) |b| try b.fill8(0x55, null);
        const got = try e.gpa.alloc([split_k]i64, 2 * (split_rows + 1));
        defer e.gpa.free(got);
        for (std.enums.values(SplitStep), 0..) |which, i| {
            if (graphs) |x| try x[i].launchOn(e.s) else try c.step(dev, at, rows, tiles, which);
            switch (which) {
                .lo, .hi => {
                    try download(e, c.lists, 0, got);
                    const ranks: usize = if (which == .lo) 1 else 2;
                    for (0..ranks) |rank| for (0..rows) |q| if (std.mem.indexOfDiff(i64, &want.half[rank].best[at + q], &got[rank * rows + q])) |j|
                        try r.expect(false, "{s}: {d} keys, {d} rows, row {d}, rank {d}: key {d} is {x}, host {x}", .{ what, want.n, rows, at + q, rank, j, got[rank * rows + q][j], want.half[rank].best[at + q][j] });
                    for (got[ranks * rows ..], ranks * rows..) |*row, q| for (row, 0..) |v, j|
                        try r.expect(v == split_poison, "{s}: {d} keys, {d} rows: rank {d} wrote past its list, at {d}+{d}", .{ what, want.n, rows, ranks - 1, q, j });
                },
                .whole, .merge => {
                    try download(e, c.ids[@intFromBool(which == .merge)], 0, got[0 .. split_rows + 1]);
                    for (0..rows) |q| for (got[q], want.whole.best[at + q], 0..) |v, key, j| {
                        const col = keyColumn(key);
                        const id: i64 = if (col < want.vis[at + q]) col else -1;
                        if (v != id) try r.expect(false, "{s}: {d} keys, {d} rows, row {d}, {s}: id {d} is {d}, host {d}", .{ what, want.n, rows, at + q, @tagName(which), j, v, id });
                    };
                    for (got[rows .. split_rows + 1]) |*row| for (row) |v| try r.expect(v == split_poison, "{s}: {d} keys, {d} rows: {s} wrote an id past the rows", .{ what, want.n, rows, @tagName(which) });
                },
            }
        }
    }

    /// The merge alone on lists built here, with what no scorer's row brings: a lower key at the cut, columns up to 2^31,
    /// empty halves, more live keys than ids at every cut.
    fn hand(c: *const KeySplit, r: *Receipt) !usize {
        const rows = 8;
        const k = split_k;
        var l: [2 * rows][k]i64 = @splat(@splat(pad_key)); // rank 0's rows, rank 1's
        const cuts = [rows]i64{ 64, 600 * 64, 1024 * 64, 1 << 30, 64, 512 * 64, 0, 40 * 64 };
        const viss = [rows]i64{ 128, 1200 * 64, 2048 * 64, (1 << 31) - 5, 1 << 20, 300 * 64, 0, 80 * 64 };
        // row 0: the best key of all in the lower list at column 64 = cut, dead there; the upper half's column 0 is that id
        for ([_]usize{ 5, 63, 64 }, [_]f32{ 1, 2, 9 }, 0..) |col, x, j| l[0][j] = indexKey(x, col);
        for ([_]usize{ 0, 3, 63 }, [_]f32{ 3, 1, 0.5 }, 0..) |col, x, j| l[rows][j] = indexKey(x, col);
        for (0..k) |j| {
            const h = mix(j);
            const x: f32 = @floatFromInt(h % 1000);
            // row 1: as row 0 among 1,023 live keys, the dead one last in its list
            l[1][j] = if (j == k - 1) indexKey(5000, 600 * 64) else indexKey(x, j * 75);
            l[rows + 1][j] = indexKey(@floatFromInt(mix(h) % 1000), j * 74 + 1);
            if (j < 400) {
                // row 2: NaNs of both signs and infinities; row 3: columns up to 2^31, the last ones at or past vis
                l[2][j] = indexKey(splitScore(16 + j % 3, 1 << 20, j), j * 100);
                l[rows + 2][j] = indexKey(splitScore(16 + (j + 1) % 3, 1 << 20, j + 1000), j * 101);
                l[3][j] = indexKey(x, (1 << 30) - 1 - 3 * (399 - j));
                l[rows + 3][j] = indexKey(@floatFromInt(h % 999 + 2), (1 << 30) - 1 - 2 * (399 - j));
            }
            l[rows + 4][j] = indexKey(x, j * 9); // an empty lower half
            l[5][j] = indexKey(x, j * 64 + 1); // an empty upper half, keys past vis (row 6: both empty)
            l[7][j] = indexKey(1.5, j * 5); // every key ties
            l[rows + 7][j] = indexKey(1.5, j * 5);
        }
        try c.setGlue(1, &viss);
        try c.setGlue(2, &cuts);
        try c.lists.upload(0, std.mem.sliceAsBytes(&l));
        try c.ids[1].fill8(0x55, null);
        try dsv41.tri_index.topkMerge(c.t, c.lists.ptr, c.lists.ptr + rows * k * 8, c.slot(2), c.slot(1), k, c.ids[1].ptr, rows);
        var got: [rows + 1][k]i64 = undefined;
        try download(c.e, c.ids[1], 0, &got);
        try r.expect(std.mem.eql(i64, got[0][0..6], &.{ 5, 63, 64, 67, 127, -1 }), "by hand: a lower key at the cut: ids {any}", .{got[0][0..6].*});
        for (0..rows) |q| {
            var all: [2 * k]i64 = undefined;
            var m: usize = 0;
            for (l[q], l[rows + q]) |lo, hi| {
                if (lo != pad_key and keyColumn(lo) < cuts[q]) {
                    all[m] = lo;
                    m += 1;
                }
                if (hi != pad_key) {
                    all[m] = hi - cuts[q];
                    m += 1;
                }
            }
            var best: [k]i64 = undefined;
            largest(all[0..m], &best);
            for (got[q], best, 0..) |v, key, j| {
                const id: i64 = if (keyColumn(key) < viss[q]) keyColumn(key) else -1;
                if (v != id) try r.expect(false, "by hand, row {d}: id {d} is {d}, host {d}", .{ q, j, v, id });
            }
        }
        for (got[rows]) |v| try r.expect(v == split_poison, "by hand: an id past the rows", .{});
        return rows;
    }
};

fn keySplit(r: *Receipt, e: *const Env) !void {
    const tri_index = dsv41.tri_index;
    const R = split_rows;
    const row = split_k * 8;
    var set = try gpu.aot.Set.fromKit(e.gpa, e.kit);
    defer set.deinit();
    const ax = try hip_load.aux(e.kit, .{});
    var c: KeySplit = .{ .e = e, .t = .{ .set = &set, .stream = e.s, .aux = &ax }, .tpos = undefined, .ktop = undefined, .glue = undefined, .lists = undefined, .ids = undefined };
    try r.expect(tri_index.keySplitTakes(c.t, 65536, split_k), "the kit has no aux.topk_keys_tiles or aux.topk_merge", .{});
    const all = [_]*gpu.DeviceBuffer{ &c.tpos, &c.ktop, &c.glue, &c.lists, &c.ids[0], &c.ids[1] };
    for (all, [_]usize{ 40 * row, 40 * row, 4 * 40 * 8, 2 * (R + 1) * row, (R + 1) * row, (R + 1) * row }) |b, len| b.* = try gpu.DeviceBuffer.alloc(e.d, len);
    defer for (all) |b| b.free();
    const every: [40]i64 = @splat(tri_index.every_vis);
    try c.setGlue(0, &every);

    var cases = try c.hand(r);
    // whole rows of 128K, 256K and 512K keys (131K to 1M positions at ratio 2), and four of 1,048,576: 21-bit columns
    for ([_]usize{ 1 << 17, 1 << 18, 1 << 19, 1 << 20 }, 0..) |n, size| {
        const most: usize = if (n == 1 << 20) 4 else R;
        const wide_vis = [4]usize{ n, n - 37, 700, n / 2 + 33 };
        const wide_score = [4]usize{ 8, 3, 17, 16 };
        var vis: [R]usize = undefined;
        var score: [R]usize = undefined;
        for (0..most) |q| {
            vis[q] = if (n == 1 << 20) wide_vis[q] else splitVis(q, n);
            score[q] = if (n == 1 << 20) wide_score[q] else (q * 5 + size * 7) % 19; // (8: the best keys at the row's end)
        }
        var s = try SplitSet.init(e, n, vis[0..most], score[0..most]);
        defer s.deinit(e);
        for (1..most + 1) |rows| for ([_]usize{ 0, most - rows }) |at| for ([_]bool{ false, true }) |tiles| {
            try c.pass(r, &s, &s, at, rows, tiles, null, "eager");
            cases += rows;
        };
        if (size > 0) continue;
        // a round's graphs are captured once and replayed over other keys at the same addresses: as captured, every row's
        // visible keys shrunk (down to none), other rows and scores, grown back
        var shrunk: [R]usize = undefined;
        var other: [R]usize = undefined;
        var other_score: [R]usize = undefined;
        for (0..R) |q| {
            shrunk[q] = switch (q % 4) {
                0 => vis[q] / 2 -| 7,
                1 => vis[q] / 9,
                2 => @min(vis[q], 63),
                else => 0,
            };
            other[q] = vis[R - 1 - q];
            other_score[q] = (score[q] + 8) % 19;
        }
        var small = try SplitSet.init(e, n, &shrunk, &score);
        defer small.deinit(e);
        var third = try SplitSet.init(e, n, &other, &other_score);
        defer third.deinit(e);
        for ([_]usize{ 3, R }) |rows| for ([_]bool{ false, true }) |tiles| {
            var x: [4]gpu.graph.Exec = undefined;
            for (&x, std.enums.values(SplitStep)) |*ex, which| {
                try gpu.graph.beginCapture(e.s, .thread_local);
                try c.step(&s, 0, rows, tiles, which);
                var g = try gpu.graph.endCapture(e.s);
                defer g.deinit();
                ex.* = try g.instantiate();
            }
            defer for (&x) |*ex| ex.deinit();
            for ([_]*const SplitSet{ &s, &small, &third, &small, &s }, [_][]const u8{ "replay 1, as captured", "replay 2, shrunk", "replay 3, other rows", "replay 4, shrunk", "replay 5, grown back" }) |w, what| {
                try s.load(w);
                try c.pass(r, &s, w, 0, rows, tiles, &x, what);
                cases += rows;
            }
        };
    }
    r.note("{d} rows: both ranks' keys and the merged ids equal the host's and the whole row's (ties, NaNs, padding, a lower key at the cut, rows up to 1,048,576 keys, short halves beside long rows, 1 to 16 rows, eager and replayed over changed rows; guards read after each launch)", .{cases});
    std.debug.print("GATE k bytes=ok rows={d}\n", .{cases});
    try keySplitTimes(r, &c);
}

/// Both forms' selection as a decode round meets it: every timed launch sits in a captured graph of its own, behind a read of
/// 48 MB of other memory (L2 and the 32 MB MALL) and about 40 KB of other kernels' code, between two clock kernels.
/// An iteration runs every launch once (forward and backward in turn); differences are taken inside it, medians over 21.
///   today: the row split's slower rank (whole rows); keys: the key split's slower rank (every row, half the keys);
///   merge; empty: nothing between the clocks, included in each of the three. saved = today - keys - merge + empty.
/// form i0 / i1: tiles by _topk_sel / by the top-k (TF_DS_INDEX_TILE_SELECT). `deep`: four rows, both long ones on rank 0
/// under the row split. The scoring's half width and the exchange's wider lists are in neither.
fn keySplitTimes(r: *Receipt, c: *const KeySplit) !void {
    const e = c.e;
    const Form = enum { empty, today0_i0, today1_i0, keys0_i0, keys1_i0, today0_i1, today1_i1, keys0_i1, keys1_i1, merge };
    const forms = std.enums.values(Form);
    const nf = forms.len;
    const iters = 21;
    const region = 48 << 20;
    var sweep = try gpu.DeviceBuffer.alloc(e.d, 2 * region);
    defer sweep.free();
    try sweep.fill8(1, null);
    var clocks = try gpu.DeviceBuffer.alloc(e.d, nf * 5 * 8); // a form's count and two (clock, tag) pairs
    defer clocks.free();
    // the code sweep's rows: 40 blocks of 1,024 threads reach every workgroup processor
    var junk = try gpu.DeviceBuffer.alloc(e.d, 40 * 2048 * 8);
    defer junk.free();
    var junk_out = try gpu.DeviceBuffer.alloc(e.d, 40 * 2048 * 8);
    defer junk_out.free();
    const jk = try e.gpa.alloc(i64, 40 * 2048);
    defer e.gpa.free(jk);
    for (jk, 0..) |*v, i| v.* = indexKey(@floatFromInt(mix(i) % 4096), i % 2048);
    try junk.upload(0, std.mem.sliceAsBytes(jk));
    for ([_]usize{ 2048, 4096, 8192 }) |nt| {
        const n = nt * 64;
        // rows 0 to 15: long streams; 16 to 19: two long rows, then two short ones
        var vis: [split_max]usize = undefined;
        var score: [split_max]usize = undefined;
        for (0..split_max) |q| {
            vis[q] = if (q >= 18) 700 + 200 * (q - 18) else n - n / 8 - 101 * q;
            score[q] = 32 + q; // (scattered)
        }
        var s = try SplitSet.init(e, n, &vis, &score);
        defer s.deinit(e);
        for ([_][2]usize{ .{ 3, 0 }, .{ 4, 0 }, .{ 5, 0 }, .{ 6, 0 }, .{ 8, 0 }, .{ 12, 0 }, .{ 16, 0 }, .{ 4, 16 } }) |cell| {
            const rows, const at = cell;
            const r0 = (rows + 1) / 2; // rank 0's rows under the row split (index_rows.Plan)
            try e.s.synchronize();
            try c.setGlue(1, s.vis[at..][0..rows]);
            try c.setGlue(2, s.cut[at..][0..rows]);
            try c.setGlue(3, s.vis[at + r0 ..][0 .. rows - r0]);
            // the lists the merge reads: every keys launch below writes the same bytes again
            for ([_]SplitStep{ .lo, .hi }) |which| try c.step(&s, at, rows, false, which);
            var x: [nf]gpu.graph.Exec = undefined;
            for (&x, forms, 0..) |*ex, f, i| {
                const clock_at = clocks.ptr + i * 5 * 8;
                try gpu.graph.beginCapture(e.s, .thread_local);
                var pf: ops_mod.Prefetch = .{ .n = 1 };
                pf.ptr[0] = sweep.ptr + (i & 1) * region;
                pf.bytes[0] = region;
                try e.o.l2Prefetch(e.s, pf);
                try e.o.topkI64(e.s, junk.ptr, 2048, 40, 2048, split_k, junk_out.ptr);
                try e.o.topkIndices(e.s, junk.ptr, 4096, 40, 4096, 2048, c.slot(0), junk_out.ptr);
                try dsv41.tri_index.topkSelect(c.t, junk.ptr, 512, split_k, c.slot(0), junk_out.ptr, c.topk(false), 40, 512);
                try e.o.gpuClock(e.s, clock_at, 0, true, 2);
                switch (f) {
                    .empty => {},
                    .today0_i0, .today0_i1 => try c.whole(&s, at, r0, f == .today0_i1, c.slot(1)),
                    .today1_i0, .today1_i1 => try c.whole(&s, at + r0, rows - r0, f == .today1_i1, c.slot(3)),
                    .keys0_i0, .keys0_i1 => try c.step(&s, at, rows, f == .keys0_i1, .lo),
                    .keys1_i0, .keys1_i1 => try c.step(&s, at, rows, f == .keys1_i1, .hi),
                    .merge => try c.step(&s, at, rows, false, .merge),
                }
                try e.o.gpuClock(e.s, clock_at, 1, false, 2);
                var g = try gpu.graph.endCapture(e.s);
                defer g.deinit();
                ex.* = try g.instantiate();
            }
            defer for (&x) |*ex| ex.deinit();
            const What = enum { empty, merge, today_i0, keys_i0, saved_i0, today_i1, keys_i1, saved_i1, tiles_today, tiles_keys };
            var us: [std.enums.values(What).len][iters]f64 = undefined;
            for (0..iters + 3) |i| {
                try clocks.fill8(0, null);
                for (0..nf) |j| {
                    const which = if (i % 2 == 0) j else nf - 1 - j;
                    try x[which].launchOn(e.s);
                }
                var h: [nf][5]u64 = undefined;
                try download(e, clocks, 0, &h);
                var d: [nf]f64 = undefined;
                for (&d, h, forms) |*v, w, f| {
                    try r.expect(w[0] == 2 and w[2] == 0 and w[4] == 1 and w[3] > w[1], "{s}: its clocks read {any}", .{ @tagName(f), w });
                    v.* = @as(f64, @floatFromInt(w[3] - w[1])) / 1e3;
                }
                if (i < 3) continue; // (the first ones load code)
                const of = struct {
                    fn time(v: *const [nf]f64, f: Form) f64 {
                        return v[@backingInt(f)];
                    }
                }.time;
                const empty = of(&d, .empty);
                const merge = of(&d, .merge);
                const today = [2]f64{ @max(of(&d, .today0_i0), of(&d, .today1_i0)), @max(of(&d, .today0_i1), of(&d, .today1_i1)) };
                const keys = [2]f64{ @max(of(&d, .keys0_i0), of(&d, .keys1_i0)), @max(of(&d, .keys0_i1), of(&d, .keys1_i1)) };
                for (&us, [_]f64{ empty, merge, today[0], keys[0], today[0] - keys[0] - merge + empty, today[1], keys[1], today[1] - keys[1] - merge + empty, today[0] - today[1], keys[0] - keys[1] }) |*u, v| u[i - 3] = v;
            }
            for (&us) |*u| std.mem.sort(f64, u, {}, std.sort.asc(f64));
            const m = iters / 2;
            const cellname = if (at == 0) "time" else "deep";
            for ([_][]const u8{ "i0", "i1" }, 0..) |form, i| {
                const u = us[2 + 3 * i ..][0..3];
                std.debug.print("key_split {s}: form {s} tiles {d} rows {d} empty_us {d:.1} today_us {d:.1} keys_us {d:.1} merge_us {d:.1} saved_us {d:.1} saved_p25_us {d:.1} saved_p75_us {d:.1}\n", .{ cellname, form, nt, rows, us[0][m], u[0][m], u[1][m], us[1][m], u[2][m], u[2][iters / 4], u[2][iters - 1 - iters / 4] });
            }
            std.debug.print("key_split {s}_i0_less_i1: tiles {d} rows {d} today_us {d:.1} keys_us {d:.1}\n", .{ cellname, nt, rows, us[8][m], us[9][m] });
        }
    }
}

// ---- TF_COLL_FOLD_HCPRE2: a gather's collect and the mixes behind it in one launch, against the two

const tcp_proxy = dsv41.tcp_proxy;
const tri_hc = dsv41.tri_hc;
const fold_d = 5120;
const fold_wide = 4 * fold_d;
const fold_rows = 20; // a drafter pass of four streams; a round has at most 16
const fold_nslot = 8;
const fold_slot_bytes = 512 << 10;
const fold_sites = 10; // of the replayed graph: two more than there are slots
const fold_timed = 40; // of a timed graph, each site with weights of its own
const marks = 3; // signals a timed site gives
const fold_blocks = 5; // the peer's blocks, taken in turn: a slot read too early shows another gather's

/// The proxy and the peer behind it, one host thread: a staged gather's block goes into its receive slot, and `done`
/// is published `delay` after the gather was seen. In a timed graph it then waits for the site's signal.
const FoldPeer = struct {
    shared: *tcp_proxy.Shared,
    rx: []u8,
    blocks: []const u8,
    stride: usize,
    delay: std.atomic.Value(u64) = .init(0),
    first: std.atomic.Value(u64) = .init(1), // the run's first gather: it gets block 0
    stop: std.atomic.Value(bool) = .init(false),
    signals: ?[]u64 = null, // a cache line a site
    us: [marks][fold_timed]f64 = undefined, // done published to each of the site's signals, by site
    timed: std.atomic.Value(usize) = .init(0), // the sites of the run that `us` holds
    thread: std.Thread = undefined,

    fn start(p: *FoldPeer) !void {
        p.stop.store(false, .release);
        p.thread = try std.Thread.spawn(.{}, serve, .{p});
    }

    fn end(p: *FoldPeer) void {
        p.stop.store(true, .release);
        p.thread.join();
    }

    fn serve(p: *FoldPeer) void {
        tcp_proxy.TcpProxy.pin(6);
        var q: u64 = 1;
        while (!p.stop.load(.acquire)) {
            const w = &p.shared.slot[@intCast(q % fold_nslot)];
            if (@atomicLoad(u64, &w.ready, .acquire) != q) {
                std.atomic.spinLoopHint();
                continue;
            }
            const t0 = nowNs();
            const n: usize = @intCast(w.bytes);
            const site: usize = @intCast(q - p.first.load(.acquire));
            @memcpy(p.rx[@as(usize, @intCast(q % fold_nslot)) * fold_slot_bytes ..][0..n], p.blocks[site % fold_blocks * p.stride ..][0..n]);
            while (nowNs() - t0 < p.delay.load(.monotonic)) std.atomic.spinLoopHint();
            const t1 = nowNs();
            @atomicStore(u64, &w.done, q, .release);
            q += 1;
            const sg = p.signals orelse continue;
            for (0..marks) |k| {
                while (@atomicLoad(u64, &sg[(site * marks + k) * 8], .acquire) == 0) {
                    if (p.stop.load(.acquire)) return;
                    std.atomic.spinLoopHint();
                }
                p.us[k][site] = @as(f64, @floatFromInt(nowNs() - t1)) / 1e3;
            }
            p.timed.store(site + 1, .release);
        }
    }
};

const Fold = struct {
    const StageK = gpu.Kernel("coll.stage", tcp_proxy.params.Stage);
    const CollectK = gpu.Kernel("coll.collect", tcp_proxy.params.Collect);
    const MixK = gpu.Kernel("coll.collect_hc_mix_part", tcp_proxy.params.CollectHcMixPart);
    const RowK = gpu.Kernel("coll.collect_hc_row", tcp_proxy.params.CollectHcRow);
    /// two launches behind the wait before the finish's, one (TF_COLL_FOLD_HCPRE2), or the input row alone, the site's
    /// coefficients computed behind the next gather's stage, where the main stream only waits
    const Form = enum { two, one, row };
    /// a site's coefficients, not computed yet
    const Coef = struct { R: usize, src: u64, fn_w: u64, pre_out: u64 };
    const Buf = enum { h, spare, g, post, comb, part, x, pre_a, pre_b, scale, base, norm };
    const outs = [_]Buf{ .h, .spare, .post, .comb, .part, .x, .pre_a, .pre_b };

    e: *const Env,
    t: dsv41.tri.Tri,
    stage: StageK,
    collect: CollectK,
    mix: MixK,
    row: RowK,
    owed: ?Coef = null,
    slab: gpu.HostBuffer,
    dev: u64,
    b: std.EnumArray(Buf, gpu.DeviceBuffer),
    fn_w: gpu.DeviceBuffer,
    pf: gpu.Stream,
    fork: gpu.Event,
    join: gpu.Event,
    rank: u32 = 0,
    deadline: u64,

    const tx_off = 4096;
    const rx_off = tx_off + fold_nslot * fold_slot_bytes;

    fn size(b: Buf) usize {
        const rows = fold_rows + 1; // (one past the most: nothing may be written there)
        return switch (b) {
            .h, .spare => rows * fold_wide * 2,
            .g => 2 * rows * fold_d * 4,
            .post, .pre_a, .pre_b => rows * 4 * 4,
            .comb => rows * 16 * 4,
            .part => rows * 40 * 32 * 4,
            .x => rows * fold_d * 2,
            .scale, .base => 128,
            .norm => fold_d * 2,
        };
    }

    fn shared(f: *const Fold) *tcp_proxy.Shared {
        return @ptrCast(@alignCast(f.slab.bytes.ptr));
    }

    fn at(f: *const Fold, b: Buf) u64 {
        return f.b.get(b).ptr;
    }

    fn collectBlocks(bytes: usize) gpu.Config {
        return .{ .grid = .{ .x = tcp_proxy.TcpProxy.blocks(bytes) }, .block = .{ .x = 256 } };
    }

    /// One site as a round runs it with TF_DS_HC_INLINE=1: the gather staged (in place, as Engine.sendOf has it), the
    /// next weights' prefetch forked behind it, the collect and the mixes in two launches or one, the finish.
    fn site(f: *Fold, form: Form, R: usize, fn_w: u64, warm: ?ops_mod.Prefetch, odd: bool) !void {
        const s = f.e.s;
        const bytes = R * fold_d * 4;
        const recv = f.at(.g);
        const own = recv + f.rank * bytes;
        const h = f.at(if (odd) .spare else .h);
        const out = f.at(if (odd) .h else .spare);
        const pre_in = f.at(if (odd) .pre_b else .pre_a);
        const pre_out = f.at(if (odd) .pre_a else .pre_b);
        try f.stage.launch(s, collectBlocks(bytes), .{ .s = f.dev, .send = own, .tx = f.dev + tx_off, .own = own, .bytes = bytes, .slot_bytes = fold_slot_bytes, .nslot = fold_nslot, .site = 0, .deadline = f.deadline });
        if (warm) |a| {
            try f.fork.record(s);
            try f.pf.wait(f.fork);
            try f.e.o.l2Prefetch(f.pf, a);
            try f.join.record(f.pf);
        }
        try f.settle();
        switch (form) {
            .row => {
                try f.inputRow(R, own, h, out, pre_in);
                f.owed = .{ .R = R, .src = out, .fn_w = fn_w, .pre_out = pre_out };
            },
            .two => {
                try f.collect.launch(s, collectBlocks(bytes), .{ .s = f.dev, .rx = f.dev + rx_off, .peer = recv + (1 - f.rank) * bytes, .bytes = bytes, .slot_bytes = fold_slot_bytes, .nslot = fold_nslot, .deadline = f.deadline });
                _ = try tri_hc.hcPre2(f.t, h, fn_w, f.at(.scale), f.at(.base), pre_in, f.at(.norm), 1e-20, 1e-6, 20, f.at(.x), pre_out, f.at(.post), f.at(.comb), f.at(.part), .{ .gathered = recv, .world = 2, .h_out = out }, null, R, fold_d);
            },
            .one => {
                try f.fold(R, fn_w, own, h, out);
                _ = try tri_hc.hcPre2Finish(f.t, out, f.at(.scale), f.at(.base), pre_in, f.at(.norm), 1e-20, 1e-6, 20, f.at(.x), pre_out, f.at(.post), f.at(.comb), f.at(.part), null, R, fold_d);
            },
        }
    }

    /// The coefficients the last site left, before anything reads them: the mixes of its stored streams, the Sinkhorn.
    fn settle(f: *Fold) !void {
        const c = f.owed orelse return;
        f.owed = null;
        try tri_hc.hcCoef(f.t, c.src, c.fn_w, f.at(.scale), f.at(.base), 1e-20, 1e-6, 20, c.pre_out, f.at(.post), f.at(.comb), f.at(.part), c.R, fold_d);
    }

    fn inputRow(f: *const Fold, R: usize, own: u64, h: u64, out: u64, pre_in: u64) !void {
        try f.row.launch(f.e.s, .{ .grid = .{ .x = @intCast(R) }, .block = .{ .x = 256 } }, .{ .s = f.dev, .rx = f.dev + rx_off, .own = own, .h_in = h, .h_out = out, .post = f.at(.post), .comb = f.at(.comb), .pre_in = pre_in, .nw = f.at(.norm), .out = f.at(.x), .slot_bytes = fold_slot_bytes, .deadline = f.deadline, .nslot = fold_nslot, .rank = f.rank, .eps = 1e-20 });
    }

    /// tcp_proxy.gatherEndHcMixPart's launch.
    fn fold(f: *const Fold, R: usize, fn_w: u64, own: u64, h: u64, out: u64) !void {
        try f.mix.launch(f.e.s, .{ .grid = .{ .x = tcp_proxy.mixBlocks(R) }, .block = .{ .x = 256 } }, .{ .s = f.dev, .rx = f.dev + rx_off, .own = own, .h_in = h, .h_out = out, .post = f.at(.post), .comb = f.at(.comb), .fn_w = fn_w, .part = f.at(.part), .rows = @intCast(R), .d = fold_d, .slot_bytes = fold_slot_bytes, .nslot = fold_nslot, .rank = f.rank, .deadline = f.deadline });
    }

    fn init(e: *const Env, set: *const gpu.aot.Set) !Fold {
        var f: Fold = .{
            .e = e,
            .t = .{ .set = set, .stream = e.s },
            .stage = try StageK.bind(e.kit, &.{}),
            .collect = try CollectK.bind(e.kit, &.{}),
            .mix = try MixK.bind(e.kit, &.{}),
            .row = try RowK.bind(e.kit, &.{}),
            .slab = try gpu.HostBuffer.allocFlags(e.d, rx_off + fold_nslot * fold_slot_bytes, .{ .mapped = true, .coherent = true }),
            .dev = undefined,
            .b = undefined,
            .fn_w = try gpu.DeviceBuffer.alloc(e.d, 2 * 24 * fold_wide * 4), // two sites' weights
            .pf = try gpu.Stream.init(e.d, true),
            .fork = try gpu.Event.init(e.d, false),
            .join = try gpu.Event.init(e.d, false),
            .deadline = tcp_proxy.deadlineTicks(e.wall_clock_hz, 5 * std.time.ns_per_s),
        };
        f.dev = try f.slab.device();
        @memset(f.slab.bytes, 0);
        for (std.enums.values(Buf)) |b| f.b.set(b, try gpu.DeviceBuffer.alloc(e.d, size(b)));
        return f;
    }

    fn deinit(f: *Fold) void {
        f.join.deinit();
        f.fork.deinit();
        f.pf.deinit();
        for (std.enums.values(Buf)) |b| f.b.getPtr(b).free();
        f.fn_w.free();
        f.slab.free();
    }

    /// The slab as a transport opens it (nothing queued, no peer thread).
    fn reset(f: *const Fold) void {
        @memset(f.slab.bytes[0..@sizeOf(tcp_proxy.Shared)], 0);
    }
};

/// The inputs' values: ordinary ones; every exponent a sum of finite products stays finite with, subnormals and zeros
/// among them; the ranks' sums exactly between two bf16 values.
const FoldKind = enum { plain, wide, ties };

/// A standard normal's rough shape in fp32 from 64 random bits: enough for sums whose order shows in their last bits.
fn foldNormal(x: u64) f32 {
    var s: f32 = 0;
    for (0..4) |i| s += @as(f32, @floatFromInt((x >> @intCast(16 * i)) & 0xffff)) / 65536.0 - 0.5;
    return s * 1.7;
}

const FoldHost = struct {
    in: std.EnumArray(Fold.Buf, []u8),
    peer: []u8, // fold_blocks blocks of a peer
    fn_w: []f32,

    fn make(gpa: std.mem.Allocator, kind: FoldKind, R: usize, rank: usize, seed: u64) !FoldHost {
        const words = struct {
            fn of(comptime T: type, bytes: []u8) []T {
                return @alignCast(std.mem.bytesAsSlice(T, bytes));
            }
        }.of;
        var v: FoldHost = .{ .in = undefined, .peer = undefined, .fn_w = undefined };
        for (std.enums.values(Fold.Buf)) |b| {
            const m = try gpa.alignedAlloc(u8, .@"16", Fold.size(b));
            @memset(m, 0x55);
            v.in.set(b, m);
        }
        const n = R * fold_d;
        v.peer = try gpa.alignedAlloc(u8, .@"16", fold_blocks * n * 4);
        v.fn_w = try gpa.alloc(f32, 2 * 24 * fold_wide);
        for (v.fn_w, 0..) |*w, i| w.* = foldNormal(mix(seed ^ (i * 2654435761))) * 0.01;
        for (words(u16, v.in.get(.h))[0 .. 4 * n], 0..) |*w, i| {
            const x = mix(seed +% 0x1000_0000 +% i);
            const u: u32 = @bitCast(foldNormal(x));
            w.* = if (kind != .wide) @truncate(u >> 16) else switch (x >> 60) {
                0 => @truncate(x & 0x807f), // subnormal or zero, either sign
                1 => 0x8000,
                2, 3 => @truncate((x & 0x807f) | ((x >> 32) % 40 + 1) << 7), // around 2^-107
                4 => @truncate((x & 0x807f) | (134 + (x >> 32) % 10) << 7), // up to 2^16
                else => @truncate(u >> 16),
            };
        }
        const own = words(u32, v.in.get(.g))[rank * n ..][0..n];
        for (0..fold_blocks) |k| for (words(u32, v.peer)[k * n ..][0..n], own, 0..) |*b, *a, i| {
            const x = mix(seed +% 0x9000_0000 +% (k << 32) +% i);
            switch (kind) {
                .plain => {
                    if (k == 0) a.* = @bitCast(foldNormal(x));
                    b.* = @bitCast(foldNormal(mix(x)));
                },
                .wide => {
                    if (k == 0) a.* = @as(u32, @truncate(x & 0x807fffff)) | @as(u32, @truncate((x >> 32) % 144)) << 23;
                    b.* = if (x >> 62 == 0) a.* ^ 0x8000_0000 else @as(u32, @truncate(mix(x) & 0x807fffff)) | @as(u32, @truncate((mix(x) >> 32) % 144)) << 23;
                },
                .ties => { // a bf16 value and half of its last place: the sum is exact, the rounding a tie
                    const c: u32 = @truncate((x & 0x807f0000) | (120 + (x >> 40) % 14) << 23);
                    if (k == 0) a.* = c;
                    b.* = @bitCast(@as(f32, @bitCast(a.* | 0x8000)) - @as(f32, @bitCast(a.*)));
                },
            }
        };
        for (words(f32, v.in.get(.post))[0 .. 4 * R], 0..) |*w, i| w.* = 1 + 0.5 * foldNormal(mix(seed +% 77 +% i));
        for (words(f32, v.in.get(.comb))[0 .. 16 * R], 0..) |*w, i| w.* = 0.25 + 0.1 * foldNormal(mix(seed +% 7777 +% i));
        for ([_]Fold.Buf{ .pre_a, .pre_b }) |b| for (words(f32, v.in.get(b))[0 .. 4 * R], 0..) |*w, i| {
            w.* = 0.5 + 0.2 * foldNormal(mix(seed +% 99 +% i));
        };
        for (words(f32, v.in.get(.scale))[0..3], [_]f32{ 0.6, 0.5, 0.8 }) |*w, x| w.* = x;
        for (words(f32, v.in.get(.base))[0..24], 0..) |*w, i| w.* = foldNormal(mix(seed +% 5 +% i));
        for (words(u16, v.in.get(.norm)), 0..) |*w, i| w.* = @truncate(@as(u32, @bitCast(1 + 0.2 * foldNormal(mix(seed +% 55 +% i)))) >> 16);
        return v;
    }

    fn free(v: *FoldHost, gpa: std.mem.Allocator) void {
        for (std.enums.values(Fold.Buf)) |b| gpa.free(@as([]align(16) u8, @alignCast(v.in.get(b))));
        gpa.free(@as([]align(16) u8, @alignCast(v.peer)));
        gpa.free(v.fn_w);
    }

    fn load(v: *const FoldHost, f: *const Fold) !void {
        try f.e.s.synchronize();
        for (std.enums.values(Fold.Buf)) |b| try f.b.get(b).upload(0, v.in.get(b));
        try f.fn_w.upload(0, std.mem.sliceAsBytes(v.fn_w));
    }
};

/// Every output a site leaves, one after another.
fn foldOutputs(f: *const Fold, out: []u8) !void {
    try f.e.s.synchronize();
    var n: usize = 0;
    for (Fold.outs) |b| {
        try f.b.get(b).download(0, out[n..][0..Fold.size(b)]);
        n += Fold.size(b);
    }
}

fn foldSame(r: *Receipt, what: []const u8, R: usize, rank: u32, kind: FoldKind, want: []const u8, got: []const u8) !void {
    const i = std.mem.indexOfDiff(u8, want, got) orelse return;
    var n: usize = 0;
    for (Fold.outs) |b| {
        if (i < n + Fold.size(b)) try r.expect(false, "{s}, {d} rows, rank {d}, {s} values: {s} differs from byte {d} on", .{ what, R, rank, @tagName(kind), @tagName(b), i - n });
        n += Fold.size(b);
    }
}

/// Bytes, then the ways a gather fails. 1 to 16 rows and a drafter pass's 20, both ranks, three kinds of values: one
/// site eager (first against collect + _hc_mix_part + _hc_finish_s), then ten chained sites, more than there are slots,
/// from a graph launched twice with a prefetch forked behind every stage.
fn collFold(r: *Receipt, e: *const Env) !void {
    var set = try gpu.aot.Set.fromKit(e.gpa, e.kit);
    defer set.deinit();
    var f = try Fold.init(e, &set);
    defer f.deinit();
    var total: usize = 0;
    for (Fold.outs) |b| total += Fold.size(b);
    var got: [3][]u8 = undefined;
    for (&got) |*g| g.* = try e.gpa.alloc(u8, total);
    defer for (got) |g| e.gpa.free(g);
    const sh = f.shared();
    var peer: FoldPeer = .{ .shared = sh, .rx = f.slab.bytes[Fold.rx_off..], .blocks = undefined, .stride = undefined };
    var sites: usize = 0;
    var changed: usize = 0;
    var warm: ops_mod.Prefetch = .{ .n = 1 };
    warm.ptr[0] = f.fn_w.ptr;
    warm.bytes[0] = f.fn_w.len;
    for (1..fold_rows + 1) |R| {
        if (R > 16 and R != fold_rows) continue;
        for (0..2) |rank| for (std.enums.values(FoldKind)) |kind| {
            f.rank = @intCast(rank);
            var v = try FoldHost.make(e.gpa, kind, R, rank, R * 1000 + rank * 100 + @backingInt(kind));
            defer v.free(e.gpa);
            peer.blocks = v.peer;
            peer.stride = R * fold_d * 4;
            f.reset();
            try peer.start();
            defer peer.end();
            for ([_]bool{ false, true }) |graph| {
                for (std.enums.values(Fold.Form), &got) |form, g| {
                    try v.load(&f);
                    peer.first.store(sh.seq + 1, .release);
                    if (!graph) {
                        try f.site(form, R, f.fn_w.ptr, null, false);
                        try f.settle();
                        sites += 1;
                    } else {
                        try gpu.graph.beginCapture(e.s, .thread_local);
                        for (0..fold_sites) |i| try f.site(form, R, f.fn_w.ptr + (i % 2) * 24 * fold_wide * 4, warm, i % 2 == 1);
                        try f.settle();
                        try e.s.wait(f.join);
                        var gr = try gpu.graph.endCapture(e.s);
                        defer gr.deinit();
                        var x = try gr.instantiate();
                        defer x.deinit();
                        for (0..2) |_| try x.launchOn(e.s);
                        try e.s.synchronize();
                        sites += 2 * fold_sites;
                    }
                    try foldOutputs(&f, g);
                    try r.expect(sh.abort == 0 and sh.collected == 0 and sh.slot[@intCast(sh.seq % fold_nslot)].consumed == sh.seq, "{s}: abort {d}, collected {d}, gather {d} not released", .{ @tagName(form), sh.abort, sh.collected, sh.seq });
                }
                try foldSame(r, if (graph) "graph, fold" else "eager, fold", R, f.rank, kind, got[0], got[1]);
                try foldSame(r, if (graph) "graph, row" else "eager, row", R, f.rank, kind, got[0], got[2]);
            }
            // the comparison sees one weight and one of the peer's values
            if (kind != .plain) continue;
            for (0..6) |j| {
                const form: Fold.Form = if (j < 3) .one else .row;
                const which = j % 3;
                const weight = &v.fn_w[5 * fold_wide + 1234];
                const was = weight.*;
                const value = &v.peer[(R - 1) * fold_d * 4 + 4 * 777 + 3]; // (of block 0, the last row's)
                if (which == 1) weight.* += 0.5;
                if (which == 2) value.* ^= 0x40;
                try v.load(&f);
                peer.first.store(sh.seq + 1, .release);
                try f.site(form, R, f.fn_w.ptr, null, false);
                try f.settle();
                try foldOutputs(&f, got[@intFromBool(which > 0)]);
                weight.* = was;
                if (which == 2) value.* ^= 0x40;
                if (which == 0) continue; // the inputs as they were
                try r.expect(!std.mem.eql(u8, got[0], got[1]), "{d} rows, {s}: a changed {s} changed no output", .{ R, @tagName(form), if (which == 1) "weight" else "value of the peer" });
                changed += 1;
            }
        };
    }
    r.note("{d} sites byte for byte (1 to 16 and 20 rows, both ranks, eager and replayed through reused slots), {d} changed inputs seen", .{ sites, changed });

    // the ways a gather fails. Nothing may be written, the slot not released, the launch must end
    f.rank = 0;
    const R = 9;
    var v = try FoldHost.make(e.gpa, .plain, R, 0, 4242);
    defer v.free(e.gpa);
    peer.blocks = v.peer;
    peer.stride = R * fold_d * 4;
    const own = f.at(.g);
    const quick = tcp_proxy.deadlineTicks(e.wall_clock_hz, 20 * std.time.ns_per_ms);
    const usual = f.deadline;
    const Case = enum { aborted, silent, ahead };
    for ([_]Fold.Form{ .one, .row }) |form| for (std.enums.values(Case)) |case| {
        f.reset();
        try v.load(&f);
        try foldOutputs(&f, got[0]);
        if (case == .ahead) sh.slot[1].done = 1 + fold_nslot; // a later gather's
        f.deadline = if (case == .silent) quick else usual;
        try f.stage.launch(e.s, Fold.collectBlocks(peer.stride), .{ .s = f.dev, .send = own, .tx = f.dev + Fold.tx_off, .own = own, .bytes = peer.stride, .slot_bytes = fold_slot_bytes, .nslot = fold_nslot, .site = 0, .deadline = usual });
        try e.s.synchronize();
        if (case == .aborted) @atomicStore(u32, &sh.abort, 1, .release);
        const t0 = nowNs();
        if (form == .one) try f.fold(R, f.fn_w.ptr, own, f.at(.h), f.at(.spare)) else try f.inputRow(R, own, f.at(.h), f.at(.spare), f.at(.pre_a));
        try foldOutputs(&f, got[1]);
        const ms = (nowNs() - t0) / std.time.ns_per_ms;
        try r.expect(std.mem.eql(u8, got[0], got[1]), "{s}: outputs written", .{@tagName(case)});
        try r.expect(sh.abort == @as(u32, if (case == .aborted) 1 else 2), "{s}: the abort word is {d}", .{ @tagName(case), sh.abort });
        try r.expect(sh.slot[1].consumed == 0, "{s}: the slot was released", .{@tagName(case)});
        try r.expect(ms < 1000 and (case != .silent or ms >= 20), "{s}: ended after {d} ms", .{ @tagName(case), ms });
    };
    f.deadline = usual;
    // a peer 100 ms late, inside the limit: the same bytes
    f.reset();
    try peer.start();
    defer peer.end();
    for (std.enums.values(Fold.Form), &got) |form, g| {
        try v.load(&f);
        peer.first.store(sh.seq + 1, .release);
        peer.delay.store(if (form != .two) 100 * std.time.ns_per_ms else 0, .monotonic);
        try f.site(form, R, f.fn_w.ptr, null, false);
        try f.settle();
        try foldOutputs(&f, g);
    }
    try foldSame(r, "late peer, fold", R, 0, .plain, got[0], got[1]);
    try foldSame(r, "late peer, row", R, 0, .plain, got[0], got[2]);
    r.note("; aborted, silent and out-of-turn gathers end without a write; a late one is right", .{});
    std.debug.print("GATE fold bytes=ok sites={d} changed={d}\n", .{ sites, changed });
}

/// The engine's own path (round.mix, Drafter.mix, their gathers and prefetch, tcp_proxy's callbacks; the peer thread in
/// place of the wire) over what a stretch holds: five layers of two mixes, a tap, an Engram layer in the middle (its post
/// in place, then a mix of its own), the post at the end, the head's collapse. The two launches, the fold and
/// TF_COLL_FOLD_LATE=3 leave the same bytes, eager and as two graphs replayed in turn, at 1 to 16 rows and the drafter's.
fn collLate(r: *Receipt, e: *const Env) !void {
    const round = dsv41.round;
    const Drafter = dsv41.draft.Drafter;
    const was = .{ tri_hc.inline_mix, tri_hc.late_rows };
    defer tri_hc.inline_mix, tri_hc.late_rows = was;
    tri_hc.inline_mix = true;
    var set = try gpu.aot.Set.fromKit(e.gpa, e.kit);
    defer set.deinit();
    var f = try Fold.init(e, &set);
    defer f.deinit();
    const sh = f.shared();
    var c: @typeInfo(@FieldType(dsv41.prompt.Engine, "c")).pointer.child = undefined;
    c.hidden = fold_d;
    c.hc = 4;
    c.eps = 1e-20;
    c.hc_eps = 1e-6;
    c.hc_iters = 20;
    // the buffers a Fold has not: the third pre, a tap, the head's row, the own blocks the sublayers leave in turn
    const row_bytes = (fold_rows + 1) * fold_d * 2;
    const Extra = enum { pre_f, tapped, head };
    var more: [3]gpu.DeviceBuffer = undefined;
    for (&more, [_]usize{ Fold.size(.pre_a), row_bytes, row_bytes }) |*b, n| b.* = try gpu.DeviceBuffer.alloc(e.d, n);
    defer for (&more) |*b| b.free();
    var owns = try gpu.DeviceBuffer.alloc(e.d, fold_blocks * fold_rows * fold_d * 4);
    defer owns.free();
    var total: usize = 0;
    for (Fold.outs) |b| total += Fold.size(b);
    const fold_total = total;
    for (more) |b| total += b.len;
    var got: [3][]u8 = undefined;
    for (&got) |*g| g.* = try e.gpa.alloc(u8, total);
    defer for (got) |g| e.gpa.free(g);

    const Arm = enum { two, fold, late };
    const Walk = struct {
        const Walk = @This();
        f: *Fold,
        eng: *const dsv41.prompt.Engine,
        more: *const [3]gpu.DeviceBuffer,
        owns: u64,
        arm: Arm,
        R: usize,
        h: u64,
        spare: u64,
        pre: u64,
        pre_f: u64,
        site: usize = 0,
        owed: usize = 0, // the mixes that left their coefficients to the next gather

        fn extra(w: *const Walk, x: Extra) u64 {
            return w.more[@backingInt(x)].ptr;
        }

        /// Layers `from` to `end` with `x` the round's or the drafter's state, as stretch() walks them.
        fn stretch(w: *Walk, x: anytype, from: usize, end: usize) !void {
            const Pf = if (@TypeOf(x) == *round.Round) round.PendingFold else Drafter.PendingFold;
            var pending: ?u64 = null;
            var pf: ?Pf = null;
            for (from..end) |l| {
                if (l == 3) try w.post(&pending, &pf); // an Engram layer
                w.h = try w.mix(x, &pending, &pf, w.pre, w.f.at(.pre_a));
                if (l == 1) try dsv41.tri_basic.tap(w.eng.t, w.h, w.extra(.tapped), fold_d, w.R, fold_d);
                try w.gather(x, &pending, &pf, true);
                w.h = try w.mix(x, &pending, &pf, w.f.at(.pre_a), w.pre_f);
                try w.gather(x, &pending, &pf, l + 1 < end and l != 2);
                std.mem.swap(u64, &w.pre, &w.pre_f);
            }
            try w.post(&pending, &pf);
            try w.eng.s.wait(w.f.join);
            if (end == 5) try dsv41.tri_basic.collapseNorm(w.eng.t, w.h, w.pre, w.f.at(.norm), w.extra(.head), 1e-20, w.R, fold_d);
        }

        fn weights(w: *const Walk) u64 {
            return w.f.fn_w.ptr + (w.site % 2) * 24 * fold_wide * 4;
        }

        fn mix(w: *Walk, x: anytype, pending: *?u64, pf: anytype, pre_in: u64, pre_out: u64) !u64 {
            const params: [3]u64 = .{ w.weights(), w.f.at(.scale), w.f.at(.base) };
            const norm = w.f.at(.norm);
            const h = if (@TypeOf(x) == *round.Round) try round.mix(w.eng, x, w.h, &w.spare, pending, pf, params, pre_in, norm, pre_out, w.R) else try x.mix(w.eng, w.h, &w.spare, pending, pf, params, pre_in, norm, pre_out, w.R);
            w.owed += @intFromBool(x.owed != null);
            return h;
        }

        /// The sublayer (it leaves the next own block), then its gather with the next weights' prefetch under it.
        fn gather(w: *Walk, x: anytype, pending: *?u64, pf: anytype, to_mix: bool) !void {
            const bytes = w.R * fold_d * 4;
            const recv = w.f.at(.g);
            const own = recv + w.f.rank * bytes;
            w.site += 1;
            try w.eng.ops.copyRows(w.eng.s, w.owns + (w.site % fold_blocks) * bytes, bytes, own, bytes, bytes, 1);
            const rd = if (@TypeOf(x) == *round.Round) x else x.pf.?;
            const first, const left = round.warmMix(w.weights(), w.eng.c, 4 << 20, w.arm == .late and to_mix and tri_hc.lateAt(w.R));
            try rd.prefetch(w.eng, &.{ first, .{ w.f.fn_w.ptr, w.f.fn_w.len } }, left, true);
            const p = if (@TypeOf(x) == *round.Round) try x.gatherBeginPf(w.eng, own, recv, w.R * fold_d, .at(.round_attn, 0)) else try x.gatherBegin(w.eng, own, recv, w.R * fold_d, .at(.draft_attn, 0));
            if (w.arm != .two) {
                pf.* = .{ .p = p, .own = own, .recv = recv };
                return;
            }
            try w.eng.comm.gatherEnd(p, w.eng.s);
            pending.* = recv;
        }

        fn post(w: *Walk, pending: *?u64, pf: anytype) !void {
            const post_ = w.f.at(.post);
            const comb = w.f.at(.comb);
            if (pf.*) |p| {
                if (!try w.eng.comm.gatherEndHcPost(p.p, p.own, w.h, w.h, post_, comb, w.R, fold_d, w.eng.s)) return error.NotFolded;
            } else if (pending.*) |g| try dsv41.tri_basic.hcPost(w.eng.t, g, w.h, post_, comb, w.h, 2, w.R, fold_d);
            pf.* = null;
            pending.* = null;
        }
    };
    var peer: FoldPeer = .{ .shared = sh, .rx = f.slab.bytes[Fold.rx_off..], .blocks = undefined, .stride = undefined };
    var walks: usize = 0;
    var owed: usize = 0;
    for (0..2) |rank| for ([_]bool{ true, false }) |rounds| for (1..fold_rows + 1) |R| for ([_]FoldKind{ .plain, .ties }) |kind| {
        if (if (rounds) R > 16 else R % 5 != 0) continue;
        f.rank = @intCast(rank);
        var v = try FoldHost.make(e.gpa, kind, R, rank, R * 7000 + rank * 100 + @backingInt(kind));
        defer v.free(e.gpa);
        const bytes = R * fold_d * 4;
        peer.blocks = v.peer;
        peer.stride = bytes;
        f.reset();
        // the transport as tcp_proxy.open leaves it, less its wire and tcp_host (nothing here is larger than a slot or fails)
        var t: tcp_proxy.TcpProxy = .{
            .gpa = e.gpa, .d = e.d, .rank = f.rank, .host = undefined, .w = undefined, .slab = f.slab, .shared = sh, .dev = f.dev,
            .tx_off = Fold.tx_off, .rx_off = Fold.rx_off, .nslot = fold_nslot, .slot_bytes = fold_slot_bytes, .deadline_ticks = f.deadline,
            .stage = f.stage, .collect = f.collect, .collect_hc_mix_part = f.mix, .collect_hc_row = f.row, .proxy_cpu = -1,
            .collect_hc_post = try gpu.Kernel("coll.collect_hc_post", tcp_proxy.params.CollectHcPost).bind(e.kit, &.{}),
        };
        const comm = t.coll_();
        try r.expect(comm.canHcRow(), "the transport has no gather_end_hc_row", .{});
        var eng: dsv41.prompt.Engine = undefined;
        eng.d = e.d;
        eng.s = e.s;
        eng.t = f.t;
        eng.comm = &comm;
        eng.ops = &e.o;
        eng.c = &c;
        eng.world = 2;
        eng.ring = null;
        eng.two = null;
        try peer.start();
        defer peer.end();
        for ([_]bool{ false, true }) |graph| {
            for (std.enums.values(Arm), &got) |arm, g| {
                tri_hc.late_rows = if (arm == .late) 3 else 0;
                try v.load(&f);
                for (more) |b| try b.fill8(0x55, null);
                try more[@backingInt(Extra.pre_f)].upload(0, v.in.get(.pre_b));
                // (the sublayers' blocks: the peer's, another place in the turn)
                try owns.upload(0, v.peer);
                var rd: round.Round = undefined;
                var dr: Drafter = undefined;
                rd.side = null;
                rd.side_out = false;
                rd.pf = f.pf;
                rd.pf_fork = f.fork;
                rd.pf_join = f.join;
                rd.pf_out = false;
                rd.pf_pending = null;
                dr.pf = &rd;
                inline for (.{ &rd, &dr }) |x| {
                    x.owed = null;
                    x.x = f.at(.x);
                    x.post = f.at(.post);
                    x.comb = f.at(.comb);
                    x.part = f.at(.part);
                }
                var w: Walk = .{ .f = &f, .eng = &eng, .more = &more, .owns = owns.ptr, .arm = arm, .R = R, .h = f.at(.h), .spare = f.at(.spare), .pre = f.at(.pre_b), .pre_f = more[@backingInt(Extra.pre_f)].ptr };
                peer.first.store(sh.seq + 1, .release);
                var x: [2]gpu.graph.Exec = undefined;
                for ([_][2]usize{ .{ 0, 3 }, .{ 3, 5 } }, 0..) |part, i| {
                    if (graph) try gpu.graph.beginCapture(e.s, .thread_local);
                    if (rounds) try w.stretch(&rd, part[0], part[1]) else try w.stretch(&dr, part[0], part[1]);
                    if (!graph) continue;
                    var gr = try gpu.graph.endCapture(e.s);
                    defer gr.deinit();
                    x[i] = try gr.instantiate();
                }
                if (graph) {
                    for (0..2) |_| for (&x) |*one| try one.launchOn(e.s);
                    try e.s.synchronize();
                    for (&x) |*one| one.deinit();
                } else {
                    // once more without the cut: the Engram layer's post meets the gather of the layer before
                    if (rounds) try w.stretch(&rd, 0, 5) else try w.stretch(&dr, 0, 5);
                }
                try foldOutputs(&f, g[0..fold_total]);
                var n = fold_total;
                for (more) |b| {
                    try b.download(0, g[n..][0..b.len]);
                    n += b.len;
                }
                try r.expect(sh.abort == 0 and t.failed.load(.acquire) == 0 and rd.owed == null and dr.owed == null and sh.slot[@intCast(sh.seq % fold_nslot)].consumed == sh.seq, "{s}, {d} rows: abort {d}, gather {d}", .{ @tagName(arm), R, sh.abort, sh.seq });
                // a stretch's first mix and an Engram layer's have no gather before them: 5 + 3 of the two parts' ten, 8 of the whole's
                const some: usize = if (arm == .late and R >= 3) (if (graph) 8 else 16) else 0;
                try r.expect(w.owed == some, "{s}, {d} rows: {d} mixes left their coefficients, {d} should", .{ @tagName(arm), R, w.owed, some });
                walks += 1;
                owed += w.owed;
            }
            for ([_]Arm{ .fold, .late }) |arm| {
                const g = got[@backingInt(arm)];
                if (std.mem.eql(u8, got[0], g)) continue;
                try foldSame(r, @tagName(arm), R, f.rank, kind, got[0][0..fold_total], g[0..fold_total]);
                try r.expect(false, "{s}, {s}, {s}, {d} rows, rank {d}: the third pre, the tap or the head's row differs at {d}", .{ @tagName(arm), if (rounds) "round" else "pass", if (graph) "graph" else "eager", R, f.rank, std.mem.indexOfDiff(u8, got[0], g).? - fold_total });
            }
        }
    };
    r.note("{d} walks of five layers through the engine's mixes and gathers, {d} mixes' coefficients behind the next gather's stage: one set of bytes", .{ walks, owed });
    std.debug.print("GATE late bytes=ok walks={d} owed={d}\n", .{ walks, owed });
}

/// The main stream reads `bytes` from `at` on, as fast as it can, and ends when it has them.
fn foldRead(e: *const Env, at: u64, bytes: u64) !void {
    var span: ops_mod.Prefetch = .{ .n = 1 }; // (mode 0: every byte, plain loads; no pacing)
    span.ptr[0] = at;
    span.bytes[0] = bytes;
    var a: gpu.Args = .{};
    a.add(span);
    a.add(@as(c_longlong, 0));
    a.add(@as(c_longlong, 0));
    try gpu.launch.launch(e.o.l2_prefetch orelse return error.NoL2Prefetch, .{ .grid = .{ .x = 40 }, .block = .{ .x = 256 } }, e.s, &a);
}

/// us from `done` published to three ends, the fold and the input row alone, replayed: the input row written; then the
/// first 4 MiB behind the mixing weights read by the main stream, as the next kernels would; then the site's other
/// weights. 40 sites a graph, each with its own weights and the prefetch a round forks there (8 MiB behind attention, 16
/// behind the experts, the mixing weights first; `row` leaves those out and its coefficients read them in the next gap,
/// against that prefetch), and 24 MiB of other reads before the next site. The delays are the pair's (a gather seen by
/// the proxy to its done, medians of 2026-12-24: the rank that waited less, then the other). `fold_b` is the fold
/// captured again: the noise.
fn collFoldTimes(r: *Receipt, e: *const Env) !void {
    const SignalK = gpu.Kernel("coll.bulk_signal", extern struct { ready: u64, sequence: u64 });
    const signal = try SignalK.bind(e.kit, &.{});
    var set = try gpu.aot.Set.fromKit(e.gpa, e.kit);
    defer set.deinit();
    var f = try Fold.init(e, &set);
    defer f.deinit();
    const region = 16 << 20;
    var w = try gpu.DeviceBuffer.alloc(e.d, fold_timed * region);
    defer w.free();
    try w.fill32(0x3c23d70a, null); // 0.01
    var other = try gpu.DeviceBuffer.alloc(e.d, 2 * (24 << 20));
    defer other.free();
    try other.fill8(1, null);
    var sig = try gpu.HostBuffer.allocFlags(e.d, fold_timed * marks * 64, .{ .mapped = true, .coherent = true });
    defer sig.free();
    const sig_dev = try sig.device();
    const sh = f.shared();
    const passes = 24;
    const cells = [_]struct { usize, [2]u64 }{ .{ 2, .{ 21, 29 } }, .{ 3, .{ 26, 34 } }, .{ 4, .{ 34, 43 } }, .{ 5, .{ 43, 54 } }, .{ 6, .{ 56, 69 } }, .{ 8, .{ 86, 101 } }, .{ 12, .{ 130, 143 } } };
    const arms = [_]Fold.Form{ .one, .row, .one };
    const fn_bytes = 24 * fold_wide * 4;
    for (cells) |cell| {
        const R = cell[0];
        var v = try FoldHost.make(e.gpa, .plain, R, 0, R);
        defer v.free(e.gpa);
        try v.load(&f);
        f.reset();
        var x: [arms.len]gpu.graph.Exec = undefined;
        for (&x, arms) |*ex, form| {
            try gpu.graph.beginCapture(e.s, .thread_local);
            for (0..fold_timed) |i| {
                const at = w.ptr + i * region;
                const budget: u64 = if (i % 2 == 0) region / 2 else region;
                const skip: u64 = if (form == .row) fn_bytes else 0;
                var warm: ops_mod.Prefetch = .{ .n = 1 };
                warm.ptr[0] = at + skip;
                warm.bytes[0] = budget - skip;
                try f.site(form, R, at, warm, i % 2 == 1);
                const near = 4 << 20;
                for ([marks][2]u64{ .{ 0, 0 }, .{ fn_bytes, near }, .{ fn_bytes + near, budget - fn_bytes - near } }, 0..) |span, k| {
                    if (span[1] > 0) try foldRead(e, at + span[0], span[1]);
                    try signal.launch(e.s, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, .{ .ready = sig_dev + (i * marks + k) * 64, .sequence = 1 });
                }
                var rest: ops_mod.Prefetch = .{ .n = 1 };
                rest.ptr[0] = other.ptr + (i & 1) * (24 << 20);
                rest.bytes[0] = 24 << 20;
                try e.o.l2Prefetch(e.s, rest);
            }
            try f.settle();
            try e.s.wait(f.join);
            var g = try gpu.graph.endCapture(e.s);
            defer g.deinit();
            ex.* = try g.instantiate();
        }
        defer for (&x) |*ex| ex.deinit();
        var peer: FoldPeer = .{ .shared = sh, .rx = f.slab.bytes[Fold.rx_off..], .blocks = v.peer, .stride = R * fold_d * 4, .signals = sig.slice(u64) };
        try peer.start();
        defer peer.end();
        for (cell[1], 0..) |delay, late| {
            peer.delay.store(delay * 1000, .monotonic);
            var us: [marks][2][arms.len][passes / 2]f64 = undefined; // by half of the run: a launch's median over its sites
            for (0..passes + 2) |pass| for (0..arms.len) |j| {
                const i = if (pass % 2 == 0) j else arms.len - 1 - j;
                @memset(sig.bytes, 0);
                peer.first.store(sh.seq + 1, .release);
                peer.timed.store(0, .release);
                try x[i].launchOn(e.s);
                try e.s.synchronize();
                const t0 = nowNs(); // (the peer thread sees the last signal a moment after the stream has ended)
                while (peer.timed.load(.acquire) != fold_timed) try r.expect(sh.abort == 0 and nowNs() - t0 < std.time.ns_per_s, "{d} rows: a site was not timed (abort {d})", .{ R, sh.abort });
                if (pass < 2) continue; // (the first ones load code)
                const k = pass - 2;
                for (&us, &peer.us) |*u, *seen| {
                    var one = seen.*;
                    std.mem.sort(f64, &one, {}, std.sort.asc(f64));
                    u[k / (passes / 2)][i][k % (passes / 2)] = (one[fold_timed / 2 - 1] + one[fold_timed / 2]) / 2;
                }
            };
            try r.expect(sh.abort == 0, "{d} rows: abort {d}", .{ R, sh.abort });
            for (&us, [marks][]const u8{ "row", "near", "all" }) |*mark, name| {
                var m: [2][arms.len]f64 = undefined;
                for (mark, &m) |*half, *mh| for (half, mh) |*u, *o| {
                    std.mem.sort(f64, u, {}, std.sort.asc(f64));
                    o.* = (u[passes / 4 - 1] + u[passes / 4]) / 2;
                };
                std.debug.print("coll_mix time: rows {d} rank {s} delay_us {d} end {s} fold_us {d:.2} {d:.2} row_us {d:.2} {d:.2} fold_b_us {d:.2} {d:.2}\n", .{ R, if (late == 0) "later" else "earlier", delay, name, m[0][0], m[1][0], m[0][1], m[1][1], m[0][2], m[1][2] });
            }
        }
    }
    r.note("{d} cells timed", .{2 * cells.len});
    std.debug.print("GATE fold time=ok cells={d}\n", .{2 * cells.len});
}

// ---- the profile clock

fn clock(r: *Receipt, e: *const Env) !void {
    const cap: u32 = 4;
    var buf = try gpu.DeviceBuffer.alloc(e.d, (1 + 2 * cap) * 8);
    defer buf.free();
    try buf.fill8(0xEE, null);
    // long enough that the bracket (two launch-to-sync latencies, ~1-2 ms on an idle APU) is narrower than the 0.19%
    // between 99.81 MHz and a round 100 MHz (3.8 ms over 2 s)
    const wait_ns: u64 = 2000 * std.time.ns_per_ms;
    // a launch first, so the bracket below holds no first-launch cost
    try e.o.gpuClock(e.s, buf.ptr, 0, true, cap);
    try e.s.synchronize();
    const h0 = nowNs();
    try e.o.gpuClock(e.s, buf.ptr, 250, true, cap);
    try e.s.synchronize();
    const h1 = nowNs();
    while (nowNs() - h1 < wait_ns) {}
    const h2 = nowNs();
    try e.o.gpuClock(e.s, buf.ptr, 7, false, cap);
    try e.s.synchronize();
    const h3 = nowNs();
    for ([_]u32{ 8, 9, 10 }) |tag| try e.o.gpuClock(e.s, buf.ptr, tag, false, cap); // the third is past the cap
    var h: [1 + 2 * cap]u64 = undefined;
    try download(e, buf, 0, h[0..]);
    try r.expect(h[0] == cap, "count {d}, want the cap {d}", .{ h[0], cap });
    const tags = [_]u64{ 250, 7, 8, 9 };
    for (0..cap) |i| try r.expect(h[2 + 2 * i] == tags[i], "tag {d} is {d}", .{ i, h[2 + 2 * i] });
    for (1..cap) |i| try r.expect(h[1 + 2 * i] >= h[1 + 2 * (i - 1)], "clock {d} before clock {d}", .{ i, i - 1 });
    const gap = h[3] - h[1];
    const lo = h2 - h1;
    const hi = h3 - h0;
    // the scale comes from a rate in whole kHz (±5 ppm) and the two oscillators may differ by a few more: 25 ppm slack
    const slack = gap / 40_000;
    r.note("count {d} at cap {d}, tags in order, clocks non-decreasing; across a {d} ms host wait the device clock moved {d} ns; the host's bracket [{d}, {d}] ns ({d} us wide, +-{d} us for the kHz rate and oscillators; rate {d} Hz from the caps)", .{ h[0], cap, wait_ns / std.time.ns_per_ms, gap, lo, hi, (hi - lo) / std.time.ns_per_us, slack / std.time.ns_per_us, e.wall_clock_hz });
    try r.expect(gap + slack >= lo and gap <= hi + slack, "outside the bracket", .{});
    // the same ticks read as 10 ns each (a round 100 MHz): the bracket must be able to tell the two apart
    const ticks_ns: u64 = @intCast(@as(u128, gap) * e.wall_clock_hz / 100_000_000);
    const tells = ticks_ns + slack < lo or ticks_ns > hi + slack;
    r.note("; the same ticks at a round 100 MHz would read {d} ns: {s}", .{ ticks_ns, if (tells) "outside it" else "inside it (this wait cannot tell them apart)" });
    try r.expect(tells, "the wait is too short to check the rate", .{});
    try e.o.gpuClock(e.s, buf.ptr, 1, true, cap);
    try download(e, buf, 0, h[0..]);
    r.note("; reset: count {d}", .{h[0]});
    try r.expect(h[0] == 1 and h[2] == 1, "reset left count {d} tag {d}", .{ h[0], h[2] });
}

// ---- hipBLAS against FP64

const Gemm = struct { what: []const u8, rows: usize, k: usize, n: usize, xv: bool = false, w_f16: bool };

fn hipblas(r: *Receipt, e: *const Env) !void {
    var ws = try gpu.DeviceBuffer.alloc(e.d, Blas.workspace_bytes);
    defer ws.free();
    var b = try Blas.open(e.s, ws.ptr);
    defer b.close();
    const shapes = [_]Gemm{
        .{ .what = "indexer weights (prompt.zig:962)", .rows = 17, .k = 5120, .n = 32, .w_f16 = false },
        .{ .what = "indexer weights", .rows = 2048, .k = 5120, .n = 32, .w_f16 = false },
        .{ .what = "MoE gate logits (prompt.zig:1057)", .rows = 17, .k = 5120, .n = 384, .w_f16 = true },
        .{ .what = "MoE gate logits", .rows = 2048, .k = 5120, .n = 384, .w_f16 = true },
        .{ .what = "draft gate (draft.zig:632)", .rows = 17, .k = 5120, .n = 128, .w_f16 = true },
        .{ .what = "draft gate", .rows = 256, .k = 5120, .n = 128, .w_f16 = true },
        .{ .what = "confidence head xv (draft.zig:542)", .rows = 1, .k = 5376, .n = 1, .xv = true, .w_f16 = false },
        .{ .what = "confidence head xv", .rows = 64, .k = 5376, .n = 1, .xv = true, .w_f16 = false },
    };
    const u: f64 = std.math.pow(f64, 2, -24);
    for (shapes, 0..) |g, si| {
        // x: bf16 values widened (toF32's output); w: fp16 values (the gate weights) or plain fp32
        const x = try e.gpa.alloc(f32, g.rows * g.k);
        defer e.gpa.free(x);
        for (x, 0..) |*v, i| {
            const m = mix(@as(u64, si) << 48 ^ i);
            const f = (@as(f32, @floatFromInt(m >> 40)) / 16777216.0 - 0.5) * std.math.pow(f32, 2, @as(f32, @floatFromInt(@as(i32, @intCast((m >> 8) % 9)) - 4)));
            v.* = @bitCast(@as(u32, @bitCast(f)) & 0xffff0000);
        }
        const w = try e.gpa.alloc(f32, g.n * g.k);
        defer e.gpa.free(w);
        for (w, 0..) |*v, i| {
            const m = mix(@as(u64, si + 16) << 48 ^ i);
            const f = (@as(f32, @floatFromInt(m >> 40)) / 16777216.0 - 0.5) * 0.1;
            v.* = if (g.w_f16) @as(f16, @floatCast(f)) else f;
        }
        var dx = try upload(e, x);
        defer dx.free();
        var dw = try upload(e, w);
        defer dw.free();
        var d1 = try gpu.DeviceBuffer.alloc(e.d, g.rows * g.n * 4);
        defer d1.free();
        var d2 = try gpu.DeviceBuffer.alloc(e.d, g.rows * g.n * 4);
        defer d2.free();
        try d1.fill8(0xFF, null);
        try d2.fill8(0x7F, null);
        for ([_]u64{ d1.ptr, d2.ptr }) |out| {
            if (g.xv) try b.xv(dx.ptr, dw.ptr, out, g.rows, g.k) else try b.xwT(dx.ptr, dw.ptr, out, g.rows, g.k, g.n);
        }
        const got = try e.gpa.alloc(f32, g.rows * g.n);
        defer e.gpa.free(got);
        const again = try e.gpa.alloc(f32, g.rows * g.n);
        defer e.gpa.free(again);
        try download(e, d1, 0, got);
        try download(e, d2, 0, again);
        const same = std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(again));
        const gamma = @as(f64, @floatFromInt(g.k)) * u / (1 - @as(f64, @floatFromInt(g.k)) * u);
        var worst: f64 = 0; // |error| in units of u * sum |x w|
        var over: usize = 0;
        for (0..g.rows) |i| for (0..g.n) |j| {
            var acc: f64 = 0;
            var mag: f64 = 0;
            const xr = x[i * g.k ..][0..g.k];
            const wr = w[j * g.k ..][0..g.k];
            for (xr, wr) |a, c| {
                const p = @as(f64, a) * @as(f64, c);
                acc += p;
                mag += @abs(p);
            }
            const err = @abs(@as(f64, got[i * g.n + j]) - acc);
            // the reference's own rounding: k additions in fp64
            const bound = gamma * mag + @as(f64, @floatFromInt(g.k)) * std.math.pow(f64, 2, -53) * mag;
            if (!(err <= bound)) {
                if (over == 0) r.note(" {s} [{d},{d}]: {e} vs fp64 {e}, bound {e};", .{ g.what, i, j, got[i * g.n + j], acc, bound });
                over += 1;
            }
            if (mag > 0) worst = @max(worst, err / (u * mag));
        };
        r.note("{s}{s} rows {d} k {d} n {d}: worst {d:.2} u*sum|xw| (bound {d}), {d} over, rerun {s}", .{ if (si == 0) "" else "; ", g.what, g.rows, g.k, g.n, worst, g.k, over, if (same) "bit-identical" else "DIFFERENT" });
        try r.expect(over == 0 and same, "{s}", .{g.what});
    }
}

// ---- another implementation of the glue kernels, bit for bit (--cross LABEL=DIR)

/// Code objects in `dir` (raw gfx1151 ELF) holding the glue operations under their CUDA names: each operation runs
/// through the same launcher (ops.zig) on the same inputs as glue.* here, and the outputs are compared byte for byte.
/// A difference in a NaN's payload is reported; any other difference fails (one of the two is wrong: glue.* is held to
/// host references above).
const Cross = struct { e: *const Env, io: std.Io, label: []const u8, dir: []const u8 };

const CrossSet = struct {
    mods: std.ArrayList(gpu.Module) = .empty,
    metas: std.ArrayList(gpu.hsaco.CodeObject) = .empty,

    /// The function named `name` in whichever object defines it (from the objects' metadata: no failed lookup), or null.
    fn get(c: *const CrossSet, name: [:0]const u8) !?gpu.Function {
        for (c.metas.items, c.mods.items) |m, mod| if (m.find(name) != null) return try mod.function(name);
        return null;
    }
};

fn crossLoad(x: *const Cross, a: std.mem.Allocator) !CrossSet {
    var set: CrossSet = .{};
    var d = try std.Io.Dir.cwd().openDir(x.io, x.dir, .{ .iterate = true });
    defer d.close(x.io);
    var it = d.iterate();
    while (try it.next(x.io)) |ent| {
        if (!std.mem.endsWith(u8, ent.name, ".hsaco")) continue;
        const bytes = try d.readFileAllocOptions(x.io, ent.name, a, .limited(1 << 28), .@"16", null);
        try set.metas.append(a, try gpu.hsaco.parse(a, bytes));
        try set.mods.append(a, try gpu.Module.load(x.e.d, bytes));
    }
    return set;
}

/// How two outputs differ: bytes outside NaN payloads, and elements that are NaN in both but with other bits.
const Diff = struct { other: usize = 0, nan_payload: usize = 0, first: ?usize = null };

fn diffWords(comptime T: type, a: []const T, b: []const T, comptime isNan: fn (T) bool) Diff {
    var d: Diff = .{};
    for (a, b, 0..) |x, y, i| if (x != y) {
        if (isNan(x) and isNan(y)) {
            d.nan_payload += 1;
        } else {
            d.other += 1;
            if (d.first == null) d.first = i;
        }
    };
    return d;
}

fn never8(_: u8) bool {
    return false;
}

fn never32(_: u32) bool {
    return false;
}

fn noteDiff(r: *Receipt, label: []const u8, what: []const u8, n: usize, d: Diff) void {
    if (d.other == 0 and d.nan_payload == 0) return r.note(" {s} identical ({d});", .{ what, n });
    if (d.other == 0) return r.note(" {s} identical but for {d} NaN payloads ({d});", .{ what, d.nan_payload, n });
    r.note(" {s}: {d} of {d} differ from {s}, first at {d};", .{ what, d.other, n, label, d.first.? });
}

fn crossCheck(r: *Receipt, x: *const Cross) !void {
    const e = x.e;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var set = try crossLoad(x, a);
    defer for (set.mods.items) |*m| m.unload();
    // these objects are not the kit's: strict mode's launch check would refuse them
    const saved = gpu.launch.before;
    gpu.launch.before = null;
    defer gpu.launch.before = saved;
    var other = e.o;
    var missing: usize = 0;
    var bad: usize = 0;
    r.note("{d} objects from {s}:", .{ set.mods.items.len, x.dir });

    // the casts: every bf16 and fp16 pattern
    const bits = try a.alloc(u16, 65536);
    for (bits, 0..) |*v, i| v.* = @intCast(i);
    var din = try upload(e, bits);
    defer din.free();
    var d1 = try gpu.DeviceBuffer.alloc(e.d, 65536 * 4);
    defer d1.free();
    var d2 = try gpu.DeviceBuffer.alloc(e.d, 65536 * 4);
    defer d2.free();
    const o1 = try a.alloc(u32, 65536);
    const o2 = try a.alloc(u32, 65536);
    for ([_]struct { [:0]const u8, []const u8, bool }{ .{ "tf_bf16_to_f32_kernel", "bf16_to_f32", false }, .{ "tf_ds_f16_to_f32_kernel", "f16_to_f32", true } }) |c| {
        const f = try set.get(c[0]) orelse {
            r.note(" {s} absent;", .{c[1]});
            missing += 1;
            continue;
        };
        if (c[2]) {
            other.f16_to_f32 = f;
            try e.o.f16ToF32(e.s, din.ptr, d1.ptr, 65536);
            try other.f16ToF32(e.s, din.ptr, d2.ptr, 65536);
        } else {
            other.to_f32 = f;
            try e.o.toF32(e.s, din.ptr, d1.ptr, 65536);
            try other.toF32(e.s, din.ptr, d2.ptr, 65536);
        }
        try download(e, d1, 0, o1);
        try download(e, d2, 0, o2);
        const d = diffWords(u32, o1, o2, isNan32);
        noteDiff(r, x.label, c[1], 65536, d);
        if (d.other > 0) bad += 1;
    }

    // the rank-ordered add: add2_bf16's 4.2M pairs
    if (try set.get("tf_ds_add2_bf16_kernel")) |f| {
        other.add2_bf16 = f;
        var g0: std.ArrayList(u32) = .empty;
        var g1: std.ArrayList(u32) = .empty;
        try add2Inputs(a, &g0, &g1);
        const n = g0.items.len;
        var dg0 = try upload(e, g0.items);
        defer dg0.free();
        var dg1 = try upload(e, g1.items);
        defer dg1.free();
        var y1 = try gpu.DeviceBuffer.alloc(e.d, n * 2);
        defer y1.free();
        var y2 = try gpu.DeviceBuffer.alloc(e.d, n * 2);
        defer y2.free();
        try e.o.add2Bf16(e.s, dg0.ptr, dg1.ptr, y1.ptr, n);
        try other.add2Bf16(e.s, dg0.ptr, dg1.ptr, y2.ptr, n);
        const h1 = try a.alloc(u16, n);
        const h2 = try a.alloc(u16, n);
        try download(e, y1, 0, h1);
        try download(e, y2, 0, h2);
        const d = diffWords(u16, h1, h2, isNan16);
        noteDiff(r, x.label, "add2_bf16", n, d);
        if (d.other > 0) bad += 1;
    } else {
        r.note(" add2_bf16 absent;", .{});
        missing += 1;
    }

    // the row movers: one aligned and one unaligned call each, every byte of the destination compared
    const src = try pattern(a, 1 << 20, 71);
    var dsrc = try upload(e, src);
    defer dsrc.free();
    const dst0 = try pattern(a, 1 << 20, 73);
    var y1 = try upload(e, dst0);
    defer y1.free();
    var y2 = try upload(e, dst0);
    defer y2.free();
    const b1 = try a.alloc(u8, 1 << 20);
    const b2 = try a.alloc(u8, 1 << 20);
    const idx = try distinct(a, 256, 64, 79);
    var didx = try upload(e, idx);
    defer didx.free();
    var flags = try gpu.DeviceBuffer.alloc(e.d, 8);
    defer flags.free();
    const movers = [_]struct { [:0]const u8, []const u8 }{
        .{ "tf_ds_scatter_rows_kernel", "scatter_rows" }, .{ "tf_gather_rows_kernel", "gather_rows" },
        .{ "tf_ds_copy_rows16_kernel", "copy_rows16" },   .{ "tf_strided_copy_kernel", "strided_copy" },
    };
    for (movers, 0..) |m, mi| {
        const f = try set.get(m[0]) orelse {
            r.note(" {s} absent;", .{m[1]});
            missing += 1;
            continue;
        };
        for ([_]bool{ true, false }) |aligned| {
            try y1.upload(0, dst0);
            try y2.upload(0, dst0);
            try flags.fill8(0, null);
            const so: u64 = if (aligned) 0 else 3;
            const do: u64 = if (aligned) 0 else 5;
            const bytes: usize = if (aligned) 1024 else 999;
            const ld: usize = if (aligned) 1024 else 1003;
            inline for (.{ false, true }) |second| {
                const o = if (second) &other else &e.o;
                const y = if (second) y2.ptr else y1.ptr;
                switch (mi) {
                    0 => {
                        other.scatter = f;
                        try o.scatterRows(e.s, dsrc.ptr + so, ld, didx.ptr, y + do, ld, bytes, 64);
                    },
                    1 => {
                        other.gather = f;
                        try o.gatherRows(e.s, dsrc.ptr + so, 900, didx.ptr, y + do, bytes, 64, flags.ptr + @as(u64, if (second) 4 else 0));
                    },
                    2 => {
                        other.copy16 = f;
                        if (aligned) try o.copyRows(e.s, dsrc.ptr, 2048, y, 1024 + 512, 1024, 300);
                    },
                    else => {
                        other.strided = f;
                        if (!aligned) try o.copyRows(e.s, dsrc.ptr + 1, 1001, y + 2, 1013, 999, 300);
                    },
                }
            }
            try download(e, y1, 0, b1);
            try download(e, y2, 0, b2);
            var fl: [2]u32 = undefined;
            try download(e, flags, 0, fl[0..]);
            var d = diffWords(u8, b1, b2, never8);
            if (fl[0] != fl[1]) d.other += 1;
            if ((mi == 2 and !aligned) or (mi == 3 and aligned)) continue; // one path each through copyRows
            noteDiff(r, x.label, m[1], b1.len, d);
            if (d.other > 0) bad += 1;
        }
    }

    // argmax: the designed rows at the vocabulary's width and at 1,025
    if (try set.get("tf_ds_argmax_rows_kernel")) |f| {
        other.argmax_rows = f;
        const nan = std.math.nan(f32);
        for ([_]usize{ 129280, 1025 }) |n| {
            const rows: usize = 8;
            const xs = try a.alloc(f32, rows * n);
            for (xs, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i64, @intCast(mix(i + n * 7) % 2_000_001)) - 1_000_000)) / 64.0;
            xs[1 * n + n / 7] = 1e9;
            xs[1 * n + n - 1] = 1e9;
            xs[2 * n] = nan;
            xs[3 * n + n / 2] = nan;
            @memset(xs[4 * n ..][0..n], -std.math.inf(f32));
            @memset(xs[5 * n ..][0..n], nan);
            @memset(xs[6 * n ..][0..n], 3.5);
            var dx = try upload(e, xs);
            defer dx.free();
            var z1 = try gpu.DeviceBuffer.alloc(e.d, rows * 4);
            defer z1.free();
            var z2 = try gpu.DeviceBuffer.alloc(e.d, rows * 4);
            defer z2.free();
            try e.o.argmaxRows(e.s, dx.ptr, n, n, rows, z1.ptr);
            try other.argmaxRows(e.s, dx.ptr, n, n, rows, z2.ptr);
            var t1: [8]u32 = undefined;
            var t2: [8]u32 = undefined;
            try download(e, z1, 0, t1[0..]);
            try download(e, z2, 0, t2[0..]);
            const d = diffWords(u32, &t1, &t2, never32);
            noteDiff(r, x.label, if (n == 1025) "argmax_rows n 1025" else "argmax_rows n 129280", rows, d);
            if (d.other > 0) bad += 1;
        }
    } else {
        r.note(" argmax_rows absent;", .{});
        missing += 1;
    }
    r.note(" {d} absent", .{missing});
    try r.expect(bad == 0, "{d} operations disagree with glue.* outside NaN payloads", .{bad});
}

/// w-exl3's EXL3 kernels bound as the model binds them (hip_load.exl3Prefill / exl3Linear / exl3Experts: every kit entry
/// of those ids with the family's parameter list, AbiMismatch otherwise), and every specialization the TP2 checkpoint
/// reaches present (ADAPTER section 10: unpack and glinear k2 {8, 10, 12, 16}, glinear at 4 and 8 warps; grouped_mma,
/// grouped_rows and grouped_cp epilogues 1 and 2 for the K2 ranges (8, 8) and (2, 10)). The kernels' arithmetic is
/// graded on real tensors by w-exl3's harness (contract per numerics.json); this checks the binding.
fn exl3Bindings(r: *Receipt, e: *const Env) !void {
    const cb = 2;
    var pf = try hip_load.exl3Prefill(e.kit);
    defer pf.unload();
    var lg = try hip_load.exl3Linear(e.kit, .off);
    defer lg.unload();
    _ = try hip_load.exl3Linear(e.kit, .r); // TF_DS_DENSE_KERNEL's forms
    _ = try hip_load.exl3Linear(e.kit, .rp);
    _ = try hip_load.exl3Linear(e.kit, .rows);
    var xk = try hip_load.exl3Experts(e.kit);
    defer xk.unload();
    var missing: usize = 0;
    for ([_]usize{ 8, 10, 12, 16 }) |k2| {
        if (pf.unpack[k2][cb] == null) missing += 1;
        for (lg.glinear[k2][cb]) |g| if (g == null) {
            missing += 1;
        };
    }
    for ([_]usize{ 0, 1 }) |rg| {
        if (xk.mma[rg] == null) missing += 1;
        if (xk.rows[rg] == null) missing += 1;
        for (xk.cp[rg]) |c| if (c == null) {
            missing += 1;
        };
    }
    var n_entries: usize = 0;
    for (e.kit.entries) |entry| n_entries += @intFromBool(std.mem.startsWith(u8, entry.k.id, "exl3."));
    r.note("{d} exl3 kit entries bound with the family's parameter lists; {d} of the 29 TP2 specializations missing", .{ n_entries, missing });
    try r.expect(missing == 0, "exl3 specializations missing: {d}", .{missing});
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.arena.allocator(); // everything here lives until exit
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    var kit_dir: ?[]const u8 = null;
    var receipt_path: ?[]const u8 = null;
    var only: ?[]const u8 = null;
    var crosses: std.ArrayList([]const u8) = .empty;
    var i: usize = 1;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--kit")) kit_dir = args[i + 1];
        if (std.mem.eql(u8, args[i], "--receipt")) receipt_path = args[i + 1];
        if (std.mem.eql(u8, args[i], "--only")) only = args[i + 1];
        if (std.mem.eql(u8, args[i], "--cross")) try crosses.append(gpa, args[i + 1]);
    }
    if (kit_dir == null) {
        std.debug.print("usage: tf-dsv41-hip-glue-test --kit DIR [--receipt PATH] [--only CHECK] [--cross LABEL=DIR]...\n", .{});
        return 2;
    }
    var d = try gpu.Driver.open();
    defer d.close();
    var ctx = try gpu.Context.init(&d, 0);
    defer ctx.deinit();
    const caps = try ctx.caps();
    // the serve kit's native half (glue.hip + aux.hip), every kernel bound with the family's parameter lists
    const kit = try gpu.Kit.open(gpa, io, &d, kit_dir.?, caps.archName(), .{ .profile = true, .drafts = true });
    defer kit.deinit();
    var s = try gpu.Stream.init(&d, true);
    defer s.deinit();
    var o = try hip_load.ops(kit, caps.wall_clock_hz);
    defer o.unload();
    var x = try hip_load.exact(kit);
    defer x.unload();
    std.debug.print("kit {s}: {d} objects, {d} kernels, manifest sha256 {s}, strict {}; every helper bound\n", .{ kit_dir.?, kit.m.objects.len, kit.m.kernels.len, &kit.manifest_sha256, kit.strict });
    const env: Env = .{ .gpa = std.heap.page_allocator, .d = &d, .s = s, .kit = kit, .o = o, .wall_clock_hz = caps.wall_clock_hz };
    var r: Receipt = .{ .gpa = gpa, .only = only };
    try r.run("bf16_to_f32", bf16ToF32, &env);
    try r.run("f16_to_f32", f16ToF32, &env);
    try r.run("add2_bf16", add2Bf16, &env);
    try r.run("scatter_rows", scatterRows, &env);
    try r.run("gather_rows", gatherRows, &env);
    try r.run("copy_rows_strided_copy", copyRows, &env);
    try r.run("argmax_rows", argmaxRows, &env);
    try r.run("head_argmax", headArgmax, &env);
    try r.run("head_sample", headSample, &env);
    try r.run("markov_race", markovRace, &env);
    try r.run("short_vocab", shortVocab, &env);
    try r.run("draft_conf", draftConf, &env);
    try r.run("index_tiles", indexTiles, &env);
    try r.run("key_split", keySplit, &env);
    try r.run("coll_fold", collFold, &env);
    try r.run("coll_late", collLate, &env);
    // (times, no check of any kernel: only when asked for)
    if (only) |one| if (std.mem.eql(u8, one, "coll_fold_times")) try r.run("coll_fold_times", collFoldTimes, &env);
    try r.run("clock", clock, &env);
    try r.run("hipblas_fp64", hipblas, &env);
    try r.run("exl3_bindings", exl3Bindings, &env);
    for (crosses.items) |spec| {
        const eq = std.mem.indexOfScalar(u8, spec, '=') orelse return error.BadCross; // --cross LABEL=DIR
        const cx: Cross = .{ .e = &env, .io = io, .label = spec[0..eq], .dir = spec[eq + 1 ..] };
        try r.run(try std.fmt.allocPrint(gpa, "cross_{s}", .{cx.label}), crossCheck, &cx);
    }
    // strict mode counted every launch: the glue kernels each ran
    var unlaunched: usize = 0;
    for (kit.entries, 0..) |entry, j| {
        if (kit.strict and only == null and std.mem.startsWith(u8, entry.k.id, "glue.") and kit.launches(@intCast(j)) == 0) {
            std.debug.print("never launched: {s}\n", .{entry.k.id});
            unlaunched += 1;
        }
    }
    std.debug.print("{d} passed, {d} failed; glue kernels never launched: {d}\n", .{ r.passed, r.failed, unlaunched });
    if (receipt_path) |p| {
        const text = try std.fmt.allocPrint(gpa, "{{\n  \"receipt\": \"tf-dsv41-hip-glue-test\",\n  \"schema\": 1,\n  \"arch\": \"{s}\",\n  \"kit\": \"{s}\",\n  \"kit_manifest_sha256\": \"{s}\",\n  \"strict\": {},\n  \"wall_clock_hz\": {d},\n  \"glue_never_launched\": {d},\n  \"passed\": {d},\n  \"failed\": {d},\n  \"checks\": [\n{s}\n  ]\n}}\n", .{ caps.archName(), kit_dir.?, &kit.manifest_sha256, kit.strict, caps.wall_clock_hz, unlaunched, r.passed, r.failed, r.checks.items });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = text });
    }
    return if (r.failed == 0 and r.passed > 0 and unlaunched == 0) 0 else 1;
}
