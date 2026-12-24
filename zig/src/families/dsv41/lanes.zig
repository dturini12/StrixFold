//! DeepSeek-V4.1-Flash behind TensorFold 1.0's lane core (core/lanes): the round loop picks each round's streams and
//! windows and keeps the accepted rows; this backend runs them on the port's model (model.zig) with the served lane's
//! arithmetic. Each stream has a pool slot (its window rings, positional stores and drafter rings) and an extent of
//! the shared compressed plane (first fit, chunk-aligned, as large as its prompt, its budget and a round's rows), and
//! its ids by position on both ranks (Engram's n-grams). verify is one round over every window (round.zig) with each
//! row drawn by the served sampler (sampling.zig) at its keyed position, and the drafting streams' window rows
//! absorbed into their drafter rings at once (the served eager absorb: the rows past the kept ones sit where the
//! drafter never reads, and the next window writes over them); draft is one batched drafter pass (draft.zig) for
//! every stream asked, the drafts held for the next round with their confidences, whose sigmoids are each draft's
//! chance of landing once the earlier ones did (probabilities: their running products, the chance that a draft and
//! every earlier one land; the round loop's allocation trims the windows by them). The caches are
//! positional, so keep only checks that a path is a prefix. Rank 0 runs the core; before each primitive it sends rank
//! 1 the primitive's inputs over the ranks' link, and rank 1 (follow) runs the same primitive: both ranks issue the
//! same kernels and collectives in the same order. The drafted reply is the serial one: every row is drawn with its
//! stream's key at its own position, whatever the round's composition.
const std = @import("std");
const lanes = @import("lanes");
const model = @import("model.zig");
const coll_mod = @import("coll.zig");
const round = @import("round.zig");
const draft = @import("draft.zig");
const short_vocab = @import("short_vocab.zig");
const sampling = @import("sampling.zig");
const link = @import("link.zig");
const disk_mod = @import("disk.zig");
const pair_exit = @import("pair_exit.zig");
const pd = @import("core").prompt_disk;
const image_key = lanes.image_key;
const fill_spans = @import("fill_spans.zig");
const Span = @import("prompt.zig").Span;
const gpu = @import("gpu");
/// The vision tower's type (vision.zig: CUDA's vit.zig, HIP's vit_hip.zig); an empty type in a build without one.
pub const VisionTower = if (gpu.features.vision) @import("vision.zig").Vision else opaque {};
const Encoder = @import("encoder.zig").Encoder;

const be = lanes.backend;
const grammar = lanes.grammar;
const Model = model.Model;
const max_streams = model.max_streams;
const max_rows = round.max_rows;

/// A window of the pending row and the drafter's block: the widest one the gates checked row for row.
pub const window_rows = 6;

/// That window with a copied tail behind the whole block (TF_LANES_COPY_TAIL): a stream's widest.
pub const tail_window_rows = window_rows + lanes.copy_tail.most;

/// The rows a verify window may hold with `held` of the drafter's drafts in it.
fn windowRowsCap(held: usize) usize {
    return if (held == lanes.copy_tail.after) tail_window_rows else window_rows;
}

test "a window past the drafter's block needs the whole block held; the rings keep the window before a state inside it" {
    for (0..5) |held| try std.testing.expectEqual(@as(usize, 6), windowRowsCap(held));
    try std.testing.expectEqual(@as(usize, 11), windowRowsCap(5));
    // snapSave: rows start .. start + R - 1 written, a state at `at` > start still reads the cfg.window rows before it,
    // from rings of window + ring_extra (the target's and the drafter's), its last group from raw_rows
    const p = @import("prompt.zig");
    for ([_]usize{ p.ring_extra, draft.ring_extra }) |extra| try std.testing.expect(tail_window_rows <= extra + 1);
    try std.testing.expect(tail_window_rows <= p.raw_rows and tail_window_rows <= model.reply_rows);
}

/// The image rows a fill_images frame carries at most.
pub const image_piece = 32 << 10;

/// A request's image span rows, all its pictures together.
pub fn spanRows(images: []const lanes.stream.Image) usize {
    var n: usize = 0;
    for (images) |img| n += img.tokens;
    return n;
}

/// Whether a request's image rows fit what both ranks reserved (`cap`: model.Model.imageRowsCap; none: any).
pub fn imageRowsFit(cap: ?usize, rows: usize) bool {
    return rows <= (cap orelse return true);
}

test "a request's image rows are capped at the rows both HIP ranks reserved" {
    const Image = lanes.stream.Image;
    const two = [_]Image{ .{ .at = 0, .tokens = 2048, .bytes = "" }, .{ .at = 4096, .tokens = 2048, .bytes = "" } };
    const over = [_]Image{ .{ .at = 0, .tokens = 2048, .bytes = "" }, .{ .at = 4096, .tokens = 2049, .bytes = "" } };
    try std.testing.expectEqual(@as(usize, 4096), spanRows(&two));
    try std.testing.expect(imageRowsFit(4096, spanRows(&two)) and imageRowsFit(4096, 0));
    try std.testing.expect(!imageRowsFit(4096, spanRows(&over)));
    try std.testing.expect(imageRowsFit(32768, 32768) and !imageRowsFit(32768, 32769));
    try std.testing.expect(imageRowsFit(null, spanRows(&over)) and imageRowsFit(null, 1 << 20));
}

/// Empties rank 1's host copy of a prompt's image rows: kept up to `keep` bytes (the default cap's), freed past it.
fn dropImageRows(gpa: std.mem.Allocator, rows: *std.ArrayList(u8), keep: usize) void {
    if (rows.capacity > keep) rows.clearAndFree(gpa) else rows.clearRetainingCapacity();
}

test "rank 1 keeps a default-size image buffer and frees a larger one" {
    const gpa = std.testing.allocator;
    var rows: std.ArrayList(u8) = .empty;
    defer rows.deinit(gpa);
    try rows.ensureTotalCapacityPrecise(gpa, 8);
    try rows.appendSlice(gpa, "abcdefgh");
    dropImageRows(gpa, &rows, 8);
    try std.testing.expect(rows.items.len == 0 and rows.capacity == 8);
    try rows.ensureTotalCapacityPrecise(gpa, 9);
    try rows.appendSlice(gpa, "abcdefghi");
    dropImageRows(gpa, &rows, 8);
    try std.testing.expect(rows.items.len == 0 and rows.capacity == 0);
}

/// A gate's diagnostic (the tools' --logits-sha 1): each prompt's logits' sha256 and rows on stderr.
pub var logits_sha = false;
/// The most prompt plus max_tokens tokens a request may hold in a pool of `pool` positions: a stream's extent is the
/// request's tokens, a round's rows and two more, rounded up to whole prompt chunks, and must fit the pool.
pub fn usableContext(pool: usize, round_rows: usize) usize {
    return (pool / model.chunk_rows * model.chunk_rows) -| (round_rows + 2);
}

test "the usable context is the largest request whose extent fits the pool" {
    try std.testing.expectEqual(@as(usize, 8174), usableContext(8192, 16));
    try std.testing.expectEqual(@as(usize, 8174), usableContext(10000, 16));
    for ([_]usize{ 8192, 10000, 16384, 65487 }) |pool| {
        const u = usableContext(pool, 16);
        try std.testing.expect(std.mem.alignForward(usize, u + 16 + 2, model.chunk_rows) <= pool);
        try std.testing.expect(std.mem.alignForward(usize, u + 1 + 16 + 2, model.chunk_rows) > pool);
    }
}

/// TF_DS_TRACE_ROUNDS (rank 0): one stderr line a verify window: the stream's cache length, its rows, their ids (the
/// pending token, then the drafts) and the tokens drawn for them; at 2 also each row's two best tokens and logits
/// (the round's logits fetched to the host: a diagnostic, slower).
pub var trace_rounds: u8 = 0;

/// TF_DS_ROUND_LOGITS_SHA (rank 0): a line a verify window, each row's sha256 of its full fp32 logits (roundShaLine).
pub var round_sha = false;

/// The logits a verify round holds on the host for the trace and the digests: none, a greedy round's, the sampled ones.
const Traced = enum { none, fetch, sampled };

/// A round's Traced: with neither trace_rounds >= 2 nor round_sha nothing beyond what the draws read (as before).
fn tracedSource(greedy: bool) Traced {
    if (trace_rounds < 2 and !round_sha) return .none;
    return if (greedy) .fetch else .sampled;
}

/// The longest round_sha line: its keys, then one quoted 64-hex digest a row of a window.
const round_sha_line_max = 160 + tail_window_rows * 68;

/// round_sha's line for the window of rows row0 .. row0 + n of a round's logits (V fp32 a row), without a newline.
fn roundShaLine(buf: []u8, seq: u64, nround: u64, at: u64, traced: []const f32, row0: usize, n: usize, V: usize) ![]u8 {
    const rows = traced[row0 * V ..][0 .. n * V];
    var w: std.Io.Writer = .fixed(buf);
    try w.print("{{\"round_logits\": {d}, \"round\": {d}, \"at\": {d}, \"rows\": {d}, \"sha256\": [", .{ seq, nround, at, n });
    for (0..n) |r| {
        var dg: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(rows[r * V ..][0..V]), &dg, .{});
        try w.print("{s}\"{s}\"", .{ if (r == 0) "" else ", ", &std.fmt.bytesToHex(dg, .lower) });
    }
    try w.writeAll("]}");
    return w.buffered();
}

/// A row's two best tokens and their logits (the first wins ties, as the device argmax).
fn topTwo(row: []const f32) [2]struct { u32, f32 } {
    var best: [2]struct { u32, f32 } = .{ .{ 0, -std.math.inf(f32) }, .{ 0, -std.math.inf(f32) } };
    for (row, 0..) |v, i| {
        if (v > best[0][1]) {
            best[1] = best[0];
            best[0] = .{ @intCast(i), v };
        } else if (v > best[1][1]) best[1] = .{ @intCast(i), v };
    }
    return best;
}

/// A gate's dump (the tools' --logits-dump DIR): each prompt's logits (its row len - 1) as raw little-endian f32 in
/// DIR/<name>.f32 and a JSON beside it (DIR/<name>.json: rows, columns, vocab_size, sha256, the top two ids and logits).
pub var logits_dump: ?[]const u8 = null;

/// Rank 0's primitives to rank 1 (kind u8, step u64, fields little-endian); 10-15 are sf-disk's, sent with " disk=1".
pub const Kind = enum(u8) { fill_begin = 1, fill_chunk = 2, verify = 3, pass = 4, snap_save = 5, snap_restore = 6, snap_drop = 7, fill_images = 8, done = 9, disk_sync = 10, disk_save = 11, disk_drop = 12, disk_load = 13, disk_outcome = 14, disk_rows = 15, fill_pause = 16, fill_end = 17, fill_resume = 18 };

/// A frame being written.
pub const Wire = struct {
    buf: std.ArrayList(u8) = .empty,

    pub fn begin(w: *Wire, gpa: std.mem.Allocator, kind: Kind, step: u64) !void {
        w.buf.clearRetainingCapacity();
        try w.int(gpa, u8, @backingInt(kind));
        try w.int(gpa, u64, step);
    }

    pub fn int(w: *Wire, gpa: std.mem.Allocator, comptime T: type, v: T) !void {
        var b: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &b, v, .little);
        try w.buf.appendSlice(gpa, &b);
    }

    pub fn key(w: *Wire, gpa: std.mem.Allocator, k: pd.Key) !void {
        try w.buf.appendSlice(gpa, &k);
    }

    pub fn ids(w: *Wire, gpa: std.mem.Allocator, v: []const i32) !void {
        try w.int(gpa, u32, @intCast(v.len));
        try w.buf.ensureUnusedCapacity(gpa, v.len * 4);
        for (v) |x| try w.int(gpa, i32, x);
    }

    pub fn deinit(w: *Wire, gpa: std.mem.Allocator) void {
        w.buf.deinit(gpa);
    }
};

/// A frame being read.
pub const Reader = struct {
    b: []const u8,
    at: usize = 0,

    pub fn int(r: *Reader, comptime T: type) !T {
        const n = @sizeOf(T);
        if (r.at + n > r.b.len) return error.ShortFrame;
        const v = std.mem.readInt(T, r.b[r.at..][0..n], .little);
        r.at += n;
        return v;
    }

    /// Every byte of the frame was read (else BadFrame: a frame with more fields than this build reads, a mixed pair).
    pub fn end(r: *const Reader) !void {
        if (r.at != r.b.len) return error.BadFrame;
    }

    pub fn key(r: *Reader) !pd.Key {
        if (r.at + 32 > r.b.len) return error.ShortFrame;
        const k = r.b[r.at..][0..32].*;
        r.at += 32;
        return k;
    }

    /// A count and that many keys, the rest of the frame (BadFrame before any allocation if its bytes do not hold them)
    pub fn keys(r: *Reader, gpa: std.mem.Allocator) ![]pd.Key {
        const n = try r.int(u32);
        if (r.b.len - r.at != @as(u64, n) * @sizeOf(pd.Key)) return error.BadFrame;
        const out = try gpa.alloc(pd.Key, n);
        for (out) |*k| k.* = try r.key();
        return out;
    }

    /// The frame's bytes after those read.
    pub fn rest(r: *Reader) []const u8 {
        const b = r.b[r.at..];
        r.at = r.b.len;
        return b;
    }

    /// A list of ids written by Wire.ids, into `out` (replacing it; BadFrame before resizing if the frame is short).
    pub fn ids(r: *Reader, gpa: std.mem.Allocator, out: *std.ArrayList(i32)) !void {
        const n = try r.int(u32);
        if (r.b.len - r.at < @as(u64, n) * @sizeOf(i32)) return error.BadFrame;
        try out.resize(gpa, n);
        for (out.items) |*x| x.* = try r.int(i32);
    }
};

/// A window of a round as both ranks build it: its stream's slot and extent, its first position, whether its rows'
/// taps go into the drafter, its rows' ids.
pub const Win = struct { slot: usize, base: usize, end: usize, start: usize, absorb: bool, ids: []const i32 };

/// The rows of a round (round.Rows' slices point here).
pub const Built = struct {
    ids: [max_rows]i64 = undefined,
    pos: [max_rows]i64 = undefined,
    slots: [max_rows]i64 = undefined,
    bases: [max_rows]i64 = undefined,
    ends: [max_rows]i64 = undefined,
    wins: [max_streams]round.Window = undefined,
    absorb: [max_streams]bool = undefined,
    r: usize = 0,
    n: usize = 0,

    /// Each window's ids written at its positions in its slot's sequence (the rows past them dropped: the rejected
    /// rows of the last round), then the round's rows in window order.
    pub fn build(b: *Built, gpa: std.mem.Allocator, seqs: *[max_streams]std.ArrayList(i32), wins: []const Win) !round.Rows {
        if (wins.len == 0 or wins.len > max_streams) return error.BadRound;
        b.r = 0;
        b.n = wins.len;
        for (wins, 0..) |w, i| {
            if (w.slot >= max_streams or w.ids.len == 0) return error.BadRound;
            if (b.r + w.ids.len > max_rows) return error.WindowTooWide;
            const seq = &seqs[w.slot];
            if (seq.items.len < w.start) return error.SequenceGap;
            try seq.resize(gpa, w.start + w.ids.len);
            @memcpy(seq.items[w.start..], w.ids);
            for (w.ids, 0..) |id, j| {
                b.ids[b.r + j] = id;
                b.pos[b.r + j] = @intCast(w.start + j);
                b.slots[b.r + j] = @intCast(w.slot);
                b.bases[b.r + j] = @intCast(w.base);
                b.ends[b.r + j] = @intCast(w.end);
            }
            b.wins[i] = .{ .row = b.r, .n = w.ids.len, .seq = seq.items[0 .. w.start + w.ids.len] };
            b.absorb[i] = w.absorb;
            b.r += w.ids.len;
        }
        const R = b.r;
        return .{ .ids = b.ids[0..R], .pos = b.pos[0..R], .slots = b.slots[0..R], .bases = b.bases[0..R], .ends = b.ends[0..R], .windows = b.wins[0..b.n] };
    }
};

/// The first chunk-aligned extent of `size` positions in [0, cap) that overlaps none of `used`.
/// Whether [lo, hi) meets any of `used`.
fn clashes(used: []const [2]usize, lo: usize, hi: usize) bool {
    for (used) |u| if (lo < u[1] and u[0] < hi) return true;
    return false;
}

/// Whether one of the prompt cache's marks has its chunk end at `at` (each kept at the chunk end at or before it).
fn markEnds(marks: []const u32, at: usize) bool {
    for (marks) |w| if (w / model.chunk_rows * model.chunk_rows == at) return true;
    return false;
}

/// Room left past a kept state's extent while placements fit so, for its conversation's next turn to resume in place.
pub const growth_rows = 16 * model.chunk_rows;

/// The first fit of `size` clear of `live` and of kept extents ([base, at, end] each) plus growth_rows, else of their
/// extents, else of their rows.
pub fn placeSoft(gpa: std.mem.Allocator, live: []const [2]usize, kept: []const [3]usize, size: usize, cap: usize) !?usize {
    var used: std.ArrayList([2]usize) = .empty;
    defer used.deinit(gpa);
    try used.appendSlice(gpa, live);
    for (kept) |k| try used.append(gpa, .{ k[0], @max(k[2], k[0] + k[1]) + growth_rows });
    if (place(used.items, size, cap)) |b| return b;
    used.shrinkRetainingCapacity(live.len);
    for (kept) |k| try used.append(gpa, .{ k[0], @max(k[2], k[0] + k[1]) });
    if (place(used.items, size, cap)) |b| return b;
    used.shrinkRetainingCapacity(live.len);
    for (kept) |k| try used.append(gpa, .{ k[0], k[0] + k[1] });
    return place(used.items, size, cap);
}

test "a placement leaves a kept state room to grow while one fits so" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    const kept = [_][3]usize{.{ 0, 48 * c, 50 * c }}; // rows [0, 48c), its stream's extent to 50c
    try std.testing.expectEqual(@as(?usize, 50 * c + growth_rows), try placeSoft(gpa, &.{}, &kept, 4 * c, 128 * c));
    // no room past the growth: flush against the extent, as before
    try std.testing.expectEqual(@as(?usize, 50 * c), try placeSoft(gpa, &.{}, &kept, 4 * c, 50 * c + growth_rows));
}

test "a kept state's tail stays free while a placement fits elsewhere" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    const kept = [_][3]usize{.{ 0, 4 * c, 5 * c }}; // rows [0, 4c), its stream's extent to 5c
    try std.testing.expectEqual(@as(?usize, 5 * c), try placeSoft(gpa, &.{}, &kept, 4 * c, 16 * c));
    // no room clear of the tail: the rows alone are held back
    const live = [_][2]usize{.{ 9 * c, 16 * c }};
    try std.testing.expectEqual(@as(?usize, 4 * c), try placeSoft(gpa, &live, &kept, 5 * c, 16 * c));
    try std.testing.expectEqual(@as(?usize, null), try placeSoft(gpa, &live, &kept, 6 * c, 16 * c));
}

/// Whether, with an extent of `size` at `b` taken besides `used`, another extent of `size` still fits in [0, cap).
pub fn roomAfter(gpa: std.mem.Allocator, used: []const [2]usize, b: usize, size: usize, cap: usize) !bool {
    const all = try gpa.alloc([2]usize, used.len + 1);
    defer gpa.free(all);
    @memcpy(all[0..used.len], used);
    all[used.len] = .{ b, b + size };
    return place(all, size, cap) != null;
}

test "a copy that fills the pool leaves no room for another request of its size" {
    const c = model.chunk_rows;
    // three live extents of 4 chunks in a 16-chunk pool: a fourth fits, and leaves no room for a fifth
    const used = [_][2]usize{ .{ 0, 4 * c }, .{ 4 * c, 8 * c }, .{ 8 * c, 12 * c } };
    const gpa = std.testing.allocator;
    const b = place(&used, 4 * c, 16 * c).?;
    try std.testing.expectEqual(@as(usize, 12 * c), b);
    try std.testing.expect(!try roomAfter(gpa, &used, b, 4 * c, 16 * c));
    // two live extents: the third leaves room for a fourth
    const b2 = place(used[0..2], 4 * c, 16 * c).?;
    try std.testing.expect(try roomAfter(gpa, used[0..2], b2, 4 * c, 16 * c));
}

pub fn place(used: []const [2]usize, size: usize, cap: usize) ?usize {
    var base: usize = 0;
    while (base + size <= cap) {
        var clash: ?usize = null;
        for (used) |u| {
            if (base < u[1] and u[0] < base + size) clash = @max(clash orelse 0, u[1]);
        }
        const past = clash orelse return base;
        base = std.mem.alignForward(usize, past, model.chunk_rows);
    }
    return null;
}

/// A stream's draft key at `position`: its verify draw's noise over temperature * draft_temperature, else greedy.
pub fn draftKey(s: ?lanes.Sampling, position: u64) draft.SampleKey {
    const sm = s orelse return .{};
    const t = sm.temperature * sm.draft_temperature;
    if (!(sm.temperature > 0) or !(t > 0) or !std.math.isFinite(t)) return .{};
    const inv_t: f32 = @floatCast(1.0 / t);
    if (!(inv_t > 0) or !std.math.isFinite(inv_t)) return .{};
    return .{ .seed = sm.seed, .position = position, .inv_t = inv_t };
}

/// The token a row's logits draw at absolute position `position`: greedy without sampling (or at temperature 0),
/// else the served sampler with the stream's key.
pub fn draw(row: []const f32, position: u64, s: ?lanes.Sampling) !u32 {
    const sm = s orelse return @intCast(sampling.argmax(row));
    if (sm.temperature <= 0) return @intCast(sampling.argmax(row));
    const t = try sampling.sampleRow(row, position, .{ .seed = sm.seed, .temperature = sm.temperature, .top_k = sm.top_k, .top_p = sm.top_p, .min_p = sm.min_p });
    return @intCast(t);
}

/// The token a sampled round's merged candidate row draws: sampleRow's draw over the merged values and global ids.
fn drawCandidate(recv: []const u8, rows: usize, r: usize, world: usize, half: usize, want: usize, position: u64, s: ?lanes.Sampling) !u32 {
    var values: [sampling.max_candidates]f32 = undefined;
    var ids: [sampling.max_candidates]i64 = undefined;
    const n = round.mergeCandidates(recv, rows, r, world, half, want, &values, &ids);
    if (n == 0) return error.EmptyCandidates;
    const sm = s orelse return @intCast(ids[0]);
    if (sm.temperature <= 0) return @intCast(ids[0]);
    return @intCast(sampling.chooseCandidates(values[0..n], ids[0..n], position, .{ .seed = sm.seed, .temperature = sm.temperature, .top_k = sm.top_k, .top_p = sm.top_p, .min_p = sm.min_p }));
}

/// TF_DS_HEAD_ARGMAX=check: one row's candidate draw and set against the full row's reference; returns its token.
fn checkCandidateRow(recv: []const u8, rows: usize, r: usize, world: usize, half: usize, want: usize, full_row: []const f32, position: u64, s: ?lanes.Sampling) !i64 {
    var values: [sampling.max_candidates]f32 = undefined;
    var ids: [sampling.max_candidates]i64 = undefined;
    const n = round.mergeCandidates(recv, rows, r, world, half, want, &values, &ids);
    if (n == 0) return error.EmptyCandidates;
    const sm = s orelse {
        const w = sampling.argmax(full_row);
        if (ids[0] != @as(i64, @intCast(w))) {
            std.log.err("dsv41: TF_DS_HEAD_ARGMAX=check: sampled round row {d}: the candidate top is {d}, argmax on the full logits {d}", .{ r, ids[0], w });
            return error.CandidateMismatch;
        }
        return ids[0];
    };
    if (sm.temperature <= 0) {
        const w = sampling.argmax(full_row);
        if (ids[0] != @as(i64, @intCast(w))) {
            std.log.err("dsv41: TF_DS_HEAD_ARGMAX=check: sampled round row {d}: the candidate top is {d}, argmax on the full logits {d}", .{ r, ids[0], w });
            return error.CandidateMismatch;
        }
        return ids[0];
    }
    const ss: sampling.Sampling = .{ .seed = sm.seed, .temperature = sm.temperature, .top_k = sm.top_k, .top_p = sm.top_p, .min_p = sm.min_p };
    const count = @min(full_row.len, sm.top_k + sampling.margin);
    var ev: [sampling.max_candidates]f32 = undefined;
    var ei: [sampling.max_candidates]i64 = undefined;
    const ew = sampling.topCandidates(full_row, count, &ev, &ei);
    const k = @max(1, @min(sm.top_k, ew));
    for (0..k) |j| {
        if (j >= n or ids[j] != ei[j] or @as(u32, @bitCast(values[j])) != @as(u32, @bitCast(ev[j]))) {
            std.log.err("dsv41: TF_DS_HEAD_ARGMAX=check: sampled round row {d}: candidate {d} (id {d}) is not the full row's (id {d})", .{ r, j, if (j < n) ids[j] else -1, ei[j] });
            return error.CandidateMismatch;
        }
    }
    const tc = sampling.chooseCandidates(values[0..n], ids[0..n], position, ss);
    const tf = try sampling.sampleRow(full_row, position, ss);
    if (tc != tf) {
        std.log.err("dsv41: TF_DS_HEAD_ARGMAX=check: sampled round row {d}: the candidates draw {d}, the full row {d}", .{ r, tc, tf });
        return error.CandidateMismatch;
    }
    return tf;
}

/// --logits-dump: a prompt's logits row in DIR/<name>.f32 and its JSON in DIR/<name>.json (the top two among the
/// first `vocab` columns).
fn dumpLogits(io: std.Io, path: []const u8, name: []const u8, rows: usize, vocab: usize, logits: []const f32, sha: []const u8) !void {
    if (name.len == 0 or std.mem.indexOfAny(u8, name, "/\\\"") != null) return error.BadDumpName;
    const t = topTwo(logits[0..@min(vocab, logits.len)]);
    try std.Io.Dir.cwd().createDirPath(io, path);
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
    defer dir.close(io);
    var nb: [256]u8 = undefined;
    var f = try dir.createFile(io, try std.fmt.bufPrint(&nb, "{s}.f32", .{name}), .{});
    defer f.close(io);
    try f.writePositionalAll(io, std.mem.sliceAsBytes(logits), 0);
    var jb: [768]u8 = undefined;
    const text = try std.fmt.bufPrint(&jb, "{{\"name\": \"{s}\", \"rows\": {d}, \"row\": {d}, \"columns\": {d}, \"vocab_size\": {d}, \"dtype\": \"f32\", \"sha256\": \"{s}\", \"top\": [[{d}, {d}], [{d}, {d}]]}}\n", .{ name, rows, rows - 1, logits.len, vocab, sha, t[0][0], t[0][1], t[1][0], t[1][1] });
    try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nb, "{s}.json", .{name}), .data = text });
}

test "topTwo: the two largest logits, in order" {
    const ids = struct {
        fn of(b: anytype) [2]u32 {
            return .{ b[0][0], b[1][0] };
        }
    }.of;
    const b = topTwo(&.{ 0.5, 3.0, -1.0, 2.0, 1.0 });
    try std.testing.expectEqual([2]u32{ 1, 3 }, ids(b));
    try std.testing.expectEqual([2]f32{ 3.0, 2.0 }, [2]f32{ b[0][1], b[1][1] });
    try std.testing.expectEqual([2]u32{ 1, 3 }, ids(topTwo(&.{ 0.5, 3.0, 2.0, 3.0 }))); // a tie: the first is the top, the second the next
    try std.testing.expectEqual([2]u32{ 1, 2 }, ids(topTwo(&.{ 1.0, 4.0, 2.0 })));
}

test "round_sha off: no logits beyond the draws' (greedy rounds download none); on: a greedy round's, or the sampled" {
    defer {
        trace_rounds = 0;
        round_sha = false;
    }
    for ([_]u8{ 0, 1 }) |tr| {
        trace_rounds = tr;
        round_sha = false;
        try std.testing.expectEqual(Traced.none, tracedSource(true));
        try std.testing.expectEqual(Traced.none, tracedSource(false));
        round_sha = true;
        try std.testing.expectEqual(Traced.fetch, tracedSource(true));
        try std.testing.expectEqual(Traced.sampled, tracedSource(false));
    }
    // TRACE_ROUNDS=2 as before, with the digests or without
    trace_rounds = 2;
    for ([_]bool{ false, true }) |on| {
        round_sha = on;
        try std.testing.expectEqual(Traced.fetch, tracedSource(true));
        try std.testing.expectEqual(Traced.sampled, tracedSource(false));
    }
}

test "round_sha's line: its keys, then one digest a window row, each the sha256 of the row's fp32 bytes" {
    const a = std.testing.allocator;
    const V = 129280; // the served vocabulary: a row is 517,120 bytes
    // a round of two windows, as verify holds them: rows 0-1 (a greedy window's download) and 2-7 (a sampled window)
    const traced = try a.alloc(f32, tail_window_rows * V);
    defer a.free(traced);
    var rng = std.Random.DefaultPrng.init(41);
    for (traced) |*x| x.* = rng.random().floatNorm(f32) * 8;
    traced[3 * V + 5] = -0.0; // row 3 differs from row 4 only by the sign of a zero: the digests tell them apart
    @memcpy(traced[4 * V ..][0..V], traced[3 * V ..][0..V]);
    traced[4 * V + 5] = 0.0;
    const Line = struct { round_logits: u64, round: u64, at: u64, rows: usize, sha256: []const []const u8 };
    const cases = [_]struct { seq: u64, round: u64, at: u64, row0: usize, n: usize }{
        .{ .seq = 0, .round = 0, .at = 27001, .row0 = 0, .n = 2 },
        .{ .seq = 3, .round = 17, .at = 312455, .row0 = 2, .n = window_rows },
        .{ .seq = 4, .round = 18, .at = 312461, .row0 = 0, .n = tail_window_rows }, // a copied tail's
    };
    for (cases) |c| {
        var buf: [round_sha_line_max]u8 = undefined;
        const line = try roundShaLine(&buf, c.seq, c.round, c.at, traced, c.row0, c.n, V);
        try std.testing.expect(std.mem.startsWith(u8, line, "{\"round_logits\": "));
        try std.testing.expect(std.mem.indexOfScalar(u8, line, '\n') == null);
        const p = try std.json.parseFromSlice(Line, a, line, .{});
        defer p.deinit();
        try std.testing.expectEqual(c.seq, p.value.round_logits);
        try std.testing.expectEqual(c.round, p.value.round);
        try std.testing.expectEqual(c.at, p.value.at);
        try std.testing.expectEqual(c.n, p.value.rows);
        try std.testing.expectEqual(c.n, p.value.sha256.len);
        for (p.value.sha256, 0..) |hex, r| {
            var dg: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(traced[(c.row0 + r) * V ..][0..V]), &dg, .{});
            try std.testing.expectEqualStrings(&std.fmt.bytesToHex(dg, .lower), hex);
        }
        if (c.row0 == 2) try std.testing.expect(!std.mem.eql(u8, p.value.sha256[1], p.value.sha256[2])); // -0 vs +0
    }
    // the exact form cmp_rounds.py reads, on a tiny round (V 2: two rows of [1.0, -2.5])
    const tiny = [_]f32{ 1.0, -2.5, 1.0, -2.5 };
    var dg: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(tiny[0..2]), &dg, .{});
    const hex = std.fmt.bytesToHex(dg, .lower);
    var want: [256]u8 = undefined;
    const expect = try std.fmt.bufPrint(&want, "{{\"round_logits\": 2, \"round\": 5, \"at\": 100, \"rows\": 2, \"sha256\": [\"{s}\", \"{s}\"]}}", .{ &hex, &hex });
    var buf: [round_sha_line_max]u8 = undefined;
    try std.testing.expectEqualStrings(expect, try roundShaLine(&buf, 2, 5, 100, &tiny, 0, 2, 2));
}

/// `draw` among the tokens the stream's grammar allows here (a free draw where it constrains nothing): greedy takes
/// the best allowed token, sampling the served sampler over the best top_k allowed ones.
pub fn drawAllowed(c: *grammar.Constraint, row: []const f32, position: u64, s: ?lanes.Sampling) !u32 {
    if (c.free()) return draw(row, position, s);
    var ids: [sampling.max_candidates]u32 = undefined;
    var vals: [sampling.max_candidates]f32 = undefined;
    const sm = s orelse return greedyAllowed(c, row);
    if (sm.temperature <= 0) return greedyAllowed(c, row);
    if (sm.top_k == 0) return error.NeedsTopK; // as sampleRow: the nucleus path without top_k
    const k = @min(sm.top_k, sampling.max_candidates);
    const n = c.top(row, k, ids[0..k], vals[0..k]);
    if (n == 0) return draw(row, position, s); // an empty row: nothing to constrain
    var wide: [sampling.max_candidates]i64 = undefined;
    for (wide[0..n], ids[0..n]) |*w, id| w.* = id;
    return @intCast(sampling.chooseAmong(vals[0..n], wide[0..n], position, .{ .seed = sm.seed, .temperature = sm.temperature, .top_k = sm.top_k, .top_p = sm.top_p, .min_p = sm.min_p }));
}

fn greedyAllowed(c: *grammar.Constraint, row: []const f32) u32 {
    var id: [1]u32 = undefined;
    var val: [1]f32 = undefined;
    if (c.top(row, 1, &id, &val) == 0) return @intCast(sampling.argmax(row)); // an empty row: nothing to constrain
    return id[0];
}

/// Where rank 0's backend calls spend their time (ns, summed; --profile): a round's frame to rank 1, its forward
/// and absorb (synchronized apart), the logits' copy to the host and the draws; the drafter passes; the prefills.
pub const Profile = struct {
    send: u64 = 0,
    enqueue: u64 = 0,
    forward: u64 = 0,
    absorb: u64 = 0,
    logits: u64 = 0,
    sample: u64 = 0,
    pass: u64 = 0,
    prefill: u64 = 0,
    rounds: u64 = 0,
    rows: u64 = 0,
    passes: u64 = 0,
    pass_streams: u64 = 0,
    prefills: u64 = 0,
};

/// A round-cost table "30.0,35.2,..." (TF_DS_ROUND_MS's form): ms by rows from 1.
pub fn parseMs(a: std.mem.Allocator, text: []const u8) ![]const f64 {
    return draft.scheduler_costs.parseRounds(a, text);
}

/// A stream's place in the pool and the drafts it holds.
const Lane = struct {
    slot: usize,
    base: usize,
    end: usize,
    first: u64 = 0, // the prompt's draw (a handle)
    held: [draft.max_block]u32 = undefined,
    confs: [draft.max_block]f32 = undefined,
    margins: [draft.max_block]f32 = undefined, // NaN without TF_DS_DRAFT_MARGIN
    hot: bool = false, // the held drafts were drawn with the stream's key (the margins are in its race's units)
    nheld: usize = 0,
    grammar: ?*grammar.Constraint = null, // the reply's structure (response_format, a required call)
    grammar_rows: u64 = 0, // rows drawn under it, and the host time those draws took (ns)
    grammar_ns: u64 = 0,
    tel: Telemetry = .{},
    vocab: u32 = 0, // TF_DS_DRAFT_VOCAB: the request's list (0: the full head)
    seq: u64 = 0, // round_sha's key: the request's number (Lanes.next_seq when its prompt logits were read)
    round: u64 = 0, // and its verify windows so far

    /// The pass's first k drafts of this stream, each with its confidence and margin.
    fn hold(l: *Lane, drafts: []const i64, confs: []const f32, margins: []const f32, k: usize, hot: bool) void {
        for (drafts[0..k], l.held[0..k]) |t, *h| h.* = @intCast(t);
        @memcpy(l.confs[0..k], confs[0..k]);
        @memcpy(l.margins[0..k], margins[0..k]);
        l.hot = hot;
        l.nheld = k;
    }
};

/// A request's rounds as the reply's telemetry (engine_api Stats.telemetry_json, the reply's speculative.proposer):
/// per verify width its rounds' count, ms sum and sum of squares; the drafter passes' the same; the drafts each round
/// verified, the accepted prefix, the committed tokens (the prefix and the drawn token after it); rounds whose first
/// draft was rejected, whose every draft was accepted, whose drafts held an end-of-sequence token, whose window
/// reached the reply's token budget; and the graphs' stretches captured, replayed and run eagerly meanwhile.
const Telemetry = struct {
    const Moments = struct {
        n: u64 = 0,
        sum: f64 = 0,
        sq: f64 = 0,
        fn add(x: *Moments, ms: f64) void {
            x.n += 1;
            x.sum += ms;
            x.sq += ms * ms;
        }
    };
    by_rows: [max_rows + 1]Moments = @splat(.{}),
    draft: Moments = .{},
    drafted: u64 = 0,
    accepted: u64 = 0,
    committed: u64 = 0,
    first_rejected: u64 = 0,
    full_accepted: u64 = 0,
    eos_drafted: u64 = 0,
    budget_reached: u64 = 0,
    graphs0: [6]u64 = @splat(0), // the graphs' counters at the request's prefill
    vocab: ?u32 = null, // TF_DS_DRAFT_VOCAB: the request's list (0: the full head; null: the setting is off)
    listed: [2]u64 = @splat(0), // its passes over a list, and over the full head
    chat: u32 = 0, // the chats' own tokens in its last list, past the base

    /// One verify window of a stream (its end-of-sequence tokens, the reply tokens it had, its budget).
    fn verified(t: *Telemetry, eos: []const u32, emitted: usize, max_new: usize, ids: []const i32, drawn: []const u32, ms: f64) void {
        const rows = ids.len;
        t.by_rows[@min(rows, max_rows)].add(ms);
        var kept: usize = 0; // the drafts accepted: rows whose drawn token is the next row's id
        while (kept + 1 < rows and drawn[kept] == @as(u32, @intCast(ids[kept + 1]))) kept += 1;
        t.drafted += rows - 1;
        t.accepted += kept;
        t.committed += kept + 1;
        if (rows > 1 and kept == 0) t.first_rejected += 1;
        if (rows > 1 and kept == rows - 1) t.full_accepted += 1;
        for (ids[1..]) |d| if (std.mem.indexOfScalar(u32, eos, @intCast(d)) != null) {
            t.eos_drafted += 1;
            break;
        };
        if (emitted + rows >= max_new) t.budget_reached += 1;
    }

    /// The JSON object into `buf` (empty when it does not fit).
    fn write(t: *const Telemetry, graphs: ?*const round.Graphs, buf: []u8) usize {
        var w: std.Io.Writer = .fixed(buf);
        t.json(graphs, &w) catch return 0;
        return w.end;
    }

    fn json(t: *const Telemetry, graphs: ?*const round.Graphs, w: *std.Io.Writer) !void {
        try w.writeAll("{\"rounds_by_rows\": {");
        var first = true;
        for (t.by_rows, 0..) |x, r| if (x.n > 0) {
            try w.print("{s}\"{d}\": [{d}, {d:.3}, {d:.3}]", .{ if (first) "" else ", ", r, x.n, x.sum, x.sq });
            first = false;
        };
        try w.print("}}, \"draft_ms\": [{d}, {d:.3}, {d:.3}], \"drafted\": {d}, \"accepted\": {d}, \"committed\": {d}, \"first_rejected\": {d}, \"full_accepted\": {d}, \"eos_drafted\": {d}, \"budget_reached\": {d}", .{ t.draft.n, t.draft.sum, t.draft.sq, t.drafted, t.accepted, t.committed, t.first_rejected, t.full_accepted, t.eos_drafted, t.budget_reached });
        if (t.vocab) |v| try w.print(", \"draft_vocab\": {d}, \"draft_vocab_passes\": [{d}, {d}], \"draft_vocab_chat\": {d}", .{ v, t.listed[0], t.listed[1], t.chat });
        if (graphs) |g| try w.print(", \"graphs\": {{\"captured\": {d}, \"replayed\": {d}, \"eager\": {d}}}", .{ g.captured - t.graphs0[0], g.replayed - t.graphs0[1], g.eager - t.graphs0[2] });
        if (graphs) |g| if (g.split > 0) try w.print(", \"index_split_rounds\": {d}", .{g.split - t.graphs0[3]});
        if (graphs) |g| if (g.split_keys > 0) try w.print(", \"index_split_keys_rounds\": {d}", .{g.split_keys - t.graphs0[5]});
        if (graphs) |g| if (g.engram_rows > 0) try w.print(", \"engram_rows_rounds\": {d}", .{g.engram_rows - t.graphs0[4]});
        try w.writeAll("}");
    }
};

extern "c" fn exp(x: f64) f64;

/// A kept prompt state (the prompt cache's saved state, kept at a chunk end the prompt pass reached before its
/// replay): the slot's own part on the device (Model.snapCopy), and the extent its compressed rows stay in,
/// [base, base + at), held back from placement while it lives. Stale: a placement needed that room (its restore fails
/// and the prompt runs from 0).
pub const Snap = struct {
    id: u64,
    at: usize,
    base: usize,
    buf: gpu.DeviceBuffer,
    stale: bool = false,
    wanted: u64 = 0, // when a request first waited for the live stream that holds these rows (placeKept; 0: none)
    end: usize = 0, // the extent end of the stream that kept it (placement holds [base, end) back while room allows)
    reply: bool = false, // kept inside a reply (snapSave past the prompt)
    path: u64 = 0, // its key ids [0, at) hashed (pathKey): keptOver tells this prompt's own longer states from others'
};

/// Kept states this long or longer say so in the log when they go stale (their prompts then run again from 0).
const note_rows = 32 * model.chunk_rows;

fn noteStale(sn: *const Snap, why: []const u8) void {
    if (sn.at >= note_rows) std.log.info("dsv41: the kept state of {d} tokens at {d} goes stale: {s}", .{ sn.at, sn.base, why });
}

/// A kept state's key ids and its pictures' whole digests hashed: a longer state on a resume's path is its prompt's.
fn pathKey(key: []const u32, spans: []const image_key.KeySpan) u64 {
    return pathKeyPast(key, &.{}, spans);
}

/// pathKey of `key` with a reply's ids `past` after it.
fn pathKeyPast(key: []const u32, past: []const u32, spans: []const image_key.KeySpan) u64 {
    var h = std.hash.Wyhash.init(0);
    h.update(std.mem.sliceAsBytes(key));
    h.update(std.mem.sliceAsBytes(past));
    const seal = image_key.sealOf(spans, key.len + past.len);
    if (!std.mem.allEqual(u8, &seal, 0)) h.update(&seal);
    return h.final();
}

/// The ids a stream's kept states are keyed by: its prompt's, or with images the host's key (null: none made).
fn keyOf(s: *const lanes.Stream) ?[]const u32 {
    if (s.images.len == 0) return s.prompt();
    return if (s.cache_key.len == s.prompt_len and s.cache_spans.len == s.images.len) s.cache_key else null;
}

/// Why a kept state does not restore for a prompt (Lanes.refusal).
const Refusal = enum {
    dropped, // the prompt cache freed it
    stale, // a stream wrote over its rows
    short, // the prompt ends at or before it
    off_chunk, // it is not at a chunk end (inside a reply: at a multiple of model.reply_rows)
    near_end, // the prompt ends within the window past it: its replay starts before the state
    images, // the prompt has images but no cache key: it runs whole and keeps nothing

    fn says(r: Refusal) []const u8 {
        return switch (r) {
            .dropped => "it was dropped",
            .stale => "a stream wrote over its rows",
            .short => "the prompt ends at or before it",
            .off_chunk => "it is not at a chunk end",
            .near_end => "the prompt ends within the window past it",
            .images => "the prompt has images but no cache key",
        };
    }
};

/// The rows between kept states: a prompt pass's stand at its chunk ends, a reply's closer.
fn stepOf(reply: bool) usize {
    return if (reply) model.reply_rows else model.chunk_rows;
}

/// Every kept state a prompt does not resume says why in the log (a dropped one is not read).
fn noteRefusal(sn: *const Snap, len: usize, why: Refusal, then: []const u8) void {
    if (why == .dropped) return std.log.info("dsv41: a prompt of {d} tokens resumes no kept state: {s}; {s}", .{ len, why.says(), then });
    std.log.info("dsv41: a prompt of {d} tokens does not resume the kept state of {d} tokens at {d}: {s}; {s}", .{ len, sn.at, sn.base, why.says(), then });
}

/// sf-disk: chunks of the longest complete state on disk of the prompt (len tokens) past k_min it resumes (0: none).
fn diskLongest(d: *disk_mod.Disk, len: usize, window: usize, k_min: u32) u32 {
    const k_max: u32 = @intCast(@min(len - 1, len -| window) / model.chunk_rows);
    return d.tier.longest(d.chain.items, k_min, k_max) orelse 0;
}

/// Where a pass goes (Lanes.placeResume): its extent's base, the kept state it resumes (null: it runs from 0, `why`).
const Resume = struct {
    base: usize,
    kept: ?*Snap,
    moved: bool = false, // the kept rows are copied to the extent at base
    why: []const u8 = "",
};

/// How long a request waits for the live stream that holds the kept state it resumes from to end (then it resumes
/// in place and every kept state stays) before other kept states give their room for a copy of it.
const held_wait_ns: u64 = 10 * std.time.ns_per_s;

/// First tokens a handle names (each prompt's draw, read back right after its prefill).
const ring = 1024;

/// A prompt pass across prefill_slice calls: its stream, slot, extent, next chunk, and whether rank 1 heard fill_pause.
const Fill = struct {
    s: *lanes.Stream,
    slot: usize,
    base: usize,
    len: usize,
    replay: usize,
    last_end: usize,
    start: usize,
    keyed: bool, // its states are kept: a text prompt, or one with images and the host's key for them
    head: bool = false,
    paused: bool = false,
    cut: bool = false, // it cut in on a paused pass: it reads whole and leaves sf-disk's pass to that one
    away: bool = false, // a cut-in ran since its last chunk: rank 1 hears fill_resume before its next
    gone: bool = false, // released while a cut-in read: it ends when that pass does
    spans: []Span = &.{}, // its image spans past the resume (gpa's; closeFill frees them), set again after a cut-in
};

/// The picture tokens of a pass's spans at or after `at`, and whether `at` lies inside a span (the cut-in's line).
fn imageAhead(spans: []const Span, at: usize) struct { tokens: usize, mid: bool } {
    var tokens: usize = 0;
    var mid = false;
    for (spans) |sp| {
        const end = sp.at + sp.len;
        if (end > at) tokens += end - @max(sp.at, at);
        if (sp.at < at and at < end) mid = true;
    }
    return .{ .tokens = tokens, .mid = mid };
}

/// The cut-in's log line (`len`: the cut-in's prompt); a paused pass with pictures also says what lies ahead of it.
fn cutInLine(buf: []u8, step: u64, len: usize, f: Fill) []const u8 {
    const line = "lanes: step {d} a prompt of {d} tokens cuts in; the pass in slot {d} waits at {d} of {d}";
    if (f.s.images.len == 0) return std.fmt.bufPrint(buf, line, .{ step, len, f.slot, f.start, f.len }) catch line;
    const a = imageAhead(f.spans, f.start);
    return std.fmt.bufPrint(buf, line ++ ", {d} image tokens ahead, mid-span {d}", .{ step, len, f.slot, f.start, f.len, a.tokens, @intFromBool(a.mid) }) catch line;
}

pub const Lanes = struct {
    gpa: std.mem.Allocator,
    m: *Model,
    peer: ?link.Link, // rank 1 (null: one rank); every follower gets each frame (Model.followers)
    vision: ?*VisionTower = null, // rank 0's tower (a vision checkpoint served with its kit's vision/; CUDA builds only)
    encoder: ?*Encoder = null, // HIP: that tower on its own thread; the prompt pass takes its rows
    step: u64 = 0,
    wire: Wire = .{},
    streams: std.AutoHashMapUnmanaged(*const lanes.Stream, Lane) = .empty,
    wc: [window_rows]lanes.config.Cost = undefined, // the window costs (init)
    sc: [max_rows]lanes.config.Cost = undefined, // the shared forwards' costs (init)
    used: [max_streams]bool = @splat(false),
    seqs: [max_streams]std.ArrayList(i32) = @splat(.empty),
    built: Built = .{},
    prof: ?Profile = null,
    fix_k: ?usize = null, // a measurement (tf-dsv41-lanes --fix-k): K drafts a stream, chances 1 to K and 0 past it
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    snaps: std.ArrayList(*Snap) = .empty, // kept prompt states, least recently used first (made, or last resumed)
    next_snap: u64 = 1,
    next_seq: u64 = 0, // the requests whose prompt logits were read (round_sha's keys)
    /// The tokenizer's bytes for structured output (native.zig loads it); null: requests with a structure refused.
    vocab: ?*const grammar.Vocab = null,
    /// sf-disk's tier on this rank (attachDisk; null: off).
    disk: ?*disk_mod.Disk = null,
    fill: ?Fill = null, // the prompt pass in progress across prefill_slice calls (one at a time)
    held: ?Fill = null, // the paused pass a cut-in set aside, the pass in progress again when the cut-in ends
    fill_images: bool = false, // rank 0, TF_DS_FILL_IMAGES=1: a pass with images reads in slices too (false: whole)

    pub fn init(gpa: std.mem.Allocator, m: *Model) Lanes {
        var ln: Lanes = .{ .gpa = gpa, .m = m, .peer = if (m.world > 1) m.peer() else null };
        if (ln.peer != null) PeerWatch.start(m.followers());
        // the round costs by rows: ROUND_MS[min(rows, len) - 1] (the served table, or TF_DS_ROUND_MS)
        const t = m.round_ms;
        for (&ln.wc, 0..) |*c, i| c.* = .{ .width = @intCast(i + 1), .ms = t[@min(i, t.len - 1)] };
        for (&ln.sc, 0..) |*c, i| c.* = .{ .width = @intCast(i + 1), .ms = t[@min(i, t.len - 1)] };
        return ln;
    }

    /// Tells rank 1 to stop, then frees the host state (the model is the caller's).
    pub fn deinit(self: *Lanes) void {
        for (self.snaps.items) |sn| {
            sn.buf.free();
            self.gpa.destroy(sn);
        }
        self.snaps.deinit(self.gpa);
        for ([_]?Fill{ self.fill, self.held }) |f| if (f) |x| self.gpa.free(x.spans);
        // stop the watch before sending done: each follower closes its end once it has done, and the watch would take
        // that for a lost peer
        PeerWatch.halt();
        if (self.peer != null) self.send(.done) catch {};
        if (self.disk) |d| d.close(); // (its queued writes finish first, as rank 1's do after done)
        self.disk = null;
        self.streams.deinit(self.gpa);
        for (&self.seqs) |*q| q.deinit(self.gpa);
        self.wire.deinit(self.gpa);
    }

    pub fn backend(self: *Lanes) be.Backend {
        return .{ .ptr = self, .vtable = &.{
            .prefill = prefillFn,
            .prefill_slice = prefillSliceFn,
            .first = firstFn,
            .queue = queueFn,
            .read = readFn,
            .verify = verifyFn,
            .keep = keepFn,
            .draft = draftFn,
            .probabilities = probabilitiesFn,
            .held = heldFn,
            .captured = capturedFn,
            .release = releaseFn,
        } };
    }

    /// The facts the round loop reads: windows of the pending row and up to the drafter's block (a copied tail comes on
    /// top: windowRowsCap), several streams'
    /// windows in one forward of at most 16 rows (four streams), the drafter's chances, the served lane's round ms.
    pub fn facts(self: *const Lanes) lanes.Model {
        const drafting = self.m.drafting();
        return .{
            .exact_width = window_rows,
            .gpu_tokens = false,
            .mtp = drafting,
            .speculate = drafting,
            .speculate_early = false,
            .drafts = if (self.m.dr) |dr| @intCast(dr.n) else 1,
            .window_costs = self.wc[0..],
            .mtp_step_ms = self.m.draft_ms,
            .streams_exact = true,
            .hidden_rows = true,
            .batch_rows = @intCast(self.m.eng.round_rows),
            .max_streams = @intCast(self.m.streams),
            .shared_costs = self.sc[0..self.m.eng.round_rows],
            .draft_probabilities = drafting,
            .draft_streams = drafting,
        };
    }

    fn of(ptr: *anyopaque) *Lanes {
        return @ptrCast(@alignCast(ptr));
    }

    fn take(self: *Lanes, token: u32) u64 {
        const h = self.next;
        self.drawn[h % ring] = token;
        self.next += 1;
        return h;
    }

    fn value(self: *const Lanes, feed: be.Feed) u32 {
        return switch (feed) {
            .handle => |h| self.drawn[h % ring],
            .value => |v| v,
        };
    }

    /// The frame being built goes to rank 1 (after `begin` and the fields), or to ranks 1-3 on the four-node split; the
    /// step counts it only once it went out, so a frame that failed to build or send leaves rank 0 at rank 1's step.
    fn flush(self: *Lanes) !void {
        if (self.peer == null) return;
        for (self.m.followers()) |l| try l.?.send(self.wire.buf.items);
        self.step += 1;
    }

    /// A frame of `kind` at the next step (its fields follow, then flush); false with no follower.
    fn begin(self: *Lanes, kind: Kind) !bool {
        if (self.peer == null) return false;
        try self.wire.begin(self.gpa, kind, self.step);
        return true;
    }

    fn send(self: *Lanes, kind: Kind) !void {
        if (try self.begin(kind)) try self.flush();
    }

    // -- the vtable ---------------------------------------------------------------------------------------------

    /// The lowest free slot, the first extent that fits, the prompt in chunks of the served size (at multiples of it:
    /// the chunks the gates checked; the host's chunk plan is not followed), the head's draw of the first token.
    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        _ = try prefillSliceFn(ptr, s, std.math.maxInt(u64));
    }

    /// A slice of the stream's prompt pass: placement on the first call, then chunks for budget_ns (one at least).
    fn prefillSliceFn(ptr: *anyopaque, s: *lanes.Stream, budget_ns: u64) anyerror!bool {
        return prefillSlice(of(ptr), s, budget_ns) catch |err| {
            ended(err);
            return err;
        };
    }

    fn prefillSlice(self: *Lanes, s: *lanes.Stream, budget_ns: u64) !bool {
        const t0 = self.m.now();
        if (self.m.coll.timer) |t| t.in_pass = true; // TF_DS_COLL_TIME: this slice's collectives are the pass's
        defer if (self.m.coll.timer) |t| {
            t.in_pass = false;
        };
        defer if (self.prof) |*p| {
            p.prefill += self.m.now() - t0;
        };
        if (self.fill) |f| if (f.s != s) try self.setAside(s);
        if (self.fill == null) self.fillStart(s) catch |err| {
            self.unhold();
            return err;
        };
        errdefer self.dropFill();
        const done = try self.fillChunks(if (self.readsWhole(s)) std.math.maxInt(u64) else budget_ns);
        if (done) if (self.prof) |*p| {
            p.prefills += 1;
        };
        return done;
    }

    /// Whether the pass in progress reads in one slice: a cut-in's, or with images unless TF_DS_FILL_IMAGES is set.
    fn readsWhole(self: *const Lanes, s: *const lanes.Stream) bool {
        return self.fill.?.cut or (s.images.len > 0 and !self.fill_images);
    }

    /// A cut-in: the paused pass keeps its slot, extent, ids and disk pass, and waits for the pass of `s` to end.
    fn setAside(self: *Lanes, s: *const lanes.Stream) !void {
        const f = self.fill.?;
        if (!f.paused or self.held != null or s.images.len > 0) return error.FillBusy;
        var lb: [256]u8 = undefined;
        std.log.info("{s}", .{cutInLine(&lb, self.step, s.prompt_len, f)});
        self.held = f; // (away once the cut-in's fill_begin went out: beginPass; a refusal before it changes nothing)
        self.fill = null;
    }

    /// sf-disk's tier for a pass that begins or keeps now: none while a cut-in reads (the paused pass's stays).
    fn passDisk(self: *const Lanes) ?*disk_mod.Disk {
        return if (self.held == null) self.disk else null;
    }

    /// The pass's placement, its kept state's restore and its first frames, up to its first chunk.
    fn fillStart(self: *Lanes, s: *lanes.Stream) !void {
        const m = self.m;
        const gpa = self.gpa;
        const ids = s.prompt();
        const len = ids.len;
        if (len == 0) return error.EmptyPrompt;
        // one stream's context (its extent goes anywhere in the pool by placement)
        if (len + s.max_new > usableContext(m.context_cap, m.eng.round_rows)) return error.PromptTooLong;
        if (!imageRowsFit(m.imageRowsCap(), spanRows(s.images))) return error.TooManyImageRows;
        const size = std.mem.alignForward(usize, len + s.max_new + m.eng.round_rows + 2, model.chunk_rows);
        if (self.streams.fetchRemove(s)) |old| {
            self.used[old.value.slot] = false;
            if (old.value.grammar) |c| c.deinit();
        }
        const slot = std.mem.indexOfScalar(bool, self.used[0..self.m.streams], false) orelse return error.NoFreeSlot;
        // a reply with a structure draws within its grammar (the server refused any the compiler does not take)
        var constraint: ?*grammar.Constraint = null;
        if (s.structure) |spec| {
            var diag: grammar.Diag = .{};
            constraint = grammar.Constraint.init(gpa, self.vocab orelse return error.NoStructures, spec, s.eos, &diag) catch |e| switch (e) {
                error.Unsupported => {
                    std.log.err("structured output: {s}", .{diag.text()});
                    return error.BadStructure;
                },
                else => return e,
            };
        }
        errdefer if (constraint) |c| c.deinit();
        var taken: [max_streams][2]usize = undefined;
        var nt: usize = 0;
        var it = self.streams.valueIterator();
        while (it.next()) |l| {
            taken[nt] = .{ l.base, l.end };
            nt += 1;
        }
        // a kept state of this prompt's prefix: the pass resumes at its chunk end, in its extent, or in one of its own
        // with the kept rows copied there when a live stream holds that extent (a burst's second request on a prompt)
        s.cached = 0;
        // kept states are keyed by the prompt's ids, or with images the host's key (none: nothing kept or resumed)
        const keyed = keyOf(s) != null;
        const key: []const u32 = keyOf(s) orelse ids;
        var kept: ?*Snap = null;
        var why: []const u8 = "no kept state"; // (the pass line's reason for running from 0)
        if (s.reuse.saved) |p| {
            const sn: *Snap = @ptrCast(@alignCast(p));
            // (a prompt with images and no cache key from the host: it runs whole and keeps nothing)
            const refusing: ?Refusal = if (!keyed) .images else self.refusal(sn, len);
            // a cut-in reads what the host counted, or waits for the paused pass (sf-disk's): no frame sent yet
            if (refusing != null and self.held != null) return error.KeptStateLost;
            if (refusing) |r| {
                noteRefusal(sn, len, r, if (self.disk != null) "it runs from 0 or from a state on disk" else "it runs from 0");
                s.reuse_failed = true;
                why = r.says();
            } else kept = sn;
        }
        // sf-disk: a state on disk past the kept one in memory (after a restart, or when the kept rows went stale)
        const cut = self.held != null; // (sf-disk's pass stays the paused prompt's: a cut-in reads and keeps in memory)
        var disk_k: u32 = 0;
        if (self.passDisk()) |d| if (!d.off and keyed) {
            d.beginPass(std.mem.sliceAsBytes(key), s.cache_spans);
            const k_min: u32 = if (kept) |sn| @intCast(sn.at / model.chunk_rows) else 0;
            disk_k = diskLongest(d, len, m.cfg.window, k_min);
            if (disk_k > 0) kept = null; // (left kept in memory: not failed)
        };
        errdefer if (self.passDisk()) |d| d.endPass(); // (the pass's end: closeFill)
        const placed: Resume = if (kept) |sn| try self.placeResume(taken[0..nt], size, sn, key, s.cache_spans) else blk: {
            const b = try self.placeKept(taken[0..nt], size, null);
            self.staleOver(b, b + size, null); // the rows this stream writes are no kept state's
            break :blk .{ .base = b, .kept = null };
        };
        const base = placed.base;
        const moved = placed.moved;
        if (kept != null and placed.kept == null and cut) return error.KeptStateLost; // (as above: before any frame)
        if (kept != null and placed.kept == null) { // the kept state went stale: the prompt runs from 0
            s.reuse_failed = true;
            why = placed.why;
            // or from sf-disk's state, as long as the kept one or shorter (the ask above wanted a longer one)
            if (self.passDisk()) |d| if (!d.off and keyed) {
                disk_k = diskLongest(d, len, m.cfg.window, 0);
            };
        }
        kept = placed.kept;
        if (self.peer != null) {
            var rb: [192]u8 = undefined;
            const detail: []const u8 = (if (kept) |sn| (if (moved)
                std.fmt.bufPrint(&rb, ", {d} rows; resumes state {d} at {d}, moved from {d}; {d} other stream(s) live", .{ size, sn.id, sn.at, sn.base, nt })
            else
                std.fmt.bufPrint(&rb, ", {d} rows; resumes state {d} at {d} in place; {d} other stream(s) live", .{ size, sn.id, sn.at, nt }))
            else if (disk_k > 0)
                std.fmt.bufPrint(&rb, ", {d} rows; resumes disk state at {d}; {d} other stream(s) live", .{ size, disk_k * model.chunk_rows, nt })
            else
                std.fmt.bufPrint(&rb, ", {d} rows; from 0: {s}; {d} other stream(s) live", .{ size, why, nt })) catch "";
            notePass(m, self.step, 0, len, slot, base, detail);
        }
        var tel: Telemetry = .{};
        if (m.graphs) |*g| tel.graphs0 = .{ g.captured, g.replayed, g.eager, g.split, g.engram_rows, g.split_keys };
        if (m.short) |*sv| tel.vocab = sv.arms.of(sv.asked);
        try self.streams.put(gpa, s, .{ .slot = slot, .base = base, .end = base + size, .grammar = constraint, .tel = tel, .vocab = tel.vocab orelse 0 });
        if (m.short) |*sv| sv.asked += 1;
        self.used[slot] = true;
        errdefer {
            _ = self.streams.remove(s);
            self.used[slot] = false;
        }
        const seq = &self.seqs[slot];
        try seq.resize(gpa, len);
        for (seq.items, ids) |*q, id| q.* = @intCast(id);
        // images: each span's positions dead in the sequence (negative: no Engram n-gram reaches into or across one)
        if (s.images.len > 0) {
            const image_id = m.cfg.image_token orelse return error.NoVision;
            var end: usize = 0; // spans in prompt order and apart (rank 1 refuses others in fill_begin)
            for (s.images, 0..) |img, k| {
                if (img.tokens == 0 or img.at < end or @as(usize, img.at) + img.tokens > len) return error.BadImageSpan;
                if (keyed and (s.cache_spans[k].at != img.at or s.cache_spans[k].len != img.tokens)) return error.BadImageSpan;
                end = @as(usize, img.at) + img.tokens;
                for (seq.items[img.at..][0..img.tokens]) |*q| {
                    if (q.* != @as(i64, image_id)) return error.BadImageSpan;
                    q.* = -1;
                }
            }
        }
        // the pictures (spans, digests): rank 1 keys its disk states as rank 0 does (its sequence holds -1 there)
        try self.beginPass(slot, base, seq.items, if (keyed) s.cache_spans else &.{});
        try m.fillBegin(slot, base);
        const replay = len -| m.cfg.window;
        var start: usize = 0;
        if (kept) |sn| {
            if (try self.begin(.snap_restore)) {
                try self.wire.int(gpa, u64, sn.id);
                try self.wire.int(gpa, u32, @intCast(slot));
                try self.wire.int(gpa, u64, sn.base);
                try self.wire.int(gpa, u64, base);
                try self.wire.int(gpa, u64, sn.at);
                try self.flush();
            }
            if (base != sn.base) try m.copyExtent(sn.base, base, sn.at);
            try m.snapCopy(slot, sn.buf.ptr, false);
            start = sn.at;
            s.cached = @intCast(sn.at);
        } else if (disk_k > 0) {
            start = try self.diskResume(slot, base, disk_k);
            s.cached = @intCast(start);
        }
        // the rows of the spans past the resume (a gate's or the tower's), sent to rank 1 at their absolute positions
        var spans: std.ArrayList(@import("prompt.zig").Span) = .empty;
        defer spans.deinit(gpa);
        var rows: std.ArrayList(u8) = .empty;
        defer rows.deinit(gpa);
        if (s.images.len > 0) {
            const row_bytes = m.cfg.hidden * 2;
            try fill_spans.rowSpans(gpa, s.images, start, &spans);
            var need: usize = 0;
            for (spans.items) |sp| need += sp.len;
            try rows.ensureTotalCapacityPrecise(gpa, need * row_bytes); // the pass's rows exactly, no doubling
            for (s.images, 0..) |img, k| {
                if (!fill_spans.pastResume(img.at, img.tokens, start)) continue;
                if (img.rows) {
                    if (img.bytes.len != img.tokens * row_bytes) return error.BadImageRows;
                    try rows.appendSlice(gpa, img.bytes);
                } else {
                    // a prepared picture (vision.zig): the tower's span rows on rank 0 (HIP: from its encoder thread)
                    if (!gpu.features.vision) return error.NoVisionTower;
                    const v = self.vision orelse return error.NoVisionTower;
                    if (testFault(.tower)) return error.InjectedFault;
                    const t = if (self.encoder) |enc| try enc.take(s.images, k, gpa, &rows) else try v.rows(img.bytes, gpa, &rows);
                    if (t != img.tokens) return error.BadImageSpan;
                }
            }
        }
        if (spans.items.len > 0) {
            try self.sendImages(spans.items, rows.items);
            try m.setImages(spans.items, rows.items);
        }
        // where this pass keeps states: the cache's marks and its last chunk end before the replay (the served lane's
        // kept prompt), each at the chunk end at or before it
        const last_end = @min(replay, len - 1) / model.chunk_rows * model.chunk_rows;
        // sf-disk: a pass that keeps states writes its finished blocks as it goes (diskStream)
        if (self.passDisk()) |d| d.streaming = d.passing and !d.off and s.reuse.hook != null and last_end >= d.settings.min_tokens;
        m.fill_seq = seq.items;
        const own: []Span = if (spans.items.len > 0) try gpa.dupe(Span, spans.items) else &.{};
        self.fill = .{ .s = s, .slot = slot, .base = base, .len = len, .replay = replay, .last_end = last_end, .start = start, .keyed = keyed, .cut = cut, .spans = own };
    }

    /// A pass's fill_begin to rank 1; from then on a paused pass set aside is away (its next chunk resumes it).
    fn beginPass(self: *Lanes, slot: usize, base: usize, ids: []const i32, spans: []const image_key.KeySpan) !void {
        const gpa = self.gpa;
        if (self.m.short) |*sv| sv.lists.begin(slot);
        if (try self.begin(.fill_begin)) {
            try self.wire.int(gpa, u32, @intCast(slot));
            try self.wire.int(gpa, u64, base);
            try self.wire.ids(gpa, ids);
            try fill_spans.write(&self.wire, gpa, spans);
            try self.flush();
        }
        if (self.held) |*h| h.away = true; // (before this frame a cut-in changed neither rank's model: no resume)
    }

    /// The spans and their rows to rank 1, image_piece bytes of rows a frame (a follower's frame buffer: 64 KiB + ids).
    fn sendImages(self: *Lanes, spans: []const Span, rows: []const u8) !void {
        const gpa = self.gpa;
        var off: usize = 0;
        var pieces: usize = 0;
        while (off < rows.len) {
            if (testFaultAt(.fill_images, pieces)) return error.InjectedFault;
            pieces += 1;
            const n = @min(image_piece, rows.len - off);
            if (try self.begin(.fill_images)) {
                try self.wire.int(gpa, u32, @intCast(spans.len));
                for (spans) |sp| {
                    try self.wire.int(gpa, u64, sp.at);
                    try self.wire.int(gpa, u64, sp.len);
                }
                try self.wire.int(gpa, u64, off);
                try self.wire.buf.appendSlice(gpa, rows[off..][0..n]);
                try self.flush();
            }
            off += n;
        }
    }

    /// The pass's next chunks for up to budget_ns, then its first token; stopping short, rank 1 hears fill_pause.
    fn fillChunks(self: *Lanes, budget_ns: u64) !bool {
        const m = self.m;
        const f = &self.fill.?;
        const s = f.s;
        const seq = &self.seqs[f.slot];
        const len = f.len;
        const t0 = m.now();
        while (f.start < len) {
            if (f.start > 0 and s.isCancelled()) return error.Cancelled;
            const cf = try self.chunkBegin();
            const n = cf.n;
            f.head = try m.fillChunk(seq.items[0 .. f.start + n], f.start, n, f.replay, cf.pre_read);
            f.start += n;
            const blocks = !f.cut and f.start <= f.last_end and f.start % model.chunk_rows == 0;
            if (self.disk) |d| if (d.streaming and blocks) try self.diskStream(d, f.slot, f.base, f.start, f.last_end);
            if (f.keyed) if (s.reuse.hook) |k| if (f.start < len and f.start <= f.replay and (f.start == f.last_end or markEnds(s.reuse.marks, f.start))) k.at(k.ptr, s, @intCast(f.start));
            if (f.start < len and m.now() - t0 >= budget_ns) {
                m.joinAhead(); // as rank 1 does at fill_pause: the next chunk reads its Engram rows (pre_read false)
                try m.stream.synchronize(); // the slice's chunks done, so the round's measured time is the round's own
                try self.send(.fill_pause);
                f.paused = true;
                return false;
            }
        }
        if (!f.head) return error.NoPromptLogits;
        const logits = try m.promptLogitsHost();
        if (logits_sha or logits_dump != null) {
            var dg: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(logits), &dg, .{});
            const hex = std.fmt.bytesToHex(dg, .lower);
            if (logits_sha) std.debug.print("{{\"prompt_logits\": \"{s}\", \"sha256\": \"{s}\", \"rows\": {d}}}\n", .{ s.id, hex, len });
            if (logits_dump) |dir| try dumpLogits(m.io, dir, s.id, len, m.cfg.vocab, logits, &hex);
        }
        const l = self.streams.getPtr(s).?;
        l.seq = self.next_seq;
        self.next_seq += 1;
        l.round = 0;
        const token = if (l.grammar) |c| blk: {
            const g0 = m.now();
            defer {
                l.grammar_rows += 1;
                l.grammar_ns += m.now() - g0;
            }
            c.reset(s.emitted());
            break :blk try drawAllowed(c, logits, len, s.sampling);
        } else try draw(logits, len, s.sampling);
        l.first = self.take(token);
        self.closeFill();
        return true;
    }

    /// The pass's next chunk as rank 1 hears it: after a cut-in fill_resume first, then the chunk's frame.
    fn chunkBegin(self: *Lanes) !ChunkFrame {
        const f = &self.fill.?;
        if (f.away) try self.fillResume();
        // (a pass that resumed inside a reply: to the next multiple of chunk_rows first)
        var n = @min(self.m.prefill_chunk - f.start % model.chunk_rows, f.len - f.start);
        // prefill_chunk > chunk_rows: stop on disk / prefix-reuse checkpoints; fit a replay tail within the halves.
        if (n > model.chunk_rows) {
            if (f.last_end > f.start and f.last_end < f.start + n) n = f.last_end - f.start;
            if (f.keyed) {
                for (f.s.reuse.marks) |w| {
                    const at = w / model.chunk_rows * model.chunk_rows;
                    if (at > f.start and at < f.start + n) n = at - f.start;
                }
            }
            if (self.m.ch2) |ch2| {
                if (n > self.m.ch.cap and f.replay -| f.start < n -| ch2.cap) n = @min(n, model.chunk_rows);
            }
        }
        const cf: ChunkFrame = .{ .start = f.start, .n = n, .replay = f.replay, .pre_read = self.m.preRead(f.start, n) };
        if (try self.begin(.fill_chunk)) {
            try cf.write(&self.wire, self.gpa);
            try self.flush();
        }
        f.paused = false;
        return cf;
    }

    /// The pass ended here (its first token drawn) or was dropped: the read-ahead joined, its ids and disk pass gone.
    fn closeFill(self: *Lanes) void {
        self.m.joinAhead();
        self.m.fill_seq = &.{};
        if (self.passDisk()) |d| {
            d.endPass();
            publishDisk(d);
        }
        if (self.fill) |f| self.gpa.free(f.spans);
        self.fill = null;
        self.unhold();
    }

    /// A cut-in ended (or never began): the pass it set aside is the one in progress again, unless released meanwhile.
    fn unhold(self: *Lanes) void {
        self.fill = self.held orelse return;
        self.held = null;
        if (self.fill.?.gone) self.dropFill();
    }

    /// After a cut-in, both ranks' views back on the paused pass's slot and extent, its ids the fill's again.
    fn fillResume(self: *Lanes) !void {
        const f = &self.fill.?;
        if (try self.begin(.fill_resume)) {
            try self.wire.int(self.gpa, u32, @intCast(f.slot));
            try self.wire.int(self.gpa, u64, f.base);
            try self.flush();
        }
        try self.m.fillBegin(f.slot, f.base);
        if (f.spans.len > 0) try self.m.setSpans(f.spans); // (their rows are still in img_buf: a cut-in has none)
        self.m.fill_seq = self.seqs[f.slot].items;
        f.away = false;
    }

    /// A pass that ends without its first token (cancelled, failed, released): rank 1 ends a paused one too.
    fn dropFill(self: *Lanes) void {
        const f = self.fill orelse return;
        if (f.paused) self.send(.fill_end) catch |err| ended(err);
        self.closeFill();
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const self = of(ptr);
        const l = self.streams.getPtr(s) orelse return error.UnknownStream;
        if (position != s.prompt_len) return error.PositionMismatch;
        return l.first;
    }

    fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, position: u64) anyerror!u64 {
        _ = .{ ptr, s, feed, position };
        return error.NotPipelined;
    }

    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const self = of(ptr);
        if (handle >= self.next or self.next - handle > ring) return error.NoSuchToken;
        return self.drawn[handle % ring];
    }

    /// Every window as one round at its stream's cache length: the pending token, the held drafts (or the host's), each
    /// row drawn at its keyed position.
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        return verify(ptr, windows, out) catch |err| {
            ended(err);
            return err;
        };
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const self = of(ptr);
        const m = self.m;
        const gpa = self.gpa;
        if (windows.len > max_streams) return error.WindowTooWide;
        var ids: [max_streams][max_rows]i32 = undefined;
        var wins: [max_streams]Win = undefined;
        for (windows, 0..) |w, k| {
            if (w.parents != null) return error.TreesNotBuilt;
            const l = self.streams.getPtr(w.stream) orelse return error.UnknownStream;
            const rows = w.rows();
            if (rows > windowRowsCap(w.held)) return error.WindowTooWide;
            const start: usize = @intCast(w.stream.cache_len);
            for (w.positions, 0..) |p, r| if (p != start + 1 + r) return error.PositionMismatch;
            if (w.held > l.nheld) return error.HeldMismatch;
            ids[k][0] = @intCast(w.pending);
            for (l.held[0..w.held], 0..) |t, j| ids[k][1 + j] = @intCast(t);
            for (w.tokens, 0..) |t, j| ids[k][1 + w.held + j] = @intCast(t);
            wins[k] = .{ .slot = l.slot, .base = l.base, .end = l.end, .start = start, .absorb = m.drafting() and w.stream.drafts, .ids = ids[k][0..rows] };
        }
        const t0 = m.now();
        // every row greedy: the device's argmax (R tokens back); else the candidates or the logits for the host's draws
        var greedy = true;
        var want: usize = 1;
        var full = trace_rounds >= 2 or round_sha; // the diagnostics read the full logits whatever the round
        for (windows) |w| {
            const l = self.streams.getPtr(w.stream) orelse continue;
            if (l.grammar != null) full = true; // a grammar row reads its row
            if (w.stream.sampling) |sm| if (sm.temperature > 0) {
                greedy = false;
                if (sm.top_k == 0 or sm.top_k + sampling.margin > sampling.max_candidates) {
                    full = true; // sampleRow's nucleus error / TooManyCandidates: the full path keeps them
                } else {
                    want = @max(want, sm.top_k + sampling.margin);
                }
            };
        }
        // TF_DS_HEAD_ARGMAX: greedy -> half argmaxes, sampled -> half top candidates; rank 1 follows the frame.
        const head: round.HeadMode = if (full) .full else if (greedy) .argmax else .candidates;
        if (try self.begin(.verify)) {
            try self.wire.int(gpa, u32, @intCast(windows.len));
            try self.wire.int(gpa, u8, @intFromEnum(head));
            try self.wire.int(gpa, u32, @intCast(if (head == .candidates) want else 0));
            for (wins[0..windows.len]) |w| {
                try self.wire.int(gpa, u32, @intCast(w.slot));
                try self.wire.int(gpa, u64, w.base);
                try self.wire.int(gpa, u64, w.end);
                try self.wire.int(gpa, u64, w.start);
                try self.wire.int(gpa, u8, @intFromBool(w.absorb));
                try self.wire.ids(gpa, w.ids);
            }
            try self.flush();
        }
        const t1 = m.now();
        var rows = try self.built.build(gpa, &self.seqs, wins[0..windows.len]);
        if (head == .candidates) rows.want = @intCast(want);
        const read: Model.VerifyRead = switch (head) {
            .argmax => .argmax,
            .candidates => if (m.head_argmax == .check) .logits else .candidates,
            else => if (greedy) .argmax else .logits,
        };
        try m.verify(rows, self.built.absorb[0..windows.len], read, head);
        const t2 = m.now();
        // the round's effective mode (HEAD_ARGMAX=off forces full, =check runs both paths)
        const actual = m.headMode();
        const cand_head = actual == .candidates or actual == .check_candidates;
        const check_cand = actual == .check_candidates;
        const use_cand = cand_head and !m.headFellBack();
        const need_full = !cand_head or m.headFellBack() or check_cand;
        const R = rows.ids.len;
        const world = m.eng.world;
        const half = m.vocab / world;
        const tokens: []const u32 = if (!cand_head and greedy) try m.roundArgmax(R) else &.{};
        const logits: []const f32 = if (need_full and !greedy) try m.roundLogits(R) else &.{};
        const cand: []const u8 = if (use_cand) try m.roundCandidates(R) else &.{};
        const traced: []const f32 = switch (tracedSource(greedy)) {
            .none => &.{},
            .fetch => try m.roundLogits(R),
            .sampled => logits,
        };
        const t3 = m.now();
        if (m.coll.timer) |t| t.round_count += 1; // TF_DS_COLL_TIME: a decode round
        defer if (self.prof) |*p| {
            p.send += t1 - t0;
            p.enqueue += m.t_enqueue;
            p.forward += m.t_forward;
            p.absorb += m.t_absorb;
            p.logits += t3 - t2;
            p.sample += m.now() - t3;
            p.rounds += 1;
            p.rows += rows.ids.len;
        };
        const V = m.vocab;
        for (windows, out, 0..) |w, *o, k| {
            const row0 = self.built.wins[k].row;
            const l = self.streams.getPtr(w.stream).?;
            if (l.grammar) |c| {
                const g0 = m.now();
                try self.drawWindow(c, w, ids[k][0..w.rows()], tokens, logits, row0, o.sampled);
                l.grammar_rows += w.rows();
                l.grammar_ns += m.now() - g0;
            } else for (0..w.rows()) |r| {
                if (use_cand) {
                    o.sampled[r] = if (check_cand)
                        @intCast(try checkCandidateRow(cand, R, row0 + r, world, half, want, logits[(row0 + r) * V ..][0..V], w.positions[r], w.stream.sampling))
                    else
                        try drawCandidate(cand, R, row0 + r, world, half, want, w.positions[r], w.stream.sampling);
                } else if (greedy) {
                    o.sampled[r] = tokens[row0 + r];
                } else {
                    o.sampled[r] = try draw(logits[(row0 + r) * V ..][0..V], w.positions[r], w.stream.sampling);
                }
            }
            @memcpy(o.drafts[0..w.held], l.held[0..w.held]);
            @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
            l.nheld = 0;
            l.tel.verified(w.stream.eos, w.stream.context.items.len - w.stream.prompt_len, w.stream.max_new, ids[k][0..w.rows()], o.sampled[0..w.rows()], @as(f64, @floatFromInt(m.now() - t0)) / 1e6);
            if (trace_rounds >= 2) {
                std.debug.print("{{\"verify\": {d}, \"rows\": {d}, \"ids\": {any}, \"drawn\": {any}, \"top2\": [", .{ w.stream.cache_len, w.rows(), ids[k][0..w.rows()], o.sampled[0..w.rows()] });
                for (0..w.rows()) |r| {
                    const t = topTwo(traced[(row0 + r) * V ..][0..V]);
                    std.debug.print("{s}[{d}, {e}, {d}, {e}]", .{ if (r == 0) "" else ", ", t[0][0], t[0][1], t[1][0], t[1][1] });
                }
                std.debug.print("]}}\n", .{});
            } else if (trace_rounds == 1) std.debug.print("{{\"verify\": {d}, \"rows\": {d}, \"ids\": {any}, \"drawn\": {any}}}\n", .{ w.stream.cache_len, w.rows(), ids[k][0..w.rows()], o.sampled[0..w.rows()] });
            if (round_sha) {
                var lb: [round_sha_line_max]u8 = undefined;
                std.debug.print("{s}\n", .{try roundShaLine(&lb, l.seq, l.round, w.stream.cache_len, traced, row0, w.rows(), V)});
            }
            l.round += 1;
        }
    }

    /// A constrained window's draws: row r among the tokens the grammar allows after the reply and the window's rows
    /// 1..r (a row past a draft it refuses draws free: the round never keeps it, as a mismatch). Greedy rows (no
    /// `logits`) keep the device's argmax when the grammar allows it and read their logits row only when it does not.
    fn drawWindow(self: *Lanes, c: *grammar.Constraint, w: be.Window, row_ids: []const i32, tokens: []const u32, logits: []const f32, row0: usize, sampled: []u32) !void {
        const m = self.m;
        const V = m.vocab;
        c.reset(w.stream.emitted());
        var alive = true;
        for (0..w.rows()) |r| {
            if (r > 0 and alive) alive = c.feed(@intCast(row_ids[r]));
            const free = !alive or c.free();
            if (logits.len == 0) {
                const t = tokens[row0 + r];
                sampled[r] = if (free or c.allows(t)) t else greedyAllowed(c, try m.roundLogitsRow(row0 + r));
            } else {
                const row = logits[(row0 + r) * V ..][0..V];
                sampled[r] = if (free) try draw(row, w.positions[r], w.stream.sampling) else try drawAllowed(c, row, w.positions[r], w.stream.sampling);
            }
        }
    }

    /// The caches are positional: the next window starts at the stream's new length and writes over the rows past it.
    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        _ = ptr;
        for (windows, paths) |_, path| {
            if (path.len == 0) return error.EmptyPath;
            for (path, 0..) |r, i| if (r != i) return error.TreesNotBuilt;
        }
    }

    /// One drafter pass for every stream asked: its pending token at its new length, `depth` drafts held.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        return draftWindows(ptr, requests) catch |err| {
            ended(err);
            return err;
        };
    }

    fn draftWindows(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const self = of(ptr);
        const m = self.m;
        const gpa = self.gpa;
        if (m.dr == null) return error.NoDraftHead;
        const block = m.dr.?.n;
        var tokens: [max_streams]i64 = undefined;
        var q0: [max_streams]i64 = undefined;
        var slots: [max_streams]i64 = undefined;
        var depths: [max_streams]usize = undefined;
        var asked: [max_streams]*Lane = undefined;
        var keys: [max_streams]draft.SampleKey = undefined;
        var sizes: [max_streams]u32 = undefined;
        var sampled = false;
        var n: usize = 0;
        var steps: usize = 0;
        for (requests) |r| {
            if (r.lanes != null or r.early) return error.TreesNotBuilt;
            const l = self.streams.getPtr(r.stream) orelse return error.UnknownStream;
            l.nheld = 0;
            if (r.depth == 0) continue;
            if (n == max_streams) return error.TooManyStreams;
            if (r.position != r.stream.cache_len + 1) return error.PositionMismatch;
            const token: u32 = if (r.rows == null) self.value(r.first orelse return error.NoFirstToken) else (if (r.follow.len > 0) r.follow[r.follow.len - 1] else return error.NoFollowToken);
            tokens[n] = token;
            q0[n] = @intCast(r.position - 1);
            slots[n] = @intCast(l.slot);
            depths[n] = @min(r.depth, block);
            asked[n] = l;
            sizes[n] = l.vocab;
            keys[n] = draftKey(r.stream.sampling, r.position);
            sampled = sampled or keys[n].inv_t > 0;
            steps = @max(steps, depths[n]);
            n += 1;
        }
        if (n == 0) return;
        // sampled streams that ask for it race their drafts with their keys, when the kit and the Markov loop can; with
        // TF_DS_DRAFT_MARGIN every pass does (a greedy row of the race drafts _score's token, bit for bit)
        const race = (sampled or m.dr.?.margin != null) and m.draftRaces();
        // TF_DS_DRAFT_VOCAB: the pass's list of tokens, or the full head (null: off, the frame as without the setting)
        const list: ?short_vocab.Sent = if (m.short) |*sv| try sv.lists.choose(&self.seqs, tokens[0..n], q0[0..n], slots[0..n], sizes[0..n]) else null;
        const on_list = if (list) |x| x.base != 0 else false;
        if (try self.begin(.pass)) {
            try PassFrame.write(&self.wire, gpa, tokens[0..n], q0[0..n], slots[0..n], steps, if (race) keys[0..n] else null, list);
            try self.flush();
        }
        const t0 = m.now();
        try m.pass(tokens[0..n], q0[0..n], slots[0..n], steps, if (race) keys[0..n] else null, on_list);
        const pass_ms = @as(f64, @floatFromInt(m.now() - t0)) / 1e6;
        for (asked[0..n]) |l| l.tel.draft.add(pass_ms);
        if (list) |x| for (asked[0..n]) |l| {
            l.tel.listed[@intFromBool(!on_list)] += 1;
            if (on_list) l.tel.chat = x.count;
        };
        m.dr.?.logPass(0, depths[0..n], pass_ms);
        if (self.prof) |*p| {
            p.pass += m.now() - t0;
            p.passes += 1;
            p.pass_streams += n;
        }
        const d = &m.dr.?;
        for (asked[0..n], depths[0..n], 0..) |l, k, i| {
            l.hold(&d.drafts[i], &d.confs[i], &d.margins[i], k, race and keys[i].inv_t > 0);
        }
    }

    /// The stream's held drafts, as the last pass left them here.
    fn heldFn(ptr: *anyopaque, s: *lanes.Stream, out: []u32) anyerror!bool {
        const l = of(ptr).streams.getPtr(s) orelse return false;
        if (out.len > l.nheld) return false;
        @memcpy(out, l.held[0..out.len]);
        return true;
    }

    /// The chance that each held draft lands with every earlier one, as the round loop's allocation reads it: the
    /// running product of the confidences' sigmoids (multi.py's conf rule: a sigmoid is the draft's survival once
    /// the earlier drafts survived, and the prefix survivals' sum is the expected kept drafts; draft.chooseK), or of
    /// the chances from the confidences and the race margins (TF_DS_DRAFT_MARGIN).
    fn probabilitiesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
        const self = of(ptr);
        const l = self.streams.getPtr(s) orelse return false;
        if (out.len > l.nheld) return false;
        if (self.fix_k) |k| {
            for (out, 0..) |*o, j| o.* = if (j < k) 1.0 else 0.0;
            return true;
        }
        marginSurvivals(l.confs[0..out.len], l.margins[0..out.len], l.hot, out);
        return true;
    }

    /// The rounds' stretches and the drafter passes captured as graphs since open.
    fn capturedFn(ptr: *anyopaque) u64 {
        const m = of(ptr).m;
        return (if (m.graphs) |*g| g.captured else 0) + (if (m.pgraphs) |*g| g.count() else 0);
    }

    /// Why a kept state does not restore for `len` tokens (null: live, not stale, at a chunk end before the replay).
    fn refusal(self: *const Lanes, sn: *const Snap, len: usize) ?Refusal {
        if (std.mem.indexOfScalar(*Snap, self.snaps.items, @constCast(sn)) == null) return .dropped;
        if (sn.stale) return .stale;
        if (sn.at == 0 or sn.at >= len) return .short;
        if (sn.at % stepOf(sn.reply) != 0) return .off_chunk;
        if (sn.at > len -| self.m.cfg.window) return .near_end;
        return null;
    }

    /// The first extent that fits around the live streams and the kept states. Kept states give their room least
    /// recently used first (made, or last resumed: `touch`) and `source` (the state this prompt resumes from, its rows
    /// copied here) last, as the Python lane's _place takes the oldest other kept prompt before the source (oldest made
    /// first until 2026-10-22: a chat resumed a moment ago then lost its rows to agents' newer states while their
    /// older ones, never resumed, stayed); a state whose rows lie in a live stream's extent gives
    /// none (that stream holds the room) and stays. When a live stream holds `source`, the request first waits up to
    /// held_wait_ns for that stream to end (error.ContextFull: the host tries it again; it then resumes in place) if
    /// the copy needs another state's room or would leave none for another request of its size: a copy that fills the
    /// pool makes the next prompt evict a kept state (the 5 x 500K check with the duplicate admitted fourth). Kept
    /// states hold their stream's whole extent back while a placement still fits so (placeSoft): its tail stays free
    /// for the resume in place, which then stales nothing.
    fn placeKept(self: *Lanes, live: []const [2]usize, size: usize, source: ?*Snap) !usize {
        const gpa = self.gpa;
        var kept: std.ArrayList([3]usize) = .empty;
        defer kept.deinit(gpa);
        var rows: std.ArrayList([2]usize) = .empty;
        defer rows.deinit(gpa);
        const held = if (source) |sn| !sn.stale and clashes(live, sn.base, sn.base + sn.at) else false;
        while (true) {
            kept.clearRetainingCapacity();
            rows.clearRetainingCapacity();
            try rows.appendSlice(gpa, live);
            for (self.snaps.items) |sn| if (!sn.stale) {
                try kept.append(gpa, .{ sn.base, sn.at, sn.end });
                try rows.append(gpa, .{ sn.base, sn.base + sn.at });
            };
            const got = try placeSoft(gpa, live, kept.items, size, self.m.pool_cap);
            if (held and self.patient(source.?)) {
                const b = got orelse return error.ContextFull;
                return if (try roomAfter(gpa, rows.items, b, size, self.m.pool_cap)) b else error.ContextFull;
            }
            if (got) |b| return b;
            const victim = for (self.snaps.items) |sn| {
                if (!sn.stale and sn != source and !clashes(live, sn.base, sn.base + sn.at)) break sn;
            } else if (source) |sn| (if (!sn.stale and !clashes(live, sn.base, sn.base + sn.at)) sn else return error.ContextFull) else return error.ContextFull;
            noteStale(victim, "a placement needed its room (oldest first)");
            victim.stale = true;
        }
    }

    /// Where a prompt that resumes the kept state `sn` goes, decided before anything goes stale.
    fn placeResume(self: *Lanes, live: []const [2]usize, size: usize, sn: *Snap, key: []const u32, spans: []const image_key.KeySpan) !Resume {
        const gpa = self.gpa;
        const past = sn.base + size > self.m.pool_cap;
        const held = clashes(live, sn.base, sn.base + size);
        // in place unless the extent leaves the pool, a live stream holds it, or another prompt's state is past it
        const moved = past or held or self.keptOver(sn.base + sn.at, sn.base + size, sn, key, spans);
        const movable = moved and blk: {
            var used: std.ArrayList([2]usize) = .empty;
            defer used.deinit(gpa);
            try used.appendSlice(gpa, live);
            try used.append(gpa, .{ sn.base, sn.base + sn.at });
            // a move fits once every state that may give its room gave it (one in a live extent never does)
            for (self.snaps.items) |o| if (o != sn and !o.stale and clashes(live, o.base, o.base + o.at)) try used.append(gpa, .{ o.base, o.base + o.at });
            break :blk place(used.items, size, self.m.pool_cap) != null;
        };
        if (moved and !movable and !past) {
            if (held and self.patient(sn)) return error.ContextFull; // the host tries again, in place once that stream ended
            if (!held) return self.resumed(sn, sn.base, size, false); // only the sibling in the way: it goes stale, nothing else
        }
        if (moved and !movable) {
            if (self.held != null) return error.KeptStateLost; // a cut-in waits for the paused pass: nothing goes stale
            // the extent leaves the pool, or the wait ran out: the source goes stale first (before 0.1: it last)
            noteStale(sn, "its prompt's extent fits neither in place nor beside it; the prompt runs from 0 or from a state on disk");
            sn.stale = true;
            sn.wanted = 0;
            const base = try self.placeKept(live, size, null);
            self.staleOver(base, base + size, null);
            return .{ .base = base, .kept = null, .why = "its extent fits neither in place nor beside its kept rows" };
        }
        const base = if (!moved) sn.base else try self.placeKept(live, size, sn); // (a move: others give room, LRU first)
        if (sn.stale) { // (not reached: a move that fits beside the source's rows never takes them)
            self.staleOver(base, base + size, null);
            return .{ .base = base, .kept = null, .why = "its kept rows went to this placement" };
        }
        return self.resumed(sn, base, size, moved);
    }

    /// A pass resumes `sn` at `base` (moved: its rows copied there): the state used last, the rows past it no other's.
    fn resumed(self: *Lanes, sn: *Snap, base: usize, size: usize, moved: bool) Resume {
        sn.wanted = 0;
        if (!moved) sn.end = @max(sn.end, base + size); // its extent now: the next resume in place finds it held
        self.touch(sn);
        self.staleOver(if (!moved) base + sn.at else base, base + size, sn);
        return .{ .base = base, .kept = sn, .moved = moved };
    }

    /// A kept state a pass resumes from goes last in placement's order (placeKept takes the first), so kept states give
    /// their room least recently used first.
    fn touch(self: *Lanes, sn: *Snap) void {
        const i = std.mem.indexOfScalar(*Snap, self.snaps.items, sn) orelse return;
        _ = self.snaps.orderedRemove(i);
        self.snaps.appendAssumeCapacity(sn);
    }

    /// Whether a kept state besides `except` has rows in [lo, hi): another extent's, or one off the path of `key`.
    fn keptOver(self: *const Lanes, lo: usize, hi: usize, except: *const Snap, key: []const u32, spans: []const image_key.KeySpan) bool {
        for (self.snaps.items) |sn| if (sn != except and !sn.stale and sn.base < hi and lo < sn.base + sn.at) {
            // (a reply's state whose reply the prompt did not bring back is no reason to move: it goes stale)
            const own = sn.base == except.base and (sn.reply or (sn.at <= key.len and sn.path == pathKey(key[0..sn.at], spans)));
            if (!own) return true;
        };
        return false;
    }

    /// Whether a request still waits for the live stream that holds `sn` (held_wait_ns from its first wait).
    fn patient(self: *const Lanes, sn: *Snap) bool {
        const t = self.m.now();
        if (sn.wanted == 0) sn.wanted = t;
        return t - sn.wanted < held_wait_ns;
    }

    /// Kept states with rows in [lo, hi) go stale (a stream writes there), `except` aside.
    fn staleOver(self: *Lanes, lo: usize, hi: usize, except: ?*Snap) void {
        for (self.snaps.items) |sn| if (sn != except and sn.base < hi and lo < sn.base + sn.at) {
            if (!sn.stale) noteStale(sn, "a stream writes over its rows");
            sn.stale = true;
        };
    }

    /// The prompt cache's Snapshots functions (native.zig hands them to the CUDA host).
    pub fn snapBytesFn(ptr: *anyopaque, at: u32) u64 {
        _ = at;
        return of(ptr).m.snapBytes();
    }

    /// The live state at `at` (the pass stands at that chunk end): the slot's own part copied, the extent's rows kept.
    pub fn snapSaveFn(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        return snapSave(ptr, owner, at) catch |err| {
            ended(err);
            return err;
        };
    }

    fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const self = of(ptr);
        const s: *const lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
        const l = self.streams.getPtr(s) orelse return error.UnknownStream;
        // inside the reply only as the round that reached `at` ends: the rings then still hold the window before it
        const reply = at > s.prompt_len;
        if (at == 0 or at % stepOf(reply) != 0) return error.NotAChunkEnd;
        if (if (reply) at > s.cache_len or s.cache_len - at >= tail_window_rows else at > s.prompt_len -| self.m.cfg.window) return error.NotAChunkEnd;
        const key = keyOf(s) orelse return error.NoCacheKey; // (a prompt with images and no key keeps nothing)
        const path = pathKeyPast(key[0..@min(at, key.len)], if (reply) s.context.items[s.prompt_len..at] else &.{}, s.cache_spans);
        const sn = try self.gpa.create(Snap);
        errdefer self.gpa.destroy(sn);
        sn.* = .{ .id = self.next_snap, .at = at, .base = l.base, .end = l.end, .path = path, .reply = reply, .buf = try self.m.snapTake() };
        errdefer sn.buf.free();
        try self.snaps.append(self.gpa, sn);
        errdefer _ = self.snaps.pop(); // (the errdefers above free it: the list must not keep it)
        self.next_snap += 1;
        if (try self.begin(.snap_save)) {
            try self.wire.int(self.gpa, u64, sn.id);
            try self.wire.int(self.gpa, u32, @intCast(l.slot));
            try self.flush();
        }
        self.m.snapCopy(l.slot, sn.buf.ptr, true) catch |err| {
            // rank 1 has the frame and may hold its part under this id: it lets it go as this rank does (the errdefers)
            self.sendDrop(sn.id) catch {};
            return err;
        };
        // sf-disk: a prompt state goes to disk too, never failing this keep; a reply's does not (the chain is a pass's)
        if (!reply) if (self.passDisk()) |d| self.diskSave(d, sn, l.slot, at) catch |err| {
            if (broken(err)) ended(err) else d.line("event=save result=failed reason={s} tokens={d}", .{ @errorName(err), at });
        };
        return sn;
    }

    // -- sf-disk (rank 0's decisions; disk.zig) -------------------------------------------------------------------

    /// Blocks a stream writes in one piece (one run's host bytes at most), and in all at one chunk end.
    const piece_blocks = 16;
    const blocks_per_end = 128;

    /// Rank 0: sf-disk's tier opened and reconciled with rank 1's; off with one log line on any failure but the pair's.
    pub fn attachDisk(self: *Lanes) !void {
        if (self.peer == null or self.m.world != 2 or gpu.backend != .hip) return;
        const s = disk_mod.Settings.fromEnv(self.gpa) orelse return;
        const d = disk_mod.Disk.open(self.gpa, self.m, s) orelse return;
        self.diskSync(d) catch |err| {
            d.line("event=off reason=reconcile ({s})", .{@errorName(err)});
            d.close();
            if (broken(err)) return err;
            return;
        };
        self.disk = d;
        publishDisk(d);
    }

    /// The startup reconcile: rank 0's states on disk to rank 1, which answers which it has; both keep only those.
    fn diskSync(self: *Lanes, d: *disk_mod.Disk) !void {
        const keys = try d.tier.completeKeys();
        defer self.gpa.free(keys);
        var off: usize = 0;
        while (true) {
            const n = @min(1024, keys.len - off);
            if (try self.begin(.disk_sync)) {
                try self.wire.int(self.gpa, u32, @intCast(keys.len));
                try self.wire.int(self.gpa, u32, @intCast(off));
                try self.wire.int(self.gpa, u32, @intCast(n));
                for (keys[off..][0..n]) |k| try self.wire.key(self.gpa, k);
                try self.flush();
            }
            off += n;
            if (off >= keys.len) break;
        }
        const buf = try self.gpa.alloc(u8, 16 + keys.len / 8);
        defer self.gpa.free(buf);
        var r: Reader = .{ .b = try self.peer.?.recv(buf) };
        const peer_on = try r.int(u8);
        if (try r.int(u32) != keys.len) return error.BadFrame;
        const map = r.rest();
        if (map.len != (keys.len + 7) / 8) return error.BadFrame;
        if (peer_on == 0) return error.PeerDiskOff;
        var dropped: usize = 0;
        for (keys, 0..) |k, i| if (!pd.bit(map, i)) {
            d.tier.drop(&.{k});
            dropped += 1;
        };
        d.line("event=reconcile states={d} dropped={d}", .{ keys.len - dropped, dropped });
    }

    /// Evicted states to rank 1 (it drops its parts too), in frames of at most 1024 keys.
    fn diskDrop(self: *Lanes, keys: []const pd.Key) !void {
        var off: usize = 0;
        while (off < keys.len) {
            const n = @min(1024, keys.len - off);
            if (try self.begin(.disk_drop)) {
                try self.wire.int(self.gpa, u32, @intCast(n));
                for (keys[off..][0..n]) |k| try self.wire.key(self.gpa, k);
                try self.flush();
            }
            off += n;
        }
        if (keys.len > 0) if (self.disk) |d| d.line("event=evict states={d}", .{keys.len});
    }

    /// Rank 0 at chunk end `end`: finished blocks (to last_end) to disk in pieces, rank 1 told to write its own.
    fn diskStream(self: *Lanes, d: *disk_mod.Disk, slot: usize, base: usize, end: usize, last_end: usize) !void {
        // a long first save so never holds its whole state in host memory at once
        const upto: u32 = @intCast(@min(end / model.chunk_rows, d.chain.items.len));
        const last: u32 = @intCast(last_end / model.chunk_rows);
        if (upto <= d.streamed or (upto - d.streamed < piece_blocks and upto < last)) return;
        var left: u32 = blocks_per_end;
        while (d.streamed < upto and left > 0) {
            const j0 = d.streamed + 1;
            const j1 = @min(upto, d.streamed + @min(piece_blocks, left)); // the piece's last block
            const keys = d.chain.items[j0 - 1 .. j1];
            var p = d.tier.plan(keys, false, true) catch return;
            defer p.deinit(self.gpa);
            try self.diskDrop(p.victims);
            switch (p.result) {
                .skip => |why| {
                    d.stream_skips += 1;
                    if (oftenEnough(d.stream_skips)) d.line("event=blocks result=skipped reason={s} tokens={d} count={d} skips={d}", .{ @tagName(why), (j0 - 1) * model.chunk_rows, j1 - j0 + 1, d.stream_skips });
                    if (why != .queue) d.streaming = false; // (the keep's save tries again and says why)
                    return;
                },
                .ok => {},
            }
            if (p.runs.len > 0) {
                if (try self.begin(.disk_rows)) {
                    try self.wire.int(self.gpa, u32, @intCast(slot));
                    try self.wire.int(self.gpa, u64, base);
                    try self.wire.int(self.gpa, u32, j0);
                    try self.wire.int(self.gpa, u32, j1);
                    try self.flush();
                }
                if (!d.write(&p, keys, j0, base, null)) {
                    d.streaming = false;
                    return;
                }
            }
            left -|= j1 - j0 + 1;
            d.streamed = j1;
        }
    }

    /// Rank 0: a state just kept (snapSave) to disk: the blocks not there yet and its own bytes, rank 1 the same.
    fn diskSave(self: *Lanes, d: *disk_mod.Disk, sn: *const Snap, slot: usize, at: u32) !void {
        if (d.off or !d.passing or at < d.settings.min_tokens) return;
        const k: u32 = at / model.chunk_rows;
        if (k == 0 or k > d.chain.items.len) return;
        const keys = d.chain.items[0..k];
        var p = try d.tier.plan(keys, true, false);
        defer p.deinit(self.gpa);
        try self.diskDrop(p.victims);
        switch (p.result) {
            .skip => |why| {
                d.line("event=save result=skipped reason={s} tokens={d} key={s} skipped={d}", .{ @tagName(why), at, &pd.short(keys[k - 1]), d.tier.counts.skipped });
                return;
            },
            .ok => {},
        }
        if (try self.begin(.disk_save)) {
            try self.wire.key(self.gpa, keys[k - 1]);
            try self.wire.int(self.gpa, u32, k);
            try self.wire.int(self.gpa, u64, sn.id);
            try self.wire.int(self.gpa, u32, @intCast(slot));
            try self.wire.int(self.gpa, u64, sn.base);
            try self.flush();
        }
        var new: u32 = 0;
        for (p.runs) |r| new += r.n;
        if (d.write(&p, keys, 1, sn.base, sn.buf.ptr)) d.line("event=save result=queued tokens={d} new_blocks={d} key={s}", .{ at, new, &pd.short(keys[k - 1]) });
    }

    /// Rank 0: both ranks resume state k into slot `slot` and extent `base`; the pass's start position (0: a miss).
    fn diskResume(self: *Lanes, slot: usize, base: usize, k: u32) !usize {
        const d = self.disk.?;
        const key = d.chain.items[k - 1];
        const t0 = self.m.now();
        if (try self.begin(.disk_load)) {
            try self.wire.key(self.gpa, key);
            try self.wire.int(self.gpa, u32, k);
            try self.wire.int(self.gpa, u32, @intCast(slot));
            try self.wire.int(self.gpa, u64, base);
            try self.flush();
        }
        var bytes: u64 = 0;
        const mine = d.load(slot, base, key, k, &bytes);
        // rank 1 answers how its read went; rank 0 tells it the pair's outcome
        var rb: [16]u8 = undefined;
        const got = try self.peer.?.recv(&rb);
        if (got.len != 1 or got[0] > 2) return error.BadFrame;
        const theirs: pd.Load = @enumFromInt(got[0]);
        const out = pd.Outcome.of(mine, theirs);
        if (try self.begin(.disk_outcome)) {
            try self.wire.key(self.gpa, key);
            try self.wire.int(self.gpa, u8, @intFromEnum(out));
            try self.flush();
        }
        d.finish(key, out);
        if (out == .hit) d.peer_bad = 0 else if (theirs == .bad and mine == .ok) d.peer_bad += 1;
        const c = d.tier.counts;
        d.line("event=resume result={s} tokens={d} bytes={d} ms={d} rank0={s} rank1={s} key={s} hits={d} misses={d} forgets={d} states={d} disk_mib={d}", .{ @tagName(out), k * model.chunk_rows, bytes, (self.m.now() - t0) / std.time.ns_per_ms, @tagName(mine), @tagName(theirs), &pd.short(key), c.hits, c.misses, c.forgets, d.tier.states.count(), d.tier.bytes >> 20 });
        if (d.peer_bad >= 10) {
            d.off = true;
            d.line("event=off reason=rank1-bad resumes={d}", .{d.peer_bad});
        }
        return if (out == .hit) k * model.chunk_rows else 0;
    }

    pub fn snapRestoreFn(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.BackendRestores; // the prompt pass restores, before its first chunk
    }

    /// Whether a kept state restores for `len` tokens: the prompt cache looks for an earlier one when it does not.
    pub fn snapResumesFn(ptr: *anyopaque, saved: *anyopaque, len: u32) bool {
        const sn: *Snap = @ptrCast(@alignCast(saved));
        const why = of(ptr).refusal(sn, len) orelse return true;
        noteRefusal(sn, len, why, "the prompt cache looks for an earlier one");
        return false;
    }

    /// Whether a kept state still holds its rows: one a stream wrote over leaves the prompt cache.
    pub fn snapLiveFn(ptr: *anyopaque, saved: *anyopaque) bool {
        const sn: *Snap = @ptrCast(@alignCast(saved));
        return std.mem.indexOfScalar(*Snap, of(ptr).snaps.items, sn) != null and !sn.stale;
    }

    pub fn snapDropFn(ptr: *anyopaque, saved: *anyopaque) void {
        const self = of(ptr);
        const sn: *Snap = @ptrCast(@alignCast(saved));
        const i = std.mem.indexOfScalar(*Snap, self.snaps.items, sn) orelse return;
        _ = self.snaps.orderedRemove(i);
        self.sendDrop(sn.id) catch |err| {
            std.log.warn("dsv41: rank 1 keeps a dropped prompt state: {s}", .{@errorName(err)});
            ended(err); // a lost link is the pair's failure; the rank-1 copy of a state never sent is only memory
        };
        self.m.snapGive(&sn.buf);
        self.gpa.destroy(sn);
    }

    /// snap_drop to rank 1 (whole or not at all, as every frame: flush counts the step).
    fn sendDrop(self: *Lanes, id: u64) !void {
        if (!try self.begin(.snap_drop)) return;
        try self.wire.int(self.gpa, u64, id);
        try self.flush();
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const self = of(ptr);
        if (self.fill) |f| if (f.s == s) self.dropFill();
        if (self.held) |*f| if (f.s == s) {
            f.gone = true;
        };
        const kv = self.streams.fetchRemove(s) orelse return;
        self.used[kv.value.slot] = false;
        s.telemetry_len = kv.value.tel.write(if (self.m.graphs) |*g| g else null, &s.telemetry_buf);
        noteColl(self.m, self.step, 0, "reply end");
        if (kv.value.grammar) |c| {
            const l = kv.value;
            std.log.info("structured reply: {d} rows drawn under its grammar, {d:.1} us a row on the host ({d} token checks, {d} full masks)", .{ l.grammar_rows, @as(f64, @floatFromInt(l.grammar_ns)) / 1e3 / @as(f64, @floatFromInt(@max(l.grammar_rows, 1))), c.checks, c.masks });
            c.deinit();
        }
    }
};

/// A fill_chunk frame's fields: the chunk's rows and replay, and rank 0's preRead, which orders a split chunk's Engram
/// gathers (Model.fillChunk) the same on every rank.
const ChunkFrame = struct {
    start: usize,
    n: usize,
    replay: usize,
    pre_read: bool,

    fn write(f: ChunkFrame, w: *Wire, gpa: std.mem.Allocator) !void {
        try w.int(gpa, u64, f.start);
        try w.int(gpa, u32, @intCast(f.n));
        try w.int(gpa, u64, f.replay);
        try w.int(gpa, u8, @intFromBool(f.pre_read));
    }

    fn read(r: *Reader) !ChunkFrame {
        return .{ .start = @intCast(try r.int(u64)), .n = try r.int(u32), .replay = @intCast(try r.int(u64)), .pre_read = switch (try r.int(u8)) {
            0 => false,
            1 => true,
            else => return error.BadFrame,
        } };
    }
};

/// A pass frame's fields: each stream's token, first position and slot, the Markov steps, and the draft keys if any.
const PassFrame = struct {
    n: usize = 0,
    steps: usize = 0,
    tokens: [max_streams]i64 = undefined,
    q0: [max_streams]i64 = undefined,
    slots: [max_streams]i64 = undefined,
    race: bool = false,
    keys: [max_streams]draft.SampleKey = undefined,
    list: short_vocab.Sent = .{},

    fn write(w: *Wire, gpa: std.mem.Allocator, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize, keys: ?[]const draft.SampleKey, list: ?short_vocab.Sent) !void {
        try w.int(gpa, u32, @intCast(tokens.len));
        try w.int(gpa, u32, @intCast(steps));
        for (tokens, q0, slots) |t, q, s| {
            try w.int(gpa, i64, t);
            try w.int(gpa, i64, q);
            try w.int(gpa, i64, s);
        }
        try w.int(gpa, u8, @intFromBool(keys != null));
        if (keys) |ks| for (ks) |k| {
            try w.int(gpa, u64, k.seed);
            try w.int(gpa, u32, @bitCast(k.inv_t));
        };
        if (list) |x| {
            try w.int(gpa, u32, x.base);
            try w.int(gpa, u32, x.count);
            try w.int(gpa, u32, x.hash);
        }
    }

    /// `lists`: this pair runs with TF_DS_DRAFT_VOCAB (the handshake compared it), so the frame says the pass's list.
    fn read(r: *Reader, lists: bool) !PassFrame {
        var f: PassFrame = .{ .n = try r.int(u32), .steps = try r.int(u32) };
        if (f.n == 0 or f.n > max_streams) return error.BadFrame;
        for (0..f.n) |i| {
            f.tokens[i] = try r.int(i64);
            f.q0[i] = try r.int(i64);
            f.slots[i] = try r.int(i64);
        }
        f.race = switch (try r.int(u8)) {
            0 => false,
            1 => true,
            else => return error.BadFrame,
        };
        // a stream's first draft lands after q0, so its key's position is q0 + 1 on both ranks
        if (f.race) for (0..f.n) |i| {
            const seed = try r.int(u64);
            f.keys[i] = .{ .seed = seed, .position = @intCast(f.q0[i] + 1), .inv_t = @bitCast(try r.int(u32)) };
        };
        if (lists) f.list = .{ .base = try r.int(u32), .count = try r.int(u32), .hash = try r.int(u32) };
        return f;
    }

    fn draftKeys(f: *const PassFrame) ?[]const draft.SampleKey {
        return if (f.race) f.keys[0..f.n] else null;
    }
};

/// A repeated warning's occurrences that are logged: the first, then every 100th.
fn oftenEnough(n: u64) bool {
    return n == 1 or (n != 0 and n % 100 == 0);
}

/// Whether a frame leaves the prompt pass in progress on rank 1 as it is (its next chunk's Engram read-ahead and ids):
/// the pass's own chunks and images, and the prompt cache's saves, restores and drops, which rank 0 sends between a
/// pass's chunks (a drop there, the failed restore's state reported at the first keep, once reset rank 1's plan while
/// rank 0 kept its own: the ranks then issued a split chunk's Engram gathers in different orders, 22 Oct 2026).
fn inPass(kind: Kind) bool {
    return switch (kind) {
        .fill_chunk, .fill_images, .snap_save, .snap_restore, .snap_drop, .fill_pause, .fill_resume => true,
        .disk_save, .disk_drop, .disk_load, .disk_outcome, .disk_rows => true, // (sf-disk's, sent within a pass)
        .fill_begin, .verify, .pass, .done, .disk_sync, .fill_end => false,
    };
}

/// Whether a frame ends rank 1's prompt pass; a paused pass (fill_pause) lives through the other streams' rounds.
fn endsPass(kind: Kind, paused: bool) bool {
    if (inPass(kind)) return false;
    return !(paused and (kind == .verify or kind == .pass));
}

/// Rank 1's prompt pass across frames: paused, and set aside by a pass begun while it was paused (a cut-in).
const Passes = struct {
    paused: bool = false,
    aside: bool = false, // until fill_resume, or a frame that ends it: its ids, slot rows and disk pass stay

    /// What `kind` ends before it runs: the pass in progress, and sf-disk's pass (a pass set aside keeps its own).
    fn ends(p: *Passes, kind: Kind) struct { pass: bool, disk: bool } {
        if (kind == .fill_begin and p.paused) p.aside = true;
        if (!endsPass(kind, p.paused)) return .{ .pass = false, .disk = false };
        p.paused = false;
        const stays = p.aside and (kind == .fill_begin or kind == .verify or kind == .pass);
        p.aside = stays;
        return .{ .pass = true, .disk = !stays };
    }
};

/// Rank 1 before a frame runs: what it ends of the pass in progress (its read-ahead and ids, sf-disk's pass).
fn followPassEnd(m: *Model, disk: ?*disk_mod.Disk, passes: *Passes, kind: Kind) void {
    const ends = passes.ends(kind);
    if (!ends.pass) return;
    m.joinAhead();
    m.fill_seq = &.{};
    if (ends.disk) if (disk) |d| d.endPass();
}

/// The cache key of rank 1's prompt with pictures: rank 0's spans, and the key ids made from them.
const FollowKey = struct {
    spans: std.ArrayList(image_key.KeySpan) = .empty,
    ids: std.ArrayList(u32) = .empty,

    fn deinit(k: *FollowKey, gpa: std.mem.Allocator) void {
        k.spans.deinit(gpa);
        k.ids.deinit(gpa);
    }
};

/// Rank 1's fill_begin up to the model: the pass's slot, ids and pictures, sf-disk's pass on them unless a cut-in's.
fn followBegin(gpa: std.mem.Allocator, r: *Reader, seqs: *[max_streams]std.ArrayList(i32), disk: ?*disk_mod.Disk, passes: *const Passes, key: *FollowKey) !struct { slot: usize, base: usize } {
    const slot: usize = try r.int(u32);
    const base: usize = @intCast(try r.int(u64));
    if (slot >= max_streams) return error.BadSlot;
    try r.ids(gpa, &seqs[slot]);
    // rank 0's pictures: this rank's disk states keyed alike (its sequence holds -1 there)
    const seq = seqs[slot].items;
    try fill_spans.read(r, gpa, seq, &key.spans);
    try r.end();
    if (!passes.aside) if (disk) |d| {
        try fill_spans.keyIds(gpa, seq, key.spans.items, &key.ids);
        d.beginPass(std.mem.sliceAsBytes(key.ids.items), key.spans.items);
    };
    return .{ .slot = slot, .base = base };
}

/// Rank 1's model on a pass's slot, extent and ids (fill_begin, and fill_resume for a pass set aside).
fn followView(m: *Model, seqs: *const [max_streams]std.ArrayList(i32), slot: usize, base: usize) !void {
    m.fillBegin(slot, base) catch |err| try refused(m, err);
    m.fill_seq = seqs[slot].items;
}

/// Rank 1: the image spans of the pass set aside for a cut-in (its rows stay in img_buf: a cut-in has no images).
const AsideSpans = struct {
    spans: std.ArrayList(Span) = .empty,

    /// After followPassEnd: the fill_begin that sets a paused pass aside keeps its spans; a pass that ended drops them.
    fn keep(a: *AsideSpans, gpa: std.mem.Allocator, m: *const Model, kind: Kind, was_aside: bool, passes: *const Passes) !void {
        if (!passes.aside) return a.spans.clearRetainingCapacity();
        if (kind != .fill_begin or was_aside) return;
        a.spans.clearRetainingCapacity();
        try a.spans.appendSlice(gpa, m.spans.items);
    }

    /// After followResume: the paused pass's spans on the model again (fillBegin cleared them).
    fn restore(a: *AsideSpans, m: *Model) !void {
        if (a.spans.items.len > 0) try m.setSpans(a.spans.items);
        a.spans.clearRetainingCapacity();
    }
};

/// Rank 1's fill_images: its piece appended to `rows`; true once the prompt's rows are all there (spans in `spans`).
fn followImages(gpa: std.mem.Allocator, r: *Reader, m: *const Model, spans: *std.ArrayList(Span), rows: *std.ArrayList(u8)) !bool {
    const count = try r.int(u32);
    spans.clearRetainingCapacity();
    var row: usize = 0;
    for (0..count) |_| {
        const at: usize = @intCast(try r.int(u64));
        const n: usize = @intCast(try r.int(u64));
        try spans.append(gpa, .{ .at = at, .len = n, .row = row });
        row += n;
    }
    const off: usize = @intCast(try r.int(u64));
    const piece = r.rest();
    try r.end();
    // rank 0 refuses such a request before any frame
    if (!imageRowsFit(m.imageRowsCap(), row)) return error.BadFrame;
    const total = row * m.cfg.hidden * 2;
    if (off != rows.items.len or off + piece.len > total or piece.len == 0) return error.BadFrame;
    // the prompt's size exactly (no doubling): a default-size prompt stays within img_keep
    if (off == 0) try rows.ensureTotalCapacityPrecise(gpa, total);
    try rows.appendSlice(gpa, piece);
    return rows.items.len == total;
}

/// Rank 1's fill_resume: the pass set aside is the one in progress again, paused, on the slot the frame names.
fn followResume(m: *Model, r: *Reader, seqs: *const [max_streams]std.ArrayList(i32), passes: *Passes) !usize {
    const slot: usize = try r.int(u32);
    const base: usize = @intCast(try r.int(u64));
    try r.end();
    if (slot >= max_streams) return error.BadSlot;
    m.joinAhead();
    try followView(m, seqs, slot, base);
    passes.* = .{ .paused = true };
    return slot;
}

/// One line per prompt pass on each rank (no prompt text): the frame step (the ranks' common key), where it fills, what
/// it resumes from, the streams live, and the collectives' totals as the pass begins. With both streams idle the
/// totals are equal on the two ranks unless they fell out of step before this pass.
fn notePass(m: *Model, step: u64, rank: u32, len: usize, slot: usize, base: usize, detail: []const u8) void {
    const n = m.coll.counts();
    const idle = m.stream.done() catch false;
    std.log.info("lanes: step {d} rank {d} prompt pass: {d} tokens, slot {d}, extent at {d}{s}; collectives (stream {s}): staged {d}, cable1 {d}, cable2 {d}, host {d}", .{
        step, rank, len, slot, base, detail, if (idle) "idle" else "busy", n.staged, n.cable1, n.cable2, n.host,
    });
    noteColl(m, step, rank, "pass start");
}

/// TF_DS_COLL_TIME (coll.Timer): rank 0's collective time by kind, after the prompt pass line and at a reply's end.
fn noteColl(m: *Model, step: u64, rank: u32, at: []const u8) void {
    var buf: [512]u8 = undefined;
    if (coll_mod.Timer.line(m.coll.timer, &buf, step, rank, at)) |s| std.log.info("{s}", .{s});
}

/// A logit's sigmoid; 0 for a NaN, so that draft and its stream's later ones are the last the allocation takes. A NaN
/// chance would be picked over another stream's finite ones, and every expected token count after it would be NaN.
fn landing(logit: f64) f64 {
    return if (std.math.isNan(logit)) 0 else 1.0 / (1.0 + exp(-logit));
}

/// Prefix survivals: out[j] = the product of sigmoid(conf[i]) for i <= j, in float64 (libm's exp, as chooseK).
pub fn survivals(conf: []const f32, out: []f64) void {
    var surv: f64 = 1.0;
    for (out, conf[0..out.len]) |*o, cf| {
        surv *= landing(cf);
        o.* = surv;
    }
}

/// TF_DS_DRAFT_MARGIN's landing chance of the draft of step j once the earlier ones landed:
/// sigmoid(b0 + b1 c + b2 m + b3 m^2 + b4 m hot + b5 c m + s[j] + b6 hot), c the confidence logit within +-12,
/// m = log(margin + 0.05), hot 1 for a draft drawn with its stream's key, else 0.
const MarginChance = struct {
    b: [7]f64,
    s: [draft.max_block]f64, // steps past the fifth: the fifth's

    /// Fitted offline on recorded coding requests, greedy and sampled (the seed-aware drafting study, 2026-12-23), for
    /// this drafter and checkpoint: another drafter needs its own fit. (b1 = 1, the rest 0: the confidence's sigmoid.)
    const table: MarginChance = .{
        .b = .{ -0.110483, 0.741707, 0.775765, 0.203557, -0.023169, 0.089413, -0.179709 },
        .s = .{ 0, -0.161422, -0.165268, -0.213369, -0.218903, -0.218903, -0.218903, -0.218903 },
    };

    fn logit(t: *const MarginChance, conf: f32, margin: f32, step: usize, hot: bool) f64 {
        // the confidence alone; a best below its runner-up is no margin either
        if (!std.math.isFinite(margin) or margin < 0 or !std.math.isFinite(conf)) return conf;
        const b = &t.b;
        const c = std.math.clamp(@as(f64, conf), -12, 12);
        const m = @log(@as(f64, margin) + 0.05);
        const h: f64 = @floatFromInt(@intFromBool(hot));
        return b[0] + b[1] * c + b[2] * m + b[3] * m * m + b[4] * m * h + b[5] * c * m + t.s[step] + b[6] * h;
    }
};

/// survivals of the chances MarginChance gives; without margins (NaN) survivals' own numbers.
fn marginSurvivals(conf: []const f32, margins: []const f32, hot: bool, out: []f64) void {
    var surv: f64 = 1.0;
    for (out, conf[0..out.len], margins[0..out.len], 0..) |*o, cf, mg, j| {
        surv *= landing(MarginChance.table.logit(cf, mg, j, hot));
        o.* = surv;
    }
}

/// TF_DS_TEST_FAULT (recovery tests only; unset: never): one injected image-path failure, the first time it is reached.
const Fault = enum {
    tower, // rank 0 refuses a picture at its prompt pass
    fill_images, // fill_images:K: rank 0 fails a prompt after sending K pieces of its rows to rank 1 (the pair stays)
    set_images, // rank 1 fails to take a prompt's complete image rows
};
var fault_fired: std.atomic.Value(bool) = .init(false);

fn faultSetting() ?struct { kind: Fault, at: usize } {
    const v = std.mem.span(std.c.getenv("TF_DS_TEST_FAULT") orelse return null);
    const colon = std.mem.indexOfScalar(u8, v, ':');
    const kind = std.meta.stringToEnum(Fault, v[0 .. colon orelse v.len]) orelse return null;
    const at = if (colon) |c| std.fmt.parseInt(usize, v[c + 1 ..], 10) catch return null else 0;
    return .{ .kind = kind, .at = at };
}

fn testFaultAt(kind: Fault, at: usize) bool {
    const f = faultSetting() orelse return false;
    if (f.kind != kind or f.at != at) return false;
    if (fault_fired.swap(true, .acq_rel)) return false;
    std.log.warn("lanes: TF_DS_TEST_FAULT={s}: failing here once", .{@tagName(kind)});
    return true;
}

fn testFault(kind: Fault) bool {
    return testFaultAt(kind, 0);
}

/// A primitive this rank refused: rank 0 runs the same one on the same inputs and refuses it at the same step (its
/// request ends with the error), so the follower reports it and takes the next frame instead of ending; unless the
/// pair itself failed (broken, U47) or a failed GPU call left this rank's device faulted (contextFailed): both end it.
fn refused(m: anytype, err: anyerror) !void {
    std.debug.print("{{\"follow_refused\": \"{s}\"}}\n", .{@errorName(err)});
    if (broken(err)) return err;
    if (gpuFailure(err) and m.contextFailed()) return error.GpuContextFailed;
}

/// A failure after which this rank's device runs nothing more: refused's GpuContextFailed or a sticky fault.
fn deviceFatal(err: anyerror) bool {
    return err == error.GpuContextFailed or err == error.DeviceFault;
}

/// What follow holds on this rank's GPU: rank 0's kept states (this rank's part) and the sf-disk tier (GPU scratch).
fn Held(comptime Buffer: type, comptime Tier: type) type {
    return struct {
        kept: std.AutoHashMapUnmanaged(u64, Buffer) = .empty,
        disk: ?*Tier = null,
        device_failed: bool = false, // a GPU free or a tier close could wait on the failed device: they are skipped

        /// Follow ends with `err`: a device failure, or a device that failed under any other error, frees nothing.
        fn ended(h: *@This(), err: anyerror, failed: bool) void {
            if (deviceFatal(err) or failed) h.device_failed = true;
        }

        /// A failed device ends follow here: asked after a step that swallows its own errors and before a GPU free.
        fn healthy(h: *@This(), m: anytype) !void {
            if (!h.device_failed and !m.contextFailed()) return;
            h.device_failed = true;
            return error.GpuContextFailed;
        }

        /// Rank 0 dropped kept state `id`: its buffer freed, on a healthy device only.
        fn drop(h: *@This(), m: anytype, id: u64) !void {
            try h.healthy(m);
            if (h.kept.fetchRemove(id)) |kv| {
                var b = kv.value;
                if (Buffer == gpu.DeviceBuffer) m.snapGive(&b) else b.free();
            }
        }

        /// The tier closed and the buffers freed, unless the device failed; the map's host memory either way.
        fn release(h: *@This(), gpa: std.mem.Allocator) void {
            if (!h.device_failed) {
                if (h.disk) |d| d.close();
                var ki = h.kept.valueIterator();
                while (ki.next()) |b| b.free();
            }
            h.kept.deinit(gpa);
        }
    };
}

test "after a device failure the follower frees no kept state and leaves its disk tier open; else each once" {
    const Buf = struct {
        frees: *usize,
        pub fn free(b: *@This()) void {
            b.frees.* += 1;
        }
    };
    const Tier = struct {
        closes: usize = 0,
        pub fn close(t: *@This()) void {
            t.closes += 1;
        }
    };
    const gpa = std.testing.allocator;
    const cases = [_]struct { err: anyerror, failed: bool, frees: bool }{
        .{ .err = error.GpuContextFailed, .failed = false, .frees = false },
        .{ .err = error.DeviceFault, .failed = false, .frees = false },
        .{ .err = error.PeerDown, .failed = true, .frees = false }, // the device failed first
        .{ .err = error.PeerDown, .failed = false, .frees = true }, // a stop: everything goes back
    };
    for (cases) |c| {
        var frees: usize = 0;
        var tier: Tier = .{};
        var h: Held(Buf, Tier) = .{ .disk = &tier };
        try h.kept.put(gpa, 1, .{ .frees = &frees });
        try h.kept.put(gpa, 2, .{ .frees = &frees });
        h.ended(c.err, c.failed);
        h.release(gpa);
        try std.testing.expectEqual(@as(usize, if (c.frees) 2 else 0), frees);
        try std.testing.expectEqual(@as(usize, if (c.frees) 1 else 0), tier.closes);
    }
}

/// follow's end: an error marks a failed device; so does a clean end on a device that failed under a swallowed error.
fn followEnd(held: anytype, m: anytype, result: anyerror!void) !void {
    result catch |err| {
        held.ended(err, m.contextFailed()); // (before release: a failed device's buffers are not freed)
        return err;
    };
    try held.healthy(m);
}

test "a device that failed under a swallowed disk error: the follower's end and a state's drop free nothing" {
    const Buf = struct {
        frees: *usize,
        pub fn free(b: *@This()) void {
            b.frees.* += 1;
        }
    };
    const Tier = struct {
        closes: usize = 0,
        pub fn close(t: *@This()) void {
            t.closes += 1;
        }
    };
    const Device = struct {
        failed: bool = false,
        asked: usize = 0,
        pub fn contextFailed(d: *@This()) bool {
            d.asked += 1;
            return d.failed;
        }
    };
    const H = Held(Buf, Tier);
    const gpa = std.testing.allocator;
    const Case = enum { shutdown, drop, check, healthy };
    for ([_]Case{ .shutdown, .drop, .check, .healthy }) |case| {
        var frees: usize = 0;
        var tier: Tier = .{};
        var dev: Device = .{};
        var h: H = .{ .disk = &tier };
        try h.kept.put(gpa, 1, .{ .frees = &frees });
        try h.kept.put(gpa, 2, .{ .frees = &frees });
        try h.healthy(&dev); // a disk step on a healthy device: follow goes on
        // the tier's write or load meets a device fault and reports it as its own result (false, .bad): no error here
        dev.failed = case != .healthy;
        switch (case) {
            // rank 0's done arrives next: follow's loop returns without an error
            .shutdown => try std.testing.expectError(error.GpuContextFailed, followEnd(&h, &dev, {})),
            // rank 0 drops a kept state next
            .drop => {
                try std.testing.expectError(error.GpuContextFailed, h.drop(&dev, 1));
                try std.testing.expect(h.kept.contains(1));
                try std.testing.expectError(error.GpuContextFailed, followEnd(&h, &dev, error.GpuContextFailed));
            },
            // the check right after the disk step ends follow
            .check => {
                try std.testing.expectError(error.GpuContextFailed, h.healthy(&dev));
                const asked = dev.asked;
                try std.testing.expectError(error.GpuContextFailed, h.healthy(&dev)); // (sticky: not asked again)
                try std.testing.expectEqual(asked, dev.asked);
            },
            .healthy => {
                try h.drop(&dev, 1);
                try std.testing.expectEqual(@as(usize, 1), frees);
                try h.drop(&dev, 1); // (no such state now)
                try followEnd(&h, &dev, {});
            },
        }
        try std.testing.expectEqual(case != .healthy, h.device_failed);
        h.release(gpa);
        try std.testing.expectEqual(@as(usize, if (case == .healthy) 2 else 0), frees);
        try std.testing.expectEqual(@as(usize, if (case == .healthy) 1 else 0), tier.closes);
    }
}

/// A GPU runtime call's failure without a sticky fault's result (HIP's GpuFailed, CUDA's CudaFailed).
fn gpuFailure(err: anyerror) bool {
    return err == error.GpuFailed or err == error.CudaFailed;
}

test "a GPU failure that left the device faulted ends the follower, any other refusal does not" {
    const Probe = struct {
        failed: bool,
        asked: usize = 0,
        pub fn contextFailed(p: *@This()) bool {
            p.asked += 1;
            return p.failed;
        }
    };
    var gone: Probe = .{ .failed = true };
    try std.testing.expectError(error.GpuContextFailed, refused(&gone, error.GpuFailed));
    try std.testing.expectError(error.GpuContextFailed, refused(&gone, error.CudaFailed));
    var alive: Probe = .{ .failed = false }; // a failed call the device survived: refused as before
    try refused(&alive, error.GpuFailed);
    try std.testing.expectEqual(@as(usize, 1), alive.asked);
    var other: Probe = .{ .failed = true }; // rank 0 refuses these too: the device is not asked
    try refused(&other, error.MissingTritonVariant);
    try refused(&other, error.OutOfDeviceMemory);
    try std.testing.expectError(error.DeviceFault, refused(&other, error.DeviceFault)); // a sticky fault: broken already
    try std.testing.expectEqual(@as(usize, 0), other.asked);
}

/// A failure of the TP pair itself, after which neither rank can run another primitive: the collectives poisoned
/// (coll.Error), the control link gone, the ranks out of step.
fn broken(err: anyerror) bool {
    return switch (err) {
        error.CollectiveFailed, error.PeerLost, error.Timeout, error.Mismatch, error.Aborted, error.PeerDown, error.OutOfStep, error.FrameTooLong => true,
        // a sticky device fault (illegal address, launch failure): every later call fails, so the pair restarts
        error.DeviceFault => true,
        error.GpuContextFailed => true, // (refused: a failed GPU call that left the device faulted)
        else => false,
    };
}

/// Rank 0's side of U47: when a primitive fails because the pair is broken, the request in flight still gets its error,
/// then the process exits (status 3) half a second later, freeing its GPU memory and telling the launcher; rank 1 sees
/// the control link close (or its own collective fail) and exits too. Called from the backend's errdefers.
fn ended(err: anyerror) void {
    if (!broken(err) or exiting.swap(true, .acq_rel)) return;
    std.log.err("dsv41: the TP pair failed ({s}); rank 0 exits", .{@errorName(err)});
    const t = std.Thread.spawn(.{}, exitSoon, .{}) catch pair_exit.now();
    t.detach();
}

var exiting: std.atomic.Value(bool) = .init(false);

/// Rank 0's watch on the control links, one to each follower (rank 1, or ranks 1-3 on the four-node split). Rank 0
/// reads them only inside a request, so a follower that went away while the pair was idle (its box rebooted, the
/// process killed) was seen only by the next request, and /health answered 200 until then. Every 250 ms the watch
/// peeks at each link; a follower gone ends the pair as a failed primitive does (ended: /health 503, then rank 0
/// exits). Lanes.deinit halts it before telling the followers done.
const PeerWatch = struct {
    var stop: std.atomic.Value(bool) = .init(false);
    var thread: ?std.Thread = null;

    /// `followers` is Model.followers(): the model's own links, which outlive the watch (deinit halts it first).
    fn start(followers: []const ?link.Link) void {
        stop.store(false, .release);
        thread = std.Thread.spawn(.{}, run, .{followers}) catch |e| blk: {
            std.log.warn("dsv41: no watch on the control links ({s}); a lost follower shows at the next request", .{@errorName(e)});
            break :blk null;
        };
    }

    fn run(followers: []const ?link.Link) void {
        const tick: std.c.timespec = .{ .sec = 0, .nsec = 250 * std.time.ns_per_ms };
        while (!stop.load(.acquire)) {
            _ = std.c.nanosleep(&tick, null);
            if (stop.load(.acquire)) return;
            for (followers, 1..) |l, rank| if (l) |f| if (f.peerGone()) {
                std.log.err("dsv41: rank {d}'s end of the control link closed", .{rank});
                ended(error.PeerDown);
                return;
            };
        }
    }

    fn halt() void {
        stop.store(true, .release);
        if (thread) |t| t.join();
        thread = null;
    }
};

/// sf-disk's counts (hits, misses, saved, skipped, failed, evicted) and bytes as of rank 0's last prompt pass.
var disk_counts: [7]std.atomic.Value(u64) = @splat(.init(0));
var disk_seen: std.atomic.Value(bool) = .init(false);

fn publishDisk(d: *const disk_mod.Disk) void {
    const c = d.tier.counts;
    for ([_]u64{ c.hits, c.misses, c.saved, c.skipped, c.failed, c.evicted, d.tier.bytes }, &disk_counts) |v, *x| x.store(v, .monotonic);
    disk_seen.store(true, .release);
}

/// sf-disk's counts as of rank 0's last prompt pass (any thread); false before the tier opened on rank 0.
pub fn diskCounts(out: *[7]u64) bool {
    if (!disk_seen.load(.acquire)) return false;
    for (out, &disk_counts) |*o, *x| o.* = x.load(.monotonic);
    return true;
}

/// Whether ended() saw the pair fail: rank 0 exits within half a second.
pub fn pairFailed() bool {
    return exiting.load(.acquire);
}

fn exitSoon() void {
    const ts: std.c.timespec = .{ .sec = 0, .nsec = 500 * std.time.ns_per_ms };
    _ = std.c.nanosleep(&ts, null);
    pair_exit.now();
}

/// A follower's verify times with Model.prof (a profile on ranks 1-3: rounds, issue and wall ns summed).
pub var follow_prof: struct { rounds: u64 = 0, enqueue: u64 = 0, forward: u64 = 0 } = .{};

/// Rank 1 (each of ranks 1-3 on the four-node split): the primitives rank 0 sends, run in order until it says done.
pub fn follow(gpa: std.mem.Allocator, m: *Model) !void {
    // sf-disk: this rank's tier, opened at rank 0's first disk_sync (rank 0 waits then); writes finish before return
    var disk_settings: ?disk_mod.Settings = if (m.world == 2 and gpu.backend == .hip) disk_mod.Settings.fromEnv(gpa) else null;
    defer if (disk_settings) |s| gpa.free(s.dir);
    var held: Held(gpu.DeviceBuffer, disk_mod.Disk) = .{};
    defer held.release(gpa);
    return followEnd(&held, m, followHeld(gpa, m, &held, &disk_settings));
}

/// follow's loop, with what it keeps on the GPU in `held`.
fn followHeld(gpa: std.mem.Allocator, m: *Model, held: *Held(gpu.DeviceBuffer, disk_mod.Disk), disk_settings: *?disk_mod.Settings) !void {
    const peer = m.peer();
    // a frame: the ids of a full pool and 64 KiB (image rows, or a prompt's picture digests)
    const buf = try gpa.alloc(u8, (m.pool_cap + 1) * 4 + (1 << 16));
    defer gpa.free(buf);
    var seqs: [max_streams]std.ArrayList(i32) = @splat(.empty);
    defer for (&seqs) |*q| q.deinit(gpa);
    var win_ids: [max_streams]std.ArrayList(i32) = @splat(.empty);
    defer for (&win_ids) |*q| q.deinit(gpa);
    var built: Built = .{};
    var step: u64 = 0;
    var slot: usize = 0;
    var plan_diffs: u64 = 0; // chunks whose read-ahead plan here differed from rank 0's (the warning: oftenEnough)
    var img_rows: std.ArrayList(u8) = .empty; // a prompt's image rows as their pieces come
    defer img_rows.deinit(gpa);
    var img_spans: std.ArrayList(Span) = .empty; // and their spans
    defer img_spans.deinit(gpa);
    var aside: AsideSpans = .{}; // the image spans of a pass set aside for a cut-in
    defer aside.spans.deinit(gpa);
    const img_keep = model.image_rows_default * m.cfg.hidden * 2; // the bytes img_rows keeps between prompts
    var pictures: FollowKey = .{}; // a prompt with images: its cache key (made from rank 0's spans)
    defer pictures.deinit(gpa);
    const kept = &held.kept;
    var sync_keys: std.ArrayList(pd.Key) = .empty;
    defer sync_keys.deinit(gpa);
    var passes: Passes = .{}; // the prompt pass paused (fill_pause) for the other streams' rounds, or for a cut-in
    while (true) {
        // the next primitive, polled for 20 ms before the read blocks (rank 0 sends it a fraction of a millisecond
        // after this rank's GPU goes idle in a decode; a sleeping thread would add its core's wake-up to every frame)
        var r: Reader = .{ .b = try peer.recvSpin(buf, 20 * std.time.ns_per_ms) };
        const kind: Kind = switch (try r.int(u8)) {
            1 => .fill_begin,
            2 => .fill_chunk,
            3 => .verify,
            4 => .pass,
            5 => .snap_save,
            6 => .snap_restore,
            7 => .snap_drop,
            8 => .fill_images,
            9 => .done,
            10 => .disk_sync,
            11 => .disk_save,
            12 => .disk_drop,
            13 => .disk_load,
            14 => .disk_outcome,
            15 => .disk_rows,
            16 => .fill_pause,
            17 => .fill_end,
            18 => .fill_resume,
            else => return error.BadFrame,
        };
        if (try r.int(u64) != step) return error.OutOfStep;
        step += 1;
        // a chunk's read-ahead of the next is done before anything that ends the prompt pass (its ids may change)
        const was_aside = passes.aside;
        followPassEnd(m, held.disk, &passes, kind);
        try aside.keep(gpa, m, kind, was_aside, &passes);
        switch (kind) {
            .fill_begin => {
                const b = try followBegin(gpa, &r, &seqs, held.disk, &passes, &pictures);
                slot = b.slot;
                if (m.short) |*sv| sv.lists.begin(slot);
                dropImageRows(gpa, &img_rows, img_keep);
                notePass(m, step - 1, 1, seqs[slot].items.len, slot, b.base, "");
                try followView(m, &seqs, slot, b.base);
            },
            .fill_chunk => {
                const f = try ChunkFrame.read(&r);
                try r.end();
                passes.paused = false;
                if (f.start + f.n > seqs[slot].items.len) return error.BadChunk;
                if (f.pre_read != m.preRead(f.start, f.n)) {
                    plan_diffs += 1;
                    if (oftenEnough(plan_diffs)) std.log.warn("lanes: step {d} rank 1: its Engram read-ahead plan for the chunk at {d} differs from rank 0's ({}); rank 0's orders the gathers ({d} such chunks so far)", .{ step - 1, f.start, f.pre_read, plan_diffs });
                }
                _ = m.fillChunk(seqs[slot].items[0 .. f.start + f.n], f.start, f.n, f.replay, f.pre_read) catch |err| try refused(m, err);
            },
            .verify => {
                const nw = try r.int(u32);
                if (nw == 0 or nw > max_streams) return error.BadFrame;
                const hv = try r.int(u8);
                if (hv > @intFromEnum(round.HeadMode.check_candidates)) return error.BadFrame;
                const head: round.HeadMode = @enumFromInt(hv);
                const want = try r.int(u32);
                if (want > sampling.max_candidates) return error.BadFrame;
                var wins: [max_streams]Win = undefined;
                for (0..nw) |k| {
                    const s: usize = try r.int(u32);
                    const base: usize = @intCast(try r.int(u64));
                    const end: usize = @intCast(try r.int(u64));
                    const start: usize = @intCast(try r.int(u64));
                    const absorb = try r.int(u8) != 0;
                    try r.ids(gpa, &win_ids[k]);
                    wins[k] = .{ .slot = s, .base = base, .end = end, .start = start, .absorb = absorb, .ids = win_ids[k].items };
                }
                try r.end();
                var rows = try built.build(gpa, &seqs, wins[0..nw]);
                rows.want = want;
                m.verify(rows, built.absorb[0..nw], .none, head) catch |err| try refused(m, err);
                if (m.prof) {
                    follow_prof.rounds += 1;
                    follow_prof.enqueue += m.t_enqueue;
                    follow_prof.forward += m.t_forward;
                }
            },
            .pass => {
                const f = try PassFrame.read(&r, m.short != null);
                try r.end();
                const t0 = m.now();
                if (m.short) |*sv| if (!try sv.lists.follow(&seqs, f.tokens[0..f.n], f.q0[0..f.n], f.slots[0..f.n], f.list)) {
                    if (oftenEnough(sv.lists.differ)) std.log.warn("lanes: step {d} rank 1: its list of the chats' tokens ({d}) is not rank 0's ({d}); the drafts are the best of both ranks' lists ({d} such passes so far)", .{ step - 1, sv.lists.now.count, f.list.count, sv.lists.differ });
                };
                if (m.pass(f.tokens[0..f.n], f.q0[0..f.n], f.slots[0..f.n], f.steps, f.draftKeys(), f.list.base != 0)) |_| {
                    m.dr.?.logPass(1, &.{}, @as(f64, @floatFromInt(m.now() - t0)) / 1e6);
                } else |err| try refused(m, err);
            },
            .fill_images => if (try followImages(gpa, &r, m, &img_spans, &img_rows)) {
                // rank 0 sets these rows after sending them; refusing here would split the ranks: the follower ends
                const set = if (testFault(.set_images)) error.InjectedFault else m.setImages(img_spans.items, img_rows.items);
                set catch |err| {
                    std.log.err("lanes: rank 1 could not take the prompt's image rows ({s}); the follower ends", .{@errorName(err)});
                    return err;
                };
                dropImageRows(gpa, &img_rows, img_keep);
            },
            .snap_save => {
                const id = try r.int(u64);
                const s: usize = try r.int(u32);
                try r.end();
                if (s >= max_streams) return error.BadSlot;
                var b = try m.snapTake();
                m.snapCopy(s, b.ptr, true) catch |err| {
                    try refused(m, err); // (a failed device's buffer is left: its free could wait on it)
                    b.free();
                    continue;
                };
                try kept.put(gpa, id, b);
            },
            .snap_restore => {
                const id = try r.int(u64);
                const s: usize = try r.int(u32);
                if (s >= max_streams) return error.BadSlot;
                const from: usize = @intCast(try r.int(u64));
                const to: usize = @intCast(try r.int(u64));
                const at: usize = @intCast(try r.int(u64));
                try r.end();
                const b = kept.get(id) orelse return error.UnknownSnapshot; // rank 0 restores only states both ranks keep
                std.log.info("lanes: step {d} rank 1 restores state {d} at {d} into slot {d}, extent {d} from {d}", .{ step - 1, id, at, s, to, from });
                if (from != to) m.copyExtent(from, to, at) catch |err| try refused(m, err);
                m.snapCopy(s, b.ptr, false) catch |err| try refused(m, err);
            },
            .snap_drop => {
                const id = try r.int(u64);
                try r.end();
                try held.drop(m, id);
            },
            .disk_sync => {
                const total = try r.int(u32);
                const off = try r.int(u32);
                const n = try r.int(u32);
                if (off != sync_keys.items.len or @as(u64, off) + n > total) return error.BadFrame;
                for (0..n) |_| try sync_keys.append(gpa, try r.key());
                try r.end();
                if (sync_keys.items.len == total) {
                    if (held.disk == null) if (disk_settings.*) |ds| {
                        disk_settings.* = null; // (the tier owns its dir now, or freed it)
                        held.disk = disk_mod.Disk.open(gpa, m, ds);
                        try held.healthy(m); // (the tier's open, write and load swallow a GPU failure)
                    };
                    try followSync(gpa, held.disk, sync_keys.items, peer);
                    sync_keys.clearRetainingCapacity();
                }
            },
            .disk_rows => {
                const s: usize = try r.int(u32);
                const base: usize = @intCast(try r.int(u64));
                const j0 = try r.int(u32);
                const j1 = try r.int(u32);
                try r.end();
                const d = held.disk orelse continue;
                if (s != slot or j0 == 0 or j1 < j0 or j1 > d.chain.items.len or !d.passing) continue;
                const keys = d.chain.items[j0 - 1 .. j1];
                var p = d.tier.plan(keys, false, true) catch continue;
                defer p.deinit(gpa);
                if (p.result == .ok and p.runs.len > 0) _ = d.write(&p, keys, j0, base, null);
                try held.healthy(m);
            },
            .disk_save => {
                const key = try r.key();
                const k = try r.int(u32);
                const id = try r.int(u64);
                const s: usize = try r.int(u32);
                const base: usize = @intCast(try r.int(u64));
                try r.end();
                const d = held.disk orelse continue;
                if (s != slot or k == 0 or k > d.chain.items.len or !std.mem.eql(u8, &d.chain.items[k - 1], &key)) {
                    d.line("event=save result=skipped reason=hash tokens={d} key={s}", .{ k * model.chunk_rows, &pd.short(key) });
                    continue;
                }
                const b = kept.get(id) orelse {
                    d.line("event=save result=skipped reason=nostate tokens={d} key={s}", .{ k * model.chunk_rows, &pd.short(key) });
                    continue;
                };
                const keys = d.chain.items[0..k];
                var p = d.tier.plan(keys, true, false) catch continue;
                defer p.deinit(gpa);
                switch (p.result) {
                    .skip => |why| d.line("event=save result=skipped reason={s} tokens={d} key={s} skipped={d}", .{ @tagName(why), k * model.chunk_rows, &pd.short(key), d.tier.counts.skipped }),
                    .ok => _ = d.write(&p, keys, 1, base, b.ptr),
                }
                try held.healthy(m);
            },
            .disk_drop => {
                const keys = try r.keys(gpa);
                defer gpa.free(keys);
                try r.end();
                if (held.disk) |d| d.tier.drop(keys);
            },
            .disk_load => {
                const key = try r.key();
                const k = try r.int(u32);
                const s: usize = try r.int(u32);
                const base: usize = @intCast(try r.int(u64));
                try r.end();
                if (s >= max_streams) return error.BadSlot;
                const t0 = m.now();
                var bytes: u64 = 0;
                const st: pd.Load = if (held.disk) |d| d.load(s, base, key, k, &bytes) else .bad;
                if (held.disk) |d| d.line("event=load result={s} tokens={d} bytes={d} ms={d} key={s}", .{ @tagName(st), k * model.chunk_rows, bytes, (m.now() - t0) / std.time.ns_per_ms, &pd.short(key) });
                try held.healthy(m);
                try peer.send(&.{@intFromEnum(st)}); // rank 0 waits for it, whatever happened here
            },
            .disk_outcome => {
                const key = try r.key();
                const v = try r.int(u8);
                try r.end();
                if (v > 2) return error.BadFrame;
                if (held.disk) |d| d.finish(key, @enumFromInt(v));
            },
            .fill_pause => {
                try r.end();
                m.joinAhead(); // (rank 0 joins its own here: the next chunk reads its Engram rows itself)
                passes.paused = true;
            },
            .fill_resume => {
                slot = try followResume(m, &r, &seqs, &passes);
                try aside.restore(m);
                std.log.info("lanes: step {d} rank 1 resumes the paused pass in slot {d}", .{ step - 1, slot });
            },
            .fill_end => try r.end(), // (the pass ended above)
            .done => {
                try r.end();
                return;
            },
        }
    }
}

/// Rank 1's side of the startup reconcile: its tier usable or not, a bitmap of rank 0's states it has; the rest go.
fn followSync(gpa: std.mem.Allocator, disk: ?*disk_mod.Disk, keys: []const pd.Key, peer: link.Link) !void {
    var reply: std.ArrayList(u8) = .empty;
    defer reply.deinit(gpa);
    try reply.append(gpa, @intFromBool(disk != null));
    var nb: [4]u8 = undefined;
    std.mem.writeInt(u32, &nb, @intCast(keys.len), .little);
    try reply.appendSlice(gpa, &nb);
    if (disk) |d| {
        const map = try pd.bitmap(gpa, d.tier, keys);
        defer gpa.free(map);
        try reply.appendSlice(gpa, map);
        var listed: std.AutoHashMapUnmanaged(pd.Key, void) = .empty;
        defer listed.deinit(gpa);
        for (keys) |k| try listed.put(gpa, k, {});
        const mine = try d.tier.completeKeys();
        defer gpa.free(mine);
        var dropped: usize = 0;
        for (mine) |k| if (!listed.contains(k)) {
            d.tier.drop(&.{k});
            dropped += 1;
        };
        d.line("event=reconcile states={d} dropped={d}", .{ mine.len - dropped, dropped });
    } else try reply.appendNTimes(gpa, 0, (keys.len + 7) / 8);
    try peer.send(reply.items);
}

test "draft chances are the prefix survivals chooseK sums" {
    var out: [3]f64 = undefined;
    survivals(&.{ 0.0, 0.0, 2.0 }, &out);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), out[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), out[1], 1e-12);
    try std.testing.expectApproxEqAbs(0.25 / (1.0 + @exp(@as(f64, -2.0))), out[2], 1e-12);
}

test "TF_DS_DRAFT_MARGIN: a landing chance is the stated formula; no finite margin or confidence or a negative margin, the confidence's sigmoid" {
    const t: MarginChance = .{ .b = .{ 0.5, 0.75, -0.25, 0.125, 0.3, -0.05, 0.2 }, .s = .{ 0, 0.1, 0.2, 0.3, 0.4, 0.4, 0.4, 0.4 } };
    // margin 0.95: m = log 1 = 0
    try std.testing.expectApproxEqAbs(@as(f64, 0.5 + 0.75 * 2.0 + 0.2), t.logit(2.0, 0.95, 2, false), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5 + 0.75 * 2.0 + 0.2 + 0.2), t.logit(2.0, 0.95, 2, true), 1e-6);
    // the confidence held within 12, and every term of the margin
    const m = @log(@as(f64, 3.05));
    try std.testing.expectApproxEqAbs(0.5 + 0.75 * 12.0 - 0.25 * m + 0.125 * m * m + 0.3 * m - 0.05 * 12.0 * m + 0.2, t.logit(40.0, 3.0, 0, true), 1e-6);
    try std.testing.expectApproxEqAbs(0.5 - 0.75 * 12.0 - 0.25 * m + 0.125 * m * m + 0.05 * 12.0 * m, t.logit(-40.0, 3.0, 0, false), 1e-6);
    try std.testing.expect(std.math.isFinite(t.logit(0, 0, 0, true))); // a tie
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    for ([_]f32{ nan, inf, -inf, -1e-6, -0.04, -0.05, -3 }) |x| try std.testing.expectEqual(@as(f64, 1.5), t.logit(1.5, x, 3, true));
    for ([_]f32{ inf, -inf }) |x| try std.testing.expectEqual(@as(f64, x), t.logit(x, 1.0, 3, true));
    // the switch off: survivals' bits
    const conf = [_]f32{ 1.7, -0.3, 14.5, -13.0, 0.0 };
    var a: [5]f64 = undefined;
    var b: [5]f64 = undefined;
    survivals(&conf, &a);
    for ([_]bool{ false, true }) |hot| {
        marginSurvivals(&conf, &@as([5]f32, @splat(nan)), hot, &b);
        try std.testing.expectEqualSlices(f64, &a, &b);
    }
    // one draft without a margin, or with a negative one, falls back alone
    for ([_]f32{ nan, -2 }) |x| {
        marginSurvivals(conf[0..2], &.{ 1.0, x }, true, b[0..2]);
        try std.testing.expectApproxEqAbs(b[0] / (1.0 + @exp(@as(f64, 0.3))), b[1], 1e-6);
    }
}

test "a NaN confidence drafts nothing from its place on and leaves the other streams' drafts alone; any other, the plain formula's bits" {
    const gpa = std.testing.allocator;
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    var costs: lanes.table.Table = .{};
    defer costs.deinit(gpa);
    for (1..17) |rows| try costs.put(gpa, @intCast(rows), 28.0 + 5.0 * @as(f64, @floatFromInt(rows)));
    // two streams of four drafts; the first's third confidence, then its first, is a NaN
    const good = [_]f32{ 3, 2.5, 2, 1.5 };
    for ([_]usize{ 2, 0 }) |at| for ([_]f32{ nan, 1.0 }) |margin| {
        var bad = good;
        bad[at] = nan;
        var a: [4]f64 = undefined;
        var b: [4]f64 = undefined;
        marginSurvivals(&bad, &@as([4]f32, @splat(margin)), true, &a);
        marginSurvivals(&good, &@as([4]f32, @splat(margin)), true, &b);
        try std.testing.expectEqualSlices(f64, b[0..at], a[0..at]);
        for (a[at..]) |p| try std.testing.expectEqual(@as(f64, 0), p);
        for ([_]?f64{ null, 0.05 }) |rate| {
            const got = try lanes.allocate.allocatePriced(gpa, &.{ 1, 1 }, &.{ &a, &b }, &costs, 1.0, 16, rate);
            defer gpa.free(got);
            const want = try lanes.allocate.allocatePriced(gpa, &.{ 1, 1 }, &.{ a[0..at], &b }, &costs, 1.0, 16, rate);
            defer gpa.free(want);
            try std.testing.expectEqualSlices(u32, want, got);
            try std.testing.expect(got[0] <= at and got[1] > 0);
        }
    };
    // without a NaN confidence: the bits of the formula as it was, so the allocation's decisions too
    var prng: std.Random.DefaultPrng = .init(11);
    const rnd = prng.random();
    for (0..20000) |_| {
        var conf: [5]f32 = undefined;
        var margins: [5]f32 = undefined;
        for (&conf, &margins) |*c, *m| {
            c.* = switch (rnd.uintLessThan(u32, 16)) {
                0 => inf,
                1 => -inf,
                2 => 2000 * (rnd.float(f32) - 0.5),
                else => 30 * (rnd.float(f32) - 0.5),
            };
            m.* = switch (rnd.uintLessThan(u32, 8)) {
                0 => nan,
                1 => inf,
                2 => -rnd.float(f32),
                else => 8 * rnd.float(f32),
            };
        }
        const hot = rnd.boolean();
        var got: [5]f64 = undefined;
        var surv: f64 = 1.0;
        marginSurvivals(&conf, &margins, hot, &got);
        for (conf, margins, got, 0..) |c, m, g, j| {
            surv *= 1.0 / (1.0 + exp(-MarginChance.table.logit(c, m, j, hot)));
            try std.testing.expectEqual(@as(u64, @bitCast(surv)), @as(u64, @bitCast(g)));
        }
        surv = 1.0;
        survivals(&conf, &got);
        for (conf, got) |c, g| {
            surv *= 1.0 / (1.0 + exp(-@as(f64, c)));
            try std.testing.expectEqual(@as(u64, @bitCast(surv)), @as(u64, @bitCast(g)));
        }
    }
}

test "a lane's held drafts keep their confidences and margins together" {
    var l: Lane = .{ .slot = 0, .base = 0, .end = 0 };
    l.hold(&.{ 11, 12, 13, 14, 15 }, &.{ 1, 2, 3, 4, 5 }, &.{ 0.1, 0.2, 0.3, 0.4, 0.5 }, 4, true);
    try std.testing.expectEqual(@as(usize, 4), l.nheld);
    try std.testing.expectEqualSlices(u32, &.{ 11, 12, 13, 14 }, l.held[0..4]);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, l.confs[0..4]);
    try std.testing.expectEqualSlices(f32, &.{ 0.1, 0.2, 0.3, 0.4 }, l.margins[0..4]);
    try std.testing.expect(l.hot);
    // the next pass's replace all of them
    l.hold(&.{ 21, 22 }, &.{ -1, -2 }, &.{ std.math.nan(f32), 7 }, 2, false);
    try std.testing.expectEqual(@as(usize, 2), l.nheld);
    try std.testing.expectEqualSlices(u32, &.{ 21, 22 }, l.held[0..2]);
    try std.testing.expectEqualSlices(f32, &.{ -1, -2 }, l.confs[0..2]);
    try std.testing.expect(std.math.isNan(l.margins[0]) and l.margins[1] == 7 and !l.hot);
}

test "extents take the first chunk-aligned gap" {
    const used = [_][2]usize{ .{ 0, 4096 }, .{ 6144, 8192 } };
    try std.testing.expectEqual(@as(?usize, 4096), place(&used, 2048, 1 << 20));
    try std.testing.expectEqual(@as(?usize, 8192), place(&used, 4096, 1 << 20));
    try std.testing.expectEqual(@as(?usize, 0), place(&.{}, 2048, 2048));
    try std.testing.expectEqual(@as(?usize, null), place(&used, 4096, 10240));
}

test "a frame's fields read back as written" {
    const gpa = std.testing.allocator;
    var w: Wire = .{};
    defer w.deinit(gpa);
    try w.begin(gpa, .verify, 7);
    try w.int(gpa, u64, 1 << 40);
    try w.ids(gpa, &.{ 1, -2, 129279 });
    var r: Reader = .{ .b = w.buf.items };
    try std.testing.expectEqual(@as(u8, @backingInt(Kind.verify)), try r.int(u8));
    try std.testing.expectEqual(@as(u64, 7), try r.int(u64));
    try std.testing.expectEqual(@as(u64, 1 << 40), try r.int(u64));
    var got: std.ArrayList(i32) = .empty;
    defer got.deinit(gpa);
    try r.ids(gpa, &got);
    try std.testing.expectEqualSlices(i32, &.{ 1, -2, 129279 }, got.items);
    try std.testing.expectError(error.ShortFrame, r.int(u8));
}

test "a list of ids followed by fields reads back; a count its frame does not hold is refused before any allocation" {
    const gpa = std.testing.allocator;
    var w: Wire = .{};
    defer w.deinit(gpa);
    try w.begin(gpa, .verify, 3);
    try w.ids(gpa, &.{ 5, -6, 7 });
    try w.int(gpa, u64, 42); // a verify window's ids are followed by the next window's fields
    var r: Reader = .{ .b = w.buf.items[9..] }; // past the kind and the step
    var got: std.ArrayList(i32) = .empty;
    defer got.deinit(gpa);
    try r.ids(gpa, &got);
    try std.testing.expectEqualSlices(i32, &.{ 5, -6, 7 }, got.items);
    try std.testing.expectEqual(@as(u64, 42), try r.int(u64));
    try r.end();
    const after = w.buf.items[13..]; // the ids' and the u64's bytes
    // an allocator that fails every allocation: a refusal before resizing is BadFrame, not OutOfMemory
    var none = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    var out: std.ArrayList(i32) = .empty;
    const cases = [_]struct { n: u32, bytes: usize }{
        .{ .n = 3, .bytes = 8 }, // short
        .{ .n = 3, .bytes = 11 }, // a partial id
        .{ .n = 6, .bytes = 20 }, // the fields after it do not make up the rest
        .{ .n = std.math.maxInt(u32), .bytes = 20 }, // a count from an out-of-step frame
    };
    for (cases) |cs| {
        var f: std.ArrayList(u8) = .empty;
        defer f.deinit(gpa);
        var nb: [4]u8 = undefined;
        std.mem.writeInt(u32, &nb, cs.n, .little);
        try f.appendSlice(gpa, &nb);
        try f.appendSlice(gpa, after[0..cs.bytes]);
        var rb: Reader = .{ .b = f.items };
        try std.testing.expectError(error.BadFrame, rb.ids(none.allocator(), &out));
    }
}

test "a round's rows: each window at its positions, its ids written over the rejected rows" {
    const gpa = std.testing.allocator;
    var seqs: [max_streams]std.ArrayList(i32) = @splat(.empty);
    defer for (&seqs) |*q| q.deinit(gpa);
    try seqs[0].appendSlice(gpa, &.{ 10, 11, 12, 13, 99, 98 }); // positions 4.. hold a rejected window
    try seqs[2].appendSlice(gpa, &.{ 20, 21 });
    var b: Built = .{};
    const rows = try b.build(gpa, &seqs, &.{
        .{ .slot = 0, .base = 0, .end = 4096, .start = 4, .absorb = true, .ids = &.{ 14, 15 } },
        .{ .slot = 2, .base = 4096, .end = 8192, .start = 2, .absorb = false, .ids = &.{22} },
    });
    try std.testing.expectEqualSlices(i64, &.{ 14, 15, 22 }, rows.ids);
    try std.testing.expectEqualSlices(i64, &.{ 4, 5, 2 }, rows.pos);
    try std.testing.expectEqualSlices(i64, &.{ 0, 0, 2 }, rows.slots.?);
    try std.testing.expectEqualSlices(i64, &.{ 4096, 4096, 8192 }, rows.ends.?);
    try std.testing.expectEqualSlices(i32, &.{ 10, 11, 12, 13, 14, 15 }, rows.windows.?[0].seq);
    try std.testing.expectEqualSlices(i32, &.{ 20, 21, 22 }, rows.windows.?[1].seq);
    try std.testing.expectEqual(@as(usize, 2), rows.windows.?[1].row);
    try std.testing.expectError(error.SequenceGap, b.build(gpa, &seqs, &.{.{ .slot = 1, .base = 0, .end = 2048, .start = 3, .absorb = false, .ids = &.{1} }}));
}

test "greedy draws take the first largest logit" {
    const row = [_]f32{ 0.5, 2.0, -1.0, 2.0 };
    try std.testing.expectEqual(@as(u32, 1), try draw(&row, 9, null));
    try std.testing.expectEqual(@as(u32, 1), try draw(&row, 9, .{ .seed = 3, .temperature = 0 }));
}

test "retained histories preserve their replay and output reservations (PR #10: eight 100K histories)" {
    var m: Model = undefined;
    m.pool_cap = 1 << 20;
    var ln: Lanes = .{ .gpa = std.testing.allocator, .m = &m, .peer = null };
    defer ln.snaps.deinit(std.testing.allocator);
    var snapshots: [8]Snap = undefined;
    for (&snapshots, 0..) |*sn, i| {
        const base = try ln.placeKept(&.{}, 102400, null);
        try std.testing.expectEqual(i * (102400 + growth_rows), base); // each with room to grow while the pool allows
        sn.* = .{ .id = i, .at = 98304, .base = base, .end = base + 102400, .buf = undefined };
        try ln.snaps.append(std.testing.allocator, sn);
    }
    // All eight 100K histories can resume within their reservations without invalidating a neighbor.
    for (&snapshots) |*sn| {
        try std.testing.expect(!ln.keptOver(sn.base + sn.at, sn.end, sn, &.{}, &.{}));
        ln.staleOver(sn.base + sn.at, sn.end, sn);
    }
    for (snapshots) |sn| try std.testing.expect(!sn.stale);
    // a larger continuation resumes in place within its room to grow
    try std.testing.expect(!ln.keptOver(snapshots[0].at, 104448, &snapshots[0], &.{}, &.{}));
    // past that room it would overwrite the next cached prefix, so it relocates
    try std.testing.expect(ln.keptOver(snapshots[0].at, 102400 + growth_rows + 2048, &snapshots[0], &.{}, &.{}));
    // At genuine capacity pressure, kept states may still be evicted; a live range never is.
    const live = [_][2]usize{.{ 0, 102400 }};
    try std.testing.expectEqual(@as(usize, 102400), try ln.placeKept(&live, 409600, null));
    try std.testing.expect(ln.snaps.items[1].stale and ln.snaps.items[3].stale);
    try std.testing.expect(!ln.snaps.items[4].stale);
    try std.testing.expect(!ln.snaps.items[0].stale); // its rows lie in the live stream: that stream holds the room
}

test "a resume from a shared cut moves when another conversation's longer state lies past it in that extent" {
    const c = model.chunk_rows;
    var m: Model = undefined;
    m.pool_cap = 16 * c;
    var ln: Lanes = .{ .gpa = std.testing.allocator, .m = &m, .peer = null };
    defer ln.snaps.deinit(std.testing.allocator);
    // the first conversation's prompt: a shared start of 2 chunks, then its own 3 chunks
    const first = try std.testing.allocator.alloc(u32, 6 * c);
    defer std.testing.allocator.free(first);
    for (first, 0..) |*t, i| t.* = @intCast(i % 1000);
    // a second conversation: the same 2 chunks, then its own text
    const second = try std.testing.allocator.dupe(u32, first);
    defer std.testing.allocator.free(second);
    for (second[2 * c ..]) |*t| t.* +%= 7;
    var cut: Snap = .{ .id = 1, .at = 2 * c, .base = 0, .end = 8 * c, .path = pathKey(first[0 .. 2 * c], &.{}), .buf = undefined };
    var history: Snap = .{ .id = 2, .at = 5 * c, .base = 0, .end = 8 * c, .path = pathKey(first[0 .. 5 * c], &.{}), .buf = undefined };
    try ln.snaps.append(std.testing.allocator, &cut);
    try ln.snaps.append(std.testing.allocator, &history);
    // the second conversation resuming the cut in place would overwrite the first one's history: it moves
    try std.testing.expect(ln.keptOver(cut.base + cut.at, cut.base + 8 * c, &cut, second, &.{}));
    // the first conversation's own next turn (its history extended) may resume the cut in place: the rows are its own
    try std.testing.expect(!ln.keptOver(cut.base + cut.at, cut.base + 8 * c, &cut, first, &.{}));
    // a prompt shorter than the longer state is not on its path either
    try std.testing.expect(ln.keptOver(cut.base + cut.at, cut.base + 8 * c, &cut, first[0 .. 4 * c], &.{}));
    // moved: the copy goes clear of both states' extents, and neither goes stale
    try std.testing.expectEqual(@as(usize, 8 * c), try ln.placeKept(&.{}, 8 * c, &cut));
    try std.testing.expect(!cut.stale and !history.stale);
}

test "two prompts alike but for a same-size picture are on different paths: neither resumes in place over the other's states" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    m.pool_cap = 16 * c;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    defer ln.snaps.deinit(gpa);
    // the same ids for both: text, then a picture's span across the second chunk's end, then text
    const ids = try gpa.alloc(u32, 6 * c);
    defer gpa.free(ids);
    for (ids, 0..) |*t, i| t.* = @intCast(i % 1000);
    const at = 2 * c - 100;
    @memset(ids[at..][0..300], 128815);
    const sa = [_]image_key.KeySpan{.{ .at = at, .len = 300, .digest = image_key.imageDigest("picture A") }};
    const sb = [_]image_key.KeySpan{.{ .at = at, .len = 300, .digest = image_key.imageDigest("picture B") }};
    const ka = try image_key.keyIds(gpa, ids, &sa);
    defer gpa.free(ka);
    const kb = try image_key.keyIds(gpa, ids, &sb);
    defer gpa.free(kb);
    // a state before the picture is on both paths; one inside its span or past it is one picture's only
    try std.testing.expectEqual(pathKey(ka[0..c], &sa), pathKey(kb[0..c], &sb));
    try std.testing.expectEqual(pathKey(ids[0..c], &.{}), pathKey(ka[0..c], &sa));
    for ([_]usize{ 2 * c, 3 * c, 5 * c }) |n| try std.testing.expect(pathKey(ka[0..n], &sa) != pathKey(kb[0..n], &sb));
    // the whole digests decide, not the 31-bit key ids alone: A's key ids with B's picture are off A's path
    try std.testing.expect(pathKey(ka[0 .. 3 * c], &sa) != pathKey(ka[0 .. 3 * c], &sb));
    // conversation A kept the cut before the picture and its history past it, in one extent
    var cut: Snap = .{ .id = 1, .at = c, .base = 0, .end = 8 * c, .path = pathKey(ka[0..c], &sa), .buf = undefined };
    var history: Snap = .{ .id = 2, .at = 5 * c, .base = 0, .end = 8 * c, .path = pathKey(ka[0 .. 5 * c], &sa), .buf = undefined };
    try ln.snaps.append(gpa, &cut);
    try ln.snaps.append(gpa, &history);
    // B resumes the cut (it holds no picture): in place it would write over A's history, so it moves
    try std.testing.expect(ln.keptOver(cut.base + cut.at, cut.base + 8 * c, &cut, kb, &sb));
    // A's own next turn resumes in place
    try std.testing.expect(!ln.keptOver(cut.base + cut.at, cut.base + 8 * c, &cut, ka, &sa));
    // and the other way round: B's history in the extent, A resuming the cut
    history.path = pathKey(kb[0 .. 5 * c], &sb);
    try std.testing.expect(ln.keptOver(cut.base + cut.at, cut.base + 8 * c, &cut, ka, &sa));
    try std.testing.expect(!ln.keptOver(cut.base + cut.at, cut.base + 8 * c, &cut, kb, &sb));
    // moved: the copy goes clear of both states, and neither goes stale
    try std.testing.expectEqual(@as(usize, 8 * c), try ln.placeKept(&.{}, 8 * c, &cut));
    try std.testing.expect(!cut.stale and !history.stale);
}

test "a state inside a reply: on the next turn's path by its ids; a turn without that reply resumes before it in place" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    m.pool_cap = 32 * c;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    defer ln.snaps.deinit(gpa);
    const turn = try gpa.alloc(u32, 6 * c); // the prompt (2.5 chunks, a picture in it), its reply, a new message
    defer gpa.free(turn);
    for (turn, 0..) |*t, i| t.* = @intCast(i % 1000);
    const len = 2 * c + c / 2;
    const spans = [_]image_key.KeySpan{.{ .at = 100, .len = 300, .digest = image_key.imageDigest("picture") }};
    const path = pathKeyPast(turn[0..len], turn[len .. 4 * c], &spans);
    try std.testing.expectEqual(pathKey(turn[0 .. 4 * c], &spans), path);
    var history: Snap = .{ .id = 1, .at = 2 * c, .base = 0, .end = 5 * c, .path = pathKey(turn[0 .. 2 * c], &spans), .buf = undefined };
    var reply: Snap = .{ .id = 2, .at = 4 * c, .base = 0, .end = 5 * c, .path = path, .reply = true, .buf = undefined };
    for ([_]*Snap{ &history, &reply }) |sn| try ln.snaps.append(gpa, sn);
    // the next turn resumes it in place, and the history's state stays
    const on = try ln.placeResume(&.{}, 8 * c, &reply, turn, &spans);
    try std.testing.expect(!on.moved and on.base == 0 and !reply.stale and !history.stale);
    // a new try without the reply resumes the history in place: no copy, the reply's state stale
    const retry = try gpa.dupe(u32, turn);
    defer gpa.free(retry);
    for (retry[len..]) |*t| t.* +%= 7;
    const off = try ln.placeResume(&.{}, 8 * c, &history, retry, &spans);
    try std.testing.expect(!off.moved and off.base == 0 and !history.stale and reply.stale);
}

test "a state inside a reply resumes at any multiple of 128 before the replay, a prompt's at its chunk ends only" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    m.cfg.window = 128;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    defer ln.snaps.deinit(gpa);
    var sn: Snap = .{ .id = 1, .at = 2 * c + 1920, .base = 0, .end = 6 * c, .reply = true, .buf = undefined };
    try ln.snaps.append(gpa, &sn);
    try std.testing.expectEqual(@as(?Refusal, null), ln.refusal(&sn, 4 * c));
    try std.testing.expectEqual(@as(?Refusal, null), ln.refusal(&sn, sn.at + 128)); // the replay begins at it
    try std.testing.expectEqual(@as(?Refusal, .near_end), ln.refusal(&sn, sn.at + 127)); // (the one 128 before it then)
    sn.at -= 4;
    try std.testing.expectEqual(@as(?Refusal, .off_chunk), ln.refusal(&sn, 4 * c));
    sn.at = 2 * c + 1920;
    sn.reply = false;
    try std.testing.expectEqual(@as(?Refusal, .off_chunk), ln.refusal(&sn, 4 * c));
}

test "a pass from inside a chunk runs to that chunk's end first, then whole chunks" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    var cfg: std.meta.Child(@TypeOf(@as(Model, undefined).eng.c)) = undefined;
    var w: std.meta.Child(@TypeOf(@as(Model, undefined).eng.w)) = undefined;
    var rings = [_]u64{ 1 << 20, 1 << 30 };
    var view: [2]u64 = undefined;
    var m: Model = undefined;
    passModel(&m, &cfg, &w, &rings, &view);
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    var s: lanes.Stream = undefined;
    const Case = struct { start: usize, len: usize, rows: []const usize };
    for ([_]Case{
        .{ .start = 0, .len = 2 * c + 300, .rows = &.{ c, c, 300 } },
        .{ .start = c + 1920, .len = 3 * c + 300, .rows = &.{ 128, c, 300 } },
        .{ .start = c + 128, .len = 2 * c, .rows = &.{1920} },
        .{ .start = 2 * c + 640, .len = 2 * c + 900, .rows = &.{260} }, // past last_end: it keeps nothing
    }) |x| {
        ln.fill = .{ .s = &s, .slot = 0, .base = 0, .len = x.len, .replay = x.len - 128, .last_end = (x.len - 128) / c * c, .start = x.start, .keyed = true };
        for (x.rows) |n| {
            const cf = try ln.chunkBegin();
            try std.testing.expectEqual([2]usize{ ln.fill.?.start, n }, [2]usize{ cf.start, cf.n });
            ln.fill.?.start += n;
        }
        try std.testing.expectEqual(x.len, ln.fill.?.start);
    }
}

test "a resume whose move cannot fit beside its own rows runs in place and stales only the sibling past it (a near-1M layout)" {
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    m.pool_cap = 2_097_152;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    defer ln.snaps.deinit(gpa);
    // the prompt (extent 1,036,288 rows) resumes the source at 739,328; a sibling off its path is in that extent
    const key = try gpa.alloc(u32, 1_030_144);
    defer gpa.free(key);
    for (key, 0..) |*t, i| t.* = @intCast(i % 1000);
    const at: usize = 739_328;
    // another conversation's two states before it, made earlier (placement's victims first, least recently used)
    var other_cut: Snap = .{ .id = 1, .at = 360_448, .base = 0, .end = 739_328, .path = 7, .buf = undefined };
    var other: Snap = .{ .id = 2, .at = 716_800, .base = 0, .end = 739_328, .path = 8, .buf = undefined };
    var sibling: Snap = .{ .id = 3, .at = 1_028_096, .base = at, .end = at + 1_036_288, .path = 9, .buf = undefined };
    var source: Snap = .{ .id = 4, .at = 1_026_048, .base = at, .end = at + 1_036_288, .path = pathKey(key[0..1_026_048], &.{}), .buf = undefined };
    for ([_]*Snap{ &other_cut, &other, &sibling, &source }) |sn| try ln.snaps.append(gpa, sn);
    const r = try ln.placeResume(&.{}, 1_036_288, &source, key, &.{});
    try std.testing.expectEqual(at, r.base);
    try std.testing.expectEqual(@as(?*Snap, &source), r.kept);
    try std.testing.expect(!r.moved and !source.stale);
    try std.testing.expect(sibling.stale);
    try std.testing.expect(!other_cut.stale and !other.stale);
    try std.testing.expectEqual(@as(usize, at + 1_036_288), source.end);
}

test "a resume from a shared cut with room after one eviction moves; the other conversation's history survives" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    m.pool_cap = 16 * c;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    defer ln.snaps.deinit(gpa);
    const first = try gpa.alloc(u32, 6 * c);
    defer gpa.free(first);
    for (first, 0..) |*t, i| t.* = @intCast(i % 1000);
    const second = try gpa.dupe(u32, first);
    defer gpa.free(second);
    for (second[2 * c ..]) |*t| t.* +%= 7;
    // a third conversation's state, the least recently used; the first conversation's cut and history in one extent
    var third: Snap = .{ .id = 1, .at = 6 * c, .base = 8 * c, .end = 14 * c, .path = 5, .buf = undefined };
    var cut: Snap = .{ .id = 2, .at = 2 * c, .base = 0, .end = 8 * c, .path = pathKey(first[0 .. 2 * c], &.{}), .buf = undefined };
    var history: Snap = .{ .id = 3, .at = 5 * c, .base = 0, .end = 8 * c, .path = pathKey(first[0 .. 5 * c], &.{}), .buf = undefined };
    for ([_]*Snap{ &third, &cut, &history }) |sn| try ln.snaps.append(gpa, sn);
    // the second conversation resumes the cut: in place would stale the history; a move fits once the third gives room
    const r = try ln.placeResume(&.{}, 8 * c, &cut, second, &.{});
    try std.testing.expectEqual(@as(usize, 8 * c), r.base);
    try std.testing.expect(r.moved and r.kept == &cut);
    try std.testing.expect(third.stale and !cut.stale and !history.stale);
}

test "a resume whose extent leaves the pool and cannot move: its source goes stale first, others stay, sf-disk asked from 0" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    m.pool_cap = 16 * c;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    defer ln.snaps.deinit(gpa);
    const key = try gpa.alloc(u32, 10 * c);
    defer gpa.free(key);
    for (key, 0..) |*t, i| t.* = @intCast(i % 1000);
    // the source's rows [6c, 10c): an extent of 11c fits on neither side of them, nor in place (17c > 16c)
    var other: Snap = .{ .id = 1, .at = 2 * c, .base = 13 * c, .end = 15 * c, .path = 5, .buf = undefined };
    var source: Snap = .{ .id = 2, .at = 4 * c, .base = 6 * c, .end = 12 * c, .path = pathKey(key[0 .. 4 * c], &.{}), .buf = undefined };
    for ([_]*Snap{ &other, &source }) |sn| try ln.snaps.append(gpa, sn);
    const r = try ln.placeResume(&.{}, 11 * c, &source, key, &.{});
    try std.testing.expect(r.kept == null and source.stale);
    try std.testing.expectEqual(@as(usize, 0), r.base); // placed as a new request, clear of the other state
    try std.testing.expect(!other.stale);
    // sf-disk: a state on disk as long as the source, which the first ask (past the source's chunks) skips
    var root_buf: [96]u8 = undefined;
    const root = try std.fmt.bufPrintSentinel(&root_buf, "/tmp/tf-resume-{d}", .{std.c.getpid()}, 0);
    defer PassDisk.rmTree(root);
    var d: disk_mod.Disk = undefined;
    try PassDisk.open(&d, &m, root, 0);
    defer PassDisk.close(&d);
    d.beginPass(std.mem.sliceAsBytes(key), &.{});
    try d.tier.states.put(gpa, d.chain.items[3], .{ .k = 4, .bytes = 0, .used = 0, .status = .complete, .keys = &.{} });
    try std.testing.expectEqual(@as(u32, 0), diskLongest(&d, key.len, 128, 4));
    try std.testing.expectEqual(@as(u32, 4), diskLongest(&d, key.len, 128, 0));
}

test "a cut-in whose kept state is refused, or lost at its placement, is refused before any frame (KeptStateLost)" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    m.pool_cap = 16 * c;
    m.context_cap = 16 * c;
    m.eng.round_rows = 16;
    m.image_rows = 0;
    m.streams = 2;
    m.cfg.window = 128;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    defer ln.snaps.deinit(gpa);
    defer ln.streams.deinit(gpa);
    ln.held = @as(Fill, undefined); // a pass set aside: this pass is a cut-in
    const ids = try gpa.alloc(u32, 10 * c);
    defer gpa.free(ids);
    for (ids, 0..) |*t, i| t.* = @intCast(i % 1000);
    // the state it was looked up with is no longer the family's: refused
    var gone: Snap = .{ .id = 3, .at = 4 * c, .base = 6 * c, .end = 12 * c, .path = 0, .buf = undefined };
    var s = try lanes.Stream.init(gpa, .{ .id = "turn", .prompt = ids, .max_new = 8, .reuse = .{ .saved = @ptrCast(&gone), .at = 4 * c } });
    defer s.deinit(gpa);
    try std.testing.expectError(error.KeptStateLost, ln.fillStart(&s));
    // a state its extent of 11c cannot resume (in place past the pool, nor moved): lost at the placement
    var other: Snap = .{ .id = 1, .at = 2 * c, .base = 13 * c, .end = 15 * c, .path = 5, .buf = undefined };
    var source: Snap = .{ .id = 2, .at = 4 * c, .base = 6 * c, .end = 12 * c, .path = pathKey(ids[0 .. 4 * c], &.{}), .buf = undefined };
    for ([_]*Snap{ &other, &source }) |sn| try ln.snaps.append(gpa, sn);
    s.reuse.saved = @ptrCast(&source);
    try std.testing.expectError(error.KeptStateLost, ln.fillStart(&s));
    try std.testing.expect(!source.stale and !other.stale); // refused before anything went stale
    try std.testing.expectEqual(@as(usize, 0), ln.streams.count()); // nothing of it placed
}

test "a resume whose extent a live stream holds waits for it (ContextFull), then its source goes stale and it runs as new" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    m.pool_cap = 14 * c;
    m.io = std.testing.io;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    defer ln.snaps.deinit(gpa);
    const key = try gpa.alloc(u32, 4 * c);
    defer gpa.free(key);
    for (key, 0..) |*t, i| t.* = @intCast(i % 1000);
    // the source's rows [2c, 4c); a live stream in [6c, 9c) holds its extent [2c, 8c); no 6c fits beside both
    var source: Snap = .{ .id = 1, .at = 2 * c, .base = 2 * c, .end = 8 * c, .path = pathKey(key[0 .. 2 * c], &.{}), .buf = undefined };
    try ln.snaps.append(gpa, &source);
    const live = [_][2]usize{.{ 6 * c, 9 * c }};
    try std.testing.expectError(error.ContextFull, ln.placeResume(&live, 6 * c, &source, key, &.{}));
    try std.testing.expectError(error.ContextFull, ln.placeResume(&live, 6 * c, &source, key, &.{}));
    try std.testing.expect(!source.stale and source.wanted != 0);
    // the wait ran out: the source goes stale, the request is placed as a new one
    source.wanted = m.now() - held_wait_ns - 1;
    const r = try ln.placeResume(&live, 6 * c, &source, key, &.{});
    try std.testing.expect(r.kept == null and source.stale);
    try std.testing.expectEqual(@as(usize, 0), r.base);
}

test "kept states give their room least recently used first: a resumed one goes last" {
    var m: Model = undefined;
    m.pool_cap = 3 * 8192;
    var ln: Lanes = .{ .gpa = std.testing.allocator, .m = &m, .peer = null };
    defer ln.snaps.deinit(std.testing.allocator);
    var sn: [3]Snap = undefined;
    for (&sn, 0..) |*x, i| {
        x.* = .{ .id = i + 1, .at = 8192, .base = i * 8192, .end = (i + 1) * 8192, .buf = undefined };
        try ln.snaps.append(std.testing.allocator, x);
    }
    // the pool is full: a placement takes a kept state's room, the least recently used one's
    ln.touch(&sn[0]); // the oldest made was just resumed
    try std.testing.expectEqual(@as(usize, 8192), try ln.placeKept(&.{}, 8192, null));
    try std.testing.expect(!sn[0].stale and sn[1].stale and !sn[2].stale);
    try std.testing.expectEqual(@as(u64, 1), ln.snaps.items[ln.snaps.items.len - 1].id);
    // then the next least recently used (sn[2]; sn[1] already gave its room)
    try std.testing.expectEqual(@as(usize, 16384), try ln.placeKept(&.{.{ 8192, 16384 }}, 8192, null));
    try std.testing.expect(!sn[0].stale and sn[2].stale);
    var gone: Snap = .{ .id = 9, .at = 8192, .base = 0, .end = 8192, .buf = undefined };
    ln.touch(&gone); // a state no longer kept: nothing moves
    try std.testing.expectEqual(@as(usize, 3), ln.snaps.items.len);
    try std.testing.expectEqual(@as(u64, 1), ln.snaps.items[2].id);
}

test "a dropped state's frame goes out whole or not at all, and only a sent frame counts a step" {
    const gpa = std.testing.allocator;
    var sv: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &sv));
    defer for (sv) |fd| {
        _ = std.c.close(fd);
    };
    var m: Model = undefined;
    m.world = 2;
    m.fan = .{};
    m.fan.links[0] = .{ .fd = sv[0] };
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = m.fan.links[0], .step = 7 };
    defer ln.wire.deinit(gpa);
    // a frame begun but not sent counts no step; the next one carries the same step
    try std.testing.expect(try ln.begin(.verify));
    try std.testing.expectEqual(@as(u64, 7), ln.step);
    try ln.sendDrop(42);
    try std.testing.expectEqual(@as(u64, 8), ln.step);
    var buf: [64]u8 = undefined;
    const peer: link.Link = .{ .fd = sv[1] };
    var r: Reader = .{ .b = try peer.recvSpin(&buf, 0) };
    try std.testing.expectEqual(@as(u8, @backingInt(Kind.snap_drop)), try r.int(u8));
    try std.testing.expectEqual(@as(u64, 7), try r.int(u64));
    try std.testing.expectEqual(@as(u64, 42), try r.int(u64));
    // a frame that cannot be built is not sent and counts no step
    var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    var ln2: Lanes = .{ .gpa = failing.allocator(), .m = &m, .peer = m.fan.links[0], .step = 8 };
    defer ln2.wire.deinit(failing.allocator());
    try std.testing.expectError(error.OutOfMemory, ln2.sendDrop(43));
    try std.testing.expectEqual(@as(u64, 8), ln2.step);
    var one: [1]u8 = undefined;
    try std.testing.expect(std.c.recv(sv[1], &one, 1, std.c.MSG.DONTWAIT) < 0); // nothing arrived
}

test "a frame is read to its end or refused; a repeated warning is logged first and every 100th" {
    const bytes = [_]u8{ 1, 2, 3 };
    var r: Reader = .{ .b = &bytes };
    _ = try r.int(u16);
    try std.testing.expectError(error.BadFrame, r.end()); // a field more than this build reads
    _ = try r.int(u8);
    try r.end();
    for ([_]u64{ 1, 100, 200 }) |n| try std.testing.expect(oftenEnough(n));
    for ([_]u64{ 0, 2, 99, 101 }) |n| try std.testing.expect(!oftenEnough(n));
}

test "the cache's frames between a pass's chunks leave rank 1's pass as it is; the others end it" {
    for ([_]Kind{ .fill_chunk, .fill_images, .snap_save, .snap_restore, .snap_drop, .fill_pause, .fill_resume }) |k| try std.testing.expect(inPass(k));
    for ([_]Kind{ .disk_save, .disk_drop, .disk_load, .disk_outcome, .disk_rows }) |k| try std.testing.expect(inPass(k));
    for ([_]Kind{ .fill_begin, .verify, .pass, .done, .disk_sync, .fill_end }) |k| try std.testing.expect(!inPass(k));
}

test "a paused pass on rank 1 outlives the other streams' rounds; anything else outside a pass ends it" {
    try std.testing.expectEqual(@as(u8, 16), @backingInt(Kind.fill_pause));
    try std.testing.expectEqual(@as(u8, 17), @backingInt(Kind.fill_end));
    for ([_]Kind{ .verify, .pass }) |k| {
        try std.testing.expect(endsPass(k, false));
        try std.testing.expect(!endsPass(k, true));
    }
    for ([_]Kind{ .fill_begin, .done, .disk_sync, .fill_end }) |k| for ([_]bool{ false, true }) |p| try std.testing.expect(endsPass(k, p));
    for ([_]Kind{ .fill_chunk, .fill_pause, .snap_save, .disk_rows }) |k| for ([_]bool{ false, true }) |p| try std.testing.expect(!endsPass(k, p));
    // the order rank 0 sends for a pass paused once beside a decoding stream: the pass lives through the round's frames
    const seq = [_]Kind{ .fill_begin, .fill_chunk, .fill_pause, .verify, .pass, .fill_chunk, .fill_chunk };
    var paused = false;
    var live = false;
    for (seq) |k| {
        if (endsPass(k, paused)) {
            live = false;
            paused = false;
        }
        switch (k) {
            .fill_begin => live = true,
            .fill_chunk => {
                try std.testing.expect(live);
                paused = false;
            },
            .fill_pause => paused = true,
            else => {},
        }
    }
    try std.testing.expect(live);
}

/// Rank 1's pass state over rank 0's frames, as follow keeps it: the passes whose ids are live and sf-disk's pass.
const PassTrace = struct {
    passes: Passes = .{},
    live: ?u8 = null, // the pass whose ids are the fill's (m.fill_seq)
    disk: ?u8 = null, // the pass sf-disk's chain is of
    slot: u8 = 0,
    began: u8 = 0,

    fn take(t: *PassTrace, kind: Kind, resumes: u8) !void {
        const ends = t.passes.ends(kind);
        if (ends.pass) t.live = null;
        if (ends.disk) t.disk = null;
        switch (kind) {
            .fill_begin => {
                t.began += 1;
                t.slot = t.began;
                t.live = t.began;
                if (!t.passes.aside) t.disk = t.began;
            },
            .fill_chunk => {
                try std.testing.expectEqual(@as(?u8, t.slot), t.live); // a chunk reads its own pass's ids
                t.passes.paused = false;
            },
            .fill_pause => t.passes.paused = true,
            .fill_resume => {
                t.slot = resumes;
                t.live = resumes;
                t.passes = .{ .paused = true };
            },
            else => {},
        }
    }
};

test "rank 1 sets a paused pass aside for a cut-in and resumes it on its own slot, its disk pass kept" {
    try std.testing.expectEqual(@as(u8, 18), @backingInt(Kind.fill_resume));
    // a pass paused beside a decoding stream, a cut-in read whole, a round with it, then the paused pass's next slice
    var t: PassTrace = .{};
    for ([_]Kind{ .fill_begin, .fill_chunk, .fill_pause, .verify, .pass }) |k| try t.take(k, 0);
    try std.testing.expectEqual(@as(?u8, 1), t.live);
    for ([_]Kind{ .fill_begin, .snap_restore, .fill_chunk, .fill_chunk }) |k| try t.take(k, 0);
    try std.testing.expect(t.passes.aside);
    try std.testing.expectEqual(@as(u8, 2), t.slot);
    try std.testing.expectEqual(@as(?u8, 1), t.disk); // the cut-in began no disk pass and ended none
    for ([_]Kind{ .pass, .verify, .pass }) |k| try t.take(k, 0);
    try std.testing.expectEqual(@as(?u8, null), t.live); // the cut-in's pass ended at its first round
    try std.testing.expectEqual(@as(?u8, 1), t.disk);
    for ([_]Kind{ .fill_resume, .fill_chunk, .disk_rows, .fill_pause, .verify, .pass, .fill_chunk }) |k| try t.take(k, 1);
    try std.testing.expectEqual(@as(?u8, 1), t.live);
    try std.testing.expectEqual(@as(?u8, 1), t.disk);
    try std.testing.expect(!t.passes.aside);
    try t.take(.verify, 0); // its last chunk in: the round ends it, disk pass too
    try std.testing.expectEqual(@as(?u8, null), t.live);
    try std.testing.expectEqual(@as(?u8, null), t.disk);
}

test "rank 1 ends a pass set aside at fill_end or done, never at a cut-in's own frames" {
    for ([_]Kind{ .fill_end, .done, .disk_sync }) |last| {
        // the paused pass cancelled after the cut-in joined the rounds, and while the cut-in still read
        for ([_][]const Kind{ &.{ .fill_begin, .fill_chunk, .verify, .pass }, &.{ .fill_begin, .fill_chunk } }) |cut| {
            var t: PassTrace = .{};
            for ([_]Kind{ .fill_begin, .fill_chunk, .fill_pause }) |k| try t.take(k, 0);
            for (cut) |k| try t.take(k, 0);
            try std.testing.expectEqual(@as(?u8, 1), t.disk);
            try t.take(last, 0);
            try std.testing.expectEqual(@as(?u8, null), t.disk);
            try std.testing.expect(!t.passes.aside and !t.passes.paused);
        }
    }
    // a cut-in that failed before its first frame: fill_resume alone leaves the paused pass as it was
    var t: PassTrace = .{};
    for ([_]Kind{ .fill_begin, .fill_chunk, .fill_pause, .fill_resume, .fill_chunk }) |k| try t.take(k, 1);
    try std.testing.expectEqual(@as(?u8, 1), t.live);
    try std.testing.expectEqual(@as(?u8, 1), t.disk);
    // without a cut-in the frames end passes as before: a pass begun after another's end takes the disk pass
    t = .{};
    for ([_]Kind{ .fill_begin, .fill_chunk, .verify, .pass, .fill_begin, .fill_chunk }) |k| try t.take(k, 0);
    try std.testing.expectEqual(@as(?u8, 2), t.disk);
    try std.testing.expect(!t.passes.aside);
}

/// A rank's model as the pass frames touch it, for host tests: a pool of 16 chunks, three slots, two window rings.
fn passModel(m: *Model, cfg: anytype, w: anytype, rings: []u64, ring_view: []u64) void {
    cfg.window = 128;
    cfg.head_dim = 64;
    w.layers = &.{};
    m.eng.c = cfg;
    m.eng.w = w;
    m.streams = 3;
    m.caches = .{ .cap = 16 * model.chunk_rows, .slots = 3 };
    m.rings = rings;
    m.ring_view = ring_view;
    m.spans = .empty;
    m.fill_seq = &.{};
    m.fill_slot = 0;
    m.ahead = null;
    m.ahead_planned = false;
    m.eprefetch = null;
    m.eh = null;
    m.short = null;
    m.split_min = 256; // (a split chunk orders its Engram gathers on the frame's pre_read)
    m.prefill_chunk = model.chunk_rows; // (chunkBegin's chunk; Model.open sets it from TF_DS_PREFILL_CHUNK_ROWS)
    m.ch2 = null;
    m.gpa = std.testing.allocator; // (setSpans; a test with pictures frees m.spans)
    m.cfg.hidden = 8; // (a picture row: 16 bytes)
    m.image_rows = 1 << 16;
    m.img_buf = .{ .d = undefined, .ptr = 0x7000_0000, .len = 1 << 20 }; // (no device: setSpans only reads ptr)
    m.ch.spans = &.{};
    m.ch.img_rows = 0;
    m.coll.timer = null; // (prefillSlice reads TF_DS_COLL_TIME's timer)
}

/// Whether the model stands on `slot` and the extent at `base`, its fill ids `ids`, no read-ahead planned.
fn passOn(m: *const Model, slot: usize, base: usize, ids: []const i32) !void {
    try std.testing.expectEqual(slot, m.fill_slot);
    try std.testing.expectEqual(16 * model.chunk_rows - base, m.view.cap);
    for (m.rings, m.ring_view) |r, v| try std.testing.expectEqual(r + slot * m.eng.ringBytes(), v);
    try std.testing.expectEqual(ids.ptr, m.fill_seq.ptr);
    try std.testing.expectEqual(ids.len, m.fill_seq.len);
    try std.testing.expect(!m.ahead_planned and m.ahead == null);
}

/// Rank 1 for host tests: rank 0's frames from the link through follow's own handlers (no chunk or round runs).
const Rank1 = struct {
    m: *Model,
    disk: ?*disk_mod.Disk,
    peer: link.Link,
    buf: []u8,
    seqs: [max_streams]std.ArrayList(i32) = @splat(.empty),
    slot: usize = 0,
    passes: Passes = .{},
    key: FollowKey = .{},
    step: u64 = 0,
    chunk: ChunkFrame = undefined,
    aside: AsideSpans = .{},
    img_spans: std.ArrayList(Span) = .empty,
    img_rows: std.ArrayList(u8) = .empty,

    fn deinit(f: *Rank1) void {
        const gpa = std.testing.allocator;
        for (&f.seqs) |*q| q.deinit(gpa);
        f.key.deinit(gpa);
        f.aside.spans.deinit(gpa);
        f.img_spans.deinit(gpa);
        f.img_rows.deinit(gpa);
    }

    fn take(f: *Rank1) !Kind {
        const gpa = std.testing.allocator;
        var r: Reader = .{ .b = try f.peer.recvSpin(f.buf, 0) };
        const kind: Kind = @enumFromInt(try r.int(u8));
        try std.testing.expectEqual(f.step, try r.int(u64));
        f.step += 1;
        const was_aside = f.passes.aside;
        followPassEnd(f.m, f.disk, &f.passes, kind);
        try f.aside.keep(gpa, f.m, kind, was_aside, &f.passes);
        switch (kind) {
            .fill_begin => {
                const b = try followBegin(gpa, &r, &f.seqs, f.disk, &f.passes, &f.key);
                f.slot = b.slot;
                try followView(f.m, &f.seqs, f.slot, b.base);
            },
            .fill_chunk => {
                f.chunk = try ChunkFrame.read(&r);
                try r.end();
                f.passes.paused = false;
                try std.testing.expect(f.chunk.start + f.chunk.n <= f.seqs[f.slot].items.len);
                try std.testing.expectEqual(f.chunk.pre_read, f.m.preRead(f.chunk.start, f.chunk.n));
            },
            .fill_pause => {
                f.m.joinAhead();
                f.passes.paused = true;
            },
            .fill_resume => {
                f.slot = try followResume(f.m, &r, &f.seqs, &f.passes);
                try f.aside.restore(f.m);
            },
            .fill_images => if (try followImages(gpa, &r, f.m, &f.img_spans, &f.img_rows)) {
                try f.m.setSpans(f.img_spans.items); // (setImages without its device copy)
                f.img_rows.clearRetainingCapacity();
            },
            else => {},
        }
        return kind;
    }
};

/// A disk tier for a host test, its first block of the pass planned and pinned as a streamed block is.
const PassDisk = struct {
    const planes = [_]u64{ 64, 16 };

    fn open(d: *disk_mod.Disk, m: *Model, root: []const u8, rank: u32) !void {
        const gpa = std.testing.allocator;
        const cfg: pd.Config = .{ .root = root, .budget = 1 << 30, .floor = 0, .queue = 1 << 20, .rate = 0, .free_override = 1 << 40, .follower = rank != 0 };
        d.* = .{ .gpa = gpa, .m = m, .tier = try pd.Tier.open(gpa, cfg, "cut-in test", rank, 96, &planes), .settings = .{ .dir = "", .budget = 1 << 30 }, .planes = &.{}, .plane_bytes = &.{}, .h0 = pd.seed("cut-in test"), .scratch = undefined };
    }

    fn close(d: *disk_mod.Disk) void {
        d.tier.close();
        d.chain.deinit(d.gpa);
    }

    fn rows(_: void, _: u32, n: u32) ![]u8 {
        const data = try std.testing.allocator.alloc(u8, n * pd.sum(&planes));
        @memset(data, 7);
        return data;
    }

    fn pin(d: *disk_mod.Disk) !void {
        var p = try d.tier.plan(d.chain.items[0..1], false, true);
        defer p.deinit(std.testing.allocator);
        try std.testing.expect(p.result == .ok and p.runs.len == 1);
        try std.testing.expect(disk_mod.submitRuns(d.tier, &p, d.chain.items[0..1], 1, false, {}, rows));
    }

    fn pinned(d: *disk_mod.Disk, key: pd.Key) bool {
        _ = d.tier.flush(5 * std.time.ns_per_s);
        const b = d.tier.blocks.get(key) orelse return false;
        return b.pinned;
    }

    fn rmTree(root: [:0]const u8) void {
        const dir = std.c.opendir(root) orelse return;
        var buf: [512]u8 = undefined;
        while (std.c.readdir(dir)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) continue;
            const sub = std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ root, name }, 0) catch continue;
            if (std.c.unlink(sub) != 0) rmTree(sub);
        }
        _ = std.c.closedir(dir);
        _ = std.c.rmdir(root);
    }
};

/// Rank 0's fill_begin for the prompt in `slot`, as fillStart sends it, and its own model on that pass.
fn testBegin(ln: *Lanes, slot: usize, base: usize) !void {
    const step = ln.step;
    try ln.beginPass(slot, base, ln.seqs[slot].items, &.{}); // (a text prompt: no pictures)
    try std.testing.expectEqual(step + 1, ln.step);
    if (ln.passDisk()) |d| d.beginPass(std.mem.sliceAsBytes(ln.seqs[slot].items), &.{});
    try ln.m.fillBegin(slot, base);
    ln.m.fill_seq = ln.seqs[slot].items;
}

test "after a cut-in both ranks stand on the paused pass's slot, extent and ids again; its disk pass and pins stay" {
    const gpa = std.testing.allocator;
    const c = model.chunk_rows;
    var sv: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &sv));
    defer for (sv) |fd| {
        _ = std.c.close(fd);
    };
    var m0: Model = undefined;
    var m1: Model = undefined;
    var cfg: std.meta.Child(@TypeOf(m0.eng.c)) = undefined;
    var w: std.meta.Child(@TypeOf(m0.eng.w)) = undefined;
    var rings = [_]u64{ 1 << 20, 1 << 30 };
    var views: [2][2]u64 = undefined;
    passModel(&m0, &cfg, &w, &rings, &views[0]);
    passModel(&m1, &cfg, &w, &rings, &views[1]);
    m0.world = 2;
    m0.fan = .{};
    m0.fan.links[0] = .{ .fd = sv[0] };
    var roots: [2][96]u8 = undefined;
    var d0: disk_mod.Disk = undefined;
    var d1: disk_mod.Disk = undefined;
    const root0 = try std.fmt.bufPrintSentinel(&roots[0], "/tmp/tf-cut-in-{d}-0", .{std.c.getpid()}, 0);
    const root1 = try std.fmt.bufPrintSentinel(&roots[1], "/tmp/tf-cut-in-{d}-1", .{std.c.getpid()}, 0);
    defer PassDisk.rmTree(root0);
    defer PassDisk.rmTree(root1);
    try PassDisk.open(&d0, &m0, root0, 0);
    defer PassDisk.close(&d0);
    try PassDisk.open(&d1, &m1, root1, 1);
    defer PassDisk.close(&d1);
    var ln: Lanes = .{ .gpa = gpa, .m = &m0, .peer = m0.fan.links[0], .disk = &d0 };
    defer {
        ln.wire.deinit(gpa);
        for (&ln.seqs) |*q| q.deinit(gpa);
    }
    const buf = try gpa.alloc(u8, 1 << 16);
    defer gpa.free(buf);
    var r1: Rank1 = .{ .m = &m1, .disk = &d1, .peer = .{ .fd = sv[1] }, .buf = buf };
    defer r1.deinit();
    // long: three chunks, slot 1; short: two and a half, slot 0 (past the long's next chunk end: no BadChunk there)
    var long: lanes.Stream = undefined;
    var short: lanes.Stream = undefined;
    for ([_]*lanes.Stream{ &long, &short }, [_]usize{ 1, 0 }, [_]usize{ 3 * c, 2 * c + c / 2 }) |s, slot, len| {
        s.images = &.{};
        s.prompt_len = @intCast(len);
        try ln.seqs[slot].resize(gpa, len);
        for (ln.seqs[slot].items, 0..) |*q, i| q.* = @intCast((i * 31 + slot) % 1000);
    }
    const base: [2]usize = .{ 0, 8 * c };
    // the long pass: its first chunk, a streamed block pinned on each rank, then its pause and a round
    try testBegin(&ln, 1, base[1]);
    try std.testing.expectEqual(Kind.fill_begin, try r1.take());
    ln.fill = .{ .s = &long, .slot = 1, .base = base[1], .len = 3 * c, .replay = 3 * c - 128, .last_end = 2 * c, .start = 0, .keyed = true };
    _ = try ln.chunkBegin();
    try std.testing.expectEqual(Kind.fill_chunk, try r1.take());
    ln.fill.?.start = c;
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(d0.chain.items), std.mem.sliceAsBytes(d1.chain.items));
    try std.testing.expectEqual(@as(usize, 3), d0.chain.items.len);
    const chain = try gpa.dupe(pd.Key, d0.chain.items);
    defer gpa.free(chain);
    try PassDisk.pin(&d0);
    try PassDisk.pin(&d1);
    ln.m.joinAhead();
    try ln.send(.fill_pause);
    ln.fill.?.paused = true;
    try ln.send(.verify);
    for ([_]Kind{ .fill_pause, .verify }) |k| try std.testing.expectEqual(k, try r1.take());
    try passOn(&m1, 1, base[1], r1.seqs[1].items);
    // the cut-in: the long pass set aside, the short prompt's pass whole, no disk pass of its own on either rank
    try ln.setAside(&short);
    try std.testing.expect(ln.passDisk() == null);
    try testBegin(&ln, 0, base[0]);
    ln.fill = .{ .s = &short, .slot = 0, .base = base[0], .len = 2 * c + c / 2, .replay = 2 * c + c / 2 - 128, .last_end = 2 * c, .start = 0, .keyed = true, .cut = true };
    try std.testing.expectEqual(Kind.fill_begin, try r1.take());
    try std.testing.expect(r1.passes.aside);
    for (0..3) |i| {
        const cf = try ln.chunkBegin();
        try std.testing.expectEqual(i * c, cf.start);
        try std.testing.expectEqual(Kind.fill_chunk, try r1.take());
        try passOn(&m1, 0, base[0], r1.seqs[0].items);
        ln.fill.?.start += cf.n;
    }
    ln.closeFill();
    try std.testing.expect(ln.held == null and ln.fill.?.s == &long and ln.fill.?.away);
    try ln.send(.pass);
    try ln.send(.verify);
    for ([_]Kind{ .pass, .verify }) |k| try std.testing.expectEqual(k, try r1.take());
    try std.testing.expect(r1.passes.aside and m1.fill_seq.len == 0);
    for ([_]*disk_mod.Disk{ &d0, &d1 }) |d| {
        try std.testing.expect(d.passing);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(chain), std.mem.sliceAsBytes(d.chain.items));
        try std.testing.expect(PassDisk.pinned(d, chain[0]));
    }
    // the long pass's next chunk: fill_resume first, then the chunk on its own slot, extent and ids on both ranks
    const cf = try ln.chunkBegin();
    try std.testing.expectEqual(Kind.fill_resume, try r1.take());
    try std.testing.expectEqual(Kind.fill_chunk, try r1.take());
    try std.testing.expectEqual(@as(usize, 1), r1.slot);
    try std.testing.expectEqual(cf, r1.chunk);
    try std.testing.expectEqual(ChunkFrame{ .start = c, .n = c, .replay = 3 * c - 128, .pre_read = false }, cf);
    try passOn(&m0, 1, base[1], ln.seqs[1].items);
    try passOn(&m1, 1, base[1], r1.seqs[1].items);
    try std.testing.expectEqualSlices(i32, ln.seqs[1].items, r1.seqs[1].items);
    try std.testing.expect(!ln.fill.?.away and !ln.fill.?.paused and !r1.passes.aside and !r1.passes.paused);
    for ([_]*disk_mod.Disk{ &d0, &d1 }) |d| try std.testing.expect(d.passing and PassDisk.pinned(d, chain[0]));
    // its end: only now the disk pass ends on each rank, and the block no state took goes
    ln.closeFill();
    try ln.send(.verify);
    try std.testing.expectEqual(Kind.verify, try r1.take());
    for ([_]*disk_mod.Disk{ &d0, &d1 }) |d| try std.testing.expect(!d.passing and !PassDisk.pinned(d, chain[0]));
}

/// The picture rows a chunk at `start` embeds on a rank (prompt.embedSpans), and the sum of each span's first row read.
fn chunkPictures(m: *const Model, start: usize, n: usize) ![2]usize {
    var got: [2]usize = .{ 0, 0 };
    for (m.ch.spans) |sp| if (@import("prompt.zig").overlap(sp, start, n)) |o| {
        got[0] += o[1] - o[0];
        got[1] += sp.rowOf(start + o[0]);
    };
    if (got[0] > 0) try std.testing.expectEqual(m.img_buf.?.ptr, m.ch.img_rows);
    return got;
}

/// The rig with an image pass of 8,704 tokens on slot 1: pauses 2,048-6,144 inside a picture, 8,192 before one.
const ImageRig = struct {
    const c = model.chunk_rows;
    const len = 4 * c + 512;
    const spans = [_]Span{ .{ .at = 1000, .len = 1500, .row = 0 }, .{ .at = 3500, .len = 1000, .row = 1500 }, .{ .at = 5000, .len = 1500, .row = 2500 }, .{ .at = 8300, .len = 300, .row = 4000 } };
    const rows = 4300; // (three fill_images frames of 16-byte rows)
    /// What the cut-in's line says at each pause: picture tokens ahead, and inside a picture.
    const ahead = [4][2]usize{ .{ 3252, 1 }, .{ 2204, 1 }, .{ 656, 1 }, .{ 300, 0 } };

    sv: [2]std.c.fd_t,
    m0: Model,
    m1: Model,
    cfg: std.meta.Child(@FieldType(@import("prompt.zig").Engine, "c")),
    w: std.meta.Child(@FieldType(@import("prompt.zig").Engine, "w")),
    rings: [2]u64,
    views: [2][2]u64,
    ln: Lanes,
    r1: Rank1,
    buf: []u8,
    long: lanes.Stream,
    short: lanes.Stream,
    refusing: lanes.Stream, // a text prompt whose cut-in fillStart refuses for room (pool_cap 0) before any frame
    imgs: [1]lanes.stream.Image,

    fn init(t: *ImageRig) !void {
        const gpa = std.testing.allocator;
        try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &t.sv));
        t.rings = .{ 1 << 20, 1 << 30 };
        passModel(&t.m0, &t.cfg, &t.w, &t.rings, &t.views[0]);
        passModel(&t.m1, &t.cfg, &t.w, &t.rings, &t.views[1]);
        t.m0.world = 2;
        t.m0.fan = .{};
        t.m0.fan.links[0] = .{ .fd = t.sv[0] };
        t.ln = .{ .gpa = gpa, .m = &t.m0, .peer = t.m0.fan.links[0] };
        t.buf = try gpa.alloc(u8, 1 << 16);
        t.r1 = .{ .m = &t.m1, .disk = null, .peer = .{ .fd = t.sv[1] }, .buf = t.buf };
        t.long.images = &t.imgs;
        t.long.prompt_len = len;
        t.short.images = &.{};
        t.short.prompt_len = c / 2;
        try t.ln.seqs[1].resize(gpa, len);
        for (t.ln.seqs[1].items, 0..) |*q, i| q.* = @intCast((i * 31 + 1) % 1000);
        for (spans) |sp| @memset(t.ln.seqs[1].items[sp.at..][0..sp.len], -1);
        try t.ln.seqs[0].resize(gpa, c / 2);
        for (t.ln.seqs[0].items, 0..) |*q, i| q.* = @intCast((i * 7) % 1000);
        t.m0.pool_cap = 0;
        t.m0.context_cap = 1 << 20;
        t.m0.eng.round_rows = 16;
        t.m0.io = std.testing.io;
        const ids: [64]u32 = @splat(5);
        t.refusing = try lanes.Stream.init(gpa, .{ .id = "refused", .prompt = &ids, .max_new = 8 });
    }

    fn deinit(t: *ImageRig) void {
        const gpa = std.testing.allocator;
        for ([_]?Fill{ t.ln.fill, t.ln.held }) |f| if (f) |x| gpa.free(x.spans);
        t.ln.wire.deinit(gpa);
        for (&t.ln.seqs) |*q| q.deinit(gpa);
        t.r1.deinit();
        gpa.free(t.buf);
        t.m0.spans.deinit(gpa);
        t.m1.spans.deinit(gpa);
        t.refusing.deinit(gpa);
        for (t.sv) |fd| _ = std.c.close(fd);
    }

    /// The image pass's start as fillStart makes it: fill_begin, the rows to rank 1, the spans on rank 0's model.
    fn start(t: *ImageRig) !void {
        const gpa = std.testing.allocator;
        try testBegin(&t.ln, 1, 8 * c);
        try std.testing.expectEqual(Kind.fill_begin, try t.r1.take());
        const bytes = try gpa.alloc(u8, rows * t.m0.cfg.hidden * 2);
        defer gpa.free(bytes);
        @memset(bytes, 3);
        try t.ln.sendImages(&spans, bytes);
        try t.m0.setSpans(&spans); // (setImages without its device copy)
        for (0..3) |_| try std.testing.expectEqual(Kind.fill_images, try t.r1.take());
        try std.testing.expectEqualSlices(Span, &spans, t.m1.spans.items);
        t.ln.fill = .{ .s = &t.long, .slot = 1, .base = 8 * c, .len = len, .replay = len - 128, .last_end = 4 * c, .start = 0, .keyed = false, .spans = try gpa.dupe(Span, &spans) };
    }

    /// The pass's next chunk on both ranks (after a cut-in fill_resume first): the picture rows each embeds.
    fn chunk(t: *ImageRig) ![2][2]usize {
        const away = t.ln.fill.?.away;
        const cf = try t.ln.chunkBegin();
        if (away) try std.testing.expectEqual(Kind.fill_resume, try t.r1.take());
        try std.testing.expectEqual(Kind.fill_chunk, try t.r1.take());
        try std.testing.expectEqual(cf, t.r1.chunk);
        t.ln.fill.?.start += cf.n;
        return .{ try chunkPictures(&t.m0, cf.start, cf.n), try chunkPictures(&t.m1, cf.start, cf.n) };
    }

    /// The pass pauses for a round.
    fn pause(t: *ImageRig) !void {
        try t.ln.send(.fill_pause);
        t.ln.fill.?.paused = true;
        try t.ln.send(.verify);
        for ([_]Kind{ .fill_pause, .verify }) |k| try std.testing.expectEqual(k, try t.r1.take());
    }

    /// A text prompt cuts in at pause k (its line checked), reads whole (no picture row on either rank), then a round.
    fn cutIn(t: *ImageRig, k: usize) !void {
        var lb: [256]u8 = undefined;
        var want: [64]u8 = undefined;
        const line = cutInLine(&lb, t.ln.step, c / 2, t.ln.fill.?);
        try std.testing.expect(std.mem.endsWith(u8, line, try std.fmt.bufPrint(&want, "waits at {d} of {d}, {d} image tokens ahead, mid-span {d}", .{ (k + 1) * c, len, ahead[k][0], ahead[k][1] })));
        try t.ln.setAside(&t.short);
        try testBegin(&t.ln, 0, 0);
        try std.testing.expectEqual(Kind.fill_begin, try t.r1.take());
        t.ln.fill = .{ .s = &t.short, .slot = 0, .base = 0, .len = c / 2, .replay = c / 2 - 128, .last_end = 0, .start = 0, .keyed = true, .cut = true };
        const cf = try t.ln.chunkBegin();
        try std.testing.expectEqual(Kind.fill_chunk, try t.r1.take());
        for ([_]*const Model{ &t.m0, &t.m1 }) |m| try std.testing.expectEqual([2]usize{ 0, 0 }, try chunkPictures(m, cf.start, cf.n));
        t.ln.closeFill();
        try t.ln.send(.pass);
        try t.ln.send(.verify);
        for ([_]Kind{ .pass, .verify }) |kd| try std.testing.expectEqual(kd, try t.r1.take());
        try std.testing.expect(t.ln.fill.?.s == &t.long and t.ln.fill.?.away and t.r1.aside.spans.items.len == spans.len);
    }

    /// A run's picture rows by chunk and rank, and whether both ranks held the pass's spans and rows at every chunk.
    const Got = struct { rows: [5][2][2]usize, held: bool };

    /// A cut-in that fillStart refuses (ContextFull, from placement) before its fill_begin: no frame goes out.
    fn refuse(t: *ImageRig) !void {
        const step = t.ln.step;
        try std.testing.expectError(error.ContextFull, t.ln.prefillSlice(&t.refusing, std.math.maxInt(u64)));
        try std.testing.expectEqual(step, t.ln.step);
        try std.testing.expect(t.ln.fill.?.s == &t.long and t.ln.held == null);
    }

    /// The whole pass: at each pause, `refusals[k]` cut-ins refused before their first frame, then `cuts[k]` that read.
    fn run(cuts: [4]u8, refusals: [4]u8, sliced: bool) !Got {
        var t: ImageRig = undefined;
        try t.init();
        defer t.deinit();
        try t.start();
        var got: Got = .{ .rows = undefined, .held = true };
        for (0..5) |k| {
            got.rows[k] = try t.chunk();
            // after a cut-in both ranks stand on the pass's spans and rows again
            for ([_]*const Model{ &t.m0, &t.m1 }) |m| {
                const want = std.mem.sliceAsBytes(&spans);
                const same = std.mem.eql(u8, want, std.mem.sliceAsBytes(m.spans.items)) and std.mem.eql(u8, want, std.mem.sliceAsBytes(m.ch.spans));
                if (!same or m.ch.img_rows != m.img_buf.?.ptr) got.held = false;
            }
            if (k == 4 or !sliced) continue;
            try t.pause();
            for (0..refusals[k]) |_| try t.refuse();
            for (0..cuts[k]) |_| try t.cutIn(k);
        }
        t.ln.closeFill();
        try std.testing.expect(t.ln.fill == null);
        try t.ln.send(.verify);
        try std.testing.expectEqual(Kind.verify, try t.r1.take());
        try std.testing.expectEqual(@as(usize, 0), t.r1.aside.spans.items.len);
        return got;
    }
};

/// A sliced run with these cut-ins against the pass read whole: each chunk's picture rows on each rank, then the spans.
fn sameAsWhole(cuts: [4]u8) !void {
    return sameAsWholeRefused(cuts, .{ 0, 0, 0, 0 });
}

/// sameAsWhole with cut-ins refused before their first frame at the pauses too (before the ones that read).
fn sameAsWholeRefused(cuts: [4]u8, refusals: [4]u8) !void {
    const whole = try ImageRig.run(.{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 }, false);
    const got = try ImageRig.run(cuts, refusals, true);
    try std.testing.expectEqual(whole.rows, got.rows);
    try std.testing.expect(whole.held and got.held);
}

test "after a cut-in inside a picture both ranks embed each chunk's picture rows as the pass read whole does" {
    const whole = try ImageRig.run(.{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 }, false);
    // read whole: each chunk's overlap with the pictures, on both ranks alike
    const want = [5][2]usize{ .{ 1048, 0 }, .{ 452 + 596, 1048 + 1500 }, .{ 404 + 1144, 2096 + 2500 }, .{ 356, 3644 }, .{ 300, 4000 } };
    for (whole.rows, want) |g, w| try std.testing.expectEqual([2][2]usize{ w, w }, g);
    try sameAsWhole(.{ 0, 0, 0, 0 }); // (sliced, no cut-in)
    try sameAsWhole(.{ 1, 0, 0, 0 });
}

test "repeated cut-ins on an image pass: at three pauses in a row, and two at one pause; each chunk's picture rows as read whole" {
    try sameAsWhole(.{ 1, 1, 1, 0 });
    try sameAsWhole(.{ 0, 2, 0, 0 });
}

test "a cut-in at an image pass's last pause, a picture still ahead: its last chunk embeds that picture's rows" {
    try sameAsWhole(.{ 0, 0, 0, 1 });
    try sameAsWhole(.{ 1, 1, 1, 1 });
}

test "a cut-in refused before its first frame (ContextFull) leaves both ranks on the image pass: each chunk as read whole" {
    try sameAsWholeRefused(.{ 0, 0, 0, 0 }, .{ 1, 0, 0, 0 }); // inside a picture, nothing reads after it
    try sameAsWholeRefused(.{ 1, 0, 0, 0 }, .{ 1, 0, 0, 0 }); // then one that reads at the same pause
    try sameAsWholeRefused(.{ 0, 1, 0, 1 }, .{ 2, 0, 1, 1 }); // after a cut-in that read, and at the last pause
}

test "an image pass reads whole unless TF_DS_FILL_IMAGES; a cut-in always; a text pass in slices" {
    var m: Model = undefined;
    var ln: Lanes = .{ .gpa = std.testing.allocator, .m = &m, .peer = null };
    var imgs: [1]lanes.stream.Image = undefined;
    var s: lanes.Stream = undefined;
    s.images = &imgs;
    ln.fill = .{ .s = &s, .slot = 0, .base = 0, .len = 1, .replay = 0, .last_end = 0, .start = 0, .keyed = false };
    try std.testing.expect(ln.readsWhole(&s));
    ln.fill_images = true;
    try std.testing.expect(!ln.readsWhole(&s));
    ln.fill.?.cut = true;
    try std.testing.expect(ln.readsWhole(&s));
    s.images = &.{};
    ln.fill.?.cut = false;
    ln.fill_images = false;
    try std.testing.expect(!ln.readsWhole(&s));
}

test "an image pass's spans go at every end: dropped while paused, released while a cut-in reads, and on rank 1" {
    const c = model.chunk_rows;
    for ([_]bool{ false, true }) |released| {
        var t: ImageRig = undefined;
        try t.init();
        defer t.deinit();
        try t.start();
        _ = try t.chunk();
        try t.pause();
        if (released) {
            // a cut-in reads; the paused pass is released meanwhile: it ends with the cut-in, rank 1 hears fill_end
            try t.ln.setAside(&t.short);
            try testBegin(&t.ln, 0, 0);
            try std.testing.expectEqual(Kind.fill_begin, try t.r1.take());
            try std.testing.expectEqual(@as(usize, ImageRig.spans.len), t.r1.aside.spans.items.len);
            t.ln.fill = .{ .s = &t.short, .slot = 0, .base = 0, .len = c / 2, .replay = c / 2 - 128, .last_end = 0, .start = 0, .keyed = true, .cut = true };
            t.ln.held.?.gone = true;
            t.ln.closeFill();
        } else t.ln.dropFill();
        try std.testing.expect(t.ln.fill == null and t.ln.held == null);
        try std.testing.expectEqual(Kind.fill_end, try t.r1.take());
        try std.testing.expectEqual(@as(usize, 0), t.r1.aside.spans.items.len);
    }
    // (std.testing.allocator: a Fill's spans not freed at its end fail the test as a leak)
}

test "the cut-in's line: a text pass's as before; with pictures, the tokens ahead of the pause and whether it is inside one" {
    var buf: [256]u8 = undefined;
    var s: lanes.Stream = undefined;
    s.images = &.{};
    var f: Fill = .{ .s = &s, .slot = 2, .base = 0, .len = 9000, .replay = 0, .last_end = 0, .start = 4096, .keyed = true };
    try std.testing.expectEqualStrings("lanes: step 7 a prompt of 300 tokens cuts in; the pass in slot 2 waits at 4096 of 9000", cutInLine(&buf, 7, 300, f));
    var imgs: [2]lanes.stream.Image = undefined;
    s.images = &imgs;
    var sp = [_]Span{ .{ .at = 4000, .len = 200, .row = 0 }, .{ .at = 6000, .len = 50, .row = 200 } };
    f.spans = &sp;
    try std.testing.expectEqualStrings("lanes: step 7 a prompt of 300 tokens cuts in; the pass in slot 2 waits at 4096 of 9000, 154 image tokens ahead, mid-span 1", cutInLine(&buf, 7, 300, f));
    f.start = 4200; // (at a span's end: not inside it)
    try std.testing.expectEqualStrings("lanes: step 7 a prompt of 300 tokens cuts in; the pass in slot 2 waits at 4200 of 9000, 50 image tokens ahead, mid-span 0", cutInLine(&buf, 7, 300, f));
    f.start = 6050;
    try std.testing.expect(std.mem.endsWith(u8, cutInLine(&buf, 7, 300, f), ", 0 image tokens ahead, mid-span 0"));
}

test "sf-disk's frames: kinds 10-15 after the stock ones, their keys and fields read back to the frame's end" {
    // the stock kinds keep their numbers (a pair with the tier off sends none of the new ones)
    try std.testing.expectEqual(@as(u8, 9), @backingInt(Kind.done));
    try std.testing.expectEqual(@as(u8, 10), @backingInt(Kind.disk_sync));
    try std.testing.expectEqual(@as(u8, 15), @backingInt(Kind.disk_rows));
    const gpa = std.testing.allocator;
    var w: Wire = .{};
    defer w.deinit(gpa);
    var key: pd.Key = undefined;
    for (&key, 0..) |*b, i| b.* = @intCast(i * 7);
    try w.begin(gpa, .disk_load, 41);
    try w.key(gpa, key);
    try w.int(gpa, u32, 146);
    try w.int(gpa, u32, 2);
    try w.int(gpa, u64, 1 << 20);
    var r: Reader = .{ .b = w.buf.items };
    try std.testing.expectEqual(@as(u8, 13), try r.int(u8));
    try std.testing.expectEqual(@as(u64, 41), try r.int(u64));
    try std.testing.expectEqualSlices(u8, &key, &(try r.key()));
    try std.testing.expectEqual(@as(u32, 146), try r.int(u32));
    try std.testing.expectEqual(@as(u32, 2), try r.int(u32));
    try std.testing.expectEqual(@as(u64, 1 << 20), try r.int(u64));
    try r.end();
    try std.testing.expectError(error.ShortFrame, r.key());
}

test "rank 1 answers the reconcile on the link: its tier usable, then a bitmap of rank 0's keys" {
    const gpa = std.testing.allocator;
    var sv: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &sv));
    defer for (sv) |fd| {
        _ = std.c.close(fd);
    };
    const keys = [_]pd.Key{ @splat(1), @splat(2), @splat(3) };
    try followSync(gpa, null, &keys, .{ .fd = sv[1] });
    var buf: [64]u8 = undefined;
    const back: link.Link = .{ .fd = sv[0] };
    var r: Reader = .{ .b = try back.recv(&buf) };
    try std.testing.expectEqual(@as(u8, 0), try r.int(u8)); // no tier on this side: rank 0 turns its own off
    try std.testing.expectEqual(@as(u32, 3), try r.int(u32));
    try std.testing.expectEqualSlices(u8, &.{0}, r.rest());
}

test "a chunk's frame carries rank 0's read-ahead plan to rank 1" {
    const gpa = std.testing.allocator;
    var w: Wire = .{};
    defer w.deinit(gpa);
    for ([_]bool{ true, false }) |pre| {
        try w.begin(gpa, .fill_chunk, 9);
        const f: ChunkFrame = .{ .start = 16384, .n = 1348, .replay = 17604, .pre_read = pre };
        try f.write(&w, gpa);
        var r: Reader = .{ .b = w.buf.items };
        _ = try r.int(u8);
        _ = try r.int(u64);
        const g = try ChunkFrame.read(&r);
        try std.testing.expectEqual(f, g);
        try std.testing.expectEqual(r.b.len, r.at);
    }
    var bad: [21]u8 = @splat(0);
    bad[20] = 2;
    var rb: Reader = .{ .b = &bad };
    try std.testing.expectError(error.BadFrame, ChunkFrame.read(&rb));
}

test "a pass frame carries the race byte, the streams' draft keys and the pass's list to rank 1" {
    const gpa = std.testing.allocator;
    var w: Wire = .{};
    defer w.deinit(gpa);
    const tokens = [_]i64{ 101, 202, 303 };
    const q0 = [_]i64{ 40, 7, 9000 };
    const slots = [_]i64{ 0, 2, 1 };
    var keys: [3]draft.SampleKey = undefined;
    for (&keys, q0, 0..) |*k, q, i| k.* = draftKey(.{ .temperature = 0.6 + 0.2 * @as(f32, @floatFromInt(i)), .top_k = 40, .seed = 918273645 + i, .draft_temperature = 1.0 }, @intCast(q + 1));
    for ([_]bool{ true, false }) |race| {
        try w.begin(gpa, .pass, 3);
        try PassFrame.write(&w, gpa, &tokens, &q0, &slots, 5, if (race) &keys else null, null);
        var r: Reader = .{ .b = w.buf.items };
        _ = try r.int(u8);
        _ = try r.int(u64);
        const f = try PassFrame.read(&r, false);
        try std.testing.expectEqual(r.b.len, r.at);
        try std.testing.expectEqual(@as(usize, 3), f.n);
        try std.testing.expectEqual(@as(usize, 5), f.steps);
        try std.testing.expectEqualSlices(i64, &tokens, f.tokens[0..f.n]);
        try std.testing.expectEqualSlices(i64, &q0, f.q0[0..f.n]);
        try std.testing.expectEqualSlices(i64, &slots, f.slots[0..f.n]);
        try std.testing.expectEqual(race, f.race);
        if (race) try std.testing.expectEqualSlices(draft.SampleKey, &keys, f.draftKeys().?) else try std.testing.expect(f.draftKeys() == null);
        if (race) {
            // a race byte other than 0 or 1 is refused, and keys cut short are a short frame
            const at = w.buf.items.len - 3 * 12 - 1;
            w.buf.items[at] = 2;
            var rb: Reader = .{ .b = w.buf.items[9..] };
            try std.testing.expectError(error.BadFrame, PassFrame.read(&rb, false));
            w.buf.items[at] = 1;
            var rs: Reader = .{ .b = w.buf.items[9 .. w.buf.items.len - 4] };
            try std.testing.expectError(error.ShortFrame, PassFrame.read(&rs, false));
        }
        // TF_DS_DRAFT_VOCAB: the pass's list after the same bytes
        const plain = try gpa.dupe(u8, w.buf.items);
        defer gpa.free(plain);
        const list: short_vocab.Sent = .{ .base = 24576, .count = 812, .hash = 0xfeed_beef };
        try w.begin(gpa, .pass, 3);
        try PassFrame.write(&w, gpa, &tokens, &q0, &slots, 5, if (race) &keys else null, list);
        try std.testing.expectEqualSlices(u8, plain, w.buf.items[0..plain.len]);
        try std.testing.expectEqual(plain.len + 12, w.buf.items.len);
        var rl: Reader = .{ .b = w.buf.items[9..] };
        try std.testing.expectEqual(list, (try PassFrame.read(&rl, true)).list);
        try rl.end();
    }
}

test "a request's telemetry: accepted prefixes, first rejections, full acceptance, EOS drafts, the budget" {
    var t: Telemetry = .{};
    // 4 rows (3 drafts): two accepted, the third rejected
    t.verified(&.{9}, 0, 100, &.{ 5, 6, 7, 8 }, &.{ 6, 7, 1, 2 }, 40.0);
    // 3 rows: the first draft rejected; a draft is the end of sequence
    t.verified(&.{9}, 3, 100, &.{ 5, 9, 7 }, &.{ 4, 0, 0 }, 30.0);
    // 3 rows, every draft accepted, the window reaching the budget
    t.verified(&.{9}, 97, 100, &.{ 1, 2, 3 }, &.{ 2, 3, 4 }, 30.0);
    // a plain round
    t.verified(&.{9}, 99, 100, &.{1}, &.{2}, 20.0);
    try std.testing.expectEqual(@as(u64, 7), t.drafted);
    try std.testing.expectEqual(@as(u64, 4), t.accepted);
    try std.testing.expectEqual(@as(u64, 8), t.committed);
    try std.testing.expectEqual(@as(u64, 1), t.first_rejected);
    try std.testing.expectEqual(@as(u64, 1), t.full_accepted);
    try std.testing.expectEqual(@as(u64, 1), t.eos_drafted);
    try std.testing.expectEqual(@as(u64, 2), t.budget_reached);
    t.draft.add(6.0);
    var buf: [512]u8 = undefined;
    const n = t.write(null, &buf);
    try std.testing.expectEqualStrings("{\"rounds_by_rows\": {\"1\": [1, 20.000, 400.000], \"3\": [2, 60.000, 1800.000], \"4\": [1, 40.000, 1600.000]}, \"draft_ms\": [1, 6.000, 36.000], \"drafted\": 7, \"accepted\": 4, \"committed\": 8, \"first_rejected\": 1, \"full_accepted\": 1, \"eos_drafted\": 1, \"budget_reached\": 2}", buf[0..n]);
    // a buffer too small for the object: nothing, rather than a cut JSON
    var small: [16]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 0), t.write(null, &small));
}

test "draftKey: a sampled stream that asks for it, at its temperature times the draft temperature" {
    // greedy streams, sampled streams that do not ask, and settings without a usable temperature: the best token
    try std.testing.expectEqual(draft.SampleKey{}, draftKey(null, 10));
    try std.testing.expectEqual(draft.SampleKey{}, draftKey(.{ .seed = 5, .temperature = 1.0 }, 10));
    try std.testing.expectEqual(draft.SampleKey{}, draftKey(.{ .seed = 5, .temperature = 0, .draft_temperature = 1 }, 10));
    try std.testing.expectEqual(draft.SampleKey{}, draftKey(.{ .seed = 5, .temperature = 1, .draft_temperature = 1e-60 }, 10));
    // the key the verify row of the token at `position` draws with, the scores over 0.8 x 0.5
    const k = draftKey(.{ .seed = 5, .temperature = 0.8, .draft_temperature = 0.5 }, 1234);
    try std.testing.expectEqual(draft.SampleKey{ .seed = 5, .position = 1234, .inv_t = 2.5 }, k);
    try std.testing.expectEqual(@as(f32, 1.0), draftKey(.{ .seed = 9, .temperature = 1.0, .draft_temperature = 1.0 }, 7).inv_t);
}

fn failedPairThenServe() noreturn {
    ended(error.Timeout);
    while (true) { // the HTTP threads go on as before: only the exit thread may end the process
        const ts: std.c.timespec = .{ .sec = 60, .nsec = 0 };
        _ = std.c.nanosleep(&ts, null);
    }
}

test "a failed pair ends rank 0 with status 3 even when an atexit handler never returns" {
    try std.testing.expectEqual(@as(?u8, pair_exit.code), try pair_exit.statusUnderHeldFini(failedPairThenServe, 5000));
}
