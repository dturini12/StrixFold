//! The card's weight file: what the CUDA kernels of a decode round (zig/kernels/cuda/dsv41_card) read, in the layout they
//! read it in, made once from both ranks' rank caches by tf-dsv41-card-cache (cache_main.zig). Rank 0's tensors outside
//! the routed experts and the drafter, a split tensor's halves joined with rank 1's, rank 1's wo_a slices; not the token
//! embedding (it stays in host memory). tools/dsv41-cuda/chain/weights.py and steps.py LayerDev are the reference.
//!
//! The file, little-endian:
//!   [0, 4096)          the header (Header): magic, version, sizes, both sources' content keys and fingerprints, the
//!                      index's hash, and last the header's own hash
//!   [4096, ..)         the index, JSON: a list of {name, dtype, shape, offset, bytes, xxh64}, in the data's order
//!   [data_offset, end) the tensors, each at a multiple of 256 bytes from data_offset (itself a multiple of 4096), so the
//!                      whole region may go to the card as one allocation and every tensor keeps the kernels' alignment
//!                      (16 bytes at most: T, g, fn, qk, the gate's and the index's weights)
//!
//! What differs from the rank caches' bytes: a trellis is int32 [N / 128, K / 16, 8, 4 K2] (weights.zig strips), the
//! index's head weights are fp16 (the stored values, which the cache widened), engram.qk is q_weight * k_weight, and the
//! eight wo_a slices' suh lie in one tensor (the attention kernel reads them as one, a linear its part).
//!
//! Checks. open, at every start: the size, the magic, the version, the header's and the index's hash, the sources' keys,
//! and every tensor's name, dtype, shape and place against the layout: a truncated file, a damaged header or index, a
//! missing tensor, another model's file; about 1 MB is read. File.check, at every start as each tensor is uploaded (its
//! bytes are read then anyway): the tensor's own hash. fingerprint, at every start, by each rank on its own cache and
//! compared with the header's two: whether the file was made from those caches; the content key cannot say it, it is the
//! hash of the cache's index alone, and two packs of one layout share it. A fingerprint is a sample, places spread over
//! every tensor: it tells another pack, not one changed value between them. Only the tool's --verify mode reads every
//! byte of the file (verify), and only with the two rank caches does it prove that every tensor is what they give
//! (compare).
const std = @import("std");
const builtin = @import("builtin");
const config = @import("../config.zig");
const plan = @import("../plan.zig");
const rank_cache = @import("../rank_cache.zig");
const Io = std.Io;
const DType = rank_cache.DType;
/// Every checksum here: some 27 GB/s on a Zen 4 core (std's XxHash3 does 0.4, too slow for a start's 5 GB).
const XxHash64 = std.hash.XxHash64;

pub const magic = "TFDSCARD";
/// 2: the fingerprints sample each source in several places (1: its first 4 KiB).
pub const version = 2;
/// A tensor's alignment in the data region, and so on the card.
pub const alignment = 256;
const page = 4096;
/// Why a file or a source was refused, for the caller's log line.
pub const Why = config.Why;
pub const Key = [20]u8;

/// The dimensions the layout depends on.
pub const Dims = struct {
    layers: usize,
    hidden: usize,
    vocab: usize,
    heads: usize,
    head_dim: usize,
    q_lora: usize,
    o_lora: usize,
    o_groups: usize,
    experts: usize,
    expert_width: usize,
    index_heads: usize,
    index_head_dim: usize,
    hc: usize,
    engram_in: usize,
    ratios: [config.max_layers]u8,
    kv_sources: config.Ids,
    index_sources: config.Ids,
    engram_layers: config.Ids,

    pub fn of(c: config.Config) Dims {
        return .{
            .layers = c.layers,
            .hidden = c.hidden,
            .vocab = c.vocab,
            .heads = c.heads,
            .head_dim = c.head_dim,
            .q_lora = c.q_lora,
            .o_lora = c.o_lora,
            .o_groups = c.o_groups,
            .experts = c.experts,
            .expert_width = c.expert_width * c.shared_experts,
            .index_heads = c.index_heads,
            .index_head_dim = c.index_head_dim,
            .hc = c.hc,
            .engram_in = (c.engram_ngram - 1) * c.engram_heads * c.engram_head_dim,
            .ratios = c.ratios,
            .kv_sources = c.kv_sources,
            .index_sources = c.index_sources,
            .engram_layers = c.engram_layers,
        };
    }

    /// DeepSeek-V4.1-Flash, the one model the card's kernels are built for (weights.py's constants).
    pub const flash: Dims = .{
        .layers = 40,
        .hidden = 5120,
        .vocab = 129280,
        .heads = 64,
        .head_dim = 512,
        .q_lora = 1280,
        .o_lora = 1024,
        .o_groups = 8,
        .experts = 384,
        .expert_width = 2304,
        .index_heads = 32,
        .index_head_dim = 128,
        .hc = 4,
        .engram_in = 6144,
        .ratios = blk: {
            var r: [config.max_layers]u8 = @splat(0);
            for (2..20) |l| r[l] = 2;
            for (20..40) |l| r[l] = 1;
            break :blk r;
        },
        .kv_sources = ids(&.{ 2, 8, 14, 20 }),
        .index_sources = ids(&.{ 2, 8, 14, 20, 24, 28, 32, 36 }),
        .engram_layers = ids(&.{ 1, 14 }),
    };
};

fn ids(comptime list: []const u16) config.Ids {
    var out: config.Ids = .{ .len = list.len };
    for (list, 0..) |x, i| out.items[i] = x;
    return out;
}

/// A tensor that is not part of a linear. `norm` belongs to no layer; the rest are a layer's.
pub const Role = enum(u8) {
    attn_norm,
    hc_attn_fn,
    hc_attn_scale,
    hc_attn_base,
    ffn_norm,
    hc_ffn_fn,
    hc_ffn_scale,
    hc_ffn_base,
    q_norm,
    kv_norm,
    sink,
    gate_w,
    gate_b,
    /// Every wo_a slice's suh, joined: fp16 [heads * head_dim].
    wo_a_suh,
    comp_norm,
    idx_k_norm,
    /// fp16 [index heads, hidden].
    idx_proj_h,
    /// q_weight * k_weight, fp32 [hc, hidden].
    engram_qk,
    norm,
};

/// An EXL3 linear. `head` belongs to no layer; the rest are a layer's.
pub const Proj = enum(u8) {
    wq_a,
    wkv,
    comp_wkv,
    comp_wgate,
    wq_b,
    idx_wq_b,
    idx_wk,
    wo_a_0,
    wo_a_1,
    wo_a_2,
    wo_a_3,
    wo_a_4,
    wo_a_5,
    wo_a_6,
    wo_a_7,
    wo_b,
    shared_w1,
    shared_w3,
    shared_w2,
    engram_wkv,
    head,

    /// The slice of group `g`.
    pub fn woA(g: usize) Proj {
        return @fromBackingInt(@intCast(@backingInt(Proj.wo_a_0) + g));
    }

    fn slice(p: Proj) ?usize {
        const i = @backingInt(p);
        const first = @backingInt(Proj.wo_a_0);
        return if (i >= first and i <= @backingInt(Proj.wo_a_7)) i - first else null;
    }
};

const n_roles = std.enums.values(Role).len;
const n_slots = n_roles + 3 * std.enums.values(Proj).len;
const Part = enum { T, suh, svh };

fn partSlot(p: Proj, part: Part) u8 {
    return @intCast(n_roles + 3 * @as(usize, @backingInt(p)) + @backingInt(part));
}

/// One rank-cache tensor a card tensor is made from. A trellis' last dimension (16 x bits) is the file's: 0 until known.
const Source = struct {
    rank: u1,
    key: []const u8,
    dtype: DType,
    dims: u8,
    shape: [4]usize,
    offset: u64 = 0,
    bytes: u64 = 0,
};

/// How a tensor's bytes come from its sources: one after the other; as strips, two halves joined on the rows or the
/// columns; fp32 to fp16; the two sources' product.
const Op = enum { join, strips, strips_k, strips_n, half, product };

/// One tensor of the card file: what it is and what it is made from.
const Spec = struct {
    name: []const u8,
    layer: ?u16,
    slot: u8,
    dtype: DType,
    dims: u8,
    shape: [4]usize,
    op: Op,
    src: []Source,
    /// Rank 1's copy of a scale both halves share: it must equal src[0].
    twin: ?*Source = null,

    fn bytes(s: *const Spec) u64 {
        var n: u64 = s.dtype.size();
        for (s.shape[0..s.dims]) |d| n *= d;
        return n;
    }

    fn trellis(s: *const Spec) bool {
        return s.op == .strips or s.op == .strips_k or s.op == .strips_n;
    }
};

const Layout = struct {
    a: std.mem.Allocator,
    d: Dims,
    out: std.ArrayList(Spec) = .empty,

    fn shape4(dims: []const usize) [4]usize {
        var out: [4]usize = @splat(1);
        @memcpy(out[0..dims.len], dims);
        return out;
    }

    fn name(b: *Layout, layer: ?usize, comptime fmt: []const u8, args: anytype) ![]const u8 {
        const tail = try std.fmt.allocPrint(b.a, fmt, args);
        return if (layer) |l| std.fmt.allocPrint(b.a, "layers.{d}.{s}", .{ l, tail }) else tail;
    }

    fn source(b: *Layout, rank: u1, tensor: []const u8, dtype: DType, dims: []const usize) !Source {
        var buf: [256]u8 = undefined;
        const key = try plan.plainKey(&buf, tensor, if (dtype == .bf16) null else dtype);
        return .{ .rank = rank, .key = try b.a.dupe(u8, key), .dtype = dtype, .dims = @intCast(dims.len), .shape = shape4(dims) };
    }

    fn add(b: *Layout, layer: ?usize, slot: u8, called: []const u8, dtype: DType, dims: []const usize, op: Op, src: []const Source, twin: ?Source) !void {
        const t: ?*Source = if (twin) |x| blk: {
            const p = try b.a.create(Source);
            p.* = x;
            break :blk p;
        } else null;
        try b.out.append(b.a, .{
            .name = called,
            .layer = if (layer) |l| @intCast(l) else null,
            .slot = slot,
            .dtype = dtype,
            .dims = @intCast(dims.len),
            .shape = shape4(dims),
            .op = op,
            .src = try b.a.dupe(Source, src),
            .twin = t,
        });
    }

    /// A tensor both ranks hold whole, as rank 0 stores it.
    fn plain(b: *Layout, layer: ?usize, role: Role, tensor: []const u8, dtype: DType, dims: []const usize) !void {
        const n = try b.name(layer, "{s}", .{tensor});
        try b.add(layer, @backingInt(role), n, dtype, dims, .join, &.{try b.source(0, n, dtype, dims)}, null);
    }

    const Split = enum { none, k, n };

    fn part(b: *Layout, rank: u1, prefix: []const u8, k: usize, n: usize, split: Split, which: Part) !Source {
        var buf: [256]u8 = undefined;
        const r: usize = rank;
        const kr = if (split == .k) k / 2 else k;
        const nr = if (split == .n) n / 2 else n;
        const key = try plan.partKey(&buf, prefix, if (split == .n) .{ r * nr, (r + 1) * nr } else null, if (split == .k) .{ r * kr, (r + 1) * kr } else null, if (which == .T) "tr" else @tagName(which));
        return .{
            .rank = rank,
            .key = try b.a.dupe(u8, key),
            .dtype = if (which == .T) .i16 else .f16,
            .dims = if (which == .T) 3 else 1,
            .shape = switch (which) {
                .T => .{ kr / 16, nr / 16, 0, 1 },
                .suh => .{ kr, 1, 1, 1 },
                .svh => .{ nr, 1, 1, 1 },
            },
        };
    }

    /// An EXL3 linear of the whole shape K x N: T, suh (a wo_a slice's is in wo_a_suh), svh.
    fn linear(b: *Layout, layer: ?usize, p: Proj, tensor: []const u8, k: usize, n: usize, split: Split) !void {
        const prefix = try b.name(layer, "{s}", .{tensor});
        const rank: u1 = if (p.slice()) |g| @intCast(g / (b.d.o_groups / 2)) else 0;
        for (std.enums.values(Part)) |w| {
            if (w == .suh and p.slice() != null) continue;
            const called = try std.fmt.allocPrint(b.a, "{s}.{t}", .{ prefix, w });
            const dims: []const usize = switch (w) {
                .T => &.{ n / 128, k / 16, 8, 0 },
                .suh => &.{k},
                .svh => &.{n},
            };
            const dtype: DType = if (w == .T) .i32 else .f16;
            const first = try b.part(rank, prefix, k, n, split, w);
            const op: Op = if (w != .T) .join else switch (split) {
                .none => .strips,
                .k => .strips_k,
                .n => .strips_n,
            };
            if (split == .none) {
                try b.add(layer, partSlot(p, w), called, dtype, dims, op, &.{first}, null);
                continue;
            }
            const second = try b.part(1, prefix, k, n, split, w);
            // the scale of the axis that is not split is whole on both ranks, and the same
            const shared = (split == .n and w == .suh) or (split == .k and w == .svh);
            if (shared) try b.add(layer, partSlot(p, w), called, dtype, dims, op, &.{first}, second) else try b.add(layer, partSlot(p, w), called, dtype, dims, op, &.{ first, second }, null);
        }
    }

    fn run(b: *Layout) ![]Spec {
        const d = b.d;
        const fn_rows = d.hc * (d.hc + 2);
        const out_k = d.heads * d.head_dim / d.o_groups;
        for (0..d.layers) |l| {
            try b.plain(l, .attn_norm, "attn_norm.weight", .bf16, &.{d.hidden});
            try b.plain(l, .hc_attn_fn, "hc_attn_fn", .f32, &.{ fn_rows, d.hc * d.hidden });
            try b.plain(l, .hc_attn_scale, "hc_attn_scale", .f32, &.{3});
            try b.plain(l, .hc_attn_base, "hc_attn_base", .f32, &.{fn_rows});
            try b.linear(l, .wq_a, "attn.wq_a", d.hidden, d.q_lora, .none);
            try b.plain(l, .q_norm, "attn.q_norm.weight", .bf16, &.{d.q_lora});
            try b.linear(l, .wkv, "attn.wkv", d.hidden, d.head_dim, .none);
            try b.plain(l, .kv_norm, "attn.kv_norm.weight", .bf16, &.{d.head_dim});
            if (d.kv_sources.has(l)) {
                try b.linear(l, .comp_wkv, "attn.compressor.wkv", d.hidden, d.head_dim, .none);
                if (d.ratios[l] > 1) try b.linear(l, .comp_wgate, "attn.compressor.wgate", d.hidden, d.head_dim, .none);
                try b.plain(l, .comp_norm, "attn.compressor.norm.weight", .bf16, &.{d.head_dim});
                try b.linear(l, .idx_wk, "attn.indexer.wk", d.head_dim, d.index_head_dim, .none);
                try b.plain(l, .idx_k_norm, "attn.indexer.k_norm.weight", .bf16, &.{d.index_head_dim});
            }
            try b.linear(l, .wq_b, "attn.wq_b", d.q_lora, d.heads * d.head_dim, .n);
            if (d.index_sources.has(l)) {
                try b.linear(l, .idx_wq_b, "attn.indexer.wq_b", d.q_lora, d.index_heads * d.index_head_dim, .none);
                const n = try b.name(l, "attn.indexer.weights_proj.weight", .{});
                const dims: []const usize = &.{ d.index_heads, d.hidden };
                try b.add(l, @backingInt(Role.idx_proj_h), try b.name(l, "attn.indexer.weights_proj_h", .{}), .f16, dims, .half, &.{try b.source(0, n, .f32, dims)}, null);
            }
            try b.plain(l, .sink, "attn.attn_sink", .f32, &.{d.heads});
            {
                const suh = try b.a.alloc(Source, d.o_groups);
                for (suh, 0..) |*s, g| s.* = try b.part(@intCast(g / (d.o_groups / 2)), try b.name(l, "attn.wo_a.slice.{d}", .{g}), out_k, d.o_lora, .none, .suh);
                try b.add(l, @backingInt(Role.wo_a_suh), try b.name(l, "attn.wo_a.suh", .{}), .f16, &.{d.heads * d.head_dim}, .join, suh, null);
            }
            for (0..d.o_groups) |g| try b.linear(l, .woA(g), try std.fmt.allocPrint(b.a, "attn.wo_a.slice.{d}", .{g}), out_k, d.o_lora, .none);
            try b.linear(l, .wo_b, "attn.wo_b", d.o_groups * d.o_lora, d.hidden, .k);
            try b.plain(l, .ffn_norm, "ffn_norm.weight", .bf16, &.{d.hidden});
            try b.plain(l, .hc_ffn_fn, "hc_ffn_fn", .f32, &.{ fn_rows, d.hc * d.hidden });
            try b.plain(l, .hc_ffn_scale, "hc_ffn_scale", .f32, &.{3});
            try b.plain(l, .hc_ffn_base, "hc_ffn_base", .f32, &.{fn_rows});
            try b.plain(l, .gate_w, "ffn.gate.weight", .f16, &.{ d.experts, d.hidden });
            try b.plain(l, .gate_b, "ffn.gate.bias", .f32, &.{d.experts});
            try b.linear(l, .shared_w1, "ffn.shared_experts.w1", d.hidden, d.expert_width, .n);
            try b.linear(l, .shared_w3, "ffn.shared_experts.w3", d.hidden, d.expert_width, .n);
            try b.linear(l, .shared_w2, "ffn.shared_experts.w2", d.expert_width, d.hidden, .k);
            if (d.engram_layers.has(l)) {
                try b.linear(l, .engram_wkv, "engram.wkv", d.engram_in, (d.hc + 1) * d.hidden, .k);
                const dims: []const usize = &.{ d.hc, d.hidden };
                const q = try b.source(0, try b.name(l, "engram.q_weight", .{}), .f32, dims);
                const k = try b.source(0, try b.name(l, "engram.k_weight", .{}), .f32, dims);
                try b.add(l, @backingInt(Role.engram_qk), try b.name(l, "engram.qk", .{}), .f32, dims, .product, &.{ q, k }, null);
            }
        }
        try b.plain(null, .norm, "norm.weight", .bf16, &.{d.hidden});
        try b.linear(null, .head, "head", d.hidden, d.vocab, .n);
        return b.out.items;
    }
};

/// Every tensor of the card file in its order, in arena `a`.
fn layout(a: std.mem.Allocator, d: Dims) ![]Spec {
    if (d.o_groups != 8) return error.UnsupportedShape;
    var b: Layout = .{ .a = a, .d = d };
    return b.run();
}

/// The trellis widths dense.cu has kernels for, as int32 words a tile (4 K2).
fn wordsOk(words: usize) bool {
    return words == 4 * 8 or words == 4 * 10 or words == 4 * 12 or words == 4 * 16;
}

// ---- the header and the index ----

const Header = struct {
    tensors: u32,
    file_bytes: u64,
    index_bytes: u64,
    data_offset: u64,
    keys: [2]Key,
    prints: [2]u64,
    index_hash: u64,

    fn write(h: Header, out: *[page]u8) void {
        @memset(out, 0);
        @memcpy(out[0..8], magic);
        std.mem.writeInt(u32, out[8..12], version, .little);
        std.mem.writeInt(u32, out[12..16], h.tensors, .little);
        inline for (.{ h.file_bytes, h.index_bytes, h.data_offset, h.prints[0], h.prints[1], h.index_hash }, 0..) |v, i| std.mem.writeInt(u64, out[16 + 8 * i ..][0..8], v, .little);
        @memcpy(out[64..84], &h.keys[0]);
        @memcpy(out[84..104], &h.keys[1]);
        std.mem.writeInt(u64, out[page - 8 ..], XxHash64.hash(0, out[0 .. page - 8]), .little);
    }

    fn read(in: *const [page]u8, why: *Why) !Header {
        if (!std.mem.eql(u8, in[0..8], magic)) {
            why.set("it does not begin with {s}: not a card file", .{magic});
            return error.NotACardFile;
        }
        const v = std.mem.readInt(u32, in[8..12], .little);
        if (v < version) {
            why.set("format version {d}, older than this build's {d}: write the file again with this build's tool", .{ v, version });
            return error.CardFileOld;
        }
        if (v != version) {
            why.set("format version {d}, this build reads version {d}: write the file again with this build's tool", .{ v, version });
            return error.CardFileVersion;
        }
        if (std.mem.readInt(u64, in[page - 8 ..], .little) != XxHash64.hash(0, in[0 .. page - 8])) {
            why.set("the header's checksum is wrong: the file is damaged", .{});
            return error.CardFileDamaged;
        }
        var n: [6]u64 = undefined;
        for (&n, 0..) |*x, i| x.* = std.mem.readInt(u64, in[16 + 8 * i ..][0..8], .little);
        return .{ .tensors = std.mem.readInt(u32, in[12..16], .little), .file_bytes = n[0], .index_bytes = n[1], .data_offset = n[2], .prints = .{ n[3], n[4] }, .index_hash = n[5], .keys = .{ in[64..84].*, in[84..104].* } };
    }
};

/// One tensor of an open file. `offset` counts from the data region's start (File.data).
pub const Tensor = struct {
    name: []const u8,
    dtype: DType,
    rank: u8,
    shape: [4]usize,
    offset: u64,
    bytes: u64,
    xxh64: u64,
};

/// A linear's place in the data region and its shape, as dense.h's helpers take them (K2: half bits a weight).
pub const Linear = struct { T: u64, suh: u64, svh: u64, K: usize, N: usize, K2: usize };

const Row = struct { name: []const u8, dtype: []const u8, shape: []const usize, offset: u64, bytes: u64, xxh64: []const u8 };

fn writeIndex(w: *Io.Writer, tensors: []const Tensor) !void {
    try w.writeByte('[');
    for (tensors, 0..) |t, i| {
        try w.print("{s}{{\"name\": \"{s}\", \"dtype\": \"{s}\", \"shape\": [", .{ if (i > 0) ",\n" else "", t.name, t.dtype.name() });
        for (t.shape[0..t.rank], 0..) |x, k| try w.print("{s}{d}", .{ if (k > 0) ", " else "", x });
        try w.print("], \"offset\": {d}, \"bytes\": {d}, \"xxh64\": \"{x:0>16}\"}}", .{ t.offset, t.bytes, t.xxh64 });
    }
    try w.writeAll("]\n");
}

pub const OpenOptions = struct {
    dims: Dims = .flash,
    /// The content keys the file must have been made from (sourceKey of the ranks' cache names); null: not checked.
    keys: [2]?Key = .{ null, null },
};

/// An open card file, mapped read-only.
pub const File = struct {
    arena: std.heap.ArenaAllocator,
    file: Io.File,
    map: []align(std.heap.page_size_min) const u8,
    header: Header,
    tensors: []const Tensor,
    slots: []const u16,
    layers: usize,

    /// Opens and maps the file at `path` with the checks of every start (the top of this file); `why` says what is wrong.
    pub fn open(gpa: std.mem.Allocator, io: Io, path: []const u8, o: OpenOptions, why: *Why) !File {
        const file = Io.Dir.cwd().openFile(io, path, .{}) catch |err| {
            why.set("cannot open it: {t}", .{err});
            return err;
        };
        errdefer file.close(io);
        const len = try file.length(io);
        var head: [page]u8 = @splat(0);
        const got = try file.readPositionalAll(io, &head, 0);
        if (got < page and std.mem.startsWith(u8, &head, magic)) {
            why.set("{d} bytes, less than a header: the file is truncated", .{len});
            return error.CardFileTruncated;
        }
        const h = try Header.read(&head, why);
        if (len != h.file_bytes) {
            why.set("{d} bytes, the header says {d}: the file is {s}", .{ len, h.file_bytes, if (len < h.file_bytes) "truncated" else "damaged" });
            return if (len < h.file_bytes) error.CardFileTruncated else error.CardFileDamaged;
        }
        for (o.keys, h.keys, 0..) |want, have, r| if (want) |k| if (!std.mem.eql(u8, &k, &have)) {
            why.set("made from rank {d}'s cache {s}, not {s}", .{ r, &have, &k });
            return error.CardFileOtherSource;
        };
        if (h.data_offset % page != 0 or h.data_offset > len or h.index_bytes > h.data_offset - page) {
            why.set("the header's sizes contradict each other", .{});
            return error.CardFileDamaged;
        }
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const json = try a.alloc(u8, @intCast(h.index_bytes));
        if (try file.readPositionalAll(io, json, page) != json.len or XxHash64.hash(0, json) != h.index_hash) {
            why.set("the index's checksum is wrong: the file is damaged", .{});
            return error.CardFileDamaged;
        }
        const rows = std.json.parseFromSliceLeaky([]const Row, a, json, .{}) catch |err| {
            why.set("the index does not parse: {t}", .{err});
            return error.CardFileDamaged;
        };
        const specs = try layout(a, o.dims);
        const tensors = try a.alloc(Tensor, rows.len);
        const slots = try a.alloc(u16, (o.dims.layers + 1) * n_slots);
        @memset(slots, std.math.maxInt(u16));
        var at: u64 = 0;
        for (specs, 0..) |s, i| {
            if (i >= rows.len or !std.mem.eql(u8, rows[i].name, s.name)) {
                why.set("tensor {s} is missing ({s} in its place)", .{ s.name, if (i < rows.len) rows[i].name else "the index's end" });
                return error.CardFileLayout;
            }
            const r = rows[i];
            const dtype = DType.parse(r.dtype);
            var ok = dtype == s.dtype and r.shape.len == s.dims;
            if (ok) for (r.shape, s.shape[0..s.dims], 0..) |x, y, k| {
                ok = ok and (x == y or (s.trellis() and k == 3 and wordsOk(x)));
            };
            if (!ok) {
                why.set("tensor {s} is {s} {any}, not what the kernels read ({s} {any})", .{ s.name, r.dtype, r.shape, s.dtype.name(), s.shape[0..s.dims] });
                return error.CardFileLayout;
            }
            var bytes: u64 = s.dtype.size();
            for (r.shape) |x| bytes *= x;
            if (r.offset != at or r.bytes != bytes or at + bytes > len - h.data_offset) {
                why.set("tensor {s}'s place, {d} + {d} bytes, is not the layout's", .{ s.name, r.offset, r.bytes });
                return error.CardFileLayout;
            }
            at = std.mem.alignForward(u64, at + bytes, alignment);
            tensors[i] = .{ .name = s.name, .dtype = s.dtype, .rank = s.dims, .shape = Layout.shape4(r.shape), .offset = r.offset, .bytes = bytes, .xxh64 = std.fmt.parseInt(u64, r.xxh64, 16) catch return error.CardFileDamaged };
            slots[(if (s.layer) |l| l else o.dims.layers) * n_slots + s.slot] = @intCast(i);
        }
        if (rows.len != specs.len or h.tensors != specs.len) {
            why.set("{d} tensors, the layout has {d}", .{ rows.len, specs.len });
            return error.CardFileLayout;
        }
        const map = try std.posix.mmap(null, @intCast(len), .{ .READ = true }, .{ .TYPE = .SHARED }, file.handle, 0);
        return .{ .arena = arena, .file = file, .map = map, .header = h, .tensors = tensors, .slots = slots, .layers = o.dims.layers };
    }

    pub fn close(f: *File, io: Io) void {
        std.posix.munmap(f.map);
        f.file.close(io);
        f.arena.deinit();
        f.* = undefined;
    }

    /// The data region: what one allocation on the card holds, tensors at their offsets.
    pub fn data(f: *const File) []const u8 {
        return f.map[@intCast(f.header.data_offset)..];
    }

    pub fn bytesOf(f: *const File, t: *const Tensor) []const u8 {
        return f.data()[@intCast(t.offset)..][0..@intCast(t.bytes)];
    }

    fn find(f: *const File, layer: ?usize, slot: u8) ?*const Tensor {
        if (layer) |l| if (l >= f.layers) return null;
        const i = f.slots[(layer orelse f.layers) * n_slots + slot];
        return if (i == std.math.maxInt(u16)) null else &f.tensors[i];
    }

    /// The layer the tensor at `index` of `tensors` belongs to; f.layers: none of them (the head, the last norm).
    pub fn layerOf(f: *const File, index: usize) ?usize {
        for (0..f.layers + 1) |l| for (f.slots[l * n_slots ..][0..n_slots]) |i| if (i == index) return l;
        return null;
    }

    /// The tensor of `role` in `layer` (null: outside the layers, norm); null when the layer has none.
    pub fn tensor(f: *const File, layer: ?usize, role: Role) ?*const Tensor {
        return f.find(layer, @backingInt(role));
    }

    /// The linear `p` of `layer` (null: outside the layers, head); null when the layer has none.
    pub fn linear(f: *const File, layer: ?usize, p: Proj) ?Linear {
        const T = f.find(layer, partSlot(p, .T)) orelse return null;
        const svh = f.find(layer, partSlot(p, .svh)) orelse return null;
        const k = T.shape[1] * 16;
        const suh = if (p.slice()) |g| (f.tensor(layer, .wo_a_suh) orelse return null).offset + g * k * 2 else (f.find(layer, partSlot(p, .suh)) orelse return null).offset;
        return .{ .T = T.offset, .suh = suh, .svh = svh.offset, .K = k, .N = T.shape[0] * 128, .K2 = T.shape[3] / 4 };
    }

    /// Whether the tensor's bytes are the ones the tool wrote: called on each tensor before its upload.
    pub fn check(f: *const File, t: *const Tensor, why: *Why) !void {
        if (XxHash64.hash(0, f.bytesOf(t)) != t.xxh64) {
            why.set("tensor {s}'s checksum is wrong: the file is damaged", .{t.name});
            return error.CardFileDamaged;
        }
    }

    /// Every tensor's checksum, by reads of `buf` that leave nothing in the page cache.
    pub fn verify(f: *const File, io: Io, buf: []u8, pace: *Pace, why: *Why) !void {
        for (f.tensors) |*t| {
            var h: XxHash64 = .init(0);
            var done: u64 = 0;
            while (done < t.bytes) {
                const n: usize = @intCast(@min(buf.len, t.bytes - done));
                try readAt(f.file, io, buf[0..n], f.header.data_offset + t.offset + done, pace);
                h.update(buf[0..n]);
                done += n;
            }
            if (h.final() != t.xxh64) {
                why.set("tensor {s}'s checksum is wrong: the file is damaged", .{t.name});
                return error.CardFileDamaged;
            }
        }
    }
};

// ---- the sources ----

/// The content key in a rank cache's name (rank{r}of2-<key>.bin).
pub fn sourceKey(path: []const u8, rank: u1) !Key {
    const base = std.fs.path.basename(path);
    var buf: [16]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&buf, "rank{d}of2-", .{rank});
    if (base.len != prefix.len + 20 + 4 or !std.mem.startsWith(u8, base, prefix) or !std.mem.endsWith(u8, base, ".bin")) return error.NotARankCacheName;
    return base[prefix.len..][0..20].*;
}

/// The places of a source that go into its rank's fingerprint, the first at its start and the last at its end, and the
/// bytes of each. A source no longer than all of them together is read whole.
const print_places = 8;
const print_bytes = 4096;
/// Reads at once: a cold SSD answers many small reads in the time of a few.
const print_threads = 16;

/// Finds the rank's sources in its cache's index: their places, and the trellis widths.
fn resolve(specs: []Spec, rank: u1, ix: *const rank_cache.Index, why: *Why) !void {
    for (specs) |*s| {
        for (0..s.src.len + 1) |i| {
            const x = if (i < s.src.len) &s.src[i] else s.twin orelse continue;
            if (x.rank != rank) continue;
            const e = ix.get(x.key) orelse {
                why.set("rank {d}'s cache has no {s}", .{ rank, x.key });
                return error.MissingTensor;
            };
            var ok = e.dtype == x.dtype and e.rank == x.dims;
            if (ok) for (e.shape[0..e.rank], x.shape[0..x.dims]) |have, want| {
                ok = ok and (have == want or (want == 0 and have % 8 == 0 and wordsOk(have / 2)));
            };
            if (!ok) {
                why.set("rank {d}'s {s} is {t} {any}, not {t} {any}", .{ rank, x.key, e.dtype, e.shape[0..e.rank], x.dtype, x.shape[0..x.dims] });
                return error.UnexpectedTensor;
            }
            x.shape = e.shape;
            x.offset = e.offset;
            x.bytes = e.bytes;
            if (s.trellis()) {
                const words = e.shape[2] / 2;
                if (s.shape[3] != 0 and s.shape[3] != words) {
                    why.set("{s}: the ranks' halves have different widths", .{s.name});
                    return error.UnexpectedTensor;
                }
                s.shape[3] = words;
            }
        }
    }
}

/// One read of a fingerprint, and its hash.
const Sample = struct { offset: u64, len: usize, hash: u64 = 0 };

const Sampler = struct {
    io: Io,
    file: Io.File,
    samples: []Sample,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),

    fn run(p: *Sampler) void {
        var buf: [print_places * print_bytes]u8 = undefined;
        while (!p.failed.load(.monotonic)) {
            const i = p.next.fetchAdd(1, .monotonic);
            if (i >= p.samples.len) return;
            const x = &p.samples[i];
            const n = p.file.readPositionalAll(p.io, buf[0..x.len], x.offset) catch 0;
            if (n != x.len) return p.failed.store(true, .monotonic);
            x.hash = XxHash64.hash(0, buf[0..n]);
        }
    }
};

/// The hash of the samples' hashes, in the layout's order whichever thread read them. Scales both ranks hold count too.
fn printOf(gpa: std.mem.Allocator, io: Io, file: Io.File, specs: []const Spec, rank: u1, why: *Why) !u64 {
    var samples: std.ArrayList(Sample) = .empty;
    defer samples.deinit(gpa);
    for (specs) |s| for (0..s.src.len + 1) |i| {
        const x = if (i < s.src.len) s.src[i] else if (s.twin) |t| t.* else continue;
        if (x.rank != rank) continue;
        if (x.bytes <= print_places * print_bytes) {
            try samples.append(gpa, .{ .offset = x.offset, .len = @intCast(x.bytes) });
        } else for (0..print_places) |k| {
            try samples.append(gpa, .{ .offset = x.offset + (x.bytes - print_bytes) * k / (print_places - 1), .len = print_bytes });
        }
    };
    var p: Sampler = .{ .io = io, .file = file, .samples = samples.items };
    var threads: [print_threads - 1]std.Thread = undefined;
    var started: usize = 0;
    // a thread that does not start leaves its reads to the others: this one takes part
    for (&threads) |*t| {
        t.* = std.Thread.spawn(.{}, Sampler.run, .{&p}) catch break;
        started += 1;
    }
    p.run();
    for (threads[0..started]) |t| t.join();
    if (p.failed.load(.monotonic)) {
        why.set("rank {d}'s cache cannot be read whole for its fingerprint", .{rank});
        return error.ShortRead;
    }
    var h: XxHash64 = .init(0);
    for (samples.items) |x| h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, x.hash)));
    return h.final();
}

/// The fingerprint of rank `rank`'s open cache, from that cache alone, so each rank makes its own on its node: 4 KiB at
/// each of eight places spread over every tensor the card file takes from it. Equal to File.header.prints[rank] when the
/// file was made from this cache.
pub fn fingerprint(gpa: std.mem.Allocator, io: Io, cache: Io.File, ix: *const rank_cache.Index, rank: u1, d: Dims, why: *Why) !u64 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const specs = try layout(arena.allocator(), d);
    try resolve(specs, rank, ix, why);
    return printOf(gpa, io, cache, specs, rank, why);
}

/// A limit on the bytes read and written a second, together (0: none).
pub const Pace = struct {
    io: Io,
    rate: u64 = 0,
    done: u64 = 0,
    start: i96,

    pub fn init(io: Io, rate: u64) Pace {
        return .{ .io = io, .rate = rate, .start = Io.Clock.awake.now(io).toNanoseconds() };
    }

    fn step(p: *Pace, n: usize) void {
        p.done += n;
        if (p.rate == 0) return;
        const due = p.start + @divFloor(@as(i96, p.done) * std.time.ns_per_s, p.rate);
        const now = Io.Clock.awake.now(p.io).toNanoseconds();
        if (due > now) Io.sleep(p.io, .fromNanoseconds(@intCast(due - now)), .awake) catch {};
    }
};

/// Tells the kernel the file's pages around [offset, offset + n) are not needed again.
fn drop(file: Io.File, offset: u64, n: u64) void {
    if (builtin.os.tag != .linux) return;
    const from = std.mem.alignBackward(u64, offset, page);
    _ = std.os.linux.fadvise(file.handle, @intCast(from), @intCast(std.mem.alignForward(u64, offset + n, page) - from), std.os.linux.POSIX_FADV.DONTNEED);
}

fn readAt(file: Io.File, io: Io, buf: []u8, offset: u64, pace: *Pace) !void {
    if (try file.readPositionalAll(io, buf, offset) != buf.len) return error.ShortRead;
    drop(file, offset, buf.len);
    pace.step(buf.len);
}

/// Both ranks' caches, open, and the card file's tensors resolved in them.
pub const Sources = struct {
    arena: std.heap.ArenaAllocator,
    files: [2]Io.File,
    keys: [2]Key,
    prints: [2]u64,
    specs: []Spec,

    /// Opens the two rank caches: their names' keys must be their indexes' hashes, every tensor there and as expected.
    pub fn open(gpa: std.mem.Allocator, io: Io, paths: [2][]const u8, d: Dims, why: *Why) !Sources {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const specs = try layout(arena.allocator(), d);
        var out: Sources = .{ .arena = undefined, .files = undefined, .keys = undefined, .prints = undefined, .specs = specs };
        var opened: usize = 0;
        errdefer for (out.files[0..opened]) |f| f.close(io);
        for (paths, 0..) |path, i| {
            const rank: u1 = @intCast(i);
            out.keys[i] = sourceKey(path, rank) catch |err| {
                why.set("{s} is not named rank{d}of2-<20 hex digits>.bin", .{ path, i });
                return err;
            };
            const file = Io.Dir.cwd().openFile(io, path, .{}) catch |err| {
                why.set("cannot open {s}: {t}", .{ path, err });
                return err;
            };
            out.files[i] = file;
            opened += 1;
            // the reads skip through the file: no read-ahead past them
            if (builtin.os.tag == .linux) _ = std.os.linux.fadvise(file.handle, 0, 0, std.os.linux.POSIX_FADV.RANDOM);
            var ix = readIndex(gpa, io, file, &out.keys[i], why) catch |err| {
                if (why.len == 0) why.set("{s} is not a whole rank cache: {t}", .{ path, err });
                return err;
            };
            defer ix.deinit();
            try resolve(specs, rank, &ix, why);
            out.prints[i] = try printOf(gpa, io, file, specs, rank, why);
        }
        out.arena = arena;
        return out;
    }

    /// rank_cache.open's index, its JSON's SHA-256 checked against the name's key.
    fn readIndex(gpa: std.mem.Allocator, io: Io, file: Io.File, key: *const Key, why: *Why) !rank_cache.Index {
        const len = try file.length(io);
        var tail: [16]u8 = undefined;
        if (len < 16 or try file.readPositionalAll(io, &tail, len - 16) != 16 or !std.mem.eql(u8, tail[8..], rank_cache.magic)) return error.BadRankCache;
        const at = std.mem.readInt(u64, tail[0..8], .little);
        if (at > len - 16 or len - 16 - at > 1 << 30) return error.BadRankCache;
        const json = try gpa.alloc(u8, @intCast(len - 16 - at));
        defer gpa.free(json);
        if (try file.readPositionalAll(io, json, at) != json.len) return error.BadRankCache;
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(json, &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, hex[0..20], key)) {
            why.set("the cache named {s} holds an index with the key {s}", .{ key, hex[0..20] });
            return error.WrongContentKey;
        }
        return rank_cache.parseIndex(gpa, json, at);
    }

    pub fn close(s: *Sources, io: Io) void {
        for (s.files) |f| f.close(io);
        s.arena.deinit();
        s.* = undefined;
    }
};

// ---- making the tensors ----

/// Memory the writer holds besides the indexes: one piece of a tensor, and the reads it is made from.
const piece_bytes = 16 << 20;
const read_bytes = 4 << 20;
/// Written bytes between two syncs: what may wait in memory to reach the disk.
const sync_bytes = 64 << 20;

/// Makes the tensors' bytes from the sources, in order, a piece at a time.
const Maker = struct {
    io: Io,
    s: *const Sources,
    pace: *Pace,
    piece: []u8,
    in: []u8,
    /// Where the bytes go: the file at `at`, or nowhere (compare: only the hash).
    out: ?Io.File,
    at: u64 = 0,
    unsynced: u64 = 0,
    hash: XxHash64 = undefined,

    fn init(gpa: std.mem.Allocator, io: Io, s: *const Sources, pace: *Pace, out: ?Io.File) !Maker {
        const piece = try gpa.alloc(u8, piece_bytes);
        errdefer gpa.free(piece);
        return .{ .io = io, .s = s, .pace = pace, .piece = piece, .in = try gpa.alloc(u8, read_bytes), .out = out };
    }

    fn deinit(m: *Maker, gpa: std.mem.Allocator) void {
        gpa.free(m.piece);
        gpa.free(m.in);
    }

    fn read(m: *Maker, x: *const Source, buf: []u8, from: u64) !void {
        std.debug.assert(from + buf.len <= x.bytes);
        try readAt(m.s.files[x.rank], m.io, buf, x.offset + from, m.pace);
    }

    fn emit(m: *Maker, bytes: []const u8) !void {
        m.hash.update(bytes);
        const f = m.out orelse return;
        try f.writePositionalAll(m.io, bytes, m.at);
        m.at += bytes.len;
        m.unsynced += bytes.len;
        m.pace.step(bytes.len);
        if (m.unsynced >= sync_bytes) {
            try f.sync(m.io);
            drop(f, 0, m.at);
            m.unsynced = 0;
        }
    }

    /// One tensor, its hash returned.
    fn run(m: *Maker, t: *const Spec, why: *Why) !u64 {
        m.hash = .init(0);
        switch (t.op) {
            .join => for (t.src) |*x| {
                var done: u64 = 0;
                while (done < x.bytes) {
                    const b = m.piece[0..@intCast(@min(m.in.len, x.bytes - done))];
                    try m.read(x, b, done);
                    if (t.twin) |y| {
                        try m.read(y, m.in[0..b.len], done);
                        if (!std.mem.eql(u8, b, m.in[0..b.len])) {
                            why.set("{s}: the two ranks' copies differ: their caches are not of one checkpoint", .{t.name});
                            return error.RanksDiffer;
                        }
                    }
                    try m.emit(b);
                    done += b.len;
                }
            },
            .half => {
                const x = &t.src[0];
                var done: u64 = 0;
                while (done < x.bytes) {
                    const b = m.in[0..@intCast(@min(m.in.len, x.bytes - done))];
                    try m.read(x, b, done);
                    for (0..b.len / 4) |i| {
                        const v: f32 = @bitCast(std.mem.readInt(u32, b[4 * i ..][0..4], .little));
                        std.mem.writeInt(u16, m.piece[2 * i ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
                    }
                    try m.emit(m.piece[0 .. b.len / 2]);
                    done += b.len;
                }
            },
            .product => {
                var done: u64 = 0;
                while (done < t.src[0].bytes) {
                    const b = m.in[0..@intCast(@min(m.in.len, t.src[0].bytes - done))];
                    const p = m.piece[0..b.len];
                    try m.read(&t.src[0], p, done);
                    try m.read(&t.src[1], b, done);
                    for (0..b.len / 4) |i| {
                        const q: f32 = @bitCast(std.mem.readInt(u32, p[4 * i ..][0..4], .little));
                        const k: f32 = @bitCast(std.mem.readInt(u32, b[4 * i ..][0..4], .little));
                        std.mem.writeInt(u32, p[4 * i ..][0..4], @bitCast(q * k), .little);
                    }
                    try m.emit(p);
                    done += b.len;
                }
            },
            .strips, .strips_k, .strips_n => try m.strips(t),
        }
        return m.hash.final();
    }

    /// weights.zig strips of the joined halves, some blocks of 128 columns at a time: a cell is eight tiles, the stored
    /// rows [K / 16] of cells [N / 128] become blocks [N / 128] of rows [K / 16].
    fn strips(m: *Maker, t: *const Spec) !void {
        const cell = t.shape[3] * 4 * 8;
        const rows = t.shape[1];
        const cols = t.shape[0];
        const most = @min(m.piece.len / (rows * cell), m.in.len / cell);
        if (most == 0) return error.TensorTooLarge;
        // a half of the columns is whole blocks: each comes from one source
        const per = if (t.op == .strips_n) cols / 2 else cols;
        var j: usize = 0;
        while (j < cols) {
            const n = @min(most, per - j % per);
            const parts = if (t.op == .strips_n) t.src[j / per ..][0..1] else t.src;
            var row: usize = 0;
            for (parts) |*x| {
                const width = x.shape[1] / 8;
                const take = if (n == width) m.in.len / (n * cell) else 1; // rows a read
                var i: usize = 0;
                while (i < x.shape[0]) {
                    const k = @min(take, x.shape[0] - i);
                    const b = m.in[0 .. k * n * cell];
                    try m.read(x, b, (i * width + j % per) * cell);
                    for (0..k) |r| for (0..n) |c| {
                        @memcpy(m.piece[(c * rows + row + r) * cell ..][0..cell], b[(r * n + c) * cell ..][0..cell]);
                    };
                    i += k;
                    row += k;
                }
            }
            std.debug.assert(row == rows);
            try m.emit(m.piece[0 .. n * rows * cell]);
            j += n;
        }
    }
};

/// Whether every tensor of `f` is what its sources give today, made again from them (reads their part of both caches).
pub fn compare(gpa: std.mem.Allocator, io: Io, f: *const File, s: *const Sources, pace: *Pace, why: *Why) !void {
    try sameSources(f, s, why);
    var m: Maker = try .init(gpa, io, s, pace, null);
    defer m.deinit(gpa);
    for (s.specs, f.tensors) |*x, t| if (try m.run(x, why) != t.xxh64) {
        why.set("tensor {s} is not what the rank caches give", .{t.name});
        return error.CardFileOtherSource;
    };
}

/// Whether the file's header names these two caches: their keys and their fingerprints.
fn sameSources(f: *const File, s: *const Sources, why: *Why) !void {
    for (0..2) |r| {
        if (!std.mem.eql(u8, &f.header.keys[r], &s.keys[r])) {
            why.set("made from rank {d}'s cache {s}, not {s}", .{ r, &f.header.keys[r], &s.keys[r] });
            return error.CardFileOtherSource;
        }
        if (f.header.prints[r] != s.prints[r]) {
            why.set("made from another cache of rank {d} with the same key {s}: the weights differ", .{ r, &s.keys[r] });
            return error.CardFileOtherSource;
        }
    }
}

pub const Outcome = enum { written, kept, replaced };

pub const WriteOptions = struct {
    /// Read the new file back from the disk and check every tensor before it takes its name.
    read_back: bool = true,
};

/// Writes the card file at `path` from the sources: under a dot name beside it, synced, then renamed. A good file made from
/// these sources is kept as it is; a damaged card file or one of an older version is replaced; anything else under the
/// name is refused.
pub fn write(gpa: std.mem.Allocator, io: Io, path: []const u8, d: Dims, s: *const Sources, pace: *Pace, o: WriteOptions, why: *Why) !Outcome {
    var m: Maker = try .init(gpa, io, s, pace, null);
    defer m.deinit(gpa);
    if (try standing(gpa, io, path, d, s, &m, why) == .kept) return .kept;
    why.len = 0;
    return writeNew(gpa, io, path, d, s, &m, o, why);
}

/// write's second half: takes the partial name, which one run holds at a time, and looks at `path` again under it, since
/// another run may have finished there after the first look.
fn writeNew(gpa: std.mem.Allocator, io: Io, path: []const u8, d: Dims, s: *const Sources, m: *Maker, o: WriteOptions, why: *Why) !Outcome {
    const folder = std.fs.path.dirname(path) orelse ".";
    var dir = Io.Dir.cwd().openDir(io, folder, .{}) catch |err| {
        why.set("cannot open the folder {s}: {t}", .{ folder, err });
        return err;
    };
    defer dir.close(io);
    const base = std.fs.path.basename(path);
    const partial = try std.fmt.allocPrint(gpa, ".{s}.partial", .{base});
    defer gpa.free(partial);
    const file = dir.createFile(io, partial, .{ .read = true, .exclusive = true }) catch |err| {
        if (err == error.PathAlreadyExists) why.set("{s} is there: another run is writing, or one was killed; remove it if none is running", .{partial});
        return err;
    };
    var renamed = false;
    defer if (!renamed) dir.deleteFile(io, partial) catch {};
    defer file.close(io);
    const outcome = try standing(gpa, io, path, d, s, m, why);
    if (outcome == .kept) return .kept;
    if (outcome == .replaced) std.log.warn("{s}: {s}; replacing it", .{ path, why.text() });
    why.len = 0;

    // the places first: the index's length does not depend on the hashes
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const tensors = try arena.allocator().alloc(Tensor, s.specs.len);
    var end: u64 = 0;
    for (s.specs, tensors) |x, *t| {
        const at = std.mem.alignForward(u64, end, alignment);
        t.* = .{ .name = x.name, .dtype = x.dtype, .rank = x.dims, .shape = x.shape, .offset = at, .bytes = x.bytes(), .xxh64 = 0 };
        end = at + t.bytes;
    }
    var index: Io.Writer.Allocating = .init(gpa);
    defer index.deinit();
    try writeIndex(&index.writer, tensors);
    const index_bytes = index.written().len;
    const data_offset = std.mem.alignForward(u64, page + index_bytes, page);

    m.out = file;
    for (s.specs, tensors) |*x, *t| {
        m.at = data_offset + t.offset;
        t.xxh64 = try m.run(x, why);
        if (m.at != data_offset + t.offset + t.bytes) return error.UnexpectedTensor;
    }
    index.clearRetainingCapacity();
    try writeIndex(&index.writer, tensors);
    if (index.written().len != index_bytes) return error.UnexpectedTensor;
    const total = std.mem.alignForward(u64, data_offset + end, page);
    try file.setLength(io, total);
    try file.writePositionalAll(io, index.written(), page);
    var head: [page]u8 = undefined;
    (Header{ .tensors = @intCast(tensors.len), .file_bytes = total, .index_bytes = index_bytes, .data_offset = data_offset, .keys = s.keys, .prints = s.prints, .index_hash = XxHash64.hash(0, index.written()) }).write(&head);
    try file.writePositionalAll(io, &head, 0);
    try file.sync(io);
    drop(file, 0, total);

    {
        const whole = try std.fs.path.join(gpa, &.{ folder, partial });
        defer gpa.free(whole);
        var f = try File.open(gpa, io, whole, .{ .dims = d, .keys = .{ s.keys[0], s.keys[1] } }, why);
        defer f.close(io);
        if (o.read_back) try f.verify(io, m.in, m.pace, why);
    }
    try dir.rename(partial, dir, base, io);
    renamed = true;
    // the new name itself must survive a power cut
    if (builtin.os.tag == .linux) switch (std.posix.errno(std.os.linux.fsync(dir.handle))) {
        .SUCCESS => {},
        else => |e| {
            why.set("the file is in place, but its folder does not sync: {t}", .{e});
            return error.SyncFailed;
        },
    };
    return outcome;
}

/// What a run finds under the name: a good file of these sources (kept), one to replace (`why` says what is wrong with
/// it), or nothing (written). Any other file is an error.
fn standing(gpa: std.mem.Allocator, io: Io, path: []const u8, d: Dims, s: *const Sources, m: *Maker, why: *Why) !Outcome {
    return if (existing(gpa, io, path, d, s, m, why)) |kept| (if (kept) .kept else .written) else |err| switch (err) {
        error.CardFileTruncated, error.CardFileDamaged, error.CardFileOld => .replaced,
        else => err,
    };
}

/// Whether the name already holds a good file of these sources (every byte checked); false when the name is free.
fn existing(gpa: std.mem.Allocator, io: Io, path: []const u8, d: Dims, s: *const Sources, m: *Maker, why: *Why) !bool {
    var f = File.open(gpa, io, path, .{ .dims = d }, why) catch |err| switch (err) {
        error.FileNotFound => {
            why.len = 0;
            return false;
        },
        else => return err,
    };
    defer f.close(io);
    try sameSources(&f, s, why);
    try f.verify(io, m.in, m.pace, why);
    return true;
}

// ---- tests ----

/// Small dimensions with every kind of layer: 0 window only, 1 with Engram, 2 a kv source of ratio 2, 3 one of ratio 1.
const small: Dims = .{
    .layers = 4,
    .hidden = 256,
    .vocab = 512,
    .heads = 16,
    .head_dim = 32,
    .q_lora = 128,
    .o_lora = 128,
    .o_groups = 8,
    .experts = 6,
    .expert_width = 256,
    .index_heads = 4,
    .index_head_dim = 128,
    .hc = 4,
    .engram_in = 64,
    .ratios = blk: {
        var r: [config.max_layers]u8 = @splat(0);
        r[2] = 2;
        r[3] = 1;
        break :blk r;
    },
    .kv_sources = ids(&.{ 2, 3 }),
    .index_sources = ids(&.{ 2, 3 }),
    .engram_layers = ids(&.{1}),
};

/// Both ranks' caches in a temporary folder, every tensor random (fp32 values from exact fp16 ones), shared scales equal.
const Fake = struct {
    tmp: std.testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    root: []const u8 = "",
    paths: [2][]const u8 = undefined,
    values: std.StringHashMapUnmanaged([]const u8) = .empty,

    const Change = struct { rank: u1 = 0, leave_out: ?[]const u8 = null, flip: ?[]const u8 = null, flip_at: usize = 0, name: ?[]const u8 = null };

    fn init(f: *Fake) !void {
        f.* = .{ .tmp = std.testing.tmpDir(.{ .iterate = true }), .arena = .init(std.testing.allocator) };
        f.root = try std.fmt.allocPrint(f.arena.allocator(), ".zig-cache/tmp/{s}", .{&f.tmp.sub_path});
        for (0..2) |r| try f.put(.{ .rank = @intCast(r) });
    }

    fn deinit(f: *Fake) void {
        f.arena.deinit();
        f.tmp.cleanup();
    }

    /// Writes one rank's cache, with the change asked for; its path goes into `paths`.
    fn put(f: *Fake, c: Change) !void {
        const a = f.arena.allocator();
        const io = std.testing.io;
        const specs = try layout(a, small);
        var body: std.ArrayList(u8) = .empty;
        var index: Io.Writer.Allocating = .init(a);
        try index.writer.writeByte('[');
        var n: usize = 0;
        // the embedding first, as in a real cache: never copied, and the offsets do not start at 0
        try body.appendNTimes(a, 0xee, 512 * 256 * 2);
        try rank_cache.writeRow(&index.writer, "embed.weight|None", .bf16, &.{ 512, 256 }, 0, body.items.len);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        for (specs) |s| for (0..s.src.len + 1) |i| {
            const x = if (i < s.src.len) s.src[i] else if (s.twin) |t| t.* else continue;
            if (x.rank != c.rank or (try seen.getOrPut(a, x.key)).found_existing) continue;
            n += 1;
            if (c.leave_out) |k| if (std.mem.eql(u8, k, x.key)) continue;
            var shape = x.shape;
            if (x.dims == 3) shape[2] = if (std.mem.indexOf(u8, x.key, "layers.1.") != null) 80 else 96;
            var len: usize = x.dtype.size();
            for (shape[0..x.dims]) |d| len *= d;
            const at = body.items.len;
            var rng: std.Random.DefaultPrng = .init(std.hash.Wyhash.hash(if (s.twin != null) 7 else c.rank, if (s.twin != null) s.name else x.key));
            if (x.dtype == .f32) {
                for (0..len / 4) |_| try body.appendSlice(a, std.mem.asBytes(&@as(f32, @as(f16, @floatFromInt(rng.random().intRangeAtMost(i16, -2000, 2000))) / 512)));
            } else rng.random().bytes(try body.addManyAsSlice(a, len));
            if (c.flip) |k| if (std.mem.eql(u8, k, x.key)) {
                body.items[at + @min(c.flip_at, len - 1)] ^= 1;
            };
            try f.values.put(a, try std.fmt.allocPrint(a, "{d} {s}", .{ c.rank, x.key }), try a.dupe(u8, body.items[at..]));
            try index.writer.writeAll(", ");
            try rank_cache.writeRow(&index.writer, x.key, x.dtype, shape[0..x.dims], at, len);
        };
        try std.testing.expect(n > 0);
        try index.writer.writeByte(']');
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(index.written(), &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        const name = c.name orelse try std.fmt.allocPrint(a, "rank{d}of2-{s}.bin", .{ c.rank, hex[0..20] });
        var word: [8]u8 = undefined;
        std.mem.writeInt(u64, &word, body.items.len, .little);
        try body.appendSlice(a, index.written());
        try body.appendSlice(a, &word);
        try body.appendSlice(a, rank_cache.magic);
        try f.tmp.dir.writeFile(io, .{ .sub_path = name, .data = body.items });
        f.paths[c.rank] = try f.path(name);
    }

    /// A rank's fingerprint, made with no other rank's cache in the folder.
    fn print(f: *Fake, rank: u1, why: *Why) !u64 {
        const io = std.testing.io;
        const other = std.fs.path.basename(f.paths[1 - rank]);
        try f.tmp.dir.rename(other, f.tmp.dir, "away", io);
        defer f.tmp.dir.rename("away", f.tmp.dir, other, io) catch {};
        const cache = try Io.Dir.cwd().openFile(io, f.paths[rank], .{});
        defer cache.close(io);
        var ix = try rank_cache.open(std.testing.allocator, io, f.tmp.dir, std.fs.path.basename(f.paths[rank]));
        defer ix.deinit();
        return fingerprint(std.testing.allocator, io, cache, &ix, rank, small, why);
    }

    fn path(f: *Fake, name: []const u8) ![]const u8 {
        return std.fs.path.join(f.arena.allocator(), &.{ f.root, name });
    }

    fn write_(f: *Fake, why: *Why) !Outcome {
        const io = std.testing.io;
        var s: Sources = try .open(std.testing.allocator, io, f.paths, small, why);
        defer s.close(io);
        var pace: Pace = .init(io, 0);
        return write(std.testing.allocator, io, try f.path("card.bin"), small, &s, &pace, .{}, why);
    }

    fn open(f: *Fake, o: OpenOptions, why: *Why) !File {
        why.len = 0;
        return .open(std.testing.allocator, std.testing.io, try f.path("card.bin"), o, why);
    }

    /// Changes the written card file: bytes from `at`, or its length.
    fn damage(f: *Fake, at: u64, bytes: []const u8, length: ?u64) !void {
        const io = std.testing.io;
        var file = try f.tmp.dir.openFile(io, "card.bin", .{ .mode = .read_write });
        defer file.close(io);
        if (length) |n| return file.setLength(io, n);
        try file.writePositionalAll(io, bytes, at);
    }

    fn value(f: *Fake, rank: u1, key: []const u8) []const u8 {
        var buf: [256]u8 = undefined;
        return f.values.get(std.fmt.bufPrint(&buf, "{d} {s}", .{ rank, key }) catch unreachable).?;
    }
};

fn expectWhy(why: *const Why, part: []const u8) !void {
    if (std.mem.indexOf(u8, why.text(), part) == null) {
        std.debug.print("the reason \"{s}\" does not name \"{s}\"\n", .{ why.text(), part });
        return error.TestUnexpectedResult;
    }
}

test "the constants are the checkpoint's own dimensions" {
    var why: Why = .{};
    try std.testing.expectEqualDeep(Dims.flash, Dims.of(try config.parse(std.testing.allocator, config.test_config, &why)));
}

test "a card file from two rank caches: halves joined, strips, conversions, lookups" {
    const t = std.testing;
    const io = t.io;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    try t.expectEqual(Outcome.written, try f.write_(&why));
    var c = try f.open(.{ .dims = small, .keys = .{ try sourceKey(f.paths[0], 0), try sourceKey(f.paths[1], 1) } }, &why);
    defer c.close(io);
    for (c.tensors) |*x| {
        try c.check(x, &why);
        try t.expect(x.offset % alignment == 0 and @intFromPtr(c.bytesOf(x).ptr) % alignment == 0);
    }
    // each kind of trellis, a tile at a time against the stored halves
    for ([_]struct { layer: ?usize, p: Proj, prefix: []const u8, split: enum { none, k, n }, rank: u1 = 0, K: usize, N: usize, K2: usize }{
        .{ .layer = 0, .p = .wq_a, .prefix = "layers.0.attn.wq_a", .split = .none, .K = 256, .N = 128, .K2 = 12 },
        .{ .layer = 2, .p = .wo_a_5, .prefix = "layers.2.attn.wo_a.slice.5", .split = .none, .rank = 1, .K = 64, .N = 128, .K2 = 12 },
        .{ .layer = 1, .p = .wq_b, .prefix = "layers.1.attn.wq_b", .split = .n, .K = 128, .N = 512, .K2 = 10 },
        .{ .layer = 1, .p = .engram_wkv, .prefix = "layers.1.engram.wkv", .split = .k, .K = 64, .N = 1280, .K2 = 10 },
        .{ .layer = 3, .p = .shared_w2, .prefix = "layers.3.ffn.shared_experts.w2", .split = .k, .K = 256, .N = 256, .K2 = 12 },
        .{ .layer = null, .p = .head, .prefix = "head", .split = .n, .K = 256, .N = 512, .K2 = 12 },
    }) |x| {
        const l = c.linear(x.layer, x.p).?;
        try t.expectEqual([3]usize{ x.K, x.N, x.K2 }, [3]usize{ l.K, l.N, l.K2 });
        const tile = l.K2 * 16;
        const kt = x.K / 16;
        const nt = x.N / 16;
        for (0..kt) |k| for (0..nt) |n| {
            var kb: [256]u8 = undefined;
            const r: u1 = switch (x.split) {
                .none => x.rank,
                .k => @intCast(k / (kt / 2)),
                .n => @intCast(n / (nt / 2)),
            };
            const cols: ?[2]usize = if (x.split == .n) .{ r * x.N / 2, (@as(usize, r) + 1) * x.N / 2 } else null;
            const rows: ?[2]usize = if (x.split == .k) .{ r * x.K / 2, (@as(usize, r) + 1) * x.K / 2 } else null;
            const half = f.value(r, try plan.partKey(&kb, x.prefix, cols, rows, "tr"));
            const width = if (x.split == .n) nt / 2 else nt;
            const row = if (x.split == .k) k % (kt / 2) else k;
            const from = (row * width + n % width) * tile;
            const to = l.T + ((n / 8 * kt + k) * 8 + n % 8) * tile;
            try t.expectEqualSlices(u8, half[from..][0..tile], c.data()[to..][0..tile]);
        };
    }
    // scales: the split axis joined, the other one once; a slice's suh inside the joined tensor
    const wob = c.linear(0, .wo_b).?;
    try t.expectEqualSlices(u8, f.value(1, "layers.0.attn.wo_b|None|(512, 1024)|suh"), c.data()[wob.suh + 1024 ..][0..1024]);
    try t.expectEqualSlices(u8, f.value(0, "layers.0.attn.wo_b|None|(0, 512)|svh"), c.data()[wob.svh..][0..512]);
    const suh = c.tensor(3, .wo_a_suh).?;
    for (0..8) |g| {
        var kb: [64]u8 = undefined;
        const l = c.linear(3, .woA(g)).?;
        try t.expectEqual(suh.offset + g * 128, l.suh);
        try t.expectEqualSlices(u8, f.value(@intCast(g / 4), try std.fmt.bufPrint(&kb, "layers.3.attn.wo_a.slice.{d}|None|None|suh", .{g})), c.data()[l.suh..][0..128]);
    }
    const proj = c.bytesOf(c.tensor(2, .idx_proj_h).?);
    const wide = f.value(0, "layers.2.attn.indexer.weights_proj.weight|torch.float32");
    for (0..proj.len / 2) |i| try t.expectEqual(std.mem.bytesToValue(f32, wide[4 * i ..][0..4]), @as(f32, std.mem.bytesToValue(f16, proj[2 * i ..][0..2])));
    const qk = c.bytesOf(c.tensor(1, .engram_qk).?);
    const q = f.value(0, "layers.1.engram.q_weight|torch.float32");
    const k = f.value(0, "layers.1.engram.k_weight|torch.float32");
    for (0..qk.len / 4) |i| try t.expectEqual(std.mem.bytesToValue(f32, q[4 * i ..][0..4]) * std.mem.bytesToValue(f32, k[4 * i ..][0..4]), std.mem.bytesToValue(f32, qk[4 * i ..][0..4]));
    // what a layer does not have
    try t.expect(c.linear(0, .engram_wkv) == null and c.linear(3, .comp_wgate) == null and c.tensor(1, .idx_proj_h) == null and c.tensor(4, .attn_norm) == null);
    try t.expect(c.linear(2, .comp_wgate) != null and c.tensor(null, .norm) != null and c.tensor(null, .attn_norm) == null);
    for (c.tensors) |x| try t.expect(std.mem.indexOf(u8, x.name, "embed") == null);

    // each rank's fingerprint of its own cache, the other's gone
    for (0..2) |r| try t.expectEqual(c.header.prints[r], try f.print(@intCast(r), &why));
    try t.expect(c.header.prints[0] != c.header.prints[1]);
}

test "a fingerprint sees a change at a source's start, end and between, on either rank" {
    const t = std.testing;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    // fp32 [24, 1024]: 98,304 bytes, longer than all its places; the head's halves: 16 x 16 tiles of 192 bytes
    const Case = struct { rank: u1, key: []const u8, len: usize };
    for ([_]Case{
        .{ .rank = 0, .key = "layers.0.hc_attn_fn|torch.float32", .len = 98304 },
        .{ .rank = 1, .key = "head|(256, 512)|None|tr", .len = 49152 },
        .{ .rank = 1, .key = "head|(256, 512)|None|suh", .len = 512 },
    }) |x| {
        try t.expectEqual(x.len, f.value(x.rank, x.key).len);
        const good = try f.print(x.rank, &why);
        const other = try f.print(1 - x.rank, &why);
        for ([_]usize{ 0, (x.len - @min(x.len, print_bytes)) * 3 / 7 + 5, x.len - 1 }) |at| {
            try f.put(.{ .rank = x.rank, .flip = x.key, .flip_at = at });
            try t.expect(try f.print(x.rank, &why) != good);
            try t.expectEqual(other, try f.print(1 - x.rank, &why));
        }
        try f.put(.{ .rank = x.rank });
        try t.expectEqual(good, try f.print(x.rank, &why));
    }
}

test "two runs that both found the name free: the second looks again and leaves the first one's file" {
    const t = std.testing;
    const io = t.io;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    _ = try f.write_(&why);
    const inode = (try f.tmp.dir.statFile(io, "card.bin", .{})).inode;
    for ([_]bool{ false, true }) |other| {
        if (other) try f.put(.{ .rank = 1, .flip = "layers.0.attn.wo_a.slice.6|None|None|tr" });
        var s: Sources = try .open(t.allocator, io, f.paths, small, &why);
        defer s.close(io);
        var pace: Pace = .init(io, 0);
        var m: Maker = try .init(t.allocator, io, &s, &pace, null);
        defer m.deinit(t.allocator);
        const got = writeNew(t.allocator, io, try f.path("card.bin"), small, &s, &m, .{}, &why);
        if (other) try t.expectError(error.CardFileOtherSource, got) else try t.expectEqual(Outcome.kept, try got);
        try t.expectEqual(inode, (try f.tmp.dir.statFile(io, "card.bin", .{})).inode);
        try t.expectError(error.FileNotFound, f.tmp.dir.statFile(io, ".card.bin.partial", .{}));
    }
}

test "a good card file is kept, a damaged one replaced, any other refused; no partial file stays" {
    const t = std.testing;
    const io = t.io;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    try t.expectEqual(Outcome.written, try f.write_(&why));
    const first = try f.tmp.dir.statFile(io, "card.bin", .{});
    try t.expectEqual(Outcome.kept, try f.write_(&why));
    try t.expectEqual(first.inode, (try f.tmp.dir.statFile(io, "card.bin", .{})).inode);
    // one bit in the last tensor, which only a tensor's own checksum sees
    {
        var c = try f.open(.{ .dims = small }, &why);
        const at = c.header.data_offset + c.tensors[c.tensors.len - 1].offset;
        const b = c.map[@intCast(at)] ^ 4;
        c.close(io);
        try f.damage(at, &.{b}, null);
        c = try f.open(.{ .dims = small }, &why);
        defer c.close(io);
        try t.expectError(error.CardFileDamaged, c.check(&c.tensors[c.tensors.len - 1], &why));
        try expectWhy(&why, "head.svh");
    }
    try t.expectEqual(Outcome.replaced, try f.write_(&why));
    // an older version's file
    try f.damage(8, &.{version - 1}, null);
    try t.expectEqual(Outcome.replaced, try f.write_(&why));
    // the same layout, so the same key, with other weights
    try f.put(.{ .rank = 1, .flip = "layers.0.attn.wo_a.slice.6|None|None|tr" });
    try t.expectError(error.CardFileOtherSource, f.write_(&why));
    try expectWhy(&why, "the weights differ");
    try f.tmp.dir.writeFile(io, .{ .sub_path = "card.bin", .data = "somebody's notes" });
    try t.expectError(error.NotACardFile, f.write_(&why));
    // a run that was killed, or still runs
    try f.tmp.dir.deleteFile(io, "card.bin");
    try f.tmp.dir.writeFile(io, .{ .sub_path = ".card.bin.partial", .data = "" });
    try t.expectError(error.PathAlreadyExists, f.write_(&why));
    try expectWhy(&why, ".card.bin.partial");
    try f.tmp.dir.deleteFile(io, ".card.bin.partial");
    // a failure while writing
    try f.put(.{ .rank = 1, .flip = "head|(256, 512)|None|suh" });
    try t.expectError(error.RanksDiffer, f.write_(&why));
    try expectWhy(&why, "head.suh");
    var it = f.tmp.dir.iterate();
    while (try it.next(io)) |e| try t.expect(std.mem.startsWith(u8, e.name, "rank"));
}

test "what open refuses: truncated, damaged, another version, another source, another layout" {
    const t = std.testing;
    const io = t.io;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    _ = try f.write_(&why);
    const good = try f.tmp.dir.readFileAlloc(io, "card.bin", f.arena.allocator(), .limited(64 << 20));
    const key = try sourceKey(f.paths[0], 0);
    try t.expectError(error.CardFileOtherSource, f.open(.{ .dims = small, .keys = .{ null, key } }, &why));
    try expectWhy(&why, "rank 1's cache");
    try t.expectError(error.CardFileLayout, f.open(.{}, &why));
    for ([_]u64{ good.len - 1, good.len / 2, page, page - 1, 9 }) |n| {
        try f.damage(0, "", n);
        try t.expectError(error.CardFileTruncated, f.open(.{ .dims = small }, &why));
        try expectWhy(&why, "truncated");
        try f.tmp.dir.writeFile(io, .{ .sub_path = "card.bin", .data = good });
    }
    for ([_]struct { at: u64, bytes: []const u8, err: anyerror, says: []const u8 }{
        .{ .at = 0, .bytes = "X", .err = error.NotACardFile, .says = "not a card file" },
        .{ .at = 8, .bytes = &.{version + 1}, .err = error.CardFileVersion, .says = "version 3, this build reads version 2" },
        .{ .at = 8, .bytes = &.{version - 1}, .err = error.CardFileOld, .says = "version 1, older than this build's 2" },
        .{ .at = 70, .bytes = "x", .err = error.CardFileDamaged, .says = "header" },
        .{ .at = page + 40, .bytes = "~", .err = error.CardFileDamaged, .says = "index" },
    }) |x| {
        try f.damage(x.at, x.bytes, null);
        try t.expectError(x.err, f.open(.{ .dims = small }, &why));
        try expectWhy(&why, x.says);
        try f.tmp.dir.writeFile(io, .{ .sub_path = "card.bin", .data = good });
    }
    // an index without one tensor, its checksums right
    const h = try Header.read(good[0..page], &why);
    const json = good[page..][0..@intCast(h.index_bytes)];
    const at = std.mem.indexOf(u8, json, "{\"name\": \"layers.2.attn.wq_b.T\"").?;
    const end = std.mem.indexOfScalarPos(u8, json, at, '\n').? + 1;
    @memset(json[at..end], ' ');
    var changed = h;
    changed.index_hash = XxHash64.hash(0, json);
    changed.write(good[0..page]);
    try f.tmp.dir.writeFile(io, .{ .sub_path = "card.bin", .data = good });
    try t.expectError(error.CardFileLayout, f.open(.{ .dims = small }, &why));
    try expectWhy(&why, "layers.2.attn.wq_b.T is missing");
}

test "what a rank cache is refused for: a missing tensor, a key that is not its index's, a cut file" {
    const t = std.testing;
    const io = t.io;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    try f.put(.{ .leave_out = "layers.2.attn.kv_norm.weight|None" });
    try t.expectError(error.MissingTensor, f.write_(&why));
    try expectWhy(&why, "rank 0's cache has no layers.2.attn.kv_norm.weight");
    try f.put(.{ .name = "rank0of2-0123456789abcdef0123.bin" });
    why.len = 0;
    try t.expectError(error.WrongContentKey, f.write_(&why));
    try expectWhy(&why, "0123456789abcdef0123");
    try f.put(.{});
    const whole = f.paths[0];
    f.paths[0] = f.paths[1];
    try t.expectError(error.NotARankCacheName, f.write_(&why));
    f.paths[0] = whole;
    {
        var file = try Io.Dir.cwd().openFile(io, whole, .{ .mode = .read_write });
        defer file.close(io);
        try file.setLength(io, try file.length(io) - 100);
    }
    why.len = 0;
    try t.expectError(error.BadRankCache, f.write_(&why));
    try expectWhy(&why, "not a whole rank cache");
    try t.expectError(error.FileNotFound, f.tmp.dir.statFile(io, "card.bin", .{}));
}
