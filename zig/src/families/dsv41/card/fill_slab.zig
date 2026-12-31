//! The host memory the iGPUs, the card and the link's threads share for a prompt chunk whose layers 0 to 19 run on the
//! card (TF_DS_CARD_PREFILL): a mapping of its own beside the decode rounds' slab. Pure layout and rules: std and
//! slab.zig only, no GPU module. zig/kernels/dsv41_card_fill_slab.h has the same values for the kernels.
//!
//! WHO DOES WHAT. The card: the streams' mixes, Engram's projection and gate, attention, index. Both iGPUs: router, shared
//! expert, routed experts, on the x the card publishes; the card adds their two partials. At layer 20 the card runs the
//! attention mix only and hands back; layers 20 to 39 run on HIP as without the card.
//!
//! PARTS AND ROWS. A chunk is min_rows to max_rows rows in two or three parts (cuts: each at most part_rows, starting at
//! multiples of 128 of the chunk's rows). Every region but `back` is indexed by the CHUNK's row: part p has the
//! rows cut[p] .. cut[p + 1] - 1 of it, so no two parts share a byte, and a part's bytes are one run that starts on a page.
//! The parts go through a layer in order: 0, 1, 2 of layer l, then 0, 1, 2 of layer l + 1.
//!
//!   region   row                      rank 0: writer -> readers            rank 1: writer -> readers
//!   head     (slab.Head)              host at open -> all                  the same
//!   fault    (slab.FaultLine)         each writer its own line -> all      the same (no card)
//!   desc     (Chunk)                  host -> all                          the same, from rank 0's frame
//!   xf       bf16 [5120]              card -> iGPU take, link sender       link receiver -> iGPU take
//!   own1     fp32 [5120]              link receiver -> card                iGPU give -> link sender
//!   back     bf16 [4, 5120], fp32 [4] card -> iGPU back, link sender       link receiver -> iGPU back
//!   eg1      2 layers of bf16 [3072]  link receiver -> card                host -> link sender
//!   own0     fp32 [5120]              iGPU give -> card                    not mapped
//!   eg0      2 layers of bf16 [3072]  host -> card                         not mapped
//!   emb      bf16 [5120]              host -> card                         not mapped
//!
//! Rank 1 maps only the first bytes1 bytes: the regions it uses come first. An offset means the same on both ranks, so
//! the link puts a message where it was.
//!
//!   xf    layers 0 to 19: the MoE's input (prompt.ffnMixes' x). Layer 20: x of its attention mix, for that layer's key store
//!         (prompt.kvSourceUpdate reads every row of the chunk), never followed by own0 or own1.
//!   own0  rank 0's partial, as prompt.moe leaves it (routed experts, then the shared expert's half), own1 rank 1's. The card
//!         computes own0 + own1 in that order in fp32, as the gather's post does.
//!   back  the streams after layer 20's attention mix posted layer 19 into them, and the `pre` that mix read, both for the rows from
//!         `replay` on (back_first .. rows - 1, at most the window's 128; row 0 of the region is row back_first): what
//!         prompt.replayCut leaves in ch.h and ch.pre. One flag for all of it; none when the chunk has no such row.
//!   eg    Engram's INPUT rows, each rank's 3,072 hash columns (rank 0's first), layer j of engram_at at j * eg_step. The card
//!         projects them. The projections' sum would be 25,600 bf16 a row: 105 MB a layer over PCIe instead of 25.
//!
//! FLAGS. A u32 a [kind][part][index], a page a [kind][part], 64 bytes apart. index: the layer for xf, own0 and own1; the
//! Engram layer j for eg0 and eg1; 0 for emb and back (back: part 0 alone). It holds the epoch of the last chunk that raised
//! it. Chunks count 1, 2, 3 .. in an epoch of their own (Fill's, not the decode rounds'), and slab.reached and publish()'s
//! rewrite every 2^30 hold as there. Every flag has ONE writer, the writer of its region.
//!
//! ORDER of a writer and a reader: slab.zig's ORDER, word for word (data, system fence, flag; flag, fence, data; no atomic
//! read-modify-write across PCIe). A launch of many blocks raises its flag from the last block that is done.
//!
//! WHAT MAY BE READ WHEN
//!   iGPU take (p, l)      xf[p] once xf(p, l) is up. It copies x to device memory: later kernels never read xf.
//!   iGPU give (p, l)      writes own0[p] (rank 1: own1[p]), then raises own0(p, l) (own1(p, l)). It waits for nothing.
//!   iGPU back             once back is up. Rows of the chunk before back_first are not in it.
//!   card, (p, l), l >= 1  own0[p] and own1[p] once BOTH own0(p, l - 1) and own1(p, l - 1) are up.
//!   card, (p, 0)          emb[p] once emb(p) is up. An Engram layer j: eg0 and eg1 [j][p] once both (p, j) are up; from
//!                         then to the chunk's end they do not change, so the projection may run ahead of its layer.
//!   link sender           a message's bytes once its flag is up; done with them when the last is in the socket.
//!   link receiver         writes a message's bytes when it comes, then raises the same flag. It never waits for a flag: the
//!                         chain below says that nobody reads the place any more.
//!   host                  desc, emb and eg before or during the chunk, each once. Nothing else before the chunk's end.
//!
//! REUSE FROM LAYER TO LAYER. xf, own0 and own1 have one place a part for all layers. No further flag is needed:
//!   xf[p], rank 0    the card writes layer l + 1 after it read own0 and own1 of (p, l). The iGPU raised own0(p, l) after its
//!                    take of (p, l) (one stream). own1(p, l) can be here only after rank 1 had ALL of xf (p, l), so the
//!                    link's senders were done with it, on both cables.
//!   xf[p], rank 1    (p, l + 1) comes after the card read own1(p, l), which rank 1's give sent after its take of (p, l).
//!   own0[p]          the iGPU writes (p, l + 1) after it took xf(p, l + 1), which the card raises after it READ own0[p] of l.
//!   own1[p], rank 0  the receiver writes (p, l + 1) after rank 1 took xf(p, l + 1): the same.
//!   own1[p], rank 1  give writes (p, l + 1) after xf(p, l + 1) came, so own1(p, l) had arrived whole at rank 0.
//! Hence three rules for the kernels and their launch order:
//!   1. The card may raise xf(p, l) only when no launch that reads own0[p] or own1[p] of l - 1 is still to run. With more
//!      than one card stream the reader's stream has to be ordered before the raise.
//!   2. take's launch comes before give's of the same (p, l) on one iGPU stream, and give reads no xf.
//!   3. Nobody reads xf, own0 or own1 of an earlier layer: they hold only the newest.
//! emb, eg0, eg1 and back are written once a chunk.
//!
//! FROM CHUNK TO CHUNK. publish() only when nothing of the chunk before touches the slab: Card.finish and Link.finish have
//! returned and the engine's stream has passed the chunk's last take, give or back (an event after it is enough: layers 20
//! to 39 may still run, they read device memory). The host fills emb and eg of the next chunk after that, not before.
//! A chunk and a decode round never overlap, so the decode slab's staging buffers (slab.state_off) are free for the state's
//! moves between chunks (encoder*, below).
//!
//! THE LINK'S ORDER: toRank1, toRank0. A message holds back those behind it on its cable. Rank 1's Engram rows of layer 1
//! therefore go before everything, those of layer 14 before the partials of layer 8: there the card scores the index
//! and the link is idle, and it is 6 layers early.
//!
//! WAITS AND FAULTS: slab.zig's FAULTS. Head, fault lines and the epoch's place are the decode slab's, at the same
//! offsets, so its kernels' wait and fault functions take this mapping's address unchanged. Every wait (take, back, the
//! card's polls, the link's, the host's) ends after head.wait_ns or at any set fault line; the fault's `at` is one of At
//! here (16 and on, so that it says which slab), `group` is the part, `layer` the model's layer. A wait's time counts from its
//! kernel's start: with the chunk before still on layers 20 to 39 the card's first polls also wait for those.
//! A fault in one slab must end the waits in the other: the host carries it over (carry). A fault is final.
const std = @import("std");
const slab = @import("slab.zig");

pub const magic: u32 = 0x46534344;
pub const version: u32 = 1;
pub const page = slab.page;

/// A chunk's rows: model.chunk_rows at most (TF_DS_PREFILL_CHUNK_ROWS=4096 is refused); fewer than min_rows stay on HIP.
pub const max_rows = 2048;
pub const min_rows = 1024;
/// From this many rows on three parts, below it two.
pub const three_parts = 1536;
pub const max_parts = 3;
/// A part's rows at most, and its start's step.
pub const part_rows = 1024;
pub const part_step = 128;
/// The layers the card runs whole; layer `layers` is the one that hands back.
pub const layers = 20;
pub const hidden = slab.hidden;
pub const hc = 4;
/// Rows from `replay` on in a chunk at most: the window.
pub const back_rows = 128;
pub const engram_layers = slab.engram_layers;
pub const engram_at = slab.engram_at;
/// One rank's hash columns of a row.
pub const eg_k = slab.engram_k / 2;

pub const x_row = slab.x_row;
pub const own_row = slab.part_row;
pub const eg_row = eg_k * 2;
pub const h_row = hc * hidden * 2;
pub const pre_row = hc * 4;

pub const head_off = slab.head_off;
pub const fault_off = slab.fault_off;
pub const desc_off = slab.desc_off;
pub const flags_off = desc_off + page;
pub const flag_part = slab.flag_group;
pub const flag_step = slab.flag_step;

fn up(n: usize) usize {
    return std.mem.alignForward(usize, n, 0x10000);
}

// on both ranks
pub const xf_off = 0x20000;
pub const own1_off = xf_off + up(max_rows * x_row);
pub const back_h_off = own1_off + up(max_rows * own_row);
pub const back_pre_off = back_h_off + up(back_rows * h_row);
pub const eg1_off = back_pre_off + up(back_rows * pre_row);
pub const eg_step = up(max_rows * eg_row);
/// Rank 1's mapping ends here.
pub const bytes1 = eg1_off + engram_layers * eg_step;
// on rank 0
pub const own0_off = bytes1;
pub const eg0_off = own0_off + up(max_rows * own_row);
pub const emb_off = eg0_off + engram_layers * eg_step;
pub const bytes = emb_off + up(max_rows * x_row);

pub fn bytesOf(rank: u32) usize {
    return if (rank == 0) bytes else bytes1;
}

/// The regions with a flag, in the slab's order of flags.
pub const Region = enum(u8) {
    xf,
    own0,
    own1,
    emb,
    eg0,
    eg1,
    back,

    pub fn flagsOff(r: Region) usize {
        return flags_off + @as(usize, @backingInt(r)) * max_parts * flag_part;
    }

    /// Flags a part (back: of part 0, the other parts have none).
    pub fn count(r: Region) usize {
        return switch (r) {
            .xf => layers + 1,
            .own0, .own1 => layers,
            .emb, .back => 1,
            .eg0, .eg1 => engram_layers,
        };
    }

    fn row(r: Region) usize {
        return switch (r) {
            .xf, .emb => x_row,
            .own0, .own1 => own_row,
            .eg0, .eg1 => eg_row,
            .back => h_row,
        };
    }

    fn off(r: Region, index: usize) usize {
        return switch (r) {
            .xf => xf_off,
            .own0 => own0_off,
            .own1 => own1_off,
            .emb => emb_off,
            .eg0 => eg0_off + index * eg_step,
            .eg1 => eg1_off + index * eg_step,
            .back => back_h_off,
        };
    }

    /// A fault's `at` for a wait on this region's flag.
    pub fn at(r: Region) slab.At {
        return @fromBackingInt(@intCast(at_first + @backingInt(r)));
    }
};
pub const at_first = 16;

/// A fault's `at` by name, whichever slab it is from.
pub fn atName(at: slab.At) []const u8 {
    if (std.enums.tagName(slab.At, at)) |n| return n;
    const v = @backingInt(at);
    if (v < at_first or v - at_first >= std.enums.values(Region).len) return "?";
    return @tagName(@as(Region, @fromBackingInt(@intCast(v - at_first))));
}

/// index: the layer (xf, own0, own1), the Engram layer's j (eg0, eg1), else 0.
pub fn flagAt(r: Region, part: usize, index: usize) usize {
    std.debug.assert(part < max_parts and index < r.count() and (r != .back or part == 0));
    return r.flagsOff() + part * flag_part + index * flag_step;
}

/// A chunk for all who run it. Both ranks make it from the same frame (describe), so the two are equal byte for byte.
pub const Chunk = extern struct {
    epoch: u32 = 0,
    rows: u32,
    parts: u32,
    /// The stream's slot (rings, raw stores).
    slot: u32,
    /// Its extent in the pools (positions, even), and the chunk's first position in the stream (even).
    base: u64,
    start: u64,
    /// The first position the decoder's layers run on (the prompt's length - the window); may lie past the chunk.
    replay: u64,
    /// The first row at or past `replay`, and how many there are (0: an encoder-only chunk, back_first = rows).
    back_first: u32,
    back_count: u32,
    /// Part p's rows: cut[p] .. cut[p + 1] - 1; past the last part: rows.
    cut: [max_parts + 1]u32,
    /// Engram layers whose rows come: 2, or 0 (a test without them).
    engram: u32 = engram_layers,
    pad0: u32 = 0,

    pub const Range = struct { first: usize, n: usize };

    pub fn part(c: *const Chunk, p: usize) Range {
        std.debug.assert(p < c.parts);
        return .{ .first = c.cut[p], .n = c.cut[p + 1] - c.cut[p] };
    }
};

/// Whether a chunk can run on the card: the same answer on both ranks from the same frame. plain: no image row in the
/// prompt, and not a cut-in.
pub fn fits(start: usize, n: usize, replay: usize, plain: bool) bool {
    return plain and n >= min_rows and n <= max_rows and start % 2 == 0 and (start + n) -| @max(start, replay) <= back_rows;
}

/// Optional env override TF_DS_CARD_FILL_PARTS=2|3 (both ranks must match; 0/unset uses three_parts=1536).
fn envParts(n: usize) u32 {
    if (!@inComptime()) {
        if (std.c.getenv("TF_DS_CARD_FILL_PARTS")) |v| {
            const s = std.mem.span(v);
            if (std.mem.eql(u8, s, "2") and n <= 2 * part_rows) return 2;
            if (std.mem.eql(u8, s, "3")) return 3;
        }
    }
    return if (n >= three_parts) 3 else 2;
}

/// The chunk's descriptor, without its epoch (publish's caller sets it).
pub fn describe(slot: usize, base: usize, start: usize, n: usize, replay: usize) error{BadChunk}!Chunk {
    if (!fits(start, n, replay, true) or base % 2 != 0 or slot > std.math.maxInt(u32)) return error.BadChunk;
    const first = @min(@max(start, replay) - start, n);
    var c: Chunk = .{
        .rows = @intCast(n),
        .parts = envParts(n),
        .slot = @intCast(slot),
        .base = base,
        .start = start,
        .replay = replay,
        .back_first = @intCast(first),
        .back_count = @intCast(n - first),
        .cut = @splat(@intCast(n)),
    };
    // whole steps shared out, the first parts the larger ones; the last part has the odd rows
    const steps = std.math.divCeil(usize, n, part_step) catch unreachable;
    var at: usize = 0;
    for (0..c.parts) |p| {
        c.cut[p] = @intCast(at * part_step);
        at += std.math.divCeil(usize, steps - at, c.parts - p) catch unreachable;
    }
    return c;
}

/// Part p's bytes of a region (index as in flagAt); back: the streams' rows, whose `pre` is backPre.
pub fn spanOf(c: *const Chunk, r: Region, p: usize, index: usize) slab.Span {
    std.debug.assert(index < r.count());
    if (r == .back) return .{ .off = back_h_off, .len = c.back_count * h_row };
    const x = c.part(p);
    return .{ .off = r.off(index) + x.first * r.row(), .len = x.n * r.row() };
}

pub fn backPre(c: *const Chunk) slab.Span {
    return .{ .off = back_pre_off, .len = c.back_count * pre_row };
}

// ---- the link's messages: slab.Message and slab.Wire, with these kinds ----

/// In a slab.Site: group is the part, layer the model's layer.
pub const Kind = enum(u8) {
    xf = 17,
    own1 = 18,
    back = 19,
    engram = 20,

    fn site(k: Kind, part: usize, layer: usize) slab.Site {
        return .{ .kind = @fromBackingInt(@intCast(@backingInt(k))), .group = @intCast(part), .layer = @intCast(layer) };
    }
};

fn message(k: Kind, c: *const Chunk, r: Region, p: usize, layer: usize, index: usize) slab.Message {
    return .{ .site = k.site(p, layer), .flag = flagAt(r, p, index), .parts = .{ spanOf(c, r, p, index), undefined, undefined }, .n = 1 };
}

/// Rank 0's i-th message of a chunk: xf of (part 0, layer 0), (1, 0), .. to layer 20's last part, then back if the
/// chunk has such rows; null: no more.
pub fn toRank1(c: *const Chunk, i: usize) ?slab.Message {
    const n = (layers + 1) * c.parts;
    if (i < n) return message(.xf, c, .xf, i % c.parts, i / c.parts, i / c.parts);
    if (i > n or c.back_count == 0) return null;
    var m = message(.back, c, .back, 0, layers, 0);
    m.parts[1] = backPre(c);
    m.n = 2;
    return m;
}

/// Before the partials of which layer rank 1's rows of Engram layer j go.
pub const engram_before = [engram_layers]usize{ 0, 8 };

/// Rank 1's i-th message of a chunk: own1 by layer and part, each Engram layer's rows, by part, ahead of layer
/// engram_before[j]; null: no more.
pub fn toRank0(c: *const Chunk, i: usize) ?slab.Message {
    var k = i;
    if (c.engram != 0) for (engram_at, engram_before, 0..) |l, before, j| {
        const at = before * c.parts;
        if (k < at) break;
        if (k < at + c.parts) return message(.engram, c, .eg1, k - at, l, j);
        k -= c.parts;
    };
    if (k >= layers * c.parts) return null;
    return message(.own1, c, .own1, k % c.parts, k / c.parts, k / c.parts);
}

// ---- the encoder's half of a stream's state, through the decode slab's staging buffers ----

/// The pool layers and rings the card writes: rings 0 to 19, raw stores and pools of layers 2, 8 and 14. Pool 20 and the
/// rings from 20 on are HIP's during a prompt and must never be overwritten from the card.
pub const encoder_pools = 3;
comptime {
    for (slab.pool_layers, 0..) |l, i| if ((i < encoder_pools) != (l < layers)) @compileError("the encoder's pools come first");
}
/// slab.image_bytes' order without rings 20 to 39: 20 rings, then raw kv and raw score of layers 2, 8 and 14.
pub const encoder_image_bytes = layers * slab.ring_bytes + encoder_pools * 2 * slab.raw_bytes;
pub const encoder_spans = encoder_pools * slab.plane_row.len;

/// slab.poolSpans without pool 20: the first encoder_spans entries of `out` (offsets are the same); returns their bytes.
pub fn encoderPoolSpans(base: usize, from: usize, to: usize, out: *[slab.pool_spans]slab.PoolSpan) error{BadPiece}!usize {
    _ = try slab.poolSpans(base, from, to, out);
    return out[encoder_spans].off;
}

// ---- the host's side ----

pub const Fill = struct {
    /// The mapping through slab.Slab's functions that know only the head, the fault lines and the descriptor's epoch, which
    /// lie at the same offsets: at, span, raise, isUp, fail, failed, fault. Never its init, publish, desc, setFlags or unmap.
    s: slab.Slab,

    /// Zeroed anonymous pages, populated: all regions on rank 0, the common ones on rank 1. Registering them (HIP, on rank 0
    /// CUDA too) is their owner's work, before any kernel.
    pub fn map(rank: u32) !Fill {
        return .{ .s = .{ .mem = try std.posix.mmap(null, bytesOf(rank), .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .POPULATE = true }, -1, 0) } };
    }

    /// After both drivers unregistered it.
    pub fn unmap(f: *Fill) void {
        std.posix.munmap(f.s.mem);
        f.* = undefined;
    }

    /// Flags, faults and descriptor back to "before chunk 1". Nothing may be running.
    pub fn init(f: Fill, rank: u32, wait_ns: u64) void {
        std.debug.assert(f.s.mem.len == bytesOf(rank));
        @memset(f.s.mem[0..xf_off], 0);
        f.s.at(slab.Head, head_off).* = .{ .magic = magic, .version = version, .bytes = f.s.mem.len, .wait_ns = wait_ns, .rank = rank };
    }

    pub fn chunk(f: Fill) *const Chunk {
        return f.s.at(Chunk, desc_off);
    }

    /// Host thread, on each rank: the chunk's descriptor, c.epoch the last chunk's + 1. When: FROM CHUNK TO CHUNK above. The
    /// link's threads wait for its epoch as for a flag; GPU work launched after this call sees all of it.
    pub fn publish(f: Fill, c: Chunk) void {
        if (c.epoch % (1 << 30) == 0) f.setFlags(c.epoch -% 1);
        const to = f.s.at(Chunk, desc_off);
        var x = c;
        x.epoch = to.epoch; // (the new epoch only with the release store)
        to.* = x;
        f.s.raise(desc_off, c.epoch);
    }

    /// Every flag at `epoch`, by the host, while nothing runs (publish; a test that starts near the wrap).
    pub fn setFlags(f: Fill, epoch: u32) void {
        for (std.enums.values(Region)) |r| for (0..if (r == .back) 1 else max_parts) |p| for (0..r.count()) |i| f.s.raise(flagAt(r, p, i), epoch);
    }

    /// Part p's bytes of a region, for the host (emb, eg0; rank 1: eg1).
    pub fn bytesAt(f: Fill, c: *const Chunk, r: Region, p: usize, index: usize) []u8 {
        return f.s.span(spanOf(c, r, p, index));
    }
};

/// Any fault of one slab into the host's line of the other, so that every wait there ends too: true when `from` has one.
/// The cause stays in `from`; a line of `to` that already has a fault stays as it is. Both ways, by the host's polls while
/// a chunk runs and before a round or a chunk is published.
pub fn carry(from: slab.Slab, to: slab.Slab) bool {
    for (std.enums.values(slab.By)) |b| if (from.fault(b)) |f| {
        to.fail(.host, .{ .why = .stopped, .at = f.at, .group = f.group, .layer = f.layer });
        return true;
    };
    return false;
}
