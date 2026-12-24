//! The TP ranks' collectives as the family calls them (tools/dsv41-hip/ADAPTER.md section 5; the interface agreed with
//! w-link on 2026-10-19). Every model reduction is an all-gather of fp32 partials that each rank then adds in rank order
//! (DESIGN.md section 3), so a collective here only moves bytes: a stream-ordered all-gather in rank order, the
//! four-node split's point-to-point exchange (CUDA's NCCL only), and abort. NCCL implements it on CUDA (comm.zig
//! Comm.coll); w-link's host-staged TCP transport on HIP, handed to model.open as Options.open_coll.
//!
//! The contract an implementation keeps:
//! - Every rank issues the same sequence of calls: the same site and byte count in the same order. A transport that
//!   carries a header (TCP) checks the site, its layer, the bytes and its own generation against the peer's and fails
//!   the call with Mismatch on any difference; NCCL carries none and does not check.
//! - The first failure poisons the Coll: that call and every later one return the same error.
//! - abort is idempotent and may be called from any thread; calls blocked in the transport return (Aborted, or the
//!   error that poisoned it first).
//! - close releases everything in a bounded time; a call still in flight is aborted first.
//! - Deadlines (progress-based) and generations are the implementation's own; they are not parameters.
const std = @import("std");
const gpu = @import("gpu");
const Fan = @import("fan.zig").Fan;

/// The element types the family moves (the names NCCL's DataType gives them); a collective only counts their bytes.
pub const DType = enum {
    i8,
    u8,
    i32,
    u32,
    i64,
    u64,
    f16,
    f32,
    f64,
    bf16,

    pub fn size(t: DType) usize {
        return switch (t) {
            .i8, .u8 => 1,
            .f16, .bf16 => 2,
            .i32, .u32, .f32 => 4,
            .i64, .u64, .f64 => 8,
        };
    }
};

/// A collective's failure, the same on every later call (the Coll is poisoned).
pub const Error = error{
    /// the transport failed (a socket or device copy error, NCCL's error code)
    CollectiveFailed,
    /// the peer closed or reset its connection
    PeerLost,
    /// no progress within the implementation's deadline
    Timeout,
    /// the peer issued a different call (site, layer, bytes or generation)
    Mismatch,
    /// abort was called
    Aborted,
};

/// Why a collective stopped: what a rank tells its peer and its client.
pub const Reason = enum { cancelled, peer_lost, timeout, device_fault, shutdown };

/// Where in the forward a collective is issued: every all-gather the family makes, by pass. The decode rounds' and the
/// drafter's are the gathers among round.Point / draft.Point; `layer` is the layer (the drafter's block, the Markov
/// step; the head's is the layer count).
pub const Phase = enum(u16) {
    round_engram = 1, // round.zig stretch: Point.engram_gather
    round_attn, // Point.attn_gather
    round_moe, // Point.moe_gather
    round_head, // Point.head_gather
    prompt_engram, // prompt.zig engramApply (a prompt chunk)
    prompt_attn, // prompt.gather after attention
    prompt_moe, // prompt.gather after the MoE
    prompt_head, // prompt.head
    draft_attn, // draft.zig body: draft.Point.attn_gather
    draft_moe, // draft.Point.moe_gather
    draft_markov, // the Markov steps' bests (layer: the step)
    ring_setup, // CUDA: the RDMA rings' queue-pair infos and their start barrier
    two_parts, // CUDA world 4: prompt2d's parts
    two_pair, // CUDA world 4: prompt2d's pair exchanges
    prompt_index, // opt-in query-row partition: selected int64 indices, always DMA-BUF
    round_head_cand, // TF_DS_HEAD_ARGMAX sampled rows: each rank's half's top candidates, a fixed stride a row
    round_head_amax, // TF_DS_HEAD_ARGMAX: the ranks' half-argmax (value, id) pairs, 8 B a row
    round_index, // TF_DS_ROUND_INDEX_ROWS: an index layer's selected ids of each rank's half of the rows, int64 [half, k]
    round_engram_rows, // TF_DS_ROUND_ENGRAM_ROWS: the ranks' Engram input rows, bf16 [R, engram_wkv.k]
    round_engram_sums, // TF_DS_ROUND_ENGRAM_ROWS: each rank's column half of the projections' sum, bf16 [R, engram_wkv.n / 2]
    round_index_keys, // TF_DS_INDEX_SPLIT_KEYS: each rank's best keys of its part of every row's keys, int64 [R, k]
    test_only = 0xffff,
};

/// Whether a phase is one of the prompt (prefill) pass's: a host thread waiting for those may park instead of spinning
/// (host_wait.zig), while a decode round's waits (round_*, draft_*) keep their spins on the round's critical path.
pub fn promptPhase(p: Phase) bool {
    return switch (p) {
        .prompt_engram, .prompt_attn, .prompt_moe, .prompt_head, .prompt_index => true,
        else => false,
    };
}

/// promptPhase for a transport's site word (phase << 16 | layer, as tcp_wire's headers carry it).
pub fn promptSite(site: u32) bool {
    const p = std.enums.fromInt(Phase, @as(u16, @truncate(site >> 16))) orelse return false;
    return promptPhase(p);
}

pub const Site = struct {
    phase: Phase,
    layer: u16,

    pub fn at(phase: Phase, layer: usize) Site {
        return .{ .phase = phase, .layer = @intCast(layer) };
    }
};

pub const Coll = struct {
    ptr: *anyopaque,
    vtable: *const VTable,
    rank: u32,
    world: u32,
    /// Its all-gather may be captured into a graph (NCCL, or a device-proxy transport); a host-staged transport is not,
    /// so the rounds run eagerly with it (TF_DS_GRAPHS=1 is refused at open).
    capturable: bool,
    /// TF_DS_COLL_TIME's per-kind wall time (Timer; null, the default: the calls go straight to the transport).
    timer: ?*Timer = null,

    pub const VTable = struct {
        /// recv[r * bytes .. (r + 1) * bytes] = rank r's send, for every rank in rank order. Stream-ordered: reads `send`
        /// after the work already queued on `stream`; work queued after it sees `recv`. A host-staged transport may block
        /// the calling thread until `recv` is written.
        all_gather: *const fn (ptr: *anyopaque, stream: gpu.Stream, site: Site, send: u64, recv: u64, bytes: usize) Error!void,
        /// `send_bytes` to rank `peer` and `recv_bytes` from it, stream-ordered (the four-node split; null: none).
        exchange: ?*const fn (ptr: *anyopaque, stream: gpu.Stream, site: Site, send: u64, send_bytes: usize, recv: u64, recv_bytes: usize, peer: u32) Error!void = null,
        /// Fails every call in flight and after with Aborted (unless already poisoned); idempotent, any thread.
        abort: *const fn (ptr: *anyopaque, reason: Reason) void,
        /// Releases the transport in a bounded time, aborting a call in flight.
        close: *const fn (ptr: *anyopaque) void,
        /// The all-gather in two halves (Coll.gatherBegin / gatherEnd; null: the gather runs whole at its end).
        gather_begin: ?*const fn (ptr: *anyopaque, stream: gpu.Stream, site: Site, send: u64, recv: u64, bytes: usize) Error!void = null,
        gather_end: ?*const fn (ptr: *anyopaque, stream: gpu.Stream) Error!void = null,
        /// Optional opaque-ticket transport. null return falls back to the single-pending interface.
        gather_submit: ?*const fn (ptr: *anyopaque, stream: gpu.Stream, site: Site, send: u64, recv: u64, bytes: usize) Error!?u64 = null,
        gather_finish: ?*const fn (ptr: *anyopaque, stream: gpu.Stream, ticket: u64) Error!void = null,
        can_queue: ?*const fn (ptr: *anyopaque, previous: Pending, phase: Phase, stream: gpu.Stream, send: u64, recv: u64, bytes: usize) bool = null,
        set_producer_poll: ?*const fn (ptr: *anyopaque, rows: usize, microseconds: ?usize) Error!void = null,
        producer_tiles: ?*const fn (ptr: *anyopaque) usize = null,
        gather_prepare: ?*const fn (ptr: *anyopaque, stream: gpu.Stream, site: Site, send: u64, recv: u64, bytes: usize, ends: []const usize) Error!?u64 = null,
        gather_publish: ?*const fn (ptr: *anyopaque, ticket: u64, tile: usize) Error!void = null,
        /// Optional COLL_FOLD endpoints (device-proxy transports only): finish a begun slot gather by reading peer
        /// directly from the RX slot into the consumer's op, returning true if folded (consuming the begun gather) or
        /// false to let the caller run gatherEnd + the separate kernel.
        gather_end_add2_bf16: ?*const fn (ptr: *anyopaque, stream: gpu.Stream, own: u64, out: u64, count: usize) Error!bool = null,
        gather_end_hc_post: ?*const fn (ptr: *anyopaque, stream: gpu.Stream, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, rows: usize, d: usize) Error!bool = null,
        gather_end_hc_mix_part: ?*const fn (ptr: *anyopaque, stream: gpu.Stream, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, fn_w: u64, part: u64, rows: usize, d: usize) Error!bool = null,
        /// The next sublayer's input row alone (tri_hc.late_rows): the post, the collapse and the norm, no mixes.
        gather_end_hc_row: ?*const fn (ptr: *anyopaque, stream: gpu.Stream, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, pre_in: u64, norm: u64, out: u64, eps: f32, rows: usize, d: usize) Error!bool = null,
        gather_end_head_rows: ?*const fn (ptr: *anyopaque, stream: gpu.Stream, own: u64, out: u64, rows: usize, row_bytes: usize) Error!bool = null,
        /// Optional COLL_DTYPE=bf16 endpoint (device-proxy transports only): stages `count` fp32 elements rounded to
        /// bf16 into a slot (halving wire bytes) and rounds own in place to f32(bf16); finished by gatherEnd or
        /// gatherEndHcPost. Returns false (leaving no gather pending) if unsupported or past slot_bytes.
        gather_begin_bf16: ?*const fn (ptr: *anyopaque, stream: gpu.Stream, site: Site, send: u64, recv: u64, count: usize) Error!bool = null,
        /// The transport's failure, if it has failed (null: it reports failures only from its calls). A transport whose
        /// gathers run without a host call (a device proxy, a captured graph) is checked after the stream synchronizes.
        check: ?*const fn (ptr: *anyopaque) Error!void = null,
        /// How many gathers this rank's transport has moved so far (diagnostics; null: it does not count).
        counts: ?*const fn (ptr: *anyopaque) Counts = null,
        direct_buffers: ?*const fn (ptr: *anyopaque) bool = null,
        register_device: ?*const fn (ptr: *anyopaque, address: u64, bytes: usize) anyerror!void = null,
        release_devices: ?*const fn (ptr: *anyopaque) void = null,
    };

    /// A transport's running totals, equal on both ranks whenever their streams stand at the same point: device-proxy
    /// gathers staged (tcp_proxy's slab sequence) and the exchanges of each of its wires (both proxy cables, tcp_host's).
    pub const Counts = struct { staged: u64 = 0, cable1: u64 = 0, cable2: u64 = 0, host: u64 = 0 };

    pub fn counts(c: Coll) Counts {
        return if (c.vtable.counts) |f| f(c.ptr) else .{};
    }

    /// After the stream synchronized: fails with the transport's error when a gather the host did not call (a captured
    /// one, a device wait that gave up at its deadline) failed, so no result of that work is used.
    pub fn check(c: Coll) Error!void {
        if (c.vtable.check) |f| return f(c.ptr);
    }

    /// `count` elements of `dtype` from every rank into `recv`, rank after rank, at `site`.
    pub fn allGather(c: Coll, site: Site, send: u64, recv: u64, count: usize, dtype: DType, stream: gpu.Stream) Error!void {
        const t = c.timer orelse return c.vtable.all_gather(c.ptr, stream, site, send, recv, count * dtype.size());
        const t0 = try t.start(stream);
        try c.vtable.all_gather(c.ptr, stream, site, send, recv, count * dtype.size());
        try t.stop(stream, .all_gather, t0);
    }

    /// A begun all-gather (gatherBegin), finished by gatherEnd.
    pub const Pending = struct { site: Site, send: u64, recv: u64, bytes: usize, stream: ?gpu.Stream = null, ticket: ?u64 = null };

    /// Opt-in producer prefixes. Prepare follows all prior consumers of recv on the same stream;
    /// publish follows the GPU writes to each prefix, in increasing tile order. End waits for all bytes.
    /// Private benchmark control, sampled only at a prefill chunk boundary; absent by default.
    pub fn configureProducerPoll(c: Coll, rows: usize) !void {
        const path = std.c.getenv("TF_COLL_BULK_PRODUCER_POLL_FILE") orelse {
            if (c.vtable.set_producer_poll) |f| try f(c.ptr, rows, null);
            return;
        };
        const setter = c.vtable.set_producer_poll orelse return error.Unsupported;
        const fd = std.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NONBLOCK = true });
        if (fd < 0) return error.BadProducerPollControl;
        defer _ = std.c.close(fd);
        var buffer: [4]u8 = undefined;
        const len = std.c.pread(fd, &buffer, buffer.len, 0);
        if (len <= 0 or len == buffer.len) return error.BadProducerPollControl;
        const value = try @import("rdma_bulk_settings.zig").parseProducerPoll(buffer[0..@intCast(len)]);
        try setter(c.ptr, rows, value);
    }
    pub fn producerTiles(c: Coll) usize {
        if (c.timer != null) return 1;
        return if (c.vtable.producer_tiles) |f| f(c.ptr) else 1;
    }
    pub fn gatherPrepare(c: Coll, site: Site, send: u64, recv: u64, bytes: usize, ends: []const usize, stream: gpu.Stream) Error!?Pending {
        const f = c.vtable.gather_prepare orelse return null;
        if (c.timer != null) return null;
        const ticket = try f(c.ptr, stream, site, send, recv, bytes, ends) orelse return null;
        return .{ .site = site, .send = send, .recv = recv, .bytes = bytes, .stream = stream, .ticket = ticket };
    }
    pub fn gatherPublish(c: Coll, pending: Pending, tile: usize) Error!void {
        return (c.vtable.gather_publish orelse return error.CollectiveFailed)(c.ptr, pending.ticket orelse return error.CollectiveFailed, tile);
    }

    /// Begin without waiting; work until end cannot modify send/access recv. A second ticket requires canQueue.
    pub fn gatherBegin(c: Coll, site: Site, send: u64, recv: u64, count: usize, dtype: DType, stream: gpu.Stream) Error!Pending {
        var p: Pending = .{ .site = site, .send = send, .recv = recv, .bytes = count * dtype.size(), .stream = stream };
        if (c.timer == null) if (c.vtable.gather_submit) |f| {
            p.ticket = try f(c.ptr, stream, site, send, recv, p.bytes);
            if (p.ticket != null) return p;
        };
        const t = c.timer orelse {
            if (c.vtable.gather_begin) |f| try f(c.ptr, stream, site, send, recv, p.bytes);
            return p;
        };
        const t0 = try t.start(stream);
        if (c.vtable.gather_begin) |f| try f(c.ptr, stream, site, send, recv, p.bytes);
        try t.stopBegin(stream, t0);
        return p;
    }

    pub fn canQueue(c: Coll, previous: Pending, phase: Phase, send: u64, recv: u64, count: usize, dtype: DType, stream: gpu.Stream) bool {
        if (c.timer != null) return false;
        const f = c.vtable.can_queue orelse return false;
        return f(c.ptr, previous, phase, stream, send, recv, count * dtype.size());
    }

    pub fn gatherEnd(c: Coll, p: Pending, stream: gpu.Stream) Error!void {
        if (p.ticket) |ticket| return (c.vtable.gather_finish orelse return error.CollectiveFailed)(c.ptr, stream, ticket);
        const t = c.timer orelse {
            if (c.vtable.gather_end) |f| return f(c.ptr, stream);
            return c.vtable.all_gather(c.ptr, stream, p.site, p.send, p.recv, p.bytes);
        };
        const t0 = try t.start(stream);
        if (c.vtable.gather_end) |f| try f(c.ptr, stream) else try c.vtable.all_gather(c.ptr, stream, p.site, p.send, p.recv, p.bytes);
        try t.stop(stream, .prompt_gather, t0);
    }

    pub fn canFold(c: Coll) bool {
        return c.timer == null and c.world == 2 and (c.vtable.gather_end_add2_bf16 != null or c.vtable.gather_end_hc_post != null or c.vtable.gather_end_hc_mix_part != null or c.vtable.gather_end_head_rows != null);
    }

    /// Whether the transport can end a gather in the next input row (gatherEndHcRow).
    pub fn canHcRow(c: Coll) bool {
        return c.canFold() and c.vtable.gather_end_hc_row != null;
    }

    pub fn canBf16(c: Coll) bool {
        return c.world == 2 and c.vtable.gather_begin_bf16 != null;
    }

    /// Begins a BF16-wire gather of `count` fp32 elements when the transport supports it (finished by gatherEnd or
    /// gatherEndHcPost); returns null (leaving no gather pending) if unsupported.
    pub fn gatherBeginF32AsBf16(c: Coll, site: Site, send: u64, recv: u64, count: usize, stream: gpu.Stream) Error!?Pending {
        const f = c.vtable.gather_begin_bf16 orelse return null;
        const p: Pending = .{ .site = site, .send = send, .recv = recv, .bytes = count * 2 };
        if (c.timer) |t| {
            const t0 = try t.start(stream);
            if (!try f(c.ptr, stream, site, send, recv, count)) return null;
            try t.stopBegin(stream, t0);
            return p;
        }
        if (!try f(c.ptr, stream, site, send, recv, count)) return null;
        return p;
    }

    /// Folds gatherEnd + glue.add2_bf16 when the transport supports it; returns false (leaving `p` pending) otherwise.
    pub fn gatherEndAdd2Bf16(c: Coll, p: Pending, own: u64, out: u64, count: usize, stream: gpu.Stream) Error!bool {
        // Opaque bulk tickets finish through gather_finish, never the device-proxy slot.
        if (p.ticket != null or c.timer != null) return false;
        const f = c.vtable.gather_end_add2_bf16 orelse return false;
        return f(c.ptr, stream, own, out, count);
    }

    /// Folds gatherEnd + _hc_post when the transport supports it; returns false (leaving `p` pending) otherwise.
    pub fn gatherEndHcPost(c: Coll, p: Pending, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, rows: usize, d: usize, stream: gpu.Stream) Error!bool {
        // Opaque bulk tickets finish through gather_finish, never the device-proxy slot.
        if (p.ticket != null or c.timer != null) return false;
        const f = c.vtable.gather_end_hc_post orelse return false;
        return f(c.ptr, stream, own, h_in, h_out, post, comb, rows, d);
    }

    /// Folds gatherEnd + _hc_mix_part(POSTED=1) when the transport supports it; returns false (leaving `p` pending) otherwise.
    pub fn gatherEndHcMixPart(c: Coll, p: Pending, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, fn_w: u64, part: u64, rows: usize, d: usize, stream: gpu.Stream) Error!bool {
        // Opaque bulk tickets finish through gather_finish, never the device-proxy slot.
        if (p.ticket != null or c.timer != null) return false;
        const f = c.vtable.gather_end_hc_mix_part orelse return false;
        return f(c.ptr, stream, own, h_in, h_out, post, comb, fn_w, part, rows, d);
    }

    /// Folds gatherEnd + the post + the collapse and norm when supported; returns false (leaving `p` pending) otherwise.
    pub fn gatherEndHcRow(c: Coll, p: Pending, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, pre_in: u64, norm: u64, out: u64, eps: f32, rows: usize, d: usize, stream: gpu.Stream) Error!bool {
        // Opaque bulk tickets finish through gather_finish, never the device-proxy slot.
        if (p.ticket != null or c.timer != null) return false;
        const f = c.vtable.gather_end_hc_row orelse return false;
        return f(c.ptr, stream, own, h_in, h_out, post, comb, pre_in, norm, out, eps, rows, d);
    }

    /// Folds gatherEnd + 2x copyRows head transpose when supported; returns false (leaving `p` pending) otherwise.
    pub fn gatherEndHeadRows(c: Coll, p: Pending, own: u64, out: u64, rows: usize, row_bytes: usize, stream: gpu.Stream) Error!bool {
        // Opaque bulk tickets finish through gather_finish, never the device-proxy slot.
        if (p.ticket != null or c.timer != null) return false;
        const f = c.vtable.gather_end_head_rows orelse return false;
        return f(c.ptr, stream, own, out, rows, row_bytes);
    }

    /// `count` elements to rank `peer` and `rcount` from it (the four-node split's pairs).
    pub fn exchange(c: Coll, site: Site, send: u64, count: usize, recv: u64, rcount: usize, dtype: DType, peer: u32, stream: gpu.Stream) (Error || error{Unsupported})!void {
        const f = c.vtable.exchange orelse return error.Unsupported;
        const t = c.timer orelse return f(c.ptr, stream, site, send, count * dtype.size(), recv, rcount * dtype.size(), peer);
        const t0 = try t.start(stream);
        try f(c.ptr, stream, site, send, count * dtype.size(), recv, rcount * dtype.size(), peer);
        try t.stop(stream, .exchange, t0);
    }

    pub fn abort(c: Coll, reason: Reason) void {
        c.vtable.abort(c.ptr, reason);
    }

    pub fn close(c: Coll) void {
        c.vtable.close(c.ptr);
    }

    pub fn directBuffers(c: Coll) bool {
        return if (c.vtable.direct_buffers) |f| f(c.ptr) else false;
    }

    pub fn registerDevice(c: Coll, address: u64, bytes: usize) !void {
        const f = c.vtable.register_device orelse return error.Unsupported;
        try f(c.ptr, address, bytes);
    }

    pub fn releaseDevices(c: Coll) void {
        if (c.vtable.release_devices) |f| f(c.ptr);
    }
};

/// TF_DS_COLL_TIME (off by default, rank 0 only): host wall time in each collective call, by kind, pass and rounds.
pub const Timer = struct {
    /// call: the time inside the call (tcp_host's wire, else the enqueue); sync: the stream drained around each call.
    pub const Mode = enum { call, sync };
    pub const Kind = enum { all_gather, exchange, prompt_gather };
    pub const kinds = 3;
    /// Calls and nanoseconds by Kind.
    pub const Sums = struct {
        calls: [kinds]u64 = @splat(0),
        ns: [kinds]u64 = @splat(0),
        pub fn totalNs(s: Sums) u64 {
            return s.ns[0] + s.ns[1] + s.ns[2];
        }
    };

    mode: Mode,
    /// The drain sync mode calls (the stream's synchronize; a host test's fake).
    drain: *const fn (stream: gpu.Stream) Error!void = drainStream,
    /// Rank 0's lanes sets it while a prompt pass slice runs: the calls go to `pass`, else to `rounds`.
    in_pass: bool = false,
    pass: Sums = .{},
    rounds: Sums = .{},
    /// Decode rounds since the last line (rank 0's lanes counts them).
    round_count: u64 = 0,
    /// A begun split gather's time so far (gatherBegin's call), added at its gatherEnd.
    begun_ns: u64 = 0,

    /// TF_DS_COLL_TIME's value: null (off) for unset, "" or "0"; "1" call; "sync" sync; anything else BadSetting.
    pub fn parseMode(v: ?[]const u8) error{BadSetting}!?Mode {
        const s = v orelse return null;
        if (s.len == 0 or std.mem.eql(u8, s, "0")) return null;
        if (std.mem.eql(u8, s, "1")) return .call;
        if (std.mem.eql(u8, s, "sync")) return .sync;
        return error.BadSetting;
    }

    fn drainStream(stream: gpu.Stream) Error!void {
        stream.synchronize() catch return error.CollectiveFailed;
    }

    pub fn nowNs() u64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
    }

    fn start(t: *Timer, stream: gpu.Stream) Error!u64 {
        if (t.mode == .sync) try t.drain(stream);
        return nowNs();
    }

    fn stop(t: *Timer, stream: gpu.Stream, kind: Kind, t0: u64) Error!void {
        if (t.mode == .sync) try t.drain(stream);
        const s = if (t.in_pass) &t.pass else &t.rounds;
        s.calls[@backingInt(kind)] += 1;
        s.ns[@backingInt(kind)] += nowNs() -| t0 + t.begun_ns;
        t.begun_ns = 0;
    }

    fn stopBegin(t: *Timer, stream: gpu.Stream, t0: u64) Error!void {
        if (t.mode == .sync) try t.drain(stream);
        t.begun_ns = nowNs() -| t0;
    }

    /// The sums since the last line as rank 0's lanes line, then cleared (null with no timer: nothing is logged).
    pub fn line(timer: ?*Timer, buf: []u8, step: u64, rank: u32, at: []const u8) ?[]const u8 {
        const t = timer orelse return null;
        defer {
            t.pass = .{};
            t.rounds = .{};
            t.round_count = 0;
        }
        const p = t.pass;
        const r = t.rounds;
        const per = if (t.round_count == 0) 0 else ms(r.totalNs()) / @as(f64, @floatFromInt(t.round_count));
        return std.fmt.bufPrint(buf, "lanes: step {d} rank {d} coll time ({s}, {s}): pass {d:.3} ms (all_gather {d} {d:.3}, exchange {d} {d:.3}, prompt_gather {d} {d:.3}); rounds {d} {d:.3} ms (all_gather {d} {d:.3}, exchange {d} {d:.3}, prompt_gather {d} {d:.3}), {d:.3} ms a round", .{
            step,            rank,       at,          if (t.mode == .sync) "sync" else "call",
            ms(p.totalNs()), p.calls[0], ms(p.ns[0]), p.calls[1],
            ms(p.ns[1]),     p.calls[2], ms(p.ns[2]), t.round_count,
            ms(r.totalNs()), r.calls[0], ms(r.ns[0]), r.calls[1],
            ms(r.ns[1]),     r.calls[2], ms(r.ns[2]), per,
        }) catch buf[0..0];
    }

    fn ms(ns: u64) f64 {
        return @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
    }
};

/// What a rank brings to the peers' handshake (w-link's, inside Open): the transport compares it with every other rank's
/// and refuses the open on a difference, naming the field. `plan` is text (space-separated key=value): the settings that
/// decide which collectives a rank issues and with what sizes, so ranks that would issue different sequences never
/// start (model.zig Model.identity writes it).
pub const Identity = struct {
    rank: u32,
    world: u32,
    /// abi.h TF_DS_HIP_ABI_VERSION this binary was built for (0 on CUDA: no AMD kit)
    kit_abi: u32,
    /// SHA-256 (hex) of the AMD kit's manifest.json: the same code objects on every rank (zeros on CUDA)
    kit_sha256: [64]u8,
    /// model.Modalities as its tag (text 0, text_image 1)
    modalities: u8,
    plan: []const u8,
    /// whether this rank's drafter keeps race margins (draft.marginMode: the mode it runs, after a fallback). Not in
    /// `plan`, which names the prompt cache's disk namespace: a kept state does not depend on it.
    draft_margin: bool = false,
    /// TF_COLL_FOLD_HCPRE2 (tri_hc.fold_mix). Not in `plan` either: the bytes are the same.
    fold_mix: bool = false,
    /// TF_COLL_FOLD_LATE (tri_hc.late_rows), likewise.
    fold_late: usize = 0,
    /// the hash of the drafter's list of tokens (short_vocab.Order), 0 without one. Outside `plan` for the same reason.
    draft_vocab: u64 = 0,
};

/// Opens a rank's collectives over its links (handshake first): the transport a HIP build plugs in. Errors here are
/// the transport's own (a refused handshake is Mismatch); the identity is the caller's and outlives the call only.
/// What a device-side transport binds its kernels from (tcp_proxy's coll.stage / coll.collect): the HIP build's AMD
/// kit; CUDA builds have none. The kit outlives the Coll (model.deinit closes the collective first).
pub const Kit = if (gpu.backend == .hip) gpu.Kit else void;
pub const Open = *const fn (gpa: std.mem.Allocator, io: std.Io, ctx: *const gpu.Context, kit: ?*const Kit, fan: *const Fan, id: *const Identity) anyerror!Coll;

test "a collective counts bytes by element type, passes its site, and refuses an exchange it lacks" {
    const Fake = struct {
        bytes: usize = 0,
        site: Site = .{ .phase = .test_only, .layer = 0 },
        fn gather(ptr: *anyopaque, _: gpu.Stream, site: Site, _: u64, _: u64, bytes: usize) Error!void {
            const f: *@This() = @ptrCast(@alignCast(ptr));
            f.bytes = bytes;
            f.site = site;
        }
        fn abort(_: *anyopaque, _: Reason) void {}
        fn close(_: *anyopaque) void {}
    };
    var f: Fake = .{};
    const vt: Coll.VTable = .{ .all_gather = Fake.gather, .abort = Fake.abort, .close = Fake.close };
    const c: Coll = .{ .ptr = &f, .vtable = &vt, .rank = 0, .world = 2, .capturable = false };
    try c.allGather(.at(.round_attn, 42), 0, 0, 6 * 5120, .f32, undefined);
    try std.testing.expectEqual(@as(usize, 6 * 5120 * 4), f.bytes);
    try std.testing.expectEqual(Phase.round_attn, f.site.phase);
    try std.testing.expectEqual(@as(u16, 42), f.site.layer);
    try c.allGather(.at(.round_head, 61), 0, 0, 7, .bf16, undefined);
    try std.testing.expectEqual(@as(usize, 14), f.bytes);
    try std.testing.expectError(error.Unsupported, c.exchange(.at(.two_pair, 0), 0, 1, 0, 1, .f32, 1, undefined));
    // a transport without the split gathers whole at gatherEnd
    const p = try c.gatherBegin(.at(.prompt_moe, 3), 0, 0, 10, .f32, undefined);
    try std.testing.expectEqual(@as(usize, 14), f.bytes);
    try c.gatherEnd(p, undefined);
    try std.testing.expectEqual(@as(usize, 40), f.bytes);
    try std.testing.expectEqual(Phase.prompt_moe, f.site.phase);
}

test "TF_DS_COLL_TIME: unset, empty or 0 is off; 1 is call, sync is sync; anything else is refused" {
    try std.testing.expectEqual(@as(?Timer.Mode, null), try Timer.parseMode(null));
    try std.testing.expectEqual(@as(?Timer.Mode, null), try Timer.parseMode(""));
    try std.testing.expectEqual(@as(?Timer.Mode, null), try Timer.parseMode("0"));
    try std.testing.expectEqual(@as(?Timer.Mode, .call), try Timer.parseMode("1"));
    try std.testing.expectEqual(@as(?Timer.Mode, .sync), try Timer.parseMode("sync"));
    try std.testing.expectError(error.BadSetting, Timer.parseMode("on"));
    try std.testing.expectError(error.BadSetting, Timer.parseMode("2"));
}

/// A transport that records every vtable call (kind, site, sizes, peer) in order.
const Recorder = struct {
    const Rec = struct { kind: u8, phase: Phase, layer: u16, send: u64, recv: u64, bytes: usize, rbytes: usize = 0, peer: u32 = 0 };
    log: [16]Rec = undefined,
    n: usize = 0,
    split: bool,
    fn of(ptr: *anyopaque) *Recorder {
        return @ptrCast(@alignCast(ptr));
    }
    fn gather(ptr: *anyopaque, _: gpu.Stream, site: Site, send: u64, recv: u64, bytes: usize) Error!void {
        const r = of(ptr);
        r.log[r.n] = .{ .kind = 'g', .phase = site.phase, .layer = site.layer, .send = send, .recv = recv, .bytes = bytes };
        r.n += 1;
    }
    fn begin(ptr: *anyopaque, _: gpu.Stream, site: Site, send: u64, recv: u64, bytes: usize) Error!void {
        const r = of(ptr);
        r.log[r.n] = .{ .kind = 'b', .phase = site.phase, .layer = site.layer, .send = send, .recv = recv, .bytes = bytes };
        r.n += 1;
    }
    fn end(ptr: *anyopaque, _: gpu.Stream) Error!void {
        const r = of(ptr);
        r.log[r.n] = .{ .kind = 'e', .phase = .test_only, .layer = 0, .send = 0, .recv = 0, .bytes = 0 };
        r.n += 1;
    }
    fn exchange(ptr: *anyopaque, _: gpu.Stream, site: Site, send: u64, sb: usize, recv: u64, rb: usize, peer: u32) Error!void {
        const r = of(ptr);
        r.log[r.n] = .{ .kind = 'x', .phase = site.phase, .layer = site.layer, .send = send, .recv = recv, .bytes = sb, .rbytes = rb, .peer = peer };
        r.n += 1;
    }
    fn abort(_: *anyopaque, _: Reason) void {}
    fn close(_: *anyopaque) void {}
    const split_vt: Coll.VTable = .{ .all_gather = gather, .exchange = exchange, .abort = abort, .close = close, .gather_begin = begin, .gather_end = end };
    const whole_vt: Coll.VTable = .{ .all_gather = gather, .exchange = exchange, .abort = abort, .close = close };
    fn coll(r: *Recorder) Coll {
        return .{ .ptr = r, .vtable = if (r.split) &split_vt else &whole_vt, .rank = 0, .world = 4, .capturable = false };
    }
    /// The sequence the engine issues: a round gather, a pair exchange, a split gather (begin, end).
    fn issue(c: Coll) !void {
        try c.allGather(.at(.round_attn, 7), 0x1000, 0x2000, 96, .f32, undefined);
        try c.exchange(.at(.two_pair, 1), 0x3000, 40, 0x4000, 32, .bf16, 2, undefined);
        const p = try c.gatherBegin(.at(.prompt_moe, 3), 0x5000, 0x6000, 10, .f32, undefined);
        try c.gatherEnd(p, undefined);
    }
};

var fake_drains: u64 = 0;
fn fakeDrain(_: gpu.Stream) Error!void {
    fake_drains += 1;
}

test "TF_DS_COLL_TIME off: the transport sees exactly the calls it saw before, and no timer line is logged" {
    // the calls with no timer, against the calls written straight to the vtable (the code before the timer)
    for ([_]bool{ false, true }) |split| {
        var a: Recorder = .{ .split = split };
        try Recorder.issue(a.coll());
        var b: Recorder = .{ .split = split };
        const vt = b.coll().vtable;
        try vt.all_gather(&b, undefined, .at(.round_attn, 7), 0x1000, 0x2000, 96 * 4);
        try vt.exchange.?(&b, undefined, .at(.two_pair, 1), 0x3000, 80, 0x4000, 64, 2);
        if (split) {
            try vt.gather_begin.?(&b, undefined, .at(.prompt_moe, 3), 0x5000, 0x6000, 40);
            try vt.gather_end.?(&b, undefined);
        } else try vt.all_gather(&b, undefined, .at(.prompt_moe, 3), 0x5000, 0x6000, 40);
        try std.testing.expectEqual(b.n, a.n);
        for (a.log[0..a.n], b.log[0..b.n]) |x, y| try std.testing.expectEqual(y, x);
        // and with the timer on (call mode) the transport still sees the same calls
        var c: Recorder = .{ .split = split };
        var t: Timer = .{ .mode = .call };
        var cc = c.coll();
        cc.timer = &t;
        try Recorder.issue(cc);
        try std.testing.expectEqual(b.n, c.n);
        for (c.log[0..c.n], b.log[0..b.n]) |x, y| try std.testing.expectEqual(y, x);
    }
    var buf: [512]u8 = undefined;
    try std.testing.expectEqual(@as(?[]const u8, null), Timer.line(null, &buf, 3, 0, "reply end"));
    var r: Recorder = .{ .split = true };
    try std.testing.expectEqual(@as(?*Timer, null), r.coll().timer);
}

test "TF_DS_COLL_TIME: sums by kind into the pass and the rounds, sync drains around each call, the line's shape" {
    var r: Recorder = .{ .split = true };
    var t: Timer = .{ .mode = .sync, .drain = fakeDrain };
    var c = r.coll();
    c.timer = &t;
    fake_drains = 0;
    try Recorder.issue(c); // rounds: a gather, an exchange, a split gather
    try std.testing.expectEqual(@as(u64, 8), fake_drains); // before and after each of the four calls
    t.in_pass = true;
    try Recorder.issue(c);
    try Recorder.issue(c);
    t.in_pass = false;
    t.round_count = 1;
    try std.testing.expectEqual([3]u64{ 1, 1, 1 }, t.rounds.calls);
    try std.testing.expectEqual([3]u64{ 2, 2, 2 }, t.pass.calls);
    try std.testing.expectEqual(@as(u64, 0), t.begun_ns);
    // the line's exact shape, from fixed sums
    t.pass = .{ .calls = .{ 120, 0, 61 }, .ns = .{ 2_500_000, 0, 1_250_400 } };
    t.rounds = .{ .calls = .{ 0, 4890, 0 }, .ns = .{ 0, 145_000_000, 0 } };
    t.round_count = 30;
    var buf: [512]u8 = undefined;
    const s = Timer.line(&t, &buf, 41, 0, "reply end").?;
    try std.testing.expectEqualStrings("lanes: step 41 rank 0 coll time (reply end, sync): pass 3.750 ms (all_gather 120 2.500, exchange 0 0.000, prompt_gather 61 1.250); rounds 30 145.000 ms (all_gather 0 0.000, exchange 4890 145.000, prompt_gather 0 0.000), 4.833 ms a round", s);
    // a line clears the sums: the next one counts from there (no round: 0 ms a round)
    const z = Timer.line(&t, &buf, 42, 0, "pass start").?;
    try std.testing.expectEqualStrings("lanes: step 42 rank 0 coll time (pass start, sync): pass 0.000 ms (all_gather 0 0.000, exchange 0 0.000, prompt_gather 0 0.000); rounds 0 0.000 ms (all_gather 0 0.000, exchange 0 0.000, prompt_gather 0 0.000), 0.000 ms a round", z);
    // call mode never drains
    fake_drains = 0;
    t.mode = .call;
    try Recorder.issue(c);
    try std.testing.expectEqual(@as(u64, 0), fake_drains);
}

/// TP2 cross-span checks allow each gather's own in-place send but reject overflow and cross-ticket aliases.
pub fn disjointGathers(asend: u64, arecv: u64, abytes: usize, bsend: u64, brecv: u64, bbytes: usize) bool {
    if (abytes > std.math.maxInt(u64) / 2 or bbytes > std.math.maxInt(u64) / 2) return false;
    const spans_a = [_][2]u64{ .{ asend, abytes }, .{ arecv, 2 * abytes } };
    const spans_b = [_][2]u64{ .{ bsend, bbytes }, .{ brecv, 2 * bbytes } };
    for (spans_a) |a| for (spans_b) |b| {
        if (a[1] > std.math.maxInt(u64) - a[0] or b[1] > std.math.maxInt(u64) - b[0]) return false;
        if (a[1] != 0 and b[1] != 0 and a[0] < b[0] + b[1] and b[0] < a[0] + a[1]) return false;
    };
    return true;
}

test "pending gathers reject cross aliases and overflowing spans but permit disjoint in-place halves" {
    const t = std.testing;
    try t.expect(disjointGathers(100, 100, 50, 300, 300, 50));
    try t.expect(!disjointGathers(100, 100, 50, 199, 300, 50));
    try t.expect(!disjointGathers(100, 100, 50, 300, 199, 50));
    try t.expect(!disjointGathers(std.math.maxInt(u64) - 1, 100, 50, 300, 300, 50));
}

test "opaque DMA tickets finish through their transport instead of fused slot consumers" {
    const Fake = struct {
        folds: usize = 0,
        finished: ?u64 = null,
        fn of(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn gather(_: *anyopaque, _: gpu.Stream, _: Site, _: u64, _: u64, _: usize) Error!void {
            return error.CollectiveFailed;
        }
        fn submit(_: *anyopaque, _: gpu.Stream, _: Site, _: u64, _: u64, _: usize) Error!?u64 {
            return 7;
        }
        fn finish(ptr: *anyopaque, _: gpu.Stream, ticket: u64) Error!void {
            of(ptr).finished = ticket;
        }
        fn add(ptr: *anyopaque, _: gpu.Stream, _: u64, _: u64, _: usize) Error!bool {
            of(ptr).folds += 1;
            return true;
        }
        fn hc(ptr: *anyopaque, _: gpu.Stream, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) Error!bool {
            of(ptr).folds += 1;
            return true;
        }
        fn hcMix(ptr: *anyopaque, _: gpu.Stream, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) Error!bool {
            of(ptr).folds += 1;
            return true;
        }
        fn head(ptr: *anyopaque, _: gpu.Stream, _: u64, _: u64, _: usize, _: usize) Error!bool {
            of(ptr).folds += 1;
            return true;
        }
        fn abort(_: *anyopaque, _: Reason) void {}
        fn close(_: *anyopaque) void {}
    };
    var f: Fake = .{};
    const vt: Coll.VTable = .{ .all_gather = Fake.gather, .abort = Fake.abort, .close = Fake.close, .gather_submit = Fake.submit, .gather_finish = Fake.finish, .gather_end_add2_bf16 = Fake.add, .gather_end_hc_post = Fake.hc, .gather_end_hc_mix_part = Fake.hcMix, .gather_end_head_rows = Fake.head };
    const c: Coll = .{ .ptr = &f, .vtable = &vt, .rank = 0, .world = 2, .capturable = false };
    const p = try c.gatherBegin(.at(.round_moe, 0), 0x1000, 0x2000, 1024, .f32, undefined);
    try std.testing.expect(!try c.gatherEndAdd2Bf16(p, 0, 0, 1024, undefined));
    try std.testing.expect(!try c.gatherEndHcPost(p, 0, 0, 0, 0, 0, 1, 1024, undefined));
    try std.testing.expect(!try c.gatherEndHcMixPart(p, 0, 0, 0, 0, 0, 0, 0, 1, 5120, undefined));
    try std.testing.expect(!try c.gatherEndHeadRows(p, 0, 0, 1, 4096, undefined));
    try std.testing.expectEqual(@as(usize, 0), f.folds);
    try c.gatherEnd(p, undefined);
    try std.testing.expectEqual(@as(?u64, 7), f.finished);
    var slot = p;
    slot.ticket = null;
    try std.testing.expect(try c.gatherEndAdd2Bf16(slot, 0, 0, 1024, undefined));
    try std.testing.expect(try c.gatherEndHcPost(slot, 0, 0, 0, 0, 0, 1, 1024, undefined));
    try std.testing.expect(try c.gatherEndHcMixPart(slot, 0, 0, 0, 0, 0, 0, 0, 1, 5120, undefined));
    try std.testing.expect(try c.gatherEndHeadRows(slot, 0, 0, 1, 4096, undefined));
    try std.testing.expectEqual(@as(usize, 4), f.folds);
}
