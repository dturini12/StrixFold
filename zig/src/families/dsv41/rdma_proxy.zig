//! TF_COLL_KIND=rdma: tcp_proxy's slot collective, each exchange one RC write with immediate (COLLECTIVES-DESIGN 3.6).
const std = @import("std");
const gpu = @import("gpu");
const coll = @import("coll.zig");
const Fan = @import("fan.zig").Fan;
const tcp_coll = @import("tcp_coll.zig");
const tcp_proxy = @import("tcp_proxy.zig");
const Trace = @import("prefill_trace.zig").Trace;
const bulk_mod = @import("rdma_bulk.zig");
const Traffic = @import("rdma_traffic.zig").Traffic;
pub const nic = @import("rdma_nic.zig");
pub const Core = @import("rdma_core.zig").Core;

const c = std.c;
const Verbs = nic.Verbs;
const Nic = nic.Nic;
pub const Shared = tcp_proxy.Shared;
pub const max_slots = tcp_proxy.max_slots;
pub const Error = nic.Error;
const StageK = gpu.Kernel("coll.stage", tcp_proxy.params.Stage);
const CollectK = gpu.Kernel("coll.collect", tcp_proxy.params.Collect);
const CollectAdd2Bf16K = gpu.Kernel("coll.collect_add2_bf16", tcp_proxy.params.CollectAdd2Bf16);
const CollectHcPostK = gpu.Kernel("coll.collect_hc_post", tcp_proxy.params.CollectHcPost);
const CollectHcMixPartK = gpu.Kernel("coll.collect_hc_mix_part", tcp_proxy.params.CollectHcMixPart);
const CollectHcRowK = gpu.Kernel("coll.collect_hc_row", tcp_proxy.params.CollectHcRow);
const CollectHeadRowsK = gpu.Kernel("coll.collect_head_rows", tcp_proxy.params.CollectHeadRows);

/// The same slab, kernels, generation protocol and fault contract as tcp_proxy; graph capture is unchanged.
pub const RdmaProxy = struct {
    gpa: std.mem.Allocator,
    d: *const gpu.Driver,
    rank: u32,
    host: *tcp_coll.TcpColl,
    verbs: Verbs,
    nic: Nic,
    peer: nic.Info,
    /// the second rail (see rdma_core.Core.nic2): its QP, the peer's Info for it, and the split threshold in bytes
    nic2: ?Nic = null,
    peer2: nic.Info = std.mem.zeroes(nic.Info),
    stripe_min: u64 = std.math.maxInt(u64),
    epoch: [16]u8,
    slab: gpu.HostBuffer,
    shared: *Shared,
    dev: u64, // the slab's device address
    tx_off: u64,
    rx_off: u64,
    nslot: u32,
    slot_bytes: u64,
    deadline_ticks: u64,
    progress_ns: u64,
    stage: StageK,
    collect: CollectK,
    collect_add2_bf16: ?CollectAdd2Bf16K = null,
    collect_hc_post: ?CollectHcPostK = null,
    collect_hc_mix_part: ?CollectHcMixPartK = null,
    collect_hc_row: ?CollectHcRowK = null,
    collect_head_rows: ?CollectHeadRowsK = null,
    proxy_cpu: i32,
    thread: ?std.Thread = null,
    stop: std.atomic.Value(u32) = .init(0),
    /// the proxy's failure (coll.Error as a code), 0 while healthy
    failed: std.atomic.Value(u32) = .init(0),
    /// gathers the proxy has completed (diagnostics)
    exchanged: std.atomic.Value(u64) = .init(0),
    begun: ?Begun = null,
    traffic: ?Traffic = null,
    trace: ?*Trace = null,
    trace_rdma_seq: u64 = 0,
    bulk: ?*bulk_mod.Bulk = null,
    queue_count: usize = 0,

    /// `stream` is the begin's; the end must be on it (see gatherEnd)
    const Begun = struct { host: bool, bulk: bool = false, recv: u64, bytes: usize, stream: gpu.Stream, trace_seq: u64, trace_site: u32 };
    const vtable: coll.Coll.VTable = .{ .all_gather = allGather, .abort = abort, .close = close, .gather_begin = gatherBegin, .gather_end = gatherEnd, .gather_end_add2_bf16 = gatherEndAdd2Bf16, .gather_end_hc_post = gatherEndHcPost, .gather_end_hc_mix_part = gatherEndHcMixPart, .gather_end_hc_row = gatherEndHcRow, .gather_end_head_rows = gatherEndHeadRows, .check = check, .counts = counts, .direct_buffers = directBuffers, .register_device = registerDevice, .release_devices = releaseDevices, .gather_submit = gatherSubmit, .gather_finish = gatherFinish, .can_queue = canQueue, .producer_tiles = producerTiles, .set_producer_poll = setProducerPoll, .gather_prepare = gatherPrepare, .gather_publish = gatherPublish };

    pub fn bulkFor(phase: coll.Phase, bytes: usize, capacity: usize, direct: bool) bool {
        return bytes > capacity or (bytes != 0 and direct and phase == .prompt_index);
    }

    fn canQueue(ptr: *anyopaque, previous: coll.Coll.Pending, phase: coll.Phase, stream: gpu.Stream, send: u64, recv: u64, bytes: usize) bool {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        const b = t.bulk orelse return false;
        const cap = nic.capacity(t.slot_bytes);
        const direct = b.settings.mode == .rdma_dmabuf;
        if (b.settings.inflight < 2 or t.queue_count == 0 or t.queue_count >= b.settings.inflight) return false;
        if (previous.ticket == null or previous.stream == null or previous.stream.?.handle != stream.handle) return false;
        if (!bulkFor(previous.site.phase, previous.bytes, cap, direct) or !bulkFor(phase, bytes, cap, direct)) return false;
        if (!coll.disjointGathers(previous.send, previous.recv, previous.bytes, send, recv, bytes)) return false;
        // Verify disjointness against every active queued ticket when inflight > 2.
        for (b.tickets[0..b.settings.inflight]) |*slot| {
            if (slot.state.load(.acquire) != 0) {
                if (slot.command.stream.handle != stream.handle) return false;
                if (!coll.disjointGathers(slot.command.send, slot.command.recv, slot.command.bytes, send, recv, bytes)) return false;
            }
        }
        return true;
    }
    fn setProducerPoll(ptr: *anyopaque, rows: usize, microseconds: ?usize) coll.Error!void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        if (t.status()) |e| return e;
        const b = t.bulk orelse {
            if (microseconds != null) return t.misuse("producer cadence control requires bulk RDMA");
            return;
        };
        if (microseconds == null and b.settings.producer_poll_min_rows == 0) return;
        b.setProducerPoll(b.settings.pollForRows(rows, microseconds)) catch |e| return t.failBulk(e);
    }
    fn producerTiles(ptr: *anyopaque) usize {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        return if (t.bulk) |b| b.settings.producer_tiles else 1;
    }
    fn gatherPublish(ptr: *anyopaque, ticket: u64, tile: usize) coll.Error!void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        if (t.status()) |e| return e;
        const b = t.bulk orelse return t.misuse("missing tiled bulk");
        const tiles = if (b.tiles) |*v| v else return t.misuse("missing producer tiles");
        tiles.publish(b, ticket, tile) catch |e| return t.failBulk(e);
    }
    fn gatherPrepare(ptr: *anyopaque, stream: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize, ends: []const usize) coll.Error!?u64 {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        const b = t.bulk orelse return null;
        if (b.settings.producer_tiles == 1 or send != recv + @as(u64, t.rank) * bytes) return null;
        if (t.begun != null or t.queue_count >= b.settings.inflight) return null;
        return gatherSubmit0(ptr, stream, site, send, recv, bytes, ends);
    }
    fn gatherSubmit(ptr: *anyopaque, stream: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!?u64 {
        return gatherSubmit0(ptr, stream, site, send, recv, bytes, &.{});
    }
    fn gatherSubmit0(ptr: *anyopaque, stream: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize, ends: []const usize) coll.Error!?u64 {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        if (t.status()) |e| return e;
        const b = t.bulk orelse return null;
        if (b.settings.inflight < 2 or !bulkFor(site.phase, bytes, nic.capacity(t.slot_bytes), b.settings.mode == .rdma_dmabuf)) return null;
        if (t.begun != null or t.queue_count >= b.settings.inflight) return t.misuse("pending gather capacity exceeded");
        if (stream.capturing() catch return error.CollectiveFailed) return t.misuse("bulk ticket inside graph capture");
        const site_word = (@as(u32, @backingInt(site.phase)) << 16) | site.layer;
        var trace_seq: u64 = 0;
        if (t.trace) |tr| {
            tr.checkpoint();
            tr.sequence += 1;
            trace_seq = tr.sequence;
            tr.record(.gather_begin, trace_seq, site_word, bytes, 0);
        }
        const ticket = b.prepare(stream, site_word, send, recv, bytes, trace_seq, ends) catch |e| return t.failBulk(e);
        if (t.traffic) |*traffic| traffic.record(site.phase, .bulk_dmabuf, bytes);
        t.queue_count += 1;
        return ticket;
    }
    fn gatherFinish(ptr: *anyopaque, stream: gpu.Stream, ticket: u64) coll.Error!void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        if (t.status()) |e| return e;
        if (t.queue_count == 0) return t.misuse("ticket finished without pending gather");
        t.bulk.?.finish(ticket, stream) catch |e| return t.failBulk(e);
        t.queue_count -= 1;
    }

    fn directBuffers(ptr: *anyopaque) bool {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        return if (t.bulk) |b| b.settings.mode == .rdma_dmabuf else false;
    }
    fn registerDevice(ptr: *anyopaque, address: u64, bytes: usize) !void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        try (t.bulk orelse return error.Unsupported).registerDevice(address, bytes);
    }
    fn releaseDevices(ptr: *anyopaque) void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        if (t.bulk) |b| b.quiesce();
    }

    fn counts(ptr: *anyopaque) coll.Coll.Counts {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        if (t.trace) |tr| tr.flush();
        return .{ .staged = @atomicLoad(u64, &t.shared.seq, .acquire), .cable1 = t.exchanged.load(.acquire), .host = t.host.w.seq };
    }

    fn check(ptr: *anyopaque) coll.Error!void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        if (t.status()) |e| return e;
    }

    fn coll_(t: *RdmaProxy) coll.Coll {
        return .{ .ptr = t, .vtable = &vtable, .rank = t.rank, .world = 2, .capturable = true };
    }

    fn bulkCode(cause: anyerror) u32 {
        return switch (cause) {
            error.PeerLost => 1,
            error.Timeout => 2,
            error.Mismatch => 3,
            error.Aborted => 4,
            else => 5,
        };
    }

    fn status(t: *RdmaProxy) ?coll.Error {
        const f = t.failed.load(.acquire);
        if (f != 0) return switch (f) {
            1 => error.PeerLost,
            2 => error.Timeout,
            3 => error.Mismatch,
            4 => error.Aborted,
            else => error.CollectiveFailed,
        };
        if (t.bulk) |b| if (b.failure()) |cause| {
            t.poison(bulkCode(cause));
            return t.status(); // poison published a nonzero first-error code
        };
        if (@atomicLoad(u32, &t.shared.abort, .acquire) != 0) return error.Timeout; // a device wait gave up
        return null;
    }

    fn poison(t: *RdmaProxy, code: u32) void {
        var first = code;
        if (t.bulk) |b| if (b.failure()) |cause| {
            first = bulkCode(cause);
        };
        _ = t.failed.cmpxchgStrong(0, first, .acq_rel, .acquire);
        tcp_proxy.raiseAbort(t.shared);
        t.nic.toErr();
        if (t.nic2) |*n2| n2.toErr();
        if (t.bulk) |b| b.abort();
        t.host.w.abort();
    }

    fn failBulk(t: *RdmaProxy, cause: anyerror) coll.Error {
        t.poison(bulkCode(cause));
        // A concurrent abort/proxy failure may have poisoned the collective first.
        // The active operation must report that same first error as every later check/call.
        return t.status() orelse error.CollectiveFailed;
    }

    fn proxyLoop(t: *RdmaProxy) void {
        tcp_proxy.TcpProxy.pin(t.proxy_cpu);
        var core: Core = .{
            .shared = t.shared,
            .tx = t.slab.bytes[t.tx_off..][0 .. t.nslot * t.slot_bytes],
            .rx = t.slab.bytes[t.rx_off..][0 .. t.nslot * t.slot_bytes],
            .nslot = t.nslot,
            .slot_bytes = t.slot_bytes,
            .nic = &t.nic,
            .peer_rx = t.peer.rx_base,
            .peer_rkey = t.peer.rkey,
            .nic2 = if (t.nic2 != null) &t.nic2.? else null,
            .peer_rx2 = t.peer2.rx_base,
            .peer_rkey2 = t.peer2.rkey,
            .stripe_min = t.stripe_min,
            .epoch = t.epoch,
            .stop = &t.stop,
            .exchanged = &t.exchanged,
            .progress_ns = t.progress_ns,
            .peer_fd = t.host.w.fds[0],
            .rank = t.rank,
            .warn_ns = t.host.gpu_warn_ns,
            .trace = t.trace,
        };
        const code = core.run();
        if (code != 0) t.poison(code);
    }

    fn allGather(ptr: *anyopaque, stream: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        if (t.status()) |e| return e;
        if (t.begun != null or t.queue_count != 0) return t.misuse("an all-gather while a begun gather is pending");
        try gatherBegin(ptr, stream, site, send, recv, bytes);
        return gatherEnd(ptr, stream);
    }

    fn misuse(t: *RdmaProxy, what: []const u8) coll.Error {
        if (t.status()) |e| return e;
        std.log.err("collectives: {s}", .{what});
        t.poison(5);
        return t.status() orelse error.CollectiveFailed;
    }

    /// The stage kernel (this rank's block into its slot) or, for a gather larger than a slot, tcp_host's begin.
    fn gatherBegin(ptr: *anyopaque, stream: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        if (t.status()) |e| return e;
        if (t.begun != null or t.queue_count != 0) return t.misuse("a gather begun while another is pending");
        const site_word = (@as(u32, @backingInt(site.phase)) << 16) | site.layer;
        var trace_seq: u64 = 0;
        if (t.trace) |tr| {
            tr.checkpoint();
            tr.sequence += 1;
            trace_seq = tr.sequence;
            tr.record(.gather_begin, trace_seq, site_word, bytes, 0);
            t.host.trace_seq = trace_seq;
        }
        if (bulkFor(site.phase, bytes, nic.capacity(t.slot_bytes), directBuffers(t))) {
            const capturing = stream.capturing() catch return error.CollectiveFailed;
            if (capturing) {
                std.log.err("collectives: a {d}-byte gather inside a graph exceeds what a {d}-byte slot carries (TF_COLL_SLOT_KIB)", .{ bytes, t.slot_bytes });
                t.poison(5);
                return error.CollectiveFailed;
            }
            if (t.bulk) |b| {
                b.begin(stream, site_word, send, recv, bytes, trace_seq) catch |e| {
                    std.log.err("bulk_rdma begin failed: {s}", .{@errorName(e)});
                    return t.failBulk(e);
                };
                if (t.traffic) |*traffic| traffic.record(site.phase, if (b.settings.mode == .rdma_dma) .bulk_dma else .bulk_dmabuf, bytes);
                t.begun = .{ .host = false, .bulk = true, .recv = recv, .bytes = bytes, .stream = stream, .trace_seq = trace_seq, .trace_site = site_word };
                return;
            }
            if (t.trace) |tr| tr.record(.tcp_fallback, trace_seq, site_word, bytes, 0);
            try t.host.coll_().vtable.gather_begin.?(t.host, stream, site, send, recv, bytes);
            if (t.traffic) |*traffic| traffic.record(site.phase, .tcp_fallback, bytes);
            t.begun = .{ .host = true, .recv = recv, .bytes = bytes, .stream = stream, .trace_seq = trace_seq, .trace_site = site_word };
            return;
        }
        t.begun = .{ .host = false, .recv = recv, .bytes = bytes, .stream = stream, .trace_seq = trace_seq, .trace_site = site_word };
        if (bytes == 0) return;
        if (t.trace) |tr| {
            t.trace_rdma_seq += 1;
            tr.bind(t.trace_rdma_seq, trace_seq);
        }
        const cfg: gpu.Config = .{ .grid = .{ .x = tcp_proxy.TcpProxy.blocks(bytes), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } };
        t.stage.launch(stream, cfg, .{ .s = t.dev, .send = send, .tx = t.dev + t.tx_off, .own = recv + @as(u64, t.rank) * bytes, .bytes = bytes, .slot_bytes = t.slot_bytes, .nslot = t.nslot, .site = site_word, .deadline = t.deadline_ticks }) catch {
            t.poison(5);
            return error.CollectiveFailed;
        };
        if (t.trace) |tr| tr.record(.rdma_stage_queued, trace_seq, site_word, bytes, 0);
        if (t.traffic) |*traffic| traffic.record(site.phase, .rdma, bytes);
    }

    /// The collect kernel (waits for the proxy, then the peer's block into `recv`), or tcp_host's end.
    fn gatherEnd(ptr: *anyopaque, stream: gpu.Stream) coll.Error!void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        if (t.status()) |e| return e;
        const b = t.begun orelse return t.misuse("a gather ended that was never begun");
        t.begun = null;
        // RX[s] reuse needs collect(q) ahead of stage(q + nslot - 1) in stream order (COLLECTIVES-DESIGN 3.6)
        if (b.stream.handle != stream.handle) return t.misuse("a gather ended on a different stream from its begin");
        if (b.bulk) {
            t.bulk.?.end(stream) catch |e| {
                std.log.err("bulk_rdma end failed: {s}", .{@errorName(e)});
                return t.failBulk(e);
            };
            return;
        }
        if (b.host) {
            try t.host.coll_().vtable.gather_end.?(t.host, stream);
            if (t.trace) |tr| tr.record(.consume_queued, b.trace_seq, b.trace_site, b.bytes, 0);
            return;
        }
        if (t.status()) |e| return e;
        if (b.bytes == 0) return;
        const peer: u64 = 1 - t.rank;
        const cfg: gpu.Config = .{ .grid = .{ .x = tcp_proxy.TcpProxy.blocks(b.bytes), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } };
        if (t.trace) |tr| tr.record(.consume_queued, b.trace_seq, b.trace_site, b.bytes, 0);
        t.collect.launch(stream, cfg, .{ .s = t.dev, .rx = t.dev + t.rx_off, .peer = b.recv + peer * b.bytes, .bytes = b.bytes, .slot_bytes = t.slot_bytes, .nslot = t.nslot, .deadline = t.deadline_ticks }) catch {
            t.poison(5);
            return error.CollectiveFailed;
        };
    }

    fn gatherEndAdd2Bf16(ptr: *anyopaque, stream: gpu.Stream, own: u64, out: u64, count: usize) coll.Error!bool {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        const k = t.collect_add2_bf16 orelse return false;
        const b = t.begun orelse return t.misuse("a gather ended that was never begun");
        if (b.host or b.bulk or b.bytes == 0 or b.bytes != count * 4) return false;
        t.begun = null;
        if (b.stream.handle != stream.handle) return t.misuse("a gather ended on a different stream from its begin");
        if (t.status()) |e| return e;
        const cfg: gpu.Config = .{ .grid = .{ .x = tcp_proxy.TcpProxy.blocks(b.bytes), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } };
        if (t.trace) |tr| tr.record(.consume_queued, b.trace_seq, b.trace_site, b.bytes, 0);
        k.launch(stream, cfg, .{ .s = t.dev, .rx = t.dev + t.rx_off, .own = own, .out = out, .count = count, .slot_bytes = t.slot_bytes, .nslot = t.nslot, .rank = t.rank, .deadline = t.deadline_ticks }) catch {
            t.poison(5);
            return error.CollectiveFailed;
        };
        return true;
    }

    fn gatherEndHcPost(ptr: *anyopaque, stream: gpu.Stream, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, rows: usize, d: usize) coll.Error!bool {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        const k = t.collect_hc_post orelse return false;
        const b = t.begun orelse return t.misuse("a gather ended that was never begun");
        if (b.host or b.bulk or b.bytes == 0 or b.bytes != rows * d * 4 or (d & 3) != 0 or (own & 15) != 0 or ((h_in | h_out) & 7) != 0) return false;
        t.begun = null;
        if (b.stream.handle != stream.handle) return t.misuse("a gather ended on a different stream from its begin");
        if (t.status()) |e| return e;
        const cfg: gpu.Config = .{ .grid = .{ .x = tcp_proxy.TcpProxy.blocks(b.bytes), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } };
        if (t.trace) |tr| tr.record(.consume_queued, b.trace_seq, b.trace_site, b.bytes, 0);
        k.launch(stream, cfg, .{ .s = t.dev, .rx = t.dev + t.rx_off, .own = own, .h_in = h_in, .h_out = h_out, .post = post, .comb = comb, .rows = @intCast(rows), .d = @intCast(d), .slot_bytes = t.slot_bytes, .nslot = t.nslot, .rank = t.rank, .deadline = t.deadline_ticks }) catch {
            t.poison(5);
            return error.CollectiveFailed;
        };
        return true;
    }

    fn gatherEndHcMixPart(ptr: *anyopaque, stream: gpu.Stream, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, fn_w: u64, part: u64, rows: usize, d: usize) coll.Error!bool {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        const k = t.collect_hc_mix_part orelse return false;
        const b = t.begun orelse return t.misuse("a gather ended that was never begun");
        if (b.host or b.bulk or b.bytes == 0 or rows == 0 or d != 5120 or b.bytes != rows * d * 4 or h_in == h_out or (own & 15) != 0 or ((h_in | h_out) & 7) != 0 or ((fn_w | part) & 15) != 0) return false;
        t.begun = null;
        if (b.stream.handle != stream.handle) return t.misuse("a gather ended on a different stream from its begin");
        if (t.status()) |e| return e;
        const cfg: gpu.Config = .{ .grid = .{ .x = tcp_proxy.mixBlocks(rows), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } };
        if (t.trace) |tr| tr.record(.consume_queued, b.trace_seq, b.trace_site, b.bytes, 0);
        k.launch(stream, cfg, .{ .s = t.dev, .rx = t.dev + t.rx_off, .own = own, .h_in = h_in, .h_out = h_out, .post = post, .comb = comb, .fn_w = fn_w, .part = part, .rows = @intCast(rows), .d = @intCast(d), .slot_bytes = t.slot_bytes, .nslot = t.nslot, .rank = t.rank, .deadline = t.deadline_ticks }) catch {
            t.poison(5);
            return error.CollectiveFailed;
        };
        return true;
    }

    fn gatherEndHcRow(ptr: *anyopaque, stream: gpu.Stream, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, pre_in: u64, norm: u64, out: u64, eps: f32, rows: usize, d: usize) coll.Error!bool {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        const k = t.collect_hc_row orelse return false;
        const b = t.begun orelse return t.misuse("a gather ended that was never begun");
        if (b.host or b.bulk or b.bytes == 0 or rows == 0 or d != 5120 or b.bytes != rows * d * 4 or h_in == h_out or (own & 15) != 0 or ((h_in | h_out | norm | out) & 7) != 0) return false;
        t.begun = null;
        if (b.stream.handle != stream.handle) return t.misuse("a gather ended on a different stream from its begin");
        if (t.status()) |e| return e;
        const cfg: gpu.Config = .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } };
        if (t.trace) |tr| tr.record(.consume_queued, b.trace_seq, b.trace_site, b.bytes, 0);
        k.launch(stream, cfg, .{ .s = t.dev, .rx = t.dev + t.rx_off, .own = own, .h_in = h_in, .h_out = h_out, .post = post, .comb = comb, .pre_in = pre_in, .nw = norm, .out = out, .slot_bytes = t.slot_bytes, .deadline = t.deadline_ticks, .nslot = t.nslot, .rank = t.rank, .eps = eps }) catch {
            t.poison(5);
            return error.CollectiveFailed;
        };
        return true;
    }

    fn gatherEndHeadRows(ptr: *anyopaque, stream: gpu.Stream, own: u64, out: u64, rows: usize, row_bytes: usize) coll.Error!bool {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        const k = t.collect_head_rows orelse return false;
        const b = t.begun orelse return t.misuse("a gather ended that was never begun");
        if (b.host or b.bulk or b.bytes == 0 or b.bytes != rows * row_bytes or (row_bytes & 15) != 0 or ((own | out) & 15) != 0) return false;
        t.begun = null;
        if (b.stream.handle != stream.handle) return t.misuse("a gather ended on a different stream from its begin");
        if (t.status()) |e| return e;
        const cfg: gpu.Config = .{ .grid = .{ .x = tcp_proxy.TcpProxy.blocks(b.bytes), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } };
        if (t.trace) |tr| tr.record(.consume_queued, b.trace_seq, b.trace_site, b.bytes, 0);
        k.launch(stream, cfg, .{ .s = t.dev, .rx = t.dev + t.rx_off, .own = own, .out = out, .row_bytes = row_bytes, .slot_bytes = t.slot_bytes, .rows = @intCast(rows), .nslot = t.nslot, .deadline = t.deadline_ticks, .rank = t.rank }) catch {
            t.poison(5);
            return error.CollectiveFailed;
        };
        return true;
    }

    fn abort(ptr: *anyopaque, reason: coll.Reason) void {
        _ = reason;
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        t.poison(4);
        t.host.coll_().vtable.abort(t.host, .cancelled);
    }

    fn close(ptr: *anyopaque) void {
        const t: *RdmaProxy = @ptrCast(@alignCast(ptr));
        t.stop.store(1, .release);
        @atomicStore(u32, &t.shared.abort, 1, .release); // ends any device wait
        t.nic.toErr(); // posted work flushes; the loop leaves
        if (t.nic2) |*n2| n2.toErr();
        if (t.thread) |th| th.join();
        if (t.bulk) |b| b.close();
        // queued kernels see the abort word and leave the slab alone; the MRs go after they drained and the QP is gone
        _ = t.d.api.hipDeviceSynchronize();
        if (t.traffic) |*traffic| traffic.log(t.rank);
        t.nic.close();
        if (t.nic2) |*n2| n2.close();
        t.verbs.close();
        t.slab.free();
        t.host.coll_().vtable.close(t.host);
        if (t.trace) |tr| tr.deinit();
        const gpa = t.gpa;
        gpa.destroy(t);
    }
};

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const gpu.Context, kit: *const gpu.Kit, fan: *const Fan, id: *const coll.Identity) anyerror!coll.Coll {
    _ = io;
    const d = ctx.d;
    const stats = try tcp_proxy.envU("TF_COLL_STATS", 0);
    const bulk_settings = try bulk_mod.Settings.fromEnv();
    if (stats > 1) return error.BadSetting;
    const nslot: u32 = @intCast(try tcp_proxy.envU("TF_COLL_SLOTS", 8));
    if (nslot < 2 or nslot > max_slots) {
        std.log.err("collectives: TF_COLL_SLOTS={d}: kind=rdma needs 2 to {d} slots (receive-slot reuse is safe only transitively)", .{ nslot, max_slots });
        return error.BadSetting;
    }
    const slot_kib = try tcp_proxy.envU("TF_COLL_SLOT_KIB", 4352); // 4.25 MiB: a 16-row head gather (4,136,960 B) plus the trailer fits
    const slot_bytes = std.mem.alignForward(u64, slot_kib << 10, 4096);
    const proxy_cpu: i32 = @intCast(try tcp_proxy.envU("TF_COLL_PROXY_CPU", 6));
    const stripe_kib = try tcp_proxy.envU("TF_COLL_PROXY_STRIPE_KIB", 0);
    // one QP per pair (default), or two rails: TF_TP_STRIPE, TF_COLL_PROXY_STRIPE_KIB > 0 and TF_RDMA_DEVICES2 together
    const rails: u8 = switch (nic.railPlan(c.getenv("TF_TP_STRIPE") != null, stripe_kib, c.getenv("TF_RDMA_DEVICES2") != null)) {
        .one => 1,
        .two => 2,
        .refused => |why| {
            std.log.err("collectives: kind=rdma: {s} (TF_COLL_PROXY_STRIPE_KIB={d})", .{ why, stripe_kib });
            return error.BadSetting;
        },
    };
    const gid_index = nic.parseGidIndex(if (c.getenv("TF_RDMA_GID_INDEX")) |v| std.mem.span(v) else null) catch {
        std.log.err("collectives: TF_RDMA_GID_INDEX: a decimal GID index in 0..255", .{});
        return error.BadSetting;
    };
    var vb = try Verbs.open(null);
    errdefer vb.close();
    var name_buf: [64]u8 = undefined;
    const dev_name = try nic.deviceName(&vb, &name_buf, id.rank);
    var name2_buf: [64]u8 = undefined;
    var dev_name2: []const u8 = "";
    if (rails == 2) {
        dev_name2 = try nic.deviceName2(&name2_buf, id.rank);
        if (std.mem.eql(u8, dev_name, dev_name2)) {
            std.log.err("collectives: the second rail's device is the first's ({s}): a rail is one device per cable", .{dev_name});
            return error.BadSetting;
        }
    }
    // the device name is this rank's own (the two boxes may differ), so it is logged, not compared;
    // the rail count and the split threshold are compared (both ranks must run the same rails)
    var extra_buf: [320]u8 = undefined;
    const extra = if (rails == 2)
        try std.fmt.bufPrint(&extra_buf, "kind=rdma gid={d} tc=0 slots={d} slot_kib={d} stripe={d} rails=2 bulk={s} bulk_proto={d} bulk_chunk={d} bulk_window={d} bulk_progress={s} bulk_signal={d} bulk_inflight={d} bulk_sched={s} bulk_poll_us={d}", .{ gid_index, nslot, slot_kib, stripe_kib, @tagName(bulk_settings.mode), if (bulk_settings.inflight >= 2) @as(u32, 2) else @as(u32, 1), bulk_settings.chunk, bulk_settings.window, @tagName(bulk_settings.progress), bulk_settings.signal_every, bulk_settings.inflight, @tagName(bulk_settings.schedule), bulk_settings.producer_poll_us })
    else
        try std.fmt.bufPrint(&extra_buf, "kind=rdma gid={d} tc=0 slots={d} slot_kib={d} stripe=0 bulk={s} bulk_proto={d} bulk_chunk={d} bulk_window={d} bulk_progress={s} bulk_signal={d} bulk_inflight={d} bulk_sched={s} bulk_poll_us={d}", .{ gid_index, nslot, slot_kib, @tagName(bulk_settings.mode), if (bulk_settings.inflight >= 2) @as(u32, 2) else @as(u32, 1), bulk_settings.chunk, bulk_settings.window, @tagName(bulk_settings.progress), bulk_settings.signal_every, bulk_settings.inflight, @tagName(bulk_settings.schedule), bulk_settings.producer_poll_us });
    var contract_buf: [384]u8 = undefined;
    const contract = if (bulk_settings.producer_fence == .event) extra else try std.fmt.bufPrint(&contract_buf, "{s} bulk_producer_fence={s}", .{ extra, @tagName(bulk_settings.producer_fence) });
    var tile_contract_buf: [448]u8 = undefined;
    const tile_contract = if (bulk_settings.producer_tiles == 1) contract else try std.fmt.bufPrint(&tile_contract_buf, "{s} bulk_producer_tiles={d}", .{ contract, bulk_settings.producer_tiles });
    const se = try tcp_coll.handshake(fan, id, tile_contract);
    const host = try tcp_coll.openHost(gpa, d, id.rank, se, 0);
    errdefer host.coll_().vtable.close(host);
    const stage = try StageK.bind(kit, &.{});
    const collect = try CollectK.bind(kit, &.{});
    const collect_add2_bf16: ?CollectAdd2Bf16K = if (kit.find("coll.collect_add2_bf16", &.{}) != null) try CollectAdd2Bf16K.bind(kit, &.{}) else null;
    const collect_hc_post: ?CollectHcPostK = if (kit.find("coll.collect_hc_post", &.{}) != null) try CollectHcPostK.bind(kit, &.{}) else null;
    const collect_hc_mix_part: ?CollectHcMixPartK = if (kit.find("coll.collect_hc_mix_part", &.{}) != null) try CollectHcMixPartK.bind(kit, &.{}) else null;
    const collect_hc_row: ?CollectHcRowK = if (kit.find("coll.collect_hc_row", &.{}) != null) try CollectHcRowK.bind(kit, &.{}) else null;
    const collect_head_rows: ?CollectHeadRowsK = if (kit.find("coll.collect_head_rows", &.{}) != null) try CollectHeadRowsK.bind(kit, &.{}) else null;
    const caps = try ctx.caps();
    const tx_off: u64 = 4096;
    const rx_off: u64 = tx_off + nslot * slot_bytes;
    var slab = try gpu.HostBuffer.allocFlags(d, rx_off + nslot * slot_bytes, .{ .mapped = true, .coherent = true });
    errdefer slab.free();
    @memset(slab.bytes[0..@sizeOf(Shared)], 0);
    const t = try gpa.create(RdmaProxy);
    errdefer gpa.destroy(t);
    t.* = .{
        .gpa = gpa,
        .d = d,
        .rank = id.rank,
        .host = host,
        .verbs = vb,
        .nic = undefined,
        .peer = undefined,
        .epoch = se.epoch,
        .slab = slab,
        .shared = @ptrCast(@alignCast(slab.bytes.ptr)),
        .dev = try slab.device(),
        .tx_off = tx_off,
        .rx_off = rx_off,
        .nslot = nslot,
        .slot_bytes = slot_bytes,
        .deadline_ticks = tcp_proxy.deadlineTicks(caps.wall_clock_hz, se.settings.gpu_wait_ns),
        .progress_ns = se.settings.opt.progress_ns,
        .stage = stage,
        .collect = collect,
        .collect_add2_bf16 = collect_add2_bf16,
        .collect_hc_post = collect_hc_post,
        .collect_hc_mix_part = collect_hc_mix_part,
        .collect_hc_row = collect_hc_row,
        .collect_head_rows = collect_head_rows,
        .proxy_cpu = proxy_cpu,
        .traffic = if (stats == 1) .{} else null,
    };
    t.trace = try Trace.init(gpa, id.rank);
    errdefer if (t.trace) |tr| tr.deinit();
    host.trace = t.trace;
    t.nic = try Nic.open(&t.verbs, dev_name, gid_index, slab.bytes[tx_off..][0 .. nslot * slot_bytes], slab.bytes[rx_off..][0 .. nslot * slot_bytes]);
    errdefer t.nic.close();
    // the second rail registers the same slab again on its own device (an MR belongs to one device's PD)
    if (rails == 2) t.nic2 = try Nic.open(&t.verbs, dev_name2, gid_index, slab.bytes[tx_off..][0 .. nslot * slot_bytes], slab.bytes[rx_off..][0 .. nslot * slot_bytes]);
    errdefer if (t.nic2) |*n2| n2.close();
    var mine: [nic.max_rails]nic.Info = undefined;
    var theirs: [nic.max_rails]nic.Info = undefined;
    mine[0] = t.nic.info(nslot, slot_bytes);
    if (t.nic2) |*n2| mine[1] = n2.info(nslot, slot_bytes);
    try nic.exchangeInfos(fan, mine[0..rails], theirs[0..rails]);
    t.peer = theirs[0];
    if (rails == 2) t.peer2 = theirs[1];
    try t.nic.connect(t.peer);
    if (t.nic2) |*n2| try n2.connect(t.peer2);
    try nic.startBarrier(fan);
    t.stripe_min = if (rails == 2) stripe_kib << 10 else std.math.maxInt(u64);
    if (bulk_settings.mode != .legacy) {
        if (se.settings.staging != .dma) return error.BadSetting;
        t.bulk = try bulk_mod.Bulk.open(gpa, ctx, kit, bulk_settings, fan, id.rank, se.epoch, dev_name, gid_index, host.w.fds[0], se.settings.gpu_wait_ns, se.settings.opt.progress_ns);
        t.bulk.?.trace = t.trace;
    }
    errdefer if (t.bulk) |b| b.close();
    t.thread = try std.Thread.spawn(.{}, RdmaProxy.proxyLoop, .{t});
    std.log.info("collectives: rdma_proxy on {s} gid={d} (mtu {d}, qp {d} -> peer qp {d}, rkey {x}) with {d} slots of {d} KiB (coherent slab {d} MiB, {d}-byte trailer), proxy thread on CPU {d}, progress deadline {d} ms; larger gathers through {s}", .{
        dev_name, gid_index, t.nic.active_mtu, t.nic.qp.qp_num, t.peer.qpn, t.peer.rkey, nslot, slot_bytes >> 10, slab.bytes.len >> 20, nic.trailer_bytes, proxy_cpu, t.progress_ns / std.time.ns_per_ms, if (bulk_settings.mode == .legacy) "tcp_host" else @tagName(bulk_settings.mode),
    });
    if (t.nic2) |*n2| std.log.info("collectives: rdma_proxy second rail on {s} (mtu {d}, qp {d} -> peer qp {d}, rkey {x}): gathers of at least {d} KiB are cut over both rails, the same proxy thread posts both writes", .{ dev_name2, n2.active_mtu, n2.qp.qp_num, t.peer2.qpn, t.peer2.rkey, stripe_kib });
    return t.coll_();
}

test {
    _ = @import("rdma_proxy_test.zig");
    _ = @import("rdma_traffic.zig");
}

test "poisoned RDMA transport reports first failure before inspecting pending ticket state" {
    // All other fields are intentionally unavailable: no NIC/GPU access is allowed after poison.
    const errors = [_]coll.Error{ error.PeerLost, error.Timeout, error.Mismatch, error.Aborted, error.CollectiveFailed };
    for (errors, 1..) |expected, code| {
        var proxy: RdmaProxy = undefined;
        proxy.failed = .init(@intCast(code));
        try std.testing.expectError(expected, RdmaProxy.allGather(&proxy, undefined, .at(.test_only, 0), 0, 0, 1));
        try std.testing.expectError(expected, RdmaProxy.gatherBegin(&proxy, undefined, .at(.test_only, 0), 0, 0, 1));
        try std.testing.expectError(expected, RdmaProxy.gatherEnd(&proxy, undefined));
        try std.testing.expectError(expected, RdmaProxy.gatherSubmit(&proxy, undefined, .at(.test_only, 0), 0, 0, 1));
        try std.testing.expectError(expected, RdmaProxy.gatherFinish(&proxy, undefined, 1));
        try std.testing.expectEqual(expected, proxy.misuse("already poisoned"));
    }
}

test "index selections below the legacy slot threshold still use DMA-BUF without rerouting ordinary gathers" {
    const t = std.testing;
    const cap = 4352 * 1024 - 256;
    try t.expect(RdmaProxy.bulkFor(.prompt_index, 4 << 20, cap, true));
    try t.expect(RdmaProxy.bulkFor(.prompt_index, 2 << 20, cap, true));
    try t.expect(!RdmaProxy.bulkFor(.prompt_index, 4 << 20, cap, false));
    try t.expect(!RdmaProxy.bulkFor(.prompt_index, 0, cap, true));
    try t.expect(!RdmaProxy.bulkFor(.prompt_attn, 4 << 20, cap, true));
    try t.expect(RdmaProxy.bulkFor(.prompt_attn, 32 << 20, cap, true));
    try t.expect(RdmaProxy.bulkFor(.prompt_attn, 32 << 20, cap, false));
    try t.expectEqual(@as(u16, 15), @backingInt(coll.Phase.prompt_index));
}
