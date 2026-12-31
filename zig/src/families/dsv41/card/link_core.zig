//! The ranks' second connection, without the engine's types: std, slab.zig and fill_slab.zig only, so its tests and
//! ../card_link_main.zig build without a GPU module. link.zig hands it out as api.Link, and as fill_api.Link for the prompt
//! chunks shared with the card, which run on the same sockets and threads between the rounds (CHUNKS, below).
//!
//! CABLES. A message moves on one thread at each end, and there the packets' and copies' work on that core is the limit,
//! not the cable. So with a second cable (ip2) every message of a round is cut in two halves by bytes, each with its own
//! header on its own cable and its own two threads (the pair, p50 of a round trip at 1, 4 and 8 rows a group: 41, 98 and
//! 171 us on one cable; 64 and 103 at 4 and 8 on two). A state's message goes whole over the first.
//!   port     cable 1, rank 0 to 1      port + 2   cable 2, rank 0 to 1
//!   port + 1 cable 1, rank 1 to 0      port + 3   cable 2, rank 1 to 0
//! A socket for each direction: the sender's copy holds its socket's lock, which on a shared socket would hold up the
//! arrivals. Both on the same cable: the receiver's busy poll serves the whole interface, so it also takes in the
//! acknowledgements that cable's sender waits for.
//!
//! HALVES. The receiver whose half comes second raises the message's flag. The first one's count (an acquire-release
//! addition) orders its bytes before that. A cable may be a message ahead of the other: a buffer is only sent into again
//! once the GPU had the whole message before, so the one behind never shares its buffer with the one ahead.
//!
//! THREADS. Between rounds all sleep in a futex, which begin() wakes: that is before the round's first GPU launch, so
//! the wake (woke_ns) hides behind the embedding and layer 0. In a round none sleeps: a sender spins on the slab's flag,
//! a receiver on its socket with SO_BUSY_POLL.
//!
//! LIMITS. A flag, and a message's first byte: head.wait_ns + progress_ns, so that the GPU's wait for the same thing, on
//! either rank, ends first and names the cause. A message begun (at either end): progress_ns without a byte moved, and as
//! long for a half once the other is whole. Whoever gives up shuts all sockets down, which ends the peer at once.
//! Opening: open_s for all of it. It succeeds only with the peer's word that it, too, took every cable.
//!
//! CHUNKS (attach, beginChunk, finishChunk). Work of the threads as a round is, with fill_slab's lists, flags and epochs and
//! the faults in the chunks' own slab. The same halves: xf goes out and own1 comes back on both cables at once, a core for
//! each of the four streams. No deadlock: a receiver never waits for a flag, and a sender only for one whose writer needs
//! nothing that stands behind it in either list (fill_slab's THE LINK'S ORDER; Engram's flags come from the host alone).
//! What differs: a message (up to 21 MB) does not fit into a socket, so its bytes stop until the peer reads. A peer that has
//! not begun the chunk yet reads nothing: messages that may go out before that keep the limit of a first byte throughout
//! (early). Whatever comes later has progress_ns once begun, as in a round.
const std = @import("std");
const slab = @import("slab.zig");
const fill_slab = @import("fill_slab.zig");
const c = std.c;
const linux = std.os.linux;

extern "c" fn sendmsg(fd: c.fd_t, msg: *const linux.msghdr, flags: u32) isize;
extern "c" fn recvmsg(fd: c.fd_t, msg: *linux.msghdr, flags: u32) isize;

/// (coll.Error's members)
pub const Error = error{ CollectiveFailed, PeerLost, Timeout, Mismatch, Aborted };

pub const max_cables = 2;

pub const Options = struct {
    rank: u32,
    ip: [4]u8,
    ip2: ?[4]u8 = null,
    port: u16, // the first of two a cable
    /// for the whole opening
    open_s: u32 = 60,
    progress_ns: u64,
    /// sender, receiver; the second cable's
    cpus: [2 * max_cables]?u16 = @splat(null),
    /// The build and its settings as space-separated key=value pairs; both ranks' must be equal.
    identity: []const u8 = "",
};

pub fn monotonicNs() u64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// What each rank sends first on its own socket, always whole.
pub const Hello = extern struct {
    magic: u32 = slab.magic,
    version: u32 = hello_version,
    rank: u32,
    len: u32 = 0,
    text: [4080]u8 = @splat(0),
};
const hello_version: u32 = 2;

/// What each rank sends on cable 1 once every cable's hello was right and its threads run.
pub const Accepted = extern struct { magic: u32 = slab.magic, rank: u32, word: u64 = 0x6465747065636361 };

/// Every message of every round shape: where its bytes and flag are. Two builds that lay the slab out differently differ
/// here even with the same slab.version.
fn layoutHash() u64 {
    var h = std.hash.Wyhash.init(slab.version);
    for (1..slab.max_rows + 1) |rows| {
        const s = slab.split(rows);
        const d: slab.Desc = .{ .rows = @intCast(rows), .groups = s.groups, .start = s.start, .count = s.count, .head = 0, .streams = 1, .bucket = 0 };
        for ([_]*const fn (*const slab.Desc, usize) ?slab.Message{ slab.toRank1, slab.toRank0 }) |list| {
            var i: usize = 0;
            while (list(&d, i)) |m| : (i += 1) {
                h.update(std.mem.asBytes(&[_]u64{ @as(u32, @bitCast(m.site)), m.flag }));
                for (m.parts[0..m.n]) |p| h.update(std.mem.asBytes(&[_]u64{ p.off, p.len }));
            }
        }
    }
    return h.final();
}

/// What the ranks tell each other in attach: the chunks' slab, which the hellos leave out (they are sent with
/// TF_DS_CARD_PREFILL off too).
pub const ChunkHello = extern struct {
    magic: u32 = fill_slab.magic,
    version: u32 = fill_slab.version,
    rank: u32,
    pad0: u32 = 0,
    wait_ns: u64,
    layout: u64,
};

/// layoutHash for chunks: both numbers of parts, their shortest and longest, rows handed back.
fn chunkLayoutHash() u64 {
    var h = std.hash.Wyhash.init(fill_slab.version);
    for ([_]usize{ fill_slab.min_rows, fill_slab.three_parts - 1, fill_slab.three_parts, fill_slab.max_rows }) |rows| {
        const x = fill_slab.describe(0, 0, 0, rows, rows - fill_slab.back_rows) catch unreachable;
        for ([_]*const fn (*const fill_slab.Chunk, usize) ?slab.Message{ fill_slab.toRank1, fill_slab.toRank0 }) |list| {
            var i: usize = 0;
            while (list(&x, i)) |m| : (i += 1) {
                h.update(std.mem.asBytes(&[_]u64{ @as(u32, @bitCast(m.site)), m.flag }));
                for (m.parts[0..m.n]) |p| h.update(std.mem.asBytes(&[_]u64{ p.off, p.len }));
            }
        }
    }
    return h.final();
}

fn find(text: []const u8, key: []const u8) ?[]const u8 {
    var it = std.mem.tokenizeScalar(u8, text, ' ');
    while (it.next()) |kv| if (std.mem.eql(u8, keyOf(kv), key)) return kv;
    return null;
}

fn keyOf(kv: []const u8) []const u8 {
    return kv[0 .. std.mem.indexOfScalar(u8, kv, '=') orelse kv.len];
}

/// Whether the texts are equal; if not, a line for every key that differs.
fn sameText(rank: u32, mine: []const u8, theirs: []const u8) bool {
    if (std.mem.eql(u8, mine, theirs)) return true;
    var it = std.mem.tokenizeScalar(u8, mine, ' ');
    while (it.next()) |kv| {
        const other = find(theirs, keyOf(kv)) orelse "nothing";
        if (!std.mem.eql(u8, kv, other)) std.log.warn("dsv41: card link refused: rank {d} has {s}, rank {d} has {s}", .{ rank, kv, 1 - rank, other });
    }
    it = std.mem.tokenizeScalar(u8, theirs, ' ');
    while (it.next()) |kv| if (find(mine, keyOf(kv)) == null) std.log.warn("dsv41: card link refused: rank {d} has nothing, rank {d} has {s}", .{ rank, 1 - rank, kv });
    return false;
}

/// Rank 0's listening sockets on `n` ports of an address, all before the first accept: the peer connects without a retry.
pub fn listen(ip: [4]u8, port: u16, fds: []c.fd_t) !void {
    for (fds, 0..) |*fd, i| {
        errdefer for (fds[0..i]) |x| {
            _ = c.close(x);
        };
        fd.* = c.socket(c.AF.INET, c.SOCK.STREAM | c.SOCK.NONBLOCK, 0);
        if (fd.* < 0) return error.SocketFailed;
        errdefer _ = c.close(fd.*);
        const one: c_int = 1;
        _ = c.setsockopt(fd.*, c.SOL.SOCKET, c.SO.REUSEADDR, std.mem.asBytes(&one), @sizeOf(c_int));
        var a: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port + @as(u16, @intCast(i))), .addr = @bitCast(ip) };
        if (c.bind(fd.*, @ptrCast(&a), @sizeOf(c.sockaddr.in)) != 0) return error.BindFailed;
        if (c.listen(fd.*, 1) != 0) return error.ListenFailed;
    }
}

/// Whether `events` (or an error) came to the socket before `end`.
fn ready(fd: c.fd_t, events: i16, end: u64) bool {
    while (true) {
        const now = monotonicNs();
        if (now >= end) return false;
        var p = [1]c.pollfd{.{ .fd = fd, .events = events, .revents = 0 }};
        if (c.poll(&p, 1, @intCast((end - now) / std.time.ns_per_ms + 1)) > 0) return true;
    }
}

/// A connection of a socket of listen(), before `end` (monotonicNs).
pub fn accept(fd: c.fd_t, end: u64) !c.fd_t {
    while (ready(fd, c.POLL.IN, end)) {
        const peer = c.accept(fd, null, null);
        if (peer >= 0) return peer;
        switch (c.errno(peer)) {
            .AGAIN, .INTR, .CONNABORTED => {}, // (it went away again: the next one)
            else => return error.AcceptFailed,
        }
    }
    return error.PeerNeverLinked;
}

/// Rank 1: connects before `end`, again while rank 0 does not listen yet.
fn connect(io: std.Io, ip: [4]u8, port: u16, end: u64) !c.fd_t {
    const a: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = @bitCast(ip) };
    while (true) {
        const fd = c.socket(c.AF.INET, c.SOCK.STREAM | c.SOCK.NONBLOCK, 0);
        if (fd < 0) return error.SocketFailed;
        const r = c.connect(fd, @ptrCast(&a), @sizeOf(c.sockaddr.in));
        if (r == 0) return fd;
        if (c.errno(r) == .INPROGRESS and ready(fd, c.POLL.OUT, end)) {
            var e: c_int = -1;
            var len: c.socklen_t = @sizeOf(c_int);
            if (c.getsockopt(fd, c.SOL.SOCKET, c.SO.ERROR, &e, &len) == 0 and e == 0) return fd;
        }
        _ = c.close(fd);
        const now = monotonicNs();
        if (now >= end) return error.ConnectFailed;
        std.Io.sleep(io, .fromNanoseconds(@min(end - now, 250 * std.time.ns_per_ms)), .awake) catch {};
    }
}

/// As the collectives' sockets (tcp_wire.zig): no delay, a read polls the interface itself, and a lost packet's timer has
/// a floor of 8 ms, not 200.
fn tune(fd: c.fd_t) void {
    const O = struct { level: i32, name: u32, value: c_int, what: []const u8 };
    for ([_]O{
        .{ .level = c.IPPROTO.TCP, .name = linux.TCP.NODELAY, .value = 1, .what = "TCP_NODELAY" },
        .{ .level = c.SOL.SOCKET, .name = linux.SO.BUSY_POLL, .value = 50, .what = "SO_BUSY_POLL" },
        .{ .level = c.IPPROTO.TCP, .name = 45, .value = 8000, .what = "TCP_RTO_MIN_US" },
    }) |o| if (c.setsockopt(fd, o.level, o.name, std.mem.asBytes(&o.value), @sizeOf(c_int)) != 0)
        std.log.warn("dsv41: card link: {s} refused; the link will be slower", .{o.what});
}

/// Cable k's bytes of a message of `len`, its parts taken as one run of bytes.
pub fn half(len: usize, cables: usize, k: usize) struct { lo: usize, hi: usize } {
    if (cables == 1) return .{ .lo = 0, .hi = len };
    const cut = @min(len, std.mem.alignForward(usize, len / 2, 64));
    return if (k == 0) .{ .lo = 0, .hi = cut } else .{ .lo = cut, .hi = len };
}

/// What is left of a header or a message's parts.
const Bytes = struct {
    v: [3]std.posix.iovec = undefined,
    n: usize = 0,
    at: usize = 0,

    fn add(b: *Bytes, s: []u8) void {
        if (s.len == 0) return;
        b.v[b.n] = .{ .base = s.ptr, .len = s.len };
        b.n += 1;
    }

    fn message(b: *Bytes) linux.msghdr {
        return .{ .name = null, .namelen = 0, .iov = b.v[b.at..].ptr, .iovlen = @intCast(b.n - b.at), .control = null, .controllen = 0, .flags = 0 };
    }

    fn moved(b: *Bytes, bytes: usize) void {
        var k = bytes;
        while (k > 0) {
            const v = &b.v[b.at];
            const m = @min(k, v.len);
            v.base += m;
            v.len -= m;
            k -= m;
            if (v.len == 0) b.at += 1;
        }
    }

    fn done(b: *const Bytes) bool {
        return b.at == b.n;
    }
};

/// A wait's clock: it starts at the first turn that found nothing.
const Wait = struct { t0: u64 = 0, turns: u32 = 0 };

/// Messages of a round or a chunk at most, either way.
const max_messages = @max(slab.max_groups * (slab.layers + 1) + slab.engram_layers, fill_slab.max_parts * (fill_slab.layers + 1 + fill_slab.engram_layers) + 1);

const Work = union(enum) {
    round: slab.Desc,
    chunk: fill_slab.Chunk,

    fn epoch(w: *const Work) u32 {
        return switch (w.*) {
            inline else => |*x| x.epoch,
        };
    }

    /// The i-th message of rank 0's list, or of rank 1's.
    fn message(w: *const Work, from: u32, i: usize) ?slab.Message {
        return switch (w.*) {
            .round => |*d| if (from == 0) slab.toRank1(d, i) else slab.toRank0(d, i),
            .chunk => |*x| if (from == 0) fill_slab.toRank1(x, i) else fill_slab.toRank0(x, i),
        };
    }
};

/// A chunk's message that may go out before the peer has begun the chunk: nothing of the peer's comes before it.
fn early(site: slab.Site) bool {
    return switch (@backingInt(site.kind)) {
        @backingInt(fill_slab.Kind.xf) => site.layer == 0,
        @backingInt(fill_slab.Kind.engram) => site.layer == fill_slab.engram_at[0],
        else => false,
    };
}

/// A fault's `at` for a message.
fn atOf(site: slab.Site) slab.At {
    return switch (site.kind) {
        .x => .pub_x,
        .part1 => .r1,
        .taps => .taps,
        .state => .state,
        .engram => .engram,
        else => switch (@backingInt(site.kind)) {
            @backingInt(fill_slab.Kind.xf) => fill_slab.Region.xf.at(),
            @backingInt(fill_slab.Kind.own1) => fill_slab.Region.own1.at(),
            @backingInt(fill_slab.Kind.back) => fill_slab.Region.back.at(),
            @backingInt(fill_slab.Kind.engram) => fill_slab.Region.eg1.at(),
            else => .none,
        },
    };
}

pub const Core = struct {
    gpa: std.mem.Allocator,
    /// the rounds' slab
    rounds: slab.Slab,
    /// the chunks', from attach on
    chunks: ?slab.Slab = null,
    /// the one of the work in hand: its flags, bytes and faults. The host changes it, only while no thread runs
    mem: slab.Slab,
    o: Options,
    /// for what the other side may still have to work for
    late_ns: u64,
    cables: usize = 0,
    out: [max_cables]c.fd_t = undefined,
    in: [max_cables]c.fd_t = undefined,
    /// sender and receiver a cable
    threads: [2 * max_cables]std.Thread = undefined,
    /// what the threads run: written by begin and beginChunk before `turn` moves
    work: Work = undefined,
    /// halves of each message that have come
    halves: [max_messages]std.atomic.Value(u32) = undefined,
    /// futex: moves when there is something to do (a round, a chunk, or the end)
    turn: std.atomic.Value(u32) = .init(0),
    /// futex: threads still in the round or chunk
    running: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    /// the sockets are shut down: set before they are, so an end of stream after it is this side's own doing
    down: std.atomic.Value(bool) = .init(false),
    /// a thread has taken it on itself to write the link's fault
    gave_up: std.atomic.Value(bool) = .init(false),
    begun: u64 = 0,
    /// begin() to each thread's first look at the last round; read after finish
    woke_ns: [2 * max_cables]u64 = @splat(0),

    /// Both ranks: the sockets, each cable's hellos compared, the threads, the peer's word. mem.init has
    /// run (its head holds the GPU waits' limit).
    pub fn open(gpa: std.mem.Allocator, io: std.Io, mem: slab.Slab, o: Options) !*Core {
        for (o.cpus) |cpu| if (cpu) |n| if (n >= @bitSizeOf(linux.cpu_set_t)) return error.BadSetting;
        if (o.rank > 1 or o.port > std.math.maxInt(u16) - 3 or o.progress_ns == 0) return error.BadSetting;
        const end_ns = monotonicNs() + @as(u64, o.open_s) * std.time.ns_per_s;
        const ips = [max_cables][4]u8{ o.ip, o.ip2 orelse undefined };
        const n: usize = if (o.ip2 == null) 1 else 2;
        const l = try gpa.create(Core);
        errdefer gpa.destroy(l);
        l.* = .{ .gpa = gpa, .rounds = mem, .mem = mem, .o = o, .late_ns = mem.at(slab.Head, slab.head_off).wait_ns + o.progress_ns };
        l.o.identity = "";
        var ears: [2 * max_cables]c.fd_t = undefined;
        var open_ears: usize = 0;
        defer for (ears[0..open_ears]) |fd| {
            _ = c.close(fd);
        };
        if (o.rank == 0) for (0..n) |k| {
            try listen(ips[k], o.port + @as(u16, @intCast(2 * k)), ears[2 * k ..][0..2]);
            open_ears += 2;
        };
        errdefer l.closeSockets();
        for (0..n) |k| {
            var s: [2]c.fd_t = undefined;
            for (0..2) |i| {
                errdefer if (i == 1) {
                    _ = c.close(s[0]);
                };
                s[i] = if (o.rank == 0) try accept(ears[2 * k + i], end_ns) else try connect(io, ips[k], o.port + @as(u16, @intCast(2 * k + i)), end_ns);
                tune(s[i]);
            }
            l.out[k] = s[o.rank];
            l.in[k] = s[1 - o.rank];
            l.cables = k + 1;
            try l.greet(k, n, o.identity, end_ns);
        }
        var made: usize = 0;
        errdefer {
            l.end();
            for (l.threads[0..made]) |t| t.join();
        }
        while (made < 2 * n) : (made += 1) l.threads[made] = try std.Thread.spawn(.{}, loop, .{ l, made });
        // (last: until here either rank may still refuse, which the other then sees as an end of stream)
        const mine: Accepted = .{ .rank = o.rank };
        var theirs: Accepted = undefined;
        try l.exchange(0, std.mem.asBytes(&mine), std.mem.asBytes(&theirs), end_ns);
        if (!std.meta.eql(theirs, Accepted{ .rank = 1 - o.rank })) {
            std.log.warn("dsv41: card link refused: rank {d} sent no acceptance after its hellos", .{1 - o.rank});
            return error.Mismatch;
        }
        return l;
    }

    fn closeSockets(l: *Core) void {
        for (0..l.cables) |k| {
            _ = c.close(l.out[k]);
            _ = c.close(l.in[k]);
        }
    }

    fn greet(l: *Core, k: usize, cables: usize, identity: []const u8, end_ns: u64) !void {
        const head = l.mem.at(slab.Head, slab.head_off);
        var mine: Hello = .{ .rank = l.o.rank };
        mine.len = @intCast((try std.fmt.bufPrint(&mine.text, "cables={d} cable={d} slab={d} slab_bytes={d} layout={x:0>16} wait_ms={d} progress_ms={d} {s}", .{ cables, k + 1, head.version, head.bytes, layoutHash(), head.wait_ns / std.time.ns_per_ms, l.o.progress_ns / std.time.ns_per_ms, identity })).len);
        var theirs: Hello = undefined;
        try l.exchange(k, std.mem.asBytes(&mine), std.mem.asBytes(&theirs), end_ns);
        if (theirs.magic != slab.magic or theirs.version != hello_version or theirs.rank != 1 - l.o.rank or theirs.len > theirs.text.len) {
            std.log.warn("dsv41: card link refused: what answered on cable {d} is not rank {d} of this build (magic {x}, version {d}, rank {d})", .{ k + 1, 1 - l.o.rank, theirs.magic, theirs.version, theirs.rank });
            return error.Mismatch;
        }
        if (!sameText(l.o.rank, mine.text[0..mine.len], theirs.text[0..theirs.len])) return error.Mismatch;
    }

    /// Opening: sends `mine` and reads `theirs` on cable k, before `end_ns`. (Slab faults are for rounds: a refused open
    /// only returns its error.)
    fn exchange(l: *Core, k: usize, mine: []const u8, theirs: []u8, end_ns: u64) !void {
        var out: Bytes = .{};
        out.add(@constCast(mine)); // (only read)
        var in: Bytes = .{};
        in.add(theirs);
        while (!out.done() or !in.done()) {
            const sent = if (out.done()) Step.idle else sendSome(l.out[k], &out);
            const got = if (in.done()) Step.idle else recvSome(l.in[k], &in);
            if (sent == .closed or got == .closed) {
                std.log.warn("dsv41: card link: rank {d} closed cable {d} in the handshake", .{ 1 - l.o.rank, k + 1 });
                return error.PeerLost;
            }
            if (sent == .failed or got == .failed) return error.CollectiveFailed;
            if (sent == .moved or got == .moved) continue;
            if (monotonicNs() >= end_ns) {
                std.log.warn("dsv41: card link: rank {d} did not finish the handshake on cable {d} within {d} s", .{ 1 - l.o.rank, k + 1, l.o.open_s });
                return error.Timeout;
            }
            sleepNs(100 * std.time.ns_per_us);
        }
    }

    // ---- the host thread's calls ----

    pub fn begin(l: *Core, d: *const slab.Desc) Error!void {
        try l.idle(l.rounds);
        l.start(.{ .round = d.* });
    }

    pub fn finish(l: *Core) Error!void {
        l.wait();
        return l.status();
    }

    /// Both ranks at the same point, no round in flight: `mem` is the prompt chunks' slab (fill_slab.Fill.s), initialised.
    /// Compares the two ranks' layouts and limits over cable 1 within open_s. After an error the connection is down.
    pub fn attach(l: *Core, mem: slab.Slab) !void {
        const head = mem.at(slab.Head, slab.head_off);
        if (l.chunks != null or head.magic != fill_slab.magic or head.rank != l.o.rank or mem.mem.len != fill_slab.bytesOf(l.o.rank)) return error.BadSetting;
        try l.idle(l.rounds);
        errdefer l.hangUp();
        const mine: ChunkHello = .{ .rank = l.o.rank, .wait_ns = head.wait_ns, .layout = chunkLayoutHash() };
        var theirs: ChunkHello = undefined;
        try l.exchange(0, std.mem.asBytes(&mine), std.mem.asBytes(&theirs), monotonicNs() + @as(u64, l.o.open_s) * std.time.ns_per_s);
        var want = mine;
        want.rank = 1 - l.o.rank;
        if (!std.meta.eql(theirs, want)) {
            std.log.warn("dsv41: card link: the ranks' prompt chunks differ: here version {d}, wait {d} ms, layout {x}; rank {d} has magic {x}, version {d}, wait {d} ms, layout {x}", .{
                mine.version, mine.wait_ns / std.time.ns_per_ms, mine.layout, theirs.rank, theirs.magic, theirs.version, theirs.wait_ns / std.time.ns_per_ms, theirs.layout,
            });
            return error.Mismatch;
        }
        l.chunks = mem;
    }

    /// After Fill.publish(x), in the place of a round.
    pub fn beginChunk(l: *Core, x: *const fill_slab.Chunk) Error!void {
        const mem = l.chunks.?;
        std.debug.assert(x.epoch == mem.desc().epoch and x.parts >= 1 and x.parts <= fill_slab.max_parts);
        try l.idle(mem);
        l.start(.{ .chunk = x.* });
    }

    /// After it no thread touches the chunks' slab or the sockets; rounds, push and pull are as before.
    pub fn finishChunk(l: *Core) Error!void {
        l.wait();
        defer l.use(l.rounds);
        return l.status();
    }

    fn use(l: *Core, mem: slab.Slab) void {
        std.debug.assert(l.running.load(.acquire) == 0);
        l.mem = mem;
        l.late_ns = mem.at(slab.Head, slab.head_off).wait_ns + l.o.progress_ns;
    }

    fn idle(l: *Core, mem: slab.Slab) Error!void {
        l.use(mem);
        return l.status();
    }

    fn start(l: *Core, work: Work) void {
        l.work = work;
        l.begun = monotonicNs();
        for (&l.halves) |*h| h.store(0, .monotonic);
        l.running.store(@intCast(2 * l.cables), .monotonic);
        _ = l.turn.fetchAdd(1, .release);
        futexWake(&l.turn);
    }

    /// Bounded, since every wait in the threads is.
    fn wait(l: *Core) void {
        var turns: u32 = 0;
        while (true) {
            const n = l.running.load(.acquire);
            if (n == 0) break;
            turns +|= 1;
            if (turns > 2000) futexWait(&l.running, n) else std.atomic.spinLoopHint();
        }
    }

    pub fn push(l: *Core, site: slab.Site, bytes: []const u8) Error!void {
        std.debug.assert(l.running.load(.acquire) == 0 and site.kind == .state);
        try l.idle(l.rounds);
        var parts: Bytes = .{};
        parts.add(@constCast(bytes)); // (only read)
        return l.send(0, site, l.mem.desc().epoch, &parts, bytes.len);
    }

    pub fn pull(l: *Core, site: slab.Site, out: []u8) Error!void {
        std.debug.assert(l.running.load(.acquire) == 0 and site.kind == .state);
        try l.idle(l.rounds);
        var parts: Bytes = .{};
        parts.add(out);
        return l.receive(0, site, l.mem.desc().epoch, &parts, out.len, null);
    }

    pub fn close(l: *Core) void {
        if (l.running.load(.acquire) != 0) _ = l.giveUp(0, .closed, .{ .kind = @fromBackingInt(0) });
        l.end();
        for (l.threads[0 .. 2 * l.cables]) |t| t.join();
        l.closeSockets();
        l.gpa.destroy(l);
    }

    fn end(l: *Core) void {
        l.stop.store(true, .release);
        l.hangUp();
        _ = l.turn.fetchAdd(1, .release);
        futexWake(&l.turn);
    }

    fn status(l: *Core) Error!void {
        if (l.mem.fault(.link)) |f| return switch (f.why) {
            .peer => error.PeerLost,
            .timeout => error.Timeout,
            .mismatch => error.Mismatch,
            .closed => error.Aborted,
            else => error.CollectiveFailed,
        };
        if (l.down.load(.acquire) or l.mem.failed()) return error.CollectiveFailed;
    }

    // ---- the threads ----

    /// Thread n: cable n / 2's sender (even) or receiver.
    fn loop(l: *Core, n: usize) void {
        const k = n / 2;
        if (l.o.cpus[n]) |cpu| {
            var set: linux.cpu_set_t = @splat(0);
            set[cpu / @bitSizeOf(usize)] = @as(usize, 1) << @intCast(cpu % @bitSizeOf(usize));
            linux.sched_setaffinity(0, &set) catch std.log.warn("dsv41: card link: cable {d}'s {s} may not run on core {d}: not pinned", .{ k + 1, if (n % 2 == 0) "sender" else "receiver", cpu });
        }
        var seen: u32 = 0;
        while (true) {
            while (l.turn.load(.acquire) == seen) futexWait(&l.turn, seen);
            seen = l.turn.load(.acquire);
            if (l.stop.load(.acquire)) return;
            l.woke_ns[n] = monotonicNs() - l.begun;
            (if (n % 2 == 0) l.sendAll(k) else l.receiveAll(k)) catch {}; // (the fault is in the slab, finish returns it)
            if (l.running.fetchSub(1, .acq_rel) == 1) futexWake(&l.running);
        }
    }

    fn sendAll(l: *Core, k: usize) Error!void {
        const epoch = l.work.epoch();
        var i: usize = 0;
        while (l.work.message(l.o.rank, i)) |m| : (i += 1) {
            var w: Wait = .{};
            while (!l.mem.isUp(m.flag, epoch)) try l.turnOver(k, &w, 1024, l.late_ns, m.site);
            const h = half(m.len(), l.cables, k);
            var bytes = l.bytesOf(&m, h.lo, h.hi);
            try l.send(k, m.site, epoch, &bytes, h.hi - h.lo);
        }
    }

    fn receiveAll(l: *Core, k: usize) Error!void {
        const epoch = l.work.epoch();
        var i: usize = 0;
        while (l.work.message(1 - l.o.rank, i)) |m| : (i += 1) {
            const h = half(m.len(), l.cables, k);
            var bytes = l.bytesOf(&m, h.lo, h.hi);
            try l.receive(k, m.site, epoch, &bytes, h.hi - h.lo, &l.halves[i]);
            if (l.halves[i].fetchAdd(1, .acq_rel) + 1 == l.cables) l.mem.raise(m.flag, epoch);
        }
    }

    /// Bytes [lo, hi) of a message's parts, taken as one run.
    fn bytesOf(l: *Core, m: *const slab.Message, lo: usize, hi: usize) Bytes {
        var b: Bytes = .{};
        var at: usize = 0;
        for (m.parts[0..m.n]) |p| {
            const from = std.math.clamp(lo, at, at + p.len) - at;
            const to = std.math.clamp(hi, at, at + p.len) - at;
            b.add(l.mem.span(.{ .off = p.off + from, .len = to - from }));
            at += p.len;
        }
        return b;
    }

    fn send(l: *Core, k: usize, site: slab.Site, epoch: u32, parts: *Bytes, len: usize) Error!void {
        var wire: slab.Wire = .{ .site = @bitCast(site), .epoch = epoch, .len = @intCast(len) };
        // one call for the header and the parts: one burst on the wire
        var v: [4]std.posix.iovec = undefined;
        v[0] = .{ .base = std.mem.asBytes(&wire), .len = @sizeOf(slab.Wire) };
        @memcpy(v[1..][0..parts.n], parts.v[0..parts.n]);
        // a peer that has not begun this round yet reads nothing: layer 0's, the Engram rows' and a state's messages may wait for it
        const waits = early(site);
        var limit = if (waits or site.kind == .state or site.kind == .engram or (site.kind == .x and site.layer == 0)) l.late_ns else l.o.progress_ns;
        var head: usize = @sizeOf(slab.Wire);
        var w: Wait = .{};
        while (head > 0 or !parts.done()) {
            var m = parts.message();
            if (head > 0) {
                v[0] = .{ .base = std.mem.asBytes(&wire)[@sizeOf(slab.Wire) - head ..].ptr, .len = head };
                m.iov = &v;
                m.iovlen = @intCast(1 + parts.n);
            }
            const r = sendmsg(l.out[k], &m, linux.MSG.DONTWAIT | linux.MSG.NOSIGNAL);
            switch (step(r, false)) {
                .moved => {
                    const n: usize = @intCast(r);
                    const of_head = @min(head, n);
                    head -= of_head;
                    parts.moved(n - of_head);
                    if (!waits) limit = l.o.progress_ns;
                    w = .{};
                },
                .idle => try l.turnOver(k, &w, 64, limit, site),
                .closed => return l.fail(k, .peer, site),
                .failed => return l.fail(k, .driver, site),
            }
        }
    }

    /// `other`: raised from 0 once the message's other half has come.
    /// Reads wire header + payload in one scatter-gather recvmsg when they arrive together (saves 160 syscalls/round).
    fn receive(l: *Core, k: usize, site: slab.Site, epoch: u32, parts: *Bytes, len: usize, other: ?*std.atomic.Value(u32)) Error!void {
        const want: slab.Wire = .{ .site = @bitCast(site), .epoch = epoch, .len = @intCast(len) };
        var wire: slab.Wire = undefined;
        var v: [4]std.posix.iovec = undefined;
        v[0] = .{ .base = std.mem.asBytes(&wire), .len = @sizeOf(slab.Wire) };
        @memcpy(v[1..][0..parts.n], parts.v[0..parts.n]);
        var limit = l.late_ns;
        var follows = other;
        var w: Wait = .{};
        var got_first: usize = 0;
        while (true) {
            var m: linux.msghdr = .{ .name = null, .namelen = 0, .iov = &v, .iovlen = @intCast(1 + parts.n), .control = null, .controllen = 0, .flags = 0 };
            const r = recvmsg(l.in[k], &m, linux.MSG.DONTWAIT);
            switch (step(r, true)) {
                .moved => {
                    got_first = @intCast(r);
                    break;
                },
                .idle => {
                    if (follows) |x| if (x.load(.monotonic) != 0) {
                        limit = l.o.progress_ns;
                        w = .{};
                        follows = null;
                    };
                    try l.turnOver(k, &w, 64, limit, site);
                },
                .closed => return l.fail(k, .peer, site),
                .failed => return l.fail(k, .driver, site),
            }
        }
        if (got_first < @sizeOf(slab.Wire)) {
            var head: Bytes = .{};
            head.add(std.mem.asBytes(&wire)[got_first..]);
            try l.fill(k, &head, l.o.progress_ns, site, null);
        }
        if (!std.meta.eql(wire, want)) {
            const got: slab.Site = @bitCast(wire.site);
            if (l.giveUp(k, .mismatch, site)) std.log.warn("dsv41: card link: rank {d} cable {d} expected kind {d} group {d} layer {d} of round or chunk {d}, {d} bytes; the peer sent kind {d} group {d} layer {d} of round or chunk {d}, {d} bytes (magic {x})", .{
                l.o.rank, k + 1, @backingInt(site.kind), site.group, site.layer, epoch, len, @backingInt(got.kind), got.group, got.layer, wire.epoch, wire.len, wire.magic,
            });
            return error.CollectiveFailed;
        }
        if (got_first > @sizeOf(slab.Wire)) {
            parts.moved(got_first - @sizeOf(slab.Wire));
        }
        if (parts.done()) return;
        return l.fill(k, parts, l.o.progress_ns, site, null);
    }

    /// Reads all of `b`; `first_ns` for its first byte, or progress_ns from when `other` is seen up.
    fn fill(l: *Core, k: usize, b: *Bytes, first_ns: u64, site: slab.Site, other: ?*std.atomic.Value(u32)) Error!void {
        var limit = first_ns;
        var follows = other;
        var w: Wait = .{};
        while (!b.done()) switch (recvSome(l.in[k], b)) {
            .moved => {
                limit = l.o.progress_ns;
                w = .{};
                follows = null;
            },
            .idle => {
                if (follows) |x| if (x.load(.monotonic) != 0) {
                    limit = l.o.progress_ns;
                    w = .{};
                    follows = null;
                };
                try l.turnOver(k, &w, 64, limit, site);
            },
            .closed => return l.fail(k, .peer, site),
            .failed => return l.fail(k, .driver, site),
        };
    }

    /// One turn of a wait that found nothing; every `every` turns it looks at the faults and the clock.
    fn turnOver(l: *Core, k: usize, w: *Wait, comptime every: u32, limit_ns: u64, site: slab.Site) Error!void {
        if (w.turns % every == 0) {
            if (l.down.load(.acquire)) return error.Aborted;
            // another writer gave up: its line has the cause, the link's says what it waited for, and the peer must hear of it
            if (l.mem.failed()) return l.fail(k, .stopped, site);
            const now = monotonicNs();
            if (w.t0 == 0) w.t0 = now;
            if (now - w.t0 > limit_ns) return l.fail(k, .timeout, site);
        }
        w.turns +%= 1;
        std.atomic.spinLoopHint();
    }

    fn fail(l: *Core, k: usize, why: slab.Why, site: slab.Site) Error {
        _ = l.giveUp(k, why, site);
        return error.CollectiveFailed;
    }

    /// The link's fault, by the first thread that gets here, and the end of all sockets. True if this call wrote it: only
    /// then its reason may be logged. (The fault word has no room for the cable: the line here names it.)
    pub fn giveUp(l: *Core, k: usize, cause: slab.Why, site: slab.Site) bool {
        if (l.gave_up.swap(true, .acq_rel)) return false;
        defer l.hangUp();
        if (l.mem.fault(.link) != null) return false;
        // a socket that ends after another writer's fault is not the cause
        const why = if ((cause == .peer or cause == .driver) and l.mem.failed()) .stopped else cause;
        const at = atOf(site);
        l.mem.fail(.link, .{ .why = why, .at = at, .group = site.group, .layer = site.layer });
        if (why != .closed and why != .stopped) std.log.warn("dsv41: card link: rank {d} gave up on cable {d}: {s}, at {s}, group {d}, layer {d}", .{ l.o.rank, k + 1, @tagName(why), fill_slab.atName(at), site.group, site.layer });
        return true;
    }

    fn hangUp(l: *Core) void {
        if (l.down.swap(true, .acq_rel)) return;
        for (0..l.cables) |k| for ([_]c.fd_t{ l.out[k], l.in[k] }) |fd| {
            _ = c.shutdown(fd, linux.SHUT.RDWR);
        };
    }
};

const Step = enum { moved, idle, closed, failed };

fn step(r: isize, reading: bool) Step {
    if (r > 0) return .moved;
    if (r == 0) return if (reading) .closed else .idle;
    return switch (c.errno(r)) {
        .AGAIN, .INTR => .idle,
        .PIPE, .CONNRESET, .TIMEDOUT => .closed,
        else => .failed,
    };
}

fn sendSome(fd: c.fd_t, b: *Bytes) Step {
    const m = b.message();
    const r = sendmsg(fd, &m, linux.MSG.DONTWAIT | linux.MSG.NOSIGNAL);
    if (r > 0) b.moved(@intCast(r));
    return step(r, false);
}

fn recvSome(fd: c.fd_t, b: *Bytes) Step {
    var m = b.message();
    const r = recvmsg(fd, &m, linux.MSG.DONTWAIT);
    if (r > 0) b.moved(@intCast(r));
    return step(r, true);
}

fn futexWait(v: *const std.atomic.Value(u32), old: u32) void {
    _ = linux.futex_4arg(v, .{ .cmd = .WAIT, .private = true }, old, null);
}

fn futexWake(v: *const std.atomic.Value(u32)) void {
    _ = linux.futex_3arg(v, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
}

pub fn sleepNs(ns: u64) void {
    var ts: c.timespec = .{ .sec = @intCast(ns / std.time.ns_per_s), .nsec = @intCast(ns % std.time.ns_per_s) };
    _ = c.nanosleep(&ts, null);
}
