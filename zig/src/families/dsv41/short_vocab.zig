//! TF_DS_DRAFT_VOCAB: the drafter's head and Markov loop on a list of tokens in place of the whole vocabulary: the first
//! N tokens of an order by frequency and the tokens the pass's chats hold, scored from an int8 copy of the head
//! (aux_short.hip). It decides drafts only: the verify rows keep the EXL3 head and their draws, so the replies are the
//! same; a token outside the list is not drafted, whatever the drafter thinks of it.
//!
//! The list on two ranks. The order is a file both ranks read (its hash is in the handshake); frequency place p belongs
//! to rank p % 2 as row p / 2 of its copy, so the ranks' shares of any first N places are equal. The chat's tokens need
//! no traffic: both ranks hold every stream's token sequence (rank 1's from fill_begin and the verify frames), and a pass
//! adds the tokens below its first position and its pending token, confirmed ones all. Rank 0 decides each pass (the
//! short list, or the full head) and says so in the pass frame with the list's count and hash; a rank 1 whose own list
//! differs warns and goes on: the drafts are the best of the ranks' gathered bests either way, the same on both.
//!
//! Nothing leaves a list. The full head serves a pass whose chats hold more further tokens than the room for them, and a
//! pass with a stream that asked for it.
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");
const tri = @import("tri.zig");
const tri_aux = @import("tri_aux.zig");
const tri_markov = @import("tri_markov.zig");
const draft = @import("draft.zig");

const Engine = prompt.Engine;
const max_streams = draft.max_streams;

/// The least and the most tokens of the order a list may ask for; whole workgroups on each rank.
pub const least_size = 4096;
pub const most_size = 65536;
const size_step = 64;

/// TF_DS_DRAFT_VOCAB: a size (0: the full head), or a comma list of up to 16 that the requests take in turn.
pub const Arms = struct {
    sizes: [16]u32 = @splat(0),
    n: usize = 0,

    /// null: off (unset, or no size above 0).
    pub fn parse(value: ?[]const u8) error{BadSetting}!?Arms {
        var a: Arms = .{};
        var it = std.mem.splitScalar(u8, value orelse return null, ',');
        while (it.next()) |x| {
            const v = std.fmt.parseInt(u32, x, 10) catch return error.BadSetting;
            if (v != 0 and (v < least_size or v > most_size or v % size_step != 0)) return error.BadSetting;
            if (a.n == a.sizes.len) return error.BadSetting;
            a.sizes[a.n] = v;
            a.n += 1;
        }
        return if (a.most() == 0) null else a;
    }

    /// Request `i`'s size.
    pub fn of(a: *const Arms, i: u64) u32 {
        return a.sizes[@intCast(i % a.n)];
    }

    pub fn most(a: *const Arms) u32 {
        return std.mem.max(u32, &a.sizes);
    }

    /// The least size above 0.
    pub fn least(a: *const Arms) u32 {
        var m: u32 = most_size;
        for (a.sizes[0..a.n]) |s| if (s != 0) {
            m = @min(m, s);
        };
        return m;
    }
};

/// The tokenizer's added tokens (begin and end of text, the turns, the thinking and tool-call marks): every list has them.
fn always(vocab: usize, token: u32) bool {
    return token < 3 or (vocab > 128_000 and token >= 128_000);
}

/// The vocabulary by frequency: the tokens every list has, then the file's, then the rest by id.
pub const Order = struct {
    place: []u32, // [vocab]: a token's place
    token: []u32, // [vocab]: a place's token
    hash: u64, // of the order and the whole setting (its sizes in turn): the handshake's

    /// `text`: token ids in order, apart by white space, `#` to the line's end a comment. It must name each token once,
    /// and at least as many as the longest list of `arms` takes, the tokens every list has (`always`) not counted.
    pub fn parse(a: std.mem.Allocator, vocab: usize, text: []const u8, arms: Arms) !Order {
        const most = arms.most();
        if (vocab % 2 != 0 or most > vocab) return error.BadDraftVocab;
        const none = std.math.maxInt(u32);
        const place = try a.alloc(u32, vocab);
        errdefer a.free(place);
        const token = try a.alloc(u32, vocab);
        errdefer a.free(token);
        @memset(place, none);
        var n: u32 = 0;
        const put = struct {
            fn put(pl: []u32, tk: []u32, k: *u32, t: u32) void {
                if (pl[t] != none) return;
                pl[t] = k.*;
                tk[k.*] = t;
                k.* += 1;
            }
        }.put;
        for (0..vocab) |t| if (always(vocab, @intCast(t))) put(place, token, &n, @intCast(t));
        const built_in = n;
        const seen = try a.alloc(bool, vocab);
        defer a.free(seen);
        @memset(seen, false);
        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |line| {
            var it = std.mem.tokenizeAny(u8, line[0 .. std.mem.indexOfScalar(u8, line, '#') orelse line.len], " \t\r");
            while (it.next()) |w| {
                const t = std.fmt.parseInt(u32, w, 10) catch return error.BadDraftVocab;
                if (t >= vocab or seen[t]) return error.BadDraftVocab;
                seen[t] = true;
                put(place, token, &n, t);
            }
        }
        if (n - built_in < most) return error.BadDraftVocab;
        for (0..vocab) |t| put(place, token, &n, @intCast(t));
        var h = std.hash.Wyhash.init(arms.n);
        for (arms.sizes[0..arms.n]) |s| h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, s)));
        for (token) |t| h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, t)));
        return .{ .place = place, .token = token, .hash = h.final() | 1 }; // (0 is off)
    }

    pub fn deinit(o: *Order, a: std.mem.Allocator) void {
        a.free(o.place);
        a.free(o.token);
    }
};

/// What rank 0 says of a pass: the order's first `base` tokens and `count` more of the chats' (base 0: the full head).
pub const Sent = struct { base: u32 = 0, count: u32 = 0, hash: u32 = 0 };

/// Both ranks' lists on the host, without a device.
pub const Lists = struct {
    gpa: std.mem.Allocator,
    order: Order,
    room: usize, // the chats' further tokens a rank's list holds
    least: u32, // the shortest list: a chat's tokens before this place are in every one
    most: u32,
    chats: [max_streams]Chat = @splat(.{}),
    epochs: u64 = 0,
    mark: []u32, // [vocab]: the last union that took a place
    marks: u32 = 0,
    rows: [2]std.ArrayList(i32) = @splat(.empty), // the last list's further rows, of each rank's copy
    made: Key = .{},
    now: Sent = .{},
    version: u64 = 0, // of `now` and `rows`
    differ: u64 = 0, // rank 1: passes whose list was not rank 0's

    /// A stream's chat: the tokens of its sequence below `at`, and those of them past every list's base in the order seen.
    const Chat = struct {
        epoch: u64 = 0,
        at: usize = 0,
        has: std.DynamicBitSetUnmanaged = .{},
        far: std.ArrayList(u32) = .empty, // places
    };
    /// What a union was made of: nothing changed while it is equal.
    const Key = struct { base: u32 = 0, n: usize = 0, epochs: [max_streams]u64 = @splat(0), lens: [max_streams]usize = @splat(0) };

    /// Takes `order`.
    pub fn init(gpa: std.mem.Allocator, order: Order, arms: Arms, room: usize) !Lists {
        const mark = try gpa.alloc(u32, order.token.len);
        @memset(mark, 0);
        return .{ .gpa = gpa, .order = order, .room = room, .least = arms.least(), .most = arms.most(), .mark = mark };
    }

    pub fn deinit(l: *Lists) void {
        for (&l.chats) |*c| {
            c.has.deinit(l.gpa);
            c.far.deinit(l.gpa);
        }
        for (&l.rows) |*r| r.deinit(l.gpa);
        l.gpa.free(l.mark);
        l.order.deinit(l.gpa);
    }

    /// A prompt pass begins in the slot: another chat.
    pub fn begin(l: *Lists, slot: usize) void {
        const c = &l.chats[slot];
        l.epochs += 1;
        c.epoch = l.epochs;
        c.at = 0;
        c.has.unsetAll();
        c.far.clearRetainingCapacity();
    }

    /// The slot's chat up to `ids` (its confirmed sequence) and `pending`; images' positions (negative ids) are none.
    fn read(l: *Lists, slot: usize, ids: []const i32, pending: i64) !void {
        const c = &l.chats[slot];
        if (c.epoch == 0 or ids.len < c.at) l.begin(slot);
        if (c.has.bit_length == 0) c.has = try .initEmpty(l.gpa, l.order.token.len);
        for (ids[c.at..]) |t| try l.add(c, t);
        c.at = ids.len;
        try l.add(c, pending);
    }

    fn add(l: *Lists, c: *Chat, t: i64) !void {
        if (t < 0 or t >= l.order.token.len) return;
        const i: usize = @intCast(t);
        if (c.has.isSet(i)) return;
        if (l.order.place[i] >= l.least) try c.far.append(l.gpa, l.order.place[i]);
        c.has.set(i);
    }

    /// The streams' list over the order's first `base` tokens into `now` and `rows`.
    fn make(l: *Lists, seqs: []const std.ArrayList(i32), tokens: []const i64, q0: []const i64, slots: []const i64, base: u32) !void {
        var key: Key = .{ .base = base, .n = slots.len };
        for (tokens, q0, slots, 0..) |t, q, s, i| {
            const seq = seqs[@intCast(s)].items;
            try l.read(@intCast(s), seq[0..@min(seq.len, @as(usize, @intCast(q)))], t);
            key.epochs[i] = l.chats[@intCast(s)].epoch;
            key.lens[i] = l.chats[@intCast(s)].far.items.len;
        }
        if (std.meta.eql(key, l.made)) return;
        l.made = .{}; // (an error below leaves no list to reuse)
        l.marks += 1;
        l.version += 1;
        for (&l.rows) |*r| r.clearRetainingCapacity();
        var h: u32 = 2166136261;
        for (slots) |s| for (l.chats[@intCast(s)].far.items) |p| {
            if (p < base or l.mark[p] == l.marks) continue;
            l.mark[p] = l.marks;
            try l.rows[p % 2].append(l.gpa, @intCast(p / 2));
            h = (h ^ p) *% 16777619;
        };
        l.now = .{ .base = base, .count = @intCast(l.rows[0].items.len + l.rows[1].items.len), .hash = h };
        l.made = key;
    }

    fn fits(l: *const Lists) bool {
        return @max(l.rows[0].items.len, l.rows[1].items.len) <= l.room;
    }

    /// Rank 0: the pass's list, over the longest base its streams asked for (`sizes`); the full head where one asked
    /// for that, or where the chats hold more than the room.
    pub fn choose(l: *Lists, seqs: []const std.ArrayList(i32), tokens: []const i64, q0: []const i64, slots: []const i64, sizes: []const u32) !Sent {
        if (std.mem.min(u32, sizes) == 0) return .{};
        try l.make(seqs, tokens, q0, slots, std.mem.max(u32, sizes));
        return if (l.fits()) l.now else .{};
    }

    /// Rank 1: the list of the pass rank 0 described; false: its own differs (cut to the room, if need be).
    pub fn follow(l: *Lists, seqs: []const std.ArrayList(i32), tokens: []const i64, q0: []const i64, slots: []const i64, sent: Sent) !bool {
        if (sent.base == 0) return true;
        if (sent.base < l.least or sent.base > l.most or sent.base % size_step != 0) return error.BadFrame;
        for (slots, q0) |s, q| if (s < 0 or s >= max_streams or q < 0) return error.BadFrame;
        try l.make(seqs, tokens, q0, slots, sent.base);
        if (std.meta.eql(l.now, sent)) return true;
        l.differ += 1;
        return false;
    }

    /// Whether a list of this base holds the token for these slots (the tests' and the replay's reading of a list).
    pub fn holds(l: *const Lists, token: u32) bool {
        const p = l.order.place[token];
        if (p < l.now.base) return true;
        return std.mem.indexOfScalar(i32, l.rows[p % 2].items, @intCast(p / 2)) != null;
    }
};

/// The kit's kernels.
pub const Kernels = struct {
    copy: gpu.Function,
    x: gpu.Function,
    head5: gpu.Function,
    head10: gpu.Function,
    part: gpu.Function,
    finish: gpu.Function,

    pub fn of(ax: *const tri_aux.Aux) ?Kernels {
        return .{
            .copy = ax.short_copy orelse return null,
            .x = ax.short_x orelse return null,
            .head5 = ax.short_head5 orelse return null,
            .head10 = ax.short_head10 orelse return null,
            .part = ax.short_race_part orelse return null,
            .finish = ax.markov_race_finish_top2 orelse return null,
        };
    }
};

pub fn copyRows(t: tri.Tri, f: gpu.Function, a: tri_aux.ShortCopyArgs) !void {
    return t.runHipBlock("aux.short_copy", f, .{ tri.cdiv(@intCast(a.rows), tri_aux.short_block), 1, 1 }, tri_aux.short_block, a);
}

/// The list's kernels and buffers on this rank.
pub const Short = struct {
    lists: Lists,
    arms: Arms,
    asked: u64 = 0, // rank 0: the requests that took an arm
    rank: u32,
    k: Kernels,
    cap: usize, // a rank's longest list
    n_part: usize,
    copy: u64, // [vocab / 2] rows of tri_aux.short_row bytes
    ids: u64, // int32 [vocab / 2]: a row's token
    list: u64, // tri_aux.ShortList
    q: u64, // int8 [rows, 5120]: the head's input rows
    qs: u64, // fp32 [rows, 80]
    lg: u64, // fp32 [rows, cap]
    pv: u64,
    pi: u64,
    pr: u64,
    loaded: u64 = 0, // the version of the list on the device
    host: tri_aux.ShortList = .{},

    /// The buffers for a pass's rows at most; `lists` is taken. The copy is empty until `fill`.
    pub fn init(e: *const Engine, a: *prompt.Arena, k: Kernels, lists: Lists, arms: Arms, rank: u32) !Short {
        const half = lists.order.token.len / 2;
        const cap = arms.most() / 2 + lists.room;
        const n_part = tri.cdiv(cap, tri_aux.short_block);
        const rows = draft.max_rows + 10; // (a launch of 10 or 5 rows may run past the last)
        return .{
            .lists = lists,
            .arms = arms,
            .rank = rank,
            .k = k,
            .cap = cap,
            .n_part = n_part,
            .copy = try a.take(half * tri_aux.short_row),
            .ids = try ownIds(e, a, &lists.order, rank),
            .list = try a.take(@sizeOf(tri_aux.ShortList)),
            .q = try a.take(rows * tri_aux.short_d),
            .qs = try a.take(rows * tri_aux.short_d / tri_aux.short_group * 4),
            .lg = try a.take(rows * cap * 4),
            .pv = try a.take(max_streams * n_part * 4),
            .pi = try a.take(max_streams * n_part * 4),
            .pr = try a.take(max_streams * n_part * 4),
        };
    }

    fn ownIds(e: *const Engine, a: *prompt.Arena, o: *const Order, rank: u32) !u64 {
        const half = o.token.len / 2;
        const host = try std.heap.page_allocator.alloc(i32, half);
        defer std.heap.page_allocator.free(host);
        for (host, 0..) |*t, i| t.* = @intCast(o.token[2 * i + rank]);
        const ids = try a.take(half * 4);
        try prompt.upload(e, ids, host.ptr, half * 4);
        try e.s.synchronize(); // (the host table is freed next)
        return ids;
    }

    pub fn deinit(s: *Short) void {
        s.lists.deinit();
    }

    /// The copy from the served head: its outputs for the unit rows are its columns' weights, a rank's half each; both
    /// halves gathered, as a rank's rows are of either. 16 rows a gather (a round's head gather: what a slot holds), 64
    /// a scale group.
    pub fn fill(s: *const Short, e: *const Engine, ch: *const prompt.Chunk) !void {
        const half: usize = e.w.head.n;
        const piece = 16;
        const pieces = tri_aux.short_group / piece;
        var x = try gpu.DeviceBuffer.alloc(e.d, piece * tri_aux.short_d * 2);
        defer x.free();
        var g = try gpu.DeviceBuffer.alloc(e.d, pieces * 2 * piece * half * 4);
        defer g.free();
        errdefer e.s.synchronize() catch {}; // (nothing queued reads the two once they go)
        const unit = try std.heap.page_allocator.alloc(u16, piece * tri_aux.short_d);
        defer std.heap.page_allocator.free(unit);
        for (0..tri_aux.short_d / tri_aux.short_group) |group| {
            for (0..pieces) |p| {
                @memset(unit, 0);
                for (0..piece) |r| unit[r * tri_aux.short_d + group * tri_aux.short_group + p * piece + r] = 0x3f80; // bf16 1
                try prompt.upload(e, x.ptr, unit.ptr, unit.len * 2);
                try s.wholeRows(e, ch, x.ptr, piece, g.ptr + p * 2 * piece * half * 4);
            }
            try copyRows(e.t, s.k.copy, .{ .g = g.ptr, .ids = s.ids, .w = s.copy, .group = @intCast(group), .rows = @intCast(half), .half = @intCast(half) });
        }
        try e.s.synchronize();
    }

    /// The EXL3 head on n rows (bf16), both ranks' halves [2, n, half] into g.
    fn wholeRows(s: *const Short, e: *const Engine, ch: *const prompt.Chunk, x: u64, n: usize, g: u64) !void {
        const half: usize = e.w.head.n;
        const own = g + s.rank * n * half * 4;
        try prompt.grouped(e, ch, n, &.{e.w.head}, &.{x}, &.{tri_aux.short_d}, &.{own}, &.{half}, &.{.f32});
        try e.gatherF32(own, g, n * half, .at(.draft_markov, 0));
    }

    /// The most a copy's logits may stray from the head's, root mean square over the head's own (the int8 weights and
    /// inputs leave about 0.01).
    pub const stray_max = 0.04;

    /// At load: both launch widths' logits of the longest list against the served head's, on rows of noise. A copy that is
    /// not the head's (a kernel, a gather or an order gone wrong) ends the open here, not in slow drafts later.
    pub fn check(s: *Short, e: *const Engine, ch: *const prompt.Chunk) !f64 {
        const half: usize = e.w.head.n;
        const n = 15; // a launch of 10 rows and one of 5
        const gpa = std.heap.page_allocator;
        const noise = try gpa.alloc(u16, n * tri_aux.short_d);
        defer gpa.free(noise);
        var rng = std.Random.DefaultPrng.init(1);
        for (noise) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().floatNorm(f32))) >> 16);
        var x = try gpu.DeviceBuffer.alloc(e.d, noise.len * 2);
        defer x.free();
        var g = try gpu.DeviceBuffer.alloc(e.d, 2 * n * half * 4);
        defer g.free();
        errdefer e.s.synchronize() catch {};
        try prompt.upload(e, x.ptr, noise.ptr, noise.len * 2);
        try s.wholeRows(e, ch, x.ptr, n, g.ptr);
        // every row of the base, and the last `room` rows of the copy as a chat's tokens
        s.host = .{ .base = @intCast(s.cap - s.lists.room), .extra = @intCast(s.lists.room) };
        for (s.host.rows[0..s.lists.room], 0..) |*r, i| r.* = @intCast(half - s.lists.room + i);
        try prompt.upload(e, s.list, &s.host, @sizeOf(tri_aux.ShortList));
        try s.head(e.t, x.ptr, n);
        try e.s.synchronize();
        const want = try gpa.alloc(f32, 2 * n * half);
        defer gpa.free(want);
        const got = try gpa.alloc(f32, n * s.cap);
        defer gpa.free(got);
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(want), g.ptr);
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(got), s.lg);
        var err2: f64 = 0;
        var all2: f64 = 0;
        for (0..n) |r| for (0..s.cap) |i| {
            const row: usize = if (i < s.cap - s.lists.room) i else @intCast(s.host.rows[i - (s.cap - s.lists.room)]);
            const t = s.lists.order.token[2 * row + s.rank];
            const w: f64 = want[(t / half * n + r) * half + t % half];
            const d = got[r * s.cap + i] - w;
            err2 += d * d;
            all2 += w * w;
        };
        const stray = @sqrt(err2 / all2);
        if (!(stray <= stray_max)) {
            std.log.err("dsv41: TF_DS_DRAFT_VOCAB: the int8 copy's logits stray {d:.4} from the head's (at most {d})", .{ stray, stray_max });
            return error.DraftVocabCopy;
        }
        return stray;
    }

    /// The pass's list onto the device, when it is another than the last pass's (before its graph).
    pub fn load(s: *Short, e: *const Engine) !void {
        const own = s.lists.rows[s.rank].items;
        if (s.loaded == s.lists.version) return;
        const n = @min(own.len, s.lists.room); // (more only on a rank 1 whose list is not rank 0's)
        s.host.base = @intCast(s.lists.now.base / 2);
        s.host.extra = @intCast(n);
        @memcpy(s.host.rows[0..n], own[0..n]);
        try prompt.upload(e, s.list, &s.host, 16 + n * 4);
        s.loaded = s.lists.version;
    }

    /// The copy's first bytes: what the head reads first (a prefetch's range).
    pub fn first(s: *const Short) [2]u64 {
        return .{ s.copy, @as(u64, s.arms.least() / 2) * tri_aux.short_row };
    }

    /// The list's logits of n rows x (bf16 [n, 5120], normed) into lg.
    pub fn head(s: *const Short, t: tri.Tri, x: u64, n: usize) !void {
        try t.runHipBlock("aux.short_x", s.k.x, .{ @intCast(n), 1, 1 }, tri_aux.short_x_block, tri_aux.ShortXArgs{ .x = x, .q = s.q, .qs = s.qs, .n_rows = @intCast(n) });
        const grid: [3]u32 = .{ tri.cdiv(s.cap, tri_aux.short_head_tokens), 1, 1 };
        var r: usize = 0;
        while (r < n) {
            const ten = n - r > 5;
            const a: tri_aux.ShortHeadArgs = .{ .list = s.list, .w = s.copy, .x = s.q + r * tri_aux.short_d, .xs = s.qs + r * (tri_aux.short_d / tri_aux.short_group) * 4, .out = s.lg + r * s.cap * 4, .o_row = @intCast(s.cap) };
            if (ten) try t.runHipBlock("aux.short_head10", s.k.head10, grid, tri_aux.short_block, a) else try t.runHipBlock("aux.short_head5", s.k.head5, grid, tri_aux.short_block, a);
            r += if (ten) 10 else 5;
        }
    }

    /// Markov.steps on the list: each step a race of its entries (keys of inv_t 0: the best score), the ranks' bests
    /// gathered, the pick, and with `margin` the draft's lead over the list's runner-up.
    pub fn steps(s: *const Short, t: tri.Tri, mk: *const tri_markov.Markov, keys: u64, send: u64, out: u64, ts: usize, n: usize, block: usize, count: usize, gather: tri_markov.Gather, margin: ?tri_markov.RaceMargin) !void {
        for (0..count) |i| {
            try t.runHipBlock("aux.short_race_part", s.k.part, .{ @intCast(s.n_part), @intCast(n), 1 }, tri_aux.short_block, tri_aux.ShortRaceArgs{
                .lg = s.lg + i * s.cap * 4,         .tok = out + 8 * i,        .keys = keys,          .head = mk.head,
                .emb = mk.emb,                      .list = s.list,            .ids = s.ids,          .pv = s.pv,
                .pi = s.pi,                         .pr = s.pr,                .l_row = @intCast(block * s.cap),
                .t_stride = @intCast(ts),           .n_rows = @intCast(n),     .n_part = @intCast(s.n_part),
                .step = @intCast(i),
            });
            var a = std.mem.zeroes(tri_aux.MarkovRaceTop2Args); // (the finish reads the tiles' bests alone)
            a.p.a.send = send;
            a.p.a.n_rows = @intCast(n);
            a.p.pv = s.pv;
            a.p.pi = s.pi;
            a.p.n_part = @intCast(s.n_part);
            a.pr = s.pr;
            try t.runHipBlock("aux.markov_race_finish_top2", s.k.finish, .{ @intCast(n), 1, 1 }, tri_aux.markov_race_finish_block, a);
            const g = try gather.run(gather.ctx, send, n, i);
            try mk.pick(t, g, mk.world, out, ts, n, i);
            if (margin) |f| try tri_markov.raceMargin(t, f, g, mk.world, n, count, i);
        }
    }
};

// -- host tests ------------------------------------------------------------------------------------------------------

const testing = std.testing;

/// An order of `vocab` tokens as its file: every third id first, from the top.
fn testOrder(gpa: std.mem.Allocator, vocab: usize, sizes: []const u8) !Order {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    try text.appendSlice(gpa, "# a synthetic order\n");
    var t = vocab;
    while (t >= 3) : (t -= 3) {
        var b: [16]u8 = undefined;
        try text.appendSlice(gpa, try std.fmt.bufPrint(&b, "{d}\n", .{t - 1}));
    }
    return Order.parse(gpa, vocab, text.items, (try Arms.parse(sizes)).?);
}

/// The model's vocabulary, with lists of `sizes` and `room` further tokens a rank.
fn testLists(sizes: []const u8, room: usize) !Lists {
    const arms = (try Arms.parse(sizes)).?;
    return Lists.init(testing.allocator, try testOrder(testing.allocator, 129280, sizes), arms, room);
}

test "TF_DS_DRAFT_VOCAB: a size or a list of them, taken in turn; without one above 0 it is off" {
    try testing.expect(try Arms.parse(null) == null);
    try testing.expect(try Arms.parse("0") == null);
    try testing.expect(try Arms.parse("0,0") == null);
    const one = (try Arms.parse("24576")).?;
    for (0..3) |i| try testing.expectEqual(@as(u32, 24576), one.of(i));
    const a = (try Arms.parse("0,24576,8192")).?;
    for ([_]u32{ 0, 24576, 8192, 0, 24576 }, 0..) |want, i| try testing.expectEqual(want, a.of(i));
    try testing.expectEqual(@as(u32, 24576), a.most());
    try testing.expectEqual(@as(u32, 8192), a.least());
    for ([_][]const u8{ "", "1", "24577", "4032", "65600", "24576,", "x", "-64", "24576;0", "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,64000" }) |bad| try testing.expectError(error.BadSetting, Arms.parse(bad));
}

test "an order: the tokenizer's added tokens in every list, the file's next, every token once, the ranks' shares equal" {
    const gpa = testing.allocator;
    var o = try testOrder(gpa, 129280, "24576");
    defer o.deinit(gpa);
    // begin and end of text, the turns, thinking and tool-call marks
    for ([_]u32{ 0, 1, 2, 128000, 128806, 128814, 128821, 128822, 128825, 129279 }) |t| try testing.expect(o.place[t] < least_size);
    for (o.token, 0..) |t, p| try testing.expectEqual(@as(u32, @intCast(p)), o.place[t]);
    // the file's order past them: its first id that is not an added token
    try testing.expectEqual(@as(u32, 127998), o.token[3 + 1280]);
    try testing.expectEqual(@as(u32, 127995), o.token[3 + 1281]);
    // another setting is another hash, also with the same longest list; the same one is the same
    for ([_][]const u8{ "8192", "4096,24576", "0,24576", "24576,0", "24576,24576" }) |sizes| {
        var p = try testOrder(gpa, 129280, sizes);
        defer p.deinit(gpa);
        try testing.expect(o.hash != p.hash and o.hash != 0 and p.hash != 0);
        try testing.expectEqualSlices(u32, o.token, p.token);
        var q = try testOrder(gpa, 129280, sizes);
        defer q.deinit(gpa);
        try testing.expectEqual(p.hash, q.hash);
    }
    // refused: a token twice, past the vocabulary, no number, too few
    for ([_][]const u8{ "5\n6\n5\n", "129280\n", "five\n", "7 8 9 # 10\n" }) |bad| try testing.expectError(error.BadDraftVocab, Order.parse(gpa, 129280, bad, (try Arms.parse("4096")).?));
}

test "an order's file names as many tokens as the longest list takes, the added tokens not counted" {
    const gpa = testing.allocator;
    const arms = (try Arms.parse("0,4096")).?;
    for ([_]struct { u32, u32, bool }{
        .{ 3, 3 + 4096, true }, // ids from, to
        .{ 3, 3 + 4095, false },
        .{ 0, 4096, false }, // three of them are in every list anyway
        .{ 0, 3 + 4096, true },
    }) |c| {
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(gpa);
        for (c[0]..c[1]) |t| {
            var b: [16]u8 = undefined;
            try text.appendSlice(gpa, try std.fmt.bufPrint(&b, "{d}\n", .{t}));
        }
        if (Order.parse(gpa, 129280, text.items, arms)) |order| {
            var o = order;
            defer o.deinit(gpa);
            try testing.expect(c[2]);
        } else |err| {
            try testing.expectEqual(error.BadDraftVocab, err);
            try testing.expect(!c[2]);
        }
    }
}

test "a pass's list: the base and its chats' confirmed tokens, no rejected drafts, no pictures; the same on both ranks" {
    const gpa = testing.allocator;
    var ranks = [2]Lists{ try testLists("4096", 64), try testLists("4096", 64) };
    defer for (&ranks) |*l| l.deinit();
    const o = &ranks[0].order;
    var seqs: [max_streams]std.ArrayList(i32) = @splat(.empty);
    defer for (&seqs) |*q| q.deinit(gpa);
    // places far past the base, both parities; -1: a picture's positions
    const far = [_]i32{ @intCast(o.token[90_000]), @intCast(o.token[90_001]), @intCast(o.token[100_004]), @intCast(o.token[70_003]) };
    try seqs[2].appendSlice(gpa, &.{ far[0], -1, -1, far[1], 5, far[0] });
    for (&ranks) |*l| l.begin(2);
    var sent = try ranks[0].choose(&seqs, &.{far[2]}, &.{6}, &.{2}, &.{4096});
    try testing.expect(try ranks[1].follow(&seqs, &.{far[2]}, &.{6}, &.{2}, sent));
    for (&ranks) |*l| {
        for (far[0..3]) |t| try testing.expect(l.holds(@intCast(t)));
        try testing.expect(!l.holds(@intCast(far[3])) and !l.holds(o.token[4096 + 77]));
        try testing.expect(l.holds(o.token[4095]) and l.holds(128814));
    }
    // each rank's rows are of its own places
    try testing.expect(std.mem.indexOfScalar(i32, ranks[0].rows[0].items, 45_000) != null and std.mem.indexOfScalar(i32, ranks[0].rows[1].items, 45_000) != null);
    // a round later: the pending token confirmed, a drafted token rejected (it lies past the pass's position)
    try seqs[2].appendSlice(gpa, &.{ far[2], far[3] });
    const version = ranks[0].version;
    sent = try ranks[0].choose(&seqs, &.{5}, &.{7}, &.{2}, &.{4096});
    try testing.expectEqual(version, ranks[0].version); // nothing new: the device's list stays
    try testing.expect(try ranks[1].follow(&seqs, &.{5}, &.{7}, &.{2}, sent));
    try testing.expect(!ranks[0].holds(@intCast(far[3])));
    // the slot's next request (its last one ended or cancelled): none of the old chat
    seqs[2].clearRetainingCapacity();
    try seqs[2].appendSlice(gpa, &.{ 7, far[3] });
    for (&ranks) |*l| l.begin(2);
    sent = try ranks[0].choose(&seqs, &.{9}, &.{2}, &.{2}, &.{4096});
    try testing.expect(try ranks[1].follow(&seqs, &.{9}, &.{2}, &.{2}, sent));
    for (&ranks) |*l| try testing.expect(l.holds(@intCast(far[3])) and !l.holds(@intCast(far[0])));
}

test "streams with other chats share a pass: the union of their tokens, each once, over the longest base" {
    const gpa = testing.allocator;
    var ranks = [2]Lists{ try testLists("4096,8192,0", 64), try testLists("4096,8192,0", 64) };
    defer for (&ranks) |*l| l.deinit();
    const o = &ranks[0].order;
    var seqs: [max_streams]std.ArrayList(i32) = @splat(.empty);
    defer for (&seqs) |*q| q.deinit(gpa);
    const at = struct {
        fn at(x: *const Order, p: usize) i32 {
            return @intCast(x.token[p]);
        }
    }.at;
    try seqs[0].appendSlice(gpa, &.{ at(o, 5000), at(o, 50_000), at(o, 50_001) });
    try seqs[1].appendSlice(gpa, &.{ at(o, 50_001), at(o, 60_000) });
    try seqs[3].appendSlice(gpa, &.{ at(o, 6000), at(o, 60_002) });
    // place 5000 is a chat's own token at base 4096 and in the base at 8192
    var s = try ranks[0].choose(&seqs, &.{ 1, 1, 1 }, &.{ 3, 2, 2 }, &.{ 0, 1, 3 }, &.{ 4096, 8192, 4096 });
    try testing.expectEqual(@as(u32, 8192), s.base);
    try testing.expectEqual(@as(u32, 4), s.count);
    try testing.expect(try ranks[1].follow(&seqs, &.{ 1, 1, 1 }, &.{ 3, 2, 2 }, &.{ 0, 1, 3 }, s));
    s = try ranks[0].choose(&seqs, &.{1}, &.{3}, &.{0}, &.{4096}); // alone again
    try testing.expectEqual(Sent{ .base = 4096, .count = 3, .hash = s.hash }, s);
    try testing.expect(try ranks[1].follow(&seqs, &.{1}, &.{3}, &.{0}, s));
    try testing.expect(!ranks[0].holds(@intCast(at(o, 60_000))));
    // a stream that asked for the full head takes the pass there
    s = try ranks[0].choose(&seqs, &.{ 1, 1 }, &.{ 3, 2 }, &.{ 0, 1 }, &.{ 4096, 0 });
    try testing.expectEqual(Sent{}, s);
    try testing.expect(try ranks[1].follow(&seqs, &.{ 1, 1 }, &.{ 3, 2 }, &.{ 0, 1 }, s));
    // sizes no rank has room for are no frame
    for ([_]u32{ 64, 4097, 16384 }) |base| try testing.expectError(error.BadFrame, ranks[1].follow(&seqs, &.{1}, &.{3}, &.{0}, .{ .base = base }));
}

test "a chat with more tokens than the room takes the full head from then on; the next chat its list again" {
    const gpa = testing.allocator;
    var l = try testLists("4096", 8);
    defer l.deinit();
    var seqs: [max_streams]std.ArrayList(i32) = @splat(.empty);
    defer for (&seqs) |*q| q.deinit(gpa);
    // even places alone: one rank's room fills while the other's is empty
    for (0..8) |i| try seqs[0].append(gpa, @intCast(l.order.token[80_000 + 2 * i]));
    try testing.expectEqual(@as(u32, 8), (try l.choose(&seqs, &.{1}, &.{8}, &.{0}, &.{4096})).count);
    try seqs[0].append(gpa, @intCast(l.order.token[90_000]));
    for (0..2) |_| try testing.expectEqual(Sent{}, try l.choose(&seqs, &.{1}, &.{9}, &.{0}, &.{4096}));
    // beside another stream too: its pass is shared
    try seqs[1].append(gpa, 2);
    try testing.expectEqual(Sent{}, try l.choose(&seqs, &.{ 1, 1 }, &.{ 9, 1 }, &.{ 0, 1 }, &.{ 4096, 4096 }));
    try testing.expectEqual(@as(u32, 4096), (try l.choose(&seqs, &.{1}, &.{1}, &.{1}, &.{4096})).base);
    seqs[0].clearRetainingCapacity();
    try seqs[0].append(gpa, 2);
    l.begin(0);
    try testing.expectEqual(@as(u32, 4096), (try l.choose(&seqs, &.{1}, &.{1}, &.{0}, &.{4096})).base);
}

test "a rank 1 with another list says so and keeps a list within its room" {
    const gpa = testing.allocator;
    var l = try testLists("4096", 4);
    defer l.deinit();
    var seqs: [max_streams]std.ArrayList(i32) = @splat(.empty);
    defer for (&seqs) |*q| q.deinit(gpa);
    for (0..9) |i| try seqs[0].append(gpa, @intCast(l.order.token[80_000 + i]));
    try testing.expect(!try l.follow(&seqs, &.{1}, &.{9}, &.{0}, .{ .base = 4096, .count = 1, .hash = 7 }));
    try testing.expectEqual(@as(u64, 1), l.differ);
    try testing.expect(l.now.base == 4096 and l.rows[0].items.len == 5); // Short.load cuts it at the room
}

test "a listed pass launches the input rows, the heads by tens and fives, and a race, a finish, a pick and a margin a step" {
    var log: tri.Log = .{ .gpa = testing.allocator };
    defer log.deinit();
    const t: tri.Tri = .{ .log = &log };
    var s: Short = undefined;
    s.cap = 24576 / 2 + tri_aux.short_room;
    s.n_part = tri.cdiv(s.cap, tri_aux.short_block);
    inline for (.{ "copy", "ids", "list", "q", "qs", "lg", "pv", "pi", "pr" }, 1..) |f, i| @field(s, f) = i << 32;
    try s.head(t, 0x500, 12);
    const want = [_][]const u8{ "aux.short_x", "aux.short_head10", "aux.short_head5" };
    for (want, log.items.items) |w, got| try testing.expectEqualStrings(w, got.name);
    try testing.expectEqual(@as(usize, 3), log.items.items.len);
    try testing.expectEqual([3]u32{ 12, 1, 1 }, log.items.items[0].grid);
    try testing.expectEqual([3]u32{ 512, 1, 1 }, log.items.items[1].grid); // 16,384 entries, 32 a workgroup
    const five = log.hipArgs(tri_aux.ShortHeadArgs, 2);
    try testing.expectEqual(s.q + 10 * 5120, five.x);
    try testing.expectEqual(s.qs + 10 * 320, five.xs);
    try testing.expectEqual(s.lg + 10 * s.cap * 4, five.out);
    // the steps: the draws keyed by the pass's step, each step's previous token the last pick
    const cfg = try @import("config.zig").parse(testing.allocator, @import("config.zig").test_config, @constCast(&@as(@import("config.zig").Why, .{})));
    const mk = try tri_markov.Markov.init(cfg, .{ .rank = 1, .world = 2 }, 0xa0_0000, 0xb0_0000, 0);
    const Ranks = struct {
        fn run(_: *anyopaque, _: u64, rows: usize, _: usize) anyerror!u64 {
            try testing.expectEqual(@as(usize, 2), rows);
            return 0xc0_0000;
        }
    };
    var ctx: u8 = 0;
    const top: tri_markov.RaceMargin = .{ .race = undefined, .part = undefined, .finish = undefined, .margin = undefined, .pr = 0, .out = 0xd0_0000 };
    for ([_]?tri_markov.RaceMargin{ top, null }) |margin| {
        const at = log.items.items.len;
        try s.steps(t, &mk, 0xe0_0000, 0xf0_0000, 0x10_0000, 4, 2, 5, 3, .{ .ctx = &ctx, .run = Ranks.run }, margin);
        const per: usize = if (margin == null) 3 else 4;
        try testing.expectEqual(at + 3 * per, log.items.items.len);
        for (0..3) |i| {
            const names = [_][]const u8{ "aux.short_race_part", "aux.markov_race_finish_top2", "_pick", "aux.markov_margin" };
            for (names[0..per], log.items.items[at + i * per ..][0..per]) |w, got| try testing.expectEqualStrings(w, got.name);
            const a = log.hipArgs(tri_aux.ShortRaceArgs, at + i * per);
            try testing.expectEqual(@as(i32, @intCast(i)), a.step);
            try testing.expectEqual(0x10_0000 + 8 * i, a.tok);
            try testing.expectEqual(s.lg + i * s.cap * 4, a.lg);
            try testing.expectEqual(@as(i64, @intCast(5 * s.cap)), a.l_row);
            try testing.expectEqual([3]u32{ 64, 2, 1 }, log.items.items[at + i * per].grid);
        }
    }
}
