//! Copy proposals from a stream's own context (Python SuffixLookupProposer) behind a small proposer interface.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// What the round loop asks of a proposer: a copied continuation, its evidence, and how it fared.
pub const Proposer = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        propose: *const fn (ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32,
        last_match: *const fn (ptr: *anyopaque) i64,
        observe: ?*const fn (ptr: *anyopaque, proposed: i64, accepted: i64) void = null,
        past: ?*const fn (ptr: *anyopaque, context: []const u32, drafts: []const u32, max: usize) anyerror!Past = null,
    };

    /// The text that followed an earlier occurrence of the newest tokens, and how many of them it matched.
    pub const Past = struct { tokens: []const u32 = &.{}, match: u32 = 0 };

    /// Tokens valid until the next `propose`.
    pub fn propose(p: Proposer, context: []const u32, max_draft: i64) ![]const u32 {
        return p.vtable.propose(p.ptr, context, max_draft);
    }

    /// The continuation of `context` followed by `drafts` (not in the index: nothing committed them), up to `max` tokens,
    /// valid until the next call. A lookup only: no proposal counted, no silence.
    pub fn past(p: Proposer, context: []const u32, drafts: []const u32, max: usize) !Past {
        const f = p.vtable.past orelse return .{};
        return f(p.ptr, context, drafts, max);
    }

    pub fn lastMatch(p: Proposer) i64 {
        return p.vtable.last_match(p.ptr);
    }

    pub fn observe(p: Proposer, proposed: i64, accepted: i64) void {
        if (p.vtable.observe) |f| f(p.ptr, proposed, accepted);
    }
};

/// Two texts read as one.
const Joined = struct {
    a: []const u32,
    b: []const u32,

    fn len(t: Joined) usize {
        return t.a.len + t.b.len;
    }

    fn at(t: Joined, i: usize) u32 {
        return if (i < t.a.len) t.a[i] else t.b[i - t.a.len];
    }

    /// How many tokens before `end` equal the text's last ones, up to `limit`.
    fn match(t: Joined, end: usize, limit: usize) usize {
        var n: usize = 0;
        while (n < @min(limit, end) and t.at(end - 1 - n) == t.at(t.len() - 1 - n)) n += 1;
        return n;
    }
};

pub const max_ngram = 8;
const Key = [max_ngram]u32;

pub const Params = struct {
    ngram: usize = 3,
    min_match: i64 = 6,
    max_extension: i64 = 64,
    silence_rounds: i64 = 16,
    window: usize = 4,
    confident_match: i64 = 24,
};

/// Continuations backed by enough matching context; silent for a while after a run of rejected proposals.
pub const SuffixLookup = struct {
    gpa: Allocator,
    params: Params,
    index: std.AutoHashMapUnmanaged(Key, std.ArrayList(u32)) = .empty,
    indexed: usize = 0,
    last_key: Key = undefined,
    recent: std.ArrayList(i64) = .empty,
    silent_for: i64 = 0,
    out: std.ArrayList(u32) = .empty,
    proposals: i64 = 0,
    proposed_tokens: i64 = 0,
    judged_tokens: i64 = 0,
    accepted_tokens: i64 = 0,
    silenced_rounds: i64 = 0,
    last_match: i64 = 0,
    last_confident: bool = false,

    pub fn init(gpa: Allocator, params: Params) !SuffixLookup {
        if (params.ngram < 1 or params.ngram > max_ngram) return error.BadNgram;
        if (params.min_match < @as(i64, @intCast(params.ngram))) return error.MinMatchBelowNgram;
        var p = params;
        p.window = @max(1, p.window);
        return .{ .gpa = gpa, .params = p };
    }

    pub fn deinit(s: *SuffixLookup) void {
        s.clearIndex();
        s.index.deinit(s.gpa);
        s.recent.deinit(s.gpa);
        s.out.deinit(s.gpa);
    }

    pub fn proposer(s: *SuffixLookup) Proposer {
        return .{ .ptr = s, .vtable = &vtable };
    }

    pub const vtable: Proposer.VTable = .{ .propose = proposeFn, .last_match = lastMatchFn, .observe = observeFn, .past = pastFn };

    fn proposeFn(ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.propose(context, max_draft);
    }

    fn lastMatchFn(ptr: *anyopaque) i64 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.last_match;
    }

    fn observeFn(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        s.observe(proposed, accepted) catch {};
    }

    fn pastFn(ptr: *anyopaque, context: []const u32, drafts: []const u32, max: usize) anyerror!Proposer.Past {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.past(context, drafts, max);
    }

    fn clearIndex(s: *SuffixLookup) void {
        var it = s.index.valueIterator();
        while (it.next()) |list| list.deinit(s.gpa);
        s.index.clearRetainingCapacity();
    }

    fn keyAt(s: *const SuffixLookup, context: []const u32, end: usize) Key {
        var key: Key = @splat(0xFFFF_FFFF);
        const n = s.params.ngram;
        @memcpy(key[0..n], context[end - n .. end]);
        return key;
    }

    fn extend(s: *SuffixLookup, context: []const u32) !void {
        const n = s.params.ngram;
        var position = @max(s.indexed, n - 1);
        while (position < context.len) : (position += 1) {
            const got = try s.index.getOrPut(s.gpa, s.keyAt(context, position + 1));
            if (!got.found_existing) got.value_ptr.* = .empty;
            try got.value_ptr.append(s.gpa, @intCast(position));
        }
        s.indexed = context.len;
    }

    /// The index over exactly `context` (at least ngram tokens).
    fn sync(s: *SuffixLookup, context: []const u32) !void {
        // the context changed underneath the index (a new request): rebuild it
        const changed = s.indexed > context.len or (s.indexed != 0 and !std.mem.eql(u32, &s.keyAt(context, s.indexed), &s.last_key));
        if (changed) {
            s.clearIndex();
            s.indexed = 0;
        }
        try s.extend(context);
        s.last_key = s.keyAt(context, s.indexed);
    }

    /// `propose`'s search (the longest match, the latest of equals) from the end of `context` followed by `drafts`. Those
    /// stay out of the index, which the next round's context would otherwise find changed and rebuild whole.
    pub fn past(s: *SuffixLookup, context: []const u32, drafts: []const u32, max: usize) !Proposer.Past {
        const n = s.params.ngram;
        if (max == 0 or drafts.len < n or context.len < n + 1) return .{};
        try s.sync(context);
        const text: Joined = .{ .a = context, .b = drafts };
        const limit: usize = @intCast(s.params.max_extension);
        var best_end: usize = 0;
        var best_len: usize = 0;
        // ends inside the drafts (a short period), then the indexed ones, each from the latest
        var end = text.len() - 1;
        while (end > context.len and best_len < limit) : (end -= 1) {
            const length = text.match(end, limit);
            if (length > best_len) {
                best_len = length;
                best_end = end;
            }
        }
        const positions: []const u32 = if (s.index.get(s.keyAt(drafts, drafts.len))) |list| list.items else &.{};
        var i = positions.len;
        while (i > 0 and best_len < limit) {
            i -= 1;
            const length = text.match(positions[i] + 1, limit);
            if (length > best_len) {
                best_len = length;
                best_end = positions[i] + 1;
            }
        }
        if (best_len < n) return .{};
        s.out.clearRetainingCapacity();
        for (best_end..@min(text.len(), best_end + max)) |k| try s.out.append(s.gpa, text.at(k));
        return .{ .tokens = s.out.items, .match = @intCast(best_len) };
    }

    fn matchLength(s: *const SuffixLookup, context: []const u32, end: usize) i64 {
        const len: i64 = @intCast(context.len);
        const e: i64 = @intCast(end);
        var length: i64 = 0;
        const limit = @min(s.params.max_extension, e);
        while (length < limit and context[@intCast(e - 1 - length)] == context[@intCast(len - 1 - length)]) {
            length += 1;
            if (len - 1 - length < 0) break;
        }
        return length;
    }

    /// Python `propose`: the copied continuation (owned by the proposer until the next call), or empty.
    pub fn propose(s: *SuffixLookup, context: []const u32, max_draft: i64) ![]const u32 {
        const n = s.params.ngram;
        s.out.clearRetainingCapacity();
        if (max_draft <= 0 or context.len < n + 1) return s.out.items;
        if (s.silent_for > 0) {
            s.silent_for -= 1;
            s.silenced_rounds += 1;
            return s.out.items;
        }
        try s.sync(context);
        const positions = (s.index.get(s.keyAt(context, context.len)) orelse return s.out.items).items;
        if (positions.len == 0) return s.out.items;
        var best_end: i64 = -1;
        var best_len: i64 = 0;
        var i = positions.len;
        while (i > 0) {
            i -= 1;
            const end = positions[i] + 1;
            if (end >= context.len) continue;
            const length = s.matchLength(context, end);
            if (length > best_len) {
                best_len = length;
                best_end = end;
                if (length >= s.params.max_extension) break;
            }
        }
        s.last_confident = false;
        s.last_match = best_len;
        if (best_end < 0 or best_len < s.params.min_match) return s.out.items;
        s.last_confident = best_len >= s.params.confident_match;
        const from: usize = @intCast(best_end);
        const to = @min(context.len, from + @as(usize, @intCast(max_draft)));
        try s.out.appendSlice(s.gpa, context[from..to]);
        if (s.out.items.len > 0) {
            s.proposals += 1;
            s.proposed_tokens += @intCast(s.out.items.len);
        }
        return s.out.items;
    }

    pub fn observe(s: *SuffixLookup, proposed: i64, accepted: i64) !void {
        s.judged_tokens += proposed;
        s.accepted_tokens += accepted;
        if (proposed <= 0) return;
        try s.recent.append(s.gpa, accepted);
        if (s.recent.items.len > s.params.window) {
            const drop = s.recent.items.len - s.params.window;
            std.mem.copyForwards(i64, s.recent.items, s.recent.items[drop..]);
            s.recent.shrinkRetainingCapacity(s.params.window);
        }
        if (s.recent.items.len >= s.params.window and std.mem.max(i64, s.recent.items) == 0) {
            s.silent_for = s.params.silence_rounds;
            s.recent.clearRetainingCapacity();
        }
    }
};

test "suffix lookup copies the continuation after a repeated n-gram" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 2, .min_match = 2 });
    defer s.deinit();
    const ctx = [_]u32{ 1, 2, 3, 4, 5, 9, 1, 2, 3 };
    const got = try s.propose(&ctx, 3);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5, 9 }, got);
    try std.testing.expectEqual(@as(i64, 3), s.last_match);
}

test "past: the search of propose over the context and the drafts as one text, the index left on the context" {
    const gpa = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(11);
    const rnd = prng.random();
    var s = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer s.deinit();
    var text: std.ArrayList(u32) = .empty;
    defer text.deinit(gpa);
    var found: usize = 0;
    var inside: usize = 0; // sources that end inside the drafts
    for (0..600) |round| {
        // new tokens, spans of the text again, and short periods
        const n = 1 + rnd.uintLessThan(usize, 12);
        const from = if (text.items.len > 80 and round % 3 != 0) rnd.uintLessThan(usize, text.items.len - 40) else null;
        const period = 1 + rnd.uintLessThan(usize, 3);
        for (0..n) |k| {
            const t = if (from) |f| text.items[f + k] else if (round % 6 == 0 and text.items.len >= period) text.items[text.items.len - period] else rnd.uintLessThan(u32, 9);
            try text.append(gpa, t);
        }
        if (text.items.len < 16) continue;
        const cut = text.items.len - 5;
        const got = try s.past(text.items[0..cut], text.items[cut..], 5);
        try std.testing.expectEqual(cut, s.indexed);
        // the definition: every end before the last, the latest of the longest
        const joined: Joined = .{ .a = text.items, .b = &.{} };
        var best: usize = 0;
        var end: usize = 0;
        for (1..text.items.len) |e| {
            const m = joined.match(e, 64);
            if (m >= best) {
                best = m;
                end = e;
            }
        }
        if (best < 3) {
            try std.testing.expectEqual(@as(u32, 0), got.match);
            continue;
        }
        found += 1;
        inside += @intFromBool(end > cut);
        try std.testing.expectEqual(best, got.match);
        try std.testing.expectEqualSlices(u32, text.items[end..@min(text.items.len, end + 5)], got.tokens);
        // propose over the same text finds the same source, and its counters are its own
        var whole = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        defer whole.deinit();
        const same = try whole.propose(text.items, 5);
        if (best >= 4) try std.testing.expectEqualSlices(u32, same, got.tokens);
    }
    try std.testing.expect(found > 300 and inside > 10);
    try std.testing.expectEqual(@as(i64, 0), s.proposals);
}
