//! A host-only test backend whose tokens depend on all fed history, so a rollback or position mistake changes them.
const std = @import("std");
const Allocator = std.mem.Allocator;
const be = @import("backend.zig");
const Stream = @import("stream.zig").Stream;
const Sampling = @import("sampling.zig").Sampling;
const keyBits = @import("sampling.zig").keyBits;
const accept = @import("accept.zig");

pub const vocab = 97;

/// The fake target's draw after `history` at `position` (keyed noise when sampled).
pub fn next(history: []const u32, s: ?Sampling, position: u64) u32 {
    var sum: u64 = 0;
    for (history) |t| sum +%= t;
    var token = (sum *% 7 +% history.len *% 3) % vocab;
    if (s) |st| token = (token + keyBits(st.seed, position, 0) % 5) % vocab;
    return @intCast(token);
}

const Lane = struct {
    history: std.ArrayList(u32) = .empty, // the stream's cache: prompt and fed tokens
    held: std.ArrayList(u32) = .empty, // drafts for the next round
    base: usize = 0, // the history length before the last verify
    rows: std.ArrayList(u32) = .empty, // the last verify's row tokens
    filled: ?usize = null, // a sliced prompt pass's chunks so far (null: no pass paused)
};

pub const Fake = struct {
    gpa: Allocator,
    lanes: std.AutoHashMapUnmanaged(*Stream, Lane) = .empty,
    drawn: std.ArrayList(u32) = .empty, // handle -> token
    rounds: u64 = 0,
    // Host test observations; this fake does not model HIP absorption or transport.
    positive_depth_requests: u64 = 0,
    zero_depth_requests: u64 = 0,
    max_draft_depth: u32 = 0,
    max_verify_streams: usize = 0,
    max_verify_rows: usize = 0,
    verified_rows: usize = 0,
    released_rows: usize = 0, // the cache rows of the last stream released
    cycle_after: ?usize = null,
    probe_prompt: usize = 0,
    pattern: []const u32 = &.{ 11, 12, 13 },
    answer_cycles: bool = false,
    prefill_chunks: usize = 0,
    prefill_count: usize = 0,
    prefill_hook: ?*const fn (ctx: *anyopaque, s: *Stream, chunk: usize) void = null,
    prefill_hook_ctx: ?*anyopaque = null,
    refuse_sampled: bool = false, // prefill refuses a sampled stream with error.SamplingRefused
    refuse_full: usize = 0, // prefill refuses this many times with error.ContextFull while another lane is live
    refuse_hook: ?*const fn (ctx: *anyopaque, s: *Stream) void = null, // called as it refuses one for room
    lose_kept: usize = 0, // prefill refuses this many passes that would resume a kept state, while another lane is live,
    // with error.KeptStateLost (a cut-in whose state went at its placement; a family refuses it before any frame)
    slice_chunks: usize = 0, // prefill_slice reads this many chunks a call short of a whole pass (0: all)
    uneven_chances: bool = false, // the head gives its drafts' chances, uneven by position (false: it has none)
    wrong_every: u64 = 0, // the head's drafts are wrong at multiples of this position only (0: one in five)
    cycle_noise: bool = false, // a sampled stream leaves the cycle at some positions, by its key; its head drafts on along it
    chance: ?*const fn (ctx: *anyopaque, s: *Stream, out: []f64) void = null, // the head's chances, a test's own
    chance_ctx: ?*anyopaque = null,
    capture_rounds: bool = false, // every round captures a graph
    fail_round: std.atomic.Value(bool) = .init(false), // set (any thread): the next round fails with error.RoundFailed
    head_list: ?*const fn (token: u32) bool = null, // the head drafts these tokens only (null: any)

    pub fn deinit(x: *Fake) void {
        var it = x.lanes.valueIterator();
        while (it.next()) |l| freeLane(x.gpa, l);
        x.lanes.deinit(x.gpa);
        x.drawn.deinit(x.gpa);
    }

    fn freeLane(gpa: Allocator, l: *Lane) void {
        l.history.deinit(gpa);
        l.held.deinit(gpa);
        l.rows.deinit(gpa);
    }

    pub fn backend(x: *Fake) be.Backend {
        return .{ .ptr = x, .vtable = &.{ .prefill = prefill, .prefill_slice = prefillSlice, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .probabilities = probabilities, .held = held, .captured = captured, .release = release } };
    }

    fn self(ptr: *anyopaque) *Fake {
        return @ptrCast(@alignCast(ptr));
    }

    fn lane(x: *Fake, s: *Stream) *Lane {
        return x.lanes.getPtr(s).?;
    }

    fn draw(x: *Fake, l: *Lane, s: *Stream, position: u64) !u64 {
        if (position != l.history.items.len) return error.PositionMismatch;
        try x.drawn.append(x.gpa, x.targetNext(l.history.items, s.sampling, position));
        return x.drawn.items.len - 1;
    }

    fn targetNext(x: *Fake, history: []const u32, sampling: ?Sampling, position: u64) u32 {
        if (x.cycle_after) |start| if (history.len >= x.probe_prompt) {
            const reply = history[x.probe_prompt..];
            if (std.mem.indexOfScalar(u32, reply, 91)) |close| {
                if (reply.len == close + 1) return 92;
                const after = reply.len - close - 2;
                if (x.answer_cycles) {
                    const answer = [_]u32{ 21, 22, 23 };
                    return answer[after % 3];
                }
                const answer = [_]u32{ 40, 41, 42, 96 };
                return answer[@min(after, 3)];
            }
            if (reply.len >= start) {
                if (x.cycle_noise) if (sampling) |s| if (keyBits(s.seed, position, 0) % 23 == 0) return @intCast(60 + keyBits(s.seed, position, 1) % 4);
                return x.pattern[(reply.len - start) % x.pattern.len];
            }
        };
        return next(history, sampling, position);
    }

    fn value(x: *Fake, feed: be.Feed) u32 {
        return switch (feed) {
            .handle => |h| x.drawn.items[h],
            .value => |v| v,
        };
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        _ = try prefillSlice(ptr, s, std.math.maxInt(u64));
    }

    /// A whole pass for an unbounded budget, else slice_chunks chunks a call (each call one at least).
    fn prefillSlice(ptr: *anyopaque, s: *Stream, budget_ns: u64) anyerror!bool {
        const x = self(ptr);
        const chunks = if (x.prefill_chunks == 0) 1 else x.prefill_chunks;
        const resumed = if (x.lanes.getPtr(s)) |l| l.filled != null else false;
        if (!resumed) {
            if (x.refuse_sampled and s.sampling != null) return error.SamplingRefused;
            if (x.refuse_full > 0 and x.lanes.count() > 0 and !x.lanes.contains(s)) {
                x.refuse_full -= 1;
                if (x.refuse_hook) |hook| hook(x.prefill_hook_ctx.?, s);
                return error.ContextFull;
            }
            if (x.lose_kept > 0 and s.reuse.saved != null and x.lanes.count() > 0 and !x.lanes.contains(s)) {
                x.lose_kept -= 1;
                return error.KeptStateLost;
            }
            const got = try x.lanes.getOrPut(x.gpa, s);
            if (got.found_existing) freeLane(x.gpa, got.value_ptr);
            got.value_ptr.* = .{ .filled = 0 };
            s.cached = 0;
            if (s.reuse.saved) |saved| { // restored before the first chunk, as a lane backend restores
                const kept: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
                try got.value_ptr.history.appendSlice(x.gpa, kept.items);
                s.cached = s.reuse.at;
            }
        }
        const l = x.lane(s);
        const per = if (budget_ns == std.math.maxInt(u64) or x.slice_chunks == 0) chunks else x.slice_chunks;
        const stop = @min(chunks, l.filled.? + per);
        while (l.filled.? < stop) {
            const chunk = l.filled.?;
            l.filled = chunk + 1;
            x.prefill_count += 1;
            if (x.prefill_hook) |hook| hook(x.prefill_hook_ctx.?, s, chunk);
            if (s.isCancelled()) return error.Cancelled;
        }
        if (l.filled.? < chunks) return false;
        l.filled = null;
        const h = &l.history; // (the kept state's tokens stand in for the prompt's first `at`)
        for (s.prompt()[h.items.len..], h.items.len + 1..) |t, at| {
            try h.append(x.gpa, t);
            if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(at)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(at));
        }
        return true;
    }

    /// The stream's cache at `at` tokens, copied: a prompt pass stands exactly there, a reply's round maybe past it.
    pub fn save(x: *Fake, s: *Stream, at: u32) !*anyopaque {
        const rows = x.lane(s).history.items;
        if (rows.len < at or (rows.len > at and at < s.prompt_len)) return error.NotAtMark;
        const kept = try x.gpa.create(std.ArrayList(u32));
        errdefer x.gpa.destroy(kept);
        kept.* = .empty;
        try kept.appendSlice(x.gpa, rows[0..at]);
        return kept;
    }

    pub fn drop(x: *Fake, saved: *anyopaque) void {
        const kept: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
        kept.deinit(x.gpa);
        x.gpa.destroy(kept);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        return x.draw(x.lane(s), s, position);
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lane(s);
        try l.history.append(x.gpa, x.value(feed));
        return x.draw(l, s, position);
    }

    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        return self(ptr).drawn.items[handle];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        if (x.fail_round.swap(false, .acq_rel)) return error.RoundFailed;
        x.rounds += 1;
        x.max_verify_streams = @max(x.max_verify_streams, windows.len);
        var total_rows: usize = 0;
        for (windows) |w| total_rows += w.rows();
        x.verified_rows += total_rows;
        x.max_verify_rows = @max(x.max_verify_rows, total_rows);
        for (windows, out) |w, o| {
            const l = x.lane(w.stream);
            l.base = l.history.items.len;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            try l.rows.appendSlice(x.gpa, l.held.items[0..w.held]);
            try l.rows.appendSlice(x.gpa, w.tokens);
            @memcpy(o.drafts, l.rows.items[1..]);
            const parents = try accept.rowParents(x.gpa, l.rows.items.len, w.parents);
            defer x.gpa.free(parents);
            for (0..l.rows.items.len) |r| {
                // each row reads the cache and its own path from the pending row
                l.history.shrinkRetainingCapacity(l.base);
                var path: std.ArrayList(u32) = .empty;
                defer path.deinit(x.gpa);
                var at: i32 = @intCast(r);
                while (at >= 0) : (at = parents[@intCast(at)]) try path.insert(x.gpa, 0, l.rows.items[@intCast(at)]);
                try l.history.appendSlice(x.gpa, path.items);
                if (w.positions[r] != l.history.items.len) return error.PositionMismatch;
                o.sampled[r] = x.targetNext(l.history.items, w.stream.sampling, w.positions[r]);
            }
            l.history.shrinkRetainingCapacity(l.base);
            try l.history.appendSlice(x.gpa, l.rows.items); // a chain keeps every row unless rolled back
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const l = x.lane(w.stream);
            l.history.shrinkRetainingCapacity(l.base);
            for (path) |r| try l.history.append(x.gpa, l.rows.items[r]);
        }
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(ptr);
        for (requests) |r| {
            if (r.depth == 0) x.zero_depth_requests += 1 else x.positive_depth_requests += 1;
            x.max_draft_depth = @max(x.max_draft_depth, r.depth);
            const l = x.lane(r.stream);
            // the head reads the last verify's kept rows (a shared round drafts before its rollback)
            var guess: std.ArrayList(u32) = .empty;
            defer guess.deinit(x.gpa);
            if (r.rows) |path| {
                try guess.appendSlice(x.gpa, l.history.items[0..l.base]);
                for (path) |row| try guess.append(x.gpa, l.rows.items[row]);
            } else try guess.appendSlice(x.gpa, l.history.items);
            if (r.position != guess.items.len + 1) return error.PositionMismatch;
            const pending = if (r.first) |feed| x.value(feed) else r.follow[r.follow.len - 1];
            l.held.clearRetainingCapacity();
            try guess.append(x.gpa, pending);
            for (0..r.depth) |j| {
                const at = r.position + j;
                var t = x.targetNext(guess.items, if (x.cycle_noise) null else r.stream.sampling, at);
                const wrong = if (x.wrong_every > 0) at % x.wrong_every == 0 else (at *% 2654435761 + j) % 5 == 0;
                if (wrong) t = (t + 1) % vocab; // a wrong guess now and then
                try l.held.append(x.gpa, t);
                if (x.head_list) |has| {
                    while (!has(t)) t = (t + 1) % vocab;
                    l.held.items[l.held.items.len - 1] = t;
                }
                try guess.append(x.gpa, t);
            }
        }
    }

    fn held(ptr: *anyopaque, s: *Stream, out: []u32) anyerror!bool {
        const l = self(ptr).lane(s);
        if (out.len > l.held.items.len) return false;
        @memcpy(out, l.held.items[0..out.len]);
        return true;
    }

    fn probabilities(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        if (self(ptr).chance) |f| {
            f(self(ptr).chance_ctx.?, s, out);
            return true;
        }
        if (!self(ptr).uneven_chances) return false;
        var run: f64 = if (s.cache_len % 5 < 2) 0.35 else 0.98; // poor and good stretches
        for (out) |*o| {
            o.* = run;
            run *= 0.95;
        }
        return true;
    }

    fn captured(ptr: *anyopaque) u64 {
        const x = self(ptr);
        return if (x.capture_rounds) x.rounds else 0;
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        const x = self(ptr);
        if (x.lanes.fetchRemove(s)) |kv| {
            var l = kv.value;
            x.released_rows = l.history.items.len;
            freeLane(x.gpa, &l);
        }
    }
};

/// Round times from a fixed cost model, so tests decide depth the same way every run.
pub const FixedClock = struct {
    calls: u64 = 0,

    pub fn clock(c: *FixedClock) be.Clock {
        return .{ .ptr = c, .vtable = &.{ .start = start, .elapsed_ms = elapsed } };
    }

    fn start(_: *anyopaque) void {}

    fn elapsed(ptr: *anyopaque, _: be.Mark) f64 {
        const c: *FixedClock = @ptrCast(@alignCast(ptr));
        c.calls += 1;
        return 6.0 + @as(f64, @floatFromInt(c.calls % 7)) * 0.5;
    }
};
