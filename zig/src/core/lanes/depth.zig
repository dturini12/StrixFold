//! Draft depth by expected tokens a millisecond (Python family_depth.py DraftDepth and FamilyRounds._head_depth).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Table = @import("table.zig").Table;
const alloc = @import("allocate.zig");

pub const Constants = struct {
    depth_rate: f64 = 0.15, // weight of the newest round in a depth's acceptance
    depth_probe_every: u64 = 8, // rounds between probes one depth deeper
    cost_rate: f64 = 0.2, // weight of the newest round in a depth's measured time
    plain_margin: f64 = 1.05, // a drafted depth must beat plain rounds' tokens a ms by this much
    plain_wait_most: u64 = 128, // plain rounds between probes at most
    draft_slack: i64 = 2, // drafts a stream offers past what its last shared round granted it
};

/// A stream's acceptance by depth and probe counters (Python `_depth_state[stream]`).
pub const State = struct {
    p: []f64,
    rounds: u64 = 0,
    plain: ?u64 = null,
    wait: ?u64 = null,
    ms: ?Table = null, // plain_guard: the stream's own round times

    pub fn deinit(st: *State, gpa: Allocator) void {
        gpa.free(st.p);
        if (st.ms) |*t| t.deinit(gpa);
    }
};

/// What the rule reads of a stream when it decides.
pub const Who = struct {
    state: *?State,
    draft_room: i64,
    finished: bool,
    forced: bool,
    granted: ?u32 = null,
    stream: ?*anyopaque = null,
};

/// Whether a copied continuation is ahead of a stream (the round loop proposes; Python `_copy_proposal`).
pub const Probe = struct {
    ptr: *anyopaque,
    copy: *const fn (ptr: *anyopaque, who: *const Who) bool,
};

pub const Overhead = struct { streams: u32, ms: f64 };

/// RATE_BLEND: what the drafted rounds of a stream count landed and took, older rounds fading.
pub const Pace = struct { streams: u32, rounds: u64 = 0, tokens: f64 = 0, ms: f64 = 0 };

pub const Rule = struct {
    gpa: Allocator,
    k: Constants = .{},
    prior: []const f64,
    most_drafts: u32,
    family_costs: *const Table,
    shared_costs: *const Table,
    mtp_step_ms: f64,
    plain_guard: bool,
    node_probabilities: bool,
    batch_rows: u32,
    round_ms: Table = .{}, // a round's wall time by drafts, shared by every stream
    overhead: std.ArrayList(Overhead) = .empty, // a shared round's ms past its forward, by streams (insertion order)
    keep_drafts: bool = false, // KEEP_DRAFTS: a shared round's streams keep every step their batch computes
    pace: std.ArrayList(Pace) = .empty, // RATE_BLEND: the long-run tokens and ms, by streams

    pub const pace_keep = 0.995; // an older round's weight against the next one's: a memory of about 200 rounds
    pub const pace_warm = 64; // rounds a count needs before its rate is used
    pub const pace_stall = 2.0; // a round past this many times its forward's ms is a stall, not the pair's speed

    pub fn deinit(r: *Rule) void {
        r.pace.deinit(r.gpa);
        r.round_ms.deinit(r.gpa);
        r.overhead.deinit(r.gpa);
    }

    pub fn rates(r: *Rule, who: Who) ![]f64 {
        if (who.state.* == null) {
            const n = @min(r.prior.len, @max(1, r.most_drafts));
            who.state.* = .{ .p = try r.gpa.dupe(f64, r.prior[0..n]) };
        }
        return who.state.*.?.p;
    }

    /// Draft j was tried when drafts 1 .. j - 1 were kept; its estimate moves toward whether it was kept.
    pub fn observeDepth(r: *Rule, who: Who, proposed: i64, accepted: i64) !void {
        const p = try r.rates(who);
        const n = @min(@max(proposed, 0), @as(i64, @intCast(p.len)));
        var j: i64 = 0;
        while (j < n) : (j += 1) {
            if (accepted < j) break;
            const hit: f64 = if (accepted > j) 1.0 else 0.0;
            const at: usize = @intCast(j);
            p[at] += r.k.depth_rate * (hit - p[at]);
        }
    }

    /// Round times by depth: the stream's own under `plain_guard` (its sampling sets a row's host work), else shared.
    fn costs(r: *Rule, who: ?Who) !*Table {
        const w = who orelse return &r.round_ms;
        if (!r.plain_guard) return &r.round_ms;
        _ = try r.rates(w);
        const st = &w.state.*.?;
        if (st.ms == null) st.ms = .{};
        return &st.ms.?;
    }

    /// A stream's first round carries the prefill-to-decode switch: its time stays out of the costs.
    pub fn observeCost(r: *Rule, drafts: i64, ms: f64, initializing: bool, who: ?Who) !void {
        if (drafts < 0 or (drafts == 0 and !r.plain_guard) or initializing) return;
        const table = try r.costs(who);
        const before = table.get(drafts);
        try table.put(r.gpa, drafts, if (before) |b| b + r.k.cost_rate * (ms - b) else ms);
    }

    /// Measured round time when there is one, else the load-time forward cost plus head steps.
    pub fn roundCost(r: *Rule, drafts: i64, who: ?Who) !?f64 {
        const table = try r.costs(who);
        if (table.get(drafts)) |v| return v;
        const forward = r.family_costs.get(drafts + 1) orelse return null;
        var modeled = forward + r.mtp_step_ms * @as(f64, @floatFromInt(drafts));
        if (r.plain_guard) {
            // untimed: its model plus the least time a row of a timed round took beyond its model
            var least: ?f64 = null;
            for (table.slots, 0..) |slot, d| {
                const ms = slot orelse continue;
                const fc = r.family_costs.get(@intCast(d + 1)) orelse continue;
                const beyond = (ms - fc - r.mtp_step_ms * @as(f64, @floatFromInt(d))) / @as(f64, @floatFromInt(d + 1));
                least = if (least) |l| (if (beyond < l) beyond else l) else beyond;
            }
            const floor = least orelse 0.0;
            modeled += @as(f64, @floatFromInt(drafts + 1)) * (if (floor > 0.0) floor else 0.0);
        }
        return modeled;
    }

    /// The most expected tokens a ms, probing one depth farther every `depth_probe_every` rounds.
    pub fn depth(r: *Rule, who: Who) !i64 {
        const most = @min(@as(i64, r.most_drafts), @max(1, who.draft_room - 1));
        if (most <= 0) return 0;
        const p = try r.rates(who);
        if (r.family_costs.empty()) {
            const want: i64 = if (p[0] < 0.8) 1 else if (p[0] < 0.9) 2 else 3;
            return @max(1, @min(most, want));
        }
        var best: i64 = 1;
        var best_rate: f64 = -1.0;
        if (r.plain_guard) {
            if (try r.roundCost(0, who)) |plain| {
                if (plain != 0.0) { // a draft must beat plain by plain_margin: estimates near the line are noise
                    best = 0;
                    best_rate = r.k.plain_margin / plain;
                }
            }
        }
        var expected: f64 = 1.0;
        var run: f64 = 1.0;
        var d: i64 = 1;
        while (d <= most) : (d += 1) {
            const cost = (try r.roundCost(d, who)) orelse break;
            const at: usize = @intCast(d - 1);
            run *= if (at < p.len) p[at] else p[p.len - 1];
            expected += run;
            if (expected / cost > best_rate) {
                best = d;
                best_rate = expected / cost;
            }
        }
        const st = &who.state.*.?;
        st.rounds += 1;
        if (best == 0) return @intFromBool(r.probePlain(st));
        st.plain = 0;
        st.wait = r.k.depth_probe_every;
        if (best < most and st.rounds % r.k.depth_probe_every == 0) best += 1;
        return best;
    }

    /// One draft after `wait` plain rounds in a row; each probe doubles the wait until drafting wins again.
    fn probePlain(r: *Rule, st: *State) bool {
        st.plain = (st.plain orelse 0) + 1;
        const wait = st.wait orelse r.k.depth_probe_every;
        if (st.plain.? < wait) return false;
        st.plain = 0;
        st.wait = @min(2 * wait, r.k.plain_wait_most);
        return true;
    }

    /// Python `_head_depth`: the next round's head drafts (0 when forced or a copy is ahead: its window drops them).
    pub fn headDepth(r: *Rule, who: *const Who, budget: ?i64, probe: Probe) !i64 {
        const d: i64 = if (who.finished) 0 else if (budget) |b| b else if (r.node_probabilities)
            @min(@as(i64, r.most_drafts), @max(1, who.draft_room - 1))
        else
            try r.depth(who.*);
        if (who.forced) return 0;
        if (d != 0 and probe.copy(probe.ptr, who)) return 0; // no pass reads a skipped one's output
        return d;
    }

    /// Head drafts for the streams of a shared round, sized by allocation over their chain chances.
    pub fn budgets(r: *Rule, whos: []Who, probe: Probe, out: []i64) !void {
        if (r.node_probabilities) {
            for (whos, out) |*w, *o| {
                const inner = try r.headDepth(w, null, probe);
                const granted: i64 = if (w.granted) |g| g else r.most_drafts;
                o.* = try r.headDepth(w, @min(inner, granted + r.k.draft_slack), probe);
            }
            if (r.keep_drafts) {
                // the batch runs the deepest stream's steps for every stream that drafts: each keeps what it has room for
                var steps: i64 = 0;
                for (out) |d| steps = @max(steps, d);
                for (whos, out) |w, *o| {
                    if (o.* > 0) o.* = @max(o.*, @min(steps, w.draft_room - 1));
                }
            }
            return;
        }
        const most = try r.gpa.alloc(i64, whos.len);
        defer r.gpa.free(most);
        const probs = try r.gpa.alloc([]f64, whos.len);
        defer r.gpa.free(probs);
        var made: usize = 0;
        defer for (probs[0..made]) |p| r.gpa.free(p);
        for (whos, most, probs) |w, *m, *p| {
            m.* = @min(@as(i64, r.most_drafts), @max(1, w.draft_room - 1));
            p.* = try alloc.chainProbabilities(r.gpa, try r.rates(w), @intCast(m.*));
            made += 1;
        }
        const ones = try r.gpa.alloc(u32, whos.len);
        defer r.gpa.free(ones);
        @memset(ones, 1);
        const counts = try alloc.allocate(r.gpa, ones, probs, r.shared_costs, r.overheadMs(whos.len), @max(whos.len, r.batch_rows));
        defer r.gpa.free(counts);
        if (r.plain_guard) {
            // no draft where none pays; a probe after a growing run of plain rounds
            for (whos, counts) |w, *c| {
                const st = &w.state.*.?;
                st.rounds += 1;
                if (c.* != 0) {
                    st.plain = 0;
                    st.wait = r.k.depth_probe_every;
                } else c.* = @intFromBool(r.probePlain(st));
            }
            for (whos, most, counts, out) |*w, m, c, *o| o.* = try r.headDepth(w, @min(m, @as(i64, c)), probe);
            return;
        }
        for (whos, most, counts, out) |*w, m, c, *o| o.* = try r.headDepth(w, @min(m, @max(1, @as(i64, c))), probe);
    }

    /// A shared round's ms beyond its forward at this many streams (the nearest measured count, first seen on ties).
    pub fn overheadMs(r: *const Rule, streams: usize) f64 {
        if (r.overhead.items.len == 0) return 8.0;
        var best = r.overhead.items[0];
        for (r.overhead.items[1..]) |o| {
            if (distance(o.streams, streams) < distance(best.streams, streams)) best = o;
        }
        return best.ms;
    }

    pub fn observeOverhead(r: *Rule, streams: u32, rows: u64, ms: f64) !void {
        const forward = r.shared_costs.get(@intCast(rows)) orelse return;
        const extra = if (ms - forward > 0.0) ms - forward else 0.0;
        for (r.overhead.items) |*o| {
            if (o.streams == streams) {
                o.ms = o.ms + 0.2 * (extra - o.ms);
                return;
            }
        }
        try r.overhead.append(r.gpa, .{ .streams = streams, .ms = extra });
    }

    /// The tokens a ms this many streams' drafted rounds landed (null until pace_warm of them). A count has its own or
    /// none: the nearest count's, as overheadMs takes, could be half as fast.
    pub fn longRun(r: *const Rule, streams: usize) ?f64 {
        for (r.pace.items) |p| {
            if (p.streams == streams) return if (p.rounds >= pace_warm) p.tokens / p.ms else null;
        }
        return null;
    }

    /// Adds a round to its count's pace, stalls left out (the round loop leaves out what is no drafted round).
    pub fn observePace(r: *Rule, streams: u32, rows: u64, tokens: u64, ms: f64) void {
        const forward = r.shared_costs.get(@intCast(rows)) orelse return;
        if (!(ms > 0.0 and ms <= pace_stall * forward)) return; // (not the learned overhead: stalls raise that too)
        const p = for (r.pace.items) |*p| {
            if (p.streams == streams) break p;
        } else new: {
            r.pace.append(r.gpa, .{ .streams = streams }) catch return; // a sample lost, not the round
            break :new &r.pace.items[r.pace.items.len - 1];
        };
        p.rounds += 1;
        p.tokens = pace_keep * p.tokens + @as(f64, @floatFromInt(tokens));
        p.ms = pace_keep * p.ms + ms;
    }
};

fn distance(a: u32, b: usize) usize {
    const x: usize = a;
    return if (x > b) x - b else b - x;
}

test "depth picks the most tokens a ms and probes deeper" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    for (1..5) |w| try fc.put(gpa, @intCast(w), 5.0 + @as(f64, @floatFromInt(w)));
    const shared: Table = .{};
    var rule: Rule = .{ .gpa = gpa, .prior = &.{ 0.9, 0.9, 0.9 }, .most_drafts = 3, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.5, .plain_guard = false, .node_probabilities = false, .batch_rows = 8 };
    defer rule.deinit();
    var st: ?State = null;
    defer if (st) |*s| s.deinit(gpa);
    const who: Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false };
    try std.testing.expectEqual(@as(i64, 3), try rule.depth(who));
}

/// A stream as the copy probe sees it: whether a copy is ahead, and how often it was asked (each ask is a `propose`).
const ProbeStub = struct {
    copy: bool = false,
    asked: u32 = 0,

    fn ahead(_: *anyopaque, w: *const Who) bool {
        const s: *ProbeStub = @ptrCast(@alignCast(w.stream.?));
        s.asked += 1;
        return s.copy;
    }
};

test "a copy ahead drafts nothing; the proposer is asked as before" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    for (1..7) |w| try fc.put(gpa, @intCast(w), 30.0 + 6.0 * @as(f64, @floatFromInt(w)));
    const shared: Table = .{};
    for ([_]bool{ true, false }) |node| {
        var rule: Rule = .{ .gpa = gpa, .prior = &.{ 0.9, 0.85, 0.8, 0.75, 0.7 }, .most_drafts = 5, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.5, .plain_guard = false, .node_probabilities = node, .batch_rows = 16 };
        defer rule.deinit();
        var st: ?State = null;
        defer if (st) |*s| s.deinit(gpa);
        var stub: ProbeStub = .{};
        const probe: Probe = .{ .ptr = undefined, .copy = ProbeStub.ahead };
        var who: Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false, .stream = &stub };
        const full = try rule.headDepth(&who, null, probe);
        try std.testing.expect(full > 0);
        try std.testing.expectEqual(@as(u32, 1), stub.asked);
        const rounds = if (st) |s| s.rounds else 0;
        stub.copy = true;
        try std.testing.expectEqual(@as(i64, 0), try rule.headDepth(&who, null, probe));
        try std.testing.expectEqual(@as(u32, 2), stub.asked);
        // the depth rule ran before the probe, as without a copy: its state moves the same
        if (!node) try std.testing.expectEqual(rounds + 1, st.?.rounds);
        try std.testing.expectEqual(@as(i64, 0), try rule.headDepth(&who, 3, probe));
        try std.testing.expectEqual(@as(u32, 3), stub.asked);
        // no probe where nothing would be drafted anyway: a zero budget, a forced token, a finished stream
        try std.testing.expectEqual(@as(i64, 0), try rule.headDepth(&who, 0, probe));
        who.forced = true;
        try std.testing.expectEqual(@as(i64, 0), try rule.headDepth(&who, null, probe));
        who.forced = false;
        who.finished = true;
        try std.testing.expectEqual(@as(i64, 0), try rule.headDepth(&who, null, probe));
        try std.testing.expectEqual(@as(u32, 3), stub.asked);
        who.finished = false;
        stub.copy = false;
        try std.testing.expectEqual(@as(i64, 3), try rule.headDepth(&who, 3, probe));
    }
}

test "a shared round's budgets: a stream with a copy ahead drafts nothing, the others keep theirs" {
    const gpa = std.testing.allocator;
    const fc: Table = .{};
    var shared: Table = .{};
    defer shared.deinit(gpa);
    for (1..17) |w| try shared.put(gpa, @intCast(w), 30.0 + 5.0 * @as(f64, @floatFromInt(w)));
    for ([_]bool{ true, false }) |node| {
        var rule: Rule = .{ .gpa = gpa, .prior = &.{ 0.9, 0.85, 0.8, 0.75, 0.7 }, .most_drafts = 5, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.0, .plain_guard = false, .node_probabilities = node, .batch_rows = 16 };
        defer rule.deinit();
        var states: [3]?State = .{ null, null, null };
        defer for (&states) |*s| if (s.*) |*x| x.deinit(gpa);
        var stubs: [3]ProbeStub = .{ .{}, .{ .copy = true }, .{} };
        var whos: [3]Who = undefined;
        for (&whos, &states, &stubs) |*w, *s, *p| w.* = .{ .state = s, .draft_room = 100, .finished = false, .forced = false, .granted = 5, .stream = p };
        const probe: Probe = .{ .ptr = undefined, .copy = ProbeStub.ahead };
        var out: [3]i64 = undefined;
        try rule.budgets(&whos, probe, &out);
        try std.testing.expect(out[0] > 0 and out[2] > 0);
        try std.testing.expectEqual(@as(i64, 0), out[1]);
        try std.testing.expectEqual(out[0], out[2]);
        // node probabilities ask twice (the inner depth, then the granted one), unless the first already gave 0
        try std.testing.expectEqual(@as(u32, if (node) 2 else 1), stubs[0].asked);
        try std.testing.expectEqual(@as(u32, 1), stubs[1].asked);
    }
}

/// A rule over flat shared costs (30 ms and 5 a row) for the pace and budget tests; the caller deinits both.
fn sharedRule(gpa: Allocator, family: *const Table, shared: *Table) !Rule {
    for (1..17) |w| try shared.put(gpa, @intCast(w), 30.0 + 5.0 * @as(f64, @floatFromInt(w)));
    return .{ .gpa = gpa, .prior = &.{ 0.9, 0.85, 0.8, 0.75, 0.7 }, .most_drafts = 5, .family_costs = family, .shared_costs = shared, .mtp_step_ms = 0.0, .plain_guard = false, .node_probabilities = true, .batch_rows = 16 };
}

test "KEEP_DRAFTS: every drafting stream of a shared round keeps the steps the batch computes" {
    const gpa = std.testing.allocator;
    const fc: Table = .{};
    var shared: Table = .{};
    defer shared.deinit(gpa);
    var rule = try sharedRule(gpa, &fc, &shared);
    defer rule.deinit();
    var states: [6]?State = @splat(null);
    var stubs: [6]ProbeStub = @splat(.{});
    stubs[3].copy = true;
    var whos: [6]Who = undefined;
    for (&whos, &states, &stubs) |*w, *s, *p| w.* = .{ .state = s, .draft_room = 100, .finished = false, .forced = false, .granted = 0, .stream = p };
    whos[1].granted = 2; // offers 4: the pass runs 4 steps
    whos[2].draft_room = 4; // room for 3
    whos[4].forced = true;
    whos[5].finished = true;
    const probe: Probe = .{ .ptr = undefined, .copy = ProbeStub.ahead };
    var out: [6]i64 = undefined;
    try rule.budgets(&whos, probe, &out);
    try std.testing.expectEqualSlices(i64, &.{ 2, 4, 2, 0, 0, 0 }, &out);
    const asked = stubs[0].asked;
    rule.keep_drafts = true;
    try rule.budgets(&whos, probe, &out);
    try std.testing.expectEqualSlices(i64, &.{ 4, 4, 3, 0, 0, 0 }, &out);
    try std.testing.expectEqual(2 * asked, stubs[0].asked); // the proposer is asked as before
    try rule.budgets(&.{}, probe, &.{}); // a shared round whose requests all have drafts off
}

test "the long-run rate: none until its warm-up, one a stream count, a slow average" {
    const gpa = std.testing.allocator;
    const fc: Table = .{};
    var shared: Table = .{};
    defer shared.deinit(gpa);
    var rule = try sharedRule(gpa, &fc, &shared);
    defer rule.deinit();
    for (0..Rule.pace_warm - 1) |_| rule.observePace(1, 4, 3, 50.0);
    try std.testing.expectEqual(@as(?f64, null), rule.longRun(1));
    rule.observePace(1, 4, 3, 50.0);
    try std.testing.expectApproxEqRel(@as(f64, 0.06), rule.longRun(1).?, 1e-12);
    // a second stream joins: its count starts on its own and leaves the first's alone, which is there when it ends
    try std.testing.expectEqual(@as(?f64, null), rule.longRun(2));
    for (0..Rule.pace_warm) |_| rule.observePace(2, 8, 6, 75.0);
    try std.testing.expectApproxEqRel(@as(f64, 0.08), rule.longRun(2).?, 1e-12);
    try std.testing.expectApproxEqRel(@as(f64, 0.06), rule.longRun(1).?, 1e-12);
    try std.testing.expectEqual(@as(?f64, null), rule.longRun(3));
    // one poor round moves it by a percent at most; 600 at a new speed bring it there
    rule.observePace(1, 4, 1, 50.0);
    try std.testing.expect(rule.longRun(1).? > 0.059 and rule.longRun(1).? < 0.06);
    for (0..600) |_| rule.observePace(1, 4, 4, 50.0);
    try std.testing.expectApproxEqRel(@as(f64, 0.08), rule.longRun(1).?, 0.02);
}

test "the long-run rate passes over stalled rounds and times that are none" {
    const gpa = std.testing.allocator;
    const fc: Table = .{};
    var shared: Table = .{};
    defer shared.deinit(gpa);
    var rule = try sharedRule(gpa, &fc, &shared);
    defer rule.deinit();
    for (0..Rule.pace_warm) |_| rule.observePace(1, 4, 3, 50.0);
    const before = rule.longRun(1).?;
    for (0..20) |_| try rule.observeOverhead(1, 4, 5000.0); // the overhead learned from stalls admits none
    for ([_]f64{ 5000.0, 101.0, 0.0, -1.0, std.math.nan(f64), std.math.inf(f64) }) |ms| rule.observePace(1, 4, 3, ms); // 4 rows: 50 ms
    rule.observePace(1, 40, 3, 50.0); // no cost for these rows
    try std.testing.expectEqual(before, rule.longRun(1).?);
}
