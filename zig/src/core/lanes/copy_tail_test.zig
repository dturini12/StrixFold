//! COPY_TAIL on the fake target: the rows it adds are the offline study's, and no reply changes with them.
const std = @import("std");
const Config = @import("config.zig").Config;
const Cost = @import("config.zig").Cost;
const Engine = @import("engine.zig").Engine;
const Plan = @import("windows.zig").Plan;
const allocate = @import("windows.zig").allocate;
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const ev = @import("events.zig");
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const Sampling = @import("sampling.zig").Sampling;

const gpa = std.testing.allocator;

/// The served geometry: a block of five drafts, 16 rows a round, four streams.
fn served(ms: *const [16]f64) !Config {
    var costs: [16]Cost = undefined;
    for (&costs, ms, 1..) |*c, v, w| c.* = .{ .width = @intCast(w), .ms = v };
    var c = try Config.init(gpa, .{ .exact_width = 6, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 5, .window_costs = costs[0..6], .shared_costs = &costs, .hidden_rows = true, .batch_rows = 16, .max_streams = 4, .draft_probabilities = true, .draft_streams = true }, 16, 15);
    errdefer c.deinit(gpa);
    try c.setCopyMatch("off");
    if (!try c.setCopyTail("5")) return error.TailsOff;
    _ = c.setDraftRules(true, true);
    return c;
}

/// Rounds of the study's session replay on synthetic text (`match`: the five drafts' and the text's before them; `tail`:
/// the tokens that followed there; `granted`: the drafts the replay verified, its rule frozen before it was scored).
const Recorded = struct {
    ms: [16]f64,
    rounds: []const struct {
        overhead: f64,
        rate: f64, // the long-run tokens a ms (0: not learned yet)
        streams: []const struct { chances: []const f64, match: u32, tail: u32, granted: u32 },
    },
};

test "the rows of a round with tails are the replay's, one to four streams" {
    const parsed = try std.json.parseFromSlice(Recorded, gpa, @embedFile("fixtures/copy_tail_rounds.json"), .{});
    defer parsed.deinit();
    var cfg = try served(&parsed.value.ms);
    defer cfg.deinit(gpa);
    const Heads = struct {
        streams: [4]sm.Stream = undefined,
        chances: [4][]const f64 = undefined,

        fn of(ctx: *anyopaque, s: *sm.Stream, out: []f64) void {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            for (&h.streams, h.chances) |*x, c| if (x == s) @memcpy(out, c[0..out.len]);
        }
    };
    var heads: Heads = .{};
    for (&heads.streams) |*s| s.* = try sm.Stream.init(gpa, .{ .id = "s", .prompt = &.{1}, .max_new = 100, .copy_tail = 5 });
    defer for (&heads.streams) |*s| s.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa, .chance = Heads.of, .chance_ctx = &heads };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var wide: [5]usize = @splat(0);
    var trimmed: usize = 0; // a held block of five cut below five, its tail gone
    for (parsed.value.rounds) |r| {
        var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer engine.deinit();
        const n = r.streams.len;
        try engine.rule.overhead.append(gpa, .{ .streams = @intCast(n), .ms = r.overhead });
        if (r.rate > 0) try engine.rule.pace.append(gpa, .{ .streams = @intCast(n), .rounds = 64, .tokens = r.rate, .ms = 1 });
        const text = [_]u32{ 7, 8, 9, 10, 11 };
        var plans: [4]Plan = undefined;
        for (r.streams, 0..) |s, i| {
            heads.chances[i] = s.chances;
            const held: u32 = @intCast(s.chances.len);
            const tail = held == 5 and s.match >= 8 and s.tail > 0;
            plans[i] = .{ .stream = &heads.streams[i], .position = 1, .kind = if (held > 0) .head else .none, .held = held, .tokens = if (tail) text[0..s.tail] else &.{}, .tail = if (tail) s.match else 0 };
        }
        try allocate(&engine, plans[0..n]);
        var rows = n;
        for (plans[0..n], r.streams) |p, s| {
            try std.testing.expectEqual(s.granted, p.count());
            try std.testing.expectEqual(@min(s.granted, 5), p.held);
            try std.testing.expectEqual(s.granted > 5, p.tail > 0);
            try std.testing.expectEqualSlices(u32, text[0..s.granted -| 5], p.tokens);
            if (s.chances.len > 0) try std.testing.expectEqual(@min(s.granted, 5), p.stream.granted.?);
            rows += p.count();
            wide[n] += @intFromBool(s.granted > 5);
            trimmed += @intFromBool(s.match >= 8 and s.tail > 0 and s.granted < 5);
        }
        try std.testing.expect(rows <= 16);
    }
    for (wide[1..]) |w| try std.testing.expect(w > 10);
    try std.testing.expect(trimmed > 10);
}

const served_ms = [_]f64{ 33.05, 38.07, 43.32, 48.51, 53.60, 58.86, 65.19, 71.20, 77.60, 83.49, 89.12, 94.56, 99.86, 105.05, 110.32, 115.60 };

const phrase = [_]u32{ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26 };
/// A text that repeats itself and leaves its own copies at every joint.
const wander = phrase ++ [_]u32{ 50, 51 } ++ phrase ++ [_]u32{ 52, 53, 54 } ++ phrase[3..].* ++ [_]u32{55};

const Case = struct { max_new: u32 = 150, sampling: ?Sampling = null, think_budget: u32 = 0, tail: bool = true, drafts: bool = true };

const Run = struct {
    emitted: [4][]u32 = @splat(&.{}),
    tails: [4]sm.Tails = @splat(.{}),
    reasons: [4]sm.Reason = @splat(.none),
    widest: usize = 0,
    states: usize = 0,

    fn deinit(r: Run) void {
        for (r.emitted) |e| gpa.free(e);
    }
};

/// Sure of its drafts but for one stretch in five.
fn sure(_: *anyopaque, s: *sm.Stream, out: []f64) void {
    var run: f64 = if (s.cache_len % 5 == 0) 0.4 else 0.99;
    for (out) |*o| {
        o.* = run;
        run *= 0.985;
    }
}

/// A state inside the reply, taken as its round ends: the cache's first `at` rows are the text's.
const Marks = struct {
    target: *fake.Fake,
    seen: usize = 0,
    bad: usize = 0,

    fn at(ctx: *anyopaque, s: *sm.Stream, n: u32) void {
        const m: *Marks = @ptrCast(@alignCast(ctx));
        m.seen += 1;
        const saved = m.target.save(s, n) catch {
            m.bad += 1;
            return;
        };
        defer m.target.drop(saved);
        const rows: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
        if (s.cache_len - n >= 11 or !std.mem.eql(u32, rows.items, s.context.items[0..n])) m.bad += 1;
    }
};

fn play(prompt: []const u32, pattern: []const u32, start: usize, cases: []const Case, tail: u32) !Run {
    var cfg = try served(&served_ms);
    defer cfg.deinit(gpa);
    var none: u8 = 0;
    var target: fake.Fake = .{ .gpa = gpa, .cycle_after = start, .probe_prompt = prompt.len, .pattern = pattern, .wrong_every = 13, .cycle_noise = true, .chance = sure, .chance_ctx = &none };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var log = ev.Log.init(gpa);
    defer log.deinit();
    engine.log = &log;
    var marks: Marks = .{ .target = &target };
    var lookups: [4]SuffixLookup = undefined;
    var streams: [4]sm.Stream = undefined;
    const ids = [_][]const u8{ "a", "b", "c", "d" };
    for (cases, 0..) |c, i| {
        lookups[i] = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        streams[i] = try sm.Stream.init(gpa, .{ .id = ids[i], .prompt = prompt, .max_new = c.max_new, .eos = &.{96}, .sampling = c.sampling, .drafts = c.drafts, .proposer = lookups[i].proposer(), .enter_match = cfg.copyMatchOf(0), .copy_tail = if (c.tail) tail else 0, .think_budget = c.think_budget, .think_close = &.{ 90, 91, 92 }, .think_end = 91, .reuse = .{ .reply_rows = 16, .reply_hook = .{ .ptr = &marks, .at = Marks.at } } });
    }
    defer for (streams[0..cases.len], lookups[0..cases.len]) |*s, *l| {
        s.deinit(gpa);
        l.deinit();
    };
    for (streams[0..cases.len]) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) {
        // no tail reaches past the reply's length or its thinking budget
        const alone = engine.activeCount() == 1;
        var room: i64 = 0;
        if (alone) for (streams[0..cases.len]) |*s| {
            if (!s.finished) room = s.draftRoom();
        };
        const before = target.verified_rows;
        try engine.step();
        const rows = target.verified_rows - before;
        if (alone and rows > 6) try std.testing.expect(rows <= room);
    }
    var out: Run = .{ .widest = target.max_verify_rows, .states = marks.seen };
    errdefer out.deinit();
    try std.testing.expectEqual(@as(usize, 0), marks.bad);
    for (streams[0..cases.len], 0..) |*s, i| {
        out.emitted[i] = try gpa.dupe(u32, s.emitted());
        out.tails[i] = s.tails;
        out.reasons[i] = s.reason;
        try std.testing.expectEqual(@as(i64, 0), lookups[i].judged_tokens); // the copier stayed off, the tail is no copy
    }
    for (log.events.items) |e| {
        const kind = field(e, "ev").?.str;
        if (std.mem.eql(u8, kind, "round")) {
            // nothing behind an end-of-sequence token in a tail
            const window = field(e, "window").?.u32s;
            if (window.len > 6) if (std.mem.indexOfScalar(u32, window, 96)) |k| try std.testing.expectEqual(window.len - 1, k);
        } else if (std.mem.eql(u8, kind, "overhead") and field(e, "streams").?.int == 1) {
            try std.testing.expect(field(e, "rows").?.int <= 6);
        }
    }
    return out;
}

fn field(e: []const ev.Field, k: []const u8) ?ev.Value {
    for (e) |x| if (std.mem.eql(u8, x.k, k)) return x.v;
    return null;
}

test "a tail changes no reply: alone and shared, greedy and sampled, through length limits, thinking budgets and plain streams" {
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5 };
    const hot: Sampling = .{ .seed = 3, .temperature = 0.8, .top_k = 0, .top_p = 0.95 };
    const all = [_]Case{
        .{ .max_new = 300 },
        .{ .max_new = 217, .sampling = hot },
        .{ .max_new = 251, .think_budget = 140 },
        .{ .max_new = 190, .sampling = .{ .seed = 8, .temperature = 1.0, .top_k = 0, .top_p = 0.95 } },
        .{ .max_new = 160, .tail = false },
        .{ .max_new = 90, .drafts = false },
    };
    const sets = [_][]const Case{ all[0..1], all[1..2], all[2..3], all[3..4], all[0..2], all[1..4], all[0..4], all[2..6] };
    var widest: usize = 0;
    var lost: u64 = 0; // tail rows that did not land
    var missed: u64 = 0; // tails behind a block that did not land whole
    for (sets) |cases| {
        const off = try play(&prompt, &wander, 0, cases, 0);
        defer off.deinit();
        try std.testing.expect(off.widest <= if (cases.len == 1) @as(usize, 6) else 16);
        for ([_]u32{ 2, 5 }) |tail| {
            const on = try play(&prompt, &wander, 0, cases, tail);
            defer on.deinit();
            var sum: sm.Tails = .{};
            for (cases, 0..) |c, i| {
                if (c.think_budget == 0) try std.testing.expectEqual(@as(usize, c.max_new), off.emitted[i].len);
                try std.testing.expectEqualSlices(u32, off.emitted[i], on.emitted[i]);
                try std.testing.expectEqual(off.reasons[i], on.reasons[i]);
                try std.testing.expectEqual(sm.Tails{}, off.tails[i]);
                const t = on.tails[i];
                if (!c.tail or !c.drafts) try std.testing.expectEqual(sm.Tails{}, t);
                try std.testing.expect(t.found >= t.rounds and t.rounds >= t.reached and t.rows >= t.rounds and t.rows >= t.kept);
                inline for (@typeInfo(sm.Tails).@"struct".field_names) |name| @field(sum, name) += @field(t, name);
            }
            try std.testing.expect(sum.kept > 0 and on.states > 0);
            lost += sum.rows - sum.kept;
            missed += sum.rounds - sum.reached;
            try std.testing.expect(on.widest <= if (cases.len == 1) @as(usize, 6 + tail) else 16);
            if (cases.len == 1) try std.testing.expect(on.widest > 6);
            if (cases.len == 1) widest = @max(widest, on.widest);
        }
    }
    try std.testing.expect(missed > 0 and lost > missed and widest == 11);
}

test "a tail that holds the reply's end stops there, wherever the end falls" {
    var with_end: usize = 0;
    for (24..56) |n| {
        // the prompt has the answer and its end already; the reply says it again
        var answer: [57]u32 = undefined;
        for (answer[0..n], 0..) |*t, i| t.* = @intCast(10 + (i * 7) % 47);
        answer[n] = 96;
        var prompt: [60]u32 = undefined;
        @memcpy(prompt[0 .. n + 1], answer[0 .. n + 1]);
        prompt[n + 1 ..][0..3].* = .{ 80, 81, 82 };
        const off = try play(prompt[0 .. n + 4], answer[0 .. n + 1], 0, &.{.{}}, 0);
        defer off.deinit();
        const on = try play(prompt[0 .. n + 4], answer[0 .. n + 1], 0, &.{.{}}, 5);
        defer on.deinit();
        try std.testing.expectEqualSlices(u32, answer[0 .. n + 1], off.emitted[0]);
        try std.testing.expectEqualSlices(u32, off.emitted[0], on.emitted[0]);
        try std.testing.expectEqual(sm.Reason.stop, on.reasons[0]);
        with_end += @intFromBool(on.tails[0].kept > 0);
    }
    try std.testing.expect(with_end > 20);
}

/// Shared rounds of 40 ms, the first of each size 500 ms.
const ColdClock = struct {
    target: *fake.Fake,
    before: usize = 0,
    seen: [17]bool = @splat(false),
    ms: f64 = 0,
    sizes: usize = 0,

    fn start(ptr: *anyopaque) void {
        const c: *ColdClock = @ptrCast(@alignCast(ptr));
        c.seen[c.target.verified_rows - c.before] = true; // the round before, timed or not
        c.before = c.target.verified_rows;
        c.ms = 0;
    }

    fn elapsed(ptr: *anyopaque, _: @import("backend.zig").Mark) f64 {
        const c: *ColdClock = @ptrCast(@alignCast(ptr));
        if (c.ms == 0) {
            const rows = c.target.verified_rows - c.before;
            c.ms = served_ms[rows - 1] + 3.0;
            if (!c.seen[rows]) {
                c.ms = 500;
                c.sizes += 1;
            }
        }
        return c.ms;
    }
};

test "a round size's first launch stays out of the learned overhead with COPY_TAIL set, and is learned as ever without" {
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5 };
    for ([_]bool{ true, false }) |tails| {
        var cfg = try served(&served_ms);
        defer cfg.deinit(gpa);
        if (!tails) _ = try cfg.setCopyTail("0");
        var none: u8 = 0;
        var target: fake.Fake = .{ .gpa = gpa, .cycle_after = 0, .probe_prompt = prompt.len, .pattern = &wander, .wrong_every = 13, .chance = sure, .chance_ctx = &none };
        defer target.deinit();
        var clock: ColdClock = .{ .target = &target };
        var engine = Engine.init(gpa, &cfg, target.backend(), .{ .ptr = &clock, .vtable = &.{ .start = ColdClock.start, .elapsed_ms = ColdClock.elapsed } });
        defer engine.deinit();
        var lookups: [2]SuffixLookup = undefined;
        var streams: [2]sm.Stream = undefined;
        for (&streams, &lookups) |*s, *l| {
            l.* = try SuffixLookup.init(gpa, .{ .min_match = 4 });
            s.* = try sm.Stream.init(gpa, .{ .id = "s", .prompt = &prompt, .max_new = 200, .proposer = l.proposer(), .enter_match = cfg.copyMatchOf(0), .copy_tail = cfg.copyTailOf(0) });
        }
        defer for (&streams, &lookups) |*s, *l| {
            s.deinit(gpa);
            l.deinit();
        };
        for (&streams) |*s| try engine.addStream(s);
        var most: f64 = 0;
        while (engine.activeCount() > 0) {
            try engine.step();
            for (engine.rule.overhead.items) |o| most = @max(most, o.ms);
        }
        try std.testing.expect(clock.sizes > 3 and engine.rule.overhead.items.len > 0);
        try std.testing.expectEqual(tails, engine.tailed);
        if (tails) try std.testing.expectApproxEqAbs(@as(f64, 3.0), most, 1e-6) else try std.testing.expect(most > 50);
    }
}

test "the rows a tail kept are the reply's: none past the token a stop ends it at" {
    const Stop = struct {
        fn at(ctx: *anyopaque, reply: []const u32) bool {
            const n: *const usize = @ptrCast(@alignCast(ctx));
            return reply.len >= n.*;
        }
    };
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5 };
    var cfg = try served(&served_ms);
    defer cfg.deinit(gpa);
    var inside: usize = 0; // replies that ended among a tail's rows
    for (60..90) |end| {
        var none: u8 = 0;
        var target: fake.Fake = .{ .gpa = gpa, .cycle_after = 0, .probe_prompt = prompt.len, .pattern = &phrase, .wrong_every = 1000, .chance = sure, .chance_ctx = &none };
        defer target.deinit();
        var clock: fake.FixedClock = .{};
        var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer engine.deinit();
        var lookup = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        defer lookup.deinit();
        var stop = end;
        var s = try sm.Stream.init(gpa, .{ .id = "s", .prompt = &prompt, .max_new = 200, .proposer = lookup.proposer(), .enter_match = cfg.copyMatchOf(0), .copy_tail = 5, .stop_check = .{ .ptr = &stop, .check = Stop.at } });
        defer s.deinit(gpa);
        try engine.addStream(&s);
        while (engine.activeCount() > 0) {
            const had = s.emitted().len;
            const t = s.tails;
            try engine.step();
            const got = s.emitted().len - had;
            // every tail here lands whole; the last round's is cut where the reply ends
            if (s.tails.rounds > t.rounds) try std.testing.expectEqual(@min(got -| 5, s.tails.rows - t.rows), s.tails.kept - t.kept);
            if (s.finished and s.tails.rounds > t.rounds and got > 5 and got - 5 < s.tails.rows - t.rows) inside += 1;
        }
        try std.testing.expectEqual(end, s.emitted().len);
        try std.testing.expectEqual(sm.Reason.stop, s.reason);
    }
    try std.testing.expect(inside > 3);
}
