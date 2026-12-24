//! The round loop's constants from the model's attributes and the engine's settings (Python _family_setup).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Table = @import("table.zig").Table;
const alloc = @import("allocate.zig");
const Constants = @import("depth.zig").Constants;
const copy_tail = @import("copy_tail.zig");

pub const Cost = alloc.Cost;

/// The class default acceptance by depth (Python DraftDepth.depth_prior).
pub const default_prior = [_]f64{ 0.85, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 };

/// What a backend reports about its loaded model: the attributes the Python engine reads at setup.
pub const Model = struct {
    exact_width: u32 = 1, // the widest window that reproduces one-token steps bit for bit
    first_copy_rows: u32 = 0, // a lone stream's first copy window (0: the exact width)
    gpu_tokens: bool = false, // one-token rounds may run a step ahead (pipelined)
    mtp: bool = false, // a draft head is loaded
    speculate: bool = false, // the head can draft from a verify's rows
    speculate_early: bool = true, // draft every row's first draft behind the verify
    draft_prior: []const f64 = &.{}, // the head's acceptance by depth until a stream has its own
    plain_guard: bool = false, // plain rounds compete with drafted depths
    drafts: u32 = 1, // head drafts a round at most
    window_costs: []const Cost = &.{}, // forward ms by exact window width (timed at load)
    mtp_step_ms: f64 = 0.0, // one chained head step (timed at load)
    streams_exact: bool = true, // shared forwards keep each stream's bits
    hidden_rows: bool = false, // the backend runs several streams' windows in one forward
    batch_rows: u32 = 0, // a shared forward's rows at most (0: 32)
    max_streams: u32 = 0, // a shared forward's streams at most (0: 32)
    shared_costs: []const Cost = &.{}, // shared forwards' ms by total rows (timed at load)
    draft_probabilities: bool = false, // the head gives each drafted node's chance of landing
    draft_streams: bool = false, // the head drafts every stream of a shared round in one batch
    head_trees: bool = false, // the head drafts trees of lanes (DraftRequest.lanes) and holds them
    lane_costs: []const Cost = &.{}, // a lone stream's window ms by rows, up to its widest tree (timed at load)
};

pub const Config = struct {
    family_width: u32,
    max_copy: u32,
    first_copy: u32,
    base_width: u32,
    family_mtp: bool,
    speculate_early: bool,
    pipelined: bool,
    plain_guard: bool,
    most_drafts: u32,
    family_streams: bool,
    batch_rows: u32,
    batch_streams: u32,
    node_probabilities: bool,
    fill_lanes: u32 = 0, // rows a window may grow to with suffix-match branches (0: off; lanes/fill.zig)
    fill_match: u32 = 8, // context tokens a suffix-match branch must match (shorter ones are coincidental phrases)
    fill_floor: f64 = 0.35, // the share of grafted rows a stream must keep to go on reading its chain back every round
    draft_streams: bool,
    draft_bypass_at: u32 = 0, // experiment: skip next head pass at this many unfinished selected streams; 0 off
    head_trees: bool,
    head_lanes: u32 = 0, // a lone stream's lanes at most, the planner picking each round's (0: the depth rule's chain)
    head_depth: u32 = 16, // and their depth at most
    own_prices: bool = true, // the planner prices each pick from the stream's own measured rounds (seeded from the table)
    // the round loop learns nothing from the clock: the depth rule's costs, a shared round's overhead and the planner's
    // prices stay what the tables and defaults say, so a request's widths depend on its tokens only (repeatable runs)
    frozen_timing: bool = false,
    keep_drafts: bool = false, // KEEP_DRAFTS: a shared round's streams keep every draft their batch computed (depth.zig)
    rate_blend: bool = false, // RATE_BLEND: rows priced half by the rounds' long-run tokens a ms (allocate.zig)
    depth_prior: []f64,
    family_costs: Table,
    shared_costs: Table,
    lane_costs: Table, // window ms by rows to 64 (lanes/plan_lanes.zig)
    mtp_step_ms: f64,
    enter_match: i64 = 8, // matching tokens a copy needs (rejects coincidental indentation)
    copy_arms: [16]i64 = @splat(0), // COPY_MATCH as a list (a speed test): request n takes entry n mod copy_n
    copy_n: usize = 0, // its length; 0: every request enter_match
    tail_arms: [16]u32 = @splat(0), // COPY_TAIL (copy_tail.zig): request n's tail rows at most, entry n mod tail_n
    tail_n: usize = 0, // its length; 0: no tails
    copy_rate: f64 = 0.94, // a copied token's chance of landing in allocation
    k: Constants = .{},

    pub fn init(gpa: Allocator, m: Model, max_rows: u32, max_draft: u32) !Config {
        if (max_rows < 1) return error.BadMaxRows;
        const width: u32 = @max(1, @min(@max(m.exact_width, 1), max_rows));
        const max_copy = width - 1;
        const first_rows: i64 = if (m.first_copy_rows != 0) m.first_copy_rows else width;
        const first_copy: u32 = @intCast(@max(1, @min(@as(i64, max_copy), first_rows - 1)));
        const prior = if (m.draft_prior.len > 0) m.draft_prior else &default_prior;
        const streams = width >= 2 and m.streams_exact and m.hidden_rows;
        const batch_rows: u32 = if (m.batch_rows != 0) m.batch_rows else 32;
        var family_costs: Table = .{};
        errdefer family_costs.deinit(gpa);
        for (m.window_costs) |c| {
            if (c.width >= 1 and c.width <= width) try family_costs.put(gpa, c.width, c.ms);
        }
        // shared forwards: window costs then timed shared rows (a later table overrides), extended to batch_rows
        var timed: std.ArrayList(Cost) = .empty;
        defer timed.deinit(gpa);
        for ([_][]const Cost{ m.window_costs, m.shared_costs }) |table| {
            for (table) |c| {
                if (c.width < 1 or c.width > batch_rows) continue;
                for (timed.items) |*t| {
                    if (t.width == c.width) {
                        t.ms = c.ms;
                        break;
                    }
                } else try timed.append(gpa, c);
            }
        }
        const depth_prior = try gpa.dupe(f64, prior);
        errdefer gpa.free(depth_prior);
        return .{
            .family_width = width,
            .max_copy = max_copy,
            .first_copy = first_copy,
            .base_width = @min(width, first_copy + 1),
            .family_mtp = m.mtp and width >= 2 and m.speculate,
            .speculate_early = m.speculate_early,
            .pipelined = m.gpu_tokens,
            .plain_guard = m.plain_guard,
            .most_drafts = @min(m.drafts, @min(width - 1, max_draft)),
            .family_streams = streams,
            .batch_rows = batch_rows,
            .batch_streams = if (streams) (if (m.max_streams != 0) m.max_streams else 32) else 1,
            .node_probabilities = m.draft_probabilities,
            .draft_streams = m.draft_streams,
            .head_trees = m.head_trees,
            .depth_prior = depth_prior,
            .family_costs = family_costs,
            .shared_costs = try alloc.extendCosts(gpa, timed.items, batch_rows),
            .lane_costs = try alloc.extendCosts(gpa, m.lane_costs, 64),
            .mtp_step_ms = m.mtp_step_ms,
        };
    }

    /// Only backends with shared, probability-driven draft passes support the experiment.
    pub fn setDraftBypassAt(c: *Config, at: u32) !void {
        if (at != 0 and (at < 2 or at > c.batch_streams or !c.family_streams or !c.family_mtp or
            !c.node_probabilities or !c.draft_streams or c.head_trees)) return error.BadDraftBypass;
        c.draft_bypass_at = at;
    }

    /// KEEP_DRAFTS and RATE_BLEND, for the same backends; elsewhere both stay off (false when one was asked for).
    pub fn setDraftRules(c: *Config, keep: bool, blend: bool) bool {
        const can = c.family_streams and c.family_mtp and c.node_probabilities and c.draft_streams and !c.head_trees;
        c.keep_drafts = keep and can;
        c.rate_blend = blend and can;
        return can or !(keep or blend);
    }

    /// COPY_MATCH: one value for every request, or a comma list of 2 to 16 that the requests take in turn.
    pub fn setCopyMatch(c: *Config, v: []const u8) error{BadSetting}!void {
        if (std.mem.indexOfScalar(u8, v, ',') == null) {
            c.enter_match = try copyMatchSetting(v);
            c.copy_n = 0;
            return;
        }
        var arms: [16]i64 = @splat(0);
        var n: usize = 0;
        var it = std.mem.splitScalar(u8, v, ',');
        while (it.next()) |one| : (n += 1) {
            if (n == arms.len) return error.BadSetting;
            arms[n] = try copyMatchSetting(one);
        }
        c.copy_arms = arms;
        c.copy_n = n;
    }

    /// The matching tokens request `n` (from 0) needs for a copy.
    pub fn copyMatchOf(c: *const Config, n: u64) i64 {
        return if (c.copy_n == 0) c.enter_match else c.copy_arms[@intCast(n % c.copy_n)];
    }

    /// COPY_TAIL, after setCopyMatch: 0 to 5 copied rows behind a stream's five drafts, one value or a comma list the
    /// requests take in turn as COPY_MATCH's. A request with a tail needs its COPY_MATCH entry off. False, and no tails,
    /// where the head's drafts or their chances are not the ones the tail's own were counted with.
    pub fn setCopyTail(c: *Config, v: []const u8) error{ BadSetting, TailNeedsCopyOff }!bool {
        var arms: [16]u32 = @splat(0);
        var n: usize = 0;
        var any = false;
        var it = std.mem.splitScalar(u8, v, ',');
        while (it.next()) |one| : (n += 1) {
            if (n == arms.len or one.len != 1 or one[0] < '0' or one[0] > '0' + copy_tail.most) return error.BadSetting;
            arms[n] = one[0] - '0';
            any = any or arms[n] > 0;
        }
        // both lists turn with the request's number: every pair they form
        for (0..n * @max(1, c.copy_n)) |r| {
            if (arms[r % n] > 0 and c.copyMatchOf(r) != copy_off) return error.TailNeedsCopyOff;
        }
        const can = c.family_mtp and c.node_probabilities and !c.speculate_early and !c.head_trees and c.fill_lanes == 0 and c.most_drafts == copy_tail.after;
        c.tail_arms = arms;
        c.tail_n = if (any and can) n else 0;
        return can or !any;
    }

    /// The tail rows request `n` (from 0) may have.
    pub fn copyTailOf(c: *const Config, n: u64) u32 {
        return if (c.tail_n == 0) 0 else c.tail_arms[@intCast(n % c.tail_n)];
    }

    pub fn deinit(c: *Config, gpa: Allocator) void {
        gpa.free(c.depth_prior);
        c.family_costs.deinit(gpa);
        c.shared_costs.deinit(gpa);
        c.lane_costs.deinit(gpa);
    }
};

/// COPY_MATCH's "off": more tokens than a match can count (proposer.zig's max_extension), so no copy opens.
pub const copy_off: i64 = 65;

/// COPY_MATCH, the matching tokens a copy needs: a whole number from 4 (the host's shortest match) to 64, or "off".
pub fn copyMatchSetting(s: []const u8) error{BadSetting}!i64 {
    if (std.mem.eql(u8, s, "off")) return copy_off;
    for (s) |c| if (!std.ascii.isDigit(c)) return error.BadSetting;
    const n = std.fmt.parseInt(i64, s, 10) catch return error.BadSetting;
    return if (n >= 4 and n <= 64) n else error.BadSetting;
}

/// A switch's environment value: unset or "0" off, "1" on, anything else refused.
pub fn switchSetting(v: ?[]const u8) error{BadSetting}!bool {
    const s = v orelse return false;
    if (std.mem.eql(u8, s, "0")) return false;
    if (std.mem.eql(u8, s, "1")) return true;
    return error.BadSetting;
}

test "setup derives widths like Python" {
    const gpa = std.testing.allocator;
    var c = try Config.init(gpa, .{ .exact_width = 64, .first_copy_rows = 16, .gpu_tokens = true, .mtp = true, .speculate = true, .drafts = 4, .hidden_rows = true, .batch_rows = 128, .max_streams = 64 }, 64, 63);
    defer c.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 15), c.first_copy);
    try std.testing.expectEqual(@as(u32, 16), c.base_width);
    try std.testing.expectEqual(@as(u32, 4), c.most_drafts);
    try std.testing.expect(c.family_mtp and c.family_streams);
}

test "COPY_MATCH: 4 to 64 or off, anything else refused; off is past every match the lookup counts" {
    try std.testing.expectEqual(@as(i64, 4), try copyMatchSetting("4"));
    try std.testing.expectEqual(@as(i64, 16), try copyMatchSetting("16"));
    try std.testing.expectEqual(@as(i64, 64), try copyMatchSetting("64"));
    try std.testing.expectEqual(copy_off, try copyMatchSetting("off"));
    for ([_][]const u8{ "", "0", "3", "65", "-8", "+8", "1_6", "8 ", "on", "99999999999999999999" }) |v| try std.testing.expectError(error.BadSetting, copyMatchSetting(v));
    try std.testing.expect(copy_off > (@import("proposer.zig").Params{}).max_extension);
}

test "COPY_MATCH as a list: the requests take its values in turn; a bad entry, 17 of them or an empty one refused" {
    const gpa = std.testing.allocator;
    var c = try Config.init(gpa, .{ .exact_width = 6 }, 6, 5);
    defer c.deinit(gpa);
    try std.testing.expectEqual(@as(i64, 8), c.copyMatchOf(5));
    try c.setCopyMatch("8,16,off");
    for ([_]i64{ 8, 16, copy_off, 8, 16 }, 0..) |want, n| try std.testing.expectEqual(want, c.copyMatchOf(n));
    for ([_][]const u8{ ",", "8,", ",8", "8,3", "8, 16", "8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8" }) |v| {
        try std.testing.expectError(error.BadSetting, c.setCopyMatch(v));
        try std.testing.expectEqual(@as(usize, 3), c.copy_n); // a refused value changes nothing
    }
    try c.setCopyMatch("12");
    for (0..3) |n| try std.testing.expectEqual(@as(i64, 12), c.copyMatchOf(n));
}

test "KEEP_DRAFTS and RATE_BLEND: 0 and 1 only, unset off, and off where shared rounds do not draft by chances" {
    try std.testing.expect(!try switchSetting(null));
    try std.testing.expect(!try switchSetting("0"));
    try std.testing.expect(try switchSetting("1"));
    for ([_][]const u8{ "", "2", "on" }) |v| try std.testing.expectError(error.BadSetting, switchSetting(v));
    const gpa = std.testing.allocator;
    var m: Model = .{ .exact_width = 6, .mtp = true, .speculate = true, .drafts = 5, .hidden_rows = true, .batch_rows = 16, .max_streams = 4, .draft_probabilities = true, .draft_streams = true };
    var c = try Config.init(gpa, m, 6, 5);
    defer c.deinit(gpa);
    try std.testing.expect(!c.keep_drafts and !c.rate_blend);
    try std.testing.expect(c.setDraftRules(true, false));
    try std.testing.expect(c.keep_drafts and !c.rate_blend);
    try std.testing.expect(c.setDraftRules(false, true));
    try std.testing.expect(!c.keep_drafts and c.rate_blend);
    m.mtp = false; // drafts off
    var plain = try Config.init(gpa, m, 6, 5);
    defer plain.deinit(gpa);
    try std.testing.expect(!plain.setDraftRules(true, true));
    try std.testing.expect(!plain.keep_drafts and !plain.rate_blend);
}

test "COPY_TAIL: 0 to 5 or a list, only for requests whose copies are off, only behind a head of five drafts with chances" {
    const gpa = std.testing.allocator;
    var m: Model = .{ .exact_width = 6, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 5, .hidden_rows = true, .batch_rows = 16, .max_streams = 4, .draft_probabilities = true, .draft_streams = true };
    var c = try Config.init(gpa, m, 16, 15);
    defer c.deinit(gpa);
    for (0..3) |n| try std.testing.expectEqual(@as(u32, 0), c.copyTailOf(n));
    try std.testing.expect(try c.setCopyTail("0")); // beside a copier
    try std.testing.expectError(error.TailNeedsCopyOff, c.setCopyTail("5"));
    try c.setCopyMatch("16,off,off");
    try std.testing.expect(try c.setCopyTail("0,0,5"));
    for ([_]u32{ 0, 0, 5, 0, 0, 5 }, 0..) |want, n| try std.testing.expectEqual(want, c.copyTailOf(n));
    for ([_][]const u8{ "5", "0,5", "5,0,0", "0,0,0,5" }) |v| try std.testing.expectError(error.TailNeedsCopyOff, c.setCopyTail(v));
    for ([_][]const u8{ "", ",", "6", "-1", "05", "off", "0,", "0, 5", "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" }) |v| try std.testing.expectError(error.BadSetting, c.setCopyTail(v));
    try std.testing.expectEqual(@as(usize, 3), c.tail_n); // a refused value changes nothing
    try c.setCopyMatch("off");
    try std.testing.expect(try c.setCopyTail("3"));
    try std.testing.expectEqual(@as(u32, 3), c.copyTailOf(7));
    try std.testing.expect(try c.setCopyTail("0"));
    try std.testing.expectEqual(@as(usize, 0), c.tail_n);
    m.drafts = 4;
    var four = try Config.init(gpa, m, 16, 15);
    defer four.deinit(gpa);
    try four.setCopyMatch("off");
    try std.testing.expect(!try four.setCopyTail("5"));
    try std.testing.expectEqual(@as(u32, 0), four.copyTailOf(0));
}
