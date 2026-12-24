//! COPY_TAIL: copied tokens behind a head's full block of drafts, in the same round. When the five drafts of a round go on
//! with a text already in the context, the tokens that followed there are likely the next ones too. The target draws every
//! row as before, so a tail changes how many tokens a round lands, never which.
const std = @import("std");

/// The drafts a tail follows: the head's whole block, all of them held.
pub const after = 5;
/// The copied rows of a tail at most.
pub const most = 5;
/// The matching tokens a tail needs, the five drafts included.
pub const least_match = 8;
/// A row's least chance of landing.
pub const least_chance = 0.7;
/// Five drafts that agree with an earlier text land together at least this often, whatever the head says of them.
const agreed = 0.9;

/// The chance that copied token 1 .. 5 lands with every one before it, by matching tokens (from 8, 12, 16, 24, 32, 64 on):
/// counted on recorded coding sessions of one month and frozen before another month was scored with it.
const bins = [_]u32{ 8, 12, 16, 24, 32, 64 };
const chances = [bins.len][most]f64{
    .{ 0.7933728468234859, 0.656321541026116, 0.5545619559177626, 0.4724171142804223, 0.4040822374513799 },
    .{ 0.8714846665584942, 0.7567418465033263, 0.6673957488236248, 0.5961642057439559, 0.5374914814213857 },
    .{ 0.9121140009518743, 0.8401970939835942, 0.7771326184943588, 0.7193146504661385, 0.667168733727148 },
    .{ 0.920557509860356, 0.8503713179120919, 0.7936609458835234, 0.7452474860533703, 0.7011512631915574 },
    .{ 0.9378971615475471, 0.8820473627671571, 0.8314939420337878, 0.7850771475450139, 0.7427168121255525 },
    .{ 0.9837245142345419, 0.9683757835766499, 0.9537663744090634, 0.9395943103484182, 0.9258283524585043 },
};

/// The chance of a tail's rows after `match` matching tokens, given that the five drafts land.
pub fn row(match: u32) ?*const [most]f64 {
    var at: ?usize = null;
    for (bins, 0..) |b, i| {
        if (match >= b) at = i;
    }
    return if (at) |i| &chances[i] else null;
}

/// The chances of a tail's rows after `match` tokens, the head giving its five drafts `five` together: into `out` for up
/// to out.len rows, those from least_chance on; how many.
pub fn rows(match: u32, five: f64, out: []f64) usize {
    const t = row(match) orelse return 0;
    const lead = @max(five, agreed); // (@max of a NaN is the other)
    for (out, 0..) |*o, j| {
        if (j == most or !(lead * t[j] >= least_chance)) return j;
        o.* = lead * t[j];
    }
    return out.len;
}

test "a tail's rows by match and the head's chance" {
    var out: [most]f64 = undefined;
    try std.testing.expectEqual(@as(usize, 0), rows(7, 1.0, &out));
    const want = [_][3]usize{ .{ 1, 1, 1 }, .{ 2, 2, 1 }, .{ 4, 3, 2 }, .{ 5, 4, 3 }, .{ 5, 5, 4 }, .{ 5, 5, 5 } };
    for (bins, want) |b, w| for ([_]f64{ 1.0, 0.95, 0.2 }, w) |five, n| {
        try std.testing.expectEqual(n, rows(b, five, &out));
        for (out[0..n], 0..) |p, j| try std.testing.expect(p >= least_chance and (j == 0 or p < out[j - 1]));
    };
    try std.testing.expectEqual(@as(usize, 2), rows(64, 1.0, out[0..2]));
    try std.testing.expectEqual(rows(16, 0.9, &out), rows(16, std.math.nan(f64), &out));
}
