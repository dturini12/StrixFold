//! COPY_MATCH through LaneHost: requests take a list's values in turn, their replies stay the same and their telemetry names the value.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;

const gpa = std.testing.allocator;

const Box = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    telemetry: std.ArrayList(u8) = .empty,
    done: bool = false,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (e.*) {
            .tokens => |t| b.tokens.appendSlice(gpa, t) catch {},
            .finished => |f| {
                b.telemetry.appendSlice(gpa, f.stats.telemetry_json) catch {};
                b.done = true;
            },
            else => {},
        }
    }

    fn wait(b: *Box) void {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) return;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }

    fn deinit(b: *Box) void {
        b.tokens.deinit(gpa);
        b.telemetry.deinit(gpa);
    }
};

const Said = struct { copy_match: i64, copy_slot: u64, copy_drafted: i64, copy_kept: i64 };

/// `n` requests of one prompt, one after another, on a host whose COPY_MATCH is `setting` (null: unset).
fn serve(setting: ?[]const u8, boxes: []Box) !void {
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    if (setting) |v| try cfg.setCopyMatch(v);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .cycle_after = 20, .probe_prompt = 11 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    try host.start();
    defer host.stop();
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5 };
    const request: api.Request = .{ .prompt = &prompt, .max_tokens = 160 };
    for (boxes, 1..) |*b, id| {
        try host.engine().submit(id, &request, .{ .ctx = b, .event = Box.event });
        b.wait();
    }
}

test "COPY_MATCH as a list: requests take its values in turn, the same reply each, the value and its copies in the telemetry" {
    var boxes: [7]Box = @splat(.{});
    defer for (&boxes) |*b| b.deinit();
    try serve("8,32,off", &boxes);
    var drafted: [3]i64 = undefined;
    for (&boxes, 0..) |*b, i| {
        try std.testing.expectEqual(@as(usize, 160), b.tokens.items.len);
        try std.testing.expectEqualSlices(u32, boxes[0].tokens.items, b.tokens.items);
        const said = try std.json.parseFromSlice(Said, gpa, b.telemetry.items, .{ .ignore_unknown_fields = true });
        defer said.deinit();
        try std.testing.expectEqual(([_]i64{ 8, 32, 0 })[i % 3], said.value.copy_match);
        try std.testing.expectEqual(@as(u64, i), said.value.copy_slot);
        try std.testing.expect(said.value.copy_kept <= said.value.copy_drafted);
        if (i < 3) drafted[i] = said.value.copy_drafted else try std.testing.expectEqual(drafted[i % 3], said.value.copy_drafted);
    }
    try std.testing.expect(drafted[0] > drafted[1] and drafted[1] > 0 and drafted[2] == 0);
}

test "COPY_MATCH unset or 8 leaves the telemetry as it was; another value names itself" {
    for ([_]?[]const u8{ null, "8", "16" }) |setting| {
        var boxes: [1]Box = @splat(.{});
        defer boxes[0].deinit();
        try serve(setting, &boxes);
        const named = std.mem.indexOf(u8, boxes[0].telemetry.items, "\"copy_match\": 16") != null;
        try std.testing.expectEqual(setting != null and setting.?.len == 2, named);
        if (!named) try std.testing.expectEqual(@as(usize, 0), boxes[0].telemetry.items.len);
    }
}
