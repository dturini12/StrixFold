//! In-card hot routed experts for the HIP card path (TF_DS_CARD_HOT_PACK + optional TF_DS_CARD_HOT_MAP).
//!
//! Loads stage_hot.py's TFP5V301 (with shared -> skips slot 0) or TFP5R301 (routed-only --no-shared) pack directly
//! into the discrete card's free VRAM in contiguous strips layout [nb, kt, 8, 4*K2], masks up to TF_DS_CARD_MAX_HOT
//! (default 3) hot routed slots out of pick/wts before publishX AND groups active hot experts in the same 64-thread
//! launch, then runs our native gfx1201 WMMA hot_experts.cu kernels directly on the card stream right after w2
//! (inside the poll_wait window), accumulating in-place into g_shared.
//!
//! Zero external helper_hot process, zero group_major serialization, zero extra PCIe/TB3 traffic, and fully
//! compatible with independent 2-stream card HIP graphs and iGPU HIP graphs.
const std = @import("std");
const cuda = @import("cuda");
const slab = @import("slab.zig");
const glue = @import("glue.zig");

pub const layers_n = slab.layers; // 40
pub const experts_n = 384;
pub const hidden_d = slab.hidden; // 5120
pub const width_w = 2304;
pub const nb_gu = width_w / 128; // 18
pub const nb_dn = hidden_d / 128; // 40
pub const kt_gu = hidden_d / 16; // 320
pub const kt_dn = width_w / 16; // 144
pub const slots_n = slab.slots; // 6 routed slots
pub const max_rows = 8; // slab.max_group_rows
pub const max_p = max_rows * slots_n; // 48

pub const SplitArgs = extern struct {
    pick: u64,
    wts: u64,
    hot_map: u64,
    hot_pick: u64,
    hot_wts: u64,
    uids: u64,
    ucount: u64,
    members: u64,
    mcount: u64,
    active_p: u64,
    active_cnt: u64,
    row_hot_cnt: u64,
    epoch: u64,
    ctl: u64,
    stats: u64,
    rows: u32,
    max_hot: u32,
    e_hot: u32,
    pad0: u32 = 0,
};

pub const RotArgs = extern struct {
    xF: u64,
    hot_pick: u64,
    active_p: u64,
    active_cnt: u64,
    suh_g: u64,
    suh_u: u64,
    xg: u64,
    xu: u64,
};

pub const RunArgs = extern struct {
    xg: u64,
    xu: u64,
    xd: u64,
    tp_g: u64,
    tp_u: u64,
    tp_d: u64,
    k2_g: u64,
    k2_u: u64,
    k2_d: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    svh_d: u64,
    uids: u64,
    ucount: u64,
    members: u64,
    mcount: u64,
    hot_pick: u64,
    hot_wts: u64,
    row_hot_cnt: u64,
    z: u64,
    y_slot: u64,
    g_shared: u64,
    cnt_gu: u64,
    cnt_d: u64,
    ready: u64,
    ready_cnt: u64,
    epoch: u64,
    ctl: u64,
    rows: i32,
    skg: i32,
    p: i32,
    pad0: i32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(SplitArgs) == 136);
    std.debug.assert(@sizeOf(RotArgs) == 64);
    std.debug.assert(@sizeOf(RunArgs) == 248);
    std.debug.assert(@sizeOf(FillHotArgs) == 200);
}

pub const fill_maxjobs: i32 = 192;

pub const FillHotArgs = extern struct {
    xF: u64,
    hot_map: u64,
    pick: u64,
    wts: u64,
    order: u64,
    jobs: u64,
    meta: u64,
    xg: u64,
    xu: u64,
    xd: u64,
    g_card: u64,
    tp_g: u64,
    tp_u: u64,
    tp_d: u64,
    k2_g: u64,
    k2_u: u64,
    k2_d: u64,
    suh_g: u64,
    suh_u: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    svh_d: u64,
    rows: i32,
    e_hot: i32,
    max_hot: i32,
    maxjobs: i32,
};

pub const Layer = struct {
    e_hot: i32 = 0,
    tp: [3]u64 = @splat(0),
    k2: [3]u64 = @splat(0),
    suh_g: u64 = 0,
    suh_u: u64 = 0,
    svh_g: u64 = 0,
    svh_u: u64 = 0,
    suh_d: u64 = 0,
    svh_d: u64 = 0,
};

pub const GroupScratch = struct {
    buf: cuda.DeviceBuffer,
    hot_pick: u64,
    hot_wts: u64,
    xg: u64,
    xu: u64,
    xd: u64,
    z: u64,
    y_slot: u64,
    cnt_gu: u64,
    cnt_d: u64,
    epoch: u64,
    ctl: u64,
    ready: u64,
    ready_cnt: u64,
    uids: u64,
    ucount: u64,
    members: u64,
    mcount: u64,
    active_p: u64,
    active_cnt: u64,
    row_hot_cnt: u64,

    fn init(d: *const cuda.Driver, skg: usize) !GroupScratch {
        const align256 = struct {
            fn f(at: *usize, len: usize) usize {
                const p = std.mem.alignForward(usize, at.*, 256);
                at.* = p + len;
                return p;
            }
        }.f;
        var at: usize = 0;
        const o_pick = align256(&at, 4 * max_p);
        const o_wts = align256(&at, 4 * max_p);
        const o_xg = align256(&at, 2 * max_p * hidden_d);
        const o_xu = align256(&at, 2 * max_p * hidden_d);
        const o_xd = align256(&at, 2 * max_p * width_w);
        const o_z = align256(&at, 4 * 2 * skg * max_p * width_w);
        const o_y = align256(&at, 4 * max_p * hidden_d);
        const o_cnt_gu = align256(&at, 4 * max_p * nb_gu);
        const o_cnt_d = align256(&at, 4 * max_rows * nb_dn);
        const o_epoch = align256(&at, 4);
        const o_ctl = align256(&at, 8);
        const o_ready = align256(&at, 4 * max_p);
        const o_ready_cnt = align256(&at, 4 * max_p);
        const o_uids = align256(&at, 4 * max_p);
        const o_ucount = align256(&at, 4);
        const o_members = align256(&at, 4 * max_p * max_rows);
        const o_mcount = align256(&at, 4 * max_p);
        const o_active_p = align256(&at, 4 * max_p);
        const o_active_cnt = align256(&at, 4);
        const o_row_hot_cnt = align256(&at, 4 * max_rows);
        const total = std.mem.alignForward(usize, at, 256);

        var buf = try cuda.DeviceBuffer.alloc(d, total);
        errdefer buf.free();
        try buf.fill8(0, null);
        const base = buf.ptr;
        return .{
            .buf = buf,
            .hot_pick = base + o_pick,
            .hot_wts = base + o_wts,
            .xg = base + o_xg,
            .xu = base + o_xu,
            .xd = base + o_xd,
            .z = base + o_z,
            .y_slot = base + o_y,
            .cnt_gu = base + o_cnt_gu,
            .cnt_d = base + o_cnt_d,
            .epoch = base + o_epoch,
            .ctl = base + o_ctl,
            .ready = base + o_ready,
            .ready_cnt = base + o_ready_cnt,
            .uids = base + o_uids,
            .ucount = base + o_ucount,
            .members = base + o_members,
            .mcount = base + o_mcount,
            .active_p = base + o_active_p,
            .active_cnt = base + o_active_cnt,
            .row_hot_cnt = base + o_row_hot_cnt,
        };
    }

    fn deinit(g: *GroupScratch) void {
        g.buf.free();
    }
};

pub const Hot = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    mod: cuda.Module,
    k_split: cuda.Function,
    k_rot: cuda.Function,
    k_gu: cuda.Function,
    k_dn: cuda.Function,
    k_fill_add: cuda.Function,
    k_fill_gate: cuda.Function,
    k_fill_plan: cuda.Function,
    k_fill_rot: cuda.Function,
    k_fill_gu: cuda.Function,
    k_fill_dn: cuda.Function,
    map_buf: cuda.DeviceBuffer,
    stats_buf: cuda.DeviceBuffer,
    allocs: std.ArrayListUnmanaged(cuda.DeviceBuffer) = .empty,
    layers: [layers_n]Layer = @splat(.{}),
    grp: [slab.max_groups]GroupScratch = undefined,
    pack_id: u64 = 0,
    max_hot_small: u32 = 3,
    max_hot_large: u32 = 4,
    skg_override: ?i32 = null,
    k2_only_4_6: bool = true,
    total_hot: usize = 0,
    total_vram: u64 = 0,

    fn maxHotFor(h: *const Hot, rows: i32) u32 {
        return if (rows <= 3) h.max_hot_small else h.max_hot_large;
    }

    fn readExact(fd: std.c.fd_t, dst: []u8) !void {
        var off: usize = 0;
        while (off < dst.len) {
            const rc = std.c.read(fd, dst[off..].ptr, dst.len - off);
            if (rc <= 0) return error.HotPackTruncated;
            off += @intCast(rc);
        }
    }

    fn skipExact(fd: std.c.fd_t, n: u64) !void {
        if (n == 0) return;
        const rc = std.c.lseek(fd, @intCast(n), std.c.SEEK.CUR);
        if (rc < 0) return error.HotPackSeekFailed;
    }

    fn envPath(name: [:0]const u8) ?[:0]const u8 {
        const raw = std.c.getenv(name) orelse return null;
        if (raw[0] == 0) return null;
        return std.mem.span(raw);
    }

    fn envU32(name: [:0]const u8, default: u32) u32 {
        const s = envPath(name) orelse return default;
        return std.fmt.parseInt(u32, s, 10) catch default;
    }

    fn verifyMapFile(path: [:0]const u8, expect_pack_id: u64, expect_map: []const u8) !void {
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.HotMapOpenFailed;
        defer _ = std.c.close(fd);
        var hdr: [56]u8 = undefined;
        try readExact(fd, &hdr);
        if (!std.mem.eql(u8, hdr[0..8], "TFHOTM01")) return error.HotMapBadHeader;
        if (std.mem.readInt(u32, hdr[8..12], .little) != layers_n or std.mem.readInt(u32, hdr[12..16], .little) != experts_n) return error.HotMapBadHeader;
        const id = std.mem.readInt(u64, hdr[16..24], .little);
        if (id != expect_pack_id) {
            std.log.err("dsv41: TF_DS_CARD_HOT_MAP pack_id {x:0>16} != pack {x:0>16}", .{ id, expect_pack_id });
            return error.HotMapPackMismatch;
        }
        var table: [layers_n * experts_n * 2]u8 = undefined;
        try readExact(fd, &table);
        if (!std.mem.eql(u8, &table, expect_map)) return error.HotMapTableMismatch;
    }

    /// Transpose one expert trellis matrix from checkpoint [KT, NB, strip_row_b] to strips [NB, KT, strip_row_b].
    fn toStrips(src: []const u8, dst: []u8, kt: usize, nb: usize, k2: usize) void {
        const strip_row_b = 128 * k2; // 8 tiles * 16 * k2 bytes
        const k_row_b = nb * strip_row_b;
        for (0..kt) |k_i| {
            const s_row = src[k_i * k_row_b ..];
            for (0..nb) |b_i| {
                const d_off = (b_i * kt + k_i) * strip_row_b;
                const s_off = b_i * strip_row_b;
                @memcpy(dst[d_off .. d_off + strip_row_b], s_row[s_off .. s_off + strip_row_b]);
            }
        }
    }

    pub fn openIfEnabled(gpa: std.mem.Allocator, d: *const cuda.Driver, ctx: *const cuda.Context, route_mod: cuda.Module, hot_hsaco: []const u8) !?*Hot {
        _ = route_mod;
        const pack_path = envPath("TF_DS_CARD_HOT_PACK") orelse return null;
        const map_path = envPath("TF_DS_CARD_HOT_MAP");
        const fixed_mh: ?u32 = if (envPath("TF_DS_CARD_MAX_HOT")) |s|
            @min(std.fmt.parseInt(u32, s, 10) catch 3, slots_n)
        else
            null;
        const max_hot_small: u32 = fixed_mh orelse @min(envU32("TF_DS_CARD_MAX_HOT_SMALL", 3), slots_n);
        const max_hot_large: u32 = fixed_mh orelse @min(envU32("TF_DS_CARD_MAX_HOT_LARGE", 4), slots_n);
        const skg_override: ?i32 = if (envPath("TF_DS_CARD_HOT_SKG")) |s|
            @intCast(std.math.clamp(std.fmt.parseInt(u32, s, 10) catch 4, 1, 5))
        else
            null;
        const max_skg: usize = if (skg_override) |v| @max(@as(usize, @intCast(v)), 4) else 4;
        if (max_hot_small == 0 and max_hot_large == 0) return null;

        const room_before = try ctx.memInfo();
        const fd = std.c.open(pack_path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        if (fd < 0) {
            std.log.err("dsv41: TF_DS_CARD_HOT_PACK: cannot open {s}", .{pack_path});
            return error.HotPackOpenFailed;
        }
        defer _ = std.c.close(fd);

        var tag: [8]u8 = undefined;
        var dims_raw: [16]u8 = undefined;
        var pid_raw: [8]u8 = undefined;
        var bundle: [32]u8 = undefined;
        try readExact(fd, &tag);
        try readExact(fd, &dims_raw);
        const has_shared = if (std.mem.eql(u8, &tag, "TFP5V301"))
            true
        else if (std.mem.eql(u8, &tag, "TFP5R301"))
            false
        else
            return error.HotPackBadHeader;

        const dl = std.mem.readInt(u32, dims_raw[0..4], .little);
        const dd = std.mem.readInt(u32, dims_raw[4..8], .little);
        const dw = std.mem.readInt(u32, dims_raw[8..12], .little);
        const max_e = std.mem.readInt(u32, dims_raw[12..16], .little);
        if (dl != layers_n or dd != hidden_d or dw != width_w or max_e < 1 or max_e > 385) return error.HotPackBadHeader;
        try readExact(fd, &pid_raw);
        try readExact(fd, &bundle);
        const pack_id = std.mem.readInt(u64, &pid_raw, .little);
        if (pack_id == 0) return error.HotPackBadHeader;

        var map_bytes: [layers_n * experts_n * 2]u8 = undefined;
        try readExact(fd, &map_bytes);
        if (map_path) |mp| try verifyMapFile(mp, pack_id, &map_bytes);

        var hot_places: [layers_n]usize = @splat(0);
        var total_hot: usize = 0;
        const max_valid_place: u32 = if (has_shared) max_e - 1 else max_e;
        for (0..layers_n) |l| {
            for (0..experts_n) |e| {
                const off = (l * experts_n + e) * 2;
                const v = std.mem.readInt(i16, map_bytes[off..][0..2], .little);
                if (v == 0 or v < -1 or (v > 0 and @as(u32, @intCast(v)) > max_valid_place)) return error.HotPackBadMap;
                if (v > 0) {
                    total_hot += 1;
                    const uv: usize = @intCast(v);
                    if (uv > hot_places[l]) hot_places[l] = uv;
                }
            }
        }

        const h = try gpa.create(Hot);
        errdefer gpa.destroy(h);
        var mod = try cuda.Module.load(d, hot_hsaco);
        errdefer mod.unload();
        const k_split = try mod.function("tf_ds_card_hot_split");
        const k_rot = try mod.function("tf_ds_card_hot_rot");
        const k_gu_fast = try mod.function("tf_ds_card_hot_gu");
        const k_dn_fast = try mod.function("tf_ds_card_hot_dn");
        const k_gu_any = try mod.function("tf_ds_card_hot_gu_any");
        const k_dn_any = try mod.function("tf_ds_card_hot_dn_any");
        const k_fill_add = try mod.function("tf_ds_card_fill_add_f32");
        const k_fill_gate = try mod.function("tf_ds_card_fill_gate_logits");
        const k_fill_plan = try mod.function("tf_ds_card_fill_hot_plan");
        const k_fill_rot = try mod.function("tf_ds_card_fill_hot_rot");
        const k_fill_gu_fast = try mod.function("tf_ds_card_fill_hot_gu");
        const k_fill_dn_fast = try mod.function("tf_ds_card_fill_hot_dn");
        const k_fill_gu_any = try mod.function("tf_ds_card_fill_hot_gu_any");
        const k_fill_dn_any = try mod.function("tf_ds_card_fill_hot_dn_any");

        var map_buf = try cuda.DeviceBuffer.fromHost(d, &map_bytes);
        errdefer map_buf.free();
        var stats_buf = try cuda.DeviceBuffer.alloc(d, 16);
        errdefer stats_buf.free();
        try stats_buf.fill8(0, null);

        h.* = .{
            .gpa = gpa,
            .d = d,
            .mod = mod,
            .k_split = k_split,
            .k_rot = k_rot,
            .k_gu = k_gu_fast,
            .k_dn = k_dn_fast,
            .k_fill_add = k_fill_add,
            .k_fill_gate = k_fill_gate,
            .k_fill_plan = k_fill_plan,
            .k_fill_rot = k_fill_rot,
            .k_fill_gu = k_fill_gu_fast,
            .k_fill_dn = k_fill_dn_fast,
            .map_buf = map_buf,
            .stats_buf = stats_buf,
            .pack_id = pack_id,
            .max_hot_small = max_hot_small,
            .max_hot_large = max_hot_large,
            .skg_override = skg_override,
            .total_hot = total_hot,
        };
        errdefer h.freeAllocs();

        const stage_cap: usize = 16 << 20; // fits any single expert matrix (max k2=10 is ~7.4 MiB) or scale array
        const stage = try gpa.alloc(u8, stage_cap);
        defer gpa.free(stage);
        const strips_buf = try gpa.alloc(u8, stage_cap);
        defer gpa.free(strips_buf);

        const skip_n: usize = if (has_shared) 1 else 0;
        for (0..layers_n) |l| {
            var e_raw: [4]u8 = undefined;
            try readExact(fd, &e_raw);
            const e_l = std.mem.readInt(u32, &e_raw, .little);
            if (e_l < skip_n or e_l > max_e or hot_places[l] != e_l - skip_n) return error.HotPackLayerMismatch;
            const e_hot: usize = e_l - skip_n;

            var k2_all: [3][385]i32 = undefined;
            for (0..3) |m| {
                if (e_l > 0) try readExact(fd, std.mem.sliceAsBytes(k2_all[m][0..e_l]));
                for (k2_all[m][0..e_l], 0..) |v, ei| {
                    if (v < 2 or v > 10) return error.HotPackBadK2;
                    if (ei >= skip_n and v != 4 and v != 6) h.k2_only_4_6 = false;
                }
            }
            var tot_tr_raw: [8]u8 = undefined;
            try readExact(fd, &tot_tr_raw);
            const tot_tr = std.mem.readInt(u64, &tot_tr_raw, .little);

            const scale_specs = [_]struct { elems: usize, dst: *u64 }{
                .{ .elems = hidden_d, .dst = &h.layers[l].suh_g },
                .{ .elems = hidden_d, .dst = &h.layers[l].suh_u },
                .{ .elems = width_w, .dst = &h.layers[l].svh_g },
                .{ .elems = width_w, .dst = &h.layers[l].svh_u },
                .{ .elems = width_w, .dst = &h.layers[l].suh_d },
                .{ .elems = hidden_d, .dst = &h.layers[l].svh_d },
            };
            for (scale_specs) |sp| {
                if (has_shared) try skipExact(fd, 2 * sp.elems);
                if (e_hot > 0) {
                    const keep_b = e_hot * 2 * sp.elems;
                    if (keep_b > stage.len) return error.HotPackScaleTooBig;
                    try readExact(fd, stage[0..keep_b]);
                    const db = try cuda.DeviceBuffer.fromHost(d, stage[0..keep_b]);
                    try h.allocs.append(gpa, db);
                    sp.dst.* = db.ptr;
                    h.total_vram += keep_b;
                }
            }

            var check_tot: u64 = 0;
            var hot_tr: u64 = 0;
            for (0..3) |m| {
                for (0..e_l) |e| {
                    const nb: u64 = @as(u64, hidden_d) * @as(u64, width_w) * @as(u64, @intCast(k2_all[m][e])) / 16;
                    check_tot += nb;
                    if (e >= skip_n) hot_tr += nb;
                }
            }
            if (check_tot != tot_tr) return error.HotPackSizeMismatch;

            h.layers[l].e_hot = @intCast(e_hot);
            if (e_hot == 0) {
                try skipExact(fd, tot_tr);
                continue;
            }

            const tr_buf = try cuda.DeviceBuffer.alloc(d, @intCast(hot_tr));
            try h.allocs.append(gpa, tr_buf);
            h.total_vram += hot_tr;

            var at: u64 = 0;
            for (0..3) |m| {
                if (has_shared) {
                    const nb0: u64 = @as(u64, hidden_d) * @as(u64, width_w) * @as(u64, @intCast(k2_all[m][0])) / 16;
                    try skipExact(fd, nb0);
                }
                const kt: usize = if (m == 2) kt_dn else kt_gu;
                const nb_cnt: usize = if (m == 2) nb_dn else nb_gu;
                var ptrs: [384]u64 = undefined;
                var k2_hot: [384]i32 = undefined;
                for (skip_n..e_l) |e| {
                    const k2_u: usize = @intCast(k2_all[m][e]);
                    const nb: usize = hidden_d * width_w * k2_u / 16;
                    if (nb > stage.len) return error.HotPackExpertTooBig;
                    ptrs[e - skip_n] = tr_buf.ptr + at;
                    k2_hot[e - skip_n] = k2_all[m][e];
                    try readExact(fd, stage[0..nb]);
                    toStrips(stage[0..nb], strips_buf[0..nb], kt, nb_cnt, k2_u);
                    try tr_buf.upload(@intCast(at), strips_buf[0..nb]);
                    at += nb;
                }
                const tp_db = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(ptrs[0..e_hot]));
                try h.allocs.append(gpa, tp_db);
                const k2_db = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(k2_hot[0..e_hot]));
                try h.allocs.append(gpa, k2_db);
                h.layers[l].tp[m] = tp_db.ptr;
                h.layers[l].k2[m] = k2_db.ptr;
            }
            if (at != hot_tr) return error.HotPackSizeMismatch;
        }

        if (!h.k2_only_4_6) {
            h.k_gu = k_gu_any;
            h.k_dn = k_dn_any;
            h.k_fill_gu = k_fill_gu_any;
            h.k_fill_dn = k_fill_dn_any;
        }

        var made_g: usize = 0;
        errdefer for (h.grp[0..made_g]) |*g| g.deinit();
        for (&h.grp) |*g| {
            g.* = try GroupScratch.init(d, max_skg);
            made_g += 1;
        }

        try ctx.synchronize();
        const room_after = try ctx.memInfo();
        const mib: u64 = 1 << 20;
        std.log.info(
            "dsv41: card hot experts: pack {x:0>16} ({s}, {s}, strips, k2={s}), {d} hot routed experts across 40 layers (max_hot={d}/{d}, skg={d}), {d} MiB VRAM; free {d} -> {d} MiB",
            .{ pack_id, pack_path, if (has_shared) "TFP5V301/shared-skipped" else "TFP5R301/routed-only", if (h.k2_only_4_6) "4/6-fast" else "2..10-any", total_hot, max_hot_small, max_hot_large, skg_override orelse 0, h.total_vram / mib, room_before.free / mib, room_after.free / mib },
        );
        return h;
    }

    fn freeAllocs(h: *Hot) void {
        for (h.allocs.items) |*b| b.free();
        h.allocs.deinit(h.gpa);
    }

    pub fn report(h: *Hot) void {
        var st: [2]u64 = .{ 0, 0 };
        h.stats_buf.download(0, std.mem.asBytes(&st)) catch return;
        const pct: f64 = if (st[1] > 0) @as(f64, @floatFromInt(st[0])) * 100.0 / @as(f64, @floatFromInt(st[1])) else 0.0;
        std.log.info("dsv41: card hot experts: hot_slots={d} / {d} ({d:.1}%) across live rounds (max_hot={d}/{d}, skg={d})", .{ st[0], st[1], pct, h.max_hot_small, h.max_hot_large, h.skg_override orelse 0 });
    }

    pub fn deinit(h: *Hot) void {
        for (&h.grp) |*g| g.deinit();
        h.freeAllocs();
        h.stats_buf.free();
        h.map_buf.free();
        h.mod.unload();
        h.gpa.destroy(h);
    }

    /// Mask up to max_hot hot routed slots out of pick/wts (before publishX) AND build expert grouping metadata.
    pub fn split(h: *const Hot, stream: cuda.Stream, k: usize, l: usize, rows: i32, pick: u64, wts: u64) cuda.Error!void {
        const g = &h.grp[k];
        var args: cuda.Args = .{};
        args.add(SplitArgs{
            .pick = pick,
            .wts = wts,
            .hot_map = h.map_buf.ptr + l * experts_n * 2,
            .hot_pick = g.hot_pick,
            .hot_wts = g.hot_wts,
            .uids = g.uids,
            .ucount = g.ucount,
            .members = g.members,
            .mcount = g.mcount,
            .active_p = g.active_p,
            .active_cnt = g.active_cnt,
            .row_hot_cnt = g.row_hot_cnt,
            .epoch = g.epoch,
            .ctl = g.ctl,
            .stats = h.stats_buf.ptr,
            .rows = @intCast(rows),
            .max_hot = h.maxHotFor(rows),
            .e_hot = @intCast(h.layers[l].e_hot),
        });
        try cuda.launch.launch(h.k_split, .{ .grid = .{ .x = 1 }, .block = .{ .x = 64 } }, stream, &args);
    }

    /// Execute native gfx1201 hot routed experts on the card's own stream right after w2, accumulating into g_shared.
    pub fn run(h: *const Hot, stream: cuda.Stream, k: usize, l: usize, rows: i32, xF: u64, g_shared: u64) cuda.Error!void {
        const lay = &h.layers[l];
        if (lay.e_hot <= 0) return;
        const g = &h.grp[k];

        var a_rot: cuda.Args = .{};
        a_rot.add(RotArgs{
            .xF = xF,
            .hot_pick = g.hot_pick,
            .active_p = g.active_p,
            .active_cnt = g.active_cnt,
            .suh_g = lay.suh_g,
            .suh_u = lay.suh_u,
            .xg = g.xg,
            .xu = g.xu,
        });
        try cuda.launch.launch(h.k_rot, .{ .grid = .{ .x = 64 }, .block = .{ .x = 128 } }, stream, &a_rot);

        const skg: i32 = h.skg_override orelse (if (rows <= 3) @as(i32, 4) else @as(i32, 2));
        const mh = h.maxHotFor(rows);
        if (mh == 0) return;
        const maxu: u32 = @intCast(@min(rows * @as(i32, @intCast(mh)), lay.e_hot));
        const run_args = RunArgs{
            .xg = g.xg,
            .xu = g.xu,
            .xd = g.xd,
            .tp_g = lay.tp[0],
            .tp_u = lay.tp[1],
            .tp_d = lay.tp[2],
            .k2_g = lay.k2[0],
            .k2_u = lay.k2[1],
            .k2_d = lay.k2[2],
            .svh_g = lay.svh_g,
            .svh_u = lay.svh_u,
            .suh_d = lay.suh_d,
            .svh_d = lay.svh_d,
            .uids = g.uids,
            .ucount = g.ucount,
            .members = g.members,
            .mcount = g.mcount,
            .hot_pick = g.hot_pick,
            .hot_wts = g.hot_wts,
            .row_hot_cnt = g.row_hot_cnt,
            .z = g.z,
            .y_slot = g.y_slot,
            .g_shared = g_shared,
            .cnt_gu = g.cnt_gu,
            .cnt_d = g.cnt_d,
            .ready = g.ready,
            .ready_cnt = g.ready_cnt,
            .epoch = g.epoch,
            .ctl = g.ctl,
            .rows = rows,
            .skg = skg,
            .p = rows * slots_n,
        };
        var a_gu: cuda.Args = .{};
        a_gu.add(run_args);
        try cuda.launch.launch(h.k_gu, .{ .grid = .{ .x = maxu, .y = nb_gu, .z = @intCast(2 * skg) }, .block = .{ .x = 128 } }, stream, &a_gu);
        var a_dn: cuda.Args = .{};
        a_dn.add(run_args);
        try cuda.launch.launch(h.k_dn, .{ .grid = .{ .x = maxu, .y = nb_dn, .z = 1 }, .block = .{ .x = 128 } }, stream, &a_dn);
    }

    /// Vectorized dst[i] += src[i] (fp32).
    pub fn fillAddFn(k_add: cuda.Function, stream: cuda.Stream, dst: u64, src: u64, n_floats: u32) cuda.Error!void {
        const n4 = n_floats / 4;
        const blocks: u32 = @min(@as(u32, 4096), (n4 + 255) / 256);
        var args: cuda.Args = .{};
        args.add(dst);
        args.add(src);
        args.add(n_floats);
        try cuda.launch.launch(k_add, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, stream, &args);
    }

    /// Run in-card hot routed experts for a CARD_PREFILL=1 part (rows <= 1024), reusing `work` (184 MiB) and
    /// accumulating directly into `g_card` (which already holds the shared expert's fp32 output).
    pub fn fillHotLayer(
        h: *const Hot,
        stream: cuda.Stream,
        k_route: cuda.Function,
        l: usize,
        rows: i32,
        xF: u64,
        gate_w: u64,
        gate_b: u64,
        work: u64,
        g_card: u64,
        max_hot: i32,
    ) cuda.Error!void {
        const lay = &h.layers[l];
        if (lay.e_hot <= 0 or max_hot <= 0) return;

        // Scratch layout inside fill_card's 184 MiB work buffer (total 151 MiB for rows <= 1024):
        const logits = work; // 1.5 MiB
        const pick = work + (2 << 20); // 24 KiB
        const wts = pick + (64 << 10); // 24 KiB
        const order = wts + (64 << 10); // 24 KiB
        const jobs = order + (64 << 10); // 6 KiB
        const meta = jobs + (64 << 10); // 2 KiB
        const xg = work + (4 << 20); // 60 MiB
        const xu = work + (64 << 20); // 60 MiB
        const xd = work + (124 << 20); // 27 MiB

        // 1. Exact aux_gate.hip bf16-WMMA router logits on R9700
        var a_gate: cuda.Args = .{};
        a_gate.add(xF);
        a_gate.add(gate_w);
        a_gate.add(logits);
        a_gate.add(rows);
        try cuda.launch.launch(h.k_fill_gate, .{ .grid = .{ .x = @intCast(@divTrunc(rows + 127, 128)), .y = experts_n / 64, .z = 1 }, .block = .{ .x = 256 } }, stream, &a_gate);

        // 2. Exact route_row<0> selection (top-6 routed experts)
        var a_route: cuda.Args = .{};
        a_route.add(glue.RoutePartsArgs{ .s = logits, .bias = gate_b, .pick = pick, .wts = wts, .scale = 1.5, .shared_id = 384, .ne = experts_n, .topk = slots_n, .slots = slots_n, .kc = 0 });
        try cuda.launch.launch(k_route, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = glue.route_parts_block } }, stream, &a_route);

        // 3. Filter hot slots & build compact expert jobs (<= 64 rows/job)
        const fargs = FillHotArgs{
            .xF = xF,
            .hot_map = h.map_buf.ptr + l * experts_n * 2,
            .pick = pick,
            .wts = wts,
            .order = order,
            .jobs = jobs,
            .meta = meta,
            .xg = xg,
            .xu = xu,
            .xd = xd,
            .g_card = g_card,
            .tp_g = lay.tp[0],
            .tp_u = lay.tp[1],
            .tp_d = lay.tp[2],
            .k2_g = lay.k2[0],
            .k2_u = lay.k2[1],
            .k2_d = lay.k2[2],
            .suh_g = lay.suh_g,
            .suh_u = lay.suh_u,
            .svh_g = lay.svh_g,
            .svh_u = lay.svh_u,
            .suh_d = lay.suh_d,
            .svh_d = lay.svh_d,
            .rows = rows,
            .e_hot = lay.e_hot,
            .max_hot = max_hot,
            .maxjobs = fill_maxjobs,
        };
        var a_plan: cuda.Args = .{};
        a_plan.add(fargs);
        try cuda.launch.launch(h.k_fill_plan, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, stream, &a_plan);

        // 4. Rotate only active hot slots
        var a_rot: cuda.Args = .{};
        a_rot.add(fargs);
        try cuda.launch.launch(h.k_fill_rot, .{ .grid = .{ .x = 64 }, .block = .{ .x = 256 } }, stream, &a_rot);

        // 5. Batched gfx1201 WMMA gate+up+SwiGLU -> xd
        var a_gu: cuda.Args = .{};
        a_gu.add(fargs);
        try cuda.launch.launch(h.k_fill_gu, .{ .grid = .{ .x = @intCast(fill_maxjobs), .y = nb_gu, .z = 1 }, .block = .{ .x = 256 } }, stream, &a_gu);

        // 6. Batched gfx1201 WMMA down -> atomic f32 add into g_card
        var a_dn: cuda.Args = .{};
        a_dn.add(fargs);
        try cuda.launch.launch(h.k_fill_dn, .{ .grid = .{ .x = @intCast(fill_maxjobs), .y = nb_dn, .z = 1 }, .block = .{ .x = 128 } }, stream, &a_dn);
    }
};
