//! Compatibility layer exposing the HIP runtime (`gpu` -> `hip/root.zig`) under the `cuda` module surface used by
//! `zig/src/families/dsv41/card/{card,fill_card,sched,round_main,fill_main}.zig` when building with `-Dcard-hip=true`.
//!
//! No NVIDIA library or CUDA header is referenced here. Differences from CUDA are handled explicitly:
//! - `Driver.openPath` maps default/legacy CUDA soname strings to `libamdhip64.so.7` (with `/opt/rocm/lib/` fallback).
//! - `Driver.capability` and `Context.init` locate the discrete card by arch (`TF_CARD_HIP_ARCH`, default `gfx1201`,
//!   or explicit ordinal `TF_CARD_HIP_DEVICE`), returning synthetic capability 86 when the target arch matches and 0
//!   otherwise so `card.zig` rejects non-matching GPUs with `error.WrongCard`.
//! - `Context.init`/`makeCurrent` save the calling thread's previous HIP device (`hipGetDevice`) and
//!   `Driver.api.cuCtxSetCurrent(null)` restores it via `hipSetDevice` so `card.zig`'s `enter()`/`leave()` does not
//!   leave rank 0's main thread bound to the discrete card instead of the iGPU.
//! - `Registered.init` wraps `HostBuffer.register` + `device()`; if the slab was already registered in this process
//!   (e.g. by rank 0's iGPU side via `hipHostRegisterPortable | hipHostRegisterMapped`, returning
//!   `hipErrorHostMemoryAlreadyRegistered` = 712), it queries `hipHostGetDevicePointer` and marks `owned = false` so
//!   `deinit()` does not prematurely unregister the shared slab.
//! - `Stream.initFirst` resolves `hipStreamCreateWithPriority` (falling back to non-blocking stream creation).
//! - `Stream.writeValue` resolves `hipStreamWriteValue32` (flags = `hipStreamWriteValueDefault` = 0).

const std = @import("std");
const hip = @import("gpu");

pub const abi = hip.abi;
pub const Error = hip.Error;
pub const Usage = hip.Usage;
pub const usage = hip.usage;
pub const Dim3 = hip.Dim3;
pub const Args = hip.Args;
pub const Config = hip.Config;

/// True on the HIP compatibility backend (card.zig uses it to avoid NVIDIA-only stored checks).
pub const is_hip = true;

const default_hip_soname = "libamdhip64.so.7";
const fallback_hip_path = "/opt/rocm/lib/libamdhip64.so.7";
const default_card_arch = "gfx1201";
const hip_error_invalid_value: abi.Result = 1;
const hip_error_host_memory_already_registered: abi.Result = 712;
const hip_stream_write_value_default: c_uint = 0;

const HipGetDeviceFn = *const fn (*c_int) callconv(.c) abi.Result;
const HipStreamCreateWithPriorityFn = *const fn (*abi.Stream, c_uint, c_int) callconv(.c) abi.Result;
const HipStreamWriteValue32Fn = *const fn (abi.Stream, abi.Ptr, u32, c_uint) callconv(.c) abi.Result;

threadlocal var saved_prev_device: ?c_int = null;

fn envSlice(name: [:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.span(raw);
    return if (s.len == 0) null else s;
}

fn targetCardArch() []const u8 {
    return envSlice("TF_CARD_HIP_ARCH") orelse default_card_arch;
}

fn baseArch(full: []const u8) []const u8 {
    return full[0 .. std.mem.indexOfScalar(u8, full, ':') orelse full.len];
}

fn isLegacyCudaPath(path: []const u8) bool {
    if (path.len == 0) return true;
    return std.mem.endsWith(u8, path, "cuda.so.1") or std.mem.endsWith(u8, path, "cuda.so");
}

fn openHipDriver(path: []const u8) Error!hip.Driver {
    if (isLegacyCudaPath(path)) {
        return hip.Driver.openPath(default_hip_soname) catch |err| switch (err) {
            error.DriverUnavailable => hip.Driver.openPath(fallback_hip_path),
            else => err,
        };
    }
    return hip.Driver.openPath(path);
}

fn archMatches(inner: *const hip.Driver, ordinal: c_int, want: []const u8) bool {
    const ctx: hip.Context = .{ .d = inner, .device = ordinal };
    var buf: [256]u8 = undefined;
    const full = ctx.arch(&buf) catch return false;
    return std.mem.eql(u8, baseArch(full), want);
}

fn findCardDevice(inner: *const hip.Driver) ?c_int {
    const count = inner.deviceCount() catch return null;
    if (count <= 0) return null;
    const want = targetCardArch();
    if (envSlice("TF_CARD_HIP_DEVICE")) |ord_str| {
        const ord = std.fmt.parseInt(c_int, ord_str, 10) catch return null;
        if (ord < 0 or ord >= count) return null;
        return if (archMatches(inner, ord, want)) ord else null;
    }
    var i: c_int = 0;
    while (i < count) : (i += 1) {
        if (archMatches(inner, i, want)) return i;
    }
    return null;
}

/// Method-compatible shim for the direct `d.api.cu*` calls in `card.zig`, `fill_card.zig`, `sched.zig`,
/// `round_main.zig`, and `fill_main.zig`. Stored by value inside `Driver` so moving `Driver` stays valid.
pub const ApiCompat = struct {
    raw: abi.Api,

    pub fn cuCtxSetCurrent(self: ApiCompat, ctx: ?*anyopaque) abi.Result {
        if (ctx == null) {
            if (saved_prev_device) |prev| {
                saved_prev_device = null;
                return self.raw.hipSetDevice(prev);
            }
        }
        return abi.success;
    }

    pub fn cuMemcpyDtoH_v2(self: ApiCompat, dst: ?*anyopaque, src: abi.DevicePtr, n: usize) abi.Result {
        if (n == 0) return abi.success;
        return self.raw.hipMemcpyDtoH(dst orelse return hip_error_invalid_value, abi.ptr(src), n);
    }

    pub fn cuMemcpyHtoDAsync_v2(self: ApiCompat, dst: abi.DevicePtr, src: ?*const anyopaque, n: usize, stream: abi.Stream) abi.Result {
        if (n == 0) return abi.success;
        return self.raw.hipMemcpyHtoDAsync(abi.ptr(dst), @constCast(src orelse return hip_error_invalid_value), n, stream);
    }

    pub fn cuMemcpyDtoHAsync_v2(self: ApiCompat, dst: ?*anyopaque, src: abi.DevicePtr, n: usize, stream: abi.Stream) abi.Result {
        if (n == 0) return abi.success;
        return self.raw.hipMemcpyDtoHAsync(dst orelse return hip_error_invalid_value, abi.ptr(src), n, stream);
    }

    pub fn cuMemcpyDtoDAsync_v2(self: ApiCompat, dst: abi.DevicePtr, src: abi.DevicePtr, n: usize, stream: abi.Stream) abi.Result {
        if (n == 0) return abi.success;
        return self.raw.hipMemcpyDtoDAsync(abi.ptr(dst), abi.ptr(src), n, stream);
    }

    pub fn cuMemsetD32Async(self: ApiCompat, dst: abi.DevicePtr, value: u32, count: usize, stream: abi.Stream) abi.Result {
        if (count == 0) return abi.success;
        return self.raw.hipMemsetD32Async(abi.ptr(dst), @bitCast(value), count, stream);
    }

    pub fn cuStreamSynchronize(self: ApiCompat, stream: abi.Stream) abi.Result {
        return self.raw.hipStreamSynchronize(stream);
    }

    pub fn cuStreamQuery(self: ApiCompat, stream: abi.Stream) abi.Result {
        return self.raw.hipStreamQuery(stream);
    }
};

pub const Driver = struct {
    inner: hip.Driver,
    api: ApiCompat,
    hip_get_device: ?HipGetDeviceFn,
    hip_stream_create_with_priority: ?HipStreamCreateWithPriorityFn,
    hip_stream_write_value32: ?HipStreamWriteValue32Fn,
    card_device: ?c_int,

    pub fn open() Error!Driver {
        return openPath(default_hip_soname);
    }

    pub fn openPath(path: []const u8) Error!Driver {
        var inner = try openHipDriver(path);
        errdefer inner.close();
        const get_dev = inner.lib.lookup(HipGetDeviceFn, "hipGetDevice");
        const stream_prio = inner.lib.lookup(HipStreamCreateWithPriorityFn, "hipStreamCreateWithPriority");
        const write_val = inner.lib.lookup(HipStreamWriteValue32Fn, "hipStreamWriteValue32");
        const card_dev = findCardDevice(&inner);
        return .{
            .inner = inner,
            .api = .{ .raw = inner.api },
            .hip_get_device = get_dev,
            .hip_stream_create_with_priority = stream_prio,
            .hip_stream_write_value32 = write_val,
            .card_device = card_dev,
        };
    }

    pub fn close(self: *Driver) void {
        self.inner.close();
    }

    pub fn check(self: *const Driver, res: abi.Result, what: []const u8) Error!void {
        return self.inner.check(res, what);
    }

    pub fn errorName(self: *const Driver, res: abi.Result) []const u8 {
        return self.inner.errorName(res);
    }

    pub fn errorText(self: *const Driver, res: abi.Result) []const u8 {
        return self.inner.errorText(res);
    }

    pub fn version(self: *const Driver) Error!c_int {
        return self.inner.version();
    }

    pub fn deviceCount(self: *const Driver) Error!c_int {
        return self.inner.deviceCount();
    }

    /// Maps a validated `gfx1201` (or `TF_CARD_HIP_ARCH`) card to synthetic capability 86 so `card.zig`'s
    /// `cap < 86 or cap >= 90` gate accepts the R9700 card and refuses non-matching GPUs with `error.WrongCard`.
    pub fn capability(self: *const Driver, ordinal: c_int) Error!u32 {
        if (ordinal < 0) return error.Invalid;
        if (ordinal == 0) {
            return if (self.card_device != null) 86 else 0;
        }
        const n = try self.deviceCount();
        if (ordinal >= n) return error.Invalid;
        return if (archMatches(&self.inner, ordinal, targetCardArch())) 86 else 0;
    }

    fn resolveOrdinal(self: *const Driver, ordinal: c_int) Error!c_int {
        if (ordinal < 0) return error.Invalid;
        if (ordinal == 0) return self.card_device orelse error.Unsupported;
        return ordinal;
    }
};

pub const Context = struct {
    d: *const Driver,
    inner: hip.Context,
    device: c_int,

    fn savePrevDevice(d: *const Driver) void {
        if (saved_prev_device != null) return;
        if (d.hip_get_device) |get_dev| {
            var prev: c_int = 0;
            if (get_dev(&prev) == abi.success) saved_prev_device = prev;
        }
    }

    pub fn init(d: *const Driver, ordinal: c_int) Error!Context {
        const resolved = try d.resolveOrdinal(ordinal);
        savePrevDevice(d);
        const inner = try hip.Context.init(&d.inner, resolved);
        return .{ .d = d, .inner = inner, .device = resolved };
    }

    pub fn deinit(self: *Context) void {
        self.inner.deinit();
        if (saved_prev_device) |prev| {
            saved_prev_device = null;
            _ = self.d.inner.api.hipSetDevice(prev);
        }
        self.* = undefined;
    }

    pub fn makeCurrent(self: *const Context) Error!void {
        savePrevDevice(self.d);
        try self.inner.makeCurrent();
    }

    pub fn synchronize(self: *const Context) Error!void {
        return self.inner.synchronize();
    }

    pub fn attribute(self: *const Context, a: abi.DeviceAttribute) Error!c_int {
        return self.inner.attribute(a);
    }

    pub fn name(self: *const Context, buf: []u8) Error![]const u8 {
        return self.inner.name(buf);
    }

    pub const MemInfo = hip.Context.MemInfo;

    pub fn memInfo(self: *const Context) Error!MemInfo {
        return self.inner.memInfo();
    }
};

pub const DeviceBuffer = struct {
    d: *const Driver,
    inner: hip.DeviceBuffer,
    ptr: abi.DevicePtr,
    len: usize,

    pub fn alloc(d: *const Driver, len: usize) Error!DeviceBuffer {
        const inner = try hip.DeviceBuffer.alloc(&d.inner, len);
        return .{ .d = d, .inner = inner, .ptr = inner.ptr, .len = inner.len };
    }

    pub fn fromHost(d: *const Driver, bytes: []const u8) Error!DeviceBuffer {
        const inner = try hip.DeviceBuffer.fromHost(&d.inner, bytes);
        return .{ .d = d, .inner = inner, .ptr = inner.ptr, .len = inner.len };
    }

    pub fn free(self: *DeviceBuffer) void {
        self.inner.free();
        self.* = undefined;
    }

    pub fn at(self: DeviceBuffer, offset: usize) Error!abi.DevicePtr {
        return self.inner.at(offset);
    }

    pub fn upload(self: DeviceBuffer, offset: usize, bytes: []const u8) Error!void {
        return self.inner.upload(offset, bytes);
    }

    pub fn download(self: DeviceBuffer, offset: usize, out: []u8) Error!void {
        return self.inner.download(offset, out);
    }

    pub fn uploadAsync(self: DeviceBuffer, offset: usize, bytes: []const u8, stream: abi.Stream) Error!void {
        return self.inner.uploadAsync(offset, bytes, stream);
    }

    pub fn downloadAsync(self: DeviceBuffer, offset: usize, out: []u8, stream: abi.Stream) Error!void {
        return self.inner.downloadAsync(offset, out, stream);
    }

    pub fn copyFrom(self: DeviceBuffer, offset: usize, src: abi.DevicePtr, n: usize, stream: ?abi.Stream) Error!void {
        return self.inner.copyFrom(offset, src, n, stream);
    }

    pub fn fill8(self: DeviceBuffer, value: u8, stream: ?abi.Stream) Error!void {
        return self.inner.fill8(value, stream);
    }

    pub fn fill32(self: DeviceBuffer, value: u32, stream: ?abi.Stream) Error!void {
        return self.inner.fill32(value, stream);
    }
};

pub const HostBuffer = struct {
    d: *const Driver,
    inner: hip.HostBuffer,
    bytes: []align(16) u8,

    pub fn alloc(d: *const Driver, len: usize) Error!HostBuffer {
        const inner = try hip.HostBuffer.alloc(&d.inner, len);
        return .{ .d = d, .inner = inner, .bytes = inner.bytes };
    }

    pub fn allocMapped(d: *const Driver, len: usize) Error!HostBuffer {
        const inner = try hip.HostBuffer.allocMapped(&d.inner, len);
        return .{ .d = d, .inner = inner, .bytes = inner.bytes };
    }

    pub fn device(self: HostBuffer) Error!abi.DevicePtr {
        return self.inner.device();
    }

    pub fn free(self: *HostBuffer) void {
        self.inner.free();
        self.* = undefined;
    }

    pub fn slice(self: HostBuffer, comptime T: type) []T {
        return self.inner.slice(T);
    }
};

/// Existing host pages registered and mapped into the card's address space (`HostBuffer.register` + `device()`).
/// If the pages are already registered in the shared HIP runtime (e.g. rank 0's iGPU side already registered the slab),
/// reuses the existing registration without double-unregistering on `deinit()`.
pub const Registered = struct {
    d: *const Driver,
    inner: ?hip.HostBuffer,
    ptr: abi.DevicePtr,
    bytes: []u8,

    pub fn init(d: *const Driver, bytes: []u8) Error!Registered {
        if (bytes.len == 0 or @intFromPtr(bytes.ptr) % 16 != 0) return error.Invalid;
        const aligned: []align(16) u8 = @alignCast(bytes);
        const reg_res = d.inner.api.hipHostRegister(aligned.ptr, aligned.len, abi.host_register_portable | abi.host_register_mapped);
        if (reg_res == hip_error_host_memory_already_registered) {
            var dev_ptr: abi.Ptr = null;
            try d.check(d.inner.api.hipHostGetDevicePointer(&dev_ptr, aligned.ptr, 0), "hipHostGetDevicePointer");
            if (dev_ptr == null) return error.Invalid;
            return .{ .d = d, .inner = null, .ptr = abi.addr(dev_ptr), .bytes = bytes };
        }
        try d.check(reg_res, "hipHostRegister");
        var buf: hip.HostBuffer = .{ .d = &d.inner, .bytes = aligned, .registered = true };
        errdefer buf.free();
        const dev = try buf.device();
        return .{ .d = d, .inner = buf, .ptr = dev, .bytes = bytes };
    }

    pub fn deinit(self: *Registered) void {
        if (self.inner) |*buf| buf.free();
        self.* = undefined;
    }
};

pub const Stream = struct {
    d: *const Driver,
    inner: hip.Stream,
    handle: abi.Stream,

    pub fn init(d: *const Driver, non_blocking: bool) Error!Stream {
        const inner = try hip.Stream.init(&d.inner, non_blocking);
        return .{ .d = d, .inner = inner, .handle = inner.handle };
    }

    /// High-priority non-blocking stream (mirrors CUDA `Stream.initFirst` for fill_card's `polls` stream).
    pub fn initFirst(d: *const Driver) Error!Stream {
        if (d.hip_stream_create_with_priority) |create_prio| {
            var s: abi.Stream = null;
            const res = create_prio(&s, abi.stream_non_blocking, -1);
            if (res == abi.success and s != null) {
                return .{ .d = d, .inner = .{ .d = &d.inner, .handle = s }, .handle = s };
            }
        }
        return init(d, true);
    }

    pub fn deinit(self: *Stream) void {
        self.inner.deinit();
        self.* = undefined;
    }

    pub fn synchronize(self: Stream) Error!void {
        return self.inner.synchronize();
    }

    pub fn synchronizeFor(self: Stream, ns: u64) Error!void {
        return self.inner.synchronizeFor(ns);
    }

    pub fn done(self: Stream) Error!bool {
        return self.inner.done();
    }

    pub fn wait(self: Stream, event: Event) Error!void {
        return self.inner.wait(event.inner);
    }

    /// Stream-ordered 32-bit device/mapped write (mirrors CUDA `cuStreamWriteValue32_v2` in `fill_card.zig`).
    pub fn writeValue(self: Stream, at: abi.DevicePtr, value: u32) Error!void {
        const write_fn = self.d.hip_stream_write_value32 orelse return error.MissingSymbol;
        try self.d.check(write_fn(self.handle, abi.ptr(at), value, hip_stream_write_value_default), "hipStreamWriteValue32");
    }
};

pub const Event = struct {
    d: *const Driver,
    inner: hip.Event,
    handle: abi.Event,

    pub fn init(d: *const Driver, timing: bool) Error!Event {
        const inner = try hip.Event.init(&d.inner, timing);
        return .{ .d = d, .inner = inner, .handle = inner.handle };
    }

    pub fn deinit(self: *Event) void {
        self.inner.deinit();
        self.* = undefined;
    }

    pub fn record(self: Event, stream: Stream) Error!void {
        return self.inner.record(stream.inner);
    }

    pub fn synchronize(self: Event) Error!void {
        return self.inner.synchronize();
    }

    pub fn done(self: Event) Error!bool {
        return self.inner.done();
    }

    pub fn elapsedMs(start: Event, end: Event) Error!f32 {
        return hip.Event.elapsedMs(start.inner, end.inner);
    }
};

pub const Module = struct {
    d: *const Driver,
    inner: hip.Module,
    handle: abi.Module,

    pub fn load(d: *const Driver, image: []const u8) Error!Module {
        const inner = try hip.Module.load(&d.inner, image);
        return .{ .d = d, .inner = inner, .handle = inner.handle };
    }

    pub fn unload(self: *Module) void {
        self.inner.unload();
        self.* = undefined;
    }

    pub fn function(self: Module, name: [:0]const u8) Error!Function {
        const inner = try self.inner.function(name);
        return .{ .d = self.d, .inner = inner, .handle = inner.handle };
    }

    pub const Global = hip.Module.Global;

    pub fn global(self: Module, name: [:0]const u8) Error!Global {
        return self.inner.global(name);
    }
};

pub const Function = struct {
    d: *const Driver,
    inner: hip.Function,
    handle: abi.Function,

    pub fn attribute(self: Function, a: abi.FunctionAttribute) Error!c_int {
        return self.inner.attribute(a);
    }

    pub fn setAttribute(self: Function, a: abi.FunctionAttribute, value: c_int) Error!void {
        return self.inner.setAttribute(a, value);
    }

    pub fn occupancy(self: Function, threads: u32, shared: usize) Error!u32 {
        return self.inner.occupancy(threads, shared);
    }

    pub fn allowDynamicShared(self: Function, bytes: u32) Error!void {
        return self.inner.allowDynamicShared(bytes);
    }
};

pub const launch = struct {
    pub fn launch(f: Function, cfg: Config, stream: Stream, args: *Args) Error!void {
        return hip.launch.launch(f.inner, cfg, stream.inner, args);
    }
};

pub const graph = struct {
    pub const CaptureMode = abi.CaptureMode;

    pub fn beginCapture(stream: Stream, mode: CaptureMode) Error!void {
        return hip.graph.beginCapture(stream.inner, mode);
    }

    pub fn endCapture(stream: Stream) Error!Graph {
        const inner = try hip.graph.endCapture(stream.inner);
        return .{ .d = stream.d, .inner = inner };
    }

    pub const Graph = struct {
        d: *const Driver,
        inner: hip.graph.Graph,

        pub fn deinit(self: *Graph) void {
            self.inner.deinit();
            self.* = undefined;
        }

        pub fn instantiate(self: Graph) Error!Exec {
            const inner = try self.inner.instantiate();
            return .{ .d = self.d, .inner = inner };
        }
    };

    pub const Exec = struct {
        d: *const Driver,
        inner: hip.graph.Exec,

        pub fn deinit(self: *Exec) void {
            self.inner.deinit();
            self.* = undefined;
        }

        pub fn upload(self: Exec, stream: Stream) Error!void {
            return self.inner.upload(stream.inner);
        }

        pub fn launchOn(self: Exec, stream: Stream) Error!void {
            return self.inner.launchOn(stream.inner);
        }
    };
};

test "legacy CUDA soname detection and baseArch stripping" {
    try std.testing.expect(isLegacyCudaPath(""));
    try std.testing.expect(isLegacyCudaPath("lib" ++ "cuda.so.1"));
    try std.testing.expect(isLegacyCudaPath("/usr/lib/x86_64-linux-gnu/lib" ++ "cuda.so.1"));
    try std.testing.expect(!isLegacyCudaPath("libamdhip64.so.7"));
    try std.testing.expect(!isLegacyCudaPath("/opt/rocm/lib/libamdhip64.so.7"));
    try std.testing.expectEqualStrings("gfx1201", baseArch("gfx1201"));
    try std.testing.expectEqualStrings("gfx1201", baseArch("gfx1201:xnack-"));
}

test "Registered refuses empty or unaligned slices before touching HIP" {
    var d: Driver = undefined;
    var unaligned: [32]u8 align(16) = @splat(0);
    try std.testing.expectError(error.Invalid, Registered.init(&d, unaligned[0..0]));
    try std.testing.expectError(error.Invalid, Registered.init(&d, unaligned[1..17]));
}
