//! The resident F5T up slot against the host codec: a row batch, the padded tail and the f32 reference.
const std = @import("std");
const mtl = @import("metal");
const c = @import("contract").spec;
const g = @import("contract").gates;
const k3 = @import("kimi_k3");
const metallib = @import("kimi_metallib");

const record_m: u32 = 128;
const record_d: u32 = 112;
const max_rows: u32 = 5;
const guard_bytes: usize = 64;
const guard_fill: u8 = 0xA5;
const name = "metal kimi f5t up slot";

pub fn spec() c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .out = .bf16,
        .served = &.{.{ .rows = max_rows, .n = record_m, .k = record_d }},
        .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "the host codec and the slot sum the record in f32; the bf16 output's rounding is not a proven f32 bound" },
    };
}

fn depth(s: c.Shape) usize {
    return s.k;
}

pub const Case = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    lib: mtl.Library,
    k: k3.kernels.Kernels,
    bank_bytes: []u8,
    bank_buf: mtl.Buffer,
    tvm: mtl.Buffer,
    refs: mtl.Buffer,
    xb: mtl.Buffer,
    yb: mtl.Buffer,
    slots: mtl.Buffer,
    nslots: mtl.Buffer,
    pairs: mtl.Buffer,
    rec: k3.f5t.Record,
    entries: []const k3.f5t.Entry,
    masks: []const u32,
    inbuf: []u8,
    want: [max_rows * record_m]f64 = undefined,
    mag: [max_rows * record_m]f64 = undefined,
    rows: u32 = 0,
    broken: bool,
    v: g.VTable,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, builtin: bool, broken: bool) !Case {
        const lib = try mtl.Library.fromBytes(device, metallib.bytes);
        errdefer lib.deinit();
        var k = try k3.kernels.Kernels.init(device, lib);
        errdefer k.deinit();
        const rec: []const u8 = k3.f5t.synth_record;
        const pool_off = std.mem.alignForward(usize, 128, 64);
        const total = pool_off + rec.len;
        const bytes = try a.alignedAlloc(u8, .of(usize), std.mem.alignForward(usize, total, 64));
        errdefer a.free(bytes);
        @memset(bytes, 0);
        @memcpy(bytes[0..4], "F5VB");
        std.mem.writeInt(u32, bytes[4..8], 1, .little);
        std.mem.writeInt(u32, bytes[8..12], 1, .little);
        std.mem.writeInt(u32, bytes[12..16], record_m, .little);
        std.mem.writeInt(u32, bytes[16..20], record_d, .little);
        std.mem.writeInt(u32, bytes[20..24], 64, .little);
        std.mem.writeInt(u64, bytes[24..32], pool_off, .little);
        std.mem.writeInt(u64, bytes[32..40], rec.len, .little);
        std.mem.writeInt(u64, bytes[64..72], pool_off, .little);
        std.mem.writeInt(u32, bytes[72..76], @intCast(rec.len), .little);
        std.mem.writeInt(u32, bytes[76..80], record_m, .little);
        std.mem.writeInt(u32, bytes[80..84], record_d, .little);
        std.mem.writeInt(u32, bytes[88..92], 1, .little);
        @memcpy(bytes[pool_off..][0..rec.len], rec);
        if (builtin) {
            const flags = std.mem.readInt(u32, bytes[pool_off + 28 ..][0..4], .little);
            std.mem.writeInt(u32, bytes[pool_off + 28 ..][0..4], flags | 128, .little);
        }
        const parsed = try k3.f5t.parseBank(bytes[0..total], 1, record_m, record_d);
        errdefer {
            if (parsed.masks.len != 0) std.heap.page_allocator.free(parsed.masks);
            std.heap.page_allocator.free(parsed.entries);
        }
        const bank_buf = try device.buffer(total, mtl.ResourceOptions.shared);
        errdefer bank_buf.deinit();
        @memcpy(bank_buf.slice(u8, total), bytes[0..total]);
        const table = k3.f5t.table();
        const tvm = try device.buffer(table.len * @sizeOf(f32), mtl.ResourceOptions.shared);
        errdefer tvm.deinit();
        @memcpy(tvm.slice(f32, table.len), table);
        const refs = try device.buffer(8, mtl.ResourceOptions.shared);
        errdefer refs.deinit();
        refs.slice(u64, 1)[0] = pool_off;
        const xb = try device.buffer(max_rows * record_d * 2, mtl.ResourceOptions.shared);
        errdefer xb.deinit();
        const yb = try device.buffer(max_rows * record_m * 2 + guard_bytes, mtl.ResourceOptions.shared);
        errdefer yb.deinit();
        const slots = try device.buffer(12, mtl.ResourceOptions.shared);
        errdefer slots.deinit();
        const nslots = try device.buffer(4, mtl.ResourceOptions.shared);
        errdefer nslots.deinit();
        const pairs = try device.buffer(max_rows * 4, mtl.ResourceOptions.shared);
        errdefer pairs.deinit();
        const record = try parsed.record(0);
        return .{
            .a = a,
            .device = device,
            .queue = queue,
            .lib = lib,
            .k = k,
            .bank_bytes = bytes,
            .bank_buf = bank_buf,
            .tvm = tvm,
            .refs = refs,
            .xb = xb,
            .yb = yb,
            .slots = slots,
            .nslots = nslots,
            .pairs = pairs,
            .rec = record,
            .entries = parsed.entries,
            .masks = parsed.masks,
            .inbuf = try a.alloc(u8, total + max_rows * record_d * 2 + 12 + 4 + max_rows * 4),
            .broken = broken,
            .v = undefined,
        };
    }

    pub fn deinit(self: *Case) void {
        if (self.masks.len != 0) std.heap.page_allocator.free(self.masks);
        std.heap.page_allocator.free(self.entries);
        self.a.free(self.inbuf);
        self.a.free(self.bank_bytes);
        self.bank_buf.deinit();
        self.tvm.deinit();
        self.refs.deinit();
        self.xb.deinit();
        self.yb.deinit();
        self.slots.deinit();
        self.nslots.deinit();
        self.pairs.deinit();
        self.k.deinit();
        self.lib.deinit();
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const rows = @min(shape.rows, max_rows);
        if (rows == 0) return false;
        var rng = std.Random.DefaultPrng.init(seed);
        const rand = rng.random();
        var x: [max_rows * record_d]f32 = undefined;
        for (0..rows) |r| {
            for (0..record_d) |i| x[r * record_d + i] = rand.float(f32) * 2.0 - 1.0;
        }
        switch (fill) {
            .random => {},
            .nonfinite => {
                for ([_]u32{ 1, 3 }) |r| if (r < rows) {
                    x[r * record_d] = std.math.nan(f32);
                };
            },
            .stress => {
                for (0..rows) |r| {
                    for (0..record_d) |i| x[r * record_d + i] = if (i & 1 == 0) 1.0e4 else -1.0e4;
                }
            },
        }
        const xb = self.xb.slice(u16, max_rows * record_d);
        for (0..rows * record_d) |i| {
            const bits: u32 = @bitCast(x[i]);
            const rounded = bits +% 0x7FFF +% ((bits >> 16) & 1);
            xb[i] = @intCast(rounded >> 16);
            x[i] = @bitCast(rounded & 0xFFFF0000);
        }
        var rot: [record_d]f32 = undefined;
        var tmp: [record_d]f32 = undefined;
        var want: [record_m]f32 = undefined;
        var mag: [record_m]f32 = undefined;
        for (0..rows) |r| {
            k3.f5t.matvec(self.rec, x[r * record_d ..][0..record_d], &want, &rot, &tmp);
            k3.f5t.matvecMag(self.rec, x[r * record_d ..][0..record_d], &mag, &rot, &tmp);
            for (0..record_m) |i| {
                self.want[r * record_m + i] = want[i];
                self.mag[r * record_m + i] = mag[i];
            }
        }
        const slots = self.slots.slice(u32, 3);
        slots[0] = 0;
        slots[1] = 0;
        slots[2] = rows;
        self.nslots.slice(u32, 1)[0] = 1;
        const pairs = self.pairs.slice(u32, max_rows);
        for (0..rows) |p| pairs[p] = @intCast(p);
        const out = self.yb.slice(u8, max_rows * record_m * 2 + guard_bytes);
        @memset(out[0 .. rows * record_m * 2], 0xFF);
        @memset(out[rows * record_m * 2 ..], guard_fill);
        self.copyInputs();
        self.rows = rows;
        return true;
    }

    pub fn run(self: *Case) !void {
        const cb = self.queue.commandBuffer();
        const enc = cb.compute(.serial);
        const args = k3.kernels.F5tArgs{ .pairs = self.rows, .M = if (self.broken) 0 else record_m, .latent = record_d, .moe_inter = record_m, .topk = 1, .beta = 4.0, .lin = 25.0 };
        enc.setPipeline(self.k.f5t_up);
        enc.setBuffer(self.bank_buf, 0, 0);
        enc.setBuffer(self.refs, 0, 1);
        enc.setBuffer(self.xb, 0, 2);
        enc.setBuffer(self.slots, 0, 3);
        enc.setBuffer(self.nslots, 0, 4);
        enc.setBuffer(self.pairs, 0, 5);
        enc.setBuffer(self.yb, 0, 6);
        enc.setValue(args, 7);
        enc.setBuffer(self.tvm, 0, 8);
        enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.F5tSlotGpu;
    }

    pub fn count(self: *Case) usize {
        return self.rows * record_m;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) void {
        const n = self.count();
        @memcpy(want[0..n], self.want[0..n]);
        @memcpy(mag[0..n], self.mag[0..n]);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) void {
        _ = order;
        const n = self.count();
        for (0..n) |i| out[i] = switch (acc) {
            .f32 => self.want[i],
            .f16 => @floatCast(@as(f16, @floatCast(self.want[i]))),
            .bf16 => @floatCast(@as(f32, @floatCast(self.want[i]))),
            .none => self.want[i],
        };
    }

    fn copyInputs(self: *Case) void {
        var at: usize = 0;
        const bank = self.bank_buf.slice(u8, self.bank_bytes.len);
        @memcpy(self.inbuf[at..][0..bank.len], bank);
        at += bank.len;
        const xb = std.mem.sliceAsBytes(self.xb.slice(u16, max_rows * record_d));
        @memcpy(self.inbuf[at..][0..xb.len], xb);
        at += xb.len;
        const slots = std.mem.sliceAsBytes(self.slots.slice(u32, 3));
        @memcpy(self.inbuf[at..][0..slots.len], slots);
        at += slots.len;
        const nslots = std.mem.sliceAsBytes(self.nslots.slice(u32, 1));
        @memcpy(self.inbuf[at..][0..nslots.len], nslots);
        at += nslots.len;
        const pairs = std.mem.sliceAsBytes(self.pairs.slice(u32, max_rows));
        @memcpy(self.inbuf[at..][0..pairs.len], pairs);
    }

    pub fn output(self: *Case) []const u8 {
        return std.mem.sliceAsBytes(self.yb.slice(u16, self.rows * record_m));
    }

    pub fn intact(self: *Case) bool {
        const bytes = self.yb.slice(u8, max_rows * record_m * 2 + guard_bytes);
        for (bytes[self.rows * record_m * 2 ..]) |b| if (b != guard_fill) return false;
        return true;
    }

    pub fn overlap(self: *Case) bool {
        _ = self;
        return false;
    }

    fn prepareHook(ctx: *anyopaque, shape: c.Shape, fill: g.Fill, seed: u64) anyerror!bool {
        return @as(*Case, @ptrCast(@alignCast(ctx))).prepare(shape, fill, seed);
    }
    fn runHook(ctx: *anyopaque) anyerror!void {
        return @as(*Case, @ptrCast(@alignCast(ctx))).run();
    }
    fn outputHook(ctx: *anyopaque) anyerror![]const u8 {
        return @as(*Case, @ptrCast(@alignCast(ctx))).output();
    }
    fn inputsHook(ctx: *anyopaque) anyerror![]const u8 {
        const self: *Case = @ptrCast(@alignCast(ctx));
        self.copyInputs();
        return self.inbuf;
    }
    fn intactHook(ctx: *anyopaque) anyerror!bool {
        return @as(*Case, @ptrCast(@alignCast(ctx))).intact();
    }
    fn overlapHook(ctx: *anyopaque) bool {
        return @as(*Case, @ptrCast(@alignCast(ctx))).overlap();
    }
    fn countHook(ctx: *anyopaque) usize {
        return @as(*Case, @ptrCast(@alignCast(ctx))).count();
    }
    fn referenceHook(ctx: *anyopaque, want: []f64, mag: []f64) anyerror!void {
        @as(*Case, @ptrCast(@alignCast(ctx))).reference(want, mag);
    }
    fn simulateHook(ctx: *anyopaque, acc: c.Accum, order: g.Order, out: []f64) anyerror!void {
        @as(*Case, @ptrCast(@alignCast(ctx))).simulate(acc, order, out);
    }
    fn releaseHook(ctx: *anyopaque) void {
        @as(*Case, @ptrCast(@alignCast(ctx))).deinit();
    }

    pub fn kernel(self: *Case) g.Kernel {
        self.v = .{ .prepare = prepareHook, .run = runHook, .output = outputHook, .inputs = inputsHook, .intact = intactHook, .overlap = overlapHook, .count = countHook, .reference = referenceHook, .simulate = simulateHook, .release = releaseHook };
        return .{ .spec = spec(), .ctx = self, .vt = &self.v };
    }
};
