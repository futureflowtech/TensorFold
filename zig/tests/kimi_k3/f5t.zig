//! A cut Kimi K3.1 with resident F5VB experts: load the graph, run a token, read the logits.
//! The banks use the 128x112 codec fixture, so this proves routing, the slot kernels and the tail zeroing,
//! not the real checkpoint's numbers.
const std = @import("std");
const mtl = @import("metal");
const k3 = @import("kimi_k3");
const gpu_mod = @import("gpu.zig");
const synth = @import("synth.zig");
const Gpu = gpu_mod.Gpu;

const record_m: u32 = 128;
const record_d: u32 = 112;

fn writeBank(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, name: []const u8, bm: u32, bd: u32, n: u32) !void {
    const rec: []const u8 = k3.f5t.synth_record;
    const pool_off = std.mem.alignForward(usize, 64 + 32 * n, 64);
    const stride = std.mem.alignForward(usize, rec.len, 64);
    const total = pool_off + stride * n;
    const bytes = try gpa.alloc(u8, total);
    defer gpa.free(bytes);
    @memset(bytes, 0);
    @memcpy(bytes[0..4], "F5VB");
    std.mem.writeInt(u32, bytes[4..8], 1, .little);
    std.mem.writeInt(u32, bytes[8..12], n, .little);
    std.mem.writeInt(u32, bytes[12..16], bm, .little);
    std.mem.writeInt(u32, bytes[16..20], bd, .little);
    std.mem.writeInt(u32, bytes[20..24], 64, .little);
    std.mem.writeInt(u64, bytes[24..32], pool_off, .little);
    std.mem.writeInt(u64, bytes[32..40], total - pool_off, .little);
    for (0..n) |i| {
        const p = 64 + 32 * i;
        const off = pool_off + stride * i;
        std.mem.writeInt(u64, bytes[p..][0..8], off, .little);
        std.mem.writeInt(u32, bytes[p + 8 ..][0..4], @intCast(rec.len), .little);
        std.mem.writeInt(u32, bytes[p + 12 ..][0..4], record_m, .little);
        std.mem.writeInt(u32, bytes[p + 16 ..][0..4], record_d, .little);
        std.mem.writeInt(u32, bytes[p + 24 ..][0..4], 1, .little);
        @memcpy(bytes[off..][0..rec.len], rec);
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(gpa, &.{ dir, "f5t", name }), .data = bytes });
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const dir = "/tmp/tf-k3-f5t";
    std.Io.Dir.cwd().createDir(io, dir, .default_dir) catch |e| switch (e) {
        error.PathAlreadyExists => {},
        else => return e,
    };
    std.Io.Dir.cwd().createDir(io, dir ++ "/f5t", .default_dir) catch |e| switch (e) {
        error.PathAlreadyExists => {},
        else => return e,
    };
    const n: u32 = 16;
    try writeBank(io, gpa, dir, "blk.1.ffn_gate_exps.f5vb", 3072, 3584, n);
    try writeBank(io, gpa, dir, "blk.1.ffn_up_exps.f5vb", 3072, 3584, n);
    try writeBank(io, gpa, dir, "blk.1.ffn_down_exps.f5vb", 3584, 3072, n);

    var g = try Gpu.init();
    defer g.deinit();
    std.debug.print("device: {s}\n", .{g.device.name()});

    var cfg = k3.config.Config{ .layers = 2, .vocab = 256, .experts = n, .f5t = true };
    cfg.full_attn = std.StaticBitSet(128).empty;
    var src = synth.Synth{ .gpa = gpa, .device = g.device, .queue = g.queue, .k = &g.k, .io = io, .bank_dir = dir, .experts = n };
    defer src.deinit();
    src.sync();

    var graph = try k3.graph.Graph.load(gpa, g.device, g.queue, &g.k, cfg, src.source());
    defer graph.deinit();
    std.debug.print("graph: {d} layers, {d} experts, {d} MiB synthetic\n", .{ cfg.layers, cfg.experts, src.bytes >> 20 });

    var m = try k3.backend.Metal.init(gpa, &graph, g.device, g.queue, &g.k, 1, 64, src.bufs.items);
    defer m.deinit();

    try m.run(&.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{1});
    const logits = m.scratch.logits.slice(u16, cfg.vocab);
    var finite: usize = 0;
    var nonzero: usize = 0;
    for (logits) |bits| {
        const v: f32 = @bitCast(@as(u32, bits) << 16);
        if (std.math.isFinite(v)) finite += 1;
        if (v != 0) nonzero += 1;
    }
    std.debug.print("logits: {d} finite, {d} nonzero, first {d}\n", .{ finite, nonzero, logits[0] });
    if (finite != logits.len or nonzero == 0) return error.F5tEndToEnd;
    std.debug.print("PASS\n", .{});
}
