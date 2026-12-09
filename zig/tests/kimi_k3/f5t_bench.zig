//! One F5VB bank timed on the GPU: one expert or one routed slot per expert, warm, no host I/O.
const std = @import("std");
const mtl = @import("metal");
const k3 = @import("kimi_k3");
const f5t_metal = k3.f5t_metal;
const gpu_mod = @import("gpu.zig");
const Gpu = gpu_mod.Gpu;

const usage = "tf-k3-f5t-bench BANK M D EXPERTS KIND [PAIRS] [THREADS] [REPS] [all|one] [TILE_ROWS]: KIND is gate or down";

const Kind = enum { gate, down };

const Args = struct {
    bank: []const u8,
    m: u32,
    d: u32,
    experts: u32,
    kind: Kind,
    pairs: u32 = 1,
    threads: u32 = 1024,
    reps: u32 = 20,
    all: bool = true,
    tile_rows: u32 = 0,
};

fn parse(argv: []const [:0]const u8) !Args {
    if (argv.len < 6) return error.Usage;
    var a = Args{
        .bank = argv[1],
        .m = try std.fmt.parseInt(u32, argv[2], 10),
        .d = try std.fmt.parseInt(u32, argv[3], 10),
        .experts = try std.fmt.parseInt(u32, argv[4], 10),
        .kind = std.meta.stringToEnum(Kind, argv[5]) orelse return error.Usage,
    };
    if (argv.len > 6) a.pairs = try std.fmt.parseInt(u32, argv[6], 10);
    if (argv.len > 7) a.threads = try std.fmt.parseInt(u32, argv[7], 10);
    if (argv.len > 8) a.reps = try std.fmt.parseInt(u32, argv[8], 10);
    if (argv.len > 9) a.all = std.mem.eql(u8, argv[9], "all");
    if (argv.len > 10) a.tile_rows = try std.fmt.parseInt(u32, argv[10], 10);
    return a;
}

fn fill(x: []u16) void {
    for (x, 0..) |*v, i| {
        const f: f32 = @floatFromInt(@as(i32, @intCast(i % 9)) - 4);
        const bits: u32 = @bitCast(f);
        v.* = @intCast((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
    }
}

fn median(xs: []f64) f64 {
    std.mem.sort(f64, xs, {}, std.sort.asc(f64));
    return xs[xs.len / 2];
}

fn runOnce(g: *Gpu, p: f5t_metal.Pipelines, a: Args, bank: *k3.f5t_bank.Bank, refs: mtl.Buffer, x: mtl.Buffer, y: mtl.Buffer, slots: mtl.Buffer, nslots: mtl.Buffer, pairs: mtl.Buffer, max_slots: u32) !f64 {
    const cb = g.queue.commandBuffer();
    const enc = cb.compute(.serial);
    const fargs = k3.kernels.F5tArgs{
        .pairs = a.pairs,
        .M = a.m,
        .latent = a.d,
        .moe_inter = a.m,
        .topk = 1,
        .beta = 4.0,
        .lin = 25.0,
    };
    for (0..a.reps) |_| {
        enc.setPipeline(if (a.tile_rows != 0)
            (if (a.kind == .gate) p.up_tiled else p.down_tiled)
        else
            (if (a.kind == .gate) p.up else p.down));
        enc.setBuffer(bank.buf, 0, 0);
        enc.setBuffer(refs, 0, 1);
        enc.setBuffer(x, 0, 2);
        enc.setBuffer(slots, 0, 3);
        enc.setBuffer(nslots, 0, 4);
        enc.setBuffer(pairs, 0, 5);
        enc.setBuffer(y, 0, 6);
        enc.setValue(fargs, 7);
        enc.setBuffer(bank.tvm, 0, 8);
        const tiles: u32 = if (a.tile_rows == 0) 1 else (a.m + a.tile_rows - 1) / a.tile_rows;
        if (a.tile_rows != 0) {
            enc.setValue(a.tile_rows, 9);
            enc.setValue(max_slots, 10);
        }
        enc.dispatchGroups(mtl.Size.of(max_slots * tiles, 1, 1), mtl.Size.of(a.threads, 1, 1));
    }
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("GPU failure: {s}\n", .{std.mem.span(msg)});
        return error.F5tBenchGpu;
    }
    return (cb.gpuEnd() - cb.gpuStart()) * 1e3 / @as(f64, @floatFromInt(a.reps));
}

pub fn main(init: std.process.Init) !void {
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    const a = parse(argv) catch {
        std.debug.print("{s}\n", .{usage});
        return error.Usage;
    };
    var g = try Gpu.init();
    defer g.deinit();
    var pipes = try f5t_metal.Pipelines.init(g.device, g.lib);
    defer pipes.deinit();
    var bank = try k3.f5t_bank.Bank.open(init.io, a.bank, g.device, a.experts, a.m, a.d);
    defer bank.deinit();
    if (a.pairs == 0 or a.pairs > a.experts) return error.Usage;
    if (a.threads == 0 or a.threads > 1024) return error.Usage;

    const max_slots: u32 = if (a.all) a.pairs else 1;
    const x = try g.device.buffer(@as(usize, a.pairs) * a.d * 2, mtl.ResourceOptions.shared);
    defer x.deinit();
    const y = try g.device.buffer(@as(usize, a.pairs) * a.m * 2, mtl.ResourceOptions.shared);
    defer y.deinit();
    const refs = try g.device.buffer(@as(usize, a.experts) * 8, mtl.ResourceOptions.shared);
    defer refs.deinit();
    const slots = try g.device.buffer(@as(usize, max_slots) * 12, mtl.ResourceOptions.shared);
    defer slots.deinit();
    const nslots = try g.device.buffer(4, mtl.ResourceOptions.shared);
    defer nslots.deinit();
    const pairs = try g.device.buffer(@as(usize, a.pairs) * 4, mtl.ResourceOptions.shared);
    defer pairs.deinit();

    fill(x.slice(u16, @as(usize, a.pairs) * a.d));
    const r = refs.slice(u64, a.experts);
    for (0..a.experts) |e| r[e] = bank.parsed.entries[e].off;
    const s = slots.slice(u32, @as(usize, max_slots) * 3);
    if (a.all) {
        for (0..a.pairs) |e| {
            s[3 * e] = @intCast(e);
            s[3 * e + 1] = @intCast(e);
            s[3 * e + 2] = 1;
        }
        nslots.slice(u32, 1)[0] = a.pairs;
    } else {
        s[0] = 0;
        s[1] = 0;
        s[2] = a.pairs;
        nslots.slice(u32, 1)[0] = 1;
    }
    const pv = pairs.slice(u32, a.pairs);
    for (pv, 0..) |*v, i| v.* = @intCast(i);

    // Warm the mapping and pipelines; then time one command buffer.
    _ = try runOnce(&g, pipes, a, &bank, refs, x, y, slots, nslots, pairs, max_slots);
    var ms: [16]f64 = undefined;
    const trials = @min(ms.len, @max(3, a.reps / 4));
    for (0..trials) |i| ms[i] = try runOnce(&g, pipes, a, &bank, refs, x, y, slots, nslots, pairs, max_slots);
    const med = median(ms[0..trials]);
    var bytes: u64 = 0;
    if (a.all) {
        for (bank.parsed.entries[0..a.pairs]) |e| bytes += e.len;
    } else {
        bytes = @as(u64, bank.parsed.entries[0].len) * a.pairs;
    }
    const gbs = @as(f64, @floatFromInt(bytes)) / (med * 1e-3) / 1e9;
    std.debug.print("{s} {s} m={d} d={d} experts={d} pairs={d} threads={d} slots={d}\n", .{ argv[1], @tagName(a.kind), a.m, a.d, a.experts, a.pairs, a.threads, max_slots });
    std.debug.print("median {d:.3} ms, {d:.2} GB/s payload\n", .{ med, gbs });
}
