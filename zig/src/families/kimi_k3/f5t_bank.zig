//! An F5VB bank file: mmap it, validate the index, and hand the kernels a zero-copy Metal buffer.
const std = @import("std");
const mtl = @import("metal");
const f5t = @import("f5t/f5t.zig");
const kernels = @import("kernels.zig");

pub const Bank = struct {
    map: []align(std.heap.page_size_min) u8,
    buf: mtl.Buffer,
    tvm: mtl.Buffer,
    parsed: f5t.Bank,

    /// Open `path` as a bank of `n` experts shaped [m, d]; the file must be a whole F5VB bank.
    pub fn open(io: std.Io, path: []const u8, device: mtl.Device, n: u32, m: u32, d: u32) !Bank {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const len = (try file.stat(io)).size;
        if (len < 64) return f5t.Error.BadBank;
        const page = std.heap.page_size_min;
        const map_len = (len + page - 1) & ~(page - 1);
        const map = try std.posix.mmap(null, map_len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
        errdefer std.posix.munmap(map);
        const parsed = try f5t.parseBank(map[0..len], n, m, d);
        errdefer {
            if (parsed.masks.len != 0) std.heap.page_allocator.free(parsed.masks);
            std.heap.page_allocator.free(parsed.entries);
        }
        const table = f5t.table();
        const tvm = try device.buffer(table.len * @sizeOf(f32), mtl.ResourceOptions.shared);
        errdefer tvm.deinit();
        @memcpy(tvm.slice(f32, table.len), table);
        for (parsed.entries) |e| {
            if (e.off == 0) return f5t.Error.BadRecord;
            const rec = try f5t.viewRecord(map[@intCast(e.off)..][0..e.len], e.m, e.d);
            if (rec.m() > m or rec.d() > d or rec.d() > 3584) return f5t.Error.BadRecord;
        }
        const buf = try device.bufferNoCopy(map.ptr, map_len, mtl.ResourceOptions.shared);
        return .{ .map = map, .buf = buf, .tvm = tvm, .parsed = parsed };
    }

    pub fn deinit(b: *Bank) void {
        b.buf.deinit();
        b.tvm.deinit();
        std.posix.munmap(b.map);
        if (b.parsed.masks.len != 0) std.heap.page_allocator.free(b.parsed.masks);
        std.heap.page_allocator.free(b.parsed.entries);
    }

    /// The record of expert `e`, as a buffer binding the kernel can read.
    pub fn record(b: Bank, e: u32) kernels.Ref {
        return .{ .buf = b.buf, .off = @intCast(b.parsed.entries[e].off) };
    }
};

test {
    std.testing.refAllDecls(@This());
}
