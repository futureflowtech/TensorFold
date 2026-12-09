//! The checkpoint's safetensors shards with no copy: a file is mapped whole, one Metal buffer over it, when first used.
const std = @import("std");
const mtl = @import("metal");
const store = @import("store.zig");
const header = @import("shard_header.zig");
const st = @import("safetensors");
const config = @import("config.zig");
const f5t_bank = @import("f5t_bank.zig");
const Ref = @import("kernels.zig").Ref;

const Entry = header.Entry;
const File = struct {
    path: [:0]const u8,
    map: ?mtl.MappedFile = null,
    buffer: ?mtl.Buffer = null,
    tensors: std.ArrayListUnmanaged(mtl.Buffer) = .empty,
    entries: std.StringHashMapUnmanaged(Entry) = .empty,
};

/// Our tensor name for a checkpoint name: the language model's prefixes dropped; null for vision tensors.
pub const shortName = header.shortName;

pub const Shards = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    device: mtl.Device,
    io: std.Io,
    dir: []const u8,
    cfg: config.Config = .{},
    files: std.ArrayList(File) = .empty,
    /// Our short name to the index of the file that holds it, from model.safetensors.index.json.
    where: std.StringHashMapUnmanaged(u32) = .empty,

    /// Read `dir`'s config and index; files are mapped as their tensors are asked for.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8) !Shards {
        var s = Shards{ .gpa = gpa, .arena = std.heap.ArenaAllocator.init(gpa), .device = device, .io = io, .dir = "" };
        errdefer s.deinit();
        const a = s.arena.allocator();
        const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "config.json" }), a, .limited(16 << 20));
        s.cfg = try config.parse(a, cfg_text);
        s.io = io;
        s.dir = try a.dupe(u8, dir);
        if (std.Io.Dir.cwd().openDir(io, try std.fs.path.join(a, &.{ dir, "f5t" }), .{})) |d| {
            var bank_dir = d;
            bank_dir.close(io);
            s.cfg.f5t = true;
        } else |_| {}
        const index = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" }), a, .limited(st.index.max_bytes));
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, index, .{});
        const map = try st.index.weightMap(parsed);
        var file_of = std.StringHashMapUnmanaged(u32){};
        for (map.keys(), map.values()) |name, value| {
            const file = value.string;
            const gop = try file_of.getOrPut(a, file);
            if (!gop.found_existing) {
                gop.value_ptr.* = @intCast(s.files.items.len);
                try s.files.append(a, .{ .path = try std.fs.path.joinZ(a, &.{ dir, file }) });
            }
            if (shortName(name)) |short| {
                const slot = try s.where.getOrPut(a, short);
                if (slot.found_existing) return error.DuplicateTensor;
                slot.value_ptr.* = gop.value_ptr.*;
            }
        }
        if (s.cfg.dsa != null) for (0..s.cfg.layers) |li| {
            if (s.cfg.kind(@intCast(li)) != .mla) continue;
            for ([_][]const u8{ "wq_b.weight", "wk.weight", "k_norm.weight", "k_norm.bias", "weights_proj.weight" }) |part| {
                const name = try std.fmt.allocPrint(a, "layers.{d}.self_attn.indexer.{s}", .{ li, part });
                if (!s.where.contains(name)) return error.MissingK31Indexer;
            }
        };
        return s;
    }

    /// Map file `i` and wrap it in a no-copy buffer; its header must put every tensor 8-byte aligned.
    fn load(s: *Shards, i: u32) !*File {
        const f = &s.files.items[i];
        if (f.map != null) return f;
        const a = s.arena.allocator();
        const map = try mtl.MappedFile.open(f.path);
        errdefer map.deinit();
        f.entries = try header.parse(a, map.bytes[0..map.size]);
        if (!s.cfg.f5t) f.buffer = try s.device.bufferNoCopy(map.bytes.ptr, map.bytes.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        f.map = map;
        return f;
    }

    pub fn source(s: *Shards) store.Source {
        return .{ .ptr = s, .getFn = getFn, .bankFn = if (s.cfg.f5t) bankFn else null };
    }

    fn bankFn(ptr: *anyopaque, layer: u32, kind: store.BankKind, device: mtl.Device) anyerror!f5t_bank.Bank {
        const s: *Shards = @ptrCast(@alignCast(ptr));
        const a = s.arena.allocator();
        const suffix = switch (kind) {
            .gate => "ffn_gate_exps",
            .up => "ffn_up_exps",
            .down => "ffn_down_exps",
        };
        const name = try std.fmt.allocPrint(a, "f5t/blk.{d}.{s}.f5vb", .{ layer, suffix });
        const path = try std.fs.path.join(a, &.{ s.dir, name });
        const m = if (kind == .down) s.cfg.latent else s.cfg.moe_inter;
        const d = if (kind == .down) s.cfg.moe_inter else s.cfg.latent;
        return f5t_bank.Bank.open(s.io, path, device, s.cfg.experts, m, d);
    }

    fn getFn(ptr: *anyopaque, name: []const u8, dtype: store.DType, shape: []const u32) anyerror!store.Tensor {
        const s: *Shards = @ptrCast(@alignCast(ptr));
        const i = s.where.get(name) orelse {
            std.log.err("the index has no tensor {s}", .{name});
            return error.MissingTensor;
        };
        const f = try s.load(i);
        const e = f.entries.get(name) orelse {
            std.log.err("{s} is not in {s}'s header", .{ name, f.path });
            return error.MissingTensor;
        };
        const dtype_in_store: store.DType = switch (e.dtype) {
            .bf16 => .bf16,
            .f32 => .f32,
            .u8 => .u8,
            else => return error.UnsupportedDType,
        };
        const ref: Ref = if (s.cfg.f5t) try s.tensorRef(f, e) else .{ .buf = f.buffer.?, .off = e.offset };
        const t = store.Tensor{ .ref = ref, .dtype = dtype_in_store, .shape = e.shape, .rank = e.rank };
        if (shape.len == 0) {
            if (t.dtype != dtype) return error.TensorShape;
        } else t.expect(dtype, shape) catch |err| {
            std.log.err("in tensor {s}", .{name});
            return err;
        };
        return t;
    }

    /// A page-aligned no-copy view of one tensor. Prepared projections are copied and
    /// their source view is never put in the residency set, so it stays evictable.
    fn tensorRef(s: *Shards, f: *File, e: Entry) !Ref {
        const map = f.map.?;
        const base = @intFromPtr(map.bytes.ptr);
        const start = base + e.offset;
        const page = std.heap.pageSize();
        const lo = start & ~(page - 1);
        const hi = std.mem.alignForward(usize, start + e.bytes, page);
        const buf = try s.device.bufferNoCopy(@ptrFromInt(lo), hi - lo, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        try f.tensors.append(s.arena.allocator(), buf);
        return .{ .buf = buf, .off = start - lo };
    }

    /// Whole-file buffers only for the non-f5t path; prepared projections use per-tensor
    /// source views that the graph drops from residency.
    pub fn buffers(s: *const Shards, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        if (s.cfg.f5t) return;
        for (s.files.items) |f| if (f.buffer) |b| try out.append(gpa, b);
    }

    pub fn deinit(s: *Shards) void {
        for (s.files.items) |f| {
            for (f.tensors.items) |b| b.deinit();
            if (f.buffer) |b| b.deinit();
            if (f.map) |m| m.deinit();
        }
        s.arena.deinit();
    }
};

test "checkpoint names map to ours" {
    try std.testing.expectEqualStrings("layers.0.self_attn.q_proj.weight", shortName("language_model.model.layers.0.self_attn.q_proj.weight").?);
    try std.testing.expectEqualStrings("lm_head.weight", shortName("language_model.lm_head.weight").?);
    try std.testing.expect(shortName("vision_tower.patch_embed.proj.weight") == null);
}
