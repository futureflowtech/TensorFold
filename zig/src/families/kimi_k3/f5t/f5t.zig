//! F5T1/F5VB: the Fairforth K3.1 expert codec; a bank holds one variable-size record per expert.
const std = @import("std");

pub const max_sections = 15;
pub const max_d = 8192;
pub const max_m = 8192;
/// The 128x112 F5T1 record used by the host and Metal codec tests.
pub const synth_record = @embedFile("fixtures/synth_f5t.bin");
/// The 112-float input the Metal codec test decodes with `synth_record`.
pub const synth_x = @embedFile("fixtures/synth_x.bin");

pub const Error = error{
    BadBank,
    BadRecord,
    BadSection,
    BadTable,
    UnsupportedVersion,
};

pub const Header = struct {
    version: u32,
    m: u32,
    d: u32,
    L: u32,
    block: u32,
    nsec: u32,
    flags: u32,
    used: u32,
    off_scale: u32,
    off_signs: u32,
    off_mix: u32,
    off_sec: u32,
    rsv: [3]u32,
};

pub const Section = struct {
    cls: u32,
    V: u32,
    B: u32,
    k: u32,
    off_cols: u32,
    off_path: u32,
    off_seed: u32,
    off_table: u32,
};

pub const Entry = struct {
    off: u64,
    len: u32,
    m: u32,
    d: u32,
    rate: u32,
    flags: u32,
};

pub const Bank = struct {
    n: u32,
    m: u32,
    d: u32,
    unit_words: u32,
    pool_off: u64,
    pool_bytes: u64,
    mask_off: u64,
    entries: []const Entry,
    masks: []const u32,
    bytes: []const u8,

    pub fn record(b: Bank, e: u32) Error!Record {
        if (e >= b.n) return Error.BadBank;
        const en = b.entries[e];
        if (en.off == 0) return Error.BadRecord;
        if (en.off > b.bytes.len or en.len > b.bytes.len - en.off) return Error.BadBank;
        return viewRecord(b.bytes[@intCast(en.off)..][0..en.len], en.m, en.d);
    }
};

fn u32At(b: []const u8, o: usize) u32 {
    return std.mem.readInt(u32, b[o..][0..4], .little);
}

fn u64At(b: []const u8, o: usize) u64 {
    return std.mem.readInt(u64, b[o..][0..8], .little);
}

fn f32At(b: []const u8, o: usize) f32 {
    return @bitCast(u32At(b, o));
}

fn inRange(off: u32, len: usize, used: u32) bool {
    return @as(u64, off) + len <= used;
}

pub fn parseBank(bytes: []const u8, n_expert: u32, m: u32, d: u32) Error!Bank {
    if (bytes.len < 64) return Error.BadBank;
    if (!std.mem.eql(u8, bytes[0..4], "F5VB")) return Error.BadBank;
    const version = u32At(bytes, 4);
    const n = u32At(bytes, 8);
    const bm = u32At(bytes, 12);
    const bd = u32At(bytes, 16);
    const index_off = u32At(bytes, 20);
    const pool_off = u64At(bytes, 24);
    const pool_bytes = u64At(bytes, 32);
    const unit_words = u32At(bytes, 44);
    const mask_off = u64At(bytes, 48);
    if (version != 1 or n != n_expert or bm != m or bd != d) return Error.BadBank;
    if (index_off != 64) return Error.BadBank;
    const index_end = @as(u64, index_off) + 32 * @as(u64, n);
    if (index_end > bytes.len or pool_off % 64 != 0 or pool_off > bytes.len) return Error.BadBank;
    if (pool_bytes != bytes.len - pool_off) return Error.BadBank;
    if (pool_off < index_end) return Error.BadBank;
    if (unit_words != 0 and (mask_off < index_end or mask_off > pool_off)) return Error.BadBank;
    if (unit_words != 0 and @as(u64, unit_words) * 4 * n > pool_off - mask_off) return Error.BadBank;

    const entries = std.heap.page_allocator.alloc(Entry, n) catch return Error.BadBank;
    errdefer std.heap.page_allocator.free(entries);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const p = @as(usize, index_off) + 32 * i;
        const e = Entry{
            .off = u64At(bytes, p),
            .len = u32At(bytes, p + 8),
            .m = u32At(bytes, p + 12),
            .d = u32At(bytes, p + 16),
            .rate = u32At(bytes, p + 20),
            .flags = u32At(bytes, p + 24),
        };
        if (e.off == 0) {
            if (e.len != 0 or e.flags != 0) return Error.BadBank;
        } else {
            if (e.off % 64 != 0 or e.off < pool_off or e.off > bytes.len) return Error.BadBank;
            if (e.len > bytes.len - e.off or e.len < 64) return Error.BadBank;
            if (e.m > m or e.d > d) return Error.BadBank;
        }
        entries[i] = e;
    }
    var masks: []const u32 = &.{};
    if (unit_words != 0) {
        const p = std.heap.page_allocator.alloc(u32, @as(usize, unit_words) * n) catch return Error.BadBank;
        for (0..@as(usize, unit_words) * n) |j| p[j] = u32At(bytes, @intCast(mask_off + 4 * j));
        masks = p;
    }
    return .{ .n = n, .m = m, .d = d, .unit_words = unit_words, .pool_off = pool_off, .pool_bytes = pool_bytes, .mask_off = mask_off, .entries = entries, .masks = masks, .bytes = bytes };
}

pub const SectionView = struct {
    cls: u32,
    V: u32,
    B: u32,
    k: u32,
    cols: []const i32,
    path: []const u32,
    seed: []const u8,
    table: []const f32,
};

pub const Record = struct {
    bytes: []const u8,
    h: Header,
    scale: []const f32,
    signs: []const u8,
    mix: ?[]const f32,
    sections: [max_sections]SectionView,
    nsec: u32,

    pub fn m(r: Record) u32 {
        return r.h.m;
    }
    pub fn d(r: Record) u32 {
        return r.h.d;
    }
};

pub fn viewRecord(bytes: []const u8, entry_m: u32, entry_d: u32) Error!Record {
    if (bytes.len < 64) return Error.BadRecord;
    if (!std.mem.eql(u8, bytes[0..4], "F5T1")) return Error.BadRecord;
    const version = u32At(bytes, 4);
    if (version < 1 or version > 3) return Error.UnsupportedVersion;
    const h = Header{
        .version = version,
        .m = u32At(bytes, 8),
        .d = u32At(bytes, 12),
        .L = u32At(bytes, 16),
        .block = u32At(bytes, 20),
        .nsec = u32At(bytes, 24),
        .flags = u32At(bytes, 28),
        .used = u32At(bytes, 32),
        .off_scale = u32At(bytes, 36),
        .off_signs = u32At(bytes, 40),
        .off_mix = u32At(bytes, 44),
        .off_sec = u32At(bytes, 48),
        .rsv = .{ u32At(bytes, 52), u32At(bytes, 56), u32At(bytes, 60) },
    };
    if (h.used != bytes.len) return Error.BadRecord;
    if (entry_m != 0 and h.m != entry_m) return Error.BadRecord;
    if (entry_d != 0 and h.d != entry_d) return Error.BadRecord;
    if (h.m == 0 or h.d == 0 or h.m > max_m or h.d > max_d) return Error.BadRecord;
    if (h.L != 8 and h.L != 10 and h.L != 12) return Error.BadRecord;
    if (h.block == 0 or h.block % 64 != 0 or h.m % h.block != 0) return Error.BadRecord;
    if (h.nsec > max_sections) return Error.BadRecord;
    if (h.off_signs != 64 or !inRange(h.off_signs, (@as(usize, h.d) + 7) / 8, h.used)) return Error.BadRecord;
    if (!inRange(h.off_scale, @as(usize, h.d) * 4, h.used)) return Error.BadRecord;
    if (!inRange(h.off_sec, @as(usize, h.nsec) * 32, h.used)) return Error.BadRecord;
    if (h.off_scale % 4 != 0 or h.off_mix % 4 != 0 or h.off_sec % 4 != 0) return Error.BadRecord;
    const mix_flag = (h.flags & 1) != 0;
    if (!mix_flag and (h.d & (h.d - 1)) != 0) return Error.BadRecord;
    var mix: ?[]const f32 = null;
    if (mix_flag) {
        if (h.d / (h.d & (0 -% h.d)) > 7) return Error.BadRecord;
        if (!inRange(h.off_mix, 49 * 4, h.used)) return Error.BadRecord;
        mix = sliceF32(bytes, h.off_mix, 49);
    }
    const scale = sliceF32(bytes, h.off_scale, h.d);
    const signs = bytes[h.off_signs..][0 .. (@as(usize, h.d) + 7) / 8];

    var sections: [max_sections]SectionView = undefined;
    var q: u32 = 0;
    var prev_cls: u32 = 0;
    while (q < h.nsec) : (q += 1) {
        const p = @as(usize, h.off_sec) + 32 * q;
        const s = Section{
            .cls = u32At(bytes, p),
            .V = u32At(bytes, p + 4),
            .B = u32At(bytes, p + 8),
            .k = u32At(bytes, p + 12),
            .off_cols = u32At(bytes, p + 16),
            .off_path = u32At(bytes, p + 20),
            .off_seed = u32At(bytes, p + 24),
            .off_table = u32At(bytes, p + 28),
        };
        if (s.cls < 1 or s.cls > 15 or (q != 0 and s.cls <= prev_cls)) return Error.BadSection;
        prev_cls = s.cls;
        if ((s.V != 1 and s.V != 2 and s.V != 4) or s.B < 1 or s.B > 8 or s.B >= h.L) return Error.BadSection;
        if (h.block % (32 * s.V) != 0) return Error.BadSection;
        if (s.k > h.d) return Error.BadSection;
        if (s.off_cols % 4 != 0 or s.off_path % 4 != 0 or s.off_table % 4 != 0) return Error.BadSection;
        if (!inRange(s.off_cols, @as(usize, s.k) * 4, h.used)) return Error.BadSection;
        const np = h.m / (32 * s.V);
        if (!inRange(s.off_path, @as(usize, np) * s.k * s.B * 4, h.used)) return Error.BadSection;
        const seed_bits = @as(u64, h.m / h.block) * s.k * (h.L - s.B);
        const seed_bytes = (seed_bits + 7) / 8;
        if (!inRange(s.off_seed, @intCast(seed_bytes), h.used)) return Error.BadSection;
        const builtin = version == 3 and (h.flags & 128) != 0;
        if (builtin and h.L != 10) return Error.BadTable;
        const tab = if (builtin) blk: {
            if (s.cls > 6 or s.V != tvm10_v[s.cls] or s.B != tvm10_b[s.cls]) return Error.BadTable;
            break :blk tvm10_table[@intCast(tvm10_off[s.cls])..][0 .. (@as(usize, 1) << @intCast(h.L)) * s.V];
        } else blk: {
            if (!inRange(s.off_table, (@as(usize, 1) << @intCast(h.L)) * s.V * 4, h.used)) return Error.BadSection;
            break :blk sliceF32(bytes, s.off_table, (@as(usize, 1) << @intCast(h.L)) * s.V);
        };
        var prev: i32 = -1;
        var j: u32 = 0;
        while (j < s.k) : (j += 1) {
            const c = @as(i32, @bitCast(u32At(bytes, s.off_cols + 4 * j)));
            if (c < 0 or c >= h.d or c <= prev) return Error.BadSection;
            prev = c;
        }
        sections[q] = .{
            .cls = s.cls,
            .V = s.V,
            .B = s.B,
            .k = s.k,
            .cols = @as([*]const i32, @ptrCast(@alignCast(bytes[s.off_cols..].ptr)))[0..s.k],
            .path = @as([*]const u32, @ptrCast(@alignCast(bytes[s.off_path..].ptr)))[0..(@as(usize, np) * s.k * s.B)],
            .seed = bytes[s.off_seed..],
            .table = tab,
        };
    }
    return .{ .bytes = bytes, .h = h, .scale = scale, .signs = signs, .mix = mix, .sections = sections, .nsec = q };
}

fn sliceF32(bytes: []const u8, off: u32, count: usize) []const f32 {
    const p = @as([*]const f32, @ptrCast(@alignCast(bytes[off..].ptr)));
    return p[0..count];
}

fn seedAt(p: []const u8, idx: usize, w: u32) u32 {
    if (w == 0) return 0;
    const bit = idx * w;
    const q = p[bit >> 3 ..];
    const off: u32 = @intCast(bit & 7);
    var v: u32 = @as(u32, q[0]) << 16;
    if (off + w > 8) v |= @as(u32, q[1]) << 8;
    if (off + w > 16) v |= q[2];
    return (v >> @intCast(24 - off - w)) & ((@as(u32, 1) << @intCast(w)) - 1);
}

fn state(w: *const [9]u32, l: u32, B: u32, L: u32) u32 {
    const end = (l + 1) * B;
    const wi = (end - 1) >> 5;
    const sh = end - 32 * wi;
    const cat = (@as(u64, w[wi]) << 32) | w[wi + 1];
    return @intCast((cat >> @intCast(32 - sh)) & ((@as(u64, 1) << @intCast(L)) - 1));
}

fn fwht(y: []f32, width: u32) void {
    var stride: u32 = 1;
    while (stride < width) : (stride *= 2) {
        var b: u32 = 0;
        while (b < width) : (b += 2 * stride) {
            var i: u32 = 0;
            while (i < stride) : (i += 1) {
                const a = y[b + i];
                const c = y[b + i + stride];
                y[b + i] = a + c;
                y[b + i + stride] = a - c;
            }
        }
    }
    const norm = 1.0 / @sqrt(@as(f32, @floatFromInt(width)));
    for (y) |*v| v.* *= norm;
}

pub fn rotate(r: Record, x: []const f32, out: []f32, tmp: []f32) void {
    std.debug.assert(x.len >= r.h.d and out.len >= r.h.d and tmp.len >= r.h.d);
    for (0..r.h.d) |i| {
        const neg = (r.signs[i >> 3] >> @intCast(7 - (i & 7))) & 1;
        tmp[i] = if (neg != 0) -x[i] else x[i];
    }
    const q: u32 = if (r.mix != null) gaugeQ(r.h.d) else 1;
    const width = r.h.d / q;
    var b: u32 = 0;
    while (b < r.h.d) : (b += width) fwht(tmp[b..][0..width], width);
    const mix = r.mix orelse {
        @memcpy(out[0..r.h.d], tmp[0..r.h.d]);
        return;
    };
    for (0..q) |i| {
        const o = out[i * width ..][0..width];
        @memset(o, 0);
        for (0..q) |j| {
            const c = mix[i * q + j];
            const s = tmp[j * width ..][0..width];
            for (0..width) |k| o[k] = @mulAdd(f32, c, s[k], o[k]);
        }
    }
}

fn gaugeQ(d: u32) u32 {
    var v = d;
    while (v % 2 == 0) v /= 2;
    return v;
}

pub fn matvec(r: Record, x: []const f32, out: []f32, rot: []f32, tmp: []f32) void {
    std.debug.assert(x.len >= r.h.d and out.len >= r.h.m and rot.len >= r.h.d and tmp.len >= r.h.d);
    rotate(r, x, rot, tmp);
    const gain: f32 = if ((r.h.flags & 4) != 0) @bitCast(r.h.rsv[0]) else 1.0;
    var ii: u32 = 0;
    while (ii < r.h.d) : (ii += 1) rot[ii] *= r.scale[ii] * gain;
    @memset(out[0..r.h.m], 0);
    for (0..r.nsec) |q| {
        const s = r.sections[q];
        const np = r.h.m / (32 * s.V);
        var pk: u32 = 0;
        while (pk < np) : (pk += 1) {
            const row = pk * 32 * s.V;
            const start = row % r.h.block == 0;
            const pw = s.path[pk * s.k * s.B ..];
            const pprev = if (start) null else s.path[(pk - 1) * s.k * s.B ..];
            const sdbase = @as(usize, row / r.h.block) * s.k;
            var acc: [128]f32 = undefined;
            for (0..32 * s.V) |i| acc[i] = out[row + i];
            var j: u32 = 0;
            while (j < s.k) : (j += 1) {
                var w: [9]u32 = @splat(0);
                w[0] = if (start) seedAt(s.seed, sdbase + j, r.h.L - s.B) else pprev.?[(j + 1) * s.B - 1];
                var z: u32 = 0;
                while (z < s.B) : (z += 1) w[z + 1] = pw[j * s.B + z];
                const xv = rot[@intCast(s.cols[j])];
                var l: u32 = 0;
                while (l < 32) : (l += 1) {
                    const st = state(&w, l, s.B, r.h.L);
                    var v: u32 = 0;
                    while (v < s.V) : (v += 1) {
                        const idx = l * s.V + v;
                        acc[idx] = @mulAdd(f32, s.table[st * s.V + v], xv, acc[idx]);
                    }
                }
            }
            var i: u32 = 0;
            while (i < 32 * s.V and row + i < r.h.m) : (i += 1) out[row + i] = acc[i];
        }
    }
}

/// Each output row's sum of absolute terms: the bound the contract's gate 4 divides by.
pub fn matvecMag(r: Record, x: []const f32, out: []f32, rot: []f32, tmp: []f32) void {
    std.debug.assert(x.len >= r.h.d and out.len >= r.h.m and rot.len >= r.h.d and tmp.len >= r.h.d);
    rotate(r, x, rot, tmp);
    const gain: f32 = if ((r.h.flags & 4) != 0) @bitCast(r.h.rsv[0]) else 1.0;
    var ii: u32 = 0;
    while (ii < r.h.d) : (ii += 1) rot[ii] *= r.scale[ii] * gain;
    @memset(out[0..r.h.m], 0);
    for (0..r.nsec) |q| {
        const s = r.sections[q];
        const np = r.h.m / (32 * s.V);
        var pk: u32 = 0;
        while (pk < np) : (pk += 1) {
            const row = pk * 32 * s.V;
            const start = row % r.h.block == 0;
            const pw = s.path[pk * s.k * s.B ..];
            const pprev = if (start) null else s.path[(pk - 1) * s.k * s.B ..];
            const sdbase = @as(usize, row / r.h.block) * s.k;
            var acc: [128]f32 = undefined;
            for (0..32 * s.V) |i| acc[i] = out[row + i];
            var j: u32 = 0;
            while (j < s.k) : (j += 1) {
                var w: [9]u32 = @splat(0);
                w[0] = if (start) seedAt(s.seed, sdbase + j, r.h.L - s.B) else pprev.?[(j + 1) * s.B - 1];
                var z: u32 = 0;
                while (z < s.B) : (z += 1) w[z + 1] = pw[j * s.B + z];
                const xv = @abs(rot[@intCast(s.cols[j])]);
                var l: u32 = 0;
                while (l < 32) : (l += 1) {
                    const st = state(&w, l, s.B, r.h.L);
                    var v: u32 = 0;
                    while (v < s.V) : (v += 1) {
                        const idx = l * s.V + v;
                        acc[idx] += @abs(s.table[st * s.V + v]) * xv;
                    }
                }
            }
            var i: u32 = 0;
            while (i < 32 * s.V and row + i < r.h.m) : (i += 1) out[row + i] = acc[i];
        }
    }
}

/// The frozen TVM10 table, 18,432 floats in class order.
/// The three projections of a compacted expert agree on shape and kept units.
pub fn banksCompatible(gate: Bank, up: Bank, down: Bank) bool {
    if (gate.m != up.m or gate.d != up.d or down.m != gate.d or down.d != gate.m) return false;
    if (gate.unit_words != up.unit_words or gate.unit_words != down.unit_words) return false;
    if (!std.mem.eql(u32, gate.masks, up.masks) or !std.mem.eql(u32, gate.masks, down.masks)) return false;
    for (0..gate.n) |e| {
        const g = gate.entries[e];
        const u = up.entries[e];
        const d = down.entries[e];
        if (g.m != u.m or g.d != u.d or d.m != g.d or d.d != g.m) return false;
    }
    return true;
}

pub fn table() []const f32 {
    return &tvm10_table;
}

// The frozen TVM10 tables: 18,432 halves in class order, converted to f32 at comptime.
const tvm10_v = [_]u32{ 0, 4, 4, 4, 2, 2, 2 };
const tvm10_b = [_]u32{ 0, 2, 4, 6, 4, 5, 6 };
const tvm10_off = [_]u32{ 0, 0, 4096, 8192, 12288, 14336, 16384 };
const tvm10_raw = @embedFile("tvm10_f32.bin");
const tvm10_table: [18432]f32 = blk: {
    @setEvalBranchQuota(40000);
    var t: [18432]f32 = undefined;
    for (0..18432) |i| t[i] = @bitCast(std.mem.readInt(u32, tvm10_raw[4 * i ..][0..4], .little));
    break :blk t;
};

test "ffi" {
    std.testing.refAllDecls(@This());
}

test "the frozen TVM10 table matches its build" {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(tvm10_raw, &digest, .{});
    const want = [_]u8{ 0x31, 0x61, 0x46, 0xa1, 0xa1, 0x5f, 0xdf, 0x2c, 0x68, 0x4f, 0x32, 0x9f, 0xcb, 0xe7, 0x1f, 0xe0, 0x0c, 0xa6, 0x3a, 0xb3, 0xe1, 0x40, 0x53, 0x53, 0xed, 0x67, 0x6e, 0xa1, 0xa8, 0xf3, 0xdd, 0x4b };
    try std.testing.expectEqualSlices(u8, &want, &digest);
}

test "one synthetic record decodes to the Metal kernel's bits" {
    var rec_buf: [20480]u8 align(64) = undefined;
    @memcpy(&rec_buf, @embedFile("fixtures/synth_f5t.bin"));
    const rec = try viewRecord(&rec_buf, 128, 112);
    const x_raw = @embedFile("fixtures/synth_x.bin");
    var x: [112]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, x_raw[4 * i ..][0..4], .little));
    var out: [128]f32 = undefined;
    var rot: [112]f32 = undefined;
    var tmp: [112]f32 = undefined;
    matvec(rec, &x, &out, &rot, &tmp);
    var h: u64 = 1469598103934665603;
    for (out) |v| {
        const b: u32 = @bitCast(v);
        h = (h ^ b) *% 1099511628211;
    }
    try std.testing.expectEqual(@as(u64, 0xe95f9f8b3a061d93), h);
}

test "an unmixed non-power-of-two record is rejected" {
    var rec_buf: [20480]u8 align(64) = undefined;
    @memcpy(&rec_buf, @embedFile("fixtures/synth_f5t.bin"));
    std.mem.writeInt(u32, rec_buf[28..32], 0, .little);
    try std.testing.expectError(Error.BadRecord, viewRecord(&rec_buf, 128, 112));
}

test "a one-expert bank parses its record" {
    var bank: [128 + 20480]u8 align(64) = @splat(0);
    @memcpy(bank[0..4], "F5VB");
    std.mem.writeInt(u32, bank[4..8], 1, .little);
    std.mem.writeInt(u32, bank[8..12], 1, .little);
    std.mem.writeInt(u32, bank[12..16], 128, .little);
    std.mem.writeInt(u32, bank[16..20], 112, .little);
    std.mem.writeInt(u32, bank[20..24], 64, .little);
    std.mem.writeInt(u64, bank[24..32], 128, .little);
    std.mem.writeInt(u64, bank[32..40], 20480, .little);
    std.mem.writeInt(u32, bank[40..44], 0, .little);
    std.mem.writeInt(u32, bank[44..48], 0, .little);
    std.mem.writeInt(u64, bank[48..56], 0, .little);
    std.mem.writeInt(u64, bank[64..72], 128, .little);
    std.mem.writeInt(u32, bank[72..76], 20480, .little);
    std.mem.writeInt(u32, bank[76..80], 128, .little);
    std.mem.writeInt(u32, bank[80..84], 112, .little);
    @memcpy(bank[128..], @embedFile("fixtures/synth_f5t.bin"));
    const b = try parseBank(&bank, 1, 128, 112);
    const rec = try b.record(0);
    try std.testing.expectEqual(@as(u32, 128), rec.m());
    try std.testing.expectEqual(@as(u32, 112), rec.d());
}
