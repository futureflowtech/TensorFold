//! The two native families the iOS app ships: Gemma 4 (Bolt E4B) and LFM3.
//! Every other family stays out of the app binary. This root lives beside the
//! adapters so their shared helper files stay in one module.
const std = @import("std");
const api = @import("engine_api");
const gemma4 = @import("gemma4.zig");
const lfm3 = @import("lfm3.zig");

pub const backends: []const []const u8 = &.{"metal"};

fn isGemma4(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "gemma4") or std.mem.eql(u8, model_type, "gemma4_unified");
}

fn isLfm3(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "lfm3") or std.mem.eql(u8, model_type, "lfm3_vl");
}

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (isGemma4(o.model_type)) return gemma4.open(a, gpa, io, o, problem);
    if (isLfm3(o.model_type)) return lfm3.open(a, gpa, io, o, problem);
    problem.* = try std.fmt.allocPrint(a, "the app build serves Gemma 4 and LFM3 only, not {s}", .{o.model_type});
    return null;
}
