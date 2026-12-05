//! The app's static library: Gemma 4 and LFM3 over Metal, behind the C ABI
//! in zig/src/app/ffi.zig. Built for iOS and macOS by `zig build app-lib`.
const std = @import("std");
const metal_build = @import("metal_targets.zig");

pub fn addTo(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, draft_ids: *std.Build.Module) void {
    const m = metal_build.metalEngineModules(b, target, optimize, draft_ids);
    if (target.result.os.tag == .ios) {
        const sdk = b.option([]const u8, "ios-sdk", "iPhoneOS SDK path (xcrun --sdk iphoneos --show-sdk-path)") orelse
            "/Applications/Xcode.app/Contents/Developer/Platforms/iPhoneOS.platform/Developer/SDKs/iPhoneOS.sdk";
        m.metal.addSystemFrameworkPath(b.graph.cwdRelativePath(b.pathJoin(&.{ sdk, "System/Library/Frameworks" })));
        m.metal.addLibraryPath(b.graph.cwdRelativePath(b.pathJoin(&.{ sdk, "usr/lib" })));
        m.metal.addSystemIncludePath(b.graph.cwdRelativePath(b.pathJoin(&.{ sdk, "usr/include" })));
        m.metal.linkFramework("Metal", .{});
        m.metal.linkFramework("Foundation", .{});
        m.metal.linkSystemLibrary("objc", .{});
    }

    const api = m.engine.import_table.get("engine_api").?;
    const tokenizer = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const adapter_imports: []const std.Build.Module.Import = &.{
        .{ .name = "metal", .module = m.metal },
        .{ .name = "engine_api", .module = api },
        .{ .name = "tensorfold", .module = m.engine },
        .{ .name = "living", .module = m.living },
        .{ .name = "kernel_sources", .module = m.sources },
    };
    const engines = b.createModule(.{
        .root_source_file = b.path("zig/src/native/app_engines.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = adapter_imports,
    });

    const ffi = b.createModule(.{
        .root_source_file = b.path("zig/src/app/ffi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "app_engines", .module = engines },
            .{ .name = "engine_api", .module = api },
            .{ .name = "tokenizer", .module = tokenizer },
        },
    });

    const lib = b.addLibrary(.{
        .name = "tensorfold",
        .linkage = .static,
        .root_module = ffi,
    });
    const install = b.addInstallArtifact(lib, .{
        .dest_dir = .{ .override = .{ .custom = "app" } },
    });
    const step = b.step("app-lib", "TensorFold's app C ABI static library (Gemma 4 + LFM3)");
    step.dependOn(&install.step);
}
