//! A blocking C ABI for the iOS app: one model, one prompt, a text callback per
//! committed token batch. Prompt rendering and tool parsing stay in the app.
const std = @import("std");
const api = @import("engine_api");
const engines = @import("app_engines");
const tokenizer = @import("tokenizer");

const Callback = *const fn (ctx: ?*anyopaque, text: [*]const u8, len: usize) callconv(.c) void;
const IsCancelled = *const fn (ctx: *const anyopaque) callconv(.c) bool;

const App = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    threaded: std.Io.Threaded,
    io: std.Io,
    opened: api.Opened,
    opened_ok: bool = false,
    tok: tokenizer.Tokenizer,
    tok_ok: bool = false,
    user_header: []const u32 = &.{},

    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    next_id: api.Id = 1,
    finished: bool = false,
    failed: bool = false,
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    cache_reason: ?[*:0]const u8 = null,
    failure: ?[:0]u8 = null,
    eos: []const u32 = &.{},
    committed: []u32 = &.{},
    committed_len: usize = 0,
    emitted: usize = 0,
    cb: ?Callback = null,
    cb_ctx: ?*anyopaque = null,
};

fn setError(err_out: *?[*:0]u8, msg: []const u8) void {
    if (err_out.*) |p| std.heap.c_allocator.free(std.mem.span(p));
    err_out.* = std.heap.c_allocator.dupeSentinel(u8, msg, 0) catch null;
}

fn onEvent(ctx: *anyopaque, _: api.Id, event: *const api.Event) void {
    const app: *App = @ptrCast(@alignCast(ctx));
    switch (event.*) {
        .prefilled => |cached| {
            app.mutex.lockUncancelable(app.io);
            app.cached_tokens = cached;
            app.mutex.unlock(app.io);
        },
        .tokens => |tokens| {
            app.mutex.lockUncancelable(app.io);
            const cap = app.committed.len;
            for (tokens) |t| {
                if (app.committed_len == cap) break;
                app.committed[app.committed_len] = t;
                app.committed_len += 1;
            }
            const ids = app.committed[0..app.committed_len];
            const text_ids = if (ids.len > 0 and std.mem.indexOfScalar(u32, app.eos, ids[ids.len - 1]) != null)
                ids[0 .. ids.len - 1]
            else
                ids;
            const decoded = app.tok.decode(app.gpa, text_ids, false) catch null;
            if (decoded) |d| {
                if (d.len > app.emitted) {
                    const delta = d[app.emitted..];
                    app.emitted = d.len;
                    const cb = app.cb;
                    const cb_ctx = app.cb_ctx;
                    app.mutex.unlock(app.io);
                    if (cb) |f| f(cb_ctx, delta.ptr, delta.len);
                    app.gpa.free(d);
                    return;
                }
                app.gpa.free(d);
            }
            app.mutex.unlock(app.io);
        },
        .finished => |result| {
            app.mutex.lockUncancelable(app.io);
            if (result.reason == .failed) {
                const message = if (result.message.len == 0) "TensorFold generation failed" else result.message;
                app.failure = app.gpa.dupeSentinel(u8, message, 0) catch null;
                app.failed = true;
            }
            if (result.stats.prompt_cache) |cache| app.cache_reason = @tagName(cache.reason).ptr;
            app.finished = true;
            app.cond.signal(app.io);
            app.mutex.unlock(app.io);
        },
        else => {},
    }
}

fn shutdown(app: *App) void {
    if (app.opened_ok) app.opened.close(app.opened.ctx);
    if (app.tok_ok) app.tok.deinit();
    app.threaded.deinit();
    app.arena.deinit();
    const gpa = app.gpa;
    gpa.destroy(app);
}

export fn tf_app_open(dir_ptr: [*:0]const u8, model_type_ptr: [*:0]const u8, err_out: *?[*:0]u8) callconv(.c) ?*App {
    err_out.* = null;
    const gpa = std.heap.c_allocator;
    const dir = std.mem.span(dir_ptr);
    const model_type = std.mem.span(model_type_ptr);

    const app = gpa.create(App) catch {
        setError(err_out, "out of memory");
        return null;
    };
    app.* = .{
        .gpa = gpa,
        .arena = std.heap.ArenaAllocator.init(gpa),
        .threaded = std.Io.Threaded.init(gpa, .{}),
        .io = undefined,
        .opened = undefined,
        .tok = undefined,
    };
    app.io = app.threaded.io();

    const io = app.threaded.io();
    var problem: []const u8 = "";
    const maybe = engines.open(app.arena.allocator(), gpa, io, .{
        .dir = dir,
        .model_type = model_type,
        .context = null,
        .lanes = 1,
        .app_cache_bytes = 128 << 20,
    }, &problem) catch |err| {
        var buf: [512]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, "open {s} failed: {s}", .{ model_type, @errorName(err) }) catch "open failed";
        setError(err_out, msg);
        shutdown(app);
        return null;
    };
    const opened = maybe orelse {
        setError(err_out, if (problem.len > 0) problem else "no engine for this checkpoint");
        shutdown(app);
        return null;
    };
    app.opened = opened;
    app.opened_ok = true;

    app.tok = tokenizer.loadTokenizer(io, gpa, dir) catch |err| {
        var buf: [512]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, "cannot read {s}/tokenizer.json: {s}", .{ dir, @errorName(err) }) catch "tokenizer load failed";
        setError(err_out, msg);
        shutdown(app);
        return null;
    };
    app.tok_ok = true;
    if (app.opened.engine.info().prompt_cache) {
        const header = if (std.mem.eql(u8, model_type, "gemma4") or std.mem.eql(u8, model_type, "gemma4_unified"))
            "<|turn>user\n"
        else
            "<|im_start|>user\n";
        app.user_header = app.tok.encode(app.arena.allocator(), header) catch &.{};
    }
    return app;
}

export fn tf_app_close(app: *App) callconv(.c) void {
    shutdown(app);
}

export fn tf_app_cache_budget(app: *App) callconv(.c) u64 {
    const plan = app.opened.engine.info().prompt_cache_plan orelse return 0;
    return plan.budget_bytes;
}

const PromptCuts = struct {
    shared: [2]u32 = .{ 0, 0 },
    count: usize = 0,
    rewind: u32 = 0,
};

fn promptCuts(prompt: []const u32, user_header: []const u32) PromptCuts {
    var cuts: PromptCuts = .{};
    if (user_header.len == 0) return cuts;
    var offset: usize = 0;
    while (std.mem.indexOfPos(u32, prompt, offset, user_header)) |at| {
        if (at > 0) {
            cuts.rewind = @intCast(at);
            if (cuts.count < cuts.shared.len) {
                cuts.shared[cuts.count] = @intCast(at);
                cuts.count += 1;
            }
        }
        offset = at + user_header.len;
    }
    return cuts;
}

test "prompt cuts keep the fixed prefix and let a changed last user message reuse its earlier context" {
    const header: []const u32 = &.{ 50, 51 };
    const cuts = promptCuts(&.{ 1, 2, 50, 51, 3, 50, 51, 4, 50, 51, 5 }, header);
    try std.testing.expectEqualSlices(u32, &.{ 2, 5 }, cuts.shared[0..cuts.count]);
    try std.testing.expectEqual(@as(u32, 8), cuts.rewind);
    try std.testing.expectEqual(@as(u32, 0), promptCuts(&.{ 1, 50, 7, 51 }, header).rewind);
}

export fn tf_app_generate(
    app: *App,
    prompt_ptr: [*:0]const u8,
    max_tokens: u32,
    cache_prompt: bool,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    seed: u64,
    eos: [*]const u32,
    eos_len: usize,
    is_cancelled: IsCancelled,
    cancel_ctx: *const anyopaque,
    cb: ?Callback,
    cb_ctx: ?*anyopaque,
    prompt_out: *u32,
    completion_out: *u32,
    cached_out: *u32,
    cache_reason_out: *?[*:0]const u8,
    err_out: *?[*:0]u8,
) callconv(.c) i32 {
    err_out.* = null;
    prompt_out.* = 0;
    completion_out.* = 0;
    cached_out.* = 0;
    cache_reason_out.* = null;
    if (is_cancelled(cancel_ctx)) return 0;
    const gpa = app.gpa;
    const text = std.mem.span(prompt_ptr);

    const encoded = app.tok.encode(gpa, text) catch |err| {
        setError(err_out, @errorName(err));
        return -1;
    };
    defer gpa.free(encoded);

    const bos = app.tok.specialTokenId("<bos>");
    var prompt: []u32 = encoded;
    var owned: ?[]u32 = null;
    if (bos) |b| {
        if (encoded.len == 0 or encoded[0] != b) {
            const joined = gpa.alloc(u32, encoded.len + 1) catch {
                setError(err_out, "out of memory");
                return -1;
            };
            joined[0] = b;
            @memcpy(joined[1..], encoded);
            owned = joined;
            prompt = joined;
        }
    }
    defer if (owned) |p| gpa.free(p);

    const cap: usize = @max(max_tokens, 1);
    const committed = gpa.alloc(u32, cap) catch {
        setError(err_out, "out of memory");
        return -1;
    };
    defer gpa.free(committed);

    app.mutex.lockUncancelable(app.io);
    app.committed = committed;
    app.eos = eos[0..eos_len];
    app.committed_len = 0;
    app.emitted = 0;
    app.failed = false;
    app.failure = null;
    app.finished = false;
    app.cb = cb;
    app.cb_ctx = cb_ctx;
    const id = app.next_id;
    app.next_id +%= 1;
    app.prompt_tokens = @intCast(prompt.len);
    app.cached_tokens = 0;
    app.cache_reason = null;
    app.mutex.unlock(app.io);

    const cuts = if (cache_prompt) promptCuts(prompt, app.user_header) else PromptCuts{};
    var request = api.Request{
        .prompt = prompt,
        .max_tokens = max_tokens,
        .eos = eos[0..eos_len],
        .sampling = if (temperature > 0) .{
            .seed = seed,
            .temperature = temperature,
            .top_k = top_k,
            .top_p = top_p,
        } else null,
        .drafts = false,
        // Independent helper prompts must not evict the interactive chat's states.
        .untaught = !cache_prompt,
        .history_len = if (cache_prompt) @intCast(prompt.len -| 1) else 0,
        .shared_prefixes = cuts.shared[0..cuts.count],
        .rewind_len = cuts.rewind,
    };

    app.opened.engine.submit(id, &request, .{ .ctx = app, .event = onEvent }) catch |err| {
        setError(err_out, @errorName(err));
        app.mutex.lockUncancelable(app.io);
        app.eos = &.{};
        app.committed = &.{};
        app.cb = null;
        app.cb_ctx = null;
        app.mutex.unlock(app.io);
        return -1;
    };

    app.mutex.lockUncancelable(app.io);
    var cancel_sent = false;
    while (!app.finished) {
        if (!cancel_sent and is_cancelled(cancel_ctx)) {
            app.mutex.unlock(app.io);
            app.opened.engine.cancel(id);
            app.mutex.lockUncancelable(app.io);
            cancel_sent = true;
        } else if (cancel_sent) {
            app.cond.waitUncancelable(app.io, &app.mutex);
        } else {
            app.cond.waitTimeout(app.io, &app.mutex, .{ .duration = .{ .raw = .fromMilliseconds(50), .clock = .awake } }) catch {};
        }
    }
    const done = app.committed_len;
    prompt_out.* = app.prompt_tokens;
    completion_out.* = @intCast(done);
    cached_out.* = app.cached_tokens;
    cache_reason_out.* = app.cache_reason;
    const failed = app.failed;
    if (app.failure) |message| err_out.* = message.ptr;
    app.failure = null;
    app.eos = &.{};
    app.committed = &.{};
    app.cb = null;
    app.cb_ctx = null;
    app.mutex.unlock(app.io);
    if (failed and err_out.* == null) setError(err_out, "TensorFold generation failed");
    return if (failed) -1 else 0;
}

export fn tf_app_free_string(ptr: ?[*:0]u8) callconv(.c) void {
    if (ptr) |p| std.heap.c_allocator.free(std.mem.span(p));
}
