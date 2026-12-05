//! A blocking C ABI for the iOS app: one model, one prompt, a text callback per
//! committed token batch. Prompt rendering and tool parsing stay in the app.
const std = @import("std");
const api = @import("engine_api");
const engines = @import("app_engines");
const tokenizer = @import("tokenizer");

const Callback = *const fn (ctx: ?*anyopaque, text: [*]const u8, len: usize) callconv(.c) void;

const App = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    threaded: std.Io.Threaded,
    io: std.Io,
    opened: api.Opened,
    opened_ok: bool = false,
    tok: tokenizer.Tokenizer,
    tok_ok: bool = false,
    model_type: [:0]u8,

    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    current_id: api.Id = 0,
    next_id: api.Id = 1,
    finished: bool = false,
    prompt_tokens: u32 = 0,
    completion_tokens: u32 = 0,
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
        .tokens => |tokens| {
            app.mutex.lockUncancelable(app.io);
            const cap = app.committed.len;
            for (tokens) |t| {
                if (app.committed_len == cap) break;
                app.committed[app.committed_len] = t;
                app.committed_len += 1;
            }
            const decoded = app.tok.decode(app.gpa, app.committed[0..app.committed_len], true) catch null;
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
        .finished => {
            app.mutex.lockUncancelable(app.io);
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
    gpa.free(app.model_type);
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
    app.gpa = gpa;
    app.arena = std.heap.ArenaAllocator.init(gpa);
    app.threaded = std.Io.Threaded.init(gpa, .{});
    app.io = app.threaded.io();
    app.model_type = gpa.dupeSentinel(u8, model_type, 0) catch {
        app.threaded.deinit();
        app.arena.deinit();
        gpa.destroy(app);
        setError(err_out, "out of memory");
        return null;
    };

    const io = app.threaded.io();
    var problem: []const u8 = "";
    const maybe = engines.open(app.arena.allocator(), gpa, io, .{
        .dir = dir,
        .model_type = model_type,
        .context = null,
        .lanes = 1,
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
    return app;
}

export fn tf_app_close(app: *App) callconv(.c) void {
    shutdown(app);
}

export fn tf_app_generate(
    app: *App,
    prompt_ptr: [*:0]const u8,
    max_tokens: u32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    seed: u64,
    cb: ?Callback,
    cb_ctx: ?*anyopaque,
    prompt_out: *u32,
    completion_out: *u32,
    err_out: *?[*:0]u8,
) callconv(.c) i32 {
    err_out.* = null;
    prompt_out.* = 0;
    completion_out.* = 0;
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
    app.committed_len = 0;
    app.emitted = 0;
    app.finished = false;
    app.cb = cb;
    app.cb_ctx = cb_ctx;
    app.current_id = app.next_id;
    app.next_id +%= 1;
    const id = app.current_id;
    app.prompt_tokens = @intCast(prompt.len);
    app.mutex.unlock(app.io);

    var request = api.Request{
        .prompt = prompt,
        .max_tokens = max_tokens,
        .sampling = if (temperature > 0) .{
            .seed = seed,
            .temperature = temperature,
            .top_k = top_k,
            .top_p = top_p,
        } else null,
        .drafts = false,
    };

    app.opened.engine.submit(id, &request, .{ .ctx = app, .event = onEvent }) catch |err| {
        setError(err_out, @errorName(err));
        app.mutex.lockUncancelable(app.io);
        app.committed = &.{};
        app.cb = null;
        app.cb_ctx = null;
        app.mutex.unlock(app.io);
        return -1;
    };

    app.mutex.lockUncancelable(app.io);
    while (!app.finished) app.cond.waitUncancelable(app.io, &app.mutex);
    const done = app.committed_len;
    prompt_out.* = app.prompt_tokens;
    completion_out.* = @intCast(done);
    app.committed = &.{};
    app.cb = null;
    app.cb_ctx = null;
    app.mutex.unlock(app.io);
    return 0;
}

export fn tf_app_cancel(app: *App) callconv(.c) void {
    app.mutex.lockUncancelable(app.io);
    const id = app.current_id;
    app.mutex.unlock(app.io);
    if (id != 0) app.opened.engine.cancel(id);
}

export fn tf_app_free_string(ptr: ?[*:0]u8) callconv(.c) void {
    if (ptr) |p| std.heap.c_allocator.free(std.mem.span(p));
}
