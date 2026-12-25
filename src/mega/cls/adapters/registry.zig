//! Pluggable CLS Model-Adapter Registry & Auto-Dispatcher.
//!
//! Automatically resolves the right backend from `<model_dir>/config.json` `model_type`
//! (or explicit `--backend mega|glimmer|nemochonk|cmd` + `--backend-cmd <path>`):
//!   - `lfm3 | lfm2 | qwen3_5 | qwen3_5_text | qwen4_moe | qwen4_moe_text | nanbeige | inkling2_loop`
//!       -> `.mega` (`MegaAdapter`)
//!   - `muse_glimmer | muse_glimmer_text`
//!       -> `.glimmer` (`SubprocessAdapter`, auto-locating `build/glimmer/nano-glimmer` or `--backend-cmd`)
//!   - `mistral_large5 | nemochonk`
//!       -> `.nemochonk` (`SubprocessAdapter`, auto-locating `build/nemochonk/nano-nemochonk` or `--backend-cmd`)
//!   - Any unknown `model_type` with `--backend-cmd <bin>`
//!       -> `.subprocess` (`SubprocessAdapter`, zero Zig edits needed for future models!)
const std = @import("std");
const builtin = @import("builtin");
const adapter_mod = @import("../adapter.zig");
const mega_adapter = @import("mega.zig");
const subprocess_adapter = @import("subprocess.zig");
const tokenizer_mod = @import("../../tokenizer.zig");

const Allocator = std.mem.Allocator;

pub const BackendKind = adapter_mod.BackendKind;

pub fn isMegaModelType(model_type: []const u8) bool {
    const mega_types = [_][]const u8{
        "lfm3",
        "lfm2",
        "qwen3_5",
        "qwen3_5_text",
        "qwen4_moe",
        "qwen4_moe_text",
        "nanbeige",
        "inkling2_loop",
    };
    for (mega_types) |mt| {
        if (std.mem.eql(u8, model_type, mt)) return true;
    }
    return false;
}

pub fn isGlimmerModelType(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "muse_glimmer") or
        std.mem.eql(u8, model_type, "muse_glimmer_text");
}

pub fn isNemoChonkModelType(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "mistral_large5") or
        std.mem.eql(u8, model_type, "nemochonk");
}

/// Extract `model_type` from `config.json`, supporting both top-level `model_type`
/// and multimodal wrappers with `text_config.model_type`.
pub fn detectModelType(a: Allocator, cfg_bytes: []const u8) ![]const u8 {
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, cfg_bytes, .{});
    if (parsed != .object) return error.InvalidConfig;
    const root = parsed.object;
    if (root.get("model_type")) |mt| {
        if (mt == .string and mt.string.len > 0) return mt.string;
    }
    if (root.get("text_config")) |tc| {
        if (tc == .object) {
            if (tc.object.get("model_type")) |mt| {
                if (mt == .string and mt.string.len > 0) return mt.string;
            }
        }
    }
    return error.MissingModelType;
}

/// Resolve which adapter backend to instantiate for `model_type`.
pub fn resolveBackend(
    model_type: []const u8,
    explicit_backend: ?BackendKind,
    backend_cmd: ?[]const u8,
) !BackendKind {
    if (explicit_backend) |bk| {
        if (bk == .subprocess and backend_cmd == null) return error.MissingBackendCommand;
        return bk;
    }
    if (isGlimmerModelType(model_type)) return .glimmer;
    if (isNemoChonkModelType(model_type)) return .nemochonk;
    if (backend_cmd != null) return .subprocess;
    if (isMegaModelType(model_type)) return .mega;
    return error.UnsupportedModelType;
}

/// Locate the executable path for `.glimmer`, `.nemochonk`, or `.subprocess`.
pub fn resolveBackendCommand(
    a: Allocator,
    kind: BackendKind,
    explicit_cmd: ?[]const u8,
) ![]const u8 {
    if (explicit_cmd) |cmd| {
        if (cmd.len == 0) return error.MissingBackendCommand;
        return cmd;
    }

    const rel_subpath: []const u8 = switch (kind) {
        .glimmer => "build/glimmer/nano-glimmer",
        .nemochonk => "build/nemochonk/nano-nemochonk",
        .subprocess => return error.MissingBackendCommand,
        .mega => return error.InvalidBackendForCommand,
    };
    const bin_name: []const u8 = switch (kind) {
        .glimmer => "nano-glimmer",
        .nemochonk => "nano-nemochonk",
        else => unreachable,
    };

    // 1. Relative to current working directory.
    if (adapter_mod.fileExists(a, rel_subpath)) {
        return rel_subpath;
    }

    // 2. Relative to the `nano` executable directory (e.g. `<repo>/zig-out/bin/nano`).
    if (comptime builtin.os.tag != .ios) {
        if (std.process.executableDirPathAlloc(std.Io.Threaded.global_single_threaded.io(), a)) |exe_dir| {
            const candidates = [_][]const u8{
                try std.fs.path.join(a, &.{ exe_dir, rel_subpath }),
                try std.fs.path.join(a, &.{ exe_dir, "..", rel_subpath }),
                try std.fs.path.join(a, &.{ exe_dir, "..", "..", rel_subpath }),
                try std.fs.path.join(a, &.{ exe_dir, bin_name }),
            };
            for (candidates) |cand| {
                if (adapter_mod.fileExists(a, cand)) return cand;
            }
        } else |_| {}
    }

    std.debug.print(
        "nano cls: cannot locate '{s}' for backend '{s}'; build it or pass --backend-cmd <path>\n",
        .{ rel_subpath, kind.name() },
    );
    return error.BackendBinaryNotFound;
}

pub const OpenOptions = struct {
    model_dir: []const u8,
    explicit_backend: ?BackendKind = null,
    backend_cmd: ?[]const u8 = null,
    backend_args: []const []const u8 = &.{},
    // MegaAdapter-specific options:
    knobs_arg: ?[]const u8 = null,
    knob_flags: []const []const u8 = &.{},
    dflash_dir: ?[]const u8 = null,
    is_full_kv: bool = false,
    requested_context: u32 = 4096,
    hippo_cap: u32 = 1536,
    max_query_tokens: u32 = 512,
    max_gen_tokens: u32 = 32,
    full_kv_required_context: u32 = 0,
    explicit_context: ?u32 = null,
    // Subprocess telemetry optional max-seq limit:
    subprocess_max_seq: ?u32 = null,
    // Optional explicit opt-in for persistent `--cls-serve` mode on generic `--backend-cmd`.
    // Automatically enabled for `.glimmer` and `.nemochonk` backends.
    subprocess_use_serve: bool = false,
};

pub const OpenedAdapter = union(enum) {
    mega: *mega_adapter.MegaAdapter,
    subprocess: *subprocess_adapter.SubprocessAdapter,

    pub fn interface(self: *OpenedAdapter) adapter_mod.ClsAdapter {
        return switch (self.*) {
            .mega => |m| m.adapter(),
            .subprocess => |s| s.adapter(),
        };
    }

    pub fn deinit(self: *OpenedAdapter) void {
        switch (self.*) {
            .mega => |m| m.destroy(),
            .subprocess => |s| s.destroy(),
        }
    }
};

/// Inspect `<model_dir>/config.json`, resolve the backend, and open the appropriate adapter.
/// Transfers ownership of `tok_opt` (if non-null) to the returned `OpenedAdapter` on success.
pub fn open(
    gpa: Allocator,
    a: Allocator,
    opts: OpenOptions,
    tok_opt: ?tokenizer_mod.Tokenizer,
) !OpenedAdapter {
    const cfg_path = try std.fs.path.join(a, &.{ opts.model_dir, "config.json" });
    const cfg_bytes = adapter_mod.readFileAlloc(a, cfg_path, 16 * 1024 * 1024) catch |err| {
        if (opts.explicit_backend != null and opts.explicit_backend.? == .subprocess and opts.backend_cmd != null) {
            const sub = try subprocess_adapter.SubprocessAdapter.create(gpa, .{
                .backend_kind = .subprocess,
                .backend_bin = opts.backend_cmd.?,
                .model_dir = opts.model_dir,
                .extra_args = opts.backend_args,
                .max_seq = opts.subprocess_max_seq,
                .use_serve = opts.subprocess_use_serve,
            }, tok_opt);
            return .{ .subprocess = sub };
        }
        return err;
    };

    const model_type = detectModelType(a, cfg_bytes) catch |err| blk: {
        if (opts.backend_cmd != null) break :blk "unknown";
        return err;
    };
    const backend = try resolveBackend(model_type, opts.explicit_backend, opts.backend_cmd);

    return switch (backend) {
        .mega => .{
            .mega = try mega_adapter.MegaAdapter.create(gpa, .{
                .model_dir = opts.model_dir,
                .knobs_arg = opts.knobs_arg,
                .knob_flags = opts.knob_flags,
                .dflash_dir = opts.dflash_dir,
                .is_full_kv = opts.is_full_kv,
                .requested_context = opts.requested_context,
                .hippo_cap = opts.hippo_cap,
                .max_query_tokens = opts.max_query_tokens,
                .max_gen_tokens = opts.max_gen_tokens,
                .full_kv_required_context = opts.full_kv_required_context,
                .explicit_context = opts.explicit_context,
            }, tok_opt),
        },
        .glimmer, .nemochonk, .subprocess => blk: {
            const bin = try resolveBackendCommand(a, backend, opts.backend_cmd);
            var extra_args: std.ArrayList([]const u8) = .empty;
            try extra_args.appendSlice(a, opts.backend_args);
            if (backend == .glimmer) {
                if (opts.dflash_dir) |dd| {
                    try extra_args.appendSlice(a, &.{ "--dflash", dd });
                }
            }
            const bin_base = std.fs.path.basename(bin);
            const is_known_native_bin = std.mem.eql(u8, bin_base, "nano-glimmer") or
                std.mem.eql(u8, bin_base, "nano-nemochonk");
            const is_native_serve = (backend == .glimmer or backend == .nemochonk or is_known_native_bin);
            // In CLS / sink-recent modes (`!is_full_kv`), stay strictly O(1) independent of
            // `opts.requested_context` (matching `MegaAdapter.computeClsEngineContext`, with a
            // 4096 floor so Stage-1 telemetry windows stay full 4096-token chunks).
            const needed_ctx: u32 = if (opts.explicit_context) |ec|
                ec
            else if (opts.is_full_kv)
                @max(opts.requested_context, opts.full_kv_required_context)
            else
                @max(@as(u32, 4096), opts.hippo_cap +| opts.max_query_tokens +| opts.max_gen_tokens +| 128);
            const effective_max_seq: ?u32 = opts.subprocess_max_seq orelse if (is_native_serve)
                needed_ctx
            else
                null;
            break :blk .{
                .subprocess = try subprocess_adapter.SubprocessAdapter.create(gpa, .{
                    .backend_kind = backend,
                    .backend_bin = bin,
                    .model_dir = opts.model_dir,
                    .extra_args = extra_args.items,
                    .max_seq = effective_max_seq,
                    .use_model_flag = is_native_serve,
                    .use_serve = opts.subprocess_use_serve or is_native_serve,
                }, tok_opt),
            };
        },
    };
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "registry auto-dispatches all Mega, Glimmer, NemoChonk, and custom --backend-cmd models" {
    const mega_models = [_][]const u8{
        "lfm3",
        "lfm2",
        "qwen3_5",
        "qwen3_5_text",
        "qwen4_moe",
        "qwen4_moe_text",
        "nanbeige",
        "inkling2_loop",
    };
    for (mega_models) |mt| {
        try std.testing.expectEqual(BackendKind.mega, try resolveBackend(mt, null, null));
    }

    try std.testing.expectEqual(BackendKind.glimmer, try resolveBackend("muse_glimmer", null, null));
    try std.testing.expectEqual(BackendKind.glimmer, try resolveBackend("muse_glimmer_text", null, null));
    try std.testing.expectEqual(BackendKind.nemochonk, try resolveBackend("mistral_large5", null, null));
    try std.testing.expectEqual(BackendKind.nemochonk, try resolveBackend("nemochonk", null, null));

    // Unknown model_type with `--backend-cmd` routes cleanly to `.subprocess` with zero Zig edits!
    try std.testing.expectEqual(BackendKind.subprocess, try resolveBackend("future_model_v9", null, "/usr/local/bin/custom-runner"));
    // Unknown model_type without `--backend-cmd` fails loud!
    try std.testing.expectError(error.UnsupportedModelType, resolveBackend("future_model_v9", null, null));

    // Explicit `--backend` overrides auto-detection, and `--backend cmd` requires `--backend-cmd`.
    try std.testing.expectEqual(BackendKind.glimmer, try resolveBackend("lfm3", .glimmer, null));
    try std.testing.expectEqual(BackendKind.subprocess, try resolveBackend("lfm3", .subprocess, "/bin/echo"));
    try std.testing.expectError(error.MissingBackendCommand, resolveBackend("lfm3", .subprocess, null));
}

test "registry detectModelType handles both top-level and text_config wrapped configs" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try std.testing.expectEqualStrings("lfm3", try detectModelType(a, "{\"model_type\":\"lfm3\"}"));
    try std.testing.expectEqualStrings(
        "muse_glimmer_text",
        try detectModelType(a, "{\"text_config\":{\"model_type\":\"muse_glimmer_text\"}}"),
    );
    try std.testing.expectError(error.MissingModelType, detectModelType(a, "{\"hidden_size\":1024}"));
}

test "registry open enables persistent --cls-serve for glimmer/nemochonk and keeps generic subprocess stateless" {
    const io = @import("../../io.zig");
    const c_fns = struct {
        extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
        extern "c" fn rmdir([*:0]const u8) c_int;
        extern "c" fn unlink([*:0]const u8) c_int;
    };

    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var tmp_tmpl = "/tmp/nano-cls-reg-XXXXXX".*;
    const dir = std.mem.span(c_fns.mkdtemp(&tmp_tmpl) orelse return error.TempDirectoryFailed);
    defer _ = c_fns.rmdir(dir);

    const cfg_path = try std.fmt.allocPrintSentinel(a, "{s}/config.json", .{dir}, 0);
    defer _ = c_fns.unlink(cfg_path);
    const tok_path = try std.fmt.allocPrintSentinel(a, "{s}/tokenizer.json", .{dir}, 0);
    defer _ = c_fns.unlink(tok_path);

    const mini_tok_json =
        \\{
        \\  "version": "1.0",
        \\  "added_tokens": [{"id": 0, "content": "<bos>", "special": true}],
        \\  "normalizer": null,
        \\  "pre_tokenizer": {
        \\    "type": "Sequence",
        \\    "pretokenizers": [
        \\      {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
        \\      {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
        \\    ]
        \\  },
        \\  "post_processor": null,
        \\  "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"<bos>": 0, "a": 1},
        \\    "merges": []
        \\  }
        \\}
    ;
    try io.writeFile(a, tok_path, mini_tok_json);

    // 1. Glimmer auto-enables persistent --cls-serve (`supports_zero_clone_rollback == true`)
    //    and derives effective `max_seq` from context / full-kv sizing + sets `dflash_enabled`.
    try io.writeFile(a, cfg_path, "{\"model_type\":\"muse_glimmer_text\",\"vocab_size\":16}");
    {
        var opened = try open(gpa, a, .{
            .model_dir = dir,
            .backend_cmd = "/tmp/fake-glimmer",
            .dflash_dir = "/tmp/fake-dflash",
            .is_full_kv = true,
            .full_kv_required_context = 12288,
        }, null);
        defer opened.deinit();
        try std.testing.expectEqual(BackendKind.glimmer, opened.interface().info().backend);
        try std.testing.expect(opened.interface().info().supports_zero_clone_rollback);
        try std.testing.expect(opened.interface().info().dflash_enabled);
        try std.testing.expectEqual(@as(?u32, 12288), opened.subprocess.max_seq);
    }

    // 2. NemoChonk auto-enables persistent --cls-serve (`supports_zero_clone_rollback == true`),
    //    respects explicit_context sizing, and stays strictly O(1) in CLS mode even when
    //    `requested_context` scales to 133120 (Gate G2 constant warm memory).
    try io.writeFile(a, cfg_path, "{\"model_type\":\"mistral_large5\",\"vocab_size\":16}");
    {
        var opened = try open(gpa, a, .{
            .model_dir = dir,
            .backend_cmd = "/tmp/fake-nemochonk",
            .explicit_context = 16384,
        }, null);
        defer opened.deinit();
        try std.testing.expectEqual(BackendKind.nemochonk, opened.interface().info().backend);
        try std.testing.expect(opened.interface().info().supports_zero_clone_rollback);
        try std.testing.expect(!opened.interface().info().dflash_enabled);
        try std.testing.expectEqual(@as(?u32, 16384), opened.subprocess.max_seq);
    }
    {
        var opened = try open(gpa, a, .{
            .model_dir = dir,
            .backend_cmd = "/tmp/fake-nemochonk",
            .is_full_kv = false,
            .requested_context = 133120,
            .hippo_cap = 1536,
            .max_query_tokens = 256,
            .max_gen_tokens = 128,
        }, null);
        defer opened.deinit();
        try std.testing.expectEqual(@as(?u32, 4096), opened.subprocess.max_seq);
    }

    // 3. Generic `--backend-cmd` remains stateless (`supports_zero_clone_rollback == false`) unless opted in.
    try io.writeFile(a, cfg_path, "{\"model_type\":\"custom_external\",\"vocab_size\":16}");
    {
        var opened = try open(gpa, a, .{
            .model_dir = dir,
            .backend_cmd = "/tmp/custom-script.py",
        }, null);
        defer opened.deinit();
        try std.testing.expectEqual(BackendKind.subprocess, opened.interface().info().backend);
        try std.testing.expect(!opened.interface().info().supports_zero_clone_rollback);
    }
    {
        var opened = try open(gpa, a, .{
            .model_dir = dir,
            .backend_cmd = "/tmp/custom-script.py",
            .subprocess_use_serve = true,
        }, null);
        defer opened.deinit();
        try std.testing.expectEqual(BackendKind.subprocess, opened.interface().info().backend);
        try std.testing.expect(opened.interface().info().supports_zero_clone_rollback);
    }
}
