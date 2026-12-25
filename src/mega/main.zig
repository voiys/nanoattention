//! nano: the model-agnostic megakernel executable. The front end is chosen by
//! the checkpoint's config.json model_type.
const std = @import("std");
const builtin = @import("builtin");
const ir = @import("ir.zig");
const exec = @import("exec.zig");
const loader = @import("loader.zig");
const frontend = @import("frontend.zig");
const session = @import("session.zig");
const bench = @import("bench.zig");
const dflash2 = @import("dflash2.zig");
const vision_mod = @import("vision.zig");
const tokenizer_mod = @import("tokenizer.zig");
const io = @import("io.zig");
const kv_cartridge = @import("kv_cartridge.zig");
const presets = @import("presets.zig");
const Knobs = @import("knobs.zig").Knobs;
const weights = @import("weights");

pub const std_options_debug_threaded_io: ?*std.Io.Threaded = if (builtin.os.tag == .ios) null else std.Io.Threaded.global_single_threaded;
pub const std_options_debug_io: std.Io = if (builtin.os.tag == .ios) io.ios_debug_io else std.Io.Threaded.global_single_threaded.io();

const usage =
    \\nano: model-agnostic Zig + Metal megakernel (Apple Silicon)
    \\  nano inspect CHECKPOINT
    \\  nano encode CHECKPOINT --tokens-file F --kv-out PATH [--kv-in BASE.nkv] [--kv-dtype f32|bf16] [--hidden-out PATH] [--feed T]
    \\  nano eval CHECKPOINT --tokens-file F [--feed T] [--positions-file F | --positions all|i,j,..]
    \\        [--logits-out PATH] [--hidden-out PATH] [--greedy N] [--heads-out PATH [--heads-from POS] [--attention-out PATH]]
    \\  nano generate CHECKPOINT --tokens-file F [--max-tokens N]
    \\  nano session CHECKPOINT [--context N] [--kv-in PATH] [--draft PATH] [--tree] [--tree-nodes N]
    \\  nano cls eval CHECKPOINT --mode full-kv|sink-recent|cls-zero-ttt|cls ...
    \\  nano mlx-op linear --m M --k K --n N --group G --weights W --x X --out Y  (src/mega/mlxop.zig)
    \\  nano bench CHECKPOINT --prompt-tokens N [--decode-tokens 256] [--repeats 3] [--bench-tokens F]
    \\        [--decode-mode teacher-forced|greedy | --bench-greedy 1] [--profile-decode 1]
    \\        (uses the model's tuned preset; pass --knobs reference for the unoptimized reference)
    \\  nano attnbench [REPEATS] [KEYS...] [rows=N]  (Inkling relative attention on synthetic K/V)
    \\  nano decide CHECKPOINT --request FILE|JSON [--image PATH]... [--set-size N] [--score-readout median|mean|argmax] [--abstain-below F] [--bench N] [--max-pixels N]
    \\Common: --context N (default 4096), --knobs PRESET|FILE.json (presets: reference, inkling, exact,
    \\        mlx-prefill, qwen38, nanbeige, lfm-ios), --knob name=value (repeatable, applied after --knobs),
    \\        --kv-in PATH, --kv-out PATH, --kv-dtype f32|bf16,
    \\        --sliding-visible N, --embed-round none|bf16,
    \\        --loop-passes 1..N, --loopcd off|hidden|logits|logits-adaptive,
    \\        --loopcd-omega W (default 1.0), --loopcd-weak-pass N (default 1),
    \\        --nope off|global|all.
    \\Token files are a JSON array or {"tokens":[...]}. eval feeds T tokens per
    \\forward (default 1) and writes raw little-endian float32: logits
    \\[positions, vocab] and residual streams [traces, tokens, width].
    \\Every generated token, including EOS, is committed to state in session.
    \\
;

pub const Common = struct {
    context: u32 = 4096,
    knobs: Knobs = .{},
    options: frontend.Options = .{},
};

fn parseTokens(a: std.mem.Allocator, bytes: []const u8, key: []const u8) ![]u32 {
    const value = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    const array = switch (value) {
        .array => |arr| arr,
        .object => |o| switch (o.get(key) orelse return error.InvalidTokenFile) {
            .array => |arr| arr,
            else => return error.InvalidTokenFile,
        },
        else => return error.InvalidTokenFile,
    };
    const out = try a.alloc(u32, array.items.len);
    for (array.items, out) |item, *t| t.* = switch (item) {
        .integer => |n| std.math.cast(u32, n) orelse return error.InvalidTokenFile,
        else => return error.InvalidTokenFile,
    };
    return out;
}

pub fn main(init_arg: if (builtin.os.tag == .ios) std.process.Init.Minimal else std.process.Init) !void {
    if (builtin.os.tag == .ios) {
        const gpa = std.heap.c_allocator;
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        var environ_map = try init_arg.environ.createMap(gpa);
        defer environ_map.deinit();
        const preopens = try std.process.Preopens.init(arena.allocator());
        return runMain(.{
            .minimal = init_arg,
            .arena = &arena,
            .gpa = gpa,
            .io = io.ios_debug_io,
            .environ_map = &environ_map,
            .preopens = preopens,
        });
    } else {
        return runMain(init_arg);
    }
}

fn runMain(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const gpa = init.gpa;
    var args = std.process.Args.Iterator.init(init.minimal.args);
    _ = args.skip();
    // ---- cli ----
    // run, chat, tokenize, detokenize, --version and the full --help (src/mega/cli.zig).
    if (try @import("cli.zig").dispatch(init, args, usage)) return;
    // ---- end cli ----
    const command = args.next() orelse return io.out(usage);
    if (std.mem.eql(u8, command, "--help") or std.mem.eql(u8, command, "help")) return io.out(usage);
    // decode search: kernel timing on synthetic weights (no checkpoint); run under the inference lock.
    if (std.mem.eql(u8, command, "microbench")) {
        const reps = if (args.next()) |v| try std.fmt.parseInt(u32, v, 10) else 50;
        return @import("microbench.zig").run(a, reps);
    }
    // long-context decode: single-row relative attention variants on synthetic K/V (run under the lock).
    if (std.mem.eql(u8, command, "attnbench")) {
        var rest: std.ArrayList([]const u8) = .empty;
        while (args.next()) |v| try rest.append(a, v);
        return @import("attnbench.zig").run(a, rest.items);
    }
    // LiquidAI d1-2B System One typed decisions.
    if (std.mem.eql(u8, command, "decide")) {
        var rest: std.ArrayList([]const u8) = .empty;
        while (args.next()) |v| try rest.append(a, v);
        return @import("d1.zig").runCli(gpa, a, rest.items);
    }
    // decode climb 2: dispatch, barrier and read-back costs (synthetic; run under the lock).
    if (std.mem.eql(u8, command, "d2-probe")) {
        var rest: std.ArrayList([]const u8) = .empty;
        while (args.next()) |v| try rest.append(a, v);
        return @import("decode2_probe.zig").run(a, rest.items);
    }
    // climb 2, exact prefill: exact multi-row linear kernels on synthetic weights; run under the inference lock.
    if (std.mem.eql(u8, command, "exact2-bench")) {
        const tokens = if (args.next()) |v| try std.fmt.parseInt(u32, v, 10) else 1024;
        const reps = if (args.next()) |v| try std.fmt.parseInt(u32, v, 10) else 10;
        return @import("exact2.zig").run(a, tokens, reps);
    }
    // prefill-mlx: one MLX-arithmetic operation on given inputs (tools/nano_mlx_ops.py).
    if (std.mem.eql(u8, command, "mlx-op")) {
        var rest: std.ArrayList([]const u8) = .empty;
        while (args.next()) |v| try rest.append(a, v);
        return @import("mlxop.zig").run(a, rest.items);
    }
    if (std.mem.eql(u8, command, "serve-bench")) {
        if (!weights.metal.is_cuda) return error.UnsupportedBackend;
        var rest: std.ArrayList([]const u8) = .empty;
        while (args.next()) |v| try rest.append(a, v);
        return @import("serve_bench.zig").run(gpa, a, rest.items);
    }
    if (std.mem.eql(u8, command, "cls")) {
        var rest: std.ArrayList([]const u8) = .empty;
        while (args.next()) |v| try rest.append(a, v);
        return @import("cls/cls.zig").runCli(gpa, a, rest.items);
    }
    const directory = args.next() orelse return error.MissingCheckpoint;
    var common: Common = .{};
    var tokens: ?[]u32 = null;
    var positions_spec: ?[]const u8 = null;
    var positions_file: ?[]const u8 = null;
    var logits_out: ?[]const u8 = null;
    var hidden_out: ?[]const u8 = null;
    var feed: u32 = 1;
    var greedy: u32 = 0;
    var heads_out: ?[]const u8 = null;
    var heads_from: u32 = 0;
    var attention_out: ?[]const u8 = null;
    var kv_in: ?[]const u8 = null;
    var kv_out: ?[]const u8 = null;
    var kv_dtype: kv_cartridge.DType = .f32;
    var max_tokens: u32 = 32;
    var draft_dir: ?[]const u8 = null;
    var bench_input: bench.Input = .{};
    var tree_nodes_set = false;
    var knobs_arg: ?[]const u8 = null;
    // --knob flags apply after --knobs FILE whatever their order on the line.
    var knob_flags: std.ArrayList([]const u8) = .empty;
    while (args.next()) |flag| {
        if (std.mem.eql(u8, flag, "--tree")) {
            bench_input.tree = true;
            continue;
        }
        const value = args.next() orelse return error.MissingArgumentValue;
        if (std.mem.eql(u8, flag, "--context")) {
            common.context = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--knobs")) {
            knobs_arg = value;
        } else if (std.mem.eql(u8, flag, "--knob")) {
            try knob_flags.append(a, value);
        } else if (std.mem.eql(u8, flag, "--sliding-visible")) {
            common.options.sliding_visible = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--embed-round")) {
            common.options.embed_round = std.meta.stringToEnum(ir.Round, value) orelse return error.InvalidEmbedRound;
        } else if (std.mem.eql(u8, flag, "--loop-passes")) {
            common.options.loop_passes = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--loopcd")) {
            common.options.loopcd = frontend.parseLoopCdMode(value) orelse return error.InvalidLoopCdMode;
        } else if (std.mem.eql(u8, flag, "--loopcd-omega")) {
            common.options.loopcd_omega = try std.fmt.parseFloat(f32, value);
            if (!std.math.isFinite(common.options.loopcd_omega) or common.options.loopcd_omega < 0) return error.InvalidLoopCdOmega;
        } else if (std.mem.eql(u8, flag, "--loopcd-weak-pass")) {
            common.options.loopcd_weak_pass = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--nope")) {
            common.options.nope = frontend.parseNoPeMode(value) orelse return error.InvalidNoPeMode;
        } else if (std.mem.eql(u8, flag, "--tokens-file")) {
            tokens = try parseTokens(a, try loader.readFile(a, value), "tokens");
        } else if (std.mem.eql(u8, flag, "--tokens")) {
            var list: std.ArrayList(u32) = .empty;
            var iter = std.mem.splitScalar(u8, value, ',');
            while (iter.next()) |item| try list.append(a, try std.fmt.parseInt(u32, item, 10));
            tokens = list.items;
        } else if (std.mem.eql(u8, flag, "--positions")) {
            positions_spec = value;
        } else if (std.mem.eql(u8, flag, "--positions-file")) {
            positions_file = value;
        } else if (std.mem.eql(u8, flag, "--logits-out")) {
            logits_out = value;
        } else if (std.mem.eql(u8, flag, "--hidden-out")) {
            hidden_out = value;
        } else if (std.mem.eql(u8, flag, "--feed")) {
            feed = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--heads-out")) {
            heads_out = value;
        } else if (std.mem.eql(u8, flag, "--attention-out")) {
            attention_out = value;
        } else if (std.mem.eql(u8, flag, "--heads-from")) {
            heads_from = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--greedy")) {
            greedy = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--max-tokens")) {
            max_tokens = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--prompt-tokens")) {
            bench_input.prompt_tokens = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--decode-tokens")) {
            bench_input.decode_tokens = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--decode-mode")) {
            bench_input.greedy = if (std.mem.eql(u8, value, "greedy")) true else if (std.mem.eql(u8, value, "teacher-forced")) false else return error.InvalidBenchmarkDecodeMode;
        } else if (std.mem.eql(u8, flag, "--bench-tokens")) {
            bench_input.tokens = try loader.readFile(a, value);
        } else if (std.mem.eql(u8, flag, "--bench-greedy")) {
            bench_input.greedy = std.mem.eql(u8, value, "1");
        } else if (std.mem.eql(u8, flag, "--profile-decode")) {
            bench_input.profile_decode = std.mem.eql(u8, value, "1");
        } else if (std.mem.eql(u8, flag, "--decode-detail")) {
            bench_input.decode_detail = std.mem.eql(u8, value, "1"); // decode climb 2
        } else if (std.mem.eql(u8, flag, "--repeats")) {
            bench_input.repeats = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--kv-in")) {
            kv_in = value;
        } else if (std.mem.eql(u8, flag, "--kv-out")) {
            kv_out = value;
        } else if (std.mem.eql(u8, flag, "--kv-dtype")) {
            kv_dtype = kv_cartridge.parseDType(value) orelse return error.InvalidKvDType;
        } else if (std.mem.eql(u8, flag, "--draft")) {
            draft_dir = value;
        } else if (std.mem.eql(u8, flag, "--tree-nodes")) {
            const tn = try std.fmt.parseInt(u32, value, 10);
            if (tn < 1 or tn > 31) return error.InvalidTreeNodes;
            bench_input.tree_nodes = tn;
            bench_input.tree = true;
            tree_nodes_set = true;
        } else {
            std.debug.print("Unknown flag {s}\n", .{flag});
            return error.UnknownFlag;
        }
    }
    var preset_label: []const u8 = "reference";
    if (knobs_arg) |arg| {
        preset_label = arg;
        const json_bytes = presets.byName(arg) orelse try loader.readFile(a, arg);
        common.knobs = try Knobs.parseJson(a, json_bytes);
    } else if (std.mem.eql(u8, command, "bench")) {
        const cfg_path = try std.fs.path.join(a, &.{ directory, "config.json" });
        const cfg_bytes = try loader.readFile(a, cfg_path);
        const model_type = try exec.modelType(a, cfg_bytes);
        const name = presets.defaultNameForModel(model_type);
        preset_label = name;
        common.knobs = try Knobs.parseJson(a, presets.byName(name).?);
    }
    for (knob_flags.items) |value| {
        const eq = std.mem.indexOfScalar(u8, value, '=') orelse return error.InvalidKnob;
        try common.knobs.set(value[0..eq], value[eq + 1 ..]);
    }
    if (draft_dir != null) common.knobs.d2_gate = false;
    try common.knobs.validate();
    bench_input.preset = preset_label;

    if (std.mem.eql(u8, command, "inspect")) return inspect(gpa, a, directory, common);
    const loaded = try loader.load(gpa, a, directory, common.knobs, common.context, common.options);
    defer {
        loaded.deinit();
        gpa.destroy(loaded);
    }
    if (draft_dir != null and kv_in != null) return error.DraftWithKvCartridgeUnsupported;
    var draft: ?*dflash2.Draft = null;
    if (draft_dir) |dd| {
        if (loaded.engine.batch < 8 and common.context >= 8) return error.DraftRequiresLargerBatch;
        draft = try dflash2.Draft.init(gpa, &loaded.engine, dd);
    }
    defer if (draft) |d| d.deinit();
    std.debug.print("nano: {s}, preset={s}, {d} ops, {d} states, context={d}, batch={d}, {d} mapped bytes\n", .{ loaded.program.meta.model_type, preset_label, loaded.program.ops.len, loaded.program.states.len, loaded.engine.context, loaded.engine.batch, loaded.store.bytes });
    if (std.mem.eql(u8, command, "session")) {
        if (kv_in) |path| _ = try kv_cartridge.load(&loaded.engine, a, path);
        var vision: ?vision_mod.VisionEncoder = null;
        var model_cfg_hash: u64 = 0;
        const cfg_path = try std.fs.path.join(a, &.{ directory, "config.json" });
        if (loader.readFile(a, cfg_path)) |cfg_bytes| {
            model_cfg_hash = std.hash.Wyhash.hash(0, cfg_bytes);
            if (vision_mod.hasVisionConfig(a, cfg_bytes)) {
                vision = vision_mod.VisionEncoder.init(gpa, loaded.ctx, loaded.store, cfg_bytes) catch null;
            }
        } else |_| {}
        defer if (vision) |*v| v.deinit();
        var cls_tok: ?tokenizer_mod.Tokenizer = null;
        const tok_candidates = [_][]const u8{
            try std.fs.path.join(a, &.{ directory, "tokenizer.json" }),
            try std.fs.path.join(a, &.{ directory, "tokenizer-compat", "tokenizer.json" }),
        };
        for (tok_candidates) |tok_path| {
            if (loader.readFile(a, tok_path)) |tok_bytes| {
                var diag: tokenizer_mod.Diagnostic = .{};
                if (tokenizer_mod.Tokenizer.init(gpa, tok_bytes, &diag)) |loaded_tok| {
                    cls_tok = loaded_tok;
                    break;
                } else |_| {}
            } else |_| {}
        }
        defer if (cls_tok) |*t| t.deinit();
        const session_tree_nodes: u32 = if (tree_nodes_set) bench_input.tree_nodes else 7;
        return session.runWithOptions(
            &loaded.engine,
            gpa,
            draft,
            if (vision) |*v| v else null,
            .{
                .tree = bench_input.tree,
                .tree_nodes = session_tree_nodes,
                .cls_tok = if (cls_tok) |*t| t else null,
                .model_cfg_hash = model_cfg_hash,
            },
        );
    }
    if (std.mem.eql(u8, command, "bench")) return bench.runWithDraft(&loaded.engine, a, bench_input, common.knobs, draft);
    const prompt = tokens orelse return error.MissingTokens;
    if (prompt.len == 0) return error.EmptyPrompt;
    if (std.mem.eql(u8, command, "encode")) return encodeCartridge(&loaded.engine, a, prompt, feed, kv_in, kv_out orelse return error.MissingKvOut, kv_dtype, hidden_out);
    if (std.mem.eql(u8, command, "generate")) return generate(&loaded.engine, a, prompt, max_tokens, kv_in, kv_out, kv_dtype, draft);
    if (std.mem.eql(u8, command, "eval")) {
        var positions: []u32 = undefined;
        if (positions_file) |f| {
            positions = try parseTokens(a, try loader.readFile(a, f), "positions");
        } else if (positions_spec == null or std.mem.eql(u8, positions_spec.?, "all")) {
            positions = try a.alloc(u32, prompt.len);
            for (positions, 0..) |*p, i| p.* = @intCast(i);
        } else {
            var list: std.ArrayList(u32) = .empty;
            var iter = std.mem.splitScalar(u8, positions_spec.?, ',');
            while (iter.next()) |item| try list.append(a, try std.fmt.parseInt(u32, item, 10));
            positions = list.items;
        }
        return evaluate(&loaded.engine, a, prompt, positions, feed, logits_out, hidden_out, greedy, heads_out, heads_from, attention_out, kv_in, kv_out, kv_dtype);
    }
    return error.UnknownCommand;
}

fn inspect(gpa: std.mem.Allocator, a: std.mem.Allocator, directory: []const u8, common: Common) !void {
    const ctx = try @import("gpu.zig").open();
    defer ctx.deinit();
    const config = try loader.readFile(a, try std.fs.path.join(a, &.{ directory, "config.json" }));
    var store = try weights.Store.init(a, ctx, directory, try exec.quantGroup(a, config));
    defer store.deinit();
    var program = try loader.buildProgram(gpa, a, directory, &store, common.options);
    defer program.deinit();
    var names: std.ArrayList([]const u8) = .empty;
    var counts: std.ArrayList(u32) = .empty;
    for (program.ops) |op| {
        for (names.items, 0..) |name, i| {
            if (std.mem.eql(u8, name, op.name())) {
                counts.items[i] += 1;
                break;
            }
        } else {
            try names.append(a, op.name());
            try counts.append(a, 1);
        }
    }
    try io.print(a, "model_type={s} vocab={d} max_context={d} weights={d} states={d} ops={d} head_ops={d} traces={d}\n", .{ program.meta.model_type, program.meta.vocab, program.meta.max_context, program.weights.len, program.states.len, program.ops.len, program.ops.len - program.head_start, program.traces.len });
    for (names.items, counts.items) |name, count| try io.print(a, "  op {s}: {d}\n", .{ name, count });
    var kinds: [6]u32 = @splat(0);
    for (program.states) |s| kinds[@backingInt(s.kind)] += 1;
    try io.print(a, "  states: tokens={d} scratch={d} sequence={d} ring={d} recurrent={d} position={d}\n", .{ kinds[0], kinds[1], kinds[2], kinds[3], kinds[4], kinds[5] });
    var bound: usize = 0;
    for (program.weights) |w| {
        _ = try exec.bindWeight(&store, w);
        bound += 1;
    }
    try io.print(a, "  bound {d}/{d} weights from {d} mapped bytes\n", .{ bound, program.weights.len, store.bytes });
    if (vision_mod.hasVisionConfig(a, config)) {
        if (vision_mod.VisionEncoder.init(gpa, ctx, &store, config)) |vis_val| {
            var vis = vis_val;
            defer vis.deinit();
            try io.print(a, "  vision: {s} layers={d} hidden={d} heads={d} patch={d} merge={d} text_hidden={d}\n", .{
                vis.modelTypeName(),
                vis.numLayers(),
                vis.hiddenSize(),
                vis.numHeads(),
                vis.patchSize(),
                vis.mergeSize(),
                vis.textHiddenSize(),
            });
        } else |err| switch (err) {
            error.UnsupportedVisionModelType => try io.print(a, "  vision: unsupported vision_config (ignored for text engine)\n", .{}),
            else => return err,
        }
    }
}

/// Prefill in chunks of the engine batch; returns with the last row's logits.
pub fn prefill(engine: *exec.Engine, tokens: []const u32) !u32 {
    var i: usize = 0;
    var last_row: u32 = 0;
    while (i < tokens.len) {
        const n = @min(engine.batch, tokens.len - i);
        const last = i + n == tokens.len;
        try engine.forward(tokens[i..][0..n], if (last) @intCast(n - 1) else @intCast(n));
        last_row = @intCast(n - 1);
        i += n;
    }
    return last_row;
}

fn isEos(engine: *const exec.Engine, token: u32) bool {
    return std.mem.indexOfScalar(u32, engine.program.meta.eos, token) != null;
}

fn encodeCartridge(engine: *exec.Engine, a: std.mem.Allocator, prompt: []const u32, feed_arg: u32, kv_in: ?[]const u8, kv_out: []const u8, kv_dtype: kv_cartridge.DType, hidden_out: ?[]const u8) !void {
    if (kv_in) |path| _ = try kv_cartridge.load(engine, a, path);
    const base_pos = engine.position;
    const T: u32 = @intCast(prompt.len);
    if (@as(u64, base_pos) + T > engine.context) return error.ContextExhausted;
    const feed = if (feed_arg == 1) engine.batch else if (feed_arg > engine.batch and engine.batch == engine.context) engine.batch else feed_arg;
    if (feed == 0 or feed > engine.batch) return error.InvalidFeed;

    const traces = engine.program.traces;
    var width: u32 = 0;
    for (traces) |t| width = @max(width, t.view.width);
    const hidden: ?[]f32 = if (hidden_out != null) try a.alloc(f32, traces.len * @as(usize, T) * width) else null;
    const chunk_trace: ?[]f32 = if (hidden_out != null) try a.alloc(f32, traces.len * @as(usize, feed) * width) else null;

    const enc_start = try io.now();
    var i: u32 = 0;
    while (i < T) {
        const n = @min(feed, T - i);
        try engine.forwardTraced(prompt[i..][0..n], n, if (chunk_trace) |c| .{ .data = c, .width = width } else null);
        if (hidden) |h| for (0..traces.len) |l| for (0..n) |r| {
            @memcpy(h[(l * T + i + r) * width ..][0..width], chunk_trace.?[(l * n + r) * width ..][0..width]);
        };
        i += n;
    }
    const encode_seconds = try io.now() - enc_start;

    if (hidden_out) |path| try io.writeFile(a, path, std.mem.sliceAsBytes(hidden.?));
    const save_start = try io.now();
    const saved = try kv_cartridge.save(engine, a, kv_out, kv_dtype, "{}");
    const save_seconds = try io.now() - save_start;

    const summary = .{
        .tokens = T,
        .base_position = base_pos,
        .position = saved.position,
        .encode_seconds = encode_seconds,
        .tokens_per_second = if (encode_seconds > 0) @as(f64, @floatFromInt(T)) / encode_seconds else 0,
        .save_seconds = save_seconds,
        .kv_bytes = saved.bytes,
        .dtype = saved.dtype.name(),
        .states = saved.states,
        .traces = traces.len,
        .trace_width = width,
    };
    try io.out(try std.json.Stringify.valueAlloc(a, summary, .{}));
    try io.out("\n");
}

fn generate(engine: *exec.Engine, a: std.mem.Allocator, prompt: []const u32, max_tokens: u32, kv_in: ?[]const u8, kv_out: ?[]const u8, kv_dtype: kv_cartridge.DType, draft: ?*dflash2.Draft) !void {
    if (draft != null and kv_in != null) return error.DraftWithKvCartridgeUnsupported;
    if (kv_in) |path| _ = try kv_cartridge.load(engine, a, path);
    const required: u64 = @as(u64, engine.position) + prompt.len + if (max_tokens == 0) 0 else max_tokens - 1;
    if (required > engine.context) return error.ContextExhausted;
    if (draft) |d| {
        const t0 = try io.now();
        const pf = try d.prefill(engine, prompt);
        const first_tok = try engine.next(pf.last_row);
        const t1 = try io.now();
        const out = try a.alloc(u32, max_tokens);
        const res = try d.decodeGreedy(engine, first_tok, out, .{ .stop_on_eos = true, .commit_all = kv_out != null });
        const t2 = try io.now();
        const dt = t2 - t1;
        const mean_acc = if (res.batches == 0) 0.0 else @as(f64, @floatFromInt(res.count)) / @as(f64, @floatFromInt(res.batches));
        const tok_s = if (dt > 0) @as(f64, @floatFromInt(res.count)) / dt else 0.0;
        std.debug.print("dflash2: prefill={d:.2}ms decode={d:.2}ms ({d:.1} tok/s) tokens={d} batches={d} proposed={d} accepted={d} mean_step={d:.2} draft={d:.2}ms verify={d:.2}ms\n", .{
            (t1 - t0) * 1000.0,
            dt * 1000.0,
            tok_s,
            res.count,
            res.batches,
            res.proposed,
            res.accepted,
            mean_acc,
            res.draft_seconds * 1000.0,
            res.verify_seconds * 1000.0,
        });
        if (kv_out) |path| _ = try kv_cartridge.save(engine, a, path, kv_dtype, "{}");
        try io.out(try std.json.Stringify.valueAlloc(a, .{ .tokens = out[0..res.count] }, .{}));
        try io.out("\n");
        return;
    }
    var row = try prefill(engine, prompt);
    var out: std.ArrayList(u32) = .empty;
    for (0..max_tokens) |i| {
        const token = try engine.next(row);
        try out.append(a, token);
        if (isEos(engine, token)) break;
        if (i + 1 < max_tokens) {
            try engine.forward(&.{token}, 0);
            row = 0;
        }
    }
    if (kv_out) |path| _ = try kv_cartridge.save(engine, a, path, kv_dtype, "{}");
    try io.out(try std.json.Stringify.valueAlloc(a, .{ .tokens = out.items }, .{}));
    try io.out("\n");
}

fn evaluate(engine: *exec.Engine, a: std.mem.Allocator, prompt: []const u32, positions: []const u32, feed_arg: u32, logits_out: ?[]const u8, hidden_out: ?[]const u8, greedy: u32, heads_out: ?[]const u8, heads_from: u32, attention_out: ?[]const u8, kv_in: ?[]const u8, kv_out: ?[]const u8, kv_dtype: kv_cartridge.DType) !void {
    if (kv_in) |path| _ = try kv_cartridge.load(engine, a, path);
    const base_pos = engine.position;
    // A feed beyond a context-clamped batch (engine.batch == context >= prompt)
    // means the whole prompt in one forward; it was rejected as InvalidFeed,
    // which made QD admission reject every batch > context (prefill search).
    const feed = if (feed_arg > engine.batch and engine.batch == engine.context) engine.batch else feed_arg;
    if (feed == 0 or feed > engine.batch) return error.InvalidFeed;
    const T: u32 = @intCast(prompt.len);
    for (positions, 0..) |p, i| {
        if (p >= T) return error.InvalidLogitPosition;
        if (i > 0 and p <= positions[i - 1]) return error.PositionsNotIncreasing;
    }
    if (@as(u64, base_pos) + T + greedy > engine.context) return error.ContextExhausted;
    const vocab = engine.program.meta.vocab;
    const logits = try a.alloc(f32, positions.len * vocab);
    const top1 = try a.alloc(u32, positions.len);
    const traces = engine.program.traces;
    var width: u32 = 0;
    for (traces) |t| width = @max(width, t.view.width);
    const hidden: ?[]f32 = if (hidden_out != null) try a.alloc(f32, traces.len * @as(usize, T) * width) else null;
    const chunk_trace: ?[]f32 = if (hidden_out != null) try a.alloc(f32, traces.len * @as(usize, feed) * width) else null;
    var dispatches: u64 = 0;
    var forwards: u64 = 0;
    var next_pos: usize = 0;
    var i: u32 = 0;
    // --heads-out: from position `heads_from` on, one row a forward with the engine's tap on
    // (what each attention visit's heads and each router did); before it, the usual feed.
    var tap: exec.Tap = .{ .gpa = a, .attention = attention_out != null, .context = base_pos + T };
    defer engine.tap = null;
    while (i < T) {
        var n = @min(feed, T - i);
        // (--heads-from alone gives the same chunking with the tap off, for comparing logits.)
        if (heads_out != null or heads_from != 0) {
            if (i < heads_from) n = @min(n, heads_from - i) else n = 1;
            engine.tap = if (heads_out != null and i >= heads_from) &tap else null;
        }
        // Head rows: from the first stored position in this chunk (always the prompt's last).
        var first: u32 = n;
        if (next_pos < positions.len and positions[next_pos] < i + n) first = positions[next_pos] - i;
        if (i + n == T) first = @min(first, n - 1);
        try engine.forwardTraced(prompt[i..][0..n], first, if (chunk_trace) |c| .{ .data = c, .width = width } else null);
        dispatches += engine.last.dispatches;
        forwards += 1;
        if (hidden) |h| for (0..traces.len) |l| for (0..n) |r| {
            @memcpy(h[(l * T + i + r) * width ..][0..width], chunk_trace.?[(l * n + r) * width ..][0..width]);
        };
        while (next_pos < positions.len and positions[next_pos] < i + n) : (next_pos += 1) {
            const row = positions[next_pos] - i;
            @memcpy(logits[next_pos * vocab ..][0..vocab], try engine.logits(row));
            top1[next_pos] = try engine.next(row);
        }
        i += n;
    }
    if (heads_out != null) engine.tap = &tap;
    var generated: std.ArrayList(u32) = .empty;
    var row: u32 = engine.out_end - 1;
    for (0..greedy) |g| {
        const token = try engine.next(row);
        try generated.append(a, token);
        if (isEos(engine, token) or g + 1 == greedy) break;
        try engine.forward(&.{token}, 0);
        row = 0;
    }
    if (logits_out) |path| try io.writeFile(a, path, std.mem.sliceAsBytes(logits));
    if (hidden_out) |path| try io.writeFile(a, path, std.mem.sliceAsBytes(hidden.?));
    if (heads_out) |path| {
        try io.writeFile(a, path, std.mem.sliceAsBytes(tap.norms.items));
        try io.writeFile(a, try std.fmt.allocPrint(a, "{s}.routes", .{path}), std.mem.sliceAsBytes(tap.routes.items));
    }
    if (attention_out) |path| {
        try io.writeFile(a, path, std.mem.sliceAsBytes(tap.weights.items));
        try io.writeFile(a, try std.fmt.allocPrint(a, "{s}.sink", .{path}), std.mem.sliceAsBytes(tap.sinks.items));
    }
    if (kv_out) |path| _ = try kv_cartridge.save(engine, a, path, kv_dtype, "{}");
    const summary = .{
        .tap_forwards = tap.forwards,
        .tap_context = tap.context,
        .tap_attention_worst = tap.worst,
        .tap_heads = tap.heads,
        .tap_top_k = tap.top_k,
        .tap_windows = tap.windows.items,
        .base_position = base_pos,
        .tokens = T,
        .feed = feed,
        .positions = positions,
        .top1 = top1,
        .greedy = generated.items,
        .vocab = vocab,
        .traces = traces.len,
        .trace_width = width,
        .forwards = forwards,
        .dispatches = dispatches,
    };
    try io.out(try std.json.Stringify.valueAlloc(a, summary, .{}));
    try io.out("\n");
}

test {
    _ = @import("ir.zig");
    _ = @import("lfm3.zig");
    _ = @import("qwen3_5.zig");
    _ = @import("inkling2_loop.zig");
    _ = @import("nanbeige.zig");
    _ = @import("packed.zig");
    _ = @import("knobs.zig");
    _ = @import("presets.zig");
    _ = @import("session.zig");
    _ = @import("kv_cartridge.zig");
    _ = @import("dflash2.zig");
    _ = @import("d1.zig");
    _ = @import("inkling_vision.zig");
    _ = @import("qwen4_vision.zig");
    _ = @import("vision.zig");
    _ = @import("kernel_tests.zig");
    _ = @import("cls/cls.zig");
}
test { _ = @import("plan.zig"); }
test { _ = @import("decode2_tests.zig"); } // decode climb 2
// ---- cli ----
test { _ = @import("cli.zig"); _ = @import("tokenizer.zig"); _ = @import("sample.zig"); _ = @import("chat.zig"); }
