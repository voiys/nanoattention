//! `nano-ideogram`: standalone Ideogram 4.6 dev inference, server, benchmarking, and parity CLI.
const std = @import("std");
const config = @import("config.zig");
const dit = @import("dit.zig");
const gpu = @import("gpu.zig");
const image = @import("image.zig");
const pipeline = @import("pipeline.zig");
const tokenizer_mod = @import("tokenizer.zig");
const vae = @import("vae.zig");
const weights = @import("weights.zig");

extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;

const max_serve_line_bytes: usize = 128 * 1024 * 1024;

const usage =
    \\usage: nano-ideogram <command> [options]
    \\
    \\commands:
    \\  generate   --model DIR [--prompt TEXT] [--output out.png] [--width W] [--height H]
    \\             [--reference-image PATH ...] [--init-image PATH] [--mask PATH]
    \\             [--strength 1.0] [--teacache 0.0] [--num-images 1]
    \\             [--hires-size WxH] [--hires-steps 6] [--hires-strength 0.45]
    \\             [--steps 12] [--mu 1.25] [--std 2.25] [--alpha 0.25] [--seed 0]
    \\             [--snapback | --no-snapback] [--unpack-fp8 | --no-unpack-fp8]
    \\             [--profile] [--z0-file PATH] [--dump-dir DIR]
    \\             [--tokens-file PATH] [--llm-file PATH] [--min-image-side 256]
    \\  serve      --model DIR [--unpack-fp8 | --no-unpack-fp8] [--min-image-side 256]
    \\  inspect    --model DIR
    \\  bench-dit  [--layers 34] [--width 1024] [--height 1024] [--steps 12]
    \\             [--text-tokens 64] [--ref-tokens 0] [--fp8] [--profile]
    \\  bench-vae  [--width 1024] [--height 1024] [--f32]
    \\  tokenize   --tokenizer PATH --prompt TEXT [--chat] [--add-gen-prompt] [--out-json PATH]
    \\  snapback   --output-img PATH --ref-img PATH --out PATH [--no-shade-match]
    \\
    \\env:
    \\  NANO_IDEOGRAM_UNPACK_FP8=0|1   override auto FP8->BF16 unpacking on Metal 4
    \\
;

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len <= 1) return fail("{s}", .{usage});
    const cmd = args[1];
    const rest = args[2..];

    if (isHelp(cmd)) return print(init.io, "{s}", .{usage});
    if (std.mem.eql(u8, cmd, "generate")) return cmdGenerate(init, rest);
    if (std.mem.eql(u8, cmd, "serve")) return cmdServe(init, rest);
    if (std.mem.eql(u8, cmd, "inspect")) return cmdInspect(init, rest);
    if (std.mem.eql(u8, cmd, "bench-dit")) return cmdBenchDit(init, rest);
    if (std.mem.eql(u8, cmd, "bench-vae")) return cmdBenchVae(init, rest);
    if (std.mem.eql(u8, cmd, "tokenize")) return cmdTokenize(init, rest);
    if (std.mem.eql(u8, cmd, "snapback")) return cmdSnapback(init, rest);
    return fail("unknown command: {s}\n{s}", .{ cmd, usage });
}

fn cmdGenerate(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var model_dir: ?[]const u8 = null;
    var prompt: ?[]const u8 = null;
    var output_path: []const u8 = "out.png";
    var init_image_path: ?[]const u8 = null;
    var mask_path: ?[]const u8 = null;
    var unpack_fp8: ?bool = null;
    var ref_paths: std.ArrayList([]const u8) = .empty;
    defer ref_paths.deinit(gpa);
    var opts: pipeline.Options = .{};
    var pipe_cfg: config.PipelineConfig = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--model")) {
            model_dir = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            prompt = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--output")) {
            output_path = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--width")) {
            opts.width = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--height")) {
            opts.height = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--reference-image")) {
            try ref_paths.append(gpa, nextVal(args, &i, arg));
        } else if (std.mem.eql(u8, arg, "--init-image")) {
            init_image_path = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--mask")) {
            mask_path = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--strength")) {
            opts.strength = @floatCast(parseF64(nextVal(args, &i, arg), arg));
        } else if (std.mem.eql(u8, arg, "--teacache")) {
            opts.teacache = @floatCast(parseF64(nextVal(args, &i, arg), arg));
        } else if (std.mem.eql(u8, arg, "--num-images")) {
            opts.num_images = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--hires-size")) {
            const sz = parseSizeWxH(nextVal(args, &i, arg)) catch |err|
                return fail("generate: invalid --hires-size: {s}\n", .{@errorName(err)});
            opts.hires_width = sz.width;
            opts.hires_height = sz.height;
        } else if (std.mem.eql(u8, arg, "--hires-steps")) {
            opts.hires_steps = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--hires-strength")) {
            opts.hires_strength = @floatCast(parseF64(nextVal(args, &i, arg), arg));
        } else if (std.mem.eql(u8, arg, "--steps")) {
            opts.num_steps = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--mu")) {
            opts.mu = parseF64(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--std")) {
            opts.std = parseF64(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--alpha")) {
            opts.alpha = parseF64(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            opts.seed = parseU64(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--snapback")) {
            opts.snapback = true;
        } else if (std.mem.eql(u8, arg, "--no-snapback")) {
            opts.snapback = false;
        } else if (std.mem.eql(u8, arg, "--unpack-fp8")) {
            unpack_fp8 = true;
        } else if (std.mem.eql(u8, arg, "--no-unpack-fp8")) {
            unpack_fp8 = false;
        } else if (std.mem.eql(u8, arg, "--profile")) {
            opts.profile = true;
        } else if (std.mem.eql(u8, arg, "--z0-file")) {
            opts.z0_file = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--dump-dir")) {
            opts.dump_dir = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--tokens-file")) {
            opts.override_tokens_file = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--llm-file")) {
            opts.override_llm_file = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--min-image-side")) {
            pipe_cfg.min_image_side = parseU32(nextVal(args, &i, arg), arg);
        } else {
            return fail("generate: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }

    // Pre-validate all flags and sizes before loading the 17 GB checkpoint.
    if (pipe_cfg.min_image_side == 0) {
        return fail("generate: --min-image-side must be > 0\n", .{});
    }
    if (opts.num_steps == 0) {
        return fail("generate: --steps must be > 0\n", .{});
    }
    if (opts.num_images < 1 or opts.num_images > 4) {
        return fail("generate: --num-images must be in 1..4\n", .{});
    }
    if (!std.math.isFinite(opts.mu) or !std.math.isFinite(opts.std) or !std.math.isFinite(opts.alpha) or opts.std <= 0.0) {
        return fail("generate: --mu/--std/--alpha must be finite and --std must be > 0\n", .{});
    }
    if (!std.math.isFinite(opts.teacache) or opts.teacache < 0.0) {
        return fail("generate: --teacache must be finite and >= 0\n", .{});
    }
    if (!std.math.isFinite(opts.strength) or !(opts.strength > 0.0 and opts.strength <= 1.0)) {
        return fail("generate: --strength must be in (0, 1]\n", .{});
    }
    if (opts.strength < 1.0 and init_image_path == null) {
        return fail("generate: --strength < 1.0 requires --init-image\n", .{});
    }
    if (opts.z0_file != null and opts.num_images > 1) {
        return fail("generate: --z0-file cannot be combined with --num-images > 1\n", .{});
    }
    if (opts.hires_width != null or opts.hires_height != null) {
        if (opts.hires_steps == 0) return fail("generate: --hires-steps must be > 0\n", .{});
        if (!std.math.isFinite(opts.hires_strength) or !(opts.hires_strength > 0.0 and opts.hires_strength <= 1.0)) {
            return fail("generate: --hires-strength must be in (0, 1]\n", .{});
        }
    }

    const mdir = model_dir orelse return fail("generate: --model is required\n", .{});
    const pr = prompt orelse if (opts.override_tokens_file != null)
        ""
    else
        return fail("generate: --prompt is required (or pass --tokens-file)\n", .{});

    var refs: std.ArrayList(image.ImageRGB) = .empty;
    defer {
        for (refs.items) |*r| r.deinit(gpa);
        refs.deinit(gpa);
    }
    for (ref_paths.items) |rp| {
        const img = image.loadRgb(gpa, rp) catch |err|
            return fail("generate: failed to load reference image '{s}': {s}\n", .{ rp, @errorName(err) });
        try refs.append(gpa, img);
    }

    const ref_sizes = try gpa.alloc(config.Size, refs.items.len);
    defer gpa.free(ref_sizes);
    for (refs.items, 0..) |ref, ri| ref_sizes[ri] = .{ .width = ref.width, .height = ref.height };
    _ = config.checkSizes(pipe_cfg, ref_sizes, opts.width, opts.height) catch |err|
        return fail("generate: invalid size: {s}\n", .{@errorName(err)});
    if (opts.hires_width != null or opts.hires_height != null) {
        _ = config.checkSizes(pipe_cfg, ref_sizes, opts.hires_width, opts.hires_height) catch |err|
            return fail("generate: invalid --hires-size: {s}\n", .{@errorName(err)});
    }

    var init_img_owned: ?image.ImageRGB = null;
    defer if (init_img_owned) |*im| im.deinit(gpa);
    if (init_image_path) |ip| {
        init_img_owned = image.loadRgb(gpa, ip) catch |err|
            return fail("generate: failed to load --init-image '{s}': {s}\n", .{ ip, @errorName(err) });
        opts.init_image = init_img_owned.?;
    }

    var mask_pixels_owned: ?[]u8 = null;
    defer if (mask_pixels_owned) |mp| gpa.free(mp);
    if (mask_path) |mp| {
        var mask_rgb = image.loadRgb(gpa, mp) catch |err|
            return fail("generate: failed to load --mask '{s}': {s}\n", .{ mp, @errorName(err) });
        defer mask_rgb.deinit(gpa);
        const gray = try rgbToMaskPixels(gpa, mask_rgb);
        mask_pixels_owned = gray;
        opts.mask = .{ .width = mask_rgb.width, .height = mask_rgb.height, .pixels = gray };
    }

    if (opts.dump_dir) |dd| {
        std.Io.Dir.cwd().createDirPath(init.io, dd) catch |err|
            return fail("generate: cannot create --dump-dir '{s}': {s}\n", .{ dd, @errorName(err) });
    }

    const ctx = try gpu.open();
    defer ctx.deinit();

    var pipe = try pipeline.Ideogram4_6Pipeline.loadWithOptions(gpa, ctx, mdir, pipe_cfg, .{ .unpack_fp8 = unpack_fp8 });
    defer pipe.deinit();

    var batch = try pipe.generateBatch(gpa, pr, refs.items, opts);
    defer batch.deinit(gpa);

    if (batch.images.len == 1) {
        try image.savePng(gpa, output_path, batch.images[0]);
        try print(init.io, "saved {s} ({d}x{d})\n", .{ output_path, batch.images[0].width, batch.images[0].height });
    } else {
        const stem_ext = splitStemExt(output_path);
        for (batch.images, 0..) |img, idx| {
            const path = try std.fmt.allocPrint(gpa, "{s}_{d}{s}", .{ stem_ext.stem, idx, stem_ext.ext });
            defer gpa.free(path);
            try image.savePng(gpa, path, img);
            try print(init.io, "saved {s} ({d}x{d})\n", .{ path, img.width, img.height });
        }
    }
}

fn cmdServe(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var model_dir: ?[]const u8 = null;
    var unpack_fp8: ?bool = null;
    var pipe_cfg: config.PipelineConfig = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--model")) {
            model_dir = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--unpack-fp8")) {
            unpack_fp8 = true;
        } else if (std.mem.eql(u8, arg, "--no-unpack-fp8")) {
            unpack_fp8 = false;
        } else if (std.mem.eql(u8, arg, "--min-image-side")) {
            pipe_cfg.min_image_side = parseU32(nextVal(args, &i, arg), arg);
        } else {
            return fail("serve: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }

    if (pipe_cfg.min_image_side == 0) {
        return fail("serve: --min-image-side must be > 0\n", .{});
    }
    const mdir = model_dir orelse return fail("serve: --model is required\n", .{});

    const ctx = try gpu.open();
    defer ctx.deinit();

    var pipe = try pipeline.Ideogram4_6Pipeline.loadWithOptions(gpa, ctx, mdir, pipe_cfg, .{ .unpack_fp8 = unpack_fp8 });
    defer pipe.deinit();

    var out_buf: std.ArrayList(u8) = .empty;
    defer out_buf.deinit(gpa);

    const trimmed_dir = std.mem.trimEnd(u8, mdir, "/");
    const model_base = if (trimmed_dir.len > 0) std.fs.path.basename(trimmed_dir) else mdir;
    const backend: []const u8 = if (gpu.useM4(ctx)) "M4 NAX" else "M3.2";

    try out_buf.appendSlice(gpa, "{\"event\":\"ready\",\"model\":");
    try appendJsonString(gpa, &out_buf, model_base);
    try out_buf.appendSlice(gpa, ",\"backend\":");
    try appendJsonString(gpa, &out_buf, backend);
    try out_buf.appendSlice(gpa, ",\"unpacked_fp8\":");
    try out_buf.appendSlice(gpa, if (pipe.transformer.unpacked_fp8) "true" else "false");
    try out_buf.appendSlice(gpa, "}\n");
    try writeAllFd(1, out_buf.items);

    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(gpa);

    const chunk = try gpa.alloc(u8, 65536);
    defer gpa.free(chunk);

    var discarding_oversize = false;
    while (true) {
        const n_raw = read(0, chunk.ptr, chunk.len);
        if (n_raw < 0) {
            if (std.c.errno(n_raw) == .INTR) continue;
            return error.StdinReadFailed;
        }
        if (n_raw == 0) {
            if (discarding_oversize) {
                try emitServeError(gpa, &out_buf, "", "RequestLineTooLarge", false);
            } else if (line_buf.items.len > 0) {
                const line = std.mem.trimEnd(u8, line_buf.items, "\r");
                if (line.len > 0 and !(try processServeLine(gpa, &pipe, line, &out_buf))) break;
            }
            break;
        }

        var slice = chunk[0..@intCast(n_raw)];
        while (slice.len > 0) {
            const nl_opt = std.mem.indexOfScalar(u8, slice, '\n');
            if (nl_opt) |nl| {
                const seg = slice[0..nl];
                slice = slice[nl + 1 ..];
                if (discarding_oversize) {
                    discarding_oversize = false;
                    line_buf.clearRetainingCapacity();
                    try emitServeError(gpa, &out_buf, "", "RequestLineTooLarge", false);
                    continue;
                }
                if (line_buf.items.len + seg.len > max_serve_line_bytes) {
                    line_buf.clearRetainingCapacity();
                    try emitServeError(gpa, &out_buf, "", "RequestLineTooLarge", false);
                    continue;
                }
                try line_buf.appendSlice(gpa, seg);
                const line = std.mem.trimEnd(u8, line_buf.items, "\r");
                const keep_going = if (line.len > 0)
                    try processServeLine(gpa, &pipe, line, &out_buf)
                else
                    true;
                line_buf.clearRetainingCapacity();
                if (!keep_going) return;
            } else {
                if (!discarding_oversize) {
                    if (line_buf.items.len + slice.len > max_serve_line_bytes) {
                        line_buf.clearRetainingCapacity();
                        discarding_oversize = true;
                    } else {
                        try line_buf.appendSlice(gpa, slice);
                    }
                }
                break;
            }
        }
    }
}

/// Processes one NDJSON line. Returns `false` when the client sends `{"cmd":"quit"}`.
fn processServeLine(
    gpa: std.mem.Allocator,
    pipe: *pipeline.Ideogram4_6Pipeline,
    line: []const u8,
    out_buf: *std.ArrayList(u8),
) !bool {
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, line, .{}) catch |err| {
        try emitServeError(gpa, out_buf, "", @errorName(err), false);
        return true;
    };
    defer parsed.deinit();

    if (parsed.value != .object) {
        try emitServeError(gpa, out_buf, "", "InvalidRequestObject", false);
        return true;
    }
    const obj = parsed.value.object;

    if (obj.get("cmd")) |cmd_val| {
        if (cmd_val == .string and std.mem.eql(u8, cmd_val.string, "quit")) {
            try writeAllFd(1, "{\"event\":\"bye\"}\n");
            return false;
        }
        try emitServeError(gpa, out_buf, "", "UnknownCommand", false);
        return true;
    }

    const req_id: []const u8 = if (obj.get("id")) |id_val|
        if (id_val == .string) id_val.string else ""
    else
        "";

    if (req_id.len == 0) {
        try emitServeError(gpa, out_buf, "", "MissingRequestId", false);
        return true;
    }

    handleServeRequest(gpa, pipe, req_id, obj, out_buf) catch |err| {
        const is_fatal = (err == error.MetalFailure);
        try emitServeError(gpa, out_buf, req_id, @errorName(err), is_fatal);
        if (is_fatal) return false;
    };
    return true;
}

fn handleServeRequest(
    gpa: std.mem.Allocator,
    pipe: *pipeline.Ideogram4_6Pipeline,
    req_id: []const u8,
    obj: std.json.ObjectMap,
    out_buf: *std.ArrayList(u8),
) !void {
    const prompt_val = obj.get("prompt") orelse return error.MissingPrompt;
    if (prompt_val != .string) return error.InvalidPrompt;
    const prompt = prompt_val.string;
    if (prompt.len == 0) return error.EmptyPrompt;

    var opts: pipeline.Options = .{
        .num_steps = 12,
        .seed = 42,
        .num_images = 1,
        .teacache = 0.0,
        .strength = 1.0,
        .snapback = false,
        .hires_steps = 6,
        .hires_strength = 0.45,
    };

    if (try jsonOptU32(obj, "width")) |w| opts.width = w;
    if (try jsonOptU32(obj, "height")) |h| opts.height = h;
    if (try jsonOptU32(obj, "steps")) |s| opts.num_steps = s;
    if (try jsonOptU64(obj, "seed")) |seed| opts.seed = seed;
    if (try jsonOptU32(obj, "num_images")) |n| opts.num_images = n;
    if (try jsonOptF32(obj, "teacache")) |tc| opts.teacache = tc;
    if (try jsonOptF32(obj, "strength")) |st_val| opts.strength = st_val;
    if (try jsonOptBool(obj, "snapback")) |sb| opts.snapback = sb;
    if (try jsonOptU32(obj, "hires_width")) |hw| opts.hires_width = hw;
    if (try jsonOptU32(obj, "hires_height")) |hh| opts.hires_height = hh;
    if (try jsonOptU32(obj, "hires_steps")) |hs| opts.hires_steps = hs;
    if (try jsonOptF32(obj, "hires_strength")) |hst| opts.hires_strength = hst;

    var init_img_owned: ?image.ImageRGB = null;
    defer if (init_img_owned) |*im| im.deinit(gpa);
    if (obj.get("init_image_b64")) |v| {
        if (v != .null) {
            if (v != .string) return error.InvalidInitImage;
            const raw = try decodeBase64Alloc(gpa, v.string);
            defer gpa.free(raw);
            init_img_owned = try image.decodeMemory(gpa, raw);
            opts.init_image = init_img_owned.?;
        }
    }

    var refs: std.ArrayList(image.ImageRGB) = .empty;
    defer {
        for (refs.items) |*r| r.deinit(gpa);
        refs.deinit(gpa);
    }
    if (obj.get("ref_images_b64")) |v| {
        if (v != .null) {
            if (v != .array) return error.InvalidReferenceImages;
            for (v.array.items) |item| {
                if (item != .string) return error.InvalidReferenceImages;
                const raw = try decodeBase64Alloc(gpa, item.string);
                defer gpa.free(raw);
                var img = try image.decodeMemory(gpa, raw);
                errdefer img.deinit(gpa);
                try refs.append(gpa, img);
            }
        }
    }

    var mask_pixels_owned: ?[]u8 = null;
    defer if (mask_pixels_owned) |mp| gpa.free(mp);
    if (obj.get("mask_b64")) |v| {
        if (v != .null) {
            if (v != .string) return error.InvalidMask;
            const raw = try decodeBase64Alloc(gpa, v.string);
            defer gpa.free(raw);
            var mask_rgb = try image.decodeMemory(gpa, raw);
            defer mask_rgb.deinit(gpa);
            const gray = try rgbToMaskPixels(gpa, mask_rgb);
            mask_pixels_owned = gray;
            opts.mask = .{ .width = mask_rgb.width, .height = mask_rgb.height, .pixels = gray };
        }
    }

    var batch = try pipe.generateBatch(gpa, prompt, refs.items, opts);
    defer batch.deinit(gpa);
    if (batch.images.len == 0) return error.EmptyOutput;

    out_buf.clearRetainingCapacity();
    try out_buf.appendSlice(gpa, "{\"id\":");
    try appendJsonString(gpa, out_buf, req_id);
    const hdr = try std.fmt.allocPrint(gpa, ",\"ok\":true,\"width\":{d},\"height\":{d},\"images_b64\":[", .{
        batch.images[0].width,
        batch.images[0].height,
    });
    defer gpa.free(hdr);
    try out_buf.appendSlice(gpa, hdr);

    for (batch.images, 0..) |img, idx| {
        if (idx > 0) try out_buf.append(gpa, ',');
        const png = try image.encodePngMemory(gpa, img);
        defer gpa.free(png);
        const enc_len = std.base64.standard.Encoder.calcSize(png.len);
        try out_buf.append(gpa, '"');
        const start = out_buf.items.len;
        try out_buf.resize(gpa, start + enc_len);
        _ = std.base64.standard.Encoder.encode(out_buf.items[start..][0..enc_len], png);
        try out_buf.append(gpa, '"');
    }

    const t = batch.timings;
    const footer = try std.fmt.allocPrint(
        gpa,
        "],\"timings\":{{\"text_ms\":{d:.3},\"ref_vae_ms\":{d:.3},\"dit_ms\":{d:.3},\"vae_dec_ms\":{d:.3},\"snapback_ms\":{d:.3},\"total_ms\":{d:.3},\"teacache_skipped\":{d}}}}}\n",
        .{
            finiteOrZero(t.text_ms),
            finiteOrZero(t.ref_vae_ms),
            finiteOrZero(t.dit_ms),
            finiteOrZero(t.vae_decode_ms),
            finiteOrZero(t.snapback_ms),
            finiteOrZero(t.total_ms),
            t.teacache_skipped,
        },
    );
    defer gpa.free(footer);
    try out_buf.appendSlice(gpa, footer);
    try writeAllFd(1, out_buf.items);
}

fn emitServeError(
    gpa: std.mem.Allocator,
    out_buf: *std.ArrayList(u8),
    req_id: []const u8,
    err_msg: []const u8,
    fatal: bool,
) !void {
    out_buf.clearRetainingCapacity();
    try out_buf.appendSlice(gpa, "{\"id\":");
    try appendJsonString(gpa, out_buf, req_id);
    try out_buf.appendSlice(gpa, ",\"ok\":false,\"error\":");
    try appendJsonString(gpa, out_buf, err_msg);
    try out_buf.appendSlice(gpa, if (fatal) ",\"fatal\":true}\n" else ",\"fatal\":false}\n");
    try writeAllFd(1, out_buf.items);
}

fn cmdInspect(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var model_dir: ?[]const u8 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--model")) {
            model_dir = nextVal(args, &i, arg);
        } else {
            return fail("inspect: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }
    const mdir = model_dir orelse return fail("inspect: --model is required\n", .{});

    const dit_dir = try std.fs.path.join(gpa, &.{ mdir, "transformer" });
    defer gpa.free(dit_dir);
    const vae_dir = try std.fs.path.join(gpa, &.{ mdir, "vae" });
    defer gpa.free(vae_dir);
    const text_dir = try std.fs.path.join(gpa, &.{ mdir, "text_encoder" });
    defer gpa.free(text_dir);

    const dit_cfg = try loadJsonConfig(config.Ideogram4_6Config, gpa, dit_dir, config.parseTransformerConfig);
    const vae_cfg = try loadJsonConfig(config.AutoEncoderParams, gpa, vae_dir, config.parseAutoEncoderConfig);
    const text_cfg = try loadJsonConfig(config.Qwen3VLTextConfig, gpa, text_dir, config.parseQwen3VLTextConfig);

    const dit_stats = try inspectDirHeaders(
        gpa,
        dit_dir,
        "diffusion_pytorch_model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors",
    );
    const vae_stats = try inspectDirHeaders(
        gpa,
        vae_dir,
        "diffusion_pytorch_model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors",
    );
    const text_stats = try inspectDirHeaders(
        gpa,
        text_dir,
        "model.safetensors.index.json",
        "model.safetensors",
    );

    try print(
        init.io,
        "transformer: layers={d} emb={d} heads={d} inter={d} llm_dim={d} | shards={d} tensors={d} size={d}MB | f32={d} f16={d} bf16={d} fp8={d} other={d} | split_qkv={}\n",
        .{
            dit_cfg.num_layers,
            dit_cfg.emb_dim,
            dit_cfg.num_heads,
            dit_cfg.intermediate_size,
            dit_cfg.llm_features_dim,
            dit_stats.shards,
            dit_stats.count,
            dit_stats.total_bytes >> 20,
            dit_stats.f32_n,
            dit_stats.f16_n,
            dit_stats.bf16_n,
            dit_stats.fp8_n,
            dit_stats.other_n,
            dit_stats.split_qkv,
        },
    );
    try print(
        init.io,
        "vae: ch={d} z={d} mult={d},{d},{d},{d} res_blocks={d} | shards={d} tensors={d} size={d}MB | f32={d} f16={d} bf16={d} fp8={d} other={d} | diffusers_vae={}\n",
        .{
            vae_cfg.ch,
            vae_cfg.z_channels,
            vae_cfg.ch_mult[0],
            vae_cfg.ch_mult[1],
            vae_cfg.ch_mult[2],
            vae_cfg.ch_mult[3],
            vae_cfg.num_res_blocks,
            vae_stats.shards,
            vae_stats.count,
            vae_stats.total_bytes >> 20,
            vae_stats.f32_n,
            vae_stats.f16_n,
            vae_stats.bf16_n,
            vae_stats.fp8_n,
            vae_stats.other_n,
            vae_stats.diffusers_vae,
        },
    );
    try print(
        init.io,
        "text_encoder: layers={d} hidden={d} heads={d}/{d} head_dim={d} inter={d} vocab={d} | shards={d} tensors={d} size={d}MB | f32={d} f16={d} bf16={d} fp8={d} other={d}\n",
        .{
            text_cfg.num_hidden_layers,
            text_cfg.hidden_size,
            text_cfg.num_attention_heads,
            text_cfg.num_key_value_heads,
            text_cfg.head_dim,
            text_cfg.intermediate_size,
            text_cfg.vocab_size,
            text_stats.shards,
            text_stats.count,
            text_stats.total_bytes >> 20,
            text_stats.f32_n,
            text_stats.f16_n,
            text_stats.bf16_n,
            text_stats.fp8_n,
            text_stats.other_n,
        },
    );
}

fn cmdBenchDit(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var layers: u32 = 34;
    var width: u32 = 1024;
    var height: u32 = 1024;
    var steps: u32 = 12;
    var text_tokens: u32 = 64;
    var ref_tokens: u32 = 0;
    var fp8 = false;
    var profile = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--layers")) {
            layers = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--width")) {
            width = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--height")) {
            height = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--steps")) {
            steps = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--text-tokens")) {
            text_tokens = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--ref-tokens")) {
            ref_tokens = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--fp8")) {
            fp8 = true;
        } else if (std.mem.eql(u8, arg, "--profile")) {
            profile = true;
        } else {
            return fail("bench-dit: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }

    if (layers == 0 or steps == 0 or width == 0 or height == 0) {
        return fail("bench-dit: layers, steps, width, height must be > 0\n", .{});
    }
    if (width % 16 != 0 or height % 16 != 0) {
        return fail("bench-dit: width and height must be multiples of 16\n", .{});
    }

    const num_img: u32 = std.math.mul(u32, width / 16, height / 16) catch
        return fail("bench-dit: image grid dimensions overflow u32\n", .{});
    const cond_len: u32 = std.math.add(u32, text_tokens, ref_tokens) catch
        return fail("bench-dit: text_tokens + ref_tokens overflows u32\n", .{});
    const seq_len: u32 = std.math.add(u32, cond_len, num_img) catch
        return fail("bench-dit: sequence length overflows u32\n", .{});

    const ctx = try gpu.open();
    defer ctx.deinit();

    var cfg: config.Ideogram4_6Config = .{};
    cfg.num_layers = layers;
    try cfg.validate();

    var model = try dit.Ideogram4_6Transformer.initSynthetic(gpa, ctx, cfg, fp8);
    defer {
        gpu.finish(ctx) catch {};
        model.deinit();
    }

    var ws = try model.createWorkspace(ctx, seq_len);
    defer ws.deinit();

    const llm_bytes = try std.math.mul(usize, try std.math.mul(usize, seq_len, cfg.llm_features_dim), 4);
    const x_bytes = try std.math.mul(usize, try std.math.mul(usize, seq_len, cfg.in_channels), 4);
    const has_refs = ref_tokens > 0;
    const ref_bytes: usize = if (has_refs)
        try std.math.mul(usize, try std.math.mul(usize, seq_len, cfg.ref_in_channels), 4)
    else
        16;
    const pos_bytes = try std.math.mul(usize, seq_len, 3 * @sizeOf(i32));
    const ind_bytes = try std.math.mul(usize, seq_len, @sizeOf(i32));

    const llm_buf = try ctx.allocBytes(llm_bytes);
    defer llm_buf.deinit();
    const x_buf = try ctx.allocBytes(x_bytes);
    defer x_buf.deinit();
    const ref_buf = try ctx.allocBytes(ref_bytes);
    defer ref_buf.deinit();
    const pos_buf = try ctx.allocBytes(pos_bytes);
    defer pos_buf.deinit();
    const ind_buf = try ctx.allocBytes(ind_bytes);
    defer ind_buf.deinit();
    const out_buf = try ctx.allocBytes(x_bytes);
    defer out_buf.deinit();
    defer gpu.finish(ctx) catch {};

    try llm_buf.zero(ctx);
    try x_buf.zero(ctx);
    try ref_buf.zero(ctx);

    const pos_ids = pos_buf.structs(i32);
    const ind = ind_buf.structs(i32);
    for (0..text_tokens) |idx| {
        const p: i32 = @intCast(idx);
        pos_ids[idx * 3 + 0] = p;
        pos_ids[idx * 3 + 1] = p;
        pos_ids[idx * 3 + 2] = p;
        ind[idx] = config.LLM_TOKEN_INDICATOR;
    }
    for (text_tokens..cond_len) |idx| {
        const p: i32 = @intCast(idx);
        pos_ids[idx * 3 + 0] = @intCast(text_tokens);
        pos_ids[idx * 3 + 1] = p;
        pos_ids[idx * 3 + 2] = p;
        ind[idx] = config.INPUT_IMAGE_LATENT_INDICATOR;
    }
    const gw: u32 = width / 16;
    for (0..num_img) |idx| {
        const h: i32 = @intCast(idx / gw);
        const w: i32 = @intCast(idx % gw);
        const row = cond_len + idx;
        pos_ids[row * 3 + 0] = config.IMAGE_POSITION_OFFSET;
        pos_ids[row * 3 + 1] = config.IMAGE_POSITION_OFFSET + h;
        pos_ids[row * 3 + 2] = config.IMAGE_POSITION_OFFSET + w;
        ind[row] = config.OUTPUT_IMAGE_INDICATOR;
    }

    const fwd_in: dit.ForwardInputs = .{
        .x_buf = x_buf,
        .llm_buf = llm_buf,
        .ref_buf = if (has_refs) ref_buf else null,
        .ind_buf = ind_buf,
        .pos_buf = pos_buf,
        .out_f32_buf = out_buf,
        .seq_len = seq_len,
        .t_val = 0.5,
        .has_refs = has_refs,
        .text_rows = text_tokens,
    };

    // Warmup.
    try model.forward(ctx, &ws, fwd_in);
    try gpu.finish(ctx);

    if (profile) {
        const prof = try model.forwardProfile(ctx, &ws, fwd_in);
        try gpu.finish(ctx);
        try print(
            init.io,
            "bench-dit profile: pack={d:.2}ms cond={d:.2}ms qkv={d:.2}ms attn={d:.2}ms mlp={d:.2}ms final={d:.2}ms total={d:.2}ms\n",
            .{ prof.pack_ms, prof.cond_ms, prof.qkv_ms, prof.attn_ms, prof.mlp_ms, prof.final_ms, prof.total_ms },
        );
    }

    const img_elems: u32 = std.math.mul(u32, num_img, cfg.in_channels) catch
        return fail("bench-dit: image element count overflows u32\n", .{});
    const cond_z_bytes: usize = @as(usize, cond_len) * @as(usize, cfg.in_channels) * 4;
    const step_groups: usize = (@as(usize, img_elems) + 255) / 256;

    const t0 = pipeline.monoMs();
    for (0..steps) |s| {
        var step_in = fwd_in;
        step_in.t_val = 1.0 - @as(f32, @floatFromInt(s)) / @as(f32, @floatFromInt(steps));
        step_in.reuse_cond = s > 0;
        try model.forward(ctx, &ws, step_in);
        const ep: gpu.IdParams = .{ .a_off = cond_z_bytes, .b_off = cond_z_bytes, .m = img_elems, .scale = -0.05, .flags = 0 };
        try gpu.dispatchGroups(ctx, "id_euler_step", &.{ x_buf, out_buf }, &ep, step_groups, 256);
    }
    try gpu.finish(ctx);
    const total_ms = pipeline.monoMs() - t0;
    const ms_per_step = total_ms / @as(f64, @floatFromInt(steps));

    // Approximate active FLOPs/step: active input projections + L*(QKV+O+SwiGLU+Attn) + final_proj.
    const sf: f64 = @floatFromInt(seq_len);
    const ef: f64 = @floatFromInt(cfg.emb_dim);
    const inter: f64 = @floatFromInt(cfg.intermediate_size);
    const lf: f64 = @floatFromInt(layers);
    const in_proj_flops = 2.0 * (@as(f64, @floatFromInt(num_img)) * @as(f64, @floatFromInt(cfg.in_channels)) * ef +
        @as(f64, @floatFromInt(text_tokens)) * @as(f64, @floatFromInt(cfg.llm_features_dim)) * ef +
        @as(f64, @floatFromInt(ref_tokens)) * @as(f64, @floatFromInt(cfg.ref_in_channels)) * ef);
    const layer_lin_flops = 2.0 * sf * (4.0 * ef * ef + 3.0 * ef * inter);
    const layer_attn_flops = 4.0 * sf * sf * ef;
    const out_proj_flops = 2.0 * sf * ef * @as(f64, @floatFromInt(cfg.in_channels));
    const flops_per_step = in_proj_flops + lf * (layer_lin_flops + layer_attn_flops) + out_proj_flops;
    const tflops = (flops_per_step / (ms_per_step / 1000.0)) / 1e12;

    const backend = if (gpu.useM4(ctx)) "M4 NAX" else "M3.2";
    try print(
        init.io,
        "bench-dit: gpu={s} backend={s} weight={s} layers={d} {d}x{d} seq={d} (text={d} ref={d} img={d}) steps={d} | {d:.2} ms/step | {d:.3} s total | est {d:.2} TFLOP/s ({d:.2} TFLOP/step: active_proj + L*(QKV+O+SwiGLU+4*S^2*D) + out_proj)\n",
        .{
            ctx.deviceName(),
            backend,
            if (fp8) "fp8" else "bf16",
            layers,
            width,
            height,
            seq_len,
            text_tokens,
            ref_tokens,
            num_img,
            steps,
            ms_per_step,
            total_ms / 1000.0,
            tflops,
            flops_per_step / 1e12,
        },
    );
}

fn cmdBenchVae(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var width: u32 = 1024;
    var height: u32 = 1024;
    var f32_mode = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--width")) {
            width = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--height")) {
            height = parseU32(nextVal(args, &i, arg), arg);
        } else if (std.mem.eql(u8, arg, "--f32")) {
            f32_mode = true;
        } else {
            return fail("bench-vae: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }
    if (width == 0 or height == 0 or width % 16 != 0 or height % 16 != 0) {
        return fail("bench-vae: width and height must be positive multiples of 16\n", .{});
    }

    const ctx = try gpu.open();
    defer ctx.deinit();

    const cfg: config.AutoEncoderParams = .{};
    var model = try vae.Flux2VAE.initSynthetic(gpa, ctx, cfg, !f32_mode);
    defer {
        gpu.finish(ctx) catch {};
        model.deinit();
    }

    const grid_h = height / 16;
    const grid_w = width / 16;
    const z_bytes = try std.math.mul(usize, try std.math.mul(usize, grid_h, grid_w), 128 * 4);
    const z_buf = try ctx.allocBytes(z_bytes);
    defer z_buf.deinit();
    try z_buf.zero(ctx);

    const rgb_len = try std.math.mul(usize, try std.math.mul(usize, width, height), 3);
    const rgb = try gpa.alloc(u8, rgb_len);
    defer gpa.free(rgb);

    // Warmup + timed decode.
    try model.decode(ctx, z_buf, 0, grid_h, grid_w, rgb);
    try gpu.finish(ctx);

    const t0 = pipeline.monoMs();
    try model.decode(ctx, z_buf, 0, grid_h, grid_w, rgb);
    try gpu.finish(ctx);
    const decode_ms = pipeline.monoMs() - t0;

    const backend = if (gpu.useM4(ctx)) "M4 NAX" else "M3.2";
    try print(init.io, "bench-vae: gpu={s} backend={s} dtype={s} {d}x{d} | decode={d:.2} ms\n", .{
        ctx.deviceName(), backend, if (f32_mode) "f32" else "bf16", width, height, decode_ms,
    });
}

fn cmdTokenize(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var tok_path: ?[]const u8 = null;
    var prompt: ?[]const u8 = null;
    var out_json: ?[]const u8 = null;
    var chat = false;
    var add_gen_prompt = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--tokenizer")) {
            tok_path = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            prompt = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--chat")) {
            chat = true;
        } else if (std.mem.eql(u8, arg, "--add-gen-prompt")) {
            add_gen_prompt = true;
            chat = true;
        } else if (std.mem.eql(u8, arg, "--out-json")) {
            out_json = nextVal(args, &i, arg);
        } else {
            return fail("tokenize: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }

    const tp = tok_path orelse return fail("tokenize: --tokenizer is required\n", .{});
    const pr = prompt orelse return fail("tokenize: --prompt is required\n", .{});

    const tok_bytes = std.Io.Dir.cwd().readFileAlloc(init.io, tp, gpa, .limited(64 << 20)) catch |err|
        return fail("tokenize: cannot read '{s}': {s}\n", .{ tp, @errorName(err) });
    defer gpa.free(tok_bytes);

    var tok = try tokenizer_mod.Tokenizer.init(gpa, tok_bytes);
    defer tok.deinit();

    const ids = if (chat)
        try tok.encodeChatPrompt(gpa, pr, add_gen_prompt)
    else
        try tok.encode(gpa, pr);
    defer gpa.free(ids);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.append(gpa, '[');
    for (ids, 0..) |id, idx| {
        if (idx > 0) try out.append(gpa, ',');
        const seg = try std.fmt.allocPrint(gpa, "{d}", .{id});
        defer gpa.free(seg);
        try out.appendSlice(gpa, seg);
    }
    try out.appendSlice(gpa, "]\n");

    if (out_json) |op| {
        try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = op, .data = out.items });
    } else {
        try print(init.io, "{s}", .{out.items});
    }
}

fn cmdSnapback(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    var out_img_path: ?[]const u8 = null;
    var ref_img_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var shade_match = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (isHelp(arg)) return print(init.io, "{s}", .{usage});
        if (std.mem.eql(u8, arg, "--output-img")) {
            out_img_path = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--ref-img")) {
            ref_img_path = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--out")) {
            out_path = nextVal(args, &i, arg);
        } else if (std.mem.eql(u8, arg, "--no-shade-match")) {
            shade_match = false;
        } else {
            return fail("snapback: unknown flag '{s}'\n{s}", .{ arg, usage });
        }
    }

    const op = out_img_path orelse return fail("snapback: --output-img is required\n", .{});
    const rp = ref_img_path orelse return fail("snapback: --ref-img is required\n", .{});
    const dst = out_path orelse return fail("snapback: --out is required\n", .{});

    var out_img = try image.loadRgb(gpa, op);
    defer out_img.deinit(gpa);
    var ref_img = try image.loadRgb(gpa, rp);
    defer ref_img.deinit(gpa);

    var snapped = try image.diffSnapback(gpa, out_img, ref_img, null, .{ .shade_match = shade_match });
    defer snapped.deinit(gpa);

    try image.savePng(gpa, dst, snapped);
}

const StoreStats = struct {
    shards: usize = 0,
    total_bytes: usize = 0,
    count: usize = 0,
    f32_n: usize = 0,
    f16_n: usize = 0,
    bf16_n: usize = 0,
    fp8_n: usize = 0,
    other_n: usize = 0,
    split_qkv: bool = false,
    diffusers_vae: bool = false,
};

fn inspectShardHeader(gpa: std.mem.Allocator, path: []const u8, stats: *StoreStats) !void {
    const mapping = try weights.metal.Mapping.open(gpa, path);
    defer mapping.deinit();
    var header = try weights.st.Header.parse(gpa, mapping.bytes);
    defer header.deinit();

    stats.shards += 1;
    stats.total_bytes += mapping.bytes.len;
    var it = header.tensors.iterator();
    while (it.next()) |entry| {
        stats.count += 1;
        const name = entry.key_ptr.*;
        if (std.mem.indexOf(u8, name, ".to_q.weight") != null or
            std.mem.indexOf(u8, name, ".to_k.weight") != null or
            std.mem.indexOf(u8, name, ".to_v.weight") != null)
        {
            stats.split_qkv = true;
        }
        if (std.mem.indexOf(u8, name, "up_blocks.") != null or
            std.mem.indexOf(u8, name, "down_blocks.") != null or
            std.mem.indexOf(u8, name, "mid_block.") != null)
        {
            stats.diffusers_vae = true;
        }
        switch (entry.value_ptr.dtype) {
            .f32 => stats.f32_n += 1,
            .f16 => stats.f16_n += 1,
            .bf16 => stats.bf16_n += 1,
            .f8_e4m3 => stats.fp8_n += 1,
            else => stats.other_n += 1,
        }
    }
}

fn inspectDirHeaders(
    gpa: std.mem.Allocator,
    dir: []const u8,
    index_name: []const u8,
    fallback_single_name: []const u8,
) !StoreStats {
    var stats: StoreStats = .{};
    const index_path = try std.fs.path.join(gpa, &.{ dir, index_name });
    defer gpa.free(index_path);

    if (!(try fileExists(gpa, index_path))) {
        const single_path = try std.fs.path.join(gpa, &.{ dir, fallback_single_name });
        defer gpa.free(single_path);
        try inspectShardHeader(gpa, single_path, &stats);
        return stats;
    }

    const index_map = try weights.metal.Mapping.open(gpa, index_path);
    defer index_map.deinit();
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, index_map.bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidWeightIndex;
    const weight_map = parsed.value.object.get("weight_map") orelse return error.InvalidWeightIndex;
    if (weight_map != .object or weight_map.object.count() == 0) return error.InvalidWeightIndex;

    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(gpa);

    var it = weight_map.object.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.* != .string) return error.InvalidWeightIndex;
        const shard_name = entry.value_ptr.string;
        if (!weights.isSafeShardName(shard_name)) return error.UnsafeShardPath;
        const gop = try seen.getOrPut(gpa, shard_name);
        if (!gop.found_existing) {
            const shard_path = try std.fs.path.join(gpa, &.{ dir, shard_name });
            defer gpa.free(shard_path);
            try inspectShardHeader(gpa, shard_path, &stats);
        }
    }
    return stats;
}

fn fileExists(gpa: std.mem.Allocator, path: []const u8) !bool {
    const z = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(z);
    const rc = std.c.access(z, 0);
    if (rc == 0) return true;
    if (std.c.errno(rc) == .NOENT) return false;
    return error.IndexAccessFailed;
}

fn loadJsonConfig(
    comptime T: type,
    gpa: std.mem.Allocator,
    dir: []const u8,
    comptime parse_fn: anytype,
) !T {
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(cfg_path);
    const map = try weights.metal.Mapping.open(gpa, cfg_path);
    defer map.deinit();
    return try parse_fn(gpa, map.bytes);
}

fn rgbToMaskPixels(gpa: std.mem.Allocator, img: image.ImageRGB) ![]u8 {
    const count = try std.math.mul(usize, img.width, img.height);
    const out = try gpa.alloc(u8, count);
    for (0..count) |idx| {
        const r: u32 = img.pixels[idx * 3 + 0];
        const g: u32 = img.pixels[idx * 3 + 1];
        const b: u32 = img.pixels[idx * 3 + 2];
        out[idx] = @intCast((r * 77 + g * 150 + b * 29 + 128) >> 8);
    }
    return out;
}

fn parseSizeWxH(raw: []const u8) !config.Size {
    const sep = std.mem.indexOfAny(u8, raw, "xX") orelse return error.InvalidSizeFormat;
    if (sep == 0 or sep + 1 >= raw.len) return error.InvalidSizeFormat;
    const w = std.fmt.parseInt(u32, raw[0..sep], 10) catch return error.InvalidSizeFormat;
    const h = std.fmt.parseInt(u32, raw[sep + 1 ..], 10) catch return error.InvalidSizeFormat;
    if (w == 0 or h == 0) return error.InvalidSizeFormat;
    return .{ .width = w, .height = h };
}

fn splitStemExt(path: []const u8) struct { stem: []const u8, ext: []const u8 } {
    const slash = std.mem.lastIndexOfScalar(u8, path, '/');
    const base_start = if (slash) |s| s + 1 else 0;
    const base = path[base_start..];
    const dot = std.mem.lastIndexOfScalar(u8, base, '.');
    if (dot) |d| {
        if (d > 0) {
            return .{ .stem = path[0 .. base_start + d], .ext = base[d..] };
        }
    }
    return .{ .stem = path, .ext = "" };
}

fn decodeBase64Alloc(gpa: std.mem.Allocator, b64: []const u8) ![]u8 {
    if (b64.len == 0) return error.InvalidBase64;
    const decoded_len = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return error.InvalidBase64;
    const out = try gpa.alloc(u8, decoded_len);
    errdefer gpa.free(out);
    std.base64.standard.Decoder.decode(out, b64) catch return error.InvalidBase64;
    return out;
}

fn jsonOptU32(obj: std.json.ObjectMap, key: []const u8) !?u32 {
    const v = obj.get(key) orelse return null;
    if (v == .null) return null;
    if (v != .integer) return error.InvalidParameter;
    return std.math.cast(u32, v.integer) orelse error.InvalidParameter;
}

fn jsonOptU64(obj: std.json.ObjectMap, key: []const u8) !?u64 {
    const v = obj.get(key) orelse return null;
    if (v == .null) return null;
    return switch (v) {
        .integer => |n| std.math.cast(u64, n) orelse error.InvalidParameter,
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch error.InvalidParameter,
        else => error.InvalidParameter,
    };
}

fn jsonOptF32(obj: std.json.ObjectMap, key: []const u8) !?f32 {
    const v = obj.get(key) orelse return null;
    if (v == .null) return null;
    const f: f64 = switch (v) {
        .float => |n| n,
        .integer => |n| @floatFromInt(n),
        .number_string => |s| std.fmt.parseFloat(f64, s) catch return error.InvalidParameter,
        else => return error.InvalidParameter,
    };
    if (!std.math.isFinite(f)) return error.InvalidParameter;
    return @floatCast(f);
}

fn jsonOptBool(obj: std.json.ObjectMap, key: []const u8) !?bool {
    const v = obj.get(key) orelse return null;
    if (v == .null) return null;
    if (v != .bool) return error.InvalidParameter;
    return v.bool;
}

fn appendJsonString(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(gpa, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\x08' => try out.appendSlice(gpa, "\\b"),
            '\x0c' => try out.appendSlice(gpa, "\\f"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => {
                if (ch < 0x20) {
                    const hex = "0123456789abcdef";
                    try out.appendSlice(gpa, &.{ '\\', 'u', '0', '0', hex[ch >> 4], hex[ch & 0x0f] });
                } else {
                    try out.append(gpa, ch);
                }
            },
        }
    }
    try out.append(gpa, '"');
}

fn finiteOrZero(v: f64) f64 {
    return if (std.math.isFinite(v)) v else 0.0;
}

fn writeAllFd(fd: c_int, bytes: []const u8) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const rc = write(fd, bytes.ptr + off, bytes.len - off);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.StdoutWriteFailed;
        }
        if (rc == 0) return error.StdoutWriteFailed;
        off += @intCast(rc);
    }
}

fn nextVal(args: []const []const u8, i: *usize, flag: []const u8) []const u8 {
    if (i.* + 1 >= args.len) {
        std.debug.print("missing value for {s}\n", .{flag});
        std.process.exit(2);
    }
    i.* += 1;
    return args[i.*];
}

fn parseU32(s: []const u8, flag: []const u8) u32 {
    return std.fmt.parseInt(u32, s, 10) catch {
        std.debug.print("invalid u32 for {s}: '{s}'\n", .{ flag, s });
        std.process.exit(2);
    };
}

fn parseU64(s: []const u8, flag: []const u8) u64 {
    return std.fmt.parseInt(u64, s, 10) catch {
        std.debug.print("invalid u64 for {s}: '{s}'\n", .{ flag, s });
        std.process.exit(2);
    };
}

fn parseF64(s: []const u8, flag: []const u8) f64 {
    return std.fmt.parseFloat(f64, s) catch {
        std.debug.print("invalid float for {s}: '{s}'\n", .{ flag, s });
        std.process.exit(2);
    };
}

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h");
}

fn print(io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    var buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(io, &buf);
    try out.interface.print(fmt, args);
    try out.interface.flush();
}

fn fail(comptime fmt: []const u8, args: anytype) void {
    std.debug.print(fmt, args);
    std.process.exit(2);
}
