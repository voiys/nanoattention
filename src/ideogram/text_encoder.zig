//! Qwen3-VL text encoder backbone for Ideogram 4.6 conditioning.
//! Outputs interleaved multi-layer hidden-state taps `[seq_len, hidden_size * activation_layers.len]` in F32.
const std = @import("std");
const config = @import("config.zig");
const dit = @import("dit.zig");
const gpu = @import("gpu.zig");
const weights = @import("weights.zig");

pub const metal = weights.metal;
pub const st = weights.st;

const candidate_prefixes = [_][]const u8{
    "model.language_model.",
    "language_model.",
    "model.",
};

pub const LayerWeights = struct {
    input_layernorm: weights.TensorRef,
    post_attention_layernorm: weights.TensorRef,
    q_proj: weights.LinearWeight,
    k_proj: weights.LinearWeight,
    v_proj: weights.LinearWeight,
    o_proj: weights.LinearWeight,
    q_norm: weights.TensorRef,
    k_norm: weights.TensorRef,
    gate_proj: weights.LinearWeight,
    up_proj: weights.LinearWeight,
    down_proj: weights.LinearWeight,
};

pub const Qwen3VLTextEncoder = struct {
    allocator: std.mem.Allocator,
    ctx: metal.Context,
    cfg: config.Qwen3VLTextConfig,
    act_bf16: bool,
    embed_bf16: bool,
    embed_tokens: weights.TensorRef,
    layers: []LayerWeights,
    inv_freq_buf: metal.Buffer,
    dummy: metal.Buffer,

    pub fn load(
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        cfg: config.Qwen3VLTextConfig,
        store: *const weights.Store,
    ) !Qwen3VLTextEncoder {
        try cfg.validate();
        if (cfg.head_dim > 256 or (cfg.head_dim & 1) != 0) return error.UnsupportedHeadDim;
        if (cfg.activation_layers.len == 0) return error.InvalidConfig;

        var key_buf: [256]u8 = undefined;
        const prefix = detectPrefix(store, &key_buf) orelse {
            std.debug.print("Missing Qwen3-VL embed_tokens.weight under model.language_model./language_model./model.\n", .{});
            return error.MissingWeight;
        };

        const dummy = try ctx.allocBytes(16);
        errdefer dummy.deinit();
        try dummy.zero(ctx);
        if (!gpu.isMetal4(ctx)) {
            try ctx.resident(dummy);
            try store.resident(ctx);
        }
        const inv_freq_buf = try dit.buildInvFreqBuf(gpa, ctx, cfg.head_dim, cfg.rope_theta);
        errdefer inv_freq_buf.deinit();

        const embed_key = std.fmt.bufPrint(&key_buf, "{s}embed_tokens.weight", .{prefix}) catch return error.KeyTooLong;
        const embed_tokens = try store.require(embed_key);
        if (embed_tokens.shape.len != 2 or embed_tokens.shape[0] != cfg.vocab_size or embed_tokens.shape[1] != cfg.hidden_size) {
            return error.WeightShapeMismatch;
        }
        const embed_bf16 = try dit.checkDtype(embed_tokens.dtype);

        const h = cfg.hidden_size;
        const q_dim = std.math.mul(u32, cfg.num_attention_heads, cfg.head_dim) catch return error.ShapeOverflow;
        const kv_dim = std.math.mul(u32, cfg.num_key_value_heads, cfg.head_dim) catch return error.ShapeOverflow;
        const inter = cfg.intermediate_size;

        const layers = try gpa.alloc(LayerWeights, cfg.num_hidden_layers);
        errdefer gpa.free(layers);

        for (0..cfg.num_hidden_layers) |i| {
            const iln_key = fmtKey(&key_buf, prefix, i, "input_layernorm.weight") catch return error.KeyTooLong;
            const input_layernorm = try requireNorm(store, iln_key, h);
            const pln_key = fmtKey(&key_buf, prefix, i, "post_attention_layernorm.weight") catch return error.KeyTooLong;
            const post_attention_layernorm = try requireNorm(store, pln_key, h);

            const q_key = fmtKey(&key_buf, prefix, i, "self_attn.q_proj") catch return error.KeyTooLong;
            const q_proj = try requireLinear(store, q_key, q_dim, h);
            const k_key = fmtKey(&key_buf, prefix, i, "self_attn.k_proj") catch return error.KeyTooLong;
            const k_proj = try requireLinear(store, k_key, kv_dim, h);
            const v_key = fmtKey(&key_buf, prefix, i, "self_attn.v_proj") catch return error.KeyTooLong;
            const v_proj = try requireLinear(store, v_key, kv_dim, h);
            const o_key = fmtKey(&key_buf, prefix, i, "self_attn.o_proj") catch return error.KeyTooLong;
            const o_proj = try requireLinear(store, o_key, h, q_dim);

            const qn_key = fmtKey(&key_buf, prefix, i, "self_attn.q_norm.weight") catch return error.KeyTooLong;
            const q_norm = try requireNorm(store, qn_key, cfg.head_dim);
            const kn_key = fmtKey(&key_buf, prefix, i, "self_attn.k_norm.weight") catch return error.KeyTooLong;
            const k_norm = try requireNorm(store, kn_key, cfg.head_dim);
            if (try dit.checkDtype(q_norm.dtype) != try dit.checkDtype(k_norm.dtype)) {
                return error.WeightDTypeMismatch;
            }

            const g_key = fmtKey(&key_buf, prefix, i, "mlp.gate_proj") catch return error.KeyTooLong;
            const gate_proj = try requireLinear(store, g_key, inter, h);
            const u_key = fmtKey(&key_buf, prefix, i, "mlp.up_proj") catch return error.KeyTooLong;
            const up_proj = try requireLinear(store, u_key, inter, h);
            const d_key = fmtKey(&key_buf, prefix, i, "mlp.down_proj") catch return error.KeyTooLong;
            const down_proj = try requireLinear(store, d_key, h, inter);

            layers[i] = .{
                .input_layernorm = input_layernorm,
                .post_attention_layernorm = post_attention_layernorm,
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .o_proj = o_proj,
                .q_norm = q_norm,
                .k_norm = k_norm,
                .gate_proj = gate_proj,
                .up_proj = up_proj,
                .down_proj = down_proj,
            };
        }

        const q0_dtype = layers[0].q_proj.w.dtype;
        const act_bf16 = embed_bf16 or q0_dtype == .bf16 or q0_dtype == .f8_e4m3;

        return .{
            .allocator = gpa,
            .ctx = ctx,
            .cfg = cfg,
            .act_bf16 = act_bf16,
            .embed_bf16 = embed_bf16,
            .embed_tokens = embed_tokens,
            .layers = layers,
            .inv_freq_buf = inv_freq_buf,
            .dummy = dummy,
        };
    }

    pub fn deinit(self: *Qwen3VLTextEncoder) void {
        gpu.finish(self.ctx) catch {};
        self.allocator.free(self.layers);
        self.inv_freq_buf.deinit();
        self.dummy.deinit();
        self.* = undefined;
    }

    /// Runs causal Qwen3-VL forward pass and captures interleaved activation taps as F32
    /// `[seq_len, hidden_size * activation_layers.len]` at `out_f32_buf + out_off_bytes`.
    pub fn encode(
        self: *const Qwen3VLTextEncoder,
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        token_ids: []const u32,
        attention_mask: ?[]const i32,
        pos_ids_1d: ?[]const i32,
        out_f32_buf: metal.Buffer,
        out_off_bytes: usize,
    ) !void {
        if (token_ids.len == 0) return error.EmptyTokens;
        const seq_len = std.math.cast(u32, token_ids.len) orelse return error.SequenceTooLong;
        if (attention_mask) |mask| {
            if (mask.len != token_ids.len) return error.MaskLengthMismatch;
        }
        if (pos_ids_1d) |pids| {
            if (pids.len != token_ids.len) return error.PosIdsLengthMismatch;
        }

        const h = self.cfg.hidden_size;
        const heads = self.cfg.num_attention_heads;
        const kv_heads = self.cfg.num_key_value_heads;
        const head_dim = self.cfg.head_dim;
        const q_dim = heads * head_dim;
        const kv_dim = kv_heads * head_dim;
        const qkv_stride = q_dim + 2 * kv_dim;
        const inter = self.cfg.intermediate_size;
        const num_taps = std.math.cast(u32, self.cfg.activation_layers.len) orelse return error.InvalidConfig;
        const act_bf16 = self.act_bf16;
        const eb = dit.elemBytes(act_bf16);
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

        const out_elems = try dit.checkedMulBytes(&.{ token_ids.len, h, num_taps });
        const out_bytes = try dit.checkedMulBytes(&.{ out_elems, 4 });
        try dit.checkedEndOffset(out_off_bytes, out_bytes, out_f32_buf.len);

        const h_elems = try dit.checkedMulBytes(&.{ token_ids.len, h });

        const tok_buf = try allocRes(ctx, try dit.checkedMulBytes(&.{ token_ids.len, 4 }));
        defer tok_buf.deinit();
        try tok_buf.upload(ctx, 0, std.mem.sliceAsBytes(token_ids));

        const mask_buf: ?metal.Buffer = if (attention_mask) |mask| blk: {
            const mb = try allocRes(ctx, try dit.checkedMulBytes(&.{ mask.len, 4 }));
            errdefer mb.deinit();
            try mb.upload(ctx, 0, std.mem.sliceAsBytes(mask));
            break :blk mb;
        } else null;
        defer if (mask_buf) |mb| mb.deinit();

        // `id_qk_norm_mrope` reads 1D positions at stride 3 (`pos_ids[r * 3]`).
        const pos_buf: ?metal.Buffer = if (pos_ids_1d) |pids| blk: {
            const expanded = try gpa.alloc(i32, try dit.checkedMulBytes(&.{ pids.len, 3 }));
            defer gpa.free(expanded);
            for (pids, 0..) |pv, r| {
                expanded[r * 3 + 0] = pv;
                expanded[r * 3 + 1] = 0;
                expanded[r * 3 + 2] = 0;
            }
            const pb = try allocRes(ctx, std.mem.sliceAsBytes(expanded).len);
            errdefer pb.deinit();
            try pb.upload(ctx, 0, std.mem.sliceAsBytes(expanded));
            break :blk pb;
        } else null;
        defer if (pos_buf) |pb| pb.deinit();

        const h_buf = try allocRes(ctx, try dit.checkedMulBytes(&.{ token_ids.len, h, eb }));
        defer h_buf.deinit();
        const x_norm = try allocRes(ctx, try dit.checkedMulBytes(&.{ token_ids.len, h, eb }));
        defer x_norm.deinit();
        const qkv_buf = try allocRes(ctx, try dit.checkedMulBytes(&.{ token_ids.len, qkv_stride, eb }));
        defer qkv_buf.deinit();
        const attn_out = try allocRes(ctx, try dit.checkedMulBytes(&.{ token_ids.len, q_dim, eb }));
        defer attn_out.deinit();
        const mlp_g = try allocRes(ctx, try dit.checkedMulBytes(&.{ token_ids.len, inter, eb }));
        defer mlp_g.deinit();

        // Ensure all temporary GPU scratch buffers outlive the encoded work even on early error.
        defer gpu.finish(ctx) catch {};

        const embed_p: gpu.IdParams = .{
            .a_off = 0,
            .b_off = @intCast(self.embed_tokens.offset),
            .c_off = 0,
            .m = seq_len,
            .n = h,
            .extra0 = self.cfg.vocab_size,
            .flags = (if (self.embed_bf16) @as(u32, 1) else 0) | (if (act_bf16) @as(u32, 2) else 0),
        };
        try gpu.dispatch(ctx, "id_embed_lookup", &.{ tok_buf, self.embed_tokens.buffer, h_buf }, &embed_p, try dit.grid1d(h_elems, 256), 256);

        const k_off: usize = @as(usize, q_dim) * eb;
        const v_off: usize = @as(usize, q_dim + kv_dim) * eb;
        const use_mask = mask_buf != null;
        const use_pos_1d = pos_buf != null;
        const mrope_pos_buf = pos_buf orelse self.dummy;
        const qk_groups = std.math.mul(usize, @as(usize, seq_len), @as(usize, heads + kv_heads)) catch return error.InvalidDispatch;

        for (self.layers, 0..) |layer, layer_idx| {
            const iln_bf16 = try dit.checkDtype(layer.input_layernorm.dtype);
            const rms1_p: gpu.IdParams = .{
                .a_off = 0,
                .b_off = @intCast(layer.input_layernorm.offset),
                .c_off = 0,
                .m = seq_len,
                .n = h,
                .eps = self.cfg.rms_norm_eps,
                .flags = (if (act_bf16) @as(u32, 1 | 4) else 0) | (if (iln_bf16) @as(u32, 2) else 0),
            };
            try gpu.dispatchGroups(ctx, "id_rmsnorm", &.{ h_buf, layer.input_layernorm.buffer, x_norm }, &rms1_p, seq_len, 256);

            // Pack Q, K, V directly into fused `[seq, q_dim + 2*kv_dim]` rows.
            try dit.dispatchLinear(ctx, .{
                .x_buf = x_norm,
                .x_bf16 = act_bf16,
                .w = layer.q_proj,
                .m = seq_len,
                .n = q_dim,
                .k = h,
                .dst_buf = qkv_buf,
                .dst_off = 0,
                .dst_bf16 = act_bf16,
                .dst_stride = qkv_stride,
                .dummy_buf = self.dummy,
            });
            try dit.dispatchLinear(ctx, .{
                .x_buf = x_norm,
                .x_bf16 = act_bf16,
                .w = layer.k_proj,
                .m = seq_len,
                .n = kv_dim,
                .k = h,
                .dst_buf = qkv_buf,
                .dst_off = k_off,
                .dst_bf16 = act_bf16,
                .dst_stride = qkv_stride,
                .no_barrier = true,
                .dummy_buf = self.dummy,
            });
            try dit.dispatchLinear(ctx, .{
                .x_buf = x_norm,
                .x_bf16 = act_bf16,
                .w = layer.v_proj,
                .m = seq_len,
                .n = kv_dim,
                .k = h,
                .dst_buf = qkv_buf,
                .dst_off = v_off,
                .dst_bf16 = act_bf16,
                .dst_stride = qkv_stride,
                .no_barrier = true,
                .dummy_buf = self.dummy,
            });

            const qk_norm_bf16 = try dit.checkDtype(layer.q_norm.dtype);
            const rope_p: gpu.IdParams = .{
                .a_off = 0,
                .b_off = @intCast(layer.q_norm.offset),
                .c_off = @intCast(layer.k_norm.offset),
                .d_off = 0,
                .m = seq_len,
                .heads = heads,
                .kv_heads = kv_heads,
                .dim = head_dim,
                .extra0 = qkv_stride,
                .extra1 = 3, // 1D RoPE on both Q+K inside fused qkv
                .eps = self.cfg.rms_norm_eps,
                .theta = self.cfg.rope_theta,
                .flags = (if (act_bf16) @as(u32, 1) else 0) |
                    (if (qk_norm_bf16) @as(u32, 2) else 0) |
                    (if (use_pos_1d) @as(u32, 4) else 0) |
                    8,
            };
            try gpu.dispatchGroups(ctx, "id_qk_norm_mrope", &.{ qkv_buf, layer.q_norm.buffer, layer.k_norm.buffer, mrope_pos_buf, self.inv_freq_buf }, &rope_p, qk_groups, 128);

            try dit.dispatchAttention(ctx, .{
                .q_buf = qkv_buf,
                .q_off = 0,
                .k_buf = qkv_buf,
                .k_off = k_off,
                .v_buf = qkv_buf,
                .v_off = v_off,
                .mask_buf = mask_buf,
                .mask_off = 0,
                .out_buf = attn_out,
                .out_off = 0,
                .m = seq_len,
                .n = seq_len,
                .heads = heads,
                .kv_heads = kv_heads,
                .dim = head_dim,
                .scale = attn_scale,
                .q_row_stride = qkv_stride,
                .k_row_stride = qkv_stride,
                .v_row_stride = qkv_stride,
                .out_row_stride = q_dim,
                .causal = true,
                .use_segment_ids = false,
                .use_mask = use_mask,
                .qkv_bf16 = act_bf16,
                .out_bf16 = act_bf16,
                .dummy_buf = self.dummy,
            });

            // Residual fused directly into o_proj.
            try dit.dispatchLinear(ctx, .{
                .x_buf = attn_out,
                .x_bf16 = act_bf16,
                .w = layer.o_proj,
                .m = seq_len,
                .n = h,
                .k = q_dim,
                .dst_buf = h_buf,
                .dst_bf16 = act_bf16,
                .add_dst = true,
                .dummy_buf = self.dummy,
            });

            const pln_bf16 = try dit.checkDtype(layer.post_attention_layernorm.dtype);
            const rms2_p: gpu.IdParams = .{
                .a_off = 0,
                .b_off = @intCast(layer.post_attention_layernorm.offset),
                .c_off = 0,
                .m = seq_len,
                .n = h,
                .eps = self.cfg.rms_norm_eps,
                .flags = (if (act_bf16) @as(u32, 1 | 4) else 0) | (if (pln_bf16) @as(u32, 2) else 0),
            };
            try gpu.dispatchGroups(ctx, "id_rmsnorm", &.{ h_buf, layer.post_attention_layernorm.buffer, x_norm }, &rms2_p, seq_len, 256);

            try dit.dispatchLinear(ctx, .{
                .x_buf = x_norm,
                .x_bf16 = act_bf16,
                .w = layer.gate_proj,
                .m = seq_len,
                .n = inter,
                .k = h,
                .dst_buf = mlp_g,
                .dst_bf16 = act_bf16,
                .dummy_buf = self.dummy,
            });
            try dit.dispatchLinear(ctx, .{
                .x_buf = x_norm,
                .x_bf16 = act_bf16,
                .w = layer.up_proj,
                .m = seq_len,
                .n = inter,
                .k = h,
                .dst_buf = mlp_g,
                .dst_bf16 = act_bf16,
                .swiglu_dst = true,
                .dummy_buf = self.dummy,
            });

            // Residual fused directly into down_proj.
            try dit.dispatchLinear(ctx, .{
                .x_buf = mlp_g,
                .x_bf16 = act_bf16,
                .w = layer.down_proj,
                .m = seq_len,
                .n = h,
                .k = inter,
                .dst_buf = h_buf,
                .dst_bf16 = act_bf16,
                .add_dst = true,
                .dummy_buf = self.dummy,
            });

            if (findTapIndex(self.cfg.activation_layers, @intCast(layer_idx))) |tap_idx| {
                const tap_p: gpu.IdParams = .{
                    .a_off = 0,
                    .b_off = @intCast(out_off_bytes),
                    .m = seq_len,
                    .n = h,
                    .extra0 = num_taps,
                    .extra1 = tap_idx,
                    .flags = if (act_bf16) 1 else 0, // dst is always F32
                };
                try gpu.dispatch(ctx, "id_capture_tap_interleaved", &.{ h_buf, out_f32_buf }, &tap_p, try dit.grid1d(h_elems, 256), 256);
            }
        }

        if (mask_buf) |mb| {
            const mask_p: gpu.IdParams = .{
                .a_off = @intCast(out_off_bytes),
                .b_off = 0,
                .m = seq_len,
                .n = h * num_taps,
                .extra0 = 1, // keep rows where attention_mask == 1
                .flags = 0, // out_f32_buf is F32
            };
            try gpu.dispatchGroups(ctx, "id_mask_rows", &.{ out_f32_buf, mb }, &mask_p, seq_len, 256);
        }

        try gpu.finish(ctx);
    }
};

fn detectPrefix(store: *const weights.Store, buf: []u8) ?[]const u8 {
    for (candidate_prefixes) |p| {
        const k = std.fmt.bufPrint(buf, "{s}embed_tokens.weight", .{p}) catch continue;
        if (store.get(k) != null) return p;
    }
    return null;
}

fn fmtKey(buf: []u8, prefix: []const u8, layer_idx: usize, tail: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ prefix, layer_idx, tail });
}

fn findTapIndex(taps: []const u32, layer_idx: u32) ?u32 {
    for (taps, 0..) |t, i| {
        if (t == layer_idx) return @intCast(i);
    }
    return null;
}

fn allocRes(ctx: metal.Context, bytes: usize) !metal.Buffer {
    const buf = try ctx.allocBytes(bytes);
    errdefer buf.deinit();
    if (!gpu.isMetal4(ctx)) try ctx.resident(buf);
    return buf;
}

fn requireNorm(store: *const weights.Store, key: []const u8, dim: u32) !weights.TensorRef {
    const t = try store.require(key);
    if (t.shape.len != 1 or t.shape[0] != dim) return error.WeightShapeMismatch;
    _ = try dit.checkDtype(t.dtype);
    return t;
}

fn requireLinear(store: *const weights.Store, key_prefix: []const u8, out_f: u32, in_f: u32) !weights.LinearWeight {
    const lw = (try weights.resolveLinear(store, key_prefix)) orelse {
        std.debug.print("Missing checkpoint linear: {s}.weight\n", .{key_prefix});
        return error.MissingWeight;
    };
    if (lw.w.shape.len != 2 or lw.w.shape[0] != out_f or lw.w.shape[1] != in_f) {
        return error.WeightShapeMismatch;
    }
    if (lw.w.dtype == .f16) return error.UnsupportedDtype;
    if (lw.w.dtype == .f8_e4m3) {
        const s = lw.scale orelse return error.MissingWeightScale;
        if (s.dtype != .f32) return error.WeightDTypeMismatch;
    } else {
        _ = try dit.checkDtype(lw.w.dtype);
    }
    if (lw.bias) |b| _ = try dit.checkDtype(b.dtype);
    return lw;
}
