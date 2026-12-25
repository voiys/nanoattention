//! Binds a Program to a checkpoint and Metal buffers, and executes forwards of
//! T consecutive tokens as one command buffer. Model-agnostic: everything comes
//! from the program's weight table, state table and op list.
const std = @import("std");
const ir = @import("ir.zig");
const gpu = @import("gpu.zig");
const knobs_mod = @import("knobs.zig");
const plan = @import("plan.zig");
const weights = @import("weights");
const metal = weights.metal;
const Knobs = knobs_mod.Knobs;
const io = @import("io.zig"); // decode climb 2
// climb 2, exact prefill
const exact2 = @import("exact2.zig");
const inkling_plan = @import("inkling_plan.zig");
const packed_weights = @import("packed.zig");
const cls_router = @import("cls/router.zig");

pub fn bindWeight(store: *const weights.Store, spec: ir.Weight) !weights.Weight {
    if (spec.raw_dtype) |dtype| {
        const raw_dtype: weights.st.DType = switch (dtype) {
            .u8 => .u8,
            .u32 => .u32,
            .f8_e4m3 => .f8_e4m3,
            .f32 => .f32,
            .i64 => .i64,
        };
        return store.getRaw(spec.name, spec.shape, raw_dtype);
    }
    return store.get(spec.name, spec.shape);
}

pub const Trace = struct {
    /// [traces][rows][width] float32, filled by forwardTraced.
    data: []f32,
    width: u32,
};

/// Target hidden-state capture specification for speculative draft models.
pub const Capture = struct {
    trace_indices: []const u32,
    include_final_norm: bool = true,
    stream_count: u32 = 1,
    row0: u32 = 0,
    rows: u32 = 0,
    dest: metal.Buffer,
    width: u32,
    stride: u32,
    dst_row0: u32 = 0,
};

/// Optional multimodal embedding override scattered onto embed_hook (or trace 0)
/// rows during prefill.
pub const EmbedOverride = struct {
    buffer: metal.Buffer,
    /// T x i32: -1 keeps text embedding; >= 0 copies that row from `buffer`.
    row_map: metal.Buffer,
    width: u32,
    /// Optional per-visual-token relative M-RoPE offsets [dt, dh, dw, span_advance].
    mrope_rel: ?[]const [4]u32 = null,
};

pub const D1MaskSpec = struct {
    state_len: u32,
    /// Null => `state` mode: (kv <= q) || (q < s && kv < s).
    /// Non-null (len == tokens.len) => `set` mode: (q < s) || (kv < s) || (g[q] == g[kv]).
    question_ids: ?[]const i32 = null,
};

pub const D1PrefixSnapshot = struct {
    pub const RingTail = struct {
        state_id: usize,
        cap: u32,
        width: u32,
        start_pos: u32,
        rows: u32,
        data: []f32,
    };
    gpa: std.mem.Allocator,
    generation: u64,
    prefix_len: u32,
    state_len: u32,
    norm_width: u32,
    rings: []RingTail,
    state_norm_h: ?metal.Buffer = null,

    pub fn deinit(self: *D1PrefixSnapshot) void {
        for (self.rings) |rt| self.gpa.free(rt.data);
        self.gpa.free(self.rings);
        if (self.state_norm_h) |b| b.deinit();
    }
};

pub const TreeVerifySpec = struct {
    parent: metal.Buffer,
    depth: metal.Buffer,
    anc_mask: metal.Buffer,
    nodes: u32,
};

/// Chunk-aware multimodal prefill helper: binds visual embeddings to `token_id`
/// positions across chunked `Engine.forward` calls.
pub const VisionStream = struct {
    ctx: metal.Context,
    buffer: metal.Buffer,
    width: u32,
    total_tokens: u32,
    token_id: u32,
    cursor: u32 = 0,
    row_map_buf: metal.Buffer,
    mrope_rel: ?[]const [4]u32 = null,
    gpa: ?std.mem.Allocator = null,

    pub fn init(ctx: metal.Context, batch: u32, buffer: metal.Buffer, width: u32, total_tokens: u32, token_id: u32) !VisionStream {
        return .{
            .ctx = ctx,
            .buffer = buffer,
            .width = width,
            .total_tokens = total_tokens,
            .token_id = token_id,
            .row_map_buf = try ctx.alloc(batch),
        };
    }

    pub fn initWithGrids(
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        batch: u32,
        buffer: metal.Buffer,
        width: u32,
        total_tokens: u32,
        token_id: u32,
        grids: []const [2]u32,
    ) !VisionStream {
        var vs = try init(ctx, batch, buffer, width, total_tokens, token_id);
        if (grids.len == 0) return vs;
        var sum_tok: u64 = 0;
        for (grids) |g| sum_tok += @as(u64, g[0]) * g[1];
        if (sum_tok != total_tokens) {
            vs.deinit();
            return error.VisionTokenCountMismatch;
        }
        const rel = try gpa.alloc([4]u32, total_tokens);
        var idx: usize = 0;
        for (grids) |g| {
            const lh = g[0];
            const lw = g[1];
            const adv = @max(lh, lw);
            for (0..lh) |y| {
                for (0..lw) |x| {
                    const is_last = (y + 1 == lh and x + 1 == lw);
                    rel[idx] = .{ 0, @intCast(y), @intCast(x), if (is_last) adv else 0 };
                    idx += 1;
                }
            }
        }
        vs.mrope_rel = rel;
        vs.gpa = gpa;
        return vs;
    }

    pub fn deinit(self: *VisionStream) void {
        if (self.mrope_rel) |rel| if (self.gpa) |gpa| gpa.free(rel);
        self.row_map_buf.deinit();
    }

    pub fn prepareChunk(self: *VisionStream, chunk: []const u32) !?EmbedOverride {
        var has_img = false;
        if (metal.is_cuda) {
            var pos: usize = 0;
            var tmp: [512]i32 = undefined;
            while (pos < chunk.len) {
                const n = @min(tmp.len, chunk.len - pos);
                for (chunk[pos..][0..n], 0..) |t, j| {
                    if (t == self.token_id) {
                        if (self.cursor >= self.total_tokens) return error.VisionTokenCountMismatch;
                        tmp[j] = @intCast(self.cursor);
                        self.cursor += 1;
                        has_img = true;
                    } else {
                        tmp[j] = -1;
                    }
                }
                try self.row_map_buf.upload(self.ctx, pos * @sizeOf(i32), std.mem.sliceAsBytes(tmp[0..n]));
                pos += n;
            }
        } else {
            const map = self.row_map_buf.structs(i32);
            for (chunk, 0..) |t, r| {
                if (t == self.token_id) {
                    if (self.cursor >= self.total_tokens) return error.VisionTokenCountMismatch;
                    map[r] = @intCast(self.cursor);
                    self.cursor += 1;
                    has_img = true;
                } else {
                    map[r] = -1;
                }
            }
        }
        if (!has_img) return null;
        return .{ .buffer = self.buffer, .row_map = self.row_map_buf, .width = self.width, .mrope_rel = self.mrope_rel };
    }

    pub fn finish(self: *const VisionStream) !void {
        if (self.cursor != self.total_tokens) return error.VisionTokenCountMismatch;
    }
};

/// prefill objective (prefill search): which input rows `Engine.prep` holds.
pub const PrepKey = struct { state: u32, col: u32, width: u32, row0: u32, rows: u32 };
pub const NaxXKey = struct { state: ir.StateId, col: u32, width: u32, row0: u32, rows: u32, pad_r: u32, round_in: bool };

pub const Stats = struct {
    dispatches: u64 = 0,
    submissions: u64 = 0,
    gpu_seconds: f64 = 0,
    // decode climb 2: host seconds spent encoding, and from finish() to completion.
    encode_seconds: f64 = 0,
    wait_seconds: f64 = 0,
};

/// What `Engine.tap` collects, in the order the forwards ran: per forward, per
/// attention visit, per row, `heads` floats (the L2 norm of each head's attention
/// output over its `dim` values, before the output gate); and per forward, per
/// router (one a visit), per row, `top_k` expert ids and then their `top_k` route
/// weights. `windows` has each visit's sliding window (0 = global), from the first forward.
pub const Tap = struct {
    gpa: std.mem.Allocator,
    heads: u32 = 0,
    top_k: u32 = 0,
    forwards: u32 = 0,
    norms: std.ArrayList(f32) = .empty,
    routes: std.ArrayList(f32) = .empty,
    windows: std.ArrayList(u32) = .empty,
    /// `nano eval --attention-out`: also record, per forward, attention visit and row,
    /// `context` floats (the weight each key position gets, averaged over the heads; zero
    /// where a key is not visible) in `weights`, and the average share the sink takes in
    /// `sinks`. Recomputed on the host from the engine's own queries, bias, sink and
    /// cached keys; `worst` is the largest difference between the host's weighted sum of
    /// values and the engine's output over everything recorded.
    attention: bool = false,
    context: u32 = 0,
    weights: std.ArrayList(f32) = .empty,
    sinks: std.ArrayList(f32) = .empty,
    scratch: std.ArrayList(f64) = .empty,
    worst: f32 = 0,

    pub fn deinit(self: *Tap) void {
        self.weights.deinit(self.gpa);
        self.sinks.deinit(self.gpa);
        self.scratch.deinit(self.gpa);
        self.norms.deinit(self.gpa);
        self.routes.deinit(self.gpa);
        self.windows.deinit(self.gpa);
    }
};

var next_engine_id = std.atomic.Value(u64).init(1);

pub const Engine = struct {
    engine_id: u64 = 0,
    gpa: std.mem.Allocator,
    program: *const ir.Program,
    ctx: metal.Context,
    store: *const weights.Store,
    knobs: Knobs,
    wide_gpu: bool = false,
    batch: u32,
    context: u32,
    /// All tokens/scratch states share one buffer; offsets in words.
    arena: metal.Buffer,
    offsets: []u32,
    /// Persistent states (sequence/ring), one buffer each.
    caches: []?metal.Buffer,
    cache_caps: []u32,
    compact_logits: bool = false,
    logits_cap: u32 = 0,
    logits_base_words: usize = 0,
    lm_head_op: u32 = std.math.maxInt(u32),
    argmax_op: ?u32 = null,
    growable_seq: bool = false,
    seq_cap: u32 = 0,
    initial_seq_cap: u32 = 0,
    seq_cap_align: u32 = 64,
    tables: metal.Buffer,
    table_offsets: []u32,
    bound: []weights.Weight,
    /// Launch schedule from the fusion knobs; one step per op for the reference.
    steps: []plan.Step,
    independent_launches: ?[]bool = null,
    /// Kept only across adjacent expert operations, with no intervening writes.
    expert_routes: ?struct { off: u32, stride: u32, row0: u32, rows: u32, experts: u32, top_k: u32, compact: bool, tile_mode: u8 = 0 } = null,
    /// Packed BF16 intermediate written by expert_gate_up for immediately following expert_down.
    expert_up_bf16: ?struct { x_off: u32, x_stride: u32, r_off: u32, r_stride: u32, row0: u32, rows: u32, experts: u32, top_k: u32 } = null,
    expert_bf16_out: bool = false,
    expert_bf16_in: bool = false,
    /// Ops at index >= head_start run only on rows with logits: the program's
    /// head_start, or earlier with knobs.head_trim (traced forwards use the program's).
    head_start: u32,
    /// knobs.tail_trim: per step, the rows of a forward something still reads.
    row_needs: ?[]RowNeed = null,
    op_needs: ?[]RowNeed = null,
    cur_T: u32 = 0,
    cur_out_first: u32 = 0,
    cur_traced: bool = false,
    /// Diagnostics (`nano eval --heads-out`): while set, every forward also records what
    /// each attention visit and each router did. Null in normal runs; no arithmetic changes.
    tap: ?*Tap = null,
    /// Optional hidden-state capture for speculative draft execution.
    capture: ?*const Capture = null,
    /// Optional multimodal embedding override scattered right after embed_norm (trace 0).
    embed_override: ?*const EmbedOverride = null,
    // Reusable CLS Stage-1 telemetry temporary GPU buffers (released via releaseClsTempBuffers / deinit).
    cls_stats_buf: ?metal.Buffer = null,
    cls_stats_cap: u32 = 0,
    cls_targets_buf: ?metal.Buffer = null,
    cls_targets_cap: u32 = 0,
    /// Optional single-pass System One attention mask (active only during forwardD1).
    d1_mask: ?D1MaskSpec = null,
    d1_qids_buf: ?metal.Buffer = null,
    d1_qkv_f16: ?metal.Buffer = null,
    d1_qkv_f16_words: usize = 0,
    d1_delta_active: bool = false,
    d1_prefix_gen: u64 = 0,
    /// Optional dynamic Tree-DFlash2 verification state (active only during forwardTree).
    tree_spec: ?TreeVerifySpec = null,
    tree_valid: bool = false,
    tree_pos0: u32 = 0,
    tree_conv_gated: ?[]?metal.Buffer = null,
    tree_conv_u_view: ?[]?ir.View = null,
    tree_path_buf: ?metal.Buffer = null,
    /// knobs.relative_bias16: the distance-bias states one grouped projection writes
    /// and one staged-tile attention reads, and the rows of the one written 16-bit
    /// in this forward until its attention has read them.
    bias16_ok: ?[]bool = null,
    bias16: ?struct { state: u32, row0: u32, rows: u32 } = null,
    /// knobs.relative_inline_bias: defer single-row grouped_project directly into mk_relative_long_keys_inline_fast.
    inline_bias_ok: ?[]bool = null,
    inline_bias: ?struct { state: u32, r_off: u32, r_stride: u32, w_buf: metal.Buffer, w_off: u64, row0: u32, rows: u32 } = null,
    force_barrier: bool = false,
    moe_group_ready: ?struct { out_state: ir.StateId, off: u32, stride: u32, row0: u32, rows: u32, top_k: u32, experts: u32, gu_ntiles: u32, dn_ntiles: u32, b4_regmma_tgs: u32 = 0, bucket4: bool = false, wide: bool = false, b28: bool = false } = null,
    moe_down_deferred: ?struct { out_state: ir.StateId, out_off: u32, out_stride: u32, row0: u32, rows: u32, top_k: u32, width: u32 } = null,
    m1_sh_down_defer: ?struct { linear: @FieldType(ir.Op, "linear"), sh_scalar: ir.View, combine_out: ?ir.View } = null,
    m1_sh_glu_defer: ?struct { g_w: ir.WeightId, u_w: ir.WeightId, out: ir.View } = null,
    m1_sh_route_defer: ?struct { scalar_w: ir.WeightId, scalar_out: ir.View, logits: ir.View } = null,
    m1_sh_already_combined: bool = false,
    m1_skip_shared_gate_add: bool = false,
    m1_skip_gdn_norm_gate: bool = false,
    /// True on Apple M1 (non-Ultra) GPUs (or when `NANO_M1_TUNED=1`); gates M1-specific low-TG prefill/verify kernels
    /// while keeping universal T=1 decode fusions and determinism fixes active on all Apple Silicon GPUs.
    m1_tuned: bool = false,
    qsa_merge_fast: bool = true,
    hc_norm_512: bool = true,
    moe_b24_dspark: bool = true,
    moe_b28_dspark: bool = true,
    moe_b28_sk4: bool = true,
    verify_dspark_v2: bool = true,
    nax_enabled: bool = false,
    nax_m8: bool = true,
    tree_multi_qkv: bool = true,
    fp16_w_buf: ?metal.Buffer = null,
    fp16_w_off: ?[]u64 = null,
    fp16_w_allowed: bool = false,
    fp16_w_tried: bool = false,
    nax_x_buf: ?metal.Buffer = null,
    nax_x_elems: usize = 0,
    nax_max_k: u32 = 0,
    nax_sk_buf: ?metal.Buffer = null,
    nax_sk_words: usize = 0,
    nax_x_key: ?NaxXKey = null,
    moe_defer_reduce: bool = false,
    position: u32 = 0,
    failed: bool = false,
    last: Stats = .{},
    /// Rows [out_first, T) of the last forward have logits.
    out_first: u32 = 0,
    out_end: u32 = 0,
    // prefill objective (prefill search): prepared inputs of the matrix-matrix
    // linears (mk_q4_prep layout, prefill.metal); null unless knobs.prefill_mm.
    prep: ?metal.Buffer = null,
    /// Word offset of the xsum region in `prep`.
    prep_xsum: u32 = 0,
    /// The input rows `prep` holds now; cleared by any write that could change them.
    prep_key: ?PrepKey = null,
    // ---- decode search ----
    /// Split decode attention: per-head scores of one row, `scores_stride` words per head.
    scores: ?metal.Buffer = null,
    scores_stride: u32 = 0,
    /// Striped FP32 GQA-6 verify attention partials (`8 * verify_att_heads * 16 * 132` words).
    verify_att_parts: ?metal.Buffer = null,
    verify_att_heads: u32 = 0,
    /// Two-stage argmax partials: batch x argmax_groups x 3 words.
    partials: ?metal.Buffer = null,
    // ---- prefill-mlx ----
    /// Split-K partial sums of the MLX-arithmetic linears; null unless knobs.mlx_linear.
    splitk: ?metal.Buffer = null,
    /// Split-K partial sums for hardware BF16 MMA verify linears; null unless knobs.bf16_verify_mma.
    splitk_mma: ?metal.Buffer = null,
    // ---- decode climb 2 ----
    /// Knob d2_gate: gate words (0: gen << 20 | token, 1: stale-generation flag,
    /// 2: gate spins), the next generation, and the position whose forward is
    /// committed and waiting at the gate (with its generation).
    d2_gate_buf: ?metal.Buffer = null,
    d2_gen: u32 = 0,
    d2_ahead: ?u32 = null,
    d2_ahead_gen: u32 = 0,
    d2_ahead_dispatches: u64 = 0,
    /// The last gated forward's logits on the host (`d2Keep`), its token and its
    /// position: the forward waiting at the gate writes the same arena words when
    /// it runs, and a caller may read `logits` at any time after `forward` returns.
    d2_logits: ?[]f32 = null,
    d2_kept: bool = false,
    d2_last_token: u32 = 0,
    d2_last_pos: u32 = 0,
    /// Gated forwards recomputed synchronously because the gate gave up first.
    d2_redos: u64 = 0,
    d2_gate_disabled: bool = false,
    d2_ungated_s: f64 = 0,
    d2_slow_streak: u32 = 0,
    d2_gate_spins_max: u32 = 0,
    /// The argmax word of the last gated forward, read once when it was written
    /// (a later forward may reuse the arena word); null after any other forward.
    d2_last: ?u32 = null,
    // ---- climb 2, exact prefill ----
    /// Prepared inputs of the matrix-unit linears (mk_x2_prep layout); null unless knobs.x2_linear.
    x2prep: ?metal.Buffer = null,
    /// The input rows `x2prep` holds now; cleared by any write that could change them.
    x2_key: ?PrepKey = null,
    /// Batched exact attention scratch (knob x2_attention): scores/es and f, rows x
    /// heads x x2att_stride words each, and (m, l) per (row, head, class), for
    /// x2att_rows rows at a time.
    x2att: ?[3]metal.Buffer = null,
    x2att_stride: u32 = 0,
    x2att_rows: u32 = 0,
    expert_tiles: ?[2]metal.Buffer = null,
    /// Unit-element buffer holding `packed_weights.mlx_nvfp4_scale` (2688.0) when
    /// running MLX NVFP4 experts whose `global_scale` absorbs outer_scale_denominator.
    nvfp4_mlx_denom: ?metal.Buffer = null,
    relative_parts: ?metal.Buffer = null,
    /// knobs.relative_stripes: per state, the 16-bit mirror of a K or V cache the
    /// striped attention reads (written with every store), and its stripe records.
    relative_half: ?[]?metal.Buffer = null,
    stripe_parts: ?metal.Buffer = null,
    /// Stripe records of the batched striped attention: batch x heads x max_prefill_stripes.
    prefill_parts: ?metal.Buffer = null,
    /// knobs.lsa: per global key cache state, 4-token / 16-token Q4 pooled blocks and shared scratch.
    lsa_layers: ?[]?LsaLayer = null,
    lsa_scratch: ?metal.Buffer = null,
    lsa_block_lists: ?[]metal.Buffer = null,
    lsa_block_counts: ?[]metal.Buffer = null,
    lsa_slot_valid: ?[]?LsaSlotKey = null,
    lsa_layout: LsaScratchLayout = .{},
    /// Qwen4 PLE metadata buffer + per-op byte offsets into `ple_meta`.
    ple_meta: ?metal.Buffer = null,
    ple_meta_offsets: ?[]u32 = null,
    /// QSA scratch buffers (allocated only when program contains `.qsa_attention`).
    qsa_q: ?metal.Buffer = null,
    qsa_iq: ?metal.Buffer = null,
    qsa_sel: ?metal.Buffer = null,
    qsa_scores: ?metal.Buffer = null,
    qsa_partials: ?metal.Buffer = null,
    qsa_score_rows: u32 = 0,
    moe_group_buf: ?metal.Buffer = null,
    moe_down_tmp: ?metal.Buffer = null,
    moe_down_rows: u32 = 0,
    moe_max_tiles: u32 = 0,
    moe_inter: u32 = 0,
    moe_hidden: u32 = 0,
    moe_prefill64_active: bool = false,
    /// Deferred-commit GDN tape per state ID (`[2]?metal.Buffer`) for zero-copy speculative rewind.
    gdn_tapes: ?[][2]?metal.Buffer = null,
    gdn_tape_curr_idx: u1 = 0,
    gdn_tape_stride: u32 = 0,
    gdn_committed_pos: u32 = 0,
    gdn_tape_valid_end: u32 = 0,
    gdn_tape_active: bool = false,
    gdn_tape_enabled: bool = false,
    gdn_tape_step_active: bool = false,
    gdn_tape_step_fold: u32 = 0,
    aligned_q4_buf: ?metal.Buffer = null,
    aligned_moe_bufs: []metal.Buffer = &.{},
    /// Lazy 3D interleaved M-RoPE state (allocated only when multimodal vision is used).
    mrope_enabled: bool = false,
    mrope_pos_buf: ?metal.Buffer = null,
    mrope_after: ?[]u32 = null,
    mrope_cursor: u32 = 0,
    host_logits: ?[]f32 = null,
    has_recurrent: bool = false,
    has_relative_attention: bool = false,
    rec_snaps: []?metal.Buffer = &.{},
    last_batch_start: u32 = 0,
    last_batch_rows: u32 = 0,
    op_aux: []?metal.Buffer = &.{},
    moe_mid: ?metal.Buffer = null,
    cuda_graph_enabled: bool = false,
    cuda_graph_bucket_end: u32 = 0,
    target_quant: u32 = 0,
    slots: u32 = 1,
    kv_dtype: u32 = 0,
    gdn_dtype: u32 = 0,
    slot_caps: []u32 = &.{},
    state_kv_heads: []u32 = &.{},
    state_head_dim: []u32 = &.{},
    qsa_layers: ?[]?QsaLayer = null,
    pub const QsaLayer = struct {
        raw_k: metal.Buffer,
        pooled_k: metal.Buffer,
        raw_cap: u32,
        pooled_cap: u32,
        dim: u32,
    };
    const max_gdn_tape_rows: u32 = 16;
    const LsaSlotKey = struct {
        row0: u32,
        rows: u32,
        row_step: u32,
    };
    const LsaScratchLayout = struct {
        select_units: u32 = 0,
        list_stride: u32 = 0,
        score_stride: u32 = 0,
        head_score_stride: u32 = 0,
        cand_cap: u32 = 0,
        score_tiles_x: u32 = 0,
        coarse_cap: u32 = 0,
        off_head_scores: u64 = 0,
        off_tg_stats: u64 = 0,
        off_head_lse: u64 = 0,
        off_scores: u64 = 0,
        off_hist: u64 = 0,
        off_cand_count: u64 = 0,
        off_cand_m: u64 = 0,
        off_cand_u: u64 = 0,
        off_fine_cand: u64 = 0,
        off_fine_count: u64 = 0,
        total_bytes: usize = 0,

        fn align256(v: u64) u64 {
            return (v + 255) & ~@as(u64, 255);
        }

        fn init(units: u32, heads: u32, max_visible: u32, budget_blocks: u32, window_blocks: u32, coarse_thresh_blocks: u32) LsaScratchLayout {
            const max_blocks = @max(max_visible / 4, 1);
            const max_mid = if (max_blocks > 1 + window_blocks) max_blocks - 1 - window_blocks else 1;
            const can_ever_coarse = coarse_thresh_blocks > 0 and window_blocks >= 4;
            const coarse_cap: u32 = if (can_ever_coarse) @min(@max(((budget_blocks + 3) / 4) * 4, 64), 1024) else 0;
            const max_score_items: u32 = @max(if (!can_ever_coarse)
                max_mid
            else
                @max(coarse_thresh_blocks, @max((coarse_cap + 1) * 4, max_visible / 16 + 4)), 1);
            const max_tiles_items: u32 = @max(if (!can_ever_coarse)
                max_blocks
            else
                @max(@max(coarse_thresh_blocks + 1 + window_blocks, (coarse_cap + 1) * 4 + 1 + window_blocks), max_blocks / 4 + 1), 1);
            const score_stride: u32 = ((max_score_items + 3) / 4) * 4;
            const head_score_stride: u32 = score_stride;
            const score_tiles_x: u32 = @max((max_tiles_items + 255) / 256, 1);
            const cand_cap: u32 = 4096;
            const fine_stride: u32 = @max(coarse_cap * 4, 1);

            var cur: u64 = 0;
            const off_head_scores = cur;
            cur = align256(cur + @as(u64, units) * head_score_stride * heads * 2);
            const off_tg_stats = cur;
            const decode_tiles_x: u32 = @max(score_tiles_x, 256);
            const tg_stats_bytes = @max(@as(u64, units) * heads * score_tiles_x * 8, @as(u64, heads) * decode_tiles_x * 8);
            cur = align256(cur + tg_stats_bytes);
            const off_head_lse = cur;
            cur = align256(cur + @as(u64, units) * heads * 4);
            const off_scores = cur;
            cur = align256(cur + @as(u64, units) * score_stride * 4);
            const off_hist = cur;
            cur = align256(cur + @as(u64, units) * 512 * 4);
            const off_cand_count = cur;
            cur = align256(cur + @as(u64, units) * 4);
            const off_cand_m = cur;
            cur = align256(cur + @as(u64, units) * cand_cap * 4);
            const off_cand_u = cur;
            cur = align256(cur + @as(u64, units) * cand_cap * 4);
            const off_fine_cand = cur;
            cur = align256(cur + @as(u64, units) * fine_stride * 4);
            const off_fine_count = cur;
            cur = align256(cur + @as(u64, units) * 4);

            return .{
                .select_units = units,
                .list_stride = 1 + budget_blocks + window_blocks,
                .score_stride = score_stride,
                .head_score_stride = head_score_stride,
                .cand_cap = cand_cap,
                .score_tiles_x = score_tiles_x,
                .coarse_cap = coarse_cap,
                .off_head_scores = off_head_scores,
                .off_tg_stats = off_tg_stats,
                .off_head_lse = off_head_lse,
                .off_scores = off_scores,
                .off_hist = off_hist,
                .off_cand_count = off_cand_count,
                .off_cand_m = off_cand_m,
                .off_cand_u = off_cand_u,
                .off_fine_cand = off_fine_cand,
                .off_fine_count = off_fine_count,
                .total_bytes = @intCast(cur),
            };
        }
    };
    pub const LsaLayer = struct {
        dim: u32,
        kv_heads: u32,
        capacity: u32,
        pooled_meta_bytes: u32,
        pooled_row_bytes: u32,
        fine: ?metal.Buffer,
        coarse: ?metal.Buffer,
        reuse_slot: u32 = 0,
        donor_state: ?ir.StateId = null,
    };
    const max_prefill_stripes: u32 = 4;
    const list_segments: u32 = 32; // MK_LIST_SEGS
    /// Rows from which a chunk runs mk_relative_prefill_tiles instead of stripes.
    const min_tile_rows: u32 = 512;
    const mirror_pad: u32 = 16; // MK_MIRROR_PAD
    const max_stripe_parts: u32 = 1024; // MK_LONG_PARTS
    const stripe_threads: usize = 512; // 16 SIMD groups (MK_LONG_SIMDS)
    const max_relative_parts: u32 = 64;
    const min_relative_split: u32 = 64;
    const relative_row_tile: u32 = 16;

    pub fn init(gpa: std.mem.Allocator, program: *const ir.Program, ctx: metal.Context, store: *const weights.Store, knobs: Knobs, context: u32) !Engine {
        return initWithSlots(gpa, program, ctx, store, knobs, context, 1);
    }

    pub fn initWithSlots(gpa: std.mem.Allocator, program: *const ir.Program, ctx: metal.Context, store: *const weights.Store, knobs: Knobs, context: u32, slots: u32) !Engine {
        try knobs.validate();
        if (slots == 0) return error.InvalidSlots;
        if (context == 0 or context > program.meta.max_context) return error.InvalidContextLength;
        if (slots > context) return error.InvalidContextLength;
        const batch = if (slots > 1) @min(@max(knobs.batch, slots), context) else @min(knobs.batch, context);
        const kv_dtype: u32 = if (metal.is_cuda) knobs.kv_dtype else 0;
        const gdn_dtype: u32 = if (metal.is_cuda) knobs.gdn_dtype else 0;
        if (metal.is_cuda) {
            ctx.setKvDtype(kv_dtype);
            ctx.setGdnDtype(gdn_dtype);
        }
        const n = program.states.len;
        const slot_caps = try gpa.alloc(u32, n);
        errdefer gpa.free(slot_caps);
        const state_kv_heads = try gpa.alloc(u32, n);
        errdefer gpa.free(state_kv_heads);
        const state_head_dim = try gpa.alloc(u32, n);
        errdefer gpa.free(state_head_dim);
        @memset(slot_caps, 0);
        @memset(state_kv_heads, 0);
        @memset(state_head_dim, 0);
        for (program.ops) |op| switch (op) {
            .attention => |at| {
                state_kv_heads[at.keys] = at.kv_heads;
                state_head_dim[at.keys] = at.dim;
                state_kv_heads[at.values] = at.kv_heads;
                state_head_dim[at.values] = at.dim;
            },
            else => {},
        };
        const table_offsets = try gpa.alloc(u32, program.tables.len);
        errdefer gpa.free(table_offsets);
        var table_words: usize = 0;
        for (program.tables, 0..) |t, i| {
            table_offsets[i] = @intCast(table_words);
            table_words += t.len;
        }
        const tables = try ctx.alloc(@max(table_words, 1));
        errdefer tables.deinit();
        for (program.tables, 0..) |t, i| try tables.upload(ctx, @as(usize, table_offsets[i]) * @sizeOf(f32), std.mem.sliceAsBytes(t));
        const bound = try gpa.alloc(weights.Weight, program.weights.len);
        errdefer gpa.free(bound);
        for (program.weights, 0..) |w, i| bound[i] = try bindWeight(store, w);
        var aligned_q4_buf: ?metal.Buffer = null;
        errdefer if (aligned_q4_buf) |b| b.deinit();
        if (!metal.is_cuda and knobs.q4_verify_mma and bound.len > 0) {
            const used_by_linear = try gpa.alloc(bool, bound.len);
            defer gpa.free(used_by_linear);
            @memset(used_by_linear, false);
            for (program.ops) |op| switch (op) {
                .linear => |l| used_by_linear[l.w] = true,
                else => {},
            };
            var any_misaligned = false;
            var total_bytes: u64 = 0;
            for (bound, 0..) |w, i| {
                if (!used_by_linear[i] or w.tensor.shape.len != 2) continue;
                const rows_u64: u64 = w.tensor.shape[0];
                const cols_u64: u64 = w.tensor.shape[1];
                if (rows_u64 == 0 or cols_u64 == 0) continue;
                if (w.quant) |q| {
                    if (q.bits != 4 or q.group_size != 64 or q.scale_dtype != 2 or q.bias_dtype != 2 or cols_u64 % 64 != 0) continue;
                    const w_bytes = rows_u64 * (cols_u64 / 2);
                    const sb_bytes = rows_u64 * (cols_u64 / 64) * 2;
                    if (w.tensor.offset + w_bytes > w.buffer.len or q.scale_offset + sb_bytes > q.scales.len or q.bias_offset + sb_bytes > q.biases.len) continue;
                    if (w.tensor.offset % 16 != 0 or q.scale_offset % 16 != 0 or q.bias_offset % 16 != 0) any_misaligned = true;
                    total_bytes = ((total_bytes + 15) & ~@as(u64, 15)) + w_bytes;
                    total_bytes = ((total_bytes + 15) & ~@as(u64, 15)) + sb_bytes;
                    total_bytes = ((total_bytes + 15) & ~@as(u64, 15)) + sb_bytes;
                } else if (w.tensor.dtype == .bf16) {
                    const w_bytes = rows_u64 * cols_u64 * 2;
                    if (w.tensor.offset + w_bytes > w.buffer.len) continue;
                    if (w.tensor.offset % 16 != 0) any_misaligned = true;
                    total_bytes = ((total_bytes + 15) & ~@as(u64, 15)) + w_bytes;
                }
            }
            const max_align_bytes: u64 = 1536 * 1024 * 1024;
            if (any_misaligned and total_bytes > 0 and total_bytes <= max_align_bytes) {
                if (ctx.allocBytes(@intCast((total_bytes + 15) & ~@as(u64, 15))) catch null) |abuf| {
                    aligned_q4_buf = abuf;
                    const Q4CopyOp = struct {
                        src_buf: metal.Buffer,
                        src_off: u64,
                        dst_off: u64,
                        bytes: u64,
                    };
                    var copy_ops: std.ArrayList(Q4CopyOp) = .empty;
                    defer copy_ops.deinit(gpa);
                    var cursor: u64 = 0;
                    for (bound, 0..) |*w, i| {
                        if (!used_by_linear[i] or w.tensor.shape.len != 2) continue;
                        const rows_u64: u64 = w.tensor.shape[0];
                        const cols_u64: u64 = w.tensor.shape[1];
                        if (rows_u64 == 0 or cols_u64 == 0) continue;
                        if (w.quant) |*q| {
                            if (q.bits != 4 or q.group_size != 64 or q.scale_dtype != 2 or q.bias_dtype != 2 or cols_u64 % 64 != 0) continue;
                            const w_bytes = rows_u64 * (cols_u64 / 2);
                            const sb_bytes = rows_u64 * (cols_u64 / 64) * 2;
                            if (w.tensor.offset + w_bytes > w.buffer.len or q.scale_offset + sb_bytes > q.scales.len or q.bias_offset + sb_bytes > q.biases.len) continue;

                            const w_dst_off = (cursor + 15) & ~@as(u64, 15);
                            try copy_ops.append(gpa, .{ .src_buf = w.buffer, .src_off = w.tensor.offset, .dst_off = w_dst_off, .bytes = w_bytes });
                            cursor = w_dst_off + w_bytes;

                            const s_dst_off = (cursor + 15) & ~@as(u64, 15);
                            try copy_ops.append(gpa, .{ .src_buf = q.scales, .src_off = q.scale_offset, .dst_off = s_dst_off, .bytes = sb_bytes });
                            cursor = s_dst_off + sb_bytes;

                            const b_dst_off = (cursor + 15) & ~@as(u64, 15);
                            try copy_ops.append(gpa, .{ .src_buf = q.biases, .src_off = q.bias_offset, .dst_off = b_dst_off, .bytes = sb_bytes });
                            cursor = b_dst_off + sb_bytes;

                            w.buffer = abuf;
                            w.tensor.offset = w_dst_off;
                            q.scales = abuf;
                            q.scale_offset = s_dst_off;
                            q.biases = abuf;
                            q.bias_offset = b_dst_off;
                        } else if (w.tensor.dtype == .bf16) {
                            const w_bytes = rows_u64 * cols_u64 * 2;
                            if (w.tensor.offset + w_bytes > w.buffer.len) continue;
                            const w_dst_off = (cursor + 15) & ~@as(u64, 15);
                            try copy_ops.append(gpa, .{ .src_buf = w.buffer, .src_off = w.tensor.offset, .dst_off = w_dst_off, .bytes = w_bytes });
                            cursor = w_dst_off + w_bytes;

                            w.buffer = abuf;
                            w.tensor.offset = w_dst_off;
                        }
                    }
                    var blit_ok = true;
                    for (copy_ops.items) |cop| {
                        ctx.blitCopy(cop.src_buf, @intCast(cop.src_off), abuf, @intCast(cop.dst_off), @intCast(cop.bytes)) catch {
                            blit_ok = false;
                            break;
                        };
                    }
                    if (blit_ok) {
                        ctx.finish() catch {
                            blit_ok = false;
                        };
                    }
                    if (!blit_ok) {
                        const dst_bytes = abuf.structs(u8);
                        for (copy_ops.items) |cop| {
                            const src_bytes = cop.src_buf.structs(u8);
                            @memcpy(dst_bytes[@intCast(cop.dst_off)..][0..@intCast(cop.bytes)], src_bytes[@intCast(cop.src_off)..][0..@intCast(cop.bytes)]);
                        }
                    }
                }
            }
        }
        var aligned_moe_bufs: []metal.Buffer = &.{};
        errdefer {
            for (aligned_moe_bufs) |b| b.deinit();
            if (aligned_moe_bufs.len > 0) gpa.free(aligned_moe_bufs);
        }
        const skip_moe_align = if (std.c.getenv("NANO_ALIGN_MOE")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
        if (!metal.is_cuda and !skip_moe_align and knobs.q4_verify_mma and bound.len > 0) {
            const used_by_moe = try gpa.alloc(bool, bound.len);
            defer gpa.free(used_by_moe);
            @memset(used_by_moe, false);
            for (program.ops) |op| switch (op) {
                .mlx_expert_gate_up => |e| {
                    used_by_moe[e.gate_w] = true;
                    used_by_moe[e.up_w] = true;
                },
                .mlx_expert_down => |e| {
                    used_by_moe[e.down_w] = true;
                },
                else => {},
            };
            const MoeCopyPlan = struct {
                id: u32,
                chunk_idx: u32,
                w_off: u64,
                s_off: u64,
                b_off: u64,
                w_bytes: u64,
                sb_bytes: u64,
            };
            var moe_plans: std.ArrayList(MoeCopyPlan) = .empty;
            defer moe_plans.deinit(gpa);
            var chunk_sizes: std.ArrayList(u64) = .empty;
            defer chunk_sizes.deinit(gpa);
            const max_chunk: u64 = 2 * 1024 * 1024 * 1024;
            var any_moe_misaligned = false;
            var total_moe_bytes: u64 = 0;
            var cur_chunk_cursor: u64 = 0;
            for (bound, 0..) |w, i| {
                if (!used_by_moe[i] or w.tensor.shape.len != 3) continue;
                const q = w.quant orelse continue;
                if (q.bits != 4 or q.group_size != 64 or q.scale_dtype != 2 or q.bias_dtype != 2) continue;
                const e_cnt: u64 = w.tensor.shape[0];
                const rows_u64: u64 = w.tensor.shape[1];
                const cols_u64: u64 = w.tensor.shape[2];
                if (e_cnt == 0 or rows_u64 == 0 or cols_u64 == 0 or cols_u64 % 64 != 0) continue;
                const w_bytes = e_cnt * rows_u64 * (cols_u64 / 2);
                const sb_bytes = e_cnt * rows_u64 * (cols_u64 / 64) * 2;
                if (w.tensor.offset + w_bytes > w.buffer.len or q.scale_offset + sb_bytes > q.scales.len or q.bias_offset + sb_bytes > q.biases.len) continue;
                if (w.tensor.offset % 16 != 0 or q.scale_offset % 16 != 0 or q.bias_offset % 16 != 0 or
                    q.scales.handle != w.buffer.handle or q.biases.handle != w.buffer.handle) any_moe_misaligned = true;
                const entry_padded = ((w_bytes + 15) & ~@as(u64, 15)) + 2 * ((sb_bytes + 15) & ~@as(u64, 15));
                if (cur_chunk_cursor > 0 and cur_chunk_cursor + entry_padded > max_chunk) {
                    try chunk_sizes.append(gpa, cur_chunk_cursor);
                    cur_chunk_cursor = 0;
                }
                const w_dst = (cur_chunk_cursor + 15) & ~@as(u64, 15);
                const s_dst = ((w_dst + w_bytes) + 15) & ~@as(u64, 15);
                const b_dst = ((s_dst + sb_bytes) + 15) & ~@as(u64, 15);
                cur_chunk_cursor = b_dst + sb_bytes;
                total_moe_bytes += entry_padded;
                try moe_plans.append(gpa, .{
                    .id = @intCast(i),
                    .chunk_idx = @intCast(chunk_sizes.items.len),
                    .w_off = w_dst,
                    .s_off = s_dst,
                    .b_off = b_dst,
                    .w_bytes = w_bytes,
                    .sb_bytes = sb_bytes,
                });
            }
            if (cur_chunk_cursor > 0) try chunk_sizes.append(gpa, cur_chunk_cursor);

            const rec_ws = ctx.recommendedWorkingSetSize();
            if (any_moe_misaligned and total_moe_bytes > 0 and rec_ws > 0 and total_moe_bytes <= rec_ws / 3) {
                var bufs: std.ArrayList(metal.Buffer) = .empty;
                errdefer {
                    for (bufs.items) |b| b.deinit();
                    bufs.deinit(gpa);
                }
                var alloc_ok = true;
                for (chunk_sizes.items) |csz| {
                    if (ctx.allocBytes(@intCast((csz + 15) & ~@as(u64, 15))) catch null) |cb| {
                        try bufs.append(gpa, cb);
                    } else {
                        alloc_ok = false;
                        break;
                    }
                }
                if (alloc_ok) {
                    var blit_ok = true;
                    for (moe_plans.items) |mp| {
                        const w = &bound[mp.id];
                        const q = w.quant.?;
                        const dst = bufs.items[mp.chunk_idx];
                        ctx.blitCopy(w.buffer, @intCast(w.tensor.offset), dst, @intCast(mp.w_off), @intCast(mp.w_bytes)) catch {
                            blit_ok = false;
                            break;
                        };
                        ctx.blitCopy(q.scales, @intCast(q.scale_offset), dst, @intCast(mp.s_off), @intCast(mp.sb_bytes)) catch {
                            blit_ok = false;
                            break;
                        };
                        ctx.blitCopy(q.biases, @intCast(q.bias_offset), dst, @intCast(mp.b_off), @intCast(mp.sb_bytes)) catch {
                            blit_ok = false;
                            break;
                        };
                    }
                    if (blit_ok) {
                        if (ctx.finish()) |_| {
                            for (moe_plans.items) |mp| {
                                const w = &bound[mp.id];
                                const dst = bufs.items[mp.chunk_idx];
                                w.buffer = dst;
                                w.tensor.offset = mp.w_off;
                                w.quant.?.scales = dst;
                                w.quant.?.scale_offset = mp.s_off;
                                w.quant.?.biases = dst;
                                w.quant.?.bias_offset = mp.b_off;
                            }
                            aligned_moe_bufs = try bufs.toOwnedSlice(gpa);
                        } else |_| {
                            blit_ok = false;
                        }
                    }
                    if (!blit_ok) {
                        for (bufs.items) |b| b.deinit();
                        bufs.deinit(gpa);
                    }
                } else {
                    for (bufs.items) |b| b.deinit();
                    bufs.deinit(gpa);
                }
            }
        }
        const info = try gpa.alloc(plan.WeightInfo, bound.len);
        defer gpa.free(info);
        for (bound, info) |w, *f| {
            const same = if (w.quant) |q| q.scales.handle == w.buffer.handle and q.biases.handle == w.buffer.handle else true;
            f.* = .{
                .q4 = w.tensor.shape.len == 2 and q4Fast(w, @intCast(w.tensor.shape[1])),
                .q8 = w.tensor.shape.len == 2 and q8Fast(w, @intCast(w.tensor.shape[1])),
                .buffer = if (same) @intFromPtr(w.buffer.handle) else 0,
                .group = if (w.quant) |q| q.group_size else 0,
                .dense = w.quant == null and w.tensor.dtype.isFloat(),
            };
        }
        // prefill-mlx (knob head_trim): rows without logits stop after the last op that
        // writes a persistent state; the plan respects both boundaries.
        const head_start = if (knobs.head_trim) trimmedHead(program) else program.head_start;
        var planned = program.*;
        planned.head_start = head_start;
        var steps = try plan.build(gpa, &planned, knobs.fusion(), info);
        errdefer gpa.free(steps);
        if (head_start != program.head_start) steps = try splitAcross(gpa, steps, program.head_start);
        var row_needs: ?[]RowNeed = null;
        var op_needs: ?[]RowNeed = null;
        errdefer if (row_needs) |v| gpa.free(v);
        errdefer if (op_needs) |v| gpa.free(v);
        if (knobs.tail_trim != 0) {
            const per_op = try rowNeeds(gpa, program);
            errdefer gpa.free(per_op);
            const per_step = try gpa.alloc(RowNeed, steps.len);
            for (steps, per_step) |st, *need| {
                need.* = .{};
                for (per_op[st.first()..][0..st.len()]) |op_need| need.* = need.merge(op_need);
            }
            row_needs = per_step;
            op_needs = per_op;
        }
        const independent_launches = if (knobs.concurrent_scratch) try plan.independentLaunches(gpa, steps, program, info) else null;
        errdefer if (independent_launches) |v| gpa.free(v);
        const compact_plan = if (metal.is_cuda) null else detectCompactLogits(program, steps, head_start);
        const offsets = try gpa.alloc(u32, n);
        errdefer gpa.free(offsets);
        const caches = try gpa.alloc(?metal.Buffer, n);
        @memset(caches, null);
        errdefer {
            for (caches) |c| if (c) |b| b.deinit();
            gpa.free(caches);
        }
        const cache_caps = try gpa.alloc(u32, n);
        errdefer gpa.free(cache_caps);
        @memset(cache_caps, 0);
        for (program.states, 0..) |s, i| switch (s.kind) {
            .ring => cache_caps[i] = if (ringCanCompact(program, steps, @intCast(i)))
                @min(s.horizon + 16, context)
            else
                s.capacity(batch, context),
            .sequence, .recurrent => cache_caps[i] = s.capacity(batch, context),
            else => {},
        };
        const compact_logits_state: ?ir.StateId = if (compact_plan != null) program.logits.state else null;
        const logits_cap: u32 = if (compact_plan != null) @min(batch, 8) else 0;
        var logits_base_words: usize = 0;
        var total: usize = 0;
        const packed_scratch = knobs.scratch_reuse;
        if (packed_scratch) {
            const res = try packScratchWithLogitsCap(gpa, program, batch, context, offsets, compact_logits_state, logits_cap);
            total = res.total;
            logits_base_words = res.logits_base;
        } else {
            for (program.states, 0..) |s, i| {
                offsets[i] = 0;
                if (s.kind == .tokens or s.kind == .scratch) {
                    if (compact_logits_state != null and i == compact_logits_state.?) continue;
                    offsets[i] = std.math.cast(u32, total) orelse return error.ArenaTooLarge;
                    total += @as(usize, s.capacity(batch, context)) * s.width;
                    total = (total + 63) / 64 * 64;
                }
            }
            if (compact_logits_state) |lid| {
                total = (total + 63) / 64 * 64;
                logits_base_words = total;
                offsets[lid] = std.math.cast(u32, total) orelse return error.ArenaTooLarge;
                total += (@as(usize, logits_cap) * program.states[lid].width + 63) / 64 * 64;
            }
        }
        if (total > std.math.maxInt(u32)) return error.ArenaTooLarge;
        const arena = try ctx.alloc(@max(total, 1));
        errdefer arena.deinit();
        try arena.zero(ctx);
        // prefill objective (prefill search): room for the widest q4 linear input.
        var prep: ?metal.Buffer = null;
        var prep_xsum: u32 = 0;
        if (knobs.prefill_mm) {
            var max_segs: usize = 0;
            for (program.ops) |op| switch (op) {
                .linear => |l| if (q4Fast(bound[l.w], l.x.width)) {
                    max_segs = @max(max_segs, l.x.width / 16);
                },
                else => {},
            };
            if (max_segs > 0) {
                const padded = (max_segs + 31) / 32 * 512;
                prep_xsum = std.math.cast(u32, @as(usize, batch) * padded) orelse return error.ArenaTooLarge;
                prep = try ctx.alloc(@max(@as(usize, batch) * (padded + max_segs), 1));
            }
        }
        errdefer if (prep) |b| b.deinit();
        // decode search: scores scratch for split decode attention (largest visible span x heads).
        var scores: ?metal.Buffer = null;
        var scores_stride: u32 = 0;
        var verify_att_parts: ?metal.Buffer = null;
        var verify_att_heads: u32 = 0;
        if (knobs.decode_attention != 0) {
            var words_needed: usize = 0;
            for (program.ops) |op| switch (op) {
                .attention => |at| {
                    const cap = program.states[at.keys].capacity(batch, context);
                    const span = if (at.window != 0) @min(at.window, cap) else cap;
                    scores_stride = @max(scores_stride, span);
                    words_needed = @max(words_needed, @as(usize, at.heads));
                    if (at.dim == 128 and at.kv_heads != 0 and at.heads == at.kv_heads * 6) {
                        verify_att_heads = @max(verify_att_heads, at.heads);
                    }
                },
                else => {},
            };
            if (scores_stride != 0) scores = try ctx.alloc(words_needed * scores_stride);
        }
        errdefer if (scores) |b| b.deinit();
        if (!metal.is_cuda and verify_att_heads != 0) verify_att_parts = try ctx.alloc(@as(usize, 8) * verify_att_heads * 16 * 132);
        errdefer if (verify_att_parts) |b| b.deinit();
        const partials: ?metal.Buffer = if (knobs.decode_argmax != 0) try ctx.alloc(@as(usize, batch) * argmax_groups * 3) else null;
        errdefer if (partials) |b| b.deinit();
        const splitk: ?metal.Buffer = if (knobs.mlx_linear or knobs.q4_verify_mma)
            try ctx.alloc(if (knobs.q4_verify_mma) @max(mlx_splitk_words, 1024 * 1024) else mlx_splitk_words)
        else
            null;
        errdefer if (splitk) |b| b.deinit();
        const splitk_mma: ?metal.Buffer = if (knobs.bf16_verify_mma or knobs.q4_verify_mma) try ctx.alloc(8 * 8 * 4096) else null;
        errdefer if (splitk_mma) |b| b.deinit();
        // decode climb 2 (knob d2_gate): the packed token word needs vocab <= d2_max_vocab.
        const d2_gate_buf: ?metal.Buffer = if (knobs.d2_gate and !gpu.isMetal4(ctx) and program.meta.vocab <= inkling_plan.d2_max_vocab and d2GateSafe(program, cache_caps, context)) try ctx.alloc(16) else null;
        errdefer if (d2_gate_buf) |b| b.deinit();
        if (d2_gate_buf) |b| try b.zero(ctx);
        const d2_logits: ?[]f32 = if (d2_gate_buf != null) try gpa.alloc(f32, program.logits.width) else null;
        errdefer if (d2_logits) |l| gpa.free(l);

        // climb 2, exact prefill: room for the widest q4 linear input.
        var x2prep: ?metal.Buffer = null;
        if (knobs.x2_linear) {
            var max_n: u32 = 0;
            for (program.ops) |op| switch (op) {
                .linear => |l| if (q4Fast(bound[l.w], l.x.width)) {
                    max_n = @max(max_n, l.x.width);
                },
                else => {},
            };
            if (max_n > 0) x2prep = try ctx.alloc(exact2.prepLayout(batch, max_n).words);
        }
        errdefer if (x2prep) |b| b.deinit();
        var x2att: ?[3]metal.Buffer = null;
        var x2att_stride: u32 = 0;
        var x2att_rows: u32 = 0;
        if (knobs.x2_attention) {
            var heads: u32 = 0;
            for (program.ops) |op| switch (op) {
                .attention => |at| {
                    const cap = program.states[at.keys].capacity(batch, context);
                    x2att_stride = @max(x2att_stride, if (at.window != 0) @min(at.window, cap) else cap);
                    heads = @max(heads, at.heads);
                },
                else => {},
            };
            if (x2att_stride != 0) {
                // At most 32 M words per score array; rows beyond that run in chunks.
                x2att_rows = @intCast(@max(1, @min(@as(usize, batch), (32 << 20) / (@as(usize, heads) * x2att_stride))));
                const nwords = @as(usize, x2att_rows) * heads * x2att_stride;
                const s0 = try ctx.alloc(nwords);
                errdefer s0.deinit();
                const s1 = try ctx.alloc(nwords);
                errdefer s1.deinit();
                x2att = .{ s0, s1, try ctx.alloc(@as(usize, x2att_rows) * heads * 16) };
            }
        }
        errdefer if (x2att) |bs| for (bs) |b| b.deinit();
        var expert_tiles: ?[2]metal.Buffer = null;
        if (knobs.expert_prefill and batch >= 8) {
            const tile_rows = @min(batch, expertTileRows(knobs));
            var lists: usize = 0;
            var values: usize = 0;
            for (program.ops) |op| switch (op) {
                // After the lists: 32 segment counts an expert (knobs.expert_lists_split, MK_LIST_SEGS),
                // or compact tile table (expert_off + tile_count + sorted_routes + tileE + tileR).
                .expert_gate_up => |e| {
                    const pairs = @as(usize, tile_rows) * e.top_k;
                    const compact = @as(usize, e.experts) + 3 + pairs + 4 * inkling_plan.moeMaxTiles(e.experts, @intCast(pairs));
                    lists = @max(lists, @max(@as(usize, e.experts) * (pairs + 1 + list_segments), compact));
                },
                .expert_down => |e| {
                    const pairs = @as(usize, tile_rows) * e.top_k;
                    const compact = @as(usize, e.experts) + 3 + pairs + 4 * inkling_plan.moeMaxTiles(e.experts, @intCast(pairs));
                    lists = @max(lists, @max(@as(usize, e.experts) * (pairs + 1 + list_segments), compact));
                    values = @max(values, @as(usize, e.top_k) * e.out.width * tile_rows);
                },
                else => {},
            };
            if (lists > 0) {
                const index = try ctx.alloc(lists);
                errdefer index.deinit();
                expert_tiles = .{ index, try ctx.alloc(@max(values, 1)) };
            }
        }
        errdefer if (expert_tiles) |bs| for (bs) |b| b.deinit();
        var relative_parts: ?metal.Buffer = null;
        if (knobs.relative_split and context >= min_relative_split) {
            var part_words: usize = 0;
            for (program.ops) |op| switch (op) {
                .relative_attention => |a| {
                    const nrows = if (knobs.relative_split_prefill) @min(batch, relative_row_tile) else 1;
                    part_words = @max(part_words, @as(usize, a.heads) * (a.dim + 2) * max_relative_parts * nrows);
                },
                else => {},
            };
            if (part_words != 0) relative_parts = try ctx.alloc(part_words);
        }
        var relative_half: ?[]?metal.Buffer = null;
        var stripe_parts: ?metal.Buffer = null;
        var prefill_parts: ?metal.Buffer = null;
        errdefer {
            if (prefill_parts) |b| b.deinit();
            if (relative_half) |hs| {
                for (hs) |h| if (h) |b| b.deinit();
                gpa.free(hs);
            }
            if (stripe_parts) |b| b.deinit();
        }
        if (knobs.relative_stripes) {
            const halves = try gpa.alloc(?metal.Buffer, n);
            @memset(halves, null);
            relative_half = halves;
            var part_words: usize = 0;
            var striped_heads: usize = 0;
            for (program.ops) |op| switch (op) {
                .relative_attention => |a| if (a.dim == 128 and a.heads == 3 * a.kv_heads) {
                    striped_heads = @max(striped_heads, a.heads);
                    for ([_]ir.StateId{ a.keys, a.values }) |id| if (halves[id] == null) {
                        const s = program.states[id];
                        const buf = try ctx.alloc((@as(usize, s.capacity(batch, context) + mirror_pad) * s.width + 1) / 2);
                        try buf.zero(ctx);
                        halves[id] = buf;
                    };
                    const visible = if (a.window == 0) context else @min(context, a.window);
                    const base_parts = maxStripeParts(visible, knobs.relative_long_fast);
                    const mma_parts: u32 = if (knobs.relative_long_fast and knobs.relative_tile_prefill) @min(@as(u32, 64), (visible + 15) / 16) else 0;
                    part_words = @max(part_words, @as(usize, a.heads) * 130 * @min(max_stripe_parts, @max(base_parts, mma_parts)));
                },
                else => {},
            };
            if (part_words != 0) {
                stripe_parts = try ctx.alloc(part_words * (@as(usize, if (knobs.relative_long_fast) @min(batch, 8) else 1)));
                if (knobs.relative_tile_prefill and batch >= 8) prefill_parts = try ctx.alloc(@as(usize, @min(batch, min_tile_rows)) * striped_heads * max_prefill_stripes * 130);
            }
        }
        // knobs.relative_bias16 / knobs.relative_inline_bias: qualify bias states with 2 users (producer + relative_attention).
        var bias16_ok: ?[]bool = null;
        errdefer if (bias16_ok) |v| gpa.free(v);
        var inline_bias_ok: ?[]bool = null;
        errdefer if (inline_bias_ok) |v| gpa.free(v);
        if ((knobs.relative_bias16 and knobs.relative_tile_prefill) or (knobs.relative_inline_bias and knobs.relative_stripes and knobs.relative_long_fast)) if (relative_half) |hs| {
            const want_bias16 = knobs.relative_bias16 and knobs.relative_tile_prefill;
            const want_inline = knobs.relative_inline_bias and knobs.relative_stripes and knobs.relative_long_fast;
            if (want_bias16) {
                bias16_ok = try gpa.alloc(bool, n);
                @memset(bias16_ok.?, false);
            }
            if (want_inline) {
                inline_bias_ok = try gpa.alloc(bool, n);
                @memset(inline_bias_ok.?, false);
            }
            const users = try gpa.alloc(u32, n);
            defer gpa.free(users);
            @memset(users, 0);
            const gp_idx = try gpa.alloc(?u32, n);
            defer gpa.free(gp_idx);
            @memset(gp_idx, null);
            const ra_idx = try gpa.alloc(?u32, n);
            defer gpa.free(ra_idx);
            @memset(ra_idx, null);
            for (program.ops, 0..) |op, op_i| {
                var reads: [3]?ir.View = undefined;
                var write: ?ir.View = null;
                plan.access(op, &reads, &write);
                for ([_]?ir.View{ reads[0], reads[1], reads[2], write }) |view| if (view) |v| {
                    users[v.state] += 1;
                };
                switch (op) {
                    .grouped_project => |g| if (gp_idx[g.out.state] == null) {
                        gp_idx[g.out.state] = @intCast(op_i);
                    },
                    .relative_attention => |a| if (ra_idx[a.bias.state] == null) {
                        ra_idx[a.bias.state] = @intCast(op_i);
                    },
                    else => {},
                }
            }
            for (program.traces) |t| users[t.view.state] += 1;
            for (program.ops) |op| switch (op) {
                .relative_attention => |a| if (a.relative_extent > 0 and a.dim == 128 and hs[a.keys] != null and hs[a.values] != null and users[a.bias.state] == 2) {
                    if (bias16_ok) |ok| if (!(knobs.lsa and a.window == 0)) {
                        ok[a.bias.state] = true;
                    };
                    if (inline_bias_ok) |ok| {
                        const visible = if (a.window == 0) context else @min(context, a.window);
                        const dense_thresh = 1 + (knobs.lsa_budget / 4) + (knobs.lsa_window / 4);
                        const eff_visible = if (knobs.lsa and a.window == 0) @min(visible, dense_thresh * 4 + 3) else visible;
                        if (a.heads == 3 * a.kv_heads and maxStripeParts(eff_visible, true) <= max_stripe_parts) {
                            if (gp_idx[a.bias.state]) |gi| if (ra_idx[a.bias.state]) |ri| if (gi < ri and (gi >= head_start) == (ri >= head_start)) {
                                const g = program.ops[gi].grouped_project;
                                const gw = bound[g.weight];
                                if (std.meta.eql(g.out, a.bias) and g.round == .bf16 and g.groups == a.heads and g.x.width / g.groups == 16 and
                                    gw.quant == null and gw.tensor.dtype == .bf16 and gw.tensor.offset % 2 == 0)
                                {
                                    var safe = true;
                                    for (program.ops[gi + 1 .. ri]) |mid| {
                                        var mr: [3]?ir.View = undefined;
                                        var mw: ?ir.View = null;
                                        plan.access(mid, &mr, &mw);
                                        if (mw) |mv| if (mv.state == g.x.state and mv.col < g.x.col + g.x.width and g.x.col < mv.col + mv.width) {
                                            safe = false;
                                            break;
                                        };
                                    }
                                    if (safe) ok[a.bias.state] = true;
                                }
                            };
                        }
                    }
                },
                else => {},
            };
        };
        var lsa_layers: ?[]?LsaLayer = null;
        var lsa_scratch: ?metal.Buffer = null;
        var lsa_block_lists: ?[]metal.Buffer = null;
        var lsa_block_counts: ?[]metal.Buffer = null;
        var lsa_slot_valid: ?[]?LsaSlotKey = null;
        var lsa_layout: LsaScratchLayout = .{};
        errdefer {
            if (lsa_slot_valid) |sv| gpa.free(sv);
            if (lsa_block_counts) |bs| {
                for (bs) |b| b.deinit();
                gpa.free(bs);
            }
            if (lsa_block_lists) |bs| {
                for (bs) |b| b.deinit();
                gpa.free(bs);
            }
            if (lsa_scratch) |b| b.deinit();
            if (lsa_layers) |ls| {
                for (ls) |entry| if (entry) |l| {
                    if (l.fine) |f| f.deinit();
                    if (l.coarse) |c| c.deinit();
                };
                gpa.free(ls);
            }
        }
        if (knobs.lsa) {
            const budget_blocks = knobs.lsa_budget / 4;
            const window_blocks = knobs.lsa_window / 4;
            const coarse_thresh_blocks = knobs.lsa_coarse_threshold / 4;
            const can_ever_coarse = coarse_thresh_blocks > 0 and window_blocks >= 4;
            var max_heads: u32 = 0;
            var max_cap: u32 = 0;
            for (program.ops) |op| switch (op) {
                .relative_attention => |a| if (a.window == 0 and a.dim >= 4 and a.dim <= 256 and a.dim % 4 == 0 and a.heads <= 64) {
                    max_heads = @max(max_heads, a.heads);
                    max_cap = @max(max_cap, program.states[a.keys].capacity(batch, context));
                },
                else => {},
            };
            if (max_heads > 0 and max_cap > 0) {
                const LsaReuseGroup = struct {
                    weight: ir.WeightId,
                    dim: u32,
                    kv_heads: u32,
                    heads: u32,
                    capacity: u32,
                    donor_state: ir.StateId,
                    slot: u32,
                };
                const q_weights = try gpa.alloc(?ir.WeightId, n);
                defer gpa.free(q_weights);
                @memset(q_weights, null);
                for (program.ops) |op| switch (op) {
                    .linear => |l| q_weights[l.out.state] = l.w,
                    else => {},
                };
                const groups = try gpa.alloc(LsaReuseGroup, n);
                defer gpa.free(groups);
                var group_count: usize = 0;
                var next_slot: u32 = 0;

                const layers = try gpa.alloc(?LsaLayer, n);
                @memset(layers, null);
                lsa_layers = layers;
                for (program.ops) |op| switch (op) {
                    .relative_attention => |a| if (a.window == 0 and a.dim >= 4 and a.dim <= 256 and a.dim % 4 == 0 and a.heads <= 64 and layers[a.keys] == null) {
                        const cap = program.states[a.keys].capacity(batch, context);
                        const meta_bytes = a.kv_heads * 4;
                        const row_bytes = ((meta_bytes + a.kv_heads * (a.dim / 2)) + 3) & ~@as(u32, 3);
                        var reuse_slot: u32 = 0;
                        var donor_state: ?ir.StateId = null;
                        if (knobs.lsa_cross_loop_reuse) {
                            if (q_weights[a.q.state]) |qw| {
                                var matched: ?LsaReuseGroup = null;
                                for (groups[0..group_count]) |g| {
                                    if (g.weight == qw and g.dim == a.dim and g.kv_heads == a.kv_heads and g.heads == a.heads and g.capacity == cap) {
                                        matched = g;
                                        break;
                                    }
                                }
                                if (matched) |m| {
                                    reuse_slot = m.slot;
                                    donor_state = m.donor_state;
                                } else {
                                    reuse_slot = next_slot;
                                    next_slot += 1;
                                    groups[group_count] = .{
                                        .weight = qw,
                                        .dim = a.dim,
                                        .kv_heads = a.kv_heads,
                                        .heads = a.heads,
                                        .capacity = cap,
                                        .donor_state = a.keys,
                                        .slot = reuse_slot,
                                    };
                                    group_count += 1;
                                }
                            } else {
                                reuse_slot = next_slot;
                                next_slot += 1;
                            }
                        }
                        if (donor_state != null) {
                            layers[a.keys] = .{
                                .dim = a.dim,
                                .kv_heads = a.kv_heads,
                                .capacity = cap,
                                .pooled_meta_bytes = meta_bytes,
                                .pooled_row_bytes = row_bytes,
                                .fine = null,
                                .coarse = null,
                                .reuse_slot = reuse_slot,
                                .donor_state = donor_state,
                            };
                        } else {
                            const n_fine = @max(cap / 4, 1);
                            const fine_buf = try ctx.alloc((@as(usize, n_fine) * row_bytes + 3) / 4);
                            errdefer fine_buf.deinit();
                            try fine_buf.zero(ctx);
                            var coarse_buf: ?metal.Buffer = null;
                            if (can_ever_coarse and cap >= 16) {
                                const n_coarse = cap / 16;
                                const cb = try ctx.alloc((@as(usize, n_coarse) * row_bytes + 3) / 4);
                                try cb.zero(ctx);
                                coarse_buf = cb;
                            }
                            layers[a.keys] = .{
                                .dim = a.dim,
                                .kv_heads = a.kv_heads,
                                .capacity = cap,
                                .pooled_meta_bytes = meta_bytes,
                                .pooled_row_bytes = row_bytes,
                                .fine = fine_buf,
                                .coarse = coarse_buf,
                                .reuse_slot = reuse_slot,
                                .donor_state = null,
                            };
                        }
                    },
                    else => {},
                };
                const select_units = @max(@as(u32, 1), @max(@min(batch, 16), @min((batch + 31) / 32, 128)));
                lsa_layout = LsaScratchLayout.init(select_units, max_heads, max_cap, budget_blocks, window_blocks, coarse_thresh_blocks);
                const scratch_buf = try ctx.alloc((lsa_layout.total_bytes + 3) / 4);
                try scratch_buf.zero(ctx);
                lsa_scratch = scratch_buf;

                const num_slots: usize = if (knobs.lsa_cross_loop_reuse) @max(@as(usize, 1), next_slot) else 1;
                const lists = try gpa.alloc(metal.Buffer, num_slots);
                var lists_init: usize = 0;
                errdefer {
                    for (lists[0..lists_init]) |b| b.deinit();
                    gpa.free(lists);
                }
                while (lists_init < num_slots) : (lists_init += 1) {
                    const list_buf = try ctx.alloc(@as(usize, batch) * lsa_layout.list_stride);
                    try list_buf.zero(ctx);
                    lists[lists_init] = list_buf;
                }
                lsa_block_lists = lists;

                const counts = try gpa.alloc(metal.Buffer, num_slots);
                var counts_init: usize = 0;
                errdefer {
                    for (counts[0..counts_init]) |b| b.deinit();
                    gpa.free(counts);
                }
                while (counts_init < num_slots) : (counts_init += 1) {
                    const count_buf = try ctx.alloc(batch);
                    try count_buf.zero(ctx);
                    counts[counts_init] = count_buf;
                }
                lsa_block_counts = counts;

                if (knobs.lsa_cross_loop_reuse) {
                    const sv = try gpa.alloc(?LsaSlotKey, num_slots);
                    @memset(sv, null);
                    lsa_slot_valid = sv;
                }
            }
        }
        var has_seq = false;
        var seq_cap_align: u32 = 64;
        for (program.states) |s| if (s.kind == .sequence) {
            has_seq = true;
            if (s.cap_div > 1) {
                const g = gcdU32(seq_cap_align, s.cap_div);
                const lcm: u64 = (@as(u64, seq_cap_align) / g) * s.cap_div;
                if (lcm <= context) seq_cap_align = @intCast(lcm);
            }
        };
        const base_seq_init = @max(@as(u32, 4096), batch);
        const init_seq_cap: u32 = @min(context, ((base_seq_init + seq_cap_align - 1) / seq_cap_align) * seq_cap_align);
        const growable_seq = !metal.is_cuda and has_seq and init_seq_cap < context and d2_gate_buf == null and scores == null and x2att == null and relative_half == null and lsa_layers == null;
        const seq_cap: u32 = if (growable_seq) init_seq_cap else context;
        const initial_seq_cap: u32 = seq_cap;
        if (growable_seq) {
            for (program.states, 0..) |s, i| if (s.kind == .sequence) {
                cache_caps[i] = s.capacity(batch, seq_cap);
            };
        }
        for (program.states, 0..) |s, i| switch (s.kind) {
            .sequence => {
                const cap = cache_caps[i];
                slot_caps[i] = cap;
                const rows_total = @as(usize, slots) * cap;
                const kvh = state_kv_heads[i];
                const hd = state_head_dim[i];
                const total_bytes: usize = if (kv_dtype == 1)
                    rows_total * s.width * @sizeOf(u16)
                else if (kv_dtype == 2 and kvh > 0 and hd > 0)
                    rows_total * kvh * hd + rows_total * kvh * @sizeOf(f32)
                else if (kv_dtype == 3 and kvh > 0 and hd > 0 and hd % 16 == 0)
                    rows_total * kvh * (hd / 2) + rows_total * kvh * (hd / 16)
                else
                    rows_total * s.width * @sizeOf(f32);
                const buf = try ctx.allocBytes(total_bytes);
                try buf.zero(ctx);
                caches[i] = buf;
            },
            .ring => {
                const cap = if (slots > 1) @min(s.horizon + 1, context) else cache_caps[i];
                slot_caps[i] = cap;
                const total_bytes = @as(usize, slots) * cap * s.width * @sizeOf(f32);
                const buf = try ctx.allocBytes(total_bytes);
                try buf.zero(ctx);
                caches[i] = buf;
            },
            .recurrent => {
                slot_caps[i] = 1;
                const elem_bytes: usize = if (metal.is_cuda and gdn_dtype == 1) @sizeOf(u16) else @sizeOf(f32);
                const total_bytes = @as(usize, slots) * s.width * elem_bytes;
                const buf = try ctx.allocBytes(total_bytes);
                try buf.zero(ctx);
                caches[i] = buf;
            },
            else => {},
        };
        var ple_meta: ?metal.Buffer = null;
        var ple_meta_offsets: ?[]u32 = null;
        errdefer {
            if (ple_meta_offsets) |po| gpa.free(po);
            if (ple_meta) |pb| pb.deinit();
        }
        {
            var meta_bytes: usize = 0;
            for (program.ops) |op| switch (op) {
                .ple_hash => |h| {
                    meta_bytes += ((h.multipliers.len * 8 + h.head_vocabs.len * 4 + 15) / 16) * 16;
                },
                else => {},
            };
            if (meta_bytes > 0) {
                const po = try gpa.alloc(u32, program.ops.len);
                @memset(po, 0);
                ple_meta_offsets = po;
                const pb = try ctx.alloc((meta_bytes + 3) / 4);
                ple_meta = pb;
                const raw = std.mem.sliceAsBytes(pb.floats());
                @memset(raw, 0);
                var cursor: usize = 0;
                for (program.ops, 0..) |op, oi| switch (op) {
                    .ple_hash => |h| {
                        po[oi] = @intCast(cursor);
                        for (h.multipliers) |m| {
                            std.mem.writeInt(u64, raw[cursor..][0..8], m, .little);
                            cursor += 8;
                        }
                        for (h.head_vocabs) |v| {
                            std.mem.writeInt(u32, raw[cursor..][0..4], v, .little);
                            cursor += 4;
                        }
                        cursor = ((cursor + 15) / 16) * 16;
                    },
                    else => {},
                };
            }
        }
        var qsa_q: ?metal.Buffer = null;
        var qsa_iq: ?metal.Buffer = null;
        var qsa_sel: ?metal.Buffer = null;
        var qsa_scores: ?metal.Buffer = null;
        var qsa_partials: ?metal.Buffer = null;
        var qsa_score_rows: u32 = 0;
        errdefer {
            if (qsa_partials) |b| b.deinit();
            if (qsa_scores) |b| b.deinit();
            if (qsa_sel) |b| b.deinit();
            if (qsa_iq) |b| b.deinit();
            if (qsa_q) |b| b.deinit();
        }
        {
            var max_q_dim: usize = 0;
            var max_iq_dim: usize = 0;
            var max_top_blocks: usize = 0;
            var max_blocks_any: usize = 0;
            var max_part_words: usize = 0;
            var qsa_sparse = false;
            const qsa_rows = @min(batch, 16);
            for (program.ops) |op| switch (op) {
                .qsa_attention => |a| {
                    max_q_dim = @max(max_q_dim, @as(usize, a.heads) * a.dim);
                    if (a.heads == 8 * a.kv_heads and a.dim == 256) {
                        max_part_words = @max(max_part_words, 32 * @as(usize, qsa_rows) * a.heads * (@as(usize, a.dim) + 2));
                    }
                    if (context > a.budget) {
                        qsa_sparse = true;
                        max_iq_dim = @max(max_iq_dim, @as(usize, a.idx_heads) * a.idx_dim);
                        max_top_blocks = @max(max_top_blocks, @as(usize, a.budget / a.compress_ratio));
                        max_blocks_any = @max(max_blocks_any, @as(usize, context / a.compress_ratio));
                    }
                },
                else => {},
            };
            if (max_q_dim > 0) {
                qsa_q = try ctx.alloc(@as(usize, batch) * max_q_dim);
                if (max_part_words > 0) qsa_partials = try ctx.alloc(max_part_words);
                if (qsa_sparse) {
                    qsa_iq = try ctx.alloc(@as(usize, batch) * max_iq_dim);
                    qsa_sel = try ctx.alloc(@as(usize, batch) * max_top_blocks);
                    const srows: u32 = @intCast(@max(@as(usize, 1), @min(@as(usize, batch), (4 * 1024 * 1024) / @max(max_blocks_any, 1))));
                    qsa_score_rows = srows;
                    qsa_scores = try ctx.alloc(@as(usize, srows) * max_blocks_any);
                }
            }
        }
        var moe_group_buf: ?metal.Buffer = null;
        var moe_down_tmp: ?metal.Buffer = null;
        var moe_down_rows: u32 = 0;
        var moe_max_tiles: u32 = 0;
        var moe_inter: u32 = 0;
        var moe_hidden: u32 = 0;
        errdefer {
            if (moe_down_tmp) |b| b.deinit();
            if (moe_group_buf) |b| b.deinit();
        }
        {
            var has_mlx_moe = false;
            var max_top_k: usize = 0;
            var max_experts: usize = 0;
            var max_down_words: usize = 0;
            const grp_rows = batch;
            for (program.ops) |op| switch (op) {
                .mlx_expert_gate_up => |e| {
                    has_mlx_moe = true;
                    max_top_k = @max(max_top_k, e.top_k);
                    max_experts = @max(max_experts, e.experts);
                    moe_inter = @max(moe_inter, e.out.width / @max(e.top_k, 1));
                },
                .mlx_expert_down => |e| {
                    has_mlx_moe = true;
                    max_top_k = @max(max_top_k, e.top_k);
                    max_experts = @max(max_experts, e.experts);
                    max_down_words = @max(max_down_words, @as(usize, e.top_k) * e.out.width);
                    moe_hidden = @max(moe_hidden, e.out.width);
                },
                else => {},
            };
            if (has_mlx_moe) {
                const max_pairs = @as(usize, batch) * @max(max_top_k, 1);
                const max_tiles = @min(max_pairs, max_pairs / 8 + @max(max_experts, 1));
                moe_max_tiles = @intCast(max_tiles);
                const gb_words = @max(@as(usize, 6400), 1 + 3 * max_tiles + max_pairs + 16);
                moe_group_buf = try ctx.alloc(gb_words);
                if (max_down_words > 0 and grp_rows >= 2) {
                    moe_down_rows = grp_rows;
                    moe_down_tmp = try ctx.alloc(@as(usize, grp_rows) * max_down_words);
                }
            }
        }
        var nvfp4_mlx_denom: ?metal.Buffer = null;
        errdefer if (nvfp4_mlx_denom) |b| b.deinit();
        for (program.ops) |op| {
            const need = switch (op) {
                .expert_gate_up => |e| e.bank.amax != null and e.bank.denominator == null,
                .expert_down => |e| e.bank.amax != null and e.bank.denominator == null,
                else => false,
            };
            if (need) {
                const buf = try ctx.alloc(1);
                try buf.upload(ctx, 0, std.mem.asBytes(&packed_weights.mlx_nvfp4_scale));
                nvfp4_mlx_denom = buf;
                break;
            }
        }
        var has_recurrent = false;
        var has_relative_attention = false;
        for (program.ops) |op| if (op == .relative_attention) {
            has_relative_attention = true;
            break;
        };
        const rec_snaps = try gpa.alloc(?metal.Buffer, n);
        @memset(rec_snaps, null);
        errdefer {
            for (rec_snaps) |c| if (c) |b| b.deinit();
            gpa.free(rec_snaps);
        }
        for (program.states, 0..) |s, i| {
            if (s.kind == .recurrent) {
                has_recurrent = true;
                if (metal.is_cuda and slots == 1 and gdn_dtype == 0) {
                    const sb = try ctx.alloc(@as(usize, 9) * s.width);
                    try sb.zero(ctx);
                    rec_snaps[i] = sb;
                }
            }
        }
        const op_aux = try gpa.alloc(?metal.Buffer, program.ops.len);
        @memset(op_aux, null);
        errdefer {
            for (op_aux) |m| if (m) |b| b.deinit();
            gpa.free(op_aux);
        }
        var max_moe_mid_words: usize = 0;
        for (program.ops, 0..) |op, oi| switch (op) {
            .ple_gather_cuda => |g| {
                op_aux[oi] = try buildPleDesc(gpa, ctx, store, g);
            },
            .expert_moe_modelopt => |e| {
                op_aux[oi] = try buildModelOptExperts(gpa, ctx, store, e);
                const need_words = @as(usize, batch) * e.top_k * e.intermediate;
                max_moe_mid_words = @max(max_moe_mid_words, need_words);
            },
            else => {},
        };
        const moe_mid: ?metal.Buffer = if (max_moe_mid_words > 0) try ctx.alloc(max_moe_mid_words) else null;
        errdefer if (moe_mid) |b| b.deinit();

        var qsa_layers: ?[]?QsaLayer = null;
        errdefer if (qsa_layers) |qls| {
            for (qls) |entry| if (entry) |ql| {
                ql.raw_k.deinit();
                ql.pooled_k.deinit();
            };
            gpa.free(qls);
        };
        if (metal.is_cuda and knobs.qsa) {
            var want_qsa = false;
            for (program.ops) |op| switch (op) {
                .attention => |at| if (at.qsa) |q| if (q.dim == 128) {
                    want_qsa = true;
                    break;
                },
                else => {},
            };
            if (want_qsa) {
                const qls = try gpa.alloc(?QsaLayer, n);
                @memset(qls, null);
                qsa_layers = qls;
                for (program.ops) |op| switch (op) {
                    .attention => |at| if (at.qsa) |q| if (q.dim == 128 and qls[at.keys] == null) {
                        const raw_cap: u32 = if (slots > 1) q.compress else @min(batch + q.compress, context);
                        const pooled_cap: u32 = (context + q.compress - 1) / q.compress;
                        const raw_k = try ctx.allocBytes(@as(usize, slots) * raw_cap * q.dim * @sizeOf(u16));
                        errdefer raw_k.deinit();
                        try raw_k.zero(ctx);
                        const pooled_k = try ctx.allocBytes(@as(usize, slots) * pooled_cap * q.dim * @sizeOf(u16));
                        errdefer pooled_k.deinit();
                        try pooled_k.zero(ctx);
                        qls[at.keys] = .{
                            .raw_k = raw_k,
                            .pooled_k = pooled_k,
                            .raw_cap = raw_cap,
                            .pooled_cap = pooled_cap,
                            .dim = q.dim,
                        };
                    },
                    else => {},
                };
            }
        }
        const dev = ctx.deviceName();
        const wide_gpu = std.mem.indexOf(u8, dev, "Ultra") != null;
        const m1_tuned: bool = blk: {
            if (std.c.getenv("NANO_M1_TUNED")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t");
                if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) break :blk true;
                if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) break :blk false;
            }
            break :blk std.mem.indexOf(u8, dev, "M1") != null and !wide_gpu;
        };
        const qsa_merge_fast: bool = if (std.c.getenv("NANO_QSA_MERGE_FAST")) |v| v[0] != '0' else true;
        const hc_norm_512: bool = if (std.c.getenv("NANO_HC_NORM_512")) |v| v[0] != '0' else true;
        const moe_b24_dspark: bool = if (std.c.getenv("NANO_MOE_B24_DSPARK")) |v| v[0] != '0' else true;
        const moe_b28_dspark: bool = if (std.c.getenv("NANO_MOE_B28_DSPARK")) |v| v[0] != '0' else true;
        const moe_b28_sk4: bool = if (std.c.getenv("NANO_MOE_B28_SK4")) |v| v[0] != '0' else true;
        const verify_dspark_v2: bool = if (std.c.getenv("NANO_VERIFY_DSPARK_V2")) |v| v[0] != '0' else !wide_gpu;
        const nax_enabled: bool = !metal.is_cuda and @import("builtin").os.tag != .ios and gpu.hasMpp(ctx) and envNotZero("NANO_LFM3_NAX");
        const nax_m8: bool = envNotZero("NANO_LFM3_NAX_M8");
        const tree_multi_qkv: bool = envNotZero("NANO_TREE_MULTI_QKV");
        const fp16_w_allowed: bool = if (nax_enabled and (std.mem.eql(u8, program.meta.model_type, "lfm3") or std.mem.eql(u8, program.meta.model_type, "lfm3_vl"))) blk: {
            if (std.c.getenv("NANO_LFM3_FP16_W")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t");
                if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) break :blk false;
                if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) break :blk true;
            }
            break :blk ctx.recommendedWorkingSetSize() >= @as(u64, 16) * 1024 * 1024 * 1024;
        } else false;
        var nax_max_k: u32 = 0;
        for (program.ops) |op| switch (op) {
            .linear => |l| nax_max_k = @max(nax_max_k, l.x.width),
            else => {},
        };
        return .{
            .engine_id = next_engine_id.fetchAdd(1, .monotonic),
            .gpa = gpa,
            .program = program,
            .ctx = ctx,
            .store = store,
            .knobs = knobs,
            .wide_gpu = wide_gpu,
            .batch = batch,
            .context = context,
            .m1_tuned = m1_tuned,
            .qsa_merge_fast = qsa_merge_fast,
            .hc_norm_512 = hc_norm_512,
            .moe_b24_dspark = moe_b24_dspark,
            .moe_b28_dspark = moe_b28_dspark,
            .moe_b28_sk4 = moe_b28_sk4,
            .verify_dspark_v2 = verify_dspark_v2,
            .nax_enabled = nax_enabled,
            .nax_m8 = nax_m8,
            .tree_multi_qkv = tree_multi_qkv,
            .fp16_w_allowed = fp16_w_allowed,
            .nax_max_k = nax_max_k,
            .arena = arena,
            .offsets = offsets,
            .caches = caches,
            .cache_caps = cache_caps,
            .compact_logits = compact_plan != null,
            .logits_cap = logits_cap,
            .logits_base_words = logits_base_words,
            .lm_head_op = if (compact_plan) |cp| cp.lm_head_op else std.math.maxInt(u32),
            .argmax_op = if (compact_plan) |cp| cp.argmax_op else null,
            .growable_seq = growable_seq,
            .seq_cap = seq_cap,
            .initial_seq_cap = initial_seq_cap,
            .seq_cap_align = seq_cap_align,
            .tables = tables,
            .table_offsets = table_offsets,
            .bound = bound,
            .steps = steps,
            .independent_launches = independent_launches,
            .head_start = head_start,
            .row_needs = row_needs,
            .op_needs = op_needs,
            .bias16_ok = bias16_ok,
            .inline_bias_ok = inline_bias_ok,
            .prep = prep,
            .prep_xsum = prep_xsum,
            .scores = scores,
            .scores_stride = scores_stride,
            .verify_att_parts = verify_att_parts,
            .verify_att_heads = verify_att_heads,
            .partials = partials,
            .splitk = splitk,
            .splitk_mma = splitk_mma,
            .d2_gate_buf = d2_gate_buf,
            .d2_logits = d2_logits,
            .x2prep = x2prep,
            .x2att = x2att,
            .x2att_stride = x2att_stride,
            .x2att_rows = x2att_rows,
            .expert_tiles = expert_tiles,
            .nvfp4_mlx_denom = nvfp4_mlx_denom,
            .relative_parts = relative_parts,
            .relative_half = relative_half,
            .stripe_parts = stripe_parts,
            .prefill_parts = prefill_parts,
            .lsa_layers = lsa_layers,
            .lsa_scratch = lsa_scratch,
            .lsa_block_lists = lsa_block_lists,
            .lsa_block_counts = lsa_block_counts,
            .lsa_slot_valid = lsa_slot_valid,
            .lsa_layout = lsa_layout,
            .ple_meta = ple_meta,
            .ple_meta_offsets = ple_meta_offsets,
            .qsa_q = qsa_q,
            .qsa_iq = qsa_iq,
            .qsa_sel = qsa_sel,
            .qsa_scores = qsa_scores,
            .qsa_partials = qsa_partials,
            .qsa_score_rows = qsa_score_rows,
            .moe_group_buf = moe_group_buf,
            .moe_down_tmp = moe_down_tmp,
            .moe_down_rows = moe_down_rows,
            .moe_max_tiles = moe_max_tiles,
            .moe_inter = moe_inter,
            .moe_hidden = moe_hidden,
            .aligned_q4_buf = aligned_q4_buf,
            .aligned_moe_bufs = aligned_moe_bufs,
            .qsa_layers = qsa_layers,
            .host_logits = if (metal.is_cuda) try gpa.alloc(f32, program.logits.width) else null,
            .has_recurrent = has_recurrent,
            .has_relative_attention = has_relative_attention,
            .rec_snaps = rec_snaps,
            .op_aux = op_aux,
            .moe_mid = moe_mid,
            .cuda_graph_enabled = if (metal.is_cuda) blk: {
                if (std.c.getenv("NANO_CUDA_GRAPH")) |raw| {
                    const s = std.mem.trim(u8, std.mem.span(raw), " \t");
                    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) break :blk false;
                    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) break :blk true;
                }
                break :blk true;
            } else false,
            .slots = slots,
            .kv_dtype = kv_dtype,
            .gdn_dtype = gdn_dtype,
            .slot_caps = slot_caps,
            .state_kv_heads = state_kv_heads,
            .state_head_dim = state_head_dim,
            .target_quant = blk: {
                var tq: u32 = knobs.target_quant;
                if (std.c.getenv("NANO_TARGET_QUANT")) |raw| {
                    const s = std.mem.trim(u8, std.mem.span(raw), " \t");
                    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "bf16")) {
                        tq = 0;
                    } else if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "q8")) {
                        tq = 1;
                    } else if (std.mem.eql(u8, s, "2") or std.mem.eql(u8, s, "q8_fp4head")) {
                        tq = 2;
                    } else if (std.mem.eql(u8, s, "3") or std.mem.eql(u8, s, "nvfp4")) {
                        tq = 3;
                    } else return error.InvalidTargetQuant;
                }
                if (tq > 3) return error.InvalidTargetQuant;
                if (metal.is_cuda) ctx.setTargetQuant(tq);
                break :blk tq;
            },
        };
    }

    /// Stripes of the single-row striped attention over `visible` keys: 128 keys
    /// a stripe up to 2,048 keys, 256 up to 16,384, 512 up to 524,288, then 1,024 (`nano attnbench`).
    fn stripeParts(visible: u32, fast: bool) u32 {
        const stripe: u32 = if (fast and visible <= 2048) 64 else if (visible <= 2048) 128 else if (visible <= 16384) 256 else if (visible <= 524288) 512 else 1024;
        return (visible + stripe - 1) / stripe;
    }
    /// The most stripes any key count up to `visible` takes. The count drops where
    /// the stripe widens, so the last count is not the largest: 16,384 keys take
    /// 64 stripes and 16,385 take 33.
    fn maxStripeParts(visible: u32, fast: bool) u32 {
        return @max(
            @max(stripeParts(visible, fast), stripeParts(@min(visible, 2048), fast)),
            @max(stripeParts(@min(visible, 16384), fast), stripeParts(@min(visible, 524288), fast)),
        );
    }

    pub fn deinit(self: *Engine) void {
        self.d2Release() catch {}; // decode climb 2: no committed work may outlive the buffers
        self.freeClsTempBuffers();
        if (self.d2_redos != 0) std.debug.print("nano: d2_gate recomputed {d} token(s) whose gate gave up first\n", .{self.d2_redos});
        if (self.d2_gate_buf) |b| b.deinit();
        if (self.d2_logits) |l| self.gpa.free(l);
        if (self.host_logits) |h| self.gpa.free(h);
        for (self.rec_snaps) |c| if (c) |b| b.deinit();
        self.gpa.free(self.rec_snaps);
        for (self.op_aux) |m| if (m) |b| b.deinit();
        self.gpa.free(self.op_aux);
        if (self.moe_mid) |b| b.deinit();
        self.arena.deinit();
        self.tables.deinit();
        for (self.caches) |c| if (c) |b| b.deinit();
        self.gpa.free(self.caches);
        self.gpa.free(self.cache_caps);
        self.gpa.free(self.slot_caps);
        self.gpa.free(self.state_kv_heads);
        self.gpa.free(self.state_head_dim);
        self.gpa.free(self.offsets);
        self.gpa.free(self.table_offsets);
        self.gpa.free(self.bound);
        self.gpa.free(self.steps);
        if (self.independent_launches) |v| self.gpa.free(v);
        if (self.row_needs) |v| self.gpa.free(v);
        if (self.op_needs) |v| self.gpa.free(v);
        if (self.bias16_ok) |v| self.gpa.free(v);
        if (self.inline_bias_ok) |v| self.gpa.free(v);
        if (self.prep) |b| b.deinit();
        if (self.scores) |b| b.deinit();
        if (self.verify_att_parts) |b| b.deinit();
        if (self.partials) |b| b.deinit();
        if (self.splitk) |b| b.deinit();
        if (self.splitk_mma) |b| b.deinit();
        if (self.x2prep) |b| b.deinit();
        if (self.x2att) |bs| for (bs) |b| b.deinit();
        if (self.expert_tiles) |bs| for (bs) |b| b.deinit();
        if (self.nvfp4_mlx_denom) |b| b.deinit();
        if (self.relative_parts) |b| b.deinit();
        if (self.relative_half) |hs| {
            for (hs) |h| if (h) |b| b.deinit();
            self.gpa.free(hs);
        }
        if (self.stripe_parts) |b| b.deinit();
        if (self.prefill_parts) |b| b.deinit();
        if (self.lsa_slot_valid) |sv| self.gpa.free(sv);
        if (self.lsa_block_counts) |bs| {
            for (bs) |b| b.deinit();
            self.gpa.free(bs);
        }
        if (self.lsa_block_lists) |bs| {
            for (bs) |b| b.deinit();
            self.gpa.free(bs);
        }
        if (self.lsa_scratch) |b| b.deinit();
        if (self.lsa_layers) |ls| {
            for (ls) |entry| if (entry) |l| {
                if (l.fine) |f| f.deinit();
                if (l.coarse) |c| c.deinit();
            };
            self.gpa.free(ls);
        }
        if (self.ple_meta_offsets) |po| self.gpa.free(po);
        if (self.ple_meta) |pb| pb.deinit();
        if (self.qsa_scores) |b| b.deinit();
        if (self.qsa_partials) |b| b.deinit();
        if (self.qsa_sel) |b| b.deinit();
        if (self.qsa_iq) |b| b.deinit();
        if (self.qsa_q) |b| b.deinit();
        if (self.qsa_layers) |qls| {
            for (qls) |entry| if (entry) |ql| {
                ql.raw_k.deinit();
                ql.pooled_k.deinit();
            };
            self.gpa.free(qls);
        }
        if (self.moe_down_tmp) |b| b.deinit();
        if (self.moe_group_buf) |b| b.deinit();
        if (self.aligned_q4_buf) |b| b.deinit();
        for (self.aligned_moe_bufs) |b| b.deinit();
        if (self.aligned_moe_bufs.len > 0) self.gpa.free(self.aligned_moe_bufs);
        if (self.gdn_tapes) |ts| {
            for (ts) |pair| for (pair) |mb| if (mb) |b| b.deinit();
            self.gpa.free(ts);
        }
        if (self.mrope_pos_buf) |mb| mb.deinit();
        if (self.mrope_after) |ma| self.gpa.free(ma);
        if (self.d1_qids_buf) |b| b.deinit();
        if (self.d1_qkv_f16) |b| b.deinit();
        if (self.nax_sk_buf) |b| b.deinit();
        if (self.nax_x_buf) |b| b.deinit();
        if (self.fp16_w_off) |o| self.gpa.free(o);
        if (self.fp16_w_buf) |b| b.deinit();
        if (self.tree_conv_gated) |gs| {
            for (gs) |mb| if (mb) |b| b.deinit();
            self.gpa.free(gs);
        }
        if (self.tree_conv_u_view) |uv| self.gpa.free(uv);
        if (self.tree_path_buf) |b| b.deinit();
    }

    /// Enable 3D interleaved M-RoPE tracking for multimodal turns, backfilling prior text positions.
    pub fn enableMrope(self: *Engine) !void {
        if (self.mrope_enabled) return;
        if (self.mrope_pos_buf == null) {
            self.mrope_pos_buf = try self.ctx.alloc(@as(usize, self.context) * 3);
            errdefer {
                self.mrope_pos_buf.?.deinit();
                self.mrope_pos_buf = null;
            }
            self.mrope_after = try self.gpa.alloc(u32, @as(usize, self.context) + 1);
        }
        const pos_u32 = self.mrope_pos_buf.?.structs(u32);
        const after = self.mrope_after.?;
        after[0] = 0;
        for (0..self.position) |i| {
            const p: u32 = @intCast(i);
            pos_u32[i * 3 + 0] = p;
            pos_u32[i * 3 + 1] = p;
            pos_u32[i * 3 + 2] = p;
            after[i + 1] = p + 1;
        }
        self.mrope_cursor = self.position;
        self.mrope_enabled = true;
    }

    /// Look up a bound weight by checkpoint tensor name.
    pub fn findWeight(self: *const Engine, name: []const u8) ?weights.Weight {
        for (self.program.weights, 0..) |w, i| {
            if (std.mem.eql(u8, w.name, name)) return self.bound[i];
        }
        return null;
    }

    pub fn enableGdnTape(self: *Engine) !void {
        if (metal.is_cuda) return;
        self.gdn_tape_enabled = true;
        if (self.gdn_tapes != null) return;
        var has_gdn = false;
        var max_stride: u32 = 0;
        for (self.program.ops) |op| switch (op) {
            .gated_delta_net => |g| {
                has_gdn = true;
                const stride = ((g.k_heads * g.k_head_dim + g.v_heads * g.v_head_dim + 2 * g.v_heads + 3) / 4) * 4;
                max_stride = @max(max_stride, stride);
            },
            else => {},
        };
        if (!has_gdn) return;
        const tapes = try self.gpa.alloc([2]?metal.Buffer, self.program.states.len);
        @memset(tapes, .{ null, null });
        errdefer {
            for (tapes) |pair| for (pair) |mb| if (mb) |b| b.deinit();
            self.gpa.free(tapes);
        }
        const words_per_tape = @as(usize, max_gdn_tape_rows) * max_stride;
        for (self.program.ops) |op| switch (op) {
            .gated_delta_net => |g| if (tapes[g.state][0] == null) {
                tapes[g.state][0] = try self.ctx.alloc(words_per_tape);
                tapes[g.state][1] = try self.ctx.alloc(words_per_tape);
            },
            else => {},
        };
        self.gdn_tapes = tapes;
        self.gdn_tape_stride = max_stride;
        self.gdn_committed_pos = self.position;
        self.gdn_tape_valid_end = self.position;
        self.gdn_tape_active = false;
        self.gdn_tape_curr_idx = 0;
    }

    pub fn flushGdnTape(self: *Engine) !void {
        if (!self.gdn_tape_active) return;
        const tapes = self.gdn_tapes orelse return;
        const fold_rows = self.position - self.gdn_committed_pos;
        if (fold_rows > 0) {
            const prev_idx: usize = @intCast(self.gdn_tape_curr_idx ^ 1);
            self.ctx.nano_dispatch_flags = null;
            for (self.program.ops) |op| switch (op) {
                .gated_delta_net => |g| {
                    const prev_buf = tapes[g.state][prev_idx] orelse continue;
                    const cache_buf = self.caches[g.state] orelse continue;
                    var fp: gpu.Params = .{
                        .taps = fold_rows,
                        .capacity = self.gdn_tape_stride,
                        .kv_heads = g.k_heads,
                        .heads = g.v_heads,
                        .dim = g.k_head_dim,
                        .m = g.v_head_dim,
                    };
                    const total_threads = @as(usize, g.v_heads) * g.v_head_dim * 32;
                    try gpu.dispatch(self.ctx, "mk_gdn_flush_tape", &.{ cache_buf, prev_buf }, &fp, total_threads, @min(total_threads, 128));
                },
                else => {},
            };
            try self.ctx.finish();
        }
        self.gdn_committed_pos = self.position;
        self.gdn_tape_valid_end = self.position;
        self.gdn_tape_active = false;
    }

    /// Logical rewind after a speculative verification batch of length `<= batch`.
    pub fn rewind(self: *Engine, new_position: u32) !void {
        try self.d2Release();
        return self.rewindNoDrain(new_position);
    }

    /// Logical rewind without draining pending async command buffers; caller must
    /// have already synchronized GPU execution of the batch being rewound.
    pub fn rewindNoDrain(self: *Engine, new_position: u32) !void {
        self.d1_prefix_gen +%= 1;
        if (new_position > self.position) return error.InvalidRewindPosition;
        if (new_position == self.position) return;
        var has_rec = false;
        for (self.program.states) |s| if (s.kind == .recurrent) {
            has_rec = true;
            break;
        };
        if (has_rec) {
            if (metal.is_cuda) {
                if (self.last_batch_rows == 0 or self.last_batch_rows > 8 or new_position < self.last_batch_start) {
                    return error.InvalidRewindDistance;
                }
                const slot = new_position - self.last_batch_start;
                for (self.program.states, 0..) |s, i| if (s.kind == .recurrent) {
                    const dst = self.caches[i] orelse return error.MissingBackingCache;
                    const snap = self.rec_snaps[i] orelse return error.UnsupportedRewind;
                    const state_bytes = @as(usize, s.width) * @sizeOf(f32);
                    try dst.copyFrom(self.ctx, 0, snap, @as(usize, slot) * state_bytes, state_bytes);
                };
            } else if (!self.gdn_tape_active or new_position < self.gdn_committed_pos or new_position > self.gdn_tape_valid_end) {
                return error.UnsupportedRewind;
            }
        }
        const rewound = self.position - new_position;
        if (rewound > self.batch) return error.InvalidRewindDistance;
        for (self.program.states, 0..) |s, i| if (s.kind == .ring and self.caches[i] != null) {
            if (self.cache_caps[i] < s.horizon + rewound) return error.InvalidRewindDistance;
        };
        self.d2_last = null;
        self.prep_key = null;
        self.x2_key = null;
        self.nax_x_key = null;
        if (self.lsa_slot_valid) |sv| @memset(sv, null);
        self.out_end = if (self.out_end > rewound and self.out_first <= self.out_end - rewound) self.out_end - rewound else 0;
        if (self.out_end == 0) self.out_first = 0;
        self.position = new_position;
        if (self.mrope_enabled) {
            if (self.mrope_after) |ma| self.mrope_cursor = ma[new_position];
        }
    }

    /// Logical reset: positions >= 0 are rewritten before any read, and conv
    /// reads of negative positions are zeros, so stale rows are never observed.
    pub fn reset(self: *Engine) void {
        self.d1_prefix_gen +%= 1;
        if (metal.is_cuda) self.ctx.clearSlotMode();
        self.d2Release() catch {
            self.failed = true;
        };
        for (self.program.states, self.caches) |s, mb| if (s.kind == .recurrent) {
            if (mb) |buf| buf.zero(self.ctx) catch {
                self.failed = true;
            };
        };
        for (self.rec_snaps) |rb| if (rb) |buf| {
            buf.zero(self.ctx) catch {
                self.failed = true;
            };
        };
        self.last_batch_start = 0;
        self.last_batch_rows = 0;
        self.gdn_committed_pos = 0;
        self.gdn_tape_valid_end = 0;
        self.gdn_tape_active = false;
        self.gdn_tape_curr_idx = 0;
        self.gdn_tape_step_active = false;
        self.gdn_tape_step_fold = 0;
        self.d2_last = null;
        self.d2_slow_streak = 0;
        self.d2_ungated_s = 0;
        self.position = 0;
        self.prep_key = null;
        self.x2_key = null;
        self.nax_x_key = null;
        self.tree_valid = false;
        self.failed = false;
        self.out_first = 0;
        self.out_end = 0;
        self.mrope_enabled = false;
        self.mrope_cursor = 0;
        if (self.qsa_layers) |qls| {
            for (qls) |entry| if (entry) |ql| {
                ql.raw_k.zero(self.ctx) catch {
                    self.failed = true;
                };
                ql.pooled_k.zero(self.ctx) catch {
                    self.failed = true;
                };
            };
        }
        if (self.lsa_scratch) |b| b.zero(self.ctx) catch {
            self.failed = true;
        };
        if (self.lsa_slot_valid) |sv| @memset(sv, null);
        if (self.growable_seq and self.seq_cap > self.initial_seq_cap) {
            if (self.gpa.alloc(?metal.Buffer, self.program.states.len) catch null) |new_bufs| {
                defer self.gpa.free(new_bufs);
                @memset(new_bufs, null);
                var ok = true;
                for (self.program.states, 0..) |s, i| if (s.kind == .sequence and self.caches[i] != null) {
                    const cap_rows = s.capacity(self.batch, self.initial_seq_cap);
                    new_bufs[i] = self.ctx.alloc(@as(usize, cap_rows) * s.width) catch {
                        ok = false;
                        break;
                    };
                };
                if (ok) {
                    for (self.program.states, 0..) |s, i| if (s.kind == .sequence) {
                        if (new_bufs[i]) |nb| {
                            if (self.caches[i]) |ob| ob.deinit();
                            self.caches[i] = nb;
                            self.cache_caps[i] = s.capacity(self.batch, self.initial_seq_cap);
                        }
                    };
                    self.seq_cap = self.initial_seq_cap;
                } else {
                    for (new_bufs) |mb| if (mb) |b| b.deinit();
                }
            }
        }
    }

    pub fn ensureSequenceCapacity(self: *Engine, needed: u32) !void {
        if (!self.growable_seq or needed <= self.seq_cap) return;
        if (needed > self.context) return error.ContextExhausted;
        try self.d2Settle();
        const aligned_needed = ((needed + self.seq_cap_align - 1) / self.seq_cap_align) * self.seq_cap_align;
        var new_cap = @max(self.seq_cap, 1);
        while (new_cap < aligned_needed and new_cap < self.context) {
            new_cap = @min(self.context, new_cap * 2);
        }
        new_cap = @min(self.context, @max(new_cap, aligned_needed));
        if (new_cap <= self.seq_cap) return;

        const n = self.program.states.len;
        const new_bufs = try self.gpa.alloc(?metal.Buffer, n);
        defer self.gpa.free(new_bufs);
        @memset(new_bufs, null);
        errdefer for (new_bufs) |mb| if (mb) |b| b.deinit();

        var need_finish = false;
        for (self.program.states, 0..) |s, i| if (s.kind == .sequence and self.caches[i] != null) {
            const cap_rows = s.capacity(self.batch, new_cap);
            const buf = try self.ctx.alloc(@as(usize, cap_rows) * s.width);
            new_bufs[i] = buf;
            if (self.position > 0) {
                const old_buf = self.caches[i].?;
                const valid_rows = s.validRows(self.batch, self.seq_cap, self.position);
                const copy_bytes = @as(usize, valid_rows) * s.width * 4;
                if (copy_bytes > 0) {
                    if (self.ctx.blitCopy(old_buf, 0, buf, 0, copy_bytes)) |_| {
                        need_finish = true;
                    } else |_| {
                        @memcpy(buf.floats()[0 .. @as(usize, valid_rows) * s.width], old_buf.floats()[0 .. @as(usize, valid_rows) * s.width]);
                    }
                }
            }
        };
        if (need_finish) try self.ctx.finish();

        for (self.program.states, 0..) |s, i| if (s.kind == .sequence) {
            if (new_bufs[i]) |nb| {
                if (self.caches[i]) |ob| ob.deinit();
                self.caches[i] = nb;
                self.cache_caps[i] = s.capacity(self.batch, new_cap);
            }
        };
        self.seq_cap = new_cap;
    }

    /// Rebuild derived BF16 mirrors and Q4 LSA pooled blocks after loading KV/ring states.
    pub fn syncDerivedCaches(self: *Engine, position: u32) !void {
        self.d1_prefix_gen +%= 1;
        try self.d2Settle();
        self.gdn_committed_pos = position;
        self.gdn_tape_valid_end = position;
        self.gdn_tape_active = false;
        self.gdn_tape_curr_idx = 0;
        if (!metal.is_cuda) {
            if (self.relative_half) |hs| {
                for (self.program.states, 0..) |s, id| {
                    const half_buf = hs[id] orelse continue;
                    const src_buf = self.caches[id] orelse return error.MissingBackingCache;
                    const src = src_buf.floats();
                    const dst = half_buf.structs(u16);
                    const cap = self.stateCapacity(@intCast(id));
                    const width: usize = s.width;
                    const n_pack: usize = if (s.kind == .sequence) @min(position, cap) else cap;
                    for (0..n_pack) |slot| {
                        const s_row = src[slot * width ..][0..width];
                        const d_row = dst[slot * width ..][0..width];
                        for (s_row, d_row) |v, *h| h.* = @truncate(@as(u32, @bitCast(v)) >> 16);
                    }
                    const tail_start: usize = @min(n_pack, @as(usize, cap) + mirror_pad);
                    const mirror_end: usize = (@as(usize, cap) + mirror_pad) * width;
                    if (tail_start * width < mirror_end) {
                        @memset(dst[tail_start * width .. mirror_end], 0);
                    }
                    const m_rows = @min(cap, mirror_pad);
                    if (m_rows > 0) {
                        @memcpy(dst[@as(usize, cap) * width ..][0 .. m_rows * width], dst[0 .. m_rows * width]);
                    }
                }
            }
        }
        if (self.lsa_layers) |ls| {
            self.position = 0;
            var ran_lsa = false;
            for (ls, 0..) |entry, id| {
                const layer = entry orelse continue;
                const fine = layer.fine orelse continue;
                try fine.zero(self.ctx);
                if (layer.coarse) |c| try c.zero(self.ctx);
                if (position >= 4) {
                    try self.encodeLsaPool(@intCast(id), 0, position);
                    ran_lsa = true;
                }
            }
            if (ran_lsa) {
                try self.ctx.finish();
                self.force_barrier = false;
            }
        }
        if (self.lsa_scratch) |b| try b.zero(self.ctx);
        if (self.lsa_slot_valid) |sv| @memset(sv, null);
        self.position = position;
        self.failed = false;
        self.d2_last = null;
        self.d2_slow_streak = 0;
        self.d2_ungated_s = 0;
        self.out_first = 0;
        self.out_end = 0;
    }

    /// decode climb 2 (knob d2_gate): nothing left at the gate, and the last gated
    /// forward's logits still readable afterwards: they are kept first, since the
    /// forward released here writes the same arena words.
    pub fn d2Settle(self: *Engine) !void {
        if (self.d2_ahead != null) try self.d2Keep();
        try self.d2Release();
    }

    /// Release any speculative `d2_ahead` forward without keeping logits or incrementing `d2_redos`.
    pub fn d2DiscardAhead(self: *Engine) !void {
        self.d2_last = null;
        self.d2_kept = false;
        self.out_first = 0;
        self.out_end = 0;
        try self.d2Release();
    }

    /// The last gated forward's logits, copied to the host while they are still its
    /// own. Its buffer has to have completed (all but the one waiting at the gate).
    /// The waiting forward's embedding raises gate[1] before anything else of it
    /// runs, so a copy made with gate[1] still clear is whole; if that gate gave up
    /// first, the token is recomputed with nothing waiting behind it, as a token
    /// whose own gate gave up is.
    fn d2Keep(self: *Engine) !void {
        const kept = self.d2_logits orelse return;
        const last = self.d2_last orelse return;
        if (self.d2_kept) return;
        const gw = self.d2_gate_buf.?.structs(u32);
        const ahead = self.d2_ahead != null;
        if (gpu.pending(self.ctx) > @intFromBool(ahead)) try gpu.drain(self.ctx, @intFromBool(ahead));
        const lw = self.words(self.program.logits);
        const live = self.arena.floats()[lw.off..][0..kept.len];
        @memcpy(kept, live);
        if (ahead and @atomicLoad(u32, &gw[1], .acquire) != 0) {
            try self.d2Release();
            @atomicStore(u32, &gw[1], 0, .release);
            self.d2_redos += 1;
            const nx = self.words(self.program.next);
            const watch: *volatile u32 = @ptrCast(&self.arena.structs(u32)[nx.off]);
            watch.* = 0xfffffffe;
            const tok = self.words(self.program.tokens);
            self.arena.structs(u32)[tok.off] = self.d2_last_token;
            try d2Encode(self, self.d2_last_pos, null);
            try self.ctx.finish();
            if (watch.* != last) return error.GateProtocol;
            @memcpy(kept, live);
        }
        self.d2_kept = true;
    }

    /// Open a gate still waiting (its forward runs on the last token and writes only
    /// state at a position not yet committed, which the next forward there rewrites
    /// before reading, and the arena's logits), then wait for every committed buffer.
    fn d2Release(self: *Engine) !void {
        if (self.d2_gate_buf) |g| if (self.d2_ahead != null) {
            const gw = g.structs(u32);
            @atomicStore(u32, &gw[0], (self.d2_ahead_gen << @intCast(inkling_plan.d2_gen_shift)) | (gw[0] & inkling_plan.d2_token_mask), .release);
            self.d2_ahead = null;
        };
        if (gpu.pending(self.ctx) != 0) try gpu.drain(self.ctx, 0);
    }

    fn words(self: *const Engine, v: ir.View) struct { off: u32, stride: u32 } {
        const s = self.program.states[v.state];
        return .{ .off = self.offsets[v.state] + v.col, .stride = s.width };
    }

    pub fn stateCapacity(self: *const Engine, id: ir.StateId) u32 {
        const s = self.program.states[id];
        return if (s.persistent()) self.cache_caps[id] else s.capacity(self.batch, self.context);
    }

    /// Reset one slot's recurrent state for asynchronous client recycling.
    pub fn resetSlot(self: *Engine, slot: u32) !void {
        if (slot >= self.slots) return error.InvalidSlots;
        const elem_bytes: usize = if (metal.is_cuda and self.gdn_dtype == 1) @sizeOf(u16) else @sizeOf(f32);
        for (self.program.states, self.caches) |s, mb| if (s.kind == .recurrent) {
            if (mb) |buf| {
                const state_bytes = @as(usize, s.width) * elem_bytes;
                try buf.zeroRange(self.ctx, @as(usize, slot) * state_bytes, state_bytes);
            }
        };
        if (self.qsa_layers) |qls| {
            for (qls) |entry| if (entry) |ql| {
                const raw_bytes = @as(usize, ql.raw_cap) * ql.dim * @sizeOf(u16);
                try ql.raw_k.zeroRange(self.ctx, @as(usize, slot) * raw_bytes, raw_bytes);
            };
        }
    }

    /// Populate all sequence KV buffers with deterministic small non-zero entries on GPU.
    pub fn seedKvBuffers(self: *Engine) !void {
        self.d1_prefix_gen +%= 1;
        for (self.program.states, self.caches, 0..) |s, mb, i| if (s.kind == .sequence) {
            if (mb) |buf| {
                const total_rows = @as(u64, self.slots) * self.slot_caps[i];
                const kvh = self.state_kv_heads[i];
                const hd = self.state_head_dim[i];
                if (kvh > 0 and hd > 0) {
                    try buf.fillKvSeed(self.ctx, self.kv_dtype, total_rows, kvh, hd);
                }
            }
        };
        if (self.qsa_layers) |qls| {
            for (qls) |entry| if (entry) |ql| {
                try ql.pooled_k.fillKvSeed(self.ctx, 4, @as(u64, self.slots) * ql.pooled_cap, 1, ql.dim);
            };
        }
        try self.ctx.finish();
    }

    /// Bytes of persistent state: allocated, and holding information now.
    pub fn stateBytes(self: *const Engine, position: u32) struct { allocated: u64, valid: u64 } {
        var allocated: u64 = 0;
        var valid: u64 = 0;
        for (self.program.states, 0..) |s, id| if (s.persistent()) {
            const cap = self.stateCapacity(@intCast(id));
            allocated += if (self.caches[id]) |b| b.len else @as(u64, cap) * s.width * 4;
            valid += @as(u64, @min(s.validRows(self.batch, self.context, position), cap)) * s.width * 4;
        };
        if (self.qsa_layers) |qls| {
            for (qls) |entry| if (entry) |ql| {
                allocated += ql.raw_k.len + ql.pooled_k.len;
            };
        }
        return .{ .allocated = allocated, .valid = valid };
    }

    fn freeClsTempBuffers(self: *Engine) void {
        if (self.cls_stats_buf) |b| b.deinit();
        self.cls_stats_buf = null;
        self.cls_stats_cap = 0;
        if (self.cls_targets_buf) |b| b.deinit();
        self.cls_targets_buf = null;
        self.cls_targets_cap = 0;
    }

    /// Release all temporary CLS Stage-1 telemetry scratch GPU buffers immediately
    /// and restore full-speed decode state (including shrinking compact logits arena back to initial cap).
    pub fn releaseClsTempBuffers(self: *Engine) void {
        self.d2DiscardAhead() catch {};
        self.freeClsTempBuffers();
        self.ctx.nano_dispatch_flags = null;
        self.force_barrier = false;
        self.cur_traced = false;
        self.d2_slow_streak = 0;
        self.d2_ungated_s = 0;
        const base_logits_cap: u32 = @min(self.batch, 8);
        if (self.compact_logits and self.logits_cap > base_logits_cap) {
            const lw = self.program.states[self.program.logits.state].width;
            const orig_total = self.logits_base_words + (@as(usize, base_logits_cap) * lw + 63) / 64 * 64;
            if (orig_total <= std.math.maxInt(u32)) {
                if (self.ctx.alloc(@max(orig_total, 1))) |shrunk| {
                    if (shrunk.zero(self.ctx)) |_| {
                        self.arena.deinit();
                        self.arena = shrunk;
                        self.logits_cap = base_logits_cap;
                    } else |_| {
                        shrunk.deinit();
                    }
                } else |_| {}
            }
        }
    }

    /// Actual allocated Metal bytes across persistent `.sequence`, `.ring`, and `.recurrent` states
    /// (plus derived KV mirrors / LSA blocks when allocated).
    pub fn warmLiveKvBytes(self: *const Engine) u64 {
        var total: u64 = self.stateBytes(self.position).allocated;
        if (self.relative_half) |hs| {
            for (hs) |mb| if (mb) |b| {
                total += b.len;
            };
        }
        if (self.lsa_layers) |ls| {
            for (ls) |entry| if (entry) |l| {
                if (l.fine) |f| total += f.len;
                if (l.coarse) |c| total += c.len;
            };
        }
        return total;
    }

    /// Finalize logical engine position and clear transient execution caches after a
    /// zero-clone CLS Hippocampus rollback (only `.ring` / `.recurrent` states blitted).
    pub fn clsSetPositionAfterRollback(self: *Engine, pos: u32) void {
        self.d2_last = null;
        self.d2_kept = false;
        self.d2_slow_streak = 0;
        self.d2_ungated_s = 0;
        self.ctx.nano_dispatch_flags = null;
        self.force_barrier = false;
        self.cur_traced = false;
        self.prep_key = null;
        self.x2_key = null;
        self.nax_x_key = null;
        self.tree_valid = false;
        self.d1_prefix_gen +%= 1;
        if (self.lsa_slot_valid) |sv| @memset(sv, null);
        self.gdn_committed_pos = pos;
        self.gdn_tape_valid_end = pos;
        self.gdn_tape_active = false;
        self.gdn_tape_curr_idx = 0;
        self.gdn_tape_step_active = false;
        self.gdn_tape_step_fold = 0;
        self.last_batch_start = pos;
        self.last_batch_rows = 0;
        self.out_first = 0;
        self.out_end = 0;
        self.position = pos;
        self.failed = false;
        if (self.mrope_enabled) {
            if (self.mrope_after) |ma| {
                if (pos < ma.len) self.mrope_cursor = ma[pos];
            }
        }
    }

    /// Dispatch the 2-pass Metal Stage-1 telemetry kernel (`mk_cls_stage1_telemetry`),
    /// producing exact `(nll_bits, entropy_bits, p1..p4)` (24 bytes/row) without sorting `V`.
    pub fn dispatchClsStage1Telemetry(
        ctx: metal.Context,
        logits_buf: metal.Buffer,
        targets_buf: metal.Buffer,
        out_stats_buf: metal.Buffer,
        rows: u32,
        vocab: u32,
        logits_off: u32,
        logits_stride: u32,
        out_off: u32,
        out_stride: u32,
        targets_off: u32,
    ) !void {
        if (rows == 0 or vocab == 0) return;
        const p: gpu.ClsParams = .{
            .m = rows,
            .n = vocab,
            .x_off = logits_off,
            .x_stride = logits_stride,
            .y_off = out_off,
            .y_stride = out_stride,
            .pad0 = targets_off,
        };
        try gpu.dispatch(
            ctx,
            "mk_cls_stage1_telemetry",
            &.{ logits_buf, targets_buf, out_stats_buf },
            &p,
            @as(usize, rows) * 256,
            256,
        );
    }

    /// Stage-1 O(1)-memory tiled telemetry forward.
    /// Runs the full model body across `tokens[0..T]` (bypassing head_trim/tail_trim so all `T`
    /// rows reach `program.head_start`), streams `program.head_start..logits` in bounded tiles
    /// (`<= 64` rows, never allocating `[L, V]`), dispatches `mk_cls_stage1_telemetry` directly
    /// into `[T, 6] f32` (24 B/token), and returns the mean active CE loss in nats.
    pub fn forwardClsTelemetry(
        self: *Engine,
        tokens: []const u32,
        next_targets: []const u32,
        active_mask: ?[]const u32,
        out_stats: []cls_router.TelemetryRow,
    ) !f32 {
        const T: u32 = @intCast(tokens.len);
        if (self.failed) return error.EngineNeedsReset;
        if (T == 0 or T > self.batch) return error.InvalidBatchLength;
        if (next_targets.len != T or out_stats.len != T) return error.LengthMismatch;
        if (active_mask) |am| if (am.len != T) return error.LengthMismatch;
        if (@as(u64, self.position) + T > self.context) return error.ContextExhausted;
        const vocab = self.program.meta.vocab;
        for (tokens) |t| if (t >= vocab) return error.InvalidToken;

        errdefer self.failed = true;
        defer {
            self.ctx.nano_dispatch_flags = null;
            self.force_barrier = false;
            self.cur_traced = false;
        }
        try self.d2Release();
        self.d2_last = null;
        if (self.gdn_tape_active) try self.flushGdnTape();
        try self.ensureSequenceCapacity(self.position + T);

        // Grow compact_logits cap once up to min(T, 64) so head streaming uses fast prefill tiles
        // while strictly bounding logits memory to O(1) (never allocating [T, V] for large T or [L, V]).
        const max_head_tile: u32 = @min(T, 64);
        if (self.compact_logits and self.logits_cap < max_head_tile) {
            const new_cap: u32 = @min(self.batch, max_head_tile);
            const lw = self.program.states[self.program.logits.state].width;
            const new_total = self.logits_base_words + (@as(usize, new_cap) * lw + 63) / 64 * 64;
            if (new_total > std.math.maxInt(u32)) return error.ArenaTooLarge;
            const new_arena = try self.ctx.alloc(@max(new_total, 1));
            errdefer new_arena.deinit();
            try new_arena.zero(self.ctx);
            self.arena.deinit();
            self.arena = new_arena;
            self.logits_cap = new_cap;
            self.nax_x_key = null;
        }
        const head_tile: u32 = if (self.compact_logits) @min(T, self.logits_cap) else @min(T, 64);

        // Ensure reusable Stage-1 telemetry buffers ([T, 6] f32 + [T] u32 targets).
        if (self.cls_stats_cap < T) {
            if (self.cls_stats_buf) |b| b.deinit();
            self.cls_stats_buf = null;
            self.cls_stats_cap = 0;
            self.cls_stats_buf = try self.ctx.alloc(@as(usize, T) * 6);
            self.cls_stats_cap = T;
        }
        if (self.cls_targets_cap < T) {
            if (self.cls_targets_buf) |b| b.deinit();
            self.cls_targets_buf = null;
            self.cls_targets_cap = 0;
            self.cls_targets_buf = try self.ctx.alloc(T);
            self.cls_targets_cap = T;
        }
        const stats_buf = self.cls_stats_buf.?;
        const targets_buf = self.cls_targets_buf.?;
        try targets_buf.upload(self.ctx, 0, std.mem.sliceAsBytes(next_targets));

        // Upload tokens to arena.
        const tok_w = self.words(self.program.tokens);
        if (metal.is_cuda) {
            try self.ctx.uploadTokens(self.arena, tok_w.off, tok_w.stride, tokens);
        } else {
            const words_ = self.arena.structs(u32);
            for (tokens, 0..) |t, i| words_[tok_w.off + i * tok_w.stride] = t;
        }

        // Reset transient per-forward flags.
        self.cur_T = T;
        self.cur_out_first = 0;
        self.cur_traced = true;
        if (self.lsa_slot_valid) |sv| @memset(sv, null);
        self.prep_key = null;
        self.x2_key = null;
        self.nax_x_key = null;
        self.tree_valid = false;
        self.d1_prefix_gen +%= 1;
        self.expert_routes = null;
        self.expert_up_bf16 = null;
        self.bias16 = null;
        self.inline_bias = null;
        self.force_barrier = false;
        self.moe_group_ready = null;
        self.moe_prefill64_active = false;
        self.moe_down_deferred = null;
        self.moe_defer_reduce = false;
        self.m1_sh_down_defer = null;
        self.m1_sh_glu_defer = null;
        self.m1_sh_route_defer = null;
        self.m1_sh_already_combined = false;
        self.m1_skip_shared_gate_add = false;
        self.m1_skip_gdn_norm_gate = false;

        // Phase A: Run ALL body steps (`first < program.head_start`) on all T rows without head_trim/tail_trim.
        for (self.steps) |step| {
            const first = step.first();
            if (first >= self.program.head_start) break;
            switch (step) {
                .op => |i| if (self.program.ops[i] != .linear) {
                    self.prep_key = null;
                    self.x2_key = null;
                    self.nax_x_key = null;
                },
                .projections, .glu => {},
                else => {
                    self.prep_key = null;
                    self.x2_key = null;
                    self.nax_x_key = null;
                },
            }
            if (self.moe_down_deferred != null and step != .shared_combine_norm) {
                try self.flushDeferredMoeReduce();
            }
            self.ctx.nano_dispatch_flags = null;
            self.force_barrier = false;
            switch (step) {
                .op => |i| {
                    const op_val = self.program.ops[i];
                    if (self.moe_group_ready) |gr| {
                        if (op_val != .mlx_expert_gate_up and op_val != .mlx_expert_down and !(op_val == .linear and op_val.linear.out.state != gr.out_state)) {
                            self.moe_group_ready = null;
                        }
                    }
                    self.expert_bf16_out = false;
                    self.moe_defer_reduce = false;
                    try self.encode(op_val, 0, T);
                    if (self.moe_group_ready) |gr| {
                        if (op_val != .route_topk_softmax and op_val != .mlx_expert_gate_up and !(op_val == .linear and op_val.linear.out.state != gr.out_state)) {
                            self.moe_group_ready = null;
                        }
                    }
                },
                else => {
                    const keep_group = step == .sh_scalar_route_softmax or (step == .glu and if (self.moe_group_ready) |gr| self.program.ops[step.glu + 2].binary.out.state != gr.out_state else false);
                    if (!keep_group) self.moe_group_ready = null;
                    self.expert_routes = null;
                    self.expert_up_bf16 = null;
                    try encodeFused(self, step, 0, T);
                    if (self.moe_down_deferred != null) try self.flushDeferredMoeReduce();
                    if (!keep_group) self.moe_group_ready = null;
                },
            }
        }
        try self.flushDeferredMoeReduce();
        self.moe_group_ready = null;
        self.expert_routes = null;
        self.expert_up_bf16 = null;

        // Phase B: Stream head steps (`first >= program.head_start`, skipping `.argmax`) in bounded tiles.
        const logits_w = self.words(self.program.logits);
        var t0: u32 = 0;
        while (t0 < T) {
            const hm: u32 = @min(head_tile, T - t0);
            self.prep_key = null;
            self.x2_key = null;
            self.nax_x_key = null;
            for (self.steps) |step| {
                const first = step.first();
                if (first < self.program.head_start) continue;
                switch (step) {
                    .op => |i| if (self.program.ops[i] == .argmax) continue,
                    else => {},
                }
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = false;
                switch (step) {
                    .op => |i| try self.encode(self.program.ops[i], t0, hm),
                    else => try encodeFused(self, step, t0, hm),
                }
            }
            const tile_logits_off: u32 = if (self.compact_logits) logits_w.off else logits_w.off + t0 * logits_w.stride;
            self.ctx.nano_dispatch_flags = null;
            try dispatchClsStage1Telemetry(
                self.ctx,
                self.arena,
                targets_buf,
                stats_buf,
                hm,
                vocab,
                tile_logits_off,
                logits_w.stride,
                t0 * 6,
                6,
                t0,
            );
            t0 += hm;
        }
        try self.ctx.finish();

        // Copy compact [T, 6] telemetry rows (24 B/token) back to host.
        try stats_buf.download(self.ctx, 0, std.mem.sliceAsBytes(out_stats));

        var total_loss_nats_sum: f64 = 0.0;
        var total_active_cnt: u64 = 0;
        for (0..T) |r| {
            const is_act = (if (active_mask) |am| am[r] != 0 else true) and next_targets[r] < vocab;
            if (is_act) {
                const nb: f64 = out_stats[r].nll_bits;
                if (std.math.isFinite(nb) and nb >= 0.0) {
                    total_loss_nats_sum += nb * std.math.ln2;
                    total_active_cnt += 1;
                }
            }
        }

        self.last_batch_start = self.position;
        self.last_batch_rows = T;
        self.position += T;
        if (self.gdn_tapes != null) {
            self.gdn_committed_pos = self.position;
            self.gdn_tape_valid_end = self.position;
            self.gdn_tape_active = false;
        }
        self.out_first = T;
        self.out_end = T;

        return if (total_active_cnt > 0)
            @floatCast(total_loss_nats_sum / @as(f64, @floatFromInt(total_active_cnt)))
        else
            0.0;
    }

    /// Run tokens.len (<= batch) consecutive positions. Head ops (final norm,
    /// vocabulary projection, argmax) run only for rows [out_first, tokens.len).
    pub fn forward(self: *Engine, tokens: []const u32, out_first: u32) !void {
        return self.forwardTracedImpl(tokens, out_first, null, true, null);
    }

    pub fn forwardAsync(self: *Engine, tokens: []const u32, out_first: u32) !void {
        return self.forwardTracedImpl(tokens, out_first, null, false, null);
    }

    pub fn forwardTraced(self: *Engine, tokens: []const u32, out_first: u32, trace: ?Trace) !void {
        return self.forwardTracedImpl(tokens, out_first, trace, true, null);
    }

    pub fn forwardSlots(self: *Engine, tokens: []const u32, slot_positions: []const u32) !void {
        if (tokens.len != self.slots or slot_positions.len != self.slots) return error.InvalidSlots;
        return self.forwardTracedImpl(tokens, 0, null, true, slot_positions);
    }

    /// Single-pass System One forward: runs all layers under `mask` (full-attention layers use
    /// exact Sees.rows mask; sliding-window attention and short-conv stay standard causal),
    /// applies `embedding_norm`, skips full T x V lm_head, and writes ONLY:
    /// - `out_code_logits`: flattened [total_opts] f32 where slot s reads `code_opt_counts[s]`
    ///   rows from `code_opt_ids[code_opt_offsets[s]..]` dotted against `norm_h[code_slot_pos[s]]`.
    /// - `out_ptr_logits`: flattened [ptr_query_pos.len * ptr_state_len] f32 where
    ///   `out_ptr_logits[p * ptr_state_len + t] = dot(norm_h[ptr_query_pos[p]], norm_h[t]) / sqrt(H)`.
    pub fn forwardD1(
        self: *Engine,
        tokens: []const u32,
        mask: D1MaskSpec,
        embed_override: ?*const EmbedOverride,
        code_slot_pos: []const u32,
        code_opt_ids: []const u32,
        code_opt_offsets: []const u32,
        code_opt_counts: []const u32,
        ptr_query_pos: []const u32,
        ptr_state_len: u32,
        out_code_logits: []f32,
        out_ptr_logits: []f32,
    ) !void {
        self.d1_prefix_gen +%= 1;
        if (@import("builtin").os.tag == .ios) return error.UnsupportedOnIos;
        self.tree_valid = false;
        if (self.failed) return error.EngineNeedsReset;
        if (tokens.len == 0 or tokens.len > self.batch) return error.InvalidBatchLength;
        const T: u32 = @intCast(tokens.len);
        if (T > self.context) return error.ContextExhausted;
        for (tokens) |t| if (t >= self.program.meta.vocab) return error.InvalidToken;
        if (mask.state_len > T) return error.InvalidMaskStateLen;
        if (mask.question_ids) |qids| {
            if (qids.len != tokens.len) return error.InvalidMaskQuestionIds;
        }
        if (code_slot_pos.len != code_opt_offsets.len or code_opt_offsets.len != code_opt_counts.len) {
            return error.InvalidCodeSlots;
        }
        var total_opts: u64 = 0;
        for (code_slot_pos, code_opt_offsets, code_opt_counts) |sp, off, cnt| {
            if (sp >= T) return error.InvalidCodeSlotPos;
            if (@as(u64, off) + cnt > code_opt_ids.len) return error.InvalidCodeOptRange;
            for (code_opt_ids[off..][0..cnt]) |oid| {
                if (oid >= self.program.meta.vocab) return error.InvalidCodeOptId;
            }
            total_opts += cnt;
        }
        if (total_opts != out_code_logits.len or total_opts > std.math.maxInt(u32)) {
            return error.InvalidCodeLogitsLen;
        }
        if (ptr_state_len > T) return error.InvalidPtrStateLen;
        for (ptr_query_pos) |qp| {
            if (qp >= T) return error.InvalidPtrQueryPos;
        }
        const total_ptr: u64 = @as(u64, ptr_query_pos.len) * ptr_state_len;
        if (total_ptr != out_ptr_logits.len or total_ptr > std.math.maxInt(u32)) {
            return error.InvalidPtrLogitsLen;
        }
        if (embed_override) |ov| {
            const hook = self.program.embed_hook orelse if (self.program.traces.len > 0) self.program.traces[0] else return error.MissingEmbedTrace;
            if (ov.width != hook.view.width) return error.InvalidEmbedOverrideWidth;
            if (ov.row_map.len < @as(usize, T) * @sizeOf(i32)) return error.InvalidEmbedOverrideMap;
        }
        const head = self.program.head_start;
        if (head + 1 >= self.program.ops.len) return error.InvalidD1Program;
        const norm_op = self.program.ops[head];
        const lm_op = self.program.ops[head + 1];
        if (norm_op != .rmsnorm or lm_op != .linear) return error.InvalidD1Program;
        const norm_out = norm_op.rmsnorm.out;
        const H = norm_out.width;
        if (H == 0 or lm_op.linear.x.width != H) return error.InvalidD1Program;
        const embed_w = self.bound[lm_op.linear.w];

        errdefer self.failed = true;
        if (self.d2_ahead != null) try self.d2Release();
        self.d2_last = null;
        if (metal.is_cuda) self.ctx.clearSlotMode();
        try self.ensureSequenceCapacity(T);

        const prev_nano_flags = self.ctx.nano_dispatch_flags;
        self.ctx.nano_dispatch_flags = null;
        self.d1_mask = mask;
        self.embed_override = embed_override;
        self.position = 0;
        self.cur_T = T;
        self.cur_out_first = 0;
        self.cur_traced = false;
        if (self.lsa_slot_valid) |sv| @memset(sv, null);
        self.prep_key = null;
        self.x2_key = null;
        self.nax_x_key = null;
        self.expert_routes = null;
        self.expert_up_bf16 = null;
        self.bias16 = null;
        self.inline_bias = null;
        self.force_barrier = false;
        self.moe_group_ready = null;
        self.moe_prefill64_active = false;
        self.moe_down_deferred = null;
        self.moe_defer_reduce = false;
        self.m1_sh_down_defer = null;
        self.m1_sh_glu_defer = null;
        self.m1_sh_route_defer = null;
        self.m1_sh_already_combined = false;
        self.m1_skip_shared_gate_add = false;
        self.m1_skip_gdn_norm_gate = false;
        defer {
            self.ctx.nano_dispatch_flags = prev_nano_flags;
            self.d1_mask = null;
            self.embed_override = null;
            self.position = 0;
            self.prep_key = null;
            self.x2_key = null;
            self.nax_x_key = null;
            self.m1_sh_down_defer = null;
            self.m1_sh_glu_defer = null;
            self.m1_sh_route_defer = null;
            self.m1_sh_already_combined = false;
            self.m1_skip_shared_gate_add = false;
            self.m1_skip_gdn_norm_gate = false;
        }

        const tok = self.words(self.program.tokens);
        if (metal.is_cuda) {
            try self.ctx.uploadTokens(self.arena, tok.off, tok.stride, tokens);
        } else {
            const words_ = self.arena.structs(u32);
            for (tokens, 0..) |t, i| words_[tok.off + i * tok.stride] = t;
        }

        if (mask.question_ids) |qids| {
            const need_bytes = qids.len * @sizeOf(i32);
            if (self.d1_qids_buf == null or self.d1_qids_buf.?.len < need_bytes) {
                if (self.d1_qids_buf) |old| {
                    try self.ctx.finish();
                    old.deinit();
                    self.d1_qids_buf = null;
                }
                self.d1_qids_buf = try self.ctx.alloc(qids.len);
            }
            const qb = self.d1_qids_buf.?;
            if (metal.is_cuda) {
                try qb.upload(self.ctx, 0, std.mem.sliceAsBytes(qids));
            } else {
                @memcpy(qb.structs(i32)[0..qids.len], qids);
            }
        }

        var embed_override_done = false;
        var op_i: usize = 0;
        while (op_i < head) {
            const op = self.program.ops[op_i];
            if (op != .linear) {
                self.prep_key = null;
                self.x2_key = null;
                self.nax_x_key = null;
            }
            if (!metal.is_cuda and @import("builtin").os.tag != .ios and self.knobs.q4_verify_mma and op_i + 3 <= head) {
                const ov_blocks = if (embed_override != null and !embed_override_done) blk: {
                    const hook = self.program.embed_hook orelse self.program.traces[0];
                    break :blk hook.after_op >= op_i and hook.after_op < op_i + 3;
                } else false;
                if (!ov_blocks) {
                    if (try self.tryEncodeTreeAddNorm(op_i, T)) {
                        self.prep_key = null;
                        self.x2_key = null;
                        self.nax_x_key = null;
                        op_i += 3;
                        continue;
                    }
                    if (try self.tryEncodeTreeSwiglu(op_i, T)) {
                        self.prep_key = null;
                        self.x2_key = null;
                        op_i += 3;
                        continue;
                    }
                }
            }
            try self.encode(op, 0, T);
            if (embed_override) |ov| {
                const hook = self.program.embed_hook orelse self.program.traces[0];
                if (!embed_override_done and hook.after_op == op_i) {
                    embed_override_done = true;
                    const v = hook.view;
                    const dst = self.words(v);
                    var sp: gpu.Params = .{
                        .rows = T,
                        .row0 = 0,
                        .x = 0,
                        .xs = ov.width,
                        .y = dst.off,
                        .ys = dst.stride,
                        .n = ov.width,
                        .flags = gpu.flag_round_out,
                    };
                    try gpu.dispatch(self.ctx, "mk_scatter_embeds", &.{ self.arena, ov.buffer, ov.row_map }, &sp, @as(usize, T) * ov.width, 256);
                    self.nax_x_key = null;
                }
            }
            op_i += 1;
        }

        // Run embedding_norm on ALL T rows (skip full T x V lm_head and argmax).
        self.prep_key = null;
        self.x2_key = null;
        self.nax_x_key = null;
        try self.encode(norm_op, 0, T);

        const norm_v = self.words(norm_out);
        var code_meta_buf: ?metal.Buffer = null;
        defer if (code_meta_buf) |b| b.deinit();
        var code_out_buf: ?metal.Buffer = null;
        defer if (code_out_buf) |b| b.deinit();
        if (total_opts > 0) {
            const n_opts: u32 = @intCast(total_opts);
            const meta_buf = try self.ctx.alloc(@as(usize, n_opts) * 2);
            code_meta_buf = meta_buf;
            const out_buf = try self.ctx.alloc(@as(usize, n_opts));
            code_out_buf = out_buf;
            if (metal.is_cuda) {
                const tmp = try self.gpa.alloc(u32, @as(usize, n_opts) * 2);
                defer self.gpa.free(tmp);
                var cursor: usize = 0;
                for (code_slot_pos, code_opt_offsets, code_opt_counts) |sp, off, cnt| {
                    for (code_opt_ids[off..][0..cnt]) |oid| {
                        tmp[cursor * 2 + 0] = sp;
                        tmp[cursor * 2 + 1] = oid;
                        cursor += 1;
                    }
                }
                try meta_buf.upload(self.ctx, 0, std.mem.sliceAsBytes(tmp));
            } else {
                const dst = meta_buf.structs(u32);
                var cursor: usize = 0;
                for (code_slot_pos, code_opt_offsets, code_opt_counts) |sp, off, cnt| {
                    for (code_opt_ids[off..][0..cnt]) |oid| {
                        dst[cursor * 2 + 0] = sp;
                        dst[cursor * 2 + 1] = oid;
                        cursor += 1;
                    }
                }
            }
            var cp: gpu.Params = .{
                .x = norm_v.off,
                .xs = norm_v.stride,
                .n = H,
                .m = n_opts,
            };
            quantParams(&cp, embed_w);
            const qb = quantBuffers(embed_w);
            const threads = ((@as(usize, n_opts) + 3) / 4) * 128;
            try gpu.dispatch(self.ctx, "mk_d1_code_slot_logits", &.{ qb[0], qb[1], qb[2], self.arena, meta_buf, out_buf }, &cp, threads, 128);
        }

        var ptr_qpos_buf: ?metal.Buffer = null;
        defer if (ptr_qpos_buf) |b| b.deinit();
        var ptr_out_buf: ?metal.Buffer = null;
        defer if (ptr_out_buf) |b| b.deinit();
        if (ptr_query_pos.len > 0 and ptr_state_len > 0) {
            const n_ptr: u32 = @intCast(total_ptr);
            const qpos_buf = try self.ctx.alloc(ptr_query_pos.len);
            ptr_qpos_buf = qpos_buf;
            const out_buf = try self.ctx.alloc(@as(usize, n_ptr));
            ptr_out_buf = out_buf;
            if (metal.is_cuda) {
                try qpos_buf.upload(self.ctx, 0, std.mem.sliceAsBytes(ptr_query_pos));
            } else {
                @memcpy(qpos_buf.structs(u32)[0..ptr_query_pos.len], ptr_query_pos);
            }
            var pp: gpu.Params = .{
                .x = norm_v.off,
                .xs = norm_v.stride,
                .n = H,
                .m = @intCast(ptr_query_pos.len),
                .pad_r = ptr_state_len,
                .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(H))),
            };
            const threads = ((@as(usize, n_ptr) + 3) / 4) * 128;
            try gpu.dispatch(self.ctx, "mk_d1_pointer_logits", &.{ self.arena, qpos_buf, out_buf }, &pp, threads, 128);
        }

        try self.ctx.finish();
        if (code_out_buf) |b| {
            if (metal.is_cuda) {
                try b.download(self.ctx, 0, std.mem.sliceAsBytes(out_code_logits));
            } else {
                @memcpy(out_code_logits, b.floats()[0..out_code_logits.len]);
            }
        }
        if (ptr_out_buf) |b| {
            if (metal.is_cuda) {
                try b.download(self.ctx, 0, std.mem.sliceAsBytes(out_ptr_logits));
            } else {
                @memcpy(out_ptr_logits, b.floats()[0..out_ptr_logits.len]);
            }
        }
        self.out_first = 0;
        self.out_end = 0;
    }

    pub fn supportsD1Prefix(self: *const Engine) bool {
        if (@import("builtin").os.tag == .ios) return false;
        if (self.slots > 1) return false;
        for (self.program.states) |s| {
            if (s.kind == .recurrent) return false;
        }
        if (self.lsa_layers) |layers| {
            for (layers) |lf| {
                if (lf != null) return false;
            }
        }
        if (self.relative_half != null) return false;
        for (self.program.ops) |op| switch (op) {
            .gated_delta_net,
            .inkling_short_conv,
            .inkling_dynamic_conv,
            .ple_hash,
            .ple_gate_conv,
            .ple_gather_cuda,
            .qsa_attention,
            .relative_attention,
            => return false,
            .attention => |att| if (att.qsa != null) return false,
            .conv => |c| if (c.dilation != 1) return false,
            else => {},
        };
        return true;
    }

    pub fn forwardD1Prefix(
        self: *Engine,
        prefix_tokens: []const u32,
        state_len: u32,
        min_total_cap: u32,
        embed_override: ?*const EmbedOverride,
        capture_state_norm_h: bool,
    ) !D1PrefixSnapshot {
        if (@import("builtin").os.tag == .ios) return error.UnsupportedOnIos;
        if (self.failed) return error.EngineNeedsReset;
        if (!self.supportsD1Prefix()) return error.UnsupportedD1PrefixModel;
        if (prefix_tokens.len == 0 or prefix_tokens.len > self.batch) return error.InvalidBatchLength;
        const T_pre: u32 = @intCast(prefix_tokens.len);
        if (T_pre > self.context) return error.ContextExhausted;
        for (prefix_tokens) |t| if (t >= self.program.meta.vocab) return error.InvalidToken;
        if (state_len != 0 and state_len != T_pre) return error.InvalidD1PrefixMode;
        if (embed_override) |ov| {
            const hook = self.program.embed_hook orelse if (self.program.traces.len > 0) self.program.traces[0] else return error.MissingEmbedTrace;
            if (ov.width != hook.view.width) return error.InvalidEmbedOverrideWidth;
            if (ov.row_map.len < @as(usize, T_pre) * @sizeOf(i32)) return error.InvalidEmbedOverrideMap;
        }
        const head = self.program.head_start;
        if (head + 1 >= self.program.ops.len) return error.InvalidD1Program;
        const norm_op = self.program.ops[head];
        const lm_op = self.program.ops[head + 1];
        if (norm_op != .rmsnorm or lm_op != .linear) return error.InvalidD1Program;
        const norm_out = norm_op.rmsnorm.out;
        const H = norm_out.width;
        if (H == 0 or lm_op.linear.x.width != H) return error.InvalidD1Program;

        self.tree_valid = false;
        errdefer {
            _ = self.ctx.finish() catch {};
            self.failed = true;
            self.d1_prefix_gen +%= 1;
        }
        if (self.d2_ahead != null) try self.d2Release();
        self.d2_last = null;
        if (metal.is_cuda) self.ctx.clearSlotMode();
        self.d1_prefix_gen +%= 1;

        self.position = 0;
        try self.ensureSequenceCapacity(@min(self.context, @max(T_pre, min_total_cap)));

        const prev_nano_flags = self.ctx.nano_dispatch_flags;
        self.ctx.nano_dispatch_flags = null;
        self.d1_mask = .{ .state_len = state_len, .question_ids = null };
        self.d1_delta_active = false;
        self.embed_override = embed_override;
        self.cur_T = T_pre;
        self.cur_out_first = 0;
        self.cur_traced = false;
        if (self.lsa_slot_valid) |sv| @memset(sv, null);
        self.prep_key = null;
        self.x2_key = null;
        self.nax_x_key = null;
        self.expert_routes = null;
        self.expert_up_bf16 = null;
        self.bias16 = null;
        self.inline_bias = null;
        self.force_barrier = false;
        self.moe_group_ready = null;
        self.moe_prefill64_active = false;
        self.moe_down_deferred = null;
        self.moe_defer_reduce = false;
        self.m1_sh_down_defer = null;
        self.m1_sh_glu_defer = null;
        self.m1_sh_route_defer = null;
        self.m1_sh_already_combined = false;
        self.m1_skip_shared_gate_add = false;
        self.m1_skip_gdn_norm_gate = false;
        defer {
            self.ctx.nano_dispatch_flags = prev_nano_flags;
            self.d1_mask = null;
            self.d1_delta_active = false;
            self.embed_override = null;
            self.prep_key = null;
            self.x2_key = null;
            self.nax_x_key = null;
            self.m1_sh_down_defer = null;
            self.m1_sh_glu_defer = null;
            self.m1_sh_route_defer = null;
            self.m1_sh_already_combined = false;
            self.m1_skip_shared_gate_add = false;
            self.m1_skip_gdn_norm_gate = false;
        }

        const tok = self.words(self.program.tokens);
        if (metal.is_cuda) {
            try self.ctx.uploadTokens(self.arena, tok.off, tok.stride, prefix_tokens);
        } else {
            const words_ = self.arena.structs(u32);
            for (prefix_tokens, 0..) |t, i| words_[tok.off + i * tok.stride] = t;
        }

        var embed_override_done = false;
        var op_i: usize = 0;
        while (op_i < head) {
            const op = self.program.ops[op_i];
            if (op != .linear) {
                self.prep_key = null;
                self.x2_key = null;
                self.nax_x_key = null;
            }
            if (!metal.is_cuda and @import("builtin").os.tag != .ios and self.knobs.q4_verify_mma and op_i + 3 <= head) {
                const ov_blocks = if (embed_override != null and !embed_override_done) blk: {
                    const hook = self.program.embed_hook orelse self.program.traces[0];
                    break :blk hook.after_op >= op_i and hook.after_op < op_i + 3;
                } else false;
                if (!ov_blocks) {
                    if (try self.tryEncodeTreeAddNorm(op_i, T_pre)) {
                        self.prep_key = null;
                        self.x2_key = null;
                        self.nax_x_key = null;
                        op_i += 3;
                        continue;
                    }
                    if (try self.tryEncodeTreeSwiglu(op_i, T_pre)) {
                        self.prep_key = null;
                        self.x2_key = null;
                        self.nax_x_key = null;
                        op_i += 3;
                        continue;
                    }
                }
            }
            try self.encode(op, 0, T_pre);
            if (embed_override) |ov| {
                const hook = self.program.embed_hook orelse self.program.traces[0];
                if (!embed_override_done and hook.after_op == op_i) {
                    embed_override_done = true;
                    const v = hook.view;
                    const dst = self.words(v);
                    var sp: gpu.Params = .{
                        .rows = T_pre,
                        .row0 = 0,
                        .x = 0,
                        .xs = ov.width,
                        .y = dst.off,
                        .ys = dst.stride,
                        .n = ov.width,
                        .flags = gpu.flag_round_out,
                    };
                    try gpu.dispatch(self.ctx, "mk_scatter_embeds", &.{ self.arena, ov.buffer, ov.row_map }, &sp, @as(usize, T_pre) * ov.width, 256);
                    self.nax_x_key = null;
                }
            }
            op_i += 1;
        }

        var norm_buf: ?metal.Buffer = null;
        errdefer if (norm_buf) |b| {
            _ = self.ctx.finish() catch {};
            b.deinit();
        };
        if (capture_state_norm_h) {
            self.prep_key = null;
            self.x2_key = null;
            self.nax_x_key = null;
            try self.encode(norm_op, 0, T_pre);
            const norm_v = self.words(norm_out);
            const nb = try self.ctx.alloc(@as(usize, T_pre) * H);
            norm_buf = nb;
            var cp: gpu.Params = .{
                .x = norm_v.off,
                .xs = norm_v.stride,
                .y = 0,
                .ys = H,
                .n = H,
                .rows = T_pre,
                .row0 = 0,
                .pos = 0,
            };
            try gpu.dispatch(self.ctx, "mk_copy_slot", &.{ self.arena, nb }, &cp, @as(usize, T_pre) * H, 256);
        }

        try self.ctx.finish();

        var ring_list: std.ArrayList(D1PrefixSnapshot.RingTail) = .empty;
        errdefer {
            for (ring_list.items) |rt| self.gpa.free(rt.data);
            ring_list.deinit(self.gpa);
        }
        for (self.program.states, 0..) |s, st_i| {
            if (s.kind != .ring or self.caches[st_i] == null) continue;
            var max_keep: u32 = s.horizon;
            for (self.program.ops) |op| switch (op) {
                .conv => |c| if (c.src == st_i and c.taps > 1) {
                    max_keep = @max(max_keep, c.taps - 1);
                },
                .attention => |att| if ((att.keys == st_i or att.values == st_i) and att.window > 1) {
                    max_keep = @max(max_keep, att.window - 1);
                },
                else => {},
            };
            const cap = if (metal.is_cuda) self.slot_caps[st_i] else self.stateCapacity(@intCast(st_i));
            const keep: u32 = @min(@min(T_pre, max_keep), cap);
            if (keep == 0 or s.width == 0) continue;
            const start_pos: u32 = T_pre - keep;
            const data = try self.gpa.alloc(f32, @as(usize, keep) * s.width);
            var data_owned = true;
            errdefer if (data_owned) self.gpa.free(data);
            const cache = self.caches[st_i].?;
            const row_bytes: usize = @as(usize, s.width) * @sizeOf(f32);
            for (0..keep) |k| {
                const q = start_pos + @as(u32, @intCast(k));
                const slot: usize = q % cap;
                const dst_row = data[k * @as(usize, s.width) ..][0..s.width];
                if (metal.is_cuda) {
                    try cache.download(self.ctx, slot * row_bytes, std.mem.sliceAsBytes(dst_row));
                } else {
                    @memcpy(dst_row, cache.floats()[slot * @as(usize, s.width) ..][0..s.width]);
                }
            }
            try ring_list.append(self.gpa, .{
                .state_id = st_i,
                .cap = cap,
                .width = s.width,
                .start_pos = start_pos,
                .rows = keep,
                .data = data,
            });
            data_owned = false;
        }
        const rings = try ring_list.toOwnedSlice(self.gpa);
        const out_norm_buf = norm_buf;
        norm_buf = null;

        self.position = T_pre;
        self.out_first = 0;
        self.out_end = 0;
        self.cur_T = T_pre;
        self.cur_out_first = 0;
        self.cur_traced = false;

        return .{
            .gpa = self.gpa,
            .generation = self.d1_prefix_gen,
            .prefix_len = T_pre,
            .state_len = state_len,
            .norm_width = H,
            .rings = rings,
            .state_norm_h = out_norm_buf,
        };
    }

    pub fn forwardD1Delta(
        self: *Engine,
        snapshot: *const D1PrefixSnapshot,
        delta_tokens: []const u32,
        code_slot_pos: []const u32,
        code_opt_ids: []const u32,
        code_opt_offsets: []const u32,
        code_opt_counts: []const u32,
        ptr_query_pos: []const u32,
        ptr_state_len: u32,
        out_code_logits: []f32,
        out_ptr_logits: []f32,
    ) !void {
        if (@import("builtin").os.tag == .ios) return error.UnsupportedOnIos;
        if (self.failed) return error.EngineNeedsReset;
        if (snapshot.generation != self.d1_prefix_gen) return error.StaleD1PrefixSnapshot;
        if (delta_tokens.len == 0 or delta_tokens.len > self.batch) return error.InvalidBatchLength;
        const delta_len: u32 = @intCast(delta_tokens.len);
        const total_len_u64: u64 = @as(u64, snapshot.prefix_len) + delta_len;
        if (total_len_u64 > self.context) return error.ContextExhausted;
        const total_len: u32 = @intCast(total_len_u64);
        for (delta_tokens) |t| if (t >= self.program.meta.vocab) return error.InvalidToken;
        for (self.program.ops) |op| switch (op) {
            .conv => |c| if (c.taps > 1 and self.program.states[c.src].kind == .ring) {
                const cap = if (metal.is_cuda) self.slot_caps[c.src] else self.stateCapacity(c.src);
                const keep_conv: u64 = @min(@as(u64, snapshot.prefix_len), @as(u64, c.taps - 1));
                if (@as(u64, delta_len) + keep_conv > @as(u64, cap)) return error.InvalidConvCapacity;
            },
            .attention => |att| if (att.window > 1) {
                inline for (.{ att.keys, att.values }) |st_id| {
                    if (self.program.states[st_id].kind == .ring) {
                        const cap = if (metal.is_cuda) self.slot_caps[st_id] else self.stateCapacity(st_id);
                        const keep_win: u64 = @min(@as(u64, snapshot.prefix_len), @as(u64, att.window - 1));
                        if (@as(u64, delta_len) + keep_win > @as(u64, cap)) return error.InvalidWindowCapacity;
                    }
                }
            },
            else => {},
        };
        if (code_slot_pos.len != code_opt_offsets.len or code_opt_offsets.len != code_opt_counts.len) {
            return error.InvalidCodeSlots;
        }
        var total_opts: u64 = 0;
        for (code_slot_pos, code_opt_offsets, code_opt_counts) |sp, off, cnt| {
            if (sp < snapshot.prefix_len or sp >= total_len) return error.InvalidCodeSlotPos;
            if (@as(u64, off) + cnt > code_opt_ids.len) return error.InvalidCodeOptRange;
            for (code_opt_ids[off..][0..cnt]) |oid| {
                if (oid >= self.program.meta.vocab) return error.InvalidCodeOptId;
            }
            total_opts += cnt;
        }
        if (total_opts != out_code_logits.len or total_opts > std.math.maxInt(u32)) {
            return error.InvalidCodeLogitsLen;
        }
        if (ptr_state_len > snapshot.prefix_len) return error.InvalidPtrStateLen;
        for (ptr_query_pos) |qp| {
            if (qp < snapshot.prefix_len or qp >= total_len) return error.InvalidPtrQueryPos;
        }
        const total_ptr: u64 = @as(u64, ptr_query_pos.len) * ptr_state_len;
        if (total_ptr != out_ptr_logits.len or total_ptr > std.math.maxInt(u32)) {
            return error.InvalidPtrLogitsLen;
        }
        if (ptr_query_pos.len > 0 and ptr_state_len > 0 and snapshot.state_norm_h == null) {
            return error.MissingPrefixStateNorm;
        }
        const head = self.program.head_start;
        if (head + 1 >= self.program.ops.len) return error.InvalidD1Program;
        const norm_op = self.program.ops[head];
        const lm_op = self.program.ops[head + 1];
        if (norm_op != .rmsnorm or lm_op != .linear) return error.InvalidD1Program;
        const norm_out = norm_op.rmsnorm.out;
        const H = norm_out.width;
        if (H == 0 or lm_op.linear.x.width != H) return error.InvalidD1Program;
        if (ptr_query_pos.len > 0 and ptr_state_len > 0 and snapshot.norm_width != H) return error.InvalidD1Program;
        const embed_w = self.bound[lm_op.linear.w];

        self.tree_valid = false;
        errdefer {
            _ = self.ctx.finish() catch {};
            self.failed = true;
            self.d1_prefix_gen +%= 1;
        }
        if (self.d2_ahead != null) try self.d2Release();
        self.d2_last = null;
        if (metal.is_cuda) self.ctx.clearSlotMode();
        self.position = snapshot.prefix_len;
        try self.ensureSequenceCapacity(total_len);

        for (snapshot.rings) |rt| {
            const cache = self.caches[rt.state_id] orelse return error.MissingBackingCache;
            const row_bytes: usize = @as(usize, rt.width) * @sizeOf(f32);
            for (0..rt.rows) |k| {
                const slot: usize = (@as(usize, rt.start_pos) + k) % @as(usize, rt.cap);
                const src_row = rt.data[k * @as(usize, rt.width) ..][0..rt.width];
                if (metal.is_cuda) {
                    try cache.upload(self.ctx, slot * row_bytes, std.mem.sliceAsBytes(src_row));
                } else {
                    @memcpy(cache.floats()[slot * @as(usize, rt.width) ..][0..rt.width], src_row);
                }
            }
        }

        const prev_nano_flags = self.ctx.nano_dispatch_flags;
        self.ctx.nano_dispatch_flags = null;
        self.d1_mask = null;
        self.d1_delta_active = true;
        self.embed_override = null;
        self.position = snapshot.prefix_len;
        self.cur_T = delta_len;
        self.cur_out_first = 0;
        self.cur_traced = false;
        if (self.lsa_slot_valid) |sv| @memset(sv, null);
        self.prep_key = null;
        self.x2_key = null;
        self.nax_x_key = null;
        self.expert_routes = null;
        self.expert_up_bf16 = null;
        self.bias16 = null;
        self.inline_bias = null;
        self.force_barrier = false;
        self.moe_group_ready = null;
        self.moe_prefill64_active = false;
        self.moe_down_deferred = null;
        self.moe_defer_reduce = false;
        self.m1_sh_down_defer = null;
        self.m1_sh_glu_defer = null;
        self.m1_sh_route_defer = null;
        self.m1_sh_already_combined = false;
        self.m1_skip_shared_gate_add = false;
        self.m1_skip_gdn_norm_gate = false;
        defer {
            self.ctx.nano_dispatch_flags = prev_nano_flags;
            self.d1_mask = null;
            self.d1_delta_active = false;
            self.embed_override = null;
            self.position = snapshot.prefix_len;
            self.prep_key = null;
            self.x2_key = null;
            self.nax_x_key = null;
            self.m1_sh_down_defer = null;
            self.m1_sh_glu_defer = null;
            self.m1_sh_route_defer = null;
            self.m1_sh_already_combined = false;
            self.m1_skip_shared_gate_add = false;
            self.m1_skip_gdn_norm_gate = false;
        }

        const tok = self.words(self.program.tokens);
        if (metal.is_cuda) {
            try self.ctx.uploadTokens(self.arena, tok.off, tok.stride, delta_tokens);
        } else {
            const words_ = self.arena.structs(u32);
            for (delta_tokens, 0..) |t, i| words_[tok.off + i * tok.stride] = t;
        }

        var op_i: usize = 0;
        while (op_i < head) {
            const op = self.program.ops[op_i];
            if (op != .linear) {
                self.prep_key = null;
                self.x2_key = null;
                self.nax_x_key = null;
            }
            if (!metal.is_cuda and @import("builtin").os.tag != .ios and self.knobs.q4_verify_mma and op_i + 3 <= head) {
                if (try self.tryEncodeTreeAddNorm(op_i, delta_len)) {
                    self.prep_key = null;
                    self.x2_key = null;
                    self.nax_x_key = null;
                    op_i += 3;
                    continue;
                }
                if (try self.tryEncodeTreeSwiglu(op_i, delta_len)) {
                    self.prep_key = null;
                    self.x2_key = null;
                    self.nax_x_key = null;
                    op_i += 3;
                    continue;
                }
            }
            try self.encode(op, 0, delta_len);
            op_i += 1;
        }

        self.prep_key = null;
        self.x2_key = null;
        self.nax_x_key = null;
        try self.encode(norm_op, 0, delta_len);

        const norm_v = self.words(norm_out);
        var code_meta_buf: ?metal.Buffer = null;
        defer if (code_meta_buf) |b| b.deinit();
        var code_out_buf: ?metal.Buffer = null;
        defer if (code_out_buf) |b| b.deinit();
        if (total_opts > 0) {
            const n_opts: u32 = @intCast(total_opts);
            const meta_buf = try self.ctx.alloc(@as(usize, n_opts) * 2);
            code_meta_buf = meta_buf;
            const out_buf = try self.ctx.alloc(@as(usize, n_opts));
            code_out_buf = out_buf;
            if (metal.is_cuda) {
                const tmp = try self.gpa.alloc(u32, @as(usize, n_opts) * 2);
                defer self.gpa.free(tmp);
                var cursor: usize = 0;
                for (code_slot_pos, code_opt_offsets, code_opt_counts) |sp, off, cnt| {
                    const local_pos = sp - snapshot.prefix_len;
                    for (code_opt_ids[off..][0..cnt]) |oid| {
                        tmp[cursor * 2 + 0] = local_pos;
                        tmp[cursor * 2 + 1] = oid;
                        cursor += 1;
                    }
                }
                try meta_buf.upload(self.ctx, 0, std.mem.sliceAsBytes(tmp));
            } else {
                const dst = meta_buf.structs(u32);
                var cursor: usize = 0;
                for (code_slot_pos, code_opt_offsets, code_opt_counts) |sp, off, cnt| {
                    const local_pos = sp - snapshot.prefix_len;
                    for (code_opt_ids[off..][0..cnt]) |oid| {
                        dst[cursor * 2 + 0] = local_pos;
                        dst[cursor * 2 + 1] = oid;
                        cursor += 1;
                    }
                }
            }
            var cp: gpu.Params = .{
                .x = norm_v.off,
                .xs = norm_v.stride,
                .n = H,
                .m = n_opts,
            };
            quantParams(&cp, embed_w);
            const qb = quantBuffers(embed_w);
            const threads = ((@as(usize, n_opts) + 3) / 4) * 128;
            try gpu.dispatch(self.ctx, "mk_d1_code_slot_logits", &.{ qb[0], qb[1], qb[2], self.arena, meta_buf, out_buf }, &cp, threads, 128);
        }

        var ptr_qpos_buf: ?metal.Buffer = null;
        defer if (ptr_qpos_buf) |b| b.deinit();
        var ptr_out_buf: ?metal.Buffer = null;
        defer if (ptr_out_buf) |b| b.deinit();
        errdefer _ = self.ctx.finish() catch {};
        if (ptr_query_pos.len > 0 and ptr_state_len > 0) {
            const n_ptr: u32 = @intCast(total_ptr);
            const qpos_buf = try self.ctx.alloc(ptr_query_pos.len);
            ptr_qpos_buf = qpos_buf;
            const out_buf = try self.ctx.alloc(@as(usize, n_ptr));
            ptr_out_buf = out_buf;
            if (metal.is_cuda) {
                const tmp = try self.gpa.alloc(u32, ptr_query_pos.len);
                defer self.gpa.free(tmp);
                for (ptr_query_pos, tmp) |qp, *dst| dst.* = qp - snapshot.prefix_len;
                try qpos_buf.upload(self.ctx, 0, std.mem.sliceAsBytes(tmp));
            } else {
                const dst = qpos_buf.structs(u32);
                for (ptr_query_pos, 0..) |qp, i| dst[i] = qp - snapshot.prefix_len;
            }
            var pp: gpu.Params = .{
                .x = norm_v.off,
                .xs = norm_v.stride,
                .y = 0,
                .ys = H,
                .n = H,
                .m = @intCast(ptr_query_pos.len),
                .pad_r = ptr_state_len,
                .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(H))),
            };
            const threads = ((@as(usize, n_ptr) + 3) / 4) * 128;
            try gpu.dispatch(self.ctx, "mk_d1_pointer_logits_split", &.{ self.arena, snapshot.state_norm_h.?, qpos_buf, out_buf }, &pp, threads, 128);
        }

        try self.ctx.finish();
        if (code_out_buf) |b| {
            if (metal.is_cuda) {
                try b.download(self.ctx, 0, std.mem.sliceAsBytes(out_code_logits));
            } else {
                @memcpy(out_code_logits, b.floats()[0..out_code_logits.len]);
            }
        }
        if (ptr_out_buf) |b| {
            if (metal.is_cuda) {
                try b.download(self.ctx, 0, std.mem.sliceAsBytes(out_ptr_logits));
            } else {
                @memcpy(out_ptr_logits, b.floats()[0..out_ptr_logits.len]);
            }
        }
        self.out_first = 0;
        self.out_end = 0;
    }

    /// Dynamic Tree-DFlash2 verification forward over `M = 1 + spec.nodes` tokens (`M <= 32`).
    /// Runs every op via `encode` directly with no fusion/head_trim/tail_trim so every tree row
    /// `0..M-1` receives logits and argmax. Leaves `self.position = self.tree_pos0` so a subsequent
    /// `commitTreePath` advances it to `tree_pos0 + kept`.
    pub fn supportsTree(self: *const Engine) bool {
        if (@import("builtin").os.tag == .ios) return false;
        if (self.slots > 1) return false;
        const mt = self.program.meta.model_type;
        if (std.mem.eql(u8, mt, "lfm2") or
            std.mem.eql(u8, mt, "qwen3_5") or
            std.mem.eql(u8, mt, "qwen3_5_text")) return false;
        for (self.program.states) |st| {
            if (st.kind == .recurrent) return false;
        }
        if (self.lsa_layers) |layers| {
            for (layers) |lf| {
                if (lf != null) return false;
            }
        }
        for (self.program.ops) |op| switch (op) {
            .gated_delta_net,
            .inkling_short_conv,
            .inkling_dynamic_conv,
            .ple_hash,
            .ple_gate_conv,
            .ple_gather_cuda,
            .qsa_attention,
            .relative_attention,
            => return false,
            .attention => |att| if (att.qsa != null) return false,
            .conv => |c| if (c.dilation != 1) return false,
            else => {},
        };
        return true;
    }

    pub fn forwardTree(
        self: *Engine,
        tokens: []const u32,
        spec: TreeVerifySpec,
        trace: ?Trace,
        wait_finish: bool,
    ) !void {
        self.d1_prefix_gen +%= 1;
        if (@import("builtin").os.tag == .ios) return error.UnsupportedOnIos;
        if (metal.is_cuda) {
            self.ctx.setTargetQuant(self.target_quant);
            self.ctx.setKvDtype(self.kv_dtype);
        }
        if (self.failed) return error.EngineNeedsReset;
        self.tree_valid = false;
        if (!self.supportsTree()) return error.UnsupportedTreeModel;
        if (tokens.len != @as(usize, 1) + spec.nodes) return error.InvalidTreeSize;
        if (tokens.len > 32 or tokens.len > self.batch) return error.InvalidBatchLength;
        const M: u32 = @intCast(tokens.len);
        for (self.program.ops) |op| switch (op) {
            .conv => |c| {
                const cap = if (metal.is_cuda) self.slot_caps[c.src] else self.stateCapacity(c.src);
                if (cap < M) return error.InvalidConvCapacity;
            },
            else => {},
        };
        if (@as(u64, self.position) + M > self.context) return error.ContextExhausted;
        const need_meta_bytes = @as(usize, M) * @sizeOf(u32);
        if (spec.parent.len < need_meta_bytes or spec.depth.len < need_meta_bytes or spec.anc_mask.len < need_meta_bytes) {
            return error.InvalidTreeMetadata;
        }
        for (tokens) |t| if (t >= self.program.meta.vocab) return error.InvalidToken;
        if (trace) |t| if (t.data.len < self.program.traces.len * @as(usize, M) * t.width) return error.TraceTooSmall;
        if (self.capture) |cap| {
            if (cap.rows == 0 or @as(u64, cap.row0) + cap.rows > M) return error.InvalidCaptureRange;
            if (trace != null) return error.CaptureWithTraceUnsupported;
            if (cap.stream_count == 0) return error.InvalidCaptureWidth;
            for (cap.trace_indices) |ti| {
                if (ti >= self.program.traces.len) return error.InvalidTrace;
                if (self.program.traces[ti].view.width != cap.width * cap.stream_count) return error.InvalidCaptureWidth;
            }
            if (cap.include_final_norm) {
                const dfn = self.program.draft_final_norm orelse return error.MissingDraftFinalNorm;
                if (dfn.view.width != cap.width * cap.stream_count) return error.InvalidCaptureWidth;
            }
            const cap_slots: u32 = @intCast(cap.trace_indices.len + @intFromBool(cap.include_final_norm));
            if (@as(u64, cap_slots) * cap.width > cap.stride) return error.InvalidCaptureStride;
            const end_row = std.math.add(u64, cap.dst_row0, cap.rows) catch return error.InvalidCaptureRange;
            const need_elems = std.math.mul(u64, end_row, cap.stride) catch return error.InvalidCaptureRange;
            const need_bytes = std.math.mul(u64, need_elems, @sizeOf(f32)) catch return error.InvalidCaptureRange;
            if (need_bytes > cap.dest.len) return error.InvalidCaptureRange;
        }

        // Lazily allocate tree conv scratch and path buffer.
        if (self.tree_conv_gated == null) {
            const gs = try self.gpa.alloc(?metal.Buffer, self.program.states.len);
            @memset(gs, null);
            self.tree_conv_gated = gs;
        }
        if (self.tree_conv_u_view == null) {
            const uv = try self.gpa.alloc(?ir.View, self.program.states.len);
            @memset(uv, null);
            self.tree_conv_u_view = uv;
        }
        if (self.tree_path_buf == null) {
            self.tree_path_buf = try self.ctx.alloc(32);
        }
        {
            const gs = self.tree_conv_gated.?;
            for (self.program.ops) |op| switch (op) {
                .conv => |c| {
                    if (gs[c.src] == null) {
                        const width = self.program.states[c.src].width;
                        gs[c.src] = try self.ctx.alloc(@as(usize, 32) * width);
                    }
                },
                else => {},
            };
        }

        errdefer self.failed = true;
        if (self.d2_ahead != null) try self.d2Release();
        if (self.gdn_tape_active) try self.flushGdnTape();
        self.d2_last = null;
        if (metal.is_cuda) self.ctx.clearSlotMode();
        try self.ensureSequenceCapacity(self.position + M);
        if (self.compact_logits and M > self.logits_cap) {
            const new_cap: u32 = @min(self.batch, @max(M, @max(self.logits_cap, 1) * 2));
            const lw = self.program.states[self.program.logits.state].width;
            const new_total = self.logits_base_words + (@as(usize, new_cap) * lw + 63) / 64 * 64;
            if (new_total > std.math.maxInt(u32)) return error.ArenaTooLarge;
            try self.d2Settle();
            const new_arena = try self.ctx.alloc(@max(new_total, 1));
            self.arena.deinit();
            self.arena = new_arena;
            self.logits_cap = new_cap;
            self.nax_x_key = null;
        }

        const prev_nano_flags = self.ctx.nano_dispatch_flags;
        self.ctx.nano_dispatch_flags = null;
        self.tree_pos0 = self.position;
        self.tree_spec = spec;
        self.cur_T = M;
        self.cur_out_first = 0;
        self.cur_traced = trace != null;
        if (self.lsa_slot_valid) |sv| @memset(sv, null);
        @memset(self.tree_conv_u_view.?, null);
        self.prep_key = null;
        self.x2_key = null;
        self.nax_x_key = null;
        self.tree_valid = false;
        self.d1_prefix_gen +%= 1;
        self.expert_routes = null;
        self.expert_up_bf16 = null;
        self.bias16 = null;
        self.inline_bias = null;
        self.force_barrier = false;
        self.moe_group_ready = null;
        self.moe_prefill64_active = false;
        self.moe_down_deferred = null;
        self.moe_defer_reduce = false;
        self.m1_sh_down_defer = null;
        self.m1_sh_glu_defer = null;
        self.m1_sh_route_defer = null;
        self.m1_sh_already_combined = false;
        self.m1_skip_shared_gate_add = false;
        self.m1_skip_gdn_norm_gate = false;
        self.nax_x_key = null;
        defer {
            self.ctx.nano_dispatch_flags = prev_nano_flags;
            self.tree_spec = null;
            self.position = self.tree_pos0;
            self.prep_key = null;
            self.x2_key = null;
            self.nax_x_key = null;
            if (self.tree_conv_u_view) |uv| @memset(uv, null);
            self.m1_sh_down_defer = null;
            self.m1_sh_glu_defer = null;
            self.m1_sh_route_defer = null;
            self.m1_sh_already_combined = false;
            self.m1_skip_shared_gate_add = false;
            self.m1_skip_gdn_norm_gate = false;
        }

        const tok = self.words(self.program.tokens);
        if (metal.is_cuda) {
            try self.ctx.uploadTokens(self.arena, tok.off, tok.stride, tokens);
        } else {
            const words_ = self.arena.structs(u32);
            for (tokens, 0..) |t, i| words_[tok.off + i * tok.stride] = t;
        }

        const before = self.ctx.stats();
        const t_begin = io.now() catch 0;
        var next_trace: usize = 0;
        var op_i: usize = 0;
        while (op_i < self.program.ops.len) {
            const op = self.program.ops[op_i];
            if (op != .linear) {
                self.prep_key = null;
                self.x2_key = null;
                self.nax_x_key = null;
            }
            if (!metal.is_cuda and @import("builtin").os.tag != .ios and trace == null) {
                if (try self.tryEncodeTreeAddNorm(op_i, M)) {
                    for (op_i..op_i + 3) |ci| try self.emitCaptureForOp(ci);
                    self.prep_key = null;
                    self.x2_key = null;
                    self.nax_x_key = null;
                    op_i += 3;
                    continue;
                }
                if (try self.tryEncodeTreeSwiglu(op_i, M)) {
                    for (op_i..op_i + 3) |ci| try self.emitCaptureForOp(ci);
                    self.prep_key = null;
                    self.x2_key = null;
                    op_i += 3;
                    continue;
                }
                if (try self.tryEncodeTreeGatedConv(op_i, M)) {
                    for (op_i..op_i + 4) |ci| try self.emitCaptureForOp(ci);
                    self.prep_key = null;
                    self.x2_key = null;
                    self.nax_x_key = null;
                    op_i += 4;
                    continue;
                }
                if (try self.tryEncodeTreeAttnPrep(op_i, M)) {
                    for (op_i..op_i + 6) |ci| try self.emitCaptureForOp(ci);
                    self.prep_key = null;
                    self.x2_key = null;
                    self.nax_x_key = null;
                    op_i += 6;
                    continue;
                }
                if (try self.tryEncodeTreeAttnGated(op_i, M)) {
                    for (op_i..op_i + 2) |ci| try self.emitCaptureForOp(ci);
                    self.prep_key = null;
                    self.x2_key = null;
                    self.nax_x_key = null;
                    op_i += 2;
                    continue;
                }
                if (try self.tryEncodeTreeMultiQkv(op_i, M)) |count| {
                    for (op_i..op_i + count) |ci| try self.emitCaptureForOp(ci);
                    self.prep_key = null;
                    self.x2_key = null;
                    op_i += count;
                    continue;
                }
            }
            try self.encode(op, 0, M);
            try self.emitCaptureForOp(op_i);
            if (trace) |t| while (next_trace < self.program.traces.len and self.program.traces[next_trace].after_op == op_i) : (next_trace += 1) {
                try self.ctx.finish();
                const v = self.program.traces[next_trace].view;
                const w = self.words(v);
                if (metal.is_cuda) {
                    for (0..M) |r| {
                        const dst = t.data[(next_trace * M + r) * t.width ..][0..v.width];
                        try self.arena.download(self.ctx, (@as(usize, w.off) + r * w.stride) * @sizeOf(f32), std.mem.sliceAsBytes(dst));
                    }
                } else {
                    const floats = self.arena.floats();
                    for (0..M) |r| {
                        const dst = t.data[(next_trace * M + r) * t.width ..][0..t.width];
                        @memcpy(dst[0..v.width], floats[w.off + r * w.stride ..][0..v.width]);
                    }
                }
            };
            op_i += 1;
        }

        const t_encoded = io.now() catch 0;
        if (wait_finish or trace != null) {
            try self.ctx.finish();
        } else {
            try gpu.flushAsync(self.ctx);
        }
        const t_done = io.now() catch 0;
        const after = self.ctx.stats();
        self.last = .{
            .dispatches = after.dispatches - before.dispatches,
            .submissions = after.submissions - before.submissions,
            .gpu_seconds = after.gpu_seconds - before.gpu_seconds,
            .encode_seconds = t_encoded - t_begin,
            .wait_seconds = t_done - t_encoded,
        };
        if (self.tap) |tap| tap.forwards += 1;
        self.out_first = 0;
        self.out_end = M;
        self.tree_valid = true;
    }

    fn emitCaptureForOp(self: *Engine, op_i: usize) !void {
        const cap = self.capture orelse return;
        for (cap.trace_indices, 0..) |ti, slot| {
            const tr = self.program.traces[ti];
            if (tr.after_op == op_i) {
                const w = self.words(tr.view);
                if (cap.stream_count > 1) {
                    var cp: gpu.Params = .{
                        .rows = cap.rows,
                        .row0 = cap.dst_row0,
                        .pos = cap.row0,
                        .x = w.off,
                        .xs = w.stride,
                        .y = @intCast(slot * cap.width),
                        .ys = cap.stride,
                        .n = cap.width,
                        .heads = cap.stream_count,
                    };
                    try gpu.dispatch(self.ctx, "mk_stream_mean_capture", &.{ self.arena, cap.dest }, &cp, @as(usize, cap.rows) * cap.width, 256);
                } else {
                    const vec4_ok = !metal.is_cuda and (tr.view.width % 4 == 0 and w.off % 4 == 0 and w.stride % 4 == 0 and (slot * cap.width) % 4 == 0 and cap.stride % 4 == 0);
                    const unit_n: u32 = if (vec4_ok) tr.view.width / 4 else tr.view.width;
                    var cp: gpu.Params = .{
                        .rows = cap.rows,
                        .row0 = cap.dst_row0,
                        .pos = cap.row0,
                        .x = w.off,
                        .xs = w.stride,
                        .y = @intCast(slot * cap.width),
                        .ys = cap.stride,
                        .n = unit_n,
                    };
                    try gpu.dispatch(self.ctx, if (vec4_ok) "mk_capture_vec4" else "mk_copy_slot", &.{ self.arena, cap.dest }, &cp, @as(usize, cap.rows) * unit_n, 256);
                }
            }
        }
        if (cap.include_final_norm) {
            const dfn = self.program.draft_final_norm.?;
            if (dfn.after_op == op_i) {
                const w = self.words(dfn.view);
                const slot = cap.trace_indices.len;
                const vec4_ok = !metal.is_cuda and (dfn.view.width % 4 == 0 and w.off % 4 == 0 and w.stride % 4 == 0 and (slot * cap.width) % 4 == 0 and cap.stride % 4 == 0);
                const unit_n: u32 = if (vec4_ok) dfn.view.width / 4 else dfn.view.width;
                var cp: gpu.Params = .{
                    .rows = cap.rows,
                    .row0 = cap.dst_row0,
                    .pos = cap.row0,
                    .x = w.off,
                    .xs = w.stride,
                    .y = @intCast(slot * cap.width),
                    .ys = cap.stride,
                    .n = unit_n,
                };
                try gpu.dispatch(self.ctx, if (vec4_ok) "mk_capture_vec4" else "mk_copy_slot", &.{ self.arena, cap.dest }, &cp, @as(usize, cap.rows) * unit_n, 256);
            }
        }
    }

    fn viewsEqual(a: ir.View, b: ir.View) bool {
        return a.state == b.state and a.col == b.col and a.width == b.width;
    }

    fn captureTouchesRange(self: *const Engine, lo: usize, hi: usize, st: ir.StateId) bool {
        const cap = self.capture orelse return false;
        for (cap.trace_indices) |ti| {
            const tr = self.program.traces[ti];
            if (tr.after_op >= lo and tr.after_op < hi and tr.view.state == st) return true;
        }
        if (cap.include_final_norm) {
            if (self.program.draft_final_norm) |dfn| {
                if (dfn.after_op >= lo and dfn.after_op < hi and dfn.view.state == st) return true;
            }
        }
        return false;
    }

    fn treeStateDead(self: *const Engine, start: usize, st: ir.StateId) bool {
        const state_w = self.program.states[st].width;
        for (self.program.ops[start..]) |op| switch (op) {
            .rmsnorm => |n| {
                if (n.x.state == st) return false;
                if (n.out.state == st and n.out.col == 0 and n.out.width == state_w) return true;
            },
            .linear => |l| {
                if (l.x.state == st) return false;
                if (l.out.state == st and l.out.col == 0 and l.out.width == state_w) return true;
            },
            .binary => |b| {
                if (b.a.state == st or b.b.state == st) return false;
                if (b.out.state == st and b.out.col == 0 and b.out.width == state_w) return true;
            },
            .store => |s| {
                if (s.src.state == st) return false;
            },
            .conv => |c| {
                if (c.out.state == st and c.out.col == 0 and c.out.width == state_w) return true;
            },
            .rope => |r| {
                if (r.x.state == st) return false;
            },
            .attention => |a| {
                if (a.q.state == st) return false;
                if (a.out.state == st and a.out.col == 0 and a.out.width == state_w) return true;
            },
            .argmax => |a| {
                if (a.x.state == st) return false;
                if (a.out.state == st and a.out.col == 0 and a.out.width == state_w) return true;
            },
            else => return false,
        };
        return true;
    }

    fn tryEncodeTreeAddNorm(self: *Engine, op_i: usize, rows: u32) !bool {
        const ops = self.program.ops;
        if (op_i + 2 >= ops.len or rows == 0) return false;
        const n1 = switch (ops[op_i]) {
            .rmsnorm => |x| x,
            else => return false,
        };
        const add = switch (ops[op_i + 1]) {
            .binary => |x| x,
            else => return false,
        };
        const n2 = switch (ops[op_i + 2]) {
            .rmsnorm => |x| x,
            else => return false,
        };
        if (n1.weight == null or n2.weight == null) return false;
        if (n1.group != 2048 or n2.group != 2048 or n1.x.width != 2048 or add.out.width != 2048 or n2.out.width != 2048) return false;
        if (n1.eps != n2.eps) return false;
        if (n1.add_one or n2.add_one or n1.per_channel or n2.per_channel or n1.per_group_weight or n2.per_group_weight) return false;
        if (n1.round_normalized != .none or n2.round_normalized != .none) return false;
        if (add.kind != .add or add.a_act != .identity or add.b_act != .identity or add.b_every != 1) return false;
        const post_left = viewsEqual(add.a, n1.out);
        const post_right = viewsEqual(add.b, n1.out);
        if (post_left == post_right) return false;
        const res_view = if (post_left) add.b else add.a;
        if (!viewsEqual(res_view, add.out) or !viewsEqual(n2.x, add.out)) return false;
        const post_st = n1.out.state;
        if (post_st == add.out.state or post_st == n2.out.state or post_st == n1.x.state) return false;
        if (self.captureTouchesRange(op_i, op_i + 3, post_st)) return false;
        if (self.captureTouchesRange(op_i, op_i + 2, n2.out.state)) return false;
        if (self.captureTouchesRange(op_i, op_i + 1, add.out.state)) return false;
        if (!self.treeStateDead(op_i + 3, post_st)) return false;

        const xv = self.words(n1.x);
        const rv = self.words(add.out);
        const ov = self.words(n2.out);
        if (xv.off % 4 != 0 or xv.stride % 4 != 0 or rv.off % 4 != 0 or rv.stride % 4 != 0 or ov.off % 4 != 0 or ov.stride % 4 != 0) return false;

        const w1 = self.bound[n1.weight.?];
        const w2 = self.bound[n2.weight.?];
        if (w1.quant != null or w2.quant != null or !w1.tensor.dtype.isFloat() or !w2.tensor.dtype.isFloat()) return false;
        var p: gpu.Params = .{
            .rows = rows,
            .row0 = 0,
            .x = xv.off,
            .xs = xv.stride,
            .y = rv.off,
            .ys = rv.stride,
            .z = ov.off,
            .zs = ov.stride,
            .n = 2048,
            .eps = n1.eps,
            .w = w1.tensor.offset,
            .dtype = @backingInt(w1.tensor.dtype),
            .s = w2.tensor.offset,
            .sdtype = @backingInt(w2.tensor.dtype),
        };
        try gpu.dispatch(self.ctx, "mk_lfm3_tree_add_norm", &.{ w1.buffer, w2.buffer, self.arena }, &p, @as(usize, rows) * 256, 256);
        return true;
    }

    fn viewsOverlap(a: ir.View, b: ir.View) bool {
        return a.state == b.state and a.col < b.col + b.width and b.col < a.col + a.width;
    }

    fn ensureFp16Weights(self: *Engine) !bool {
        if (self.fp16_w_tried) return self.fp16_w_buf != null;
        self.fp16_w_tried = true;
        if (!self.fp16_w_allowed or self.bound.len == 0) return false;

        const max_bytes: u64 = @as(u64, 9) * 512 * 1024 * 1024;
        const sentinel = std.math.maxInt(u64);
        const offs = try self.gpa.alloc(u64, self.bound.len);
        var offs_owned = true;
        errdefer if (offs_owned) self.gpa.free(offs);
        @memset(offs, sentinel);

        const UnpackEntry = struct { wid: ir.WeightId, n: u32, k: u32, byte_off: u64 };
        var entries: std.ArrayList(UnpackEntry) = .empty;
        defer entries.deinit(self.gpa);

        var total_bytes: u64 = 0;
        var overflow = false;
        for (self.program.ops) |op| switch (op) {
            .linear => |l| {
                if (offs[l.w] != sentinel) continue;
                const w = self.bound[l.w];
                const q = w.quant orelse continue;
                if (q.bits != 4 and q.bits != 8) continue;
                if (q.group_size != 32 and q.group_size != 64) continue;
                if ((q.scale_dtype != 1 and q.scale_dtype != 2) or (q.bias_dtype != 1 and q.bias_dtype != 2)) continue;
                const K = l.x.width;
                const N = l.out.width;
                if (K == 0 or N == 0 or K % q.group_size != 0) continue;
                if ((q.bits == 4 and K % 8 != 0) or (q.bits == 8 and K % 4 != 0)) continue;
                if ((w.tensor.offset & 3) != 0 or (q.scale_offset & 1) != 0 or (q.bias_offset & 1) != 0) continue;
                if (N > 32768 and q.bits != 8) continue;
                const aligned = (total_bytes + 63) & ~@as(u64, 63);
                const w_bytes = @as(u64, N) * @as(u64, K) * 2;
                if (aligned > max_bytes or w_bytes > max_bytes - aligned or (aligned / 2) > std.math.maxInt(u32)) {
                    overflow = true;
                    break;
                }
                offs[l.w] = aligned;
                try entries.append(self.gpa, .{ .wid = l.w, .n = N, .k = K, .byte_off = aligned });
                total_bytes = aligned + w_bytes;
            },
            else => {},
        };

        if (!overflow and total_bytes > 0 and entries.items.len > 0) {
            if (std.math.cast(usize, (total_bytes + 3) / 4)) |total_words| {
                const prev_flags = self.ctx.nano_dispatch_flags;
                self.ctx.nano_dispatch_flags = null;
                defer self.ctx.nano_dispatch_flags = prev_flags;
                self.force_barrier = true;
                try self.ctx.finish();
                const buf = self.ctx.alloc(total_words) catch {
                    self.gpa.free(offs);
                    offs_owned = false;
                    return false;
                };
                var buf_owned = true;
                errdefer if (buf_owned) {
                    self.ctx.finish() catch {};
                    buf.deinit();
                };
                for (entries.items) |ent| {
                    const w = self.bound[ent.wid];
                    const q = w.quant.?;
                    const qb = quantBuffers(w);
                    var up: gpu.Params = .{
                        .w = w.tensor.offset,
                        .s = q.scale_offset,
                        .b = q.bias_offset,
                        .y = @intCast(ent.byte_off / 2),
                        .m = ent.n,
                        .n = ent.k,
                        .group = q.group_size,
                        .sdtype = q.scale_dtype,
                        .bdtype = q.bias_dtype,
                    };
                    const is_q8 = q.bits == 8;
                    const kn: [:0]const u8 = if (is_q8) "mk_m4_unpack_q8_to_f16" else "mk_m4_unpack_q4_to_f16";
                    const threads: usize = @as(usize, ent.n) * (ent.k / (if (is_q8) @as(u32, 4) else 8));
                    try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], buf }, &up, threads, 256);
                }
                try self.ctx.finish();
                self.fp16_w_buf = buf;
                self.fp16_w_off = offs;
                buf_owned = false;
                offs_owned = false;
                return true;
            }
        }
        self.gpa.free(offs);
        offs_owned = false;
        return false;
    }

    fn ensureNaxX(self: *Engine, elems: usize) !metal.Buffer {
        if (self.nax_x_buf) |xb| {
            if (self.nax_x_elems >= elems) return xb;
        }
        const min_elems = @as(usize, 64) * @max(@as(usize, self.nax_max_k), 2048);
        const target_elems = @max(elems, min_elems);
        const need_words = @max((target_elems + 1) / 2, 1);
        const new_buf = try self.ctx.alloc(need_words);
        if (self.nax_x_buf) |old| {
            errdefer new_buf.deinit();
            try self.ctx.finish();
            old.deinit();
        }
        self.nax_x_buf = new_buf;
        self.nax_x_elems = need_words * 2;
        self.nax_x_key = null;
        return new_buf;
    }

    fn ensureNaxSk(self: *Engine, word_count: usize) !metal.Buffer {
        if (self.nax_sk_buf) |sb| {
            if (self.nax_sk_words >= word_count) return sb;
        }
        const need_words = @max(word_count, 4 * 16 * 2048);
        const new_buf = try self.ctx.alloc(need_words);
        if (self.nax_sk_buf) |old| {
            errdefer new_buf.deinit();
            try self.ctx.finish();
            old.deinit();
        }
        self.nax_sk_buf = new_buf;
        self.nax_sk_words = need_words;
        return new_buf;
    }

    fn castF16X(self: *Engine, x_view: ir.View, x_off: u32, xs: u32, row0: u32, rows: u32, k_dim: u32, pad_r: u32, round_in: bool) !metal.Buffer {
        const key: NaxXKey = .{
            .state = x_view.state,
            .col = x_view.col,
            .width = x_view.width,
            .row0 = row0,
            .rows = rows,
            .pad_r = pad_r,
            .round_in = round_in,
        };
        if (self.nax_x_key) |ck| {
            if (std.meta.eql(ck, key)) {
                if (self.nax_x_buf) |xb| return xb;
            }
        }
        const xb = try self.ensureNaxX(@as(usize, pad_r) * k_dim);
        var cp: gpu.Params = .{
            .rows = rows,
            .row0 = row0,
            .pad_r = pad_r,
            .x = x_off,
            .xs = xs,
            .n = k_dim,
            .flags = if (round_in) gpu.flag_round_bf16 else 0,
        };
        const threads = (@as(usize, pad_r) * k_dim + 3) / 4;
        try gpu.dispatch(self.ctx, "mk_m4_f32_to_f16", &.{ self.arena, xb }, &cp, threads, 256);
        self.nax_x_key = key;
        return xb;
    }

    fn tryEncodeTreeSwiglu(self: *Engine, op_i: usize, rows: u32) !bool {
        const ops = self.program.ops;
        if (op_i + 2 >= ops.len or rows < 2 or rows > 16) return false;
        const l0 = switch (ops[op_i]) {
            .linear => |x| x,
            else => return false,
        };
        const l1 = switch (ops[op_i + 1]) {
            .linear => |x| x,
            else => return false,
        };
        const b = switch (ops[op_i + 2]) {
            .binary => |x| x,
            else => return false,
        };
        if (l0.input_bf16 or l1.input_bf16) return false;
        if (b.kind != .mul or b.a_act != .silu or b.b_act != .identity or b.b_every != 1) return false;
        if (!viewsEqual(l0.x, l1.x) or l0.out.width != l1.out.width or l0.out.width != b.out.width or l0.out.width <= 1) return false;
        if (!viewsEqual(b.a, l0.out) or !viewsEqual(b.b, l1.out)) return false;
        if (l0.out.state == l1.out.state or l0.out.state == b.out.state or l1.out.state == b.out.state) return false;
        if (l0.out.state == l0.x.state or l1.out.state == l0.x.state or b.out.state == l0.x.state) return false;
        if (self.captureTouchesRange(op_i, op_i + 3, l0.out.state) or self.captureTouchesRange(op_i, op_i + 3, l1.out.state)) return false;
        if (self.captureTouchesRange(op_i, op_i + 2, b.out.state)) return false;
        if (!self.treeStateDead(op_i + 3, l0.out.state) or !self.treeStateDead(op_i + 3, l1.out.state)) return false;

        const xv = self.words(l0.x);
        const ov = self.words(b.out);
        if (xv.off % 4 != 0 or xv.stride % 4 != 0) return false;

        const w0 = self.bound[l0.w];
        const w1 = self.bound[l1.w];
        const q0 = w0.quant orelse return false;
        const q1 = w1.quant orelse return false;
        if (q0.bits != 4 or q1.bits != 4 or q0.group_size != q1.group_size) return false;
        if (q0.scale_dtype != q0.bias_dtype or q1.scale_dtype != q1.bias_dtype or q0.scale_dtype != q1.scale_dtype) return false;
        const g = q0.group_size;
        const is_g64 = g == 64 and (q0.scale_dtype == 1 or q0.scale_dtype == 2);
        const is_g32_bf16 = g == 32 and q0.scale_dtype == 2;
        if (!is_g64 and !is_g32_bf16) return false;
        if (l0.x.width % g != 0) return false;
        if (@intFromPtr(q0.scales.handle) != @intFromPtr(w0.buffer.handle) or
            @intFromPtr(q0.biases.handle) != @intFromPtr(w0.buffer.handle) or
            @intFromPtr(w1.buffer.handle) != @intFromPtr(w0.buffer.handle) or
            @intFromPtr(q1.scales.handle) != @intFromPtr(w0.buffer.handle) or
            @intFromPtr(q1.biases.handle) != @intFromPtr(w0.buffer.handle)) return false;

        const m0 = mat(self, w0, l0.out);
        const m1 = mat(self, w1, l1.out);
        if (m0.w % 4 != 0 or m0.s % 2 != 0 or m0.b % 2 != 0 or m1.w % 4 != 0 or m1.s % 2 != 0 or m1.b % 2 != 0) return false;

        var x: gpu.ParamsX = .{
            .p = .{
                .rows = rows,
                .row0 = 0,
                .x = xv.off,
                .xs = xv.stride,
                .y = ov.off,
                .ys = ov.stride,
                .n = l0.x.width,
                .m = l0.out.width,
                .bits = 4,
                .group = g,
                .sdtype = q0.scale_dtype,
                .bdtype = q0.bias_dtype,
            },
            .count = 2,
            .act_a = @backingInt(b.a_act),
            .act_b = @backingInt(b.b_act),
            .kind = @backingInt(b.kind),
        };
        x.mat[0] = m0;
        x.mat[1] = m1;
        const qb0 = quantBuffers(w0);
        const qb1 = quantBuffers(w1);
        if (g == 32) {
            try gpu.dispatch(self.ctx, "mk_lfm3_glu_q4_g32_dspark_m16_bf16_nt1_s4", &.{ qb0[0], qb0[1], qb0[2], qb1[0], qb1[1], qb1[2], self.arena }, &x, ((@as(usize, l0.out.width) + 15) / 16) * 128, 128);
        } else if (rows <= 8 and q0.scale_dtype == 2 and m0.w % 16 == 0 and m1.w % 16 == 0) {
            try gpu.dispatch(self.ctx, "mk_m1_glu_q4_verify_dspark_nt1_s8", &.{ w0.buffer, self.arena }, &x, ((@as(usize, l0.out.width) + 7) / 8) * 256, 256);
        } else {
            const kn: [:0]const u8 = if (q0.scale_dtype == 2) "mk_lfm3_glu_q4_dspark_m16_bf16_nt1_s4" else "mk_lfm3_glu_q4_dspark_m16_f16_nt1_s4";
            try gpu.dispatch(self.ctx, kn, &.{ w0.buffer, self.arena }, &x, ((@as(usize, l0.out.width) + 7) / 8) * 128, 128);
        }
        self.x2Written(b.out);
        self.prepWritten(b.out);
        return true;
    }

    fn tryEncodeTreeGatedConv(self: *Engine, op_i: usize, rows: u32) !bool {
        const spec = self.tree_spec orelse return false;
        const ops = self.program.ops;
        if (op_i + 3 >= ops.len or rows == 0 or rows > 32) return false;
        const b1 = switch (ops[op_i]) {
            .binary => |x| x,
            else => return false,
        };
        const st = switch (ops[op_i + 1]) {
            .store => |x| x,
            else => return false,
        };
        const cv_op = switch (ops[op_i + 2]) {
            .conv => |x| x,
            else => return false,
        };
        const b2 = switch (ops[op_i + 3]) {
            .binary => |x| x,
            else => return false,
        };
        const H = b1.out.width;
        if (H == 0) return false;
        if (b1.kind != .mul or b1.a_act != .identity or b1.b_act != .identity or b1.b_every != 1) return false;
        if (b1.a.width != H or b1.b.width != H) return false;
        if (b1.a.state != b1.b.state or b1.a.col != 0 or b1.b.col != 2 * H) return false;
        if (self.program.states[b1.a.state].width < @as(u64, H) * 3) return false;
        if (!viewsEqual(st.src, b1.out) or self.program.states[st.dst].kind != .ring) return false;
        if (cv_op.src != st.dst or cv_op.dilation != 1 or cv_op.out.width != H or cv_op.taps == 0) return false;
        if (self.program.states[st.dst].width != H) return false;
        if (b2.kind != .mul or b2.a_act != .identity or b2.b_act != .identity or b2.b_every != 1) return false;
        if (b2.a.state != b1.a.state or b2.a.col != H or b2.a.width != H) return false;
        if (!viewsEqual(b2.b, cv_op.out) or b2.out.width != H) return false;

        const bcx_st = b1.a.state;
        const u_st = b1.out.state;
        const cv_st = cv_op.out.state;
        const y_st = b2.out.state;
        if (u_st == bcx_st or cv_st == bcx_st or y_st == bcx_st or u_st == cv_st or u_st == y_st or cv_st == y_st) return false;
        if (self.captureTouchesRange(op_i, op_i + 4, u_st) or self.captureTouchesRange(op_i, op_i + 4, cv_st)) return false;
        if (self.captureTouchesRange(op_i, op_i + 3, y_st)) return false;
        if (!self.treeStateDead(op_i + 4, u_st) or !self.treeStateDead(op_i + 4, cv_st)) return false;

        const cg = self.tree_conv_gated orelse return false;
        const conv_gated = cg[st.dst] orelse return false;
        const ring_buf = self.caches[st.dst] orelse return false;
        const cap = if (metal.is_cuda) self.slot_caps[st.dst] else self.stateCapacity(st.dst);
        if (cap < rows) return false;
        if (conv_gated.len < @as(usize, rows) * H * @sizeOf(f32)) return false;
        const cw = self.bound[cv_op.weight];
        if (cw.quant != null or !cw.tensor.dtype.isFloat()) return false;

        const bcx_v = self.words(b1.a);
        const yv = self.words(b2.out);
        var p: gpu.Params = .{
            .rows = rows,
            .row0 = 0,
            .pos = self.tree_pos0,
            .x = bcx_v.off,
            .xs = bcx_v.stride,
            .y = yv.off,
            .ys = yv.stride,
            .w = cw.tensor.offset,
            .dtype = @backingInt(cw.tensor.dtype),
            .n = H,
            .taps = cv_op.taps,
            .every = cv_op.dilation,
            .capacity = cap,
        };
        try gpu.dispatch(self.ctx, "mk_lfm3_tree_gated_conv", &.{ self.arena, ring_buf, cw.buffer, spec.parent, conv_gated }, &p, H, @min(H, 256));
        if (self.tree_conv_u_view) |uv| uv[st.dst] = null;
        self.x2Written(b2.out);
        self.prepWritten(b2.out);
        return true;
    }

    fn tryEncodeTreeAttnPrep(self: *Engine, op_i: usize, rows: u32) !bool {
        const spec = self.tree_spec orelse return false;
        const ops = self.program.ops;
        if (op_i + 5 >= ops.len or rows == 0 or rows > 32) return false;
        const qn = switch (ops[op_i]) {
            .rmsnorm => |x| x,
            else => return false,
        };
        const kn = switch (ops[op_i + 1]) {
            .rmsnorm => |x| x,
            else => return false,
        };
        const qr = switch (ops[op_i + 2]) {
            .rope => |x| x,
            else => return false,
        };
        const kr = switch (ops[op_i + 3]) {
            .rope => |x| x,
            else => return false,
        };
        const ks = switch (ops[op_i + 4]) {
            .store => |x| x,
            else => return false,
        };
        const vs = switch (ops[op_i + 5]) {
            .store => |x| x,
            else => return false,
        };
        if (qn.weight == null or kn.weight == null) return false;
        if (!viewsEqual(qn.x, qn.out) or !viewsEqual(kn.x, kn.out)) return false;
        if (qn.group == 0 or qn.group > 256 or qn.group != kn.group or qn.eps != kn.eps) return false;
        if (qn.add_one or kn.add_one or qn.per_channel or kn.per_channel or qn.per_group_weight or kn.per_group_weight) return false;
        if (qn.round_normalized != .none or kn.round_normalized != .none) return false;
        if (!viewsEqual(qr.x, qn.x) or !viewsEqual(kr.x, kn.x)) return false;
        if (qr.freqs != kr.freqs or qr.dim != qn.group or kr.dim != qn.group) return false;
        if (qr.rot != kr.rot or qr.rot > qr.dim or qr.rot % 2 != 0 or qr.fast_trig != kr.fast_trig) return false;
        if (qr.heads == 0 or kr.heads == 0) return false;
        if (qn.x.width != qr.heads * qr.dim or kn.x.width != kr.heads * kr.dim) return false;
        if (!viewsEqual(ks.src, kn.x) or vs.src.width != kr.heads * kr.dim) return false;
        if (viewsOverlap(qn.x, kn.x) or viewsOverlap(qn.x, vs.src) or viewsOverlap(kn.x, vs.src)) return false;
        if (self.captureTouchesRange(op_i, op_i + 6, qn.x.state) or
            self.captureTouchesRange(op_i, op_i + 6, kn.x.state) or
            self.captureTouchesRange(op_i, op_i + 6, vs.src.state)) return false;
        if (!self.treeStateDead(op_i + 6, kn.x.state)) return false;
        if (ks.dst == vs.dst) return false;

        const qw = self.bound[qn.weight.?];
        const kw = self.bound[kn.weight.?];
        if (qw.quant != null or kw.quant != null or !qw.tensor.dtype.isFloat() or !kw.tensor.dtype.isFloat()) return false;
        if (self.tree_conv_gated) |cg| if (cg[ks.dst] != null or cg[vs.dst] != null) return false;
        if (self.relative_half) |hs| if (hs[ks.dst] != null or hs[vs.dst] != null) return false;
        const k_buf = self.caches[ks.dst] orelse return false;
        const v_buf = self.caches[vs.dst] orelse return false;
        const k_is_ring = self.program.states[ks.dst].kind == .ring;
        const v_is_ring = self.program.states[vs.dst].kind == .ring;
        if (k_is_ring != v_is_ring) return false;
        if (self.program.states[ks.dst].width != vs.src.width or self.program.states[vs.dst].width != vs.src.width) return false;
        const k_cap = if (metal.is_cuda) self.slot_caps[ks.dst] else self.stateCapacity(ks.dst);
        const v_cap = if (metal.is_cuda) self.slot_caps[vs.dst] else self.stateCapacity(vs.dst);
        if (k_cap == 0 or k_cap != v_cap) return false;

        const qv = self.words(qn.x);
        const kv = self.words(kn.x);
        const vv = self.words(vs.src);
        var mx: gpu.ParamsX = .{
            .p = .{
                .rows = rows,
                .row0 = 0,
                .pos = self.tree_pos0,
                .x = qv.off,
                .xs = qv.stride,
                .y = kv.off,
                .ys = kv.stride,
                .z = self.table_offsets[qr.freqs],
                .w = qw.tensor.offset,
                .dtype = @backingInt(qw.tensor.dtype),
                .s = kw.tensor.offset,
                .sdtype = @backingInt(kw.tensor.dtype),
                .heads = qr.heads,
                .kv_heads = kr.heads,
                .dim = qr.dim,
                .rot = qr.rot,
                .eps = qn.eps,
                .capacity = k_cap,
                .flags = (if (k_is_ring) @as(u32, 1) else 0) | (if (qr.fast_trig) gpu.flag_fast_trig else 0),
            },
        };
        mx.mat[0].y = vv.off;
        mx.mat[0].ys = vv.stride;
        const grid = @as(usize, rows) * (@as(usize, qr.heads) + 2 * @as(usize, kr.heads)) * 32;
        try gpu.dispatch(self.ctx, "mk_lfm3_tree_attn_prep", &.{ self.arena, qw.buffer, kw.buffer, self.tables, k_buf, v_buf, spec.depth }, &mx, grid, 32);
        self.x2Written(qn.out);
        self.prepWritten(qn.out);
        self.x2Written(kn.out);
        self.prepWritten(kn.out);
        return true;
    }

    fn tryEncodeTreeAttnGated(self: *Engine, op_i: usize, rows: u32) !bool {
        const spec = self.tree_spec orelse return false;
        const ops = self.program.ops;
        if (op_i + 1 >= ops.len or rows == 0 or rows > 32) return false;
        const a = switch (ops[op_i]) {
            .attention => |x| x,
            else => return false,
        };
        const b = switch (ops[op_i + 1]) {
            .binary => |x| x,
            else => return false,
        };
        if (a.qsa != null or a.heads == 0 or a.kv_heads == 0 or a.heads % a.kv_heads != 0 or a.dim == 0 or a.dim > 256) return false;
        if (b.kind != .mul or b.a_act != .identity or b.b_act != .sigmoid or b.b_every != a.dim) return false;
        if (!viewsEqual(b.a, a.out) or b.out.width != a.out.width or a.out.width != a.heads * a.dim or b.b.width != a.heads) return false;
        if (a.out.state == b.out.state or a.out.state == b.b.state or a.out.state == a.q.state) return false;
        if (b.out.state == b.b.state or b.out.state == a.q.state) return false;
        if (self.captureTouchesRange(op_i, op_i + 2, a.out.state)) return false;
        if (self.captureTouchesRange(op_i, op_i + 1, b.out.state)) return false;
        if (!self.treeStateDead(op_i + 2, a.out.state)) return false;

        const k_buf = self.caches[a.keys] orelse return false;
        const v_buf = self.caches[a.values] orelse return false;
        const is_ring = (a.window > 0) or (self.program.states[a.keys].kind == .ring);
        const cap = if (metal.is_cuda) self.slot_caps[a.keys] else self.stateCapacity(a.keys);
        if (is_ring and cap == 0) return false;

        const qv = self.words(a.q);
        const gv = self.words(b.b);
        const ov = self.words(b.out);
        var p: gpu.Params = .{
            .rows = rows,
            .row0 = 0,
            .pos = self.tree_pos0,
            .x = qv.off,
            .xs = qv.stride,
            .y = ov.off,
            .ys = ov.stride,
            .z = gv.off,
            .zs = gv.stride,
            .heads = a.heads,
            .kv_heads = a.kv_heads,
            .dim = a.dim,
            .window = a.window,
            .scale = a.scale,
            .capacity = cap,
            .flags = (if (is_ring) @as(u32, 1) else 0) | 2,
        };
        try gpu.dispatch(self.ctx, "mk_lfm3_attn_tree_verify", &.{ self.arena, k_buf, v_buf, spec.anc_mask, spec.depth }, &p, @as(usize, rows) * a.heads * 256, 256);
        self.x2Written(b.out);
        self.prepWritten(b.out);
        return true;
    }

    fn tryEncodeTreeMultiQkv(self: *Engine, op_i: usize, rows: u32) !?usize {
        if (!self.tree_multi_qkv or rows < 2 or rows > 16) return null;
        const ops = self.program.ops;
        if (op_i + 3 > ops.len) return null;
        const l0 = switch (ops[op_i]) {
            .linear => |x| x,
            else => return null,
        };
        if (l0.input_bf16 or l0.out.state == l0.x.state) return null;
        const xv = self.words(l0.x);
        if (xv.off % 4 != 0 or xv.stride % 4 != 0) return null;

        if (!self.knobs.q4_verify_mma) return null;
        const w0 = self.bound[l0.w];
        const q0 = w0.quant orelse return null;
        if (q0.bits != 4 or (q0.group_size != 64 and q0.group_size != 32)) return null;
        if (q0.scale_dtype != 2 or q0.bias_dtype != 2) return null;
        const g = q0.group_size;
        if (l0.x.width % g != 0) return null;
        if (@intFromPtr(q0.scales.handle) != @intFromPtr(w0.buffer.handle) or
            @intFromPtr(q0.biases.handle) != @intFromPtr(w0.buffer.handle)) return null;
        const m0 = mat(self, w0, l0.out);
        if (m0.w % 4 != 0 or m0.s % 2 != 0 or m0.b % 2 != 0 or m0.m == 0) return null;

        var mats: [4]gpu.Mat = undefined;
        var outs: [4]ir.View = undefined;
        var out_states: [4]ir.StateId = undefined;
        mats[0] = m0;
        outs[0] = l0.out;
        out_states[0] = l0.out.state;

        var count: usize = 1;
        while (count < 4 and op_i + count < ops.len) : (count += 1) {
            const li = switch (ops[op_i + count]) {
                .linear => |x| x,
                else => break,
            };
            if (li.input_bf16 or !viewsEqual(li.x, l0.x) or li.out.state == l0.x.state) break;
            var dup = false;
            for (out_states[0..count]) |st| {
                if (st == li.out.state) {
                    dup = true;
                    break;
                }
            }
            if (dup) break;
            const wi = self.bound[li.w];
            const qi = wi.quant orelse break;
            if (qi.bits != 4 or qi.group_size != g or qi.scale_dtype != 2 or qi.bias_dtype != 2) break;
            if (@intFromPtr(wi.buffer.handle) != @intFromPtr(w0.buffer.handle) or
                @intFromPtr(qi.scales.handle) != @intFromPtr(w0.buffer.handle) or
                @intFromPtr(qi.biases.handle) != @intFromPtr(w0.buffer.handle)) break;
            const mi = mat(self, wi, li.out);
            if (mi.w % 4 != 0 or mi.s % 2 != 0 or mi.b % 2 != 0 or mi.m == 0) break;
            mats[count] = mi;
            outs[count] = li.out;
            out_states[count] = li.out.state;
        }
        if (count < 3) return null;
        for (out_states[0..count]) |st| {
            if (self.captureTouchesRange(op_i, op_i + count, st)) return null;
        }

        var x: gpu.ParamsX = .{
            .p = .{
                .rows = rows,
                .row0 = 0,
                .x = xv.off,
                .xs = xv.stride,
                .n = l0.x.width,
                .bits = 4,
                .group = g,
                .sdtype = 2,
                .bdtype = 2,
            },
            .count = @intCast(count),
        };
        var total_tiles: usize = 0;
        for (0..count) |k| {
            x.mat[k] = mats[k];
            total_tiles += (@as(usize, mats[k].m) + 31) / 32;
        }
        const kn: [:0]const u8 = if (g == 64)
            "mk_lfm3_q4_g64_dspark_m16_multi4_bf16"
        else
            "mk_lfm3_q4_g32_dspark_m16_multi4_bf16";
        try gpu.dispatch(self.ctx, kn, &.{ w0.buffer, q0.scales, q0.biases, self.arena }, &x, total_tiles * 256, 256);
        for (outs[0..count]) |out| {
            self.x2Written(out);
            self.prepWritten(out);
        }
        return count;
    }

    /// Commit an accepted ascending tree path (`path_nodes[0] == 0`, strictly increasing, `path_nodes[d] >= d`)
    /// from the most recent `forwardTree` call: writes conv rings from `tree_conv_gated`, compacts KV caches
    /// and optional `tap_buf` in-place when any `path_nodes[d] != d`, syncs, and advances `self.position`.
    pub fn commitTreePath(
        self: *Engine,
        path_nodes: []const u32,
        tap_buf: ?metal.Buffer,
        tap_stride: u32,
    ) !void {
        return self.commitTreePathEx(path_nodes, tap_buf, tap_stride, true);
    }

    pub fn commitTreePathEx(
        self: *Engine,
        path_nodes: []const u32,
        tap_buf: ?metal.Buffer,
        tap_stride: u32,
        wait_finish: bool,
    ) !void {
        if (self.failed) return error.EngineNeedsReset;
        if (!self.tree_valid) return error.NoPendingTree;
        self.tree_valid = false;
        if (path_nodes.len == 0 or path_nodes.len > 32) return error.InvalidTreePath;
        if (path_nodes[0] != 0) return error.InvalidTreePath;
        if (self.out_end == 0) return error.InvalidTreePath;
        var need_compact = false;
        for (path_nodes, 0..) |pn, d| {
            if (pn < d or pn >= self.out_end) return error.InvalidTreePath;
            if (d > 0 and pn <= path_nodes[d - 1]) return error.InvalidTreePath;
            if (pn != d) need_compact = true;
        }
        const kept: u32 = @intCast(path_nodes.len);
        if (@as(u64, self.tree_pos0) + kept > self.context) return error.ContextExhausted;
        if (tap_buf != null and tap_stride == 0) return error.InvalidCaptureStride;

        errdefer self.failed = true;
        if (self.tree_path_buf == null) {
            self.tree_path_buf = try self.ctx.alloc(32);
        }
        const path_buf = self.tree_path_buf.?;
        if (metal.is_cuda) {
            try path_buf.upload(self.ctx, 0, std.mem.sliceAsBytes(path_nodes));
        } else {
            @memcpy(path_buf.structs(u32)[0..path_nodes.len], path_nodes);
        }

        // Always commit conv rings: forwardTree skipped mutating conv_ring.
        if (self.tree_conv_gated) |gs| {
            for (gs, 0..) |mg, s| {
                const gated = mg orelse continue;
                const width = self.program.states[s].width;
                const cap = if (metal.is_cuda) self.slot_caps[s] else self.stateCapacity(@intCast(s));
                var cp: gpu.Params = .{
                    .rows = kept,
                    .pos = self.tree_pos0,
                    .n = width,
                    .capacity = cap,
                };
                try gpu.dispatch(self.ctx, "mk_lfm3_conv_tree_commit", &.{ self.caches[s].?, gated, path_buf }, &cp, @as(usize, kept) * width, 256);
            }
        }

        if (need_compact) {
            for (self.program.ops, 0..) |op, op_i| {
                const a = switch (op) {
                    .attention => |at| at,
                    else => continue,
                };
                var dup = false;
                for (self.program.ops[0..op_i]) |prev| switch (prev) {
                    .attention => |pa| if (pa.keys == a.keys) {
                        dup = true;
                        break;
                    },
                    else => {},
                };
                if (dup) continue;
                const k_buf = self.caches[a.keys] orelse continue;
                const v_buf = self.caches[a.values] orelse continue;
                const kv_dim = a.kv_heads * a.dim;
                const kv_cap = if (metal.is_cuda) self.slot_caps[a.keys] else self.stateCapacity(a.keys);
                const is_ring: u32 = @intFromBool(self.program.states[a.keys].kind == .ring);
                var kp: gpu.Params = .{
                    .rows = kept,
                    .pos = self.tree_pos0,
                    .n = kv_dim,
                    .capacity = kv_cap,
                    .pad_r = is_ring,
                };
                try gpu.dispatch(self.ctx, "mk_lfm3_kv_tree_commit", &.{ k_buf, v_buf, path_buf }, &kp, kv_dim, @min(kv_dim, 256));
            }
            if (tap_buf) |tb| {
                var tp: gpu.Params = .{
                    .rows = kept,
                    .n = tap_stride,
                };
                try gpu.dispatch(self.ctx, "mk_lfm3_tap_tree_commit", &.{ tb, path_buf }, &tp, tap_stride, @min(tap_stride, 256));
            }
        }

        if (wait_finish) try self.ctx.finish();
        self.last_batch_start = self.tree_pos0;
        self.last_batch_rows = kept;
        self.position = self.tree_pos0 + kept;
        self.prep_key = null;
        self.x2_key = null;
        self.d2_last = null;
        if (self.tree_conv_u_view) |uv| @memset(uv, null);
    }

    fn captureNeedsInline(self: *const Engine, cap: *const Capture) bool {
        if (cap.stream_count > 1) return true;
        for (cap.trace_indices) |ti| {
            const st = self.program.traces[ti].view.state;
            for (self.program.traces, 0..) |other, oi| {
                if (oi != ti and other.view.state == st) return true;
            }
        }
        return false;
    }

    fn ensureD1QkvF16(self: *Engine, need_words: usize) !?metal.Buffer {
        if (self.d1_qkv_f16) |b| {
            if (self.d1_qkv_f16_words >= need_words) return b;
            try self.ctx.finish();
            b.deinit();
            self.d1_qkv_f16 = null;
            self.d1_qkv_f16_words = 0;
        }
        const b = self.ctx.alloc(need_words) catch return null;
        self.d1_qkv_f16 = b;
        self.d1_qkv_f16_words = need_words;
        return b;
    }

    fn forwardTracedImpl(self: *Engine, tokens: []const u32, out_first: u32, trace: ?Trace, wait_finish: bool, slot_positions: ?[]const u32) !void {
        self.d1_prefix_gen +%= 1;
        if (metal.is_cuda) {
            self.ctx.setTargetQuant(self.target_quant);
            self.ctx.setKvDtype(self.kv_dtype);
        }
        const T: u32 = @intCast(tokens.len);
        if (self.failed) return error.EngineNeedsReset;
        self.tree_valid = false;
        if (T == 0 or T > self.batch) return error.InvalidBatchLength;
        if (out_first > T) return error.InvalidOutputRows;
        var max_slot_pos: u32 = 0;
        if (slot_positions) |sp| {
            for (sp) |p| {
                if (p >= self.context) return error.ContextExhausted;
                max_slot_pos = @max(max_slot_pos, p);
            }
        } else {
            if (@as(u64, self.position) + T > self.context) return error.ContextExhausted;
        }
        for (tokens) |t| if (t >= self.program.meta.vocab) return error.InvalidToken;
        if (trace) |t| if (t.data.len < self.program.traces.len * @as(usize, T) * t.width) return error.TraceTooSmall;
        if (self.capture) |cap| {
            if (cap.rows == 0 or @as(u64, cap.row0) + cap.rows > T) return error.InvalidCaptureRange;
            if (trace != null) return error.CaptureWithTraceUnsupported;
            if (cap.stream_count == 0) return error.InvalidCaptureWidth;
            for (cap.trace_indices) |ti| {
                if (ti >= self.program.traces.len) return error.InvalidTrace;
                if (self.program.traces[ti].view.width != cap.width * cap.stream_count) return error.InvalidCaptureWidth;
            }
            if (cap.include_final_norm) {
                const dfn = self.program.draft_final_norm orelse return error.MissingDraftFinalNorm;
                if (dfn.view.width != cap.width * cap.stream_count) return error.InvalidCaptureWidth;
            }
            const slots: u32 = @intCast(cap.trace_indices.len + @intFromBool(cap.include_final_norm));
            if (@as(u64, slots) * cap.width > cap.stride) return error.InvalidCaptureStride;
        }
        if (self.embed_override) |ov| {
            const hook = self.program.embed_hook orelse if (self.program.traces.len > 0) self.program.traces[0] else return error.MissingEmbedTrace;
            if (ov.width != hook.view.width) return error.InvalidEmbedOverrideWidth;
            if (ov.row_map.len < @as(usize, T) * @sizeOf(i32)) return error.InvalidEmbedOverrideMap;
        }
        errdefer self.failed = true;
        // decode climb 2 (knob d2_gate): single-row forwards with logits go gated;
        // anything else first settles a forward waiting at the gate.
        if (slot_positions == null) {
            if (self.d2_gate_buf != null and !self.d2_gate_disabled) {
                if (wait_finish and T == 1 and out_first == 0 and trace == null and self.tap == null and self.capture == null and self.embed_override == null) return d2GatedForward(self, tokens[0]);
                try self.d2Release();
            } else if (self.d2_ahead != null) {
                try self.d2Release();
            }
        }
        self.d2_last = null;
        if (metal.is_cuda) {
            if (slot_positions) |sp| {
                try self.ctx.setSlotMode(T, sp, max_slot_pos);
            } else {
                self.ctx.clearSlotMode();
            }
        }
        defer if (metal.is_cuda and slot_positions != null) self.ctx.clearSlotMode();
        try self.ensureSequenceCapacity(self.position + T);
        if (self.compact_logits) {
            const out_rows: u32 = if (T > out_first) T - out_first else 0;
            if (out_rows > self.logits_cap) {
                const new_cap: u32 = @min(self.batch, @max(out_rows, @max(self.logits_cap, 1) * 2));
                const lw = self.program.states[self.program.logits.state].width;
                const new_total = self.logits_base_words + (@as(usize, new_cap) * lw + 63) / 64 * 64;
                if (new_total > std.math.maxInt(u32)) return error.ArenaTooLarge;
                try self.d2Settle();
                const new_arena = try self.ctx.alloc(@max(new_total, 1));
                self.arena.deinit();
                self.arena = new_arena;
                self.logits_cap = new_cap;
            }
        }
        const want_gdn_tape = self.gdn_tapes != null and self.gdn_tape_enabled and T >= 2 and T <= max_gdn_tape_rows and trace == null and self.tap == null;
        if (!want_gdn_tape and self.gdn_tape_active) {
            try self.flushGdnTape();
        }
        if (want_gdn_tape) {
            if (!self.gdn_tape_active) self.gdn_committed_pos = self.position;
            self.gdn_tape_step_fold = self.position - self.gdn_committed_pos;
            self.gdn_tape_step_active = true;
        } else {
            self.gdn_tape_step_active = false;
            self.gdn_tape_step_fold = 0;
        }
        defer {
            self.gdn_tape_step_active = false;
            self.gdn_tape_step_fold = 0;
        }
        const tok = self.words(self.program.tokens);
        if (metal.is_cuda) {
            try self.ctx.uploadTokens(self.arena, tok.off, tok.stride, tokens);
        } else {
            const words_ = self.arena.structs(u32);
            for (tokens, 0..) |t, i| words_[tok.off + i * tok.stride] = t;
        }
        var next_mrope_cursor: u32 = self.mrope_cursor;
        if (self.mrope_enabled) {
            const pos_u32 = self.mrope_pos_buf.?.structs(u32);
            const after = self.mrope_after.?;
            const ov_opt = self.embed_override;
            const map_ptr: ?[*]const i32 = if (ov_opt) |ov| ov.row_map.structs(i32).ptr else null;
            const rel_opt = if (ov_opt) |ov| ov.mrope_rel else null;
            for (0..T) |r| {
                const abs_p = self.position + @as(u32, @intCast(r));
                if (map_ptr != null and rel_opt != null and map_ptr.?[r] >= 0) {
                    const vi: usize = @intCast(map_ptr.?[r]);
                    const rel = rel_opt.?[vi];
                    pos_u32[@as(usize, abs_p) * 3 + 0] = next_mrope_cursor + rel[0];
                    pos_u32[@as(usize, abs_p) * 3 + 1] = next_mrope_cursor + rel[1];
                    pos_u32[@as(usize, abs_p) * 3 + 2] = next_mrope_cursor + rel[2];
                    next_mrope_cursor += rel[3];
                } else {
                    pos_u32[@as(usize, abs_p) * 3 + 0] = next_mrope_cursor;
                    pos_u32[@as(usize, abs_p) * 3 + 1] = next_mrope_cursor;
                    pos_u32[@as(usize, abs_p) * 3 + 2] = next_mrope_cursor;
                    next_mrope_cursor += 1;
                }
                after[@as(usize, abs_p) + 1] = next_mrope_cursor;
            }
        }
        const before = self.ctx.stats();
        const t_begin = io.now() catch 0; // decode climb 2
        var next_trace: usize = 0;
        const trim_first = if (self.capture) |cap| @min(out_first, cap.row0) else out_first;
        const inline_capture = if (self.capture) |cap| self.captureNeedsInline(cap) else false;
        const capture_head_end: usize = if (self.capture) |cap| blk: {
            var end: usize = 0;
            if (cap.include_final_norm) {
                if (self.program.draft_final_norm) |dfn| end = @max(end, dfn.after_op);
            }
            for (cap.trace_indices) |ti| {
                if (ti < self.program.traces.len) end = @max(end, self.program.traces[ti].after_op);
            }
            break :blk end;
        } else 0;
        self.cur_T = T;
        self.cur_out_first = out_first;
        self.cur_traced = trace != null;
        if (self.lsa_slot_valid) |sv| @memset(sv, null);
        self.prep_key = null;
        self.x2_key = null; // climb 2, exact prefill
        self.nax_x_key = null;
        self.expert_routes = null;
        self.expert_up_bf16 = null;
        self.bias16 = null;
        self.inline_bias = null;
        self.force_barrier = false;
        self.moe_group_ready = null;
        self.moe_prefill64_active = false;
        self.moe_down_deferred = null;
        self.moe_defer_reduce = false;
        self.m1_sh_down_defer = null;
        self.m1_sh_glu_defer = null;
        self.m1_sh_route_defer = null;
        self.m1_sh_already_combined = false;
        self.m1_skip_shared_gate_add = false;
        self.m1_skip_gdn_norm_gate = false;
        defer {
            self.m1_sh_down_defer = null;
            self.m1_sh_glu_defer = null;
            self.m1_sh_route_defer = null;
            self.m1_sh_already_combined = false;
            self.m1_skip_shared_gate_add = false;
            self.m1_skip_gdn_norm_gate = false;
        }
        const early_on = (!metal.is_cuda and T <= 16 and trace == null and self.tap == null and self.knobs.concurrent_scratch);
        const early_at: u64 = 24;
        const early2_at: u64 = 120;
        var flushed_early: u32 = 0;
        var new_chunk = false;
        errdefer if ((flushed_early > 0 or !wait_finish) and gpu.pending(self.ctx) != 0) gpu.drain(self.ctx, 0) catch {};
        var skipped_barrier = false;
        var embed_override_done = false;
        const can_graph = metal.is_cuda and self.cuda_graph_enabled and
            ((slot_positions != null and T <= 256) or (slot_positions == null and T <= 8)) and
            trace == null and self.tap == null and self.embed_override == null and
            (!self.has_relative_attention or
                (self.knobs.relative_stripes and self.knobs.relative_long_fast and
                    self.knobs.relative_tile_prefill and !self.knobs.lsa));
        var capturing_graph = false;
        var graph_hit = false;
        if (can_graph) {
            var h: u64 = 14695981039346656037;
            const mix = struct {
                fn add(st: *u64, v: u64) void {
                    st.* = (st.* ^ v) *% 1099511628211;
                }
            }.add;
            var bucket_end: u32 = 0;
            if (slot_positions != null) {
                const attn_bucket: u32 = if (T > 4) 0 else if (max_slot_pos >= 65536) 2 else if (max_slot_pos >= 4096) 1 else 0;
                mix(&h, 2);
                mix(&h, @intFromPtr(self.arena.handle));
                mix(&h, T);
                mix(&h, out_first);
                mix(&h, attn_bucket);
                mix(&h, self.target_quant);
                mix(&h, self.kv_dtype);
                mix(&h, self.gdn_dtype);
                const qsa_bucket: u32 = if (self.knobs.qsa and max_slot_pos >= 2048) 1 else 0;
                mix(&h, self.slots);
                mix(&h, qsa_bucket);
            } else {
                const pos_bucket: u32 = (self.position + T - 1) / 1024;
                bucket_end = @min(self.context, (pos_bucket + 1) * 1024);
                mix(&h, 1);
                mix(&h, @intFromPtr(self.arena.handle));
                mix(&h, T);
                mix(&h, out_first);
                mix(&h, pos_bucket);
                mix(&h, self.target_quant);
                mix(&h, self.kv_dtype);
                mix(&h, self.gdn_dtype);
                if (self.capture) |cap| {
                    mix(&h, @intFromPtr(cap.dest.handle));
                    mix(&h, cap.row0);
                    mix(&h, cap.dst_row0);
                    mix(&h, cap.rows);
                } else {
                    mix(&h, 0);
                }
                try self.ctx.graphSetPos(self.position);
            }
            const min_hits: u32 = if (slot_positions != null) 2 else if (T == 1 and self.target_quant == 0 and !self.has_recurrent) 1 else if (T == 1) 2 else 3;
            switch (try self.ctx.graphTryLaunch(h, min_hits)) {
                .launched => graph_hit = true,
                .capture => {
                    try self.ctx.graphBeginCapture(h);
                    self.cuda_graph_bucket_end = bucket_end;
                    capturing_graph = true;
                },
                .eager => {},
            }
        }
        errdefer if (capturing_graph) {
            self.cuda_graph_bucket_end = 0;
            self.ctx.graphAbortCapture();
        };
        if (!graph_hit) {
        for (self.steps, 0..) |step, step_i| {
            const first = step.first();
            const head = first >= (if (trace != null) self.program.head_start else self.head_start);
            const step_out_first = if (self.capture != null and first <= capture_head_end) trim_first else out_first;
            if (head and step_out_first == T) break;
            var row0: u32 = if (head) step_out_first else 0;
            // knobs.tail_trim: a step runs on the rows something reads (traced forwards on all).
            if (!head and trace == null and self.tap == null) if (self.row_needs) |needs| {
                row0 = needs[step_i].firstRow(T, trim_first, self.knobs.tail_trim);
                if (row0 == T) {
                    self.moe_group_ready = null;
                    if (self.moe_down_deferred != null) {
                        try self.flushDeferredMoeReduce();
                        new_chunk = false;
                    }
                    // A skipped step that would have ended a run of overlapping launches
                    // still has to end it: the next launch was only checked against it.
                    if (self.independent_launches) |v| skipped_barrier = skipped_barrier or !v[step_i];
                    continue;
                }
            };
            // prefill objective (prefill search): only consecutive linears keep the prepared input.
            switch (step) {
                .op => |i| if (self.program.ops[i] != .linear) {
                    self.prep_key = null;
                },
                .projections, .glu => {},
                else => self.prep_key = null,
            }
            // climb 2, exact prefill: the same rule for the matrix-unit prep.
            switch (step) {
                .op => |i| if (self.program.ops[i] != .linear) {
                    self.x2_key = null;
                    self.nax_x_key = null;
                },
                .projections, .glu => {},
                else => {
                    self.x2_key = null;
                    self.nax_x_key = null;
                },
            }
            if (self.moe_down_deferred != null and step != .shared_combine_norm) {
                try self.flushDeferredMoeReduce();
                new_chunk = false;
            }
            {
                const allow_concurrent = T == 1 or switch (step) {
                    .op => |i| T <= 8 or (T <= 16 and self.knobs.q4_verify_mma) or (self.program.ops[i] != .linear or self.bound[self.program.ops[i].linear.w].quant == null),
                    .glu, .projections => T <= 8 or (T <= 16 and self.knobs.q4_verify_mma),
                    .bf16_cast, .add_norm, .depth_norm, .controller_depth_norms, .router_topk, .sh_scalar_route_softmax, .gdn_prep_conv_silu, .gdn_conv_delta, .gdn_norm_gate, .shared_gate_add, .hyper_down_gate, .hyper_up_mix, .hyper_combine_norm, .shared_combine_norm => true,
                    .controller_merge, .bf16_projections, .inkling_conv => T <= 8,
                    else => false,
                };
                if (trace == null and self.tap == null) if (self.independent_launches) |v| {
                    if (new_chunk or (((step_i == 0 or (allow_concurrent and v[step_i])) and !skipped_barrier and !self.force_barrier))) self.ctx.nano_dispatch_flags = gpu.d2_concurrent;
                };
                new_chunk = false;
                skipped_barrier = false;
                self.force_barrier = false;
                defer self.ctx.nano_dispatch_flags = null;
                switch (step) {
                    .op => |i| {
                        const op_val = self.program.ops[i];
                        if (self.moe_group_ready) |gr| {
                            if (op_val != .mlx_expert_gate_up and op_val != .mlx_expert_down and !(op_val == .linear and op_val.linear.out.state != gr.out_state)) {
                                self.moe_group_ready = null;
                            }
                        }
                        self.expert_bf16_out = false;
                        self.moe_defer_reduce = false;
                        if (trace == null and self.tap == null and op_val == .mlx_expert_down and step_i + 1 < self.steps.len and self.steps[step_i + 1] == .shared_combine_norm) {
                            const j = self.steps[step_i + 1].shared_combine_norm;
                            const m0_next = self.program.ops[j].binary;
                            const a1_next = self.program.ops[j + 1].binary;
                            const other_next = if (a1_next.b.state == m0_next.out.state and a1_next.b.col == m0_next.out.col and a1_next.b.width == m0_next.out.width) a1_next.a else a1_next.b;
                            const next_first = self.steps[step_i + 1].first();
                            const next_head = next_first >= self.head_start;
                            const next_out = if (self.capture != null and next_first <= capture_head_end) trim_first else out_first;
                            const next_row0: u32 = if (next_head) next_out else if (self.row_needs) |needs| needs[step_i + 1].firstRow(T, trim_first, self.knobs.tail_trim) else 0;
                            if (next_row0 == row0 and other_next.state == op_val.mlx_expert_down.out.state and other_next.col == op_val.mlx_expert_down.out.col and other_next.width == op_val.mlx_expert_down.out.width) {
                                self.moe_defer_reduce = true;
                            }
                        }
                        if (trace == null and self.tap == null and self.knobs.expert_bf16_io and op_val == .expert_gate_up and step_i + 1 < self.steps.len) {
                            if (self.steps[step_i + 1] == .op) {
                                const j = self.steps[step_i + 1].op;
                                if (self.program.ops[j] == .expert_down) {
                                    const cut = if (trace != null) self.program.head_start else self.head_start;
                                    const next_first = self.steps[step_i + 1].first();
                                    const next_out = if (self.capture != null and next_first <= capture_head_end) trim_first else out_first;
                                    const next_row0: u32 = if (next_first >= cut) next_out else if (self.row_needs) |needs| needs[step_i + 1].firstRow(T, trim_first, self.knobs.tail_trim) else 0;
                                    if (next_row0 == row0 and self.canPairExpertBf16(op_val.expert_gate_up, self.program.ops[j].expert_down, T - row0)) {
                                        self.expert_bf16_out = true;
                                    }
                                }
                            }
                        }
                        defer self.expert_bf16_out = false;
                        defer self.moe_defer_reduce = false;
                        var m1_deferred_sh = false;
                        if (!m1_deferred_sh and trace == null and self.tap == null and T == 1 and row0 == 0 and self.m1_sh_down_defer == null and
                            op_val == .linear and step_i + 2 < self.steps.len and self.steps[step_i + 1] == .op)
                        {
                            const l_sh = op_val.linear;
                            const next_op = self.program.ops[self.steps[step_i + 1].op];
                            if (next_op == .mlx_expert_down and !l_sh.input_bf16 and l_sh.x.width == 512 and l_sh.out.width % 4 == 0 and
                                q4Fast(self.bound[l_sh.w], 512))
                            {
                                const shw = self.bound[l_sh.w];
                                const qsh = shw.quant.?;
                                const e_dn = next_op.mlx_expert_down;
                                const dnw = self.bound[e_dn.down_w];
                                const sh_x_ok = self.words(l_sh.x).off % 4 == 0 and self.words(e_dn.x).off % 4 == 0;
                                if (sh_x_ok and qsh.group_size == 64 and qsh.scale_dtype == 2 and qsh.bias_dtype == 2 and
                                    e_dn.x.width / e_dn.top_k == 512 and e_dn.out.width == l_sh.out.width and dnw.quant != null and
                                    dnw.quant.?.bits == 4 and dnw.quant.?.group_size == 64 and dnw.quant.?.scale_dtype == 2 and dnw.quant.?.bias_dtype == 2)
                                {
                                    const step2 = self.steps[step_i + 2];
                                    if (step2 == .shared_combine_norm or step2 == .shared_gate_add) {
                                        const k2 = if (step2 == .shared_combine_norm) step2.shared_combine_norm else step2.shared_gate_add;
                                        const m0 = self.program.ops[k2].binary;
                                        const a1 = self.program.ops[k2 + 1].binary;
                                        const other2 = if (a1.b.state == m0.out.state and a1.b.col == m0.out.col and a1.b.width == m0.out.width) a1.a else a1.b;
                                        if (m0.kind == .mul and m0.a_act == .identity and m0.b_act == .sigmoid and a1.kind == .add and
                                            m0.a.state == l_sh.out.state and m0.a.col == l_sh.out.col and m0.a.width == l_sh.out.width and
                                            other2.state == e_dn.out.state and other2.col == e_dn.out.col and other2.width == e_dn.out.width)
                                        {
                                            self.m1_sh_down_defer = .{
                                                .linear = l_sh,
                                                .sh_scalar = m0.b,
                                                .combine_out = if (step2 == .shared_gate_add) a1.out else null,
                                            };
                                            self.force_barrier = true;
                                            m1_deferred_sh = true;
                                        }
                                    }
                                }
                            }
                        }
                        if (!m1_deferred_sh) try self.encode(op_val, row0, T - row0);
                        if (self.moe_group_ready) |gr| {
                            if (op_val != .route_topk_softmax and op_val != .mlx_expert_gate_up and !(op_val == .linear and op_val.linear.out.state != gr.out_state)) {
                                self.moe_group_ready = null;
                            }
                        }
                    },
                    else => {
                        const keep_group = step == .sh_scalar_route_softmax or (step == .glu and if (self.moe_group_ready) |gr| self.program.ops[step.glu + 2].binary.out.state != gr.out_state else false);
                        if (!keep_group) self.moe_group_ready = null;
                        self.expert_routes = null;
                        self.expert_up_bf16 = null;
                        var m1_deferred_glu = false;
                        if (step == .gdn_norm_gate and self.m1_skip_gdn_norm_gate) {
                            self.m1_skip_gdn_norm_gate = false;
                            self.force_barrier = true;
                            m1_deferred_glu = true;
                        } else if (!metal.is_cuda and trace == null and self.tap == null and T == 1 and row0 == 0 and
                            step == .gdn_conv_delta and step_i + 1 < self.steps.len and self.steps[step_i + 1] == .gdn_norm_gate)
                        {
                            const gi = step.gdn_conv_delta;
                            const ngi = self.steps[step_i + 1].gdn_norm_gate;
                            const st = self.program.ops[gi].store;
                            const cv = self.program.ops[gi + 1].conv;
                            const g = self.program.ops[gi + 3].gated_delta_net;
                            const nrm = self.program.ops[ngi].rmsnorm;
                            const bin = self.program.ops[ngi + 1].binary;
                            const cw = self.bound[cv.weight];
                            const a_log = self.bound[g.a_log];
                            const dt_bias = self.bound[g.dt_bias];
                            const nw = self.bound[nrm.weight.?];
                            const xv = self.words(st.src);
                            const av = self.words(g.a);
                            const bv = self.words(g.b);
                            const zv = self.words(bin.b);
                            const ov = self.words(bin.out);
                            const ring_cap = self.stateCapacity(cv.src);
                            if (cv.taps == 4 and g.k_head_dim == 128 and g.v_head_dim == 128 and
                                g.v_heads % g.k_heads == 0 and ring_cap >= 4 and
                                2 * g.k_heads * 128 + g.v_heads * 128 == st.src.width and
                                nrm.x.state == g.out.state and self.words(nrm.x).off == self.words(g.out).off and nrm.x.width == g.out.width and
                                xv.off % 4 == 0 and zv.off % 4 == 0 and ov.off % 4 == 0 and
                                cw.quant == null and cw.tensor.dtype.isFloat() and
                                a_log.quant == null and a_log.tensor.dtype.isFloat() and
                                dt_bias.quant == null and dt_bias.tensor.dtype.isFloat() and
                                nw.quant == null and nw.tensor.dtype.isFloat())
                            {
                                var mx: gpu.ParamsX = .{ .p = .{ .rows = 1, .row0 = row0, .pos = self.position }, .count = 2 };
                                mx.p.w = a_log.tensor.offset;
                                mx.p.dtype = @backingInt(a_log.tensor.dtype);
                                mx.p.s = dt_bias.tensor.offset;
                                mx.p.sdtype = @backingInt(dt_bias.tensor.dtype);
                                mx.p.x = xv.off;
                                mx.p.xs = xv.stride;
                                mx.p.y = av.off;
                                mx.p.ys = av.stride;
                                mx.p.z = bv.off;
                                mx.p.zs = bv.stride;
                                mx.p.every = ov.off;
                                mx.p.pad_k = ov.stride;
                                mx.p.kv_heads = g.k_heads;
                                mx.p.heads = g.v_heads;
                                mx.p.m = g.v_head_dim;
                                mx.p.eps = g.eps;
                                mx.p.capacity = ring_cap;
                                mx.p.act_b = @backingInt(bin.b_act);
                                mx.mat[0].w = cw.tensor.offset;
                                mx.mat[0].sdtype = @backingInt(cw.tensor.dtype);
                                mx.mat[0].m = st.src.width;
                                mx.mat[0].y = zv.off;
                                mx.mat[0].ys = zv.stride;
                                mx.mat[1].w = nw.tensor.offset;
                                mx.mat[1].sdtype = @backingInt(nw.tensor.dtype);
                                mx.mat[1].m = @bitCast(nrm.eps);
                                try gpu.dispatch(self.ctx, "mk_m1_gdn_conv_delta_norm_gate_r1", &.{
                                    a_log.buffer, dt_bias.buffer, self.caches[cv.src].?, cw.buffer, nw.buffer, self.caches[g.state].?, self.arena,
                                }, &mx, @as(usize, g.v_heads) * 512, 512);
                                self.m1_skip_gdn_norm_gate = true;
                                m1_deferred_glu = true;
                            }
                        }
                        // Win #3A (adapted from jundot/omlx qwen35_moe_routed_decode.py):
                        // Defer T=1 sh_scalar_route_softmax directly into mk_m1_moe_gate_up_shared_route_2p_r8_hx
                        // when followed by (.glu, .op(.mlx_expert_gate_up)) with matching Q4-g64 BF16-scale weights.
                        if (!m1_deferred_glu and trace == null and self.tap == null and T == 1 and row0 == 0 and
                            self.m1_sh_route_defer == null and self.m1_sh_glu_defer == null and
                            step == .sh_scalar_route_softmax and step_i + 2 < self.steps.len and
                            self.steps[step_i + 1] == .glu and self.steps[step_i + 2] == .op and
                            !(if (std.c.getenv("NANO_FUSE_ROUTE_GU")) |v| v[0] == '0' else false))
                        {
                            const ri = step.sh_scalar_route_softmax;
                            const sl = self.program.ops[ri].linear;
                            const rt = self.program.ops[ri + 1].route_topk_softmax;
                            const gi = self.steps[step_i + 1].glu;
                            const l0 = self.program.ops[gi].linear;
                            const l1 = self.program.ops[gi + 1].linear;
                            const b = self.program.ops[gi + 2].binary;
                            const next_op = self.program.ops[self.steps[step_i + 2].op];
                            if (next_op == .mlx_expert_gate_up and !sl.input_bf16 and !l0.input_bf16 and !l1.input_bf16 and
                                sl.x.width == 2048 and sl.out.width == 1 and rt.experts <= 256 and rt.top_k > 0 and rt.top_k <= 32 and
                                b.kind == .mul and b.a_act == .silu and b.b_act == .identity and
                                l0.x.width == 2048 and l0.out.width % 16 == 0)
                            {
                                const egu = next_op.mlx_expert_gate_up;
                                const inter_gu = egu.out.width / egu.top_k;
                                if (egu.x.state == sl.x.state and egu.x.col == sl.x.col and egu.x.width == sl.x.width and
                                    egu.x.state == l0.x.state and egu.x.col == l0.x.col and egu.x.width == l0.x.width and
                                    egu.routes.state == rt.out.state and egu.routes.col == rt.out.col and
                                    egu.experts == rt.experts and egu.top_k == rt.top_k and
                                    inter_gu == l0.out.width and self.words(l0.x).off % 4 == 0)
                                {
                                    const shs = self.bound[sl.w];
                                    const shg = self.bound[l0.w];
                                    const shu = self.bound[l1.w];
                                    const mgw = self.bound[egu.gate_w];
                                    const muw = self.bound[egu.up_w];
                                    if (shs.quant != null and shg.quant != null and shu.quant != null and mgw.quant != null and muw.quant != null) {
                                        const qss = shs.quant.?;
                                        const qsg = shg.quant.?;
                                        const qsu = shu.quant.?;
                                        const qmg = mgw.quant.?;
                                        const qmu = muw.quant.?;
                                        if (qss.bits == 4 and qss.group_size == 64 and qss.scale_dtype == 2 and qss.bias_dtype == 2 and
                                            qsg.bits == 4 and qsg.group_size == 64 and qsg.scale_dtype == 2 and qsg.bias_dtype == 2 and
                                            qsu.bits == 4 and qsu.group_size == 64 and qsu.scale_dtype == 2 and qsu.bias_dtype == 2 and
                                            qmg.bits == 4 and qmg.group_size == 64 and qmg.scale_dtype == 2 and qmg.bias_dtype == 2 and
                                            qmu.bits == 4 and qmu.group_size == 64 and qmu.scale_dtype == 2 and qmu.bias_dtype == 2 and
                                            @intFromPtr(qss.scales.handle) == @intFromPtr(shs.buffer.handle) and
                                            @intFromPtr(qss.biases.handle) == @intFromPtr(shs.buffer.handle) and
                                            @intFromPtr(qsg.scales.handle) == @intFromPtr(shg.buffer.handle) and
                                            @intFromPtr(qsg.biases.handle) == @intFromPtr(shg.buffer.handle) and
                                            @intFromPtr(qsu.scales.handle) == @intFromPtr(shu.buffer.handle) and
                                            @intFromPtr(qsu.biases.handle) == @intFromPtr(shu.buffer.handle) and
                                            @intFromPtr(qmg.scales.handle) == @intFromPtr(mgw.buffer.handle) and
                                            @intFromPtr(qmg.biases.handle) == @intFromPtr(mgw.buffer.handle) and
                                            @intFromPtr(qmu.scales.handle) == @intFromPtr(muw.buffer.handle) and
                                            @intFromPtr(qmu.biases.handle) == @intFromPtr(muw.buffer.handle))
                                        {
                                            self.m1_sh_route_defer = .{ .scalar_w = sl.w, .scalar_out = sl.out, .logits = rt.logits };
                                            self.force_barrier = true;
                                            m1_deferred_glu = true;
                                        }
                                    }
                                }
                            }
                        }
                        if (!m1_deferred_glu and trace == null and self.tap == null and T == 1 and row0 == 0 and self.m1_sh_glu_defer == null and
                            step == .glu and step_i + 1 < self.steps.len and self.steps[step_i + 1] == .op)
                        {
                            const gi = step.glu;
                            const l0 = self.program.ops[gi].linear;
                            const l1 = self.program.ops[gi + 1].linear;
                            const b = self.program.ops[gi + 2].binary;
                            const next_op = self.program.ops[self.steps[step_i + 1].op];
                            if (next_op == .mlx_expert_gate_up and !l0.input_bf16 and !l1.input_bf16 and
                                b.kind == .mul and b.a_act == .silu and b.b_act == .identity and
                                l0.x.width == 2048 and l0.out.width % 8 == 0)
                            {
                                const egu = next_op.mlx_expert_gate_up;
                                const inter_gu = egu.out.width / egu.top_k;
                                if (egu.x.state == l0.x.state and egu.x.col == l0.x.col and egu.x.width == l0.x.width and
                                    inter_gu == l0.out.width and self.words(l0.x).off % 4 == 0)
                                {
                                    const shg = self.bound[l0.w];
                                    const shu = self.bound[l1.w];
                                    const mgw = self.bound[egu.gate_w];
                                    const muw = self.bound[egu.up_w];
                                    if (shg.quant != null and shu.quant != null and mgw.quant != null and muw.quant != null) {
                                        const qsg = shg.quant.?; const qsu = shu.quant.?;
                                        const qmg = mgw.quant.?; const qmu = muw.quant.?;
                                        if (qsg.bits == 4 and qsg.group_size == 64 and qsg.scale_dtype == 2 and qsg.bias_dtype == 2 and
                                            qsu.bits == 4 and qsu.group_size == 64 and qsu.scale_dtype == 2 and qsu.bias_dtype == 2 and
                                            qmg.bits == 4 and qmg.group_size == 64 and qmg.scale_dtype == 2 and qmg.bias_dtype == 2 and
                                            qmu.bits == 4 and qmu.group_size == 64 and qmu.scale_dtype == 2 and qmu.bias_dtype == 2 and
                                            @intFromPtr(qsg.scales.handle) == @intFromPtr(shg.buffer.handle) and
                                            @intFromPtr(qsg.biases.handle) == @intFromPtr(shg.buffer.handle) and
                                            @intFromPtr(qsu.scales.handle) == @intFromPtr(shu.buffer.handle) and
                                            @intFromPtr(qsu.biases.handle) == @intFromPtr(shu.buffer.handle) and
                                            @intFromPtr(qmg.scales.handle) == @intFromPtr(mgw.buffer.handle) and
                                            @intFromPtr(qmg.biases.handle) == @intFromPtr(mgw.buffer.handle) and
                                            @intFromPtr(qmu.scales.handle) == @intFromPtr(muw.buffer.handle) and
                                            @intFromPtr(qmu.biases.handle) == @intFromPtr(muw.buffer.handle))
                                        {
                                            self.m1_sh_glu_defer = .{ .g_w = l0.w, .u_w = l1.w, .out = b.out };
                                            self.force_barrier = true;
                                            m1_deferred_glu = true;
                                        }
                                    }
                                }
                            }
                        }
                        if (!m1_deferred_glu) try encodeFused(self, step, row0, T - row0);
                        if (self.moe_down_deferred != null) try self.flushDeferredMoeReduce();
                        if (!keep_group) self.moe_group_ready = null;
                    },
                }
            }
            if (early_on) {
                const disp = self.ctx.stats().dispatches - before.dispatches;
                const threshold: u64 = if (flushed_early == 0) early_at else if (flushed_early == 1 and early2_at > 0) early2_at else 0;
                if (threshold > 0 and disp >= threshold) {
                    try gpu.flushAsync(self.ctx);
                    flushed_early += 1;
                    new_chunk = true;
                    skipped_barrier = false;
                    self.force_barrier = false;
                }
            }
            const end = first + step.len();
            if (self.embed_override) |ov| {
                const hook = self.program.embed_hook orelse self.program.traces[0];
                if (!embed_override_done and hook.after_op < end) {
                    embed_override_done = true;
                    self.ctx.nano_dispatch_flags = null;
                    const v = hook.view;
                    const dst = self.words(v);
                    var sp: gpu.Params = .{
                        .rows = T,
                        .row0 = 0,
                        .x = 0,
                        .xs = ov.width,
                        .y = dst.off,
                        .ys = dst.stride,
                        .n = ov.width,
                        .flags = gpu.flag_round_out,
                    };
                    try gpu.dispatch(self.ctx, "mk_scatter_embeds", &.{ self.arena, ov.buffer, ov.row_map }, &sp, @as(usize, T) * ov.width, 256);
                    self.force_barrier = true;
                }
            }
            if (self.capture) |cap| {
                if (inline_capture) {
                    for (cap.trace_indices, 0..) |ti, slot| {
                        const tr = self.program.traces[ti];
                        if (tr.after_op >= first and tr.after_op < end) {
                            const w = self.words(tr.view);
                            self.ctx.nano_dispatch_flags = null;
                            if (!metal.is_cuda and cap.stream_count > 1) {
                                var cp: gpu.Params = .{
                                    .rows = cap.rows,
                                    .row0 = cap.dst_row0,
                                    .pos = cap.row0,
                                    .x = w.off,
                                    .xs = w.stride,
                                    .y = @intCast(slot * cap.width),
                                    .ys = cap.stride,
                                    .n = cap.width,
                                    .heads = cap.stream_count,
                                };
                                try gpu.dispatch(self.ctx, "mk_stream_mean_capture", &.{ self.arena, cap.dest }, &cp, @as(usize, cap.rows) * cap.width, 256);
                            } else {
                                const vec4_ok = !metal.is_cuda and (tr.view.width % 4 == 0 and w.off % 4 == 0 and w.stride % 4 == 0 and (slot * cap.width) % 4 == 0 and cap.stride % 4 == 0);
                                const unit_n: u32 = if (vec4_ok) tr.view.width / 4 else tr.view.width;
                                var cp: gpu.Params = .{
                                    .rows = cap.rows,
                                    .row0 = cap.dst_row0,
                                    .pos = cap.row0,
                                    .x = w.off,
                                    .xs = w.stride,
                                    .y = @intCast(slot * cap.width),
                                    .ys = cap.stride,
                                    .n = unit_n,
                                };
                                try gpu.dispatch(self.ctx, if (vec4_ok) "mk_capture_vec4" else "mk_copy_slot", &.{ self.arena, cap.dest }, &cp, @as(usize, cap.rows) * unit_n, 256);
                            }
                            self.force_barrier = true;
                        }
                    }
                    if (cap.include_final_norm) {
                        const dfn = self.program.draft_final_norm.?;
                        if (dfn.after_op >= first and dfn.after_op < end) {
                            const w = self.words(dfn.view);
                            const slot = cap.trace_indices.len;
                            const vec4_ok = !metal.is_cuda and (dfn.view.width % 4 == 0 and w.off % 4 == 0 and w.stride % 4 == 0 and (slot * cap.width) % 4 == 0 and cap.stride % 4 == 0);
                            const unit_n: u32 = if (vec4_ok) dfn.view.width / 4 else dfn.view.width;
                            var cp: gpu.Params = .{
                                .rows = cap.rows,
                                .row0 = cap.dst_row0,
                                .pos = cap.row0,
                                .x = w.off,
                                .xs = w.stride,
                                .y = @intCast(slot * cap.width),
                                .ys = cap.stride,
                                .n = unit_n,
                            };
                            self.ctx.nano_dispatch_flags = null;
                            try gpu.dispatch(self.ctx, if (vec4_ok) "mk_capture_vec4" else "mk_copy_slot", &.{ self.arena, cap.dest }, &cp, @as(usize, cap.rows) * unit_n, 256);
                            self.force_barrier = true;
                        }
                    }
                }
            }
            if (self.tap) |tap| try self.tapStep(tap, step, T);
            if (trace) |t| while (next_trace < self.program.traces.len and self.program.traces[next_trace].after_op < end) : (next_trace += 1) {
                try self.ctx.finish();
                const v = self.program.traces[next_trace].view;
                const w = self.words(v);
                if (metal.is_cuda) {
                    for (0..T) |r| {
                        const dst = t.data[(next_trace * T + r) * t.width ..][0..v.width];
                        try self.arena.download(self.ctx, (@as(usize, w.off) + r * w.stride) * @sizeOf(f32), std.mem.sliceAsBytes(dst));
                    }
                } else {
                    const floats = self.arena.floats();
                    for (0..T) |r| {
                        const dst = t.data[(next_trace * T + r) * t.width ..][0..t.width];
                        @memcpy(dst[0..v.width], floats[w.off + r * w.stride ..][0..v.width]);
                    }
                }
            };
        }
        try self.flushDeferredMoeReduce();
        if (self.capture) |cap| {
            if (!inline_capture) {
                self.ctx.nano_dispatch_flags = null;
            const total_slots = cap.trace_indices.len + @as(usize, @intFromBool(cap.include_final_norm));
            if (total_slots >= 2 and total_slots <= 6) {
                var cx: gpu.ParamsX = .{
                    .p = .{ .rows = cap.rows, .row0 = cap.dst_row0, .pos = cap.row0, .ys = cap.stride },
                    .count = @intCast(total_slots),
                    .act_a = if (cap.width % 4 == 0 and cap.stride % 4 == 0) 1 else 0,
                };
                var max_w: u32 = 0;
                for (cap.trace_indices, 0..) |ti, slot| {
                    const v = self.program.traces[ti].view;
                    const w = self.words(v);
                    if (v.width % 4 != 0 or w.off % 4 != 0 or w.stride % 4 != 0) cx.act_a = 0;
                    cx.mat[slot] = .{ .w = slot * cap.width, .m = v.width, .y = w.off, .ys = w.stride };
                    max_w = @max(max_w, v.width);
                }
                if (cap.include_final_norm) {
                    const v = self.program.draft_final_norm.?.view;
                    const w = self.words(v);
                    const slot = cap.trace_indices.len;
                    if (v.width % 4 != 0 or w.off % 4 != 0 or w.stride % 4 != 0) cx.act_a = 0;
                    cx.mat[slot] = .{ .w = slot * cap.width, .m = v.width, .y = w.off, .ys = w.stride };
                    max_w = @max(max_w, v.width);
                }
                const unit_w: u32 = if (cx.act_a != 0) max_w / 4 else max_w;
                cx.p.n = unit_w;
                try gpu.dispatch(self.ctx, "mk_copy_slots4", &.{ self.arena, cap.dest }, &cx, @as(usize, cap.rows) * unit_w, 256);
            } else {
                for (cap.trace_indices, 0..) |ti, slot| {
                    const v = self.program.traces[ti].view;
                    const w = self.words(v);
                    var p: gpu.Params = .{
                        .rows = cap.rows,
                        .row0 = cap.dst_row0,
                        .pos = cap.row0,
                        .x = w.off,
                        .xs = w.stride,
                        .y = @intCast(slot * cap.width),
                        .ys = cap.stride,
                        .n = v.width,
                    };
                    try gpu.dispatch(self.ctx, "mk_copy_slot", &.{ self.arena, cap.dest }, &p, @as(usize, cap.rows) * v.width, 256);
                }
                if (cap.include_final_norm) {
                    const v = self.program.draft_final_norm.?.view;
                    const w = self.words(v);
                    const slot = cap.trace_indices.len;
                    var p: gpu.Params = .{
                        .rows = cap.rows,
                        .row0 = cap.dst_row0,
                        .pos = cap.row0,
                        .x = w.off,
                        .xs = w.stride,
                        .y = @intCast(slot * cap.width),
                        .ys = cap.stride,
                        .n = v.width,
                    };
                    try gpu.dispatch(self.ctx, "mk_copy_slot", &.{ self.arena, cap.dest }, &p, @as(usize, cap.rows) * v.width, 256);
                }
            }
            }
        }
        } // end if (!graph_hit)
        if (capturing_graph) {
            self.cuda_graph_bucket_end = 0;
            try self.ctx.graphEndAndLaunch();
            capturing_graph = false;
        }
        const t_encoded = io.now() catch 0; // decode climb 2
        if (trace == null and self.tap == null) {
            if (!wait_finish) {
                try gpu.flushAsync(self.ctx);
            } else {
                const verify_spin = self.knobs.d2_spin;
                if (flushed_early > 0 or verify_spin) {
                    try gpu.finishWait(self.ctx, verify_spin, null);
                    if (gpu.pending(self.ctx) != 0) try gpu.drain(self.ctx, 0);
                } else {
                    try self.ctx.finish();
                }
            }
        } else {
            try self.ctx.finish();
        }
        const t_done = io.now() catch 0; // decode climb 2
        const after = self.ctx.stats();
        self.last = .{ .dispatches = after.dispatches - before.dispatches, .submissions = after.submissions - before.submissions, .gpu_seconds = after.gpu_seconds - before.gpu_seconds, .encode_seconds = t_encoded - t_begin, .wait_seconds = t_done - t_encoded };
        if (want_gdn_tape) {
            self.gdn_committed_pos = self.position;
            self.gdn_tape_curr_idx ^= 1;
            self.gdn_tape_valid_end = self.position + T;
            self.gdn_tape_active = true;
        } else if (self.gdn_tapes != null) {
            self.gdn_committed_pos = self.position + T;
            self.gdn_tape_valid_end = self.position + T;
            self.gdn_tape_active = false;
        }
        if (slot_positions == null) {
            self.last_batch_start = self.position;
            self.last_batch_rows = T;
            self.position += T;
        }
        if (self.mrope_enabled) self.mrope_cursor = next_mrope_cursor;
        if (self.tap) |tap| tap.forwards += 1;
        self.out_first = out_first;
        self.out_end = T;
    }

    /// Copy what a tapped step produced (see `Tap`). Steps other than an attention or
    /// a router are not looked at.
    fn tapStep(self: *Engine, tap: *Tap, step: plan.Step, T: u32) !void {
        const i = switch (step) {
            .op, .relative_gate => |i| i,
            else => return,
        };
        switch (self.program.ops[i]) {
            .relative_attention => |a| {
                try self.ctx.finish();
                const o = self.words(a.out);
                const floats = self.arena.floats();
                if (tap.forwards == 0) try tap.windows.append(tap.gpa, a.window);
                tap.heads = a.heads;
                for (0..T) |r| for (0..a.heads) |h| {
                    var sum: f64 = 0;
                    for (floats[o.off + r * o.stride + h * a.dim ..][0..a.dim]) |x| sum += @as(f64, x) * x;
                    try tap.norms.append(tap.gpa, @floatCast(@sqrt(sum)));
                };
                if (tap.attention) try self.tapAttention(tap, a, T);
            },
            .route_topk => |r| {
                try self.ctx.finish();
                const o = self.words(r.out);
                const floats = self.arena.floats();
                tap.top_k = r.top_k;
                for (0..T) |row| try tap.routes.appendSlice(tap.gpa, floats[o.off + row * o.stride ..][0 .. 2 * r.top_k]);
            },
            else => {},
        }
    }

    /// Tap.attention: what mk_relative_attention computes for each row and head, again on
    /// the host in f64: the softmax over the visible keys and the sink, its weighted sum of
    /// values (compared with the engine's output), and the weights averaged over the heads.
    fn tapAttention(self: *Engine, tap: *Tap, a: anytype, T: u32) !void {
        const arena = self.arena.floats();
        const q = self.words(a.q);
        const bias = self.words(a.bias);
        const sink = self.words(a.sink);
        const o = self.words(a.out);
        const capacity = self.stateCapacity(a.keys);
        const keys = self.caches[a.keys].?.floats();
        const values = self.caches[a.values].?.floats();
        const width = a.kv_heads * a.dim;
        const group = a.heads / a.kv_heads;
        const first_weight = tap.weights.items.len;
        const first_sink = tap.sinks.items.len;
        try tap.weights.appendNTimes(tap.gpa, 0, @as(usize, T) * tap.context);
        try tap.sinks.appendNTimes(tap.gpa, 0, T);
        const per_head = 1.0 / @as(f64, @floatFromInt(a.heads));
        for (0..T) |r| {
            const position: u32 = self.position + @as(u32, @intCast(r));
            if (position >= tap.context) return error.TapContextTooSmall;
            const first: u32 = if (a.window != 0 and position + 1 > a.window) position + 1 - a.window else 0;
            const count = position + 1 - first;
            try tap.scratch.resize(tap.gpa, count);
            const scores = tap.scratch.items;
            const row_weights = tap.weights.items[first_weight + r * tap.context ..][0..tap.context];
            for (0..a.heads) |h| {
                const kvh = h / group;
                const qp = arena[q.off + r * q.stride + h * a.dim ..][0..a.dim];
                const sink_logit: f64 = arena[sink.off + r * sink.stride + h];
                var maximum = sink_logit;
                for (0..count) |j| {
                    const slot = (first + j) % capacity;
                    const kp = keys[slot * width + kvh * a.dim ..][0..a.dim];
                    var dot: f64 = 0;
                    for (qp, kp) |x, y| dot += @as(f64, x) * y;
                    const distance = position - (first + @as(u32, @intCast(j)));
                    const relative: f64 = if (distance < a.relative_extent) arena[bias.off + r * bias.stride + h * a.relative_extent + distance] else 0;
                    scores[j] = dot * a.scale + relative;
                    maximum = @max(maximum, scores[j]);
                }
                var denominator = @exp(sink_logit - maximum);
                for (scores) |*s| {
                    s.* = @exp(s.* - maximum);
                    denominator += s.*;
                }
                tap.sinks.items[first_sink + r] += @floatCast(@exp(sink_logit - maximum) / denominator * per_head);
                for (0..count) |j| row_weights[first + j] += @floatCast(scores[j] / denominator * per_head);
                const out = arena[o.off + r * o.stride + h * a.dim ..][0..a.dim];
                for (0..a.dim) |d| {
                    var acc: f64 = 0;
                    for (0..count) |j| acc += scores[j] / denominator * values[((first + j) % capacity) * width + kvh * a.dim + d];
                    tap.worst = @max(tap.worst, @as(f32, @floatCast(@abs(acc - out[d]))));
                }
            }
        }
    }

    /// All-vocabulary logits of batch row `row` of the last forward.
    pub fn logits(self: *Engine, row: u32) ![]const f32 {
        if (row < self.out_first or row >= self.out_end) return error.NoLogitsForRow;
        // decode climb 2 (d2_gate): a gated forward's logits are the host's copy; the
        // arena's go to the forward waiting at the gate as soon as it runs.
        if (self.d2_last != null) if (self.d2_logits) |kept| {
            try self.d2Keep();
            return kept;
        };
        // Otherwise the last forward's buffer must have completed.
        if (gpu.pending(self.ctx) > @intFromBool(self.d2_ahead != null)) try gpu.drain(self.ctx, @intFromBool(self.d2_ahead != null));
        const w = self.words(self.program.logits);
        const slot = if (self.compact_logits) row - self.out_first else row;
        if (metal.is_cuda) {
            const dst = self.host_logits.?;
            try self.arena.download(self.ctx, (@as(usize, w.off) + @as(usize, slot) * w.stride) * @sizeOf(f32), std.mem.sliceAsBytes(dst));
            return dst;
        }
        return self.arena.floats()[w.off + slot * w.stride ..][0..self.program.logits.width];
    }
    /// Arena word layout `(off, stride)` for GPU argmax token ids per row.
    pub fn nextTokenView(self: *const Engine) struct { off: u32, stride: u32 } {
        const w = self.words(self.program.next);
        return .{ .off = w.off, .stride = w.stride };
    }
    /// GPU argmax of batch row `row`; non-finite logits are an error.
    pub fn next(self: *const Engine, row: u32) !u32 {
        if (row < self.out_first or row >= self.out_end) return error.NoLogitsForRow;
        const w = self.words(self.program.next);
        const id: u32 = self.d2_last orelse if (metal.is_cuda) blk: {
            var v: u32 = 0;
            try self.arena.download(self.ctx, (@as(usize, w.off) + @as(usize, row) * w.stride) * @sizeOf(u32), std.mem.asBytes(&v));
            break :blk v;
        } else self.arena.structs(u32)[w.off + row * w.stride]; // decode climb 2 (d2_gate)
        if (id >= self.program.meta.vocab) return error.NonFiniteLogits;
        return id;
    }

    /// Batch read GPU argmax token ids for rows [0, count).
    pub fn nextBatch(self: *const Engine, count: u32, out: []u32) !void {
        if (count == 0) return;
        if (out.len < count) return error.InvalidOutputRows;
        if (self.out_first > 0 or count > self.out_end) return error.NoLogitsForRow;
        const w = self.words(self.program.next);
        if (metal.is_cuda and w.stride == 1 and self.d2_last == null) {
            try self.arena.download(self.ctx, @as(usize, w.off) * @sizeOf(u32), std.mem.sliceAsBytes(out[0..count]));
            for (out[0..count]) |id| {
                if (id >= self.program.meta.vocab) return error.NonFiniteLogits;
            }
            return;
        }
        for (0..count) |r| {
            out[r] = try self.next(@intCast(r));
        }
    }

    pub fn quantParams(p: *gpu.Params, w: weights.Weight) void {
        p.w = w.tensor.offset;
        p.dtype = @backingInt(w.tensor.dtype);
        if (w.quant) |q| {
            p.s = q.scale_offset;
            p.b = q.bias_offset;
            p.sdtype = q.scale_dtype;
            p.bdtype = q.bias_dtype;
            p.bits = q.bits;
            p.group = q.group_size;
        }
    }
    pub fn quantBuffers(w: weights.Weight) [3]metal.Buffer {
        return if (w.quant) |q| .{ w.buffer, q.scales, q.biases } else .{ w.buffer, w.buffer, w.buffer };
    }

    // ---- prefill objective (prefill search) ----
    /// Prepare rows [row0, row0 + rows) of view `x` for the matrix-matrix
    /// kernels (once while they stay unchanged); returns the xsum word offset.
    fn prepare(self: *Engine, x: ir.View, row0: u32, rows: u32) !u32 {
        const key: PrepKey = .{ .state = x.state, .col = x.col, .width = x.width, .row0 = row0, .rows = rows };
        if (self.prep_key) |k| if (std.meta.eql(k, key)) return self.prep_xsum;
        const v = self.words(x);
        var p: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = self.position, .x = v.off, .xs = v.stride, .n = x.width, .z = self.prep_xsum };
        try gpu.dispatch(self.ctx, "mk_q4_prep", &.{ self.arena, self.prep.? }, &p, @as(usize, rows) * (x.width / 16), 256);
        self.prep_key = key;
        return self.prep_xsum;
    }
    /// A dispatch wrote `out`: the prepared rows are stale if they overlap it.
    fn prepWritten(self: *Engine, out: ir.View) void {
        if (self.prep_key) |k| if (k.state == out.state and k.col < out.col + out.width and out.col < k.col + k.width) {
            self.prep_key = null;
        };
        if (self.nax_x_key) |k| if (k.state == out.state and k.col < out.col + out.width and out.col < k.col + k.width) {
            self.nax_x_key = null;
        };
    }

    // ---- climb 2, exact prefill ----
    /// Prepare rows [row0, row0 + rows) of `x` (unless `x2prep` holds them) and run
    /// the matrix-unit linear with operands `p`.
    fn x2Linear(self: *Engine, x: ir.View, qb: [3]metal.Buffer, p: *gpu.Params, row0: u32, rows: u32) !void {
        const key: PrepKey = .{ .state = x.state, .col = x.col, .width = x.width, .row0 = row0, .rows = rows };
        const fresh = if (self.x2_key) |k| !std.meta.eql(k, key) else true;
        try exact2.encodeLinear(self.ctx, qb, self.arena, self.x2prep.?, p, fresh, self.knobs.x2_half);
        self.x2_key = key;
    }
    /// A dispatch wrote `out`: the matrix-unit prep is stale if it overlaps it.
    fn x2Written(self: *Engine, out: ir.View) void {
        if (self.x2_key) |k| if (k.state == out.state and k.col < out.col + out.width and out.col < k.col + k.width) {
            self.x2_key = null;
        };
        if (self.nax_x_key) |k| if (k.state == out.state and k.col < out.col + out.width and out.col < k.col + k.width) {
            self.nax_x_key = null;
        };
    }

    fn canPairExpertBf16(self: *const Engine, eu: @FieldType(ir.Op, "expert_gate_up"), ed: @FieldType(ir.Op, "expert_down"), rows: u32) bool {
        if (!self.knobs.expert_bf16_io or !std.meta.eql(eu.out, ed.x) or !std.meta.eql(eu.routes, ed.routes)) return false;
        if (eu.experts != ed.experts or eu.top_k != ed.top_k or eu.round != .bf16 or !ed.input_bf16) return false;
        const u_v = self.words(eu.x);
        const u_o = self.words(eu.out);
        const d_o = self.words(ed.out);
        const u_n = eu.out.width / eu.top_k;
        const u_k = eu.x.width;
        const d_k = ed.x.width / ed.top_k;
        const d_n = ed.out.width;
        if (d_k != u_n or u_n % 4 != 0 or u_o.off % 4 != 0 or u_o.stride % 4 != 0) return false;
        const u_w = self.bound[eu.bank.payload];
        const d_w = self.bound[ed.bank.payload];
        const u_nvfp4 = eu.bank.amax != null;
        const d_nvfp4 = ed.bank.amax != null;
        if (rows == 1) {
            return self.knobs.expert_nvfp4_fast and u_v.off % 4 == 0 and u_v.stride % 4 == 0 and
                eu.top_k <= 8 and u_k % 256 == 0 and u_w.tensor.offset % 8 == 0 and
                d_n % 4 == 0 and d_k % 128 == 0 and
                (if (d_nvfp4) eu.top_k == 8 and d_w.tensor.offset % 8 == 0 else eu.top_k <= 8 and d_w.tensor.offset % 4 == 0);
        }
        if (rows <= 8 and self.knobs.expert_nvfp4_fast and self.knobs.expert_compact_tiles and self.expert_tiles != null and
            eu.experts <= 512 and u_k % 256 == 0 and d_k % 128 == 0 and u_n % 4 == 0 and d_n % 4 == 0 and
            u_v.off % 4 == 0 and u_v.stride % 4 == 0 and d_o.off % 4 == 0 and d_o.stride % 4 == 0 and
            eu.top_k <= 8 and u_w.tensor.offset % 8 == 0 and
            (if (d_nvfp4) d_w.tensor.offset % 8 == 0 else d_w.tensor.offset % 4 == 0))
        {
            return true;
        }
        if (rows < 2 or self.expert_tiles == null) return false;
        const tile_rows = expertTileRows(self.knobs);
        const rem = rows % tile_rows;
        if (rem != 0 and rem < 2) return false;
        const chunk_rows = @min(rows, tile_rows);
        const tile = self.expert_tiles.?;
        return self.knobs.expert_mlx_scale and self.knobs.expert_block_m64n64 and eu.input_bf16 and
            ed.round == .bf16 and d_n % 64 == 0 and d_k % 64 == 0 and d_o.off % 4 == 0 and d_o.stride % 4 == 0 and
            (d_nvfp4 or d_w.tensor.offset % 16 == 0) and
            u_k % 64 == 0 and (2 * u_n) % 64 == 0 and u_v.off % 4 == 0 and u_v.stride % 4 == 0 and
            (u_nvfp4 or u_w.tensor.offset % 16 == 0) and
            (@as(usize, chunk_rows) * u_k + 1) / 2 <= tile[1].wordLen();
    }

    fn expertBlockM64N64Kernel(down: bool, nvfp4: bool, bf16_io: bool, lut: bool, compact: bool) [:0]const u8 {
        const names = [_][:0]const u8{
            "mk_expert_block_up_mx64_m64",
            "mk_expert_block_down_mx64_m64",
            "mk_expert_block_up_nv64_m64",
            "mk_expert_block_down_nv64_m64",
            "mk_expert_block_up_mx64_m64_bf16",
            "mk_expert_block_down_mx64_m64_bf16",
            "mk_expert_block_up_nv64_m64_bf16",
            "mk_expert_block_down_nv64_m64_bf16",
            "mk_expert_block_up_mx64_m64_lut",
            "mk_expert_block_down_mx64_m64_lut",
            "mk_expert_block_up_nv64_m64_lut",
            "mk_expert_block_down_nv64_m64_lut",
            "mk_expert_block_up_mx64_m64_lut_bf16",
            "mk_expert_block_down_mx64_m64_lut_bf16",
            "mk_expert_block_up_nv64_m64_lut_bf16",
            "mk_expert_block_down_nv64_m64_lut_bf16",
            "mk_expert_block_up_mx64_m64_ct",
            "mk_expert_block_down_mx64_m64_ct",
            "mk_expert_block_up_nv64_m64_ct",
            "mk_expert_block_down_nv64_m64_ct",
            "mk_expert_block_up_mx64_m64_ct_bf16",
            "mk_expert_block_down_mx64_m64_ct_bf16",
            "mk_expert_block_up_nv64_m64_ct_bf16",
            "mk_expert_block_down_nv64_m64_ct_bf16",
            "mk_expert_block_up_mx64_m64_ct_lut",
            "mk_expert_block_down_mx64_m64_ct_lut",
            "mk_expert_block_up_nv64_m64_ct_lut",
            "mk_expert_block_down_nv64_m64_ct_lut",
            "mk_expert_block_up_mx64_m64_ct_lut_bf16",
            "mk_expert_block_down_mx64_m64_ct_lut_bf16",
            "mk_expert_block_up_nv64_m64_ct_lut_bf16",
            "mk_expert_block_down_nv64_m64_ct_lut_bf16",
        };
        const idx: usize = (@as(usize, @intFromBool(down)) << 0) |
            (@as(usize, @intFromBool(nvfp4)) << 1) |
            (@as(usize, @intFromBool(bf16_io)) << 2) |
            (@as(usize, @intFromBool(lut)) << 3) |
            (@as(usize, @intFromBool(compact)) << 4);
        return names[idx];
    }

    fn expertBlockM8N64Kernel(down: bool, nvfp4: bool, bf16_io: bool, lut: bool) [:0]const u8 {
        const names = [_][:0]const u8{
            "mk_expert_block_up_mx64_m8_ct",
            "mk_expert_block_down_mx64_m8_ct",
            "mk_expert_block_up_nv64_m8_ct",
            "mk_expert_block_down_nv64_m8_ct",
            "mk_expert_block_up_mx64_m8_ct_bf16",
            "mk_expert_block_down_mx64_m8_ct_bf16",
            "mk_expert_block_up_nv64_m8_ct_bf16",
            "mk_expert_block_down_nv64_m8_ct_bf16",
            "mk_expert_block_up_mx64_m8_ct_lut",
            "mk_expert_block_down_mx64_m8_ct_lut",
            "mk_expert_block_up_nv64_m8_ct_lut",
            "mk_expert_block_down_nv64_m8_ct_lut",
            "mk_expert_block_up_mx64_m8_ct_lut_bf16",
            "mk_expert_block_down_mx64_m8_ct_lut_bf16",
            "mk_expert_block_up_nv64_m8_ct_lut_bf16",
            "mk_expert_block_down_nv64_m8_ct_lut_bf16",
        };
        const idx: usize = (@as(usize, @intFromBool(down)) << 0) |
            (@as(usize, @intFromBool(nvfp4)) << 1) |
            (@as(usize, @intFromBool(bf16_io)) << 2) |
            (@as(usize, @intFromBool(lut)) << 3);
        return names[idx];
    }

    fn expertTileMode(self: *const Engine, rows: u32, experts: u32, top_k: u32) u8 {
        if (self.knobs.expert_nvfp4_fast and experts >= rows * top_k) {
            return if (rows >= 3) 2 else 1;
        }
        return 0;
    }

    fn expertGroupedKernel(down: bool, nvfp4: bool, bf16_io: bool, lut: bool, tile_mode: u8) [:0]const u8 {
        const standard = [_][:0]const u8{
            "mk_expert_grouped_up_mx",
            "mk_expert_grouped_down_mx",
            "mk_expert_grouped_up_nv16",
            "mk_expert_grouped_down_nv8",
            "mk_expert_grouped_up_mx_bf16",
            "mk_expert_grouped_down_mx_bf16",
            "mk_expert_grouped_up_nv16_bf16",
            "mk_expert_grouped_down_nv8_bf16",
            "mk_expert_grouped_up_mx_lut",
            "mk_expert_grouped_down_mx_lut",
            "mk_expert_grouped_up_nv16_lut",
            "mk_expert_grouped_down_nv8_lut",
            "mk_expert_grouped_up_mx_lut_bf16",
            "mk_expert_grouped_down_mx_lut_bf16",
            "mk_expert_grouped_up_nv16_lut_bf16",
            "mk_expert_grouped_down_nv8_lut_bf16",
        };
        const paired = [_][:0]const u8{
            "mk_expert_grouped_up_mx_pair",
            "mk_expert_grouped_down_mx_pair",
            "mk_expert_grouped_up_nv16_pair",
            "mk_expert_grouped_down_nv8_pair",
            "mk_expert_grouped_up_mx_pair_bf16",
            "mk_expert_grouped_down_mx_pair_bf16",
            "mk_expert_grouped_up_nv16_pair_bf16",
            "mk_expert_grouped_down_nv8_pair_bf16",
            "mk_expert_grouped_up_mx_pair_lut",
            "mk_expert_grouped_down_mx_pair_lut",
            "mk_expert_grouped_up_nv16_pair_lut",
            "mk_expert_grouped_down_nv8_pair_lut",
            "mk_expert_grouped_up_mx_pair_lut_bf16",
            "mk_expert_grouped_down_mx_pair_lut_bf16",
            "mk_expert_grouped_up_nv16_pair_lut_bf16",
            "mk_expert_grouped_down_nv8_pair_lut_bf16",
        };
        const quad = [_][:0]const u8{
            "mk_expert_grouped_up_mx_quad",
            "mk_expert_grouped_down_mx_quad",
            "mk_expert_grouped_up_nv16_quad",
            "mk_expert_grouped_down_nv8_quad",
            "mk_expert_grouped_up_mx_quad_bf16",
            "mk_expert_grouped_down_mx_quad_bf16",
            "mk_expert_grouped_up_nv16_quad_bf16",
            "mk_expert_grouped_down_nv8_quad_bf16",
            "mk_expert_grouped_up_mx_quad_lut",
            "mk_expert_grouped_down_mx_quad_lut",
            "mk_expert_grouped_up_nv16_quad_lut",
            "mk_expert_grouped_down_nv8_quad_lut",
            "mk_expert_grouped_up_mx_quad_lut_bf16",
            "mk_expert_grouped_down_mx_quad_lut_bf16",
            "mk_expert_grouped_up_nv16_quad_lut_bf16",
            "mk_expert_grouped_down_nv8_quad_lut_bf16",
        };
        const idx: usize = (@as(usize, @intFromBool(down)) << 0) |
            (@as(usize, @intFromBool(nvfp4)) << 1) |
            (@as(usize, @intFromBool(bf16_io)) << 2) |
            (@as(usize, @intFromBool(lut)) << 3);
        return switch (tile_mode) {
            2 => quad[idx],
            1 => paired[idx],
            else => standard[idx],
        };
    }

    fn expertVecKernel(comptime base_names: [4][:0]const u8, bf16_io: bool, lut: bool) [:0]const u8 {
        const idx: usize = (@as(usize, @intFromBool(bf16_io)) << 0) | (@as(usize, @intFromBool(lut)) << 1);
        return base_names[idx];
    }

    fn expertTileRows(knobs: knobs_mod.Knobs) u32 {
        if (knobs.expert_tile_rows != 0) return knobs.expert_tile_rows;
        return if (knobs.expert_mlx_scale) 512 else 128;
    }

    fn expertProjection(self: *Engine, kernel: [:0]const u8, bank: ir.PackedProjection, x: ir.View, routes: ir.View, out: ir.View, p: *gpu.ExpertParams, count: usize, input_bf16: bool) !void {
        // More rows than the route lists and partial sums hold: a tile of rows at a time.
        const tile_rows = expertTileRows(self.knobs);
        if (self.expert_tiles != null and p.rows > tile_rows) {
            const row0 = p.row0;
            const rows = p.rows;
            var off: u32 = 0;
            while (off < rows) : (off += tile_rows) {
                p.row0 = row0 + off;
                p.rows = @min(tile_rows, rows - off);
                try self.expertProjection(kernel, bank, x, routes, out, p, count, input_bf16);
            }
            p.row0 = row0;
            p.rows = rows;
            self.expert_routes = null; // the lists now hold the last tile's routes only
            return;
        }
        const prev_routes = self.expert_routes;
        self.expert_routes = null;
        const v = self.words(x);
        const r = self.words(routes);
        const o = self.words(out);
        const w = self.bound[bank.payload];
        const scales = self.bound[bank.scales];
        p.x = v.off;
        p.xs = v.stride;
        p.routes = r.off;
        p.rs = r.stride;
        p.y = o.off;
        p.ys = o.stride;
        p.w = w.tensor.offset;
        p.s = scales.tensor.offset;
        var amax = w.buffer;
        var denominator = w.buffer;
        if (bank.amax) |id| {
            const a = self.bound[id];
            p.nvfp4 = 1;
            p.amax = a.tensor.offset;
            amax = a.buffer;
            if (bank.denominator) |did| {
                const d = self.bound[did];
                p.denominator = d.tensor.offset;
                denominator = d.buffer;
            } else {
                p.denominator = 0;
                denominator = self.nvfp4_mlx_denom.?;
            }
        }
        const buffers = &.{ self.arena, w.buffer, scales.buffer, amax, denominator };
        const down = std.mem.eql(u8, kernel, "mk_expert_down");
        const projection_rows = p.n * @as(u32, if (down) 1 else 2);
        if (self.expert_tiles != null and p.rows >= 2 and p.rows <= 8 and self.knobs.expert_nvfp4_fast and
            self.knobs.expert_compact_tiles and p.experts <= 512 and p.top_k <= 8 and
            p.n % 4 == 0 and p.x % 4 == 0 and p.xs % 4 == 0 and
            (if (down) p.y % 4 == 0 and p.ys % 4 == 0 else true) and
            (if (!down) p.k % 256 == 0 and p.w % 8 == 0 else p.k % 128 == 0 and (if (p.nvfp4 != 0) p.w % 8 == 0 else p.w % 4 == 0)))
        {
            const tile = self.expert_tiles.?;
            const tile_mode = self.expertTileMode(p.rows, p.experts, p.top_k);
            const key: @TypeOf(self.expert_routes.?) = .{ .off = r.off, .stride = r.stride, .row0 = p.row0, .rows = p.rows, .experts = p.experts, .top_k = p.top_k, .compact = true, .tile_mode = tile_mode };
            const reusable = if (prev_routes) |prev| std.meta.eql(prev, key) else false;
            if (!reusable) {
                const tb_name: [:0]const u8 = switch (tile_mode) {
                    2 => "mk_expert_group_quad_tiles",
                    1 => "mk_expert_group_pair_tiles",
                    else => "mk_expert_group_tiles",
                };
                try gpu.dispatch(self.ctx, tb_name, &.{ self.arena, tile[0] }, p, 256, 256);
                self.ctx.nano_dispatch_flags = null;
            }
            self.expert_routes = key;
            const bf16_io = (if (down) self.expert_bf16_in else self.expert_bf16_out) and
                p.round_bf16 != 0 and (if (down) p.n % 4 == 0 and p.y % 4 == 0 and p.ys % 4 == 0 else true);
            const gname = expertGroupedKernel(down, p.nvfp4 != 0, bf16_io, self.knobs.expert_fp_lut, tile_mode);
            const max_tiles: usize = inkling_plan.moeMaxTiles(p.experts, p.rows * p.top_k);
            const col_units: usize = if (down) (p.n / 4) else if (p.nvfp4 != 0) (p.n / 4) else (p.n / 2);
            const lanes_per_unit: usize = if (down and p.nvfp4 != 0) 8 else 32;
            try gpu.dispatch(self.ctx, gname, &.{ self.arena, w.buffer, scales.buffer, amax, denominator, tile[0], tile[1] }, p, max_tiles * col_units * lanes_per_unit, 128);
            if (down) {
                try gpu.dispatch(self.ctx, "mk_expert_combine_sum4", &.{ self.arena, tile[1] }, p, @as(usize, p.rows) * (p.n / 4), 256);
            }
            return;
        }
        if (self.expert_tiles != null and p.rows >= 2 and p.rows <= expertTileRows(self.knobs) and p.k % 32 == 0 and projection_rows % 32 == 0) {
            const tile = self.expert_tiles.?;
            const block = self.knobs.expert_mlx_scale and input_bf16 and p.k % 64 == 0 and p.x % 4 == 0 and p.xs % 4 == 0 and (p.nvfp4 == 0 or p.w % 4 == 0);
            const block_m64n64 = block and self.knobs.expert_block_m64n64 and projection_rows % 64 == 0 and (p.nvfp4 != 0 or p.w % 16 == 0) and (down or (@as(usize, p.rows) * p.k + 1) / 2 <= tile[1].wordLen());
            const compact = block_m64n64 and self.knobs.expert_compact_tiles and p.experts <= 512;
            const key: @TypeOf(self.expert_routes.?) = .{ .off = r.off, .stride = r.stride, .row0 = p.row0, .rows = p.rows, .experts = p.experts, .top_k = p.top_k, .compact = compact };
            const reusable = if (prev_routes) |prev| std.meta.eql(prev, key) else false;
            if (!reusable) {
                if (compact) {
                    try gpu.dispatch(self.ctx, "mk_expert_group_tiles", &.{ self.arena, tile[0] }, p, 256, 256);
                } else if (block and self.knobs.expert_lists_split and p.rows >= 256) {
                    try gpu.dispatch(self.ctx, "mk_expert_row_counts", &.{ self.arena, tile[0] }, p, @as(usize, p.experts) * list_segments * 32, 128);
                    try gpu.dispatch(self.ctx, "mk_expert_row_fill", &.{ self.arena, tile[0] }, p, @as(usize, p.experts) * list_segments * 32, 128);
                } else if (block)
                    try gpu.dispatch(self.ctx, "mk_expert_row_lists_simd", &.{ self.arena, tile[0] }, p, @as(usize, p.experts) * 32, 128)
                else
                    try gpu.dispatch(self.ctx, "mk_expert_row_lists", &.{ self.arena, tile[0] }, p, p.experts, 32);
                self.ctx.nano_dispatch_flags = null;
            }
            // Both list builders produce the same row-major route order. IR
            // validation forbids an expert operation's output aliasing routes.
            self.expert_routes = key;
            const bf16_io = block_m64n64 and (if (down) self.expert_bf16_in else self.expert_bf16_out) and
                p.round_bf16 != 0 and (if (down) p.n % 4 == 0 and p.y % 4 == 0 and p.ys % 4 == 0 else true);
            const wide = self.knobs.expert_wide_k and p.k % 128 == 0;
            const bf16_storage = self.knobs.expert_bf16_tiles and input_bf16 and p.nvfp4 != 0 and p.k % 128 == 0;
            const name: [:0]const u8 = if (block_m64n64)
                (if (compact and p.rows <= 8)
                    expertBlockM8N64Kernel(down, p.nvfp4 != 0, bf16_io, self.knobs.expert_fp_lut)
                else
                    expertBlockM64N64Kernel(down, p.nvfp4 != 0, bf16_io, self.knobs.expert_fp_lut, compact))
            else if (block)
                (if (p.nvfp4 != 0)
                    (if (down) "mk_expert_block_down_nv" else "mk_expert_block_up_nv")
                else
                    (if (down) "mk_expert_block_down_mx" else "mk_expert_block_up_mx"))
            else if (bf16_storage)
                (if (down) "mk_expert_down_bf16" else "mk_expert_gate_up_bf16")
            else if (wide)
                (if (down) "mk_expert_down_wide" else "mk_expert_gate_up_wide")
            else
                (if (down) "mk_expert_down_mm" else "mk_expert_gate_up_mm");
            if (block_m64n64 and !down) {
                try gpu.dispatch(self.ctx, "mk_pack_rows_bf16", &.{ self.arena, tile[1] }, p, @as(usize, p.rows) * (p.k / 4), 256);
                self.ctx.nano_dispatch_flags = null;
            }
            const threads: usize = 128;
            const col_tiles: usize = if (block_m64n64) projection_rows / 64 else projection_rows / 32;
            if (compact) {
                const max_tiles: usize = inkling_plan.moeMaxTiles(p.experts, p.rows * p.top_k);
                try gpu.dispatch(self.ctx, name, &.{ self.arena, w.buffer, scales.buffer, amax, denominator, tile[0], tile[1] }, p, max_tiles * col_tiles * threads, threads);
            } else {
                const parts: usize = if (block_m64n64)
                    (if (p.rows >= 2048) 8 else if (p.rows >= 256) 4 else if (p.rows >= 64) 2 else 1)
                else if (block and p.rows >= 128)
                    4
                else if (block and p.rows >= 64)
                    2
                else
                    1;
                try gpu.dispatch(self.ctx, name, &.{ self.arena, w.buffer, scales.buffer, amax, denominator, tile[0], tile[1] }, p, @as(usize, p.experts) * col_tiles * threads * parts, threads);
            }
            if (down) {
                if (bf16_io) {
                    try gpu.dispatch(self.ctx, "mk_expert_combine_mm_bf16", &.{ self.arena, tile[1] }, p, @as(usize, p.rows) * (p.n / 4), 256);
                } else {
                    try gpu.dispatch(self.ctx, "mk_expert_combine_mm", &.{ self.arena, tile[1] }, p, @as(usize, p.rows) * p.n, 256);
                }
            }
        } else if (self.knobs.expert_nvfp4_fast and p.rows == 1 and p.n % 4 == 0 and p.x % 4 == 0 and p.xs % 4 == 0 and
            !down and p.top_k <= 8 and p.k % 256 == 0 and p.w % 8 == 0)
        {
            const lut = self.knobs.expert_fp_lut;
            const bf16_io = self.expert_bf16_out;
            if (p.nvfp4 != 0) {
                const simds = @as(usize, p.top_k) * (p.n / 4);
                const kname = expertVecKernel(.{ "mk_expert_gate_up_nv16", "mk_expert_gate_up_nv16_bf16", "mk_expert_gate_up_nv16_lut", "mk_expert_gate_up_nv16_lut_bf16" }, bf16_io, lut);
                try gpu.dispatch(self.ctx, kname, buffers, p, simds * 32, 128);
            } else {
                const simds = @as(usize, p.top_k) * (p.n / 2);
                const kname = expertVecKernel(.{ "mk_expert_gate_up_mx_vec", "mk_expert_gate_up_mx_bf16", "mk_expert_gate_up_mx_lut", "mk_expert_gate_up_mx_lut_bf16" }, bf16_io, lut);
                try gpu.dispatch(self.ctx, kname, buffers, p, simds * 32, 256);
            }
        } else if (self.knobs.expert_nvfp4_fast and p.rows == 1 and p.n % 4 == 0 and p.x % 4 == 0 and p.xs % 4 == 0 and
            down and p.k % 128 == 0 and (if (p.nvfp4 != 0) p.top_k == 8 and p.w % 8 == 0 else p.top_k <= 8 and p.w % 4 == 0))
        {
            const lut = self.knobs.expert_fp_lut;
            const bf16_io = self.expert_bf16_in;
            if (p.nvfp4 != 0) {
                const kname = expertVecKernel(.{ "mk_expert_down_nv8", "mk_expert_down_nv8_bf16", "mk_expert_down_nv8_lut", "mk_expert_down_nv8_lut_bf16" }, bf16_io, lut);
                try gpu.dispatch(self.ctx, kname, buffers, p, @as(usize, p.n / 4) * 64, 64);
            } else {
                const kname = expertVecKernel(.{ "mk_expert_down_mx_vec", "mk_expert_down_mx_bf16", "mk_expert_down_mx_lut", "mk_expert_down_mx_lut_bf16" }, bf16_io, lut);
                try gpu.dispatch(self.ctx, kname, buffers, p, @as(usize, p.n / 4) * 256, 256);
            }
        } else if (self.knobs.expert_simd and self.knobs.expert_wide_dot and p.top_k <= 8 and projection_rows % 4 == 0 and
            (if (p.nvfp4 != 0) p.k % 16 == 0 and p.w % 4 == 0 else p.k % 32 == 0))
        {
            const name: [:0]const u8 = if (down) "mk_expert_down_dot8" else "mk_expert_gate_up_dot8";
            const groups = @as(usize, p.rows) * (if (down) (count / 4) * 8 else count / 2);
            try gpu.dispatch(self.ctx, name, buffers, p, groups * 32, 256);
        } else if (self.knobs.expert_simd and p.top_k <= 8) {
            const name: [:0]const u8 = if (down) "mk_expert_down_simd" else if (self.knobs.expert_gate_pair and p.nvfp4 != 0) "mk_expert_gate_up_pair" else "mk_expert_gate_up_simd";
            try gpu.dispatch(self.ctx, name, buffers, p, @as(usize, p.rows) * count * (if (down) @as(usize, 256) else 32), 256);
        } else try gpu.dispatch(self.ctx, kernel, buffers, p, @as(usize, p.rows) * count, 256);
    }

    /// The reference schedule: exactly one dispatch per op.
    fn encode(self: *Engine, op: ir.Op, row0: u32, rows: u32) !void {
        return self.encodeRound(op, row0, rows, false);
    }

    fn encodeRound(self: *Engine, op: ir.Op, row0: u32, rows: u32, round_out: bool) !void {
        if (op != .linear) self.nax_x_key = null;
        if (op != .expert_gate_up and op != .expert_down) {
            self.expert_routes = null;
            self.expert_up_bf16 = null;
        }
        var p: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = self.position, .flags = if (round_out) gpu.flag_round_out else 0 };
        switch (op) {
            .embed => |e| {
                const w = self.bound[e.table];
                quantParams(&p, w);
                const t = self.words(e.tokens);
                const o = self.words(e.out);
                p.x = t.off;
                p.xs = t.stride;
                p.y = o.off;
                p.ys = o.stride;
                p.n = e.out.width;
                if (e.round == .bf16) p.flags |= gpu.flag_round_bf16;
                const qb = quantBuffers(w);
                try gpu.dispatch(self.ctx, "mk_embed", &.{ qb[0], qb[1], qb[2], self.arena }, &p, @as(usize, rows) * p.n, 256);
            },
            .rmsnorm => |n| {
                const x = self.words(n.x);
                const o = self.words(n.out);
                p.x = x.off;
                p.xs = x.stride;
                p.y = o.off;
                p.ys = o.stride;
                p.n = n.group;
                p.heads = n.x.width / n.group;
                p.eps = n.eps;
                if (n.round_normalized == .bf16) p.flags |= gpu.flag_round_bf16;
                if (n.add_one) p.flags |= gpu.flag_add_one;
                if (n.per_channel) p.flags |= gpu.flag_full_weight;
                var wbuf = self.arena;
                if (n.weight) |id| {
                    const w = self.bound[id];
                    p.w = w.tensor.offset;
                    p.dtype = @backingInt(w.tensor.dtype);
                    p.flags |= gpu.flag_has_weight;
                    wbuf = w.buffer;
                }
                const tg = gpu.normThreads(n.group);
                const dtype_ok = if (n.weight) |id|
                    ((self.bound[id].tensor.dtype == .bf16 and p.w % 2 == 0) or
                        (self.bound[id].tensor.dtype == .f16 and p.w % 2 == 0) or
                        (self.bound[id].tensor.dtype == .f32 and p.w % 4 == 0))
                else
                    true;
                const align_ok = !n.add_one and !n.per_channel and p.n % 4 == 0 and x.off % 4 == 0 and x.stride % 4 == 0 and o.off % 4 == 0 and o.stride % 4 == 0 and
                    (if (n.per_group_weight) p.n <= 16 * tg else dtype_ok and p.n <= 4 * tg);
                if (n.per_group_weight) {
                    const kname: [:0]const u8 = if (align_ok) "mk_rmsnorm_per_group_vec" else "mk_rmsnorm_per_group";
                    try gpu.dispatch(self.ctx, kname, &.{ wbuf, self.arena }, &p, @as(usize, rows) * p.heads * tg, tg);
                } else {
                    const fast = self.knobs.rmsnorm_fast and align_ok;
                    try gpu.dispatch(self.ctx, if (fast) "mk_rmsnorm_vec" else "mk_rmsnorm", &.{ wbuf, self.arena }, &p, @as(usize, rows) * p.heads * tg, tg);
                }
            },
            .linear => |l| {
                const w = self.bound[l.w];
                quantParams(&p, w);
                const x = self.words(l.x);
                const o = self.words(l.out);
                const orig_row0 = row0;
                const rebase_logits = self.compact_logits and l.out.state == self.program.logits.state and orig_row0 > 0;
                if (rebase_logits) {
                    p.row0 = 0;
                    p.x = x.off + orig_row0 * x.stride;
                    p.y = o.off;
                } else {
                    p.x = x.off;
                    p.y = o.off;
                }
                p.xs = x.stride;
                p.ys = o.stride;
                p.n = l.x.width;
                p.m = l.out.width;
                if (metal.is_cuda and l.input_bf16) p.flags |= gpu.flag_round_bf16;
                const qb = quantBuffers(w);
                const lfm3_or_d1 = self.tree_spec != null or self.d1_mask != null or self.d1_delta_active or
                    std.mem.eql(u8, self.program.meta.model_type, "lfm3") or
                    std.mem.eql(u8, self.program.meta.model_type, "lfm3_vl");
                const fp16_w_entry: ?u64 = if (!metal.is_cuda and @import("builtin").os.tag != .ios and self.nax_enabled and
                    (rows >= 64 or ((self.d1_mask != null or (self.d1_delta_active and self.fp16_w_buf != null)) and rows >= 32)) and p.n % 64 == 0 and p.m > 1 and self.fp16_w_allowed) blk:
                {
                    if (try self.ensureFp16Weights()) {
                        if (self.fp16_w_off) |offs| {
                            const off = offs[l.w];
                            if (off != std.math.maxInt(u64)) break :blk off;
                        }
                    }
                    break :blk null;
                } else null;
                const lfm3_linear_ok = !metal.is_cuda and @import("builtin").os.tag != .ios and self.knobs.q4_verify_mma and lfm3_or_d1 and
                    p.m > 1 and p.w % 4 == 0 and p.s % 2 == 0 and p.b % 2 == 0 and
                    (p.sdtype == 1 or p.sdtype == 2) and p.sdtype == p.bdtype and
                    !l.input_bf16 and (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and
                    p.x % 4 == 0 and p.xs % 4 == 0;
                if (fp16_w_entry) |w_off| {
                    const nax_round_in = l.input_bf16 or (p.flags & gpu.flag_round_bf16) != 0;
                    const nax_round_out = (p.flags & gpu.flag_round_out) != 0;
                    const prev_flags = self.ctx.nano_dispatch_flags;
                    self.ctx.nano_dispatch_flags = null;
                    defer self.ctx.nano_dispatch_flags = prev_flags;
                    self.force_barrier = true;
                    const fp16_buf = self.fp16_w_buf.?;
                    var mp = p;
                    mp.w = w_off;
                    mp.flags = if (nax_round_out) gpu.flag_round_out else 0;
                    if (rows <= 64) {
                        const pad_r: u32 = (rows + 31) & ~@as(u32, 31);
                        const xb = try self.castF16X(l.x, x.off, x.stride, orig_row0, rows, p.n, pad_r, nax_round_in);
                        mp.pad_r = pad_r;
                        const threads = (@as(usize, pad_r) / 32) * ((@as(usize, p.m) + 63) / 64) * 128;
                        try gpu.dispatch(self.ctx, "mk_m4_f16_dev_32x64", &.{ fp16_buf, xb, self.arena }, &mp, threads, 128);
                    } else {
                        const pad_r: u32 = (rows + 63) & ~@as(u32, 63);
                        const xb = try self.castF16X(l.x, x.off, x.stride, orig_row0, rows, p.n, pad_r, nax_round_in);
                        mp.pad_r = pad_r;
                        const threads = (@as(usize, pad_r) / 64) * ((@as(usize, p.m) + 127) / 128) * 128;
                        try gpu.dispatch(self.ctx, "mk_m4_f16_dev_64x128", &.{ fp16_buf, xb, self.arena }, &mp, threads, 128);
                    }
                    self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (lfm3_linear_ok and self.nax_enabled and rows >= 17 and p.bits == 4 and p.n % 64 == 0 and
                    ((p.group == 64 and (p.sdtype == 1 or p.sdtype == 2)) or (p.group == 32 and p.sdtype == 2)))
                {
                    const bm: u32 = if (rows >= 64) 64 else 32;
                    const pad_r: u32 = (rows + bm - 1) & ~(bm - 1);
                    const prev_flags = self.ctx.nano_dispatch_flags;
                    self.ctx.nano_dispatch_flags = null;
                    defer self.ctx.nano_dispatch_flags = prev_flags;
                    self.force_barrier = true;
                    const xb = try self.castF16X(l.x, x.off, x.stride, orig_row0, rows, p.n, pad_r, false);
                    var mp = p;
                    mp.pad_r = pad_r;
                    mp.pad_k = 0;
                    const kn: [:0]const u8 = if (p.group == 64 and p.sdtype == 1)
                        (if (bm == 64) "mk_m4_q4_g64_f16_mac_64x64" else "mk_m4_q4_g64_f16_mac_32x64")
                    else if (p.group == 64 and p.sdtype == 2)
                        (if (bm == 64) "mk_m4_q4_g64_bf16_mac_64x64" else "mk_m4_q4_g64_bf16_mac_32x64")
                    else
                        (if (bm == 64) "mk_m4_q4_g32_bf16_mac_64x64" else "mk_m4_q4_g32_bf16_mac_32x64");
                    const threads = (@as(usize, pad_r) / bm) * ((@as(usize, p.m) + 63) / 64) * 128;
                    try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], xb, self.arena }, &mp, threads, 128);
                    self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (lfm3_linear_ok and p.group == 64 and p.bits == 4 and p.n % 64 == 0 and
                    ((rows >= 9 and rows <= 16) or
                        (rows >= 2 and rows <= 8 and (p.sdtype == 1 or (p.m > 2048 and p.m < 32768)))))
                {
                    p.pad_k = 0;
                    const is_bf16 = (p.sdtype == 2);
                    if (p.m <= 512) {
                        const kn: [:0]const u8 = if (is_bf16) "mk_lfm3_q4_dspark_m16_bf16_nt1_s8" else "mk_lfm3_q4_dspark_m16_f16_nt1_s8";
                        try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena, self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                    } else if (p.m <= 2048) {
                        const kn: [:0]const u8 = if (is_bf16) "mk_lfm3_q4_dspark_m16_bf16_nt2_s8" else "mk_lfm3_q4_dspark_m16_f16_nt2_s8";
                        try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena, self.arena }, &p, ((@as(usize, p.m) + 15) / 16) * 256, 256);
                    } else {
                        const kn: [:0]const u8 = if (is_bf16) "mk_lfm3_q4_dspark_m16_bf16_nt4_s4" else "mk_lfm3_q4_dspark_m16_f16_nt4_s4";
                        try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena, self.arena }, &p, ((@as(usize, p.m) + 31) / 32) * 128, 128);
                    }
                    self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (lfm3_linear_ok and p.group == 32 and p.bits == 4 and p.sdtype == 2 and rows >= 2 and rows <= 16 and p.n % 32 == 0) {
                    p.pad_k = 0;
                    if (p.m <= 2048) {
                        try gpu.dispatch(self.ctx, "mk_lfm3_q4_g32_dspark_m16_bf16_nt1_s8", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 15) / 16) * 256, 256);
                    } else {
                        try gpu.dispatch(self.ctx, "mk_lfm3_q4_g32_dspark_m16_bf16_nt2_s8", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 31) / 32) * 256, 256);
                    }
                    self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (lfm3_linear_ok and p.group == 32 and p.bits == 8 and p.sdtype == 2 and rows >= 2 and rows <= 16 and p.n % 32 == 0) {
                    p.pad_k = 0;
                    if (p.m % 64 == 0) {
                        try gpu.dispatch(self.ctx, "mk_lfm3_q8_g32_dspark_m16_bf16_nt4_s4", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 63) / 64) * 128, 128);
                    } else {
                        try gpu.dispatch(self.ctx, "mk_lfm3_q8_g32_dspark_m16_bf16_nt2_s8", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 31) / 32) * 256, 256);
                    }
                    self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (!metal.is_cuda and self.knobs.q4_verify_mma and rows >= 2 and rows <= 8 and verifyQ4MmaWeight(w, p.n) and p.x % 4 == 0 and p.xs % 4 == 0) {
                    p.pad_k = 0;
                    if (l.input_bf16) p.flags |= gpu.flag_round_bf16;
                    p.flags |= rows8PadFlag(self, l.x, orig_row0, l.input_bf16);
                    const fast_q4 = (p.flags & gpu.flag_rows8_pad) != 0 and (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and p.sdtype == 2 and p.bdtype == 2;
                    const stream_q4 = (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and p.sdtype == 2 and p.bdtype == 2;
                    const al16 = p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0;
                    if (p.n == 8192 and p.m <= 512) {
                        if (stream_q4 and rows <= 4) {
                            const k: [:0]const u8 = if (al16) "mk_q4_g64_fp32_stream_sk16_bn1_r4_al16" else "mk_q4_g64_fp32_stream_sk16_bn1_r4";
                            try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, @as(usize, p.m) * 256, 256);
                        } else if (stream_q4 and rows >= 5) {
                            const k: [:0]const u8 = if (al16) "mk_q4_g64_fp32_stream_sk4_bn2_r8_al16" else "mk_q4_g64_fp32_stream_sk4_bn2_r8";
                            try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 1) / 2) * 128, 128);
                        } else {
                            const k = if (fast_q4) "mk_q4_g64_fp32_mma_intg_sk16_bn8_u4_fast" else "mk_q4_g64_fp32_mma_intg_sk16_bn8";
                            try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 512, 512);
                        }
                    } else if (p.n >= 512 and p.n % 512 == 0 and p.m <= 512) {
                        try gpu.dispatch(self.ctx, "mk_q4_g64_verify_sk4_fast", &.{ qb[0], qb[1], qb[2], self.arena }, &p, @as(usize, p.m) * 128, 128);
                    } else if (p.n == 512 and p.m > 512) {
                        if (self.verify_dspark_v2 and stream_q4 and al16 and rows >= 2 and rows <= 8) {
                            try gpu.dispatch(self.ctx, "mk_m1_q4_verify_dspark_nt1_s4", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 128, 128);
                        } else if (stream_q4 and al16 and p.m % 4 == 0 and (!self.wide_gpu or rows <= 4)) {
                            try gpu.dispatch(self.ctx, "mk_m1_linear_q4_k512_v8_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 64, 64);
                        } else if (stream_q4 and rows <= 4) {
                            const k: [:0]const u8 = if (al16) "mk_q4_g64_fp32_stream_k512_r4_al16" else "mk_q4_g64_fp32_stream_k512_r4";
                            try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 128, 128);
                        } else {
                            const k: [:0]const u8 = if (fast_q4)
                                (if (al16) "mk_q4_g64_fp32_mma_intg_sk4_bn8_u4_fast_al16" else "mk_q4_g64_fp32_mma_intg_sk4_bn8_u4_fast")
                            else
                                "mk_q4_g64_fp32_mma_intg_sk4_bn8";
                            try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 128, 128);
                        }
                    } else if (p.n >= 2048 and p.n % 512 == 0 and p.m > 512 and p.m <= 2048) {
                        if (stream_q4 and al16 and rows >= 2 and rows <= 8 and p.n % 256 == 0 and
                            (if (std.c.getenv("NANO_VERIFY_DSPARK")) |v| v[0] != '0' else true))
                        {
                            if (self.verify_dspark_v2 and p.m >= 1024) {
                                try gpu.dispatch(self.ctx, "mk_m1_q4_verify_dspark_nt4_s8", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 31) / 32) * 256, 256);
                            } else {
                                try gpu.dispatch(self.ctx, "mk_m1_q4_verify_dspark_nt2_s8", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 15) / 16) * 256, 256);
                            }
                        } else if (!self.wide_gpu and stream_q4 and al16 and rows >= 4 and rows <= 8 and p.n % 256 == 0) {
                            try gpu.dispatch(self.ctx, "mk_m1_linear_regmma_8s_nt1_k256_h2_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 63) / 64) * 256, 256);
                        } else if (!self.wide_gpu and stream_q4 and rows >= 4 and rows <= 8 and p.n % 512 == 0) {
                            const k: [:0]const u8 = if (al16) "mk_q4_g64_fp32_regmma_sk8_nt1_k64_al16" else "mk_q4_g64_fp32_regmma_sk8_nt1_k64";
                            try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                        } else if (stream_q4 and (rows == 2 or rows == 3) and p.n % 1024 == 0) {
                            const k: [:0]const u8 = if (rows == 2)
                                (if (al16) "mk_q4_g64_fp32_stream_r1_r2_al16" else "mk_q4_g64_fp32_stream_r1_r2")
                            else
                                (if (al16) "mk_q4_g64_fp32_stream_r1_r3_al16" else "mk_q4_g64_fp32_stream_r1_r3");
                            try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 3) / 4) * 128, 128);
                        } else if (fast_q4 and p.n % 1024 == 0) {
                            const k: [:0]const u8 = if (al16) "mk_q4_g64_fp32_mma_intg_sk8_bn8_u4_fast_al16" else "mk_q4_g64_fp32_mma_intg_sk8_bn8_u4_fast";
                            try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                        } else {
                            try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_intg_sk8_bn8", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                        }
                    } else if (p.n >= 2048 and p.n % 256 == 0 and p.m > 512 and p.m <= 2048) {
                        const k: [:0]const u8 = if (fast_q4 and p.n % 512 == 0)
                            (if (al16) "mk_q4_g64_fp32_mma_intg_sk4_bn8_u4_fast_al16" else "mk_q4_g64_fp32_mma_intg_sk4_bn8_u4_fast")
                        else
                            "mk_q4_g64_fp32_mma_intg_sk4_bn8";
                        try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 128, 128);
                    } else if (p.n % 64 == 0 and p.m >= 32768) {
                        if (stream_q4 and al16 and rows >= 2 and rows <= 8 and p.n % 128 == 0 and
                            (if (std.c.getenv("NANO_VERIFY_DSPARK")) |v| v[0] != '0' else true))
                        {
                            if (self.verify_dspark_v2) {
                                try gpu.dispatch(self.ctx, "mk_m1_q4_verify_dspark_nt4_s4", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 31) / 32) * 128, 128);
                            } else {
                                try gpu.dispatch(self.ctx, "mk_m1_q4_verify_dspark_nt4_s8", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 31) / 32) * 256, 256);
                            }
                        } else if (!self.wide_gpu and stream_q4 and al16 and p.n % 128 == 0) {
                            try gpu.dispatch(self.ctx, "mk_m1_linear_regmma_4s_nt4_k128_db_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 127) / 128) * 128, 128);
                        } else if (stream_q4 and p.n % 128 == 0) {
                            const k: [:0]const u8 = if (al16) "mk_q4_g64_fp32_regmma_4s_nt2_k128_db_al16" else "mk_q4_g64_fp32_regmma_4s_nt2_k128_db";
                            try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 63) / 64) * 128, 128);
                        } else if (fast_q4 and p.n % 128 == 0) {
                            try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_sk2_bn16_bk32_fast", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 15) / 16) * 64, 64);
                        } else {
                            try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_1s_bn32_bk16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 31) / 32) * 32, 32);
                        }
                    } else if (p.n % 64 == 0 and p.m > 256) {
                        if (fast_q4 and p.n % 128 == 0) {
                            try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_sk2_bn16_bk32_fast", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 15) / 16) * 64, 64);
                        } else {
                            try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_1s_bn16_bk32", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 15) / 16) * 32, 32);
                        }
                    } else if (p.m <= 512) {
                        try gpu.dispatch(self.ctx, "mk_mlx_q4_g64_verify_r1", &.{ qb[0], qb[1], qb[2], self.arena }, &p, @as(usize, p.m) * 32, 128);
                    } else {
                        const n_tiles: u32 = (p.m + 15) / 16;
                        try gpu.dispatch(self.ctx, "mk_mlx_q4_g64_s1_m8n16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, @as(usize, n_tiles) * 32, 32);
                    }
                    self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (!metal.is_cuda and self.knobs.q4_verify_mma and rows >= 9 and rows <= 16 and verifyQ4MmaWeight(w, p.n) and
                    !l.input_bf16 and (p.flags & gpu.flag_round_out) == 0 and
                    p.sdtype == 2 and p.bdtype == 2 and p.x % 4 == 0 and p.xs % 4 == 0 and
                    p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0 and
                    ((p.n >= 2048 and p.n % 512 == 0 and p.m > 512 and p.m <= 2048) or
                        (p.n == 512 and p.m > 512) or
                        (p.m >= 32768 and p.n % 64 == 0)))
                {
                    p.pad_k = 0;
                    if (p.m >= 32768 and p.n % 128 == 0) {
                        try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_regmma_4s_nt2_m16_k128_db_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 63) / 64) * 128, 128);
                    } else if (p.m >= 32768 and p.n % 64 == 0) {
                        try gpu.dispatch(self.ctx, "mk_m1_linear_regmma_4s_nt1_m16_k64_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 31) / 32) * 128, 128);
                    } else if (p.n == 512 and p.m > 512 and rows16PadOk(self, l.x, orig_row0, l.input_bf16)) {
                        try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_intg_sk4_bn8_m16_u4_fast_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 128, 128);
                    } else if (p.n == 512 and p.m > 512) {
                        try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_regmma_sk4_nt1_m16_k64_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 128, 128);
                    } else if (p.n >= 2048 and p.n % 1024 == 0 and rows16PadOk(self, l.x, orig_row0, l.input_bf16)) {
                        try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_intg_sk8_bn8_m16_u4_fast_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                    } else {
                        try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_regmma_sk8_nt1_m16_k64_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                    }
                    self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (!metal.is_cuda and self.knobs.q4_verify_mma and rows > 8 and verifyQ4MmaWeight(w, p.n) and p.sdtype == 2 and p.bdtype == 2 and
                    ((p.m == 1 and p.x % 4 == 0 and p.xs % 4 == 0) or
                        (p.m > 1 and mlxSplitK(rows, p.m, p.n, p.group) > 1 and (p.flags & gpu.flag_round_out) == 0 and p.x % 2 == 0 and p.xs % 2 == 0)))
                {
                    if (p.m == 1) {
                        const total = @as(usize, rows) * 32;
                        try gpu.dispatch(self.ctx, "mk_q4_prefill_col1_g64", &.{ qb[0], qb[1], qb[2], self.arena }, &p, total, @min(total, 128));
                    } else {
                        const base16_tgs = ((@as(usize, p.m) + 15) / 16) * ((@as(usize, rows) + 63) / 64);
                        var splits: u32 = 1;
                        if (self.splitk) |sbuf| if (base16_tgs < 64 and p.n >= 2048 and p.n % 64 == 0) {
                            const k_chunks = p.n / 64;
                            const cap_splits: u32 = @intCast(@min(@as(usize, 32), sbuf.wordLen() / (@as(usize, rows) * p.m)));
                            var cand: u32 = @min(cap_splits, k_chunks);
                            while (cand > 1) : (cand -= 1) {
                                if (k_chunks % cand == 0 and base16_tgs * cand <= 512 and base16_tgs * cand >= 128) {
                                    splits = cand;
                                    break;
                                }
                            }
                            if (splits == 1 and cap_splits >= 2) {
                                var c: u32 = @min(cap_splits, k_chunks);
                                while (c > 1) : (c -= 1) {
                                    if (k_chunks % c == 0 and base16_tgs * c <= 1024) {
                                        splits = c;
                                        break;
                                    }
                                }
                            }
                        };
                        if (splits > 1) {
                            const sbuf = self.splitk.?;
                            p.kind = splits;
                            p.dim = p.n / splits;
                            self.ctx.nano_dispatch_flags = null;
                            try gpu.dispatch(self.ctx, "mk_q4_mlx2_qmm_splitk_bf16_g64", &.{ qb[0], qb[1], qb[2], self.arena, sbuf }, &p, base16_tgs * splits * 64, 64);
                            try gpu.dispatch(self.ctx, "mk_mlx_splitk_accum", &.{ sbuf, self.arena }, &p, @as(usize, rows) * p.m, 256);
                            self.force_barrier = true;
                        } else if (rows > 8 and rows <= 64 and !l.input_bf16 and (p.flags & gpu.flag_round_out) == 0 and
                            p.n % 64 == 0 and p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0)
                        {
                            const tgs = ((@as(usize, p.m) + 15) / 16) * ((@as(usize, rows) + 31) / 32);
                            try gpu.dispatch(self.ctx, "mk_q4_g64_prefill_32x16_bk64_fp32_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, tgs * 64, 64);
                        } else if (rows > 128 and !l.input_bf16 and (p.flags & gpu.flag_round_out) == 0 and
                            p.n % 64 == 0 and p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0)
                        {
                            const tgs = ((@as(usize, p.m) + 31) / 32) * ((@as(usize, rows) + 63) / 64);
                            if (p.m <= 512) {
                                const k: [:0]const u8 = if (self.m1_tuned) "mk_m1_q4_g64_prefill_64x32_bk64_4s_f16f32_al16" else "mk_q4_g64_prefill_64x32_bk64_4s_f16f32_al16";
                                try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, tgs * 128, 128);
                            } else {
                                const k: [:0]const u8 = if (self.m1_tuned) "mk_m1_q4_g64_prefill_64x32_bk64_f16f32_al16" else "mk_q4_g64_prefill_64x32_bk64_f16f32_al16";
                                try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, tgs * 64, 64);
                            }
                        } else {
                            try gpu.dispatch(self.ctx, "mk_mlx2_qmm_bf16_g64", &.{ qb[0], qb[1], qb[2], self.arena }, &p, base16_tgs * 64, 64);
                        }
                    }
                    self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (self.knobs.q4_verify_mma and rows > 8 and rows <= 64 and p.m > 1 and verifyQ4MmaWeight(w, p.n) and
                    p.sdtype == 2 and p.bdtype == 2 and !l.input_bf16 and (p.flags & gpu.flag_round_out) == 0 and
                    p.n % 64 == 0 and p.x % 2 == 0 and p.xs % 2 == 0 and p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0)
                {
                    const tgs = ((@as(usize, p.m) + 15) / 16) * ((@as(usize, rows) + 31) / 32);
                    try gpu.dispatch(self.ctx, "mk_q4_g64_prefill_32x16_bk64_fp32_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, tgs * 64, 64);
                    self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (self.knobs.q4_verify_mma and rows > 128 and p.m > 1 and verifyQ4MmaWeight(w, p.n) and
                    p.sdtype == 2 and p.bdtype == 2 and !l.input_bf16 and (p.flags & gpu.flag_round_out) == 0 and
                    p.n % 64 == 0 and p.x % 2 == 0 and p.xs % 2 == 0 and p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0)
                {
                    const tgs = ((@as(usize, p.m) + 31) / 32) * ((@as(usize, rows) + 63) / 64);
                    if (p.m <= 512) {
                        const k: [:0]const u8 = if (self.m1_tuned) "mk_m1_q4_g64_prefill_64x32_bk64_4s_f16f32_al16" else "mk_q4_g64_prefill_64x32_bk64_4s_f16f32_al16";
                        try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, tgs * 128, 128);
                    } else {
                        const k: [:0]const u8 = if (self.m1_tuned) "mk_m1_q4_g64_prefill_64x32_bk64_f16f32_al16" else "mk_q4_g64_prefill_64x32_bk64_f16f32_al16";
                        try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, tgs * 64, 64);
                    }
                    self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (!metal.is_cuda and rows >= 2 and rows <= 8 and q4Fast(w, p.n) and p.group == 32 and p.n % 32 == 0 and
                    !l.input_bf16 and p.sdtype <= 2 and p.bdtype <= 2 and p.x % 4 == 0 and p.xs % 4 == 0)
                {
                    const al16 = p.w % 16 == 0;
                    const threads = ((@as(usize, p.m) + 15) / 16) * 128;
                    const kn: [:0]const u8 = if (al16) "mk_q4_g32_verify_dspark_nt2_s4_al16" else "mk_q4_g32_verify_dspark_nt2_s4";
                    try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, 128);
                    self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (!metal.is_cuda and rows > 1 and self.knobs.mlx_qmm2 and self.splitk != null and mlxApplies(w, p.n, p.m, rows) and mlx2Applies(&p, 64)) {
                    self.ctx.nano_dispatch_flags = null;
                    self.force_barrier = true;
                    try mlx2Linear(self.ctx, qb, self.arena, &p);
                    self.prepWritten(l.out);
                } else if (!metal.is_cuda and rows > 1 and self.splitk != null and mlxApplies(w, p.n, p.m, rows)) {
                    // prefill-mlx (mlx-arith tier): MLX's arithmetic, not the reference's.
                    self.ctx.nano_dispatch_flags = null;
                    self.force_barrier = true;
                    _ = try mlxLinear(self.ctx, qb, self.arena, self.splitk.?, &p);
                    self.prepWritten(l.out);
                } else if (!metal.is_cuda and rows > 1 and self.x2prep != null and q4Fast(w, p.n) and exact2.applies(p.sdtype, p.bdtype)) {
                    // climb 2, exact prefill
                    self.ctx.nano_dispatch_flags = null;
                    self.force_barrier = true;
                    if (rebase_logits) self.x2_key = null;
                    try self.x2Linear(l.x, qb, &p, p.row0, rows);
                    if (rebase_logits) self.x2_key = null else self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (!metal.is_cuda and rows > 1 and self.prep != null and q4Fast(w, p.n)) {
                    // prefill objective (prefill search)
                    self.ctx.nano_dispatch_flags = null;
                    self.force_barrier = true;
                    p.z = try self.prepare(l.x, orig_row0, rows);
                    const simds = ((@as(usize, p.m) + self.knobs.mm_rows - 1) / self.knobs.mm_rows) * ((@as(usize, rows) + self.knobs.mm_tokens - 1) / self.knobs.mm_tokens);
                    try gpu.dispatch(self.ctx, mmKernel("mk_mm_q4", self.knobs), &.{ qb[0], qb[1], qb[2], self.arena, self.prep.? }, &p, simds * 32, self.knobs.mm_group);
                    self.prepWritten(l.out);
                } else if (!metal.is_cuda and q4Fast(w, p.n)) {
                    if (rows == 1 and p.group == 32 and p.n % 32 == 0 and !l.input_bf16 and
                        p.sdtype <= 2 and p.bdtype <= 2 and p.x % 4 == 0 and p.xs % 4 == 0)
                    {
                        const al16 = p.w % 16 == 0;
                        const threads = ((@as(usize, p.m) + 3) / 4) * 32;
                        const kn: [:0]const u8 = if (al16) "mk_linear_q4_g32_r4_al16" else "mk_linear_q4_g32_r4";
                        try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, @min(threads, 128));
                        self.x2Written(l.out);
                        self.prepWritten(l.out);
                    } else if (rows == 1 and p.group == 64 and p.sdtype == 2 and p.bdtype == 2 and
                        (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and p.x % 4 == 0 and
                        ((p.n == 2048 and p.m >= 16) or p.n == 4096 or p.n == 512))
                    {
                        if (p.n == 2048 and p.m > 32768) {
                            const threads = ((@as(usize, p.m) + 7) / 8) * 32;
                            const al16 = (p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0);
                            const kn: [:0]const u8 = if (al16) "mk_m1_linear_q4_k2048_r8_al16" else "mk_m1_linear_q4_k2048_r8";
                            try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, @min(threads, 128));
                        } else if (p.n == 2048) {
                            const threads = ((@as(usize, p.m) + 3) / 4) * 32;
                            try gpu.dispatch(self.ctx, "mk_m1_linear_q4_k2048_r4", &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, @min(threads, 128));
                        } else if (p.n == 4096 and p.m % 8 == 0) {
                            const threads = (@as(usize, p.m) / 8) * 32;
                            const al16 = (p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0);
                            const kn: [:0]const u8 = if (al16) "mk_m1_linear_q4_k4096_r8_al16" else "mk_m1_linear_q4_k4096_r8";
                            try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, @min(threads, 64));
                        } else if (p.n == 4096) {
                            const threads = ((@as(usize, p.m) + 3) / 4) * 32;
                            try gpu.dispatch(self.ctx, "mk_m1_linear_q4_k4096_r4", &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, @min(threads, 128));
                        } else {
                            const threads = ((@as(usize, p.m) + 1) / 2) * 32;
                            try gpu.dispatch(self.ctx, "mk_m1_linear_q4_k512_r2", &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, @min(threads, 128));
                        }
                    } else {
                    const R = if (rows == 1) self.knobs.decode_rows else self.knobs.prefill_rows;
                    const TT = if (rows == 1) self.knobs.decode_tokens else self.knobs.prefill_tokens;
                    if (self.knobs.decode_q4_static and rows == 1 and TT == 1 and R == 1 and p.group == 64 and p.sdtype == 2 and p.bdtype == 2 and p.x % 4 == 0 and p.xs % 4 == 0) {
                        if (p.n == 8192 and p.m <= 512) {
                            try gpu.dispatch(self.ctx, "mk_linear_q4_fast_r1_k8192_sk4", &.{ qb[0], qb[1], qb[2], self.arena }, &p, @as(usize, p.m) * 128, 128);
                        } else if (p.n == 256 and p.m >= 1024) {
                            const threads = ((@as(usize, p.m) + 1) / 2) * 32;
                            try gpu.dispatch(self.ctx, "mk_linear_q4_fast_r2_k256", &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, @min(threads, self.knobs.linear_group));
                        } else if (p.n >= 1024 and p.n % 1024 == 0 and p.m >= 2048) {
                            try gpu.dispatch(self.ctx, "mk_linear_q4_t1_r4_shuf", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 15) / 16) * 128, 128);
                        } else {
                            const simds = @as(usize, p.m);
                            const kernel: [:0]const u8 = switch (p.n) {
                                256 => "mk_linear_q4_fast_r1_k256",
                                512 => "mk_linear_q4_fast_r1_k512",
                                2048 => "mk_linear_q4_fast_r1_k2048",
                                4096 => "mk_linear_q4_fast_r1_k4096",
                                8192 => "mk_linear_q4_fast_r1_k8192",
                                else => tileKernel("mk_linear_q4", R, TT),
                            };
                            try gpu.dispatch(self.ctx, kernel, &.{ qb[0], qb[1], qb[2], self.arena }, &p, simds * 32, self.knobs.linear_group);
                        }
                    } else {
                        const simds = ((@as(usize, p.m) + R - 1) / R) * ((@as(usize, rows) + TT - 1) / TT);
                        const kernel = if (self.knobs.decode_q4_static and rows == 1 and TT == 1 and p.group == 64 and p.sdtype == 2 and p.bdtype == 2 and R == 2) switch (p.n) {
                            256 => "mk_linear_q4_static_256",
                            512 => "mk_linear_q4_static_512",
                            2048 => "mk_linear_q4_static_2048",
                            4096 => "mk_linear_q4_static_4096",
                            7680 => "mk_linear_q4_static_7680",
                            8192 => "mk_linear_q4_static_8192",
                            else => tileKernel("mk_linear_q4", R, TT),
                        } else tileKernel("mk_linear_q4", R, TT);
                        try gpu.dispatch(self.ctx, kernel, &.{ qb[0], qb[1], qb[2], self.arena }, &p, simds * 32, self.knobs.linear_group);
                    }
                    }
                } else if (!metal.is_cuda and q8Fast(w, p.n) and !l.input_bf16) {
                    const al16 = p.w % 16 == 0;
                    if (rows == 1) {
                        if (p.m <= 1024 and p.n >= 2048) {
                            const kn: [:0]const u8 = if (al16) "mk_linear_q8_r1_sk4_al16" else "mk_linear_q8_r1_sk4";
                            try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena }, &p, @as(usize, p.m) * 128, 128);
                        } else {
                            const threads = ((@as(usize, p.m) + 3) / 4) * 32;
                            const kn: [:0]const u8 = if (al16) "mk_linear_q8_r4_al16" else "mk_linear_q8_r4";
                            try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, @min(threads, 128));
                        }
                    } else if (rows >= 2 and rows <= 8 and p.n % 32 == 0 and p.group >= 32 and p.group % 32 == 0 and p.x % 4 == 0 and p.xs % 4 == 0) {
                        if (p.m > 32768) {
                            const threads = ((@as(usize, p.m) + 31) / 32) * 32;
                            const kn: [:0]const u8 = if (al16) "mk_q8_verify_dspark_nt4_s1_al16" else "mk_q8_verify_dspark_nt4_s1";
                            try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, 32);
                        } else {
                            const threads = ((@as(usize, p.m) + 15) / 16) * 128;
                            const kn: [:0]const u8 = if (al16) "mk_q8_verify_dspark_nt2_s4_al16" else "mk_q8_verify_dspark_nt2_s4";
                            try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, 128);
                        }
                    } else if (rows <= 8 or p.n % 64 != 0) {
                        const threads = ((@as(usize, p.m) + 1) / 2) * 32;
                        const kn: [:0]const u8 = if (al16) "mk_linear_q8_verify_r2_al16" else "mk_linear_q8_verify_r2";
                        try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, @min(threads, 128));
                    } else {
                        const bm: usize = if (rows > 48) 64 else 32;
                        const tgs = ((@as(usize, p.m) + 15) / 16) * ((@as(usize, rows) + bm - 1) / bm);
                        const kn: [:0]const u8 = if (rows > 48)
                            (if (al16) "mk_q8_prefill_mma_64x16_al16" else "mk_q8_prefill_mma_64x16")
                        else
                            (if (al16) "mk_q8_prefill_mma_32x16_al16" else "mk_q8_prefill_mma_32x16");
                        try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena }, &p, tgs * 64, 64);
                    }
                    self.x2Written(l.out);
                    self.prepWritten(l.out);
                } else if (self.knobs.bf16_prefill_matrix and rows >= 16 and l.input_bf16 and
                    w.tensor.dtype == .bf16 and w.quant == null and p.m >= @as(u32, if (self.knobs.bf16_matrix_small) 64 else 512) and p.m % 64 == 0 and
                    p.n >= @as(u32, if (self.knobs.bf16_matrix_small) 32 else 512) and p.n % 32 == 0 and
                    w.tensor.offset % 8 == 0 and p.x % 4 == 0 and p.xs % 4 == 0)
                {
                    const tile: u32 = if (rows >= 128) 32 else 16;
                    const groups = @as(usize, p.m / 64) * ((rows + tile - 1) / tile);
                    const name: [:0]const u8 = if (tile == 32) "mk_bf16_prefill_matrix32" else "mk_bf16_prefill_matrix16";
                    try gpu.dispatch(self.ctx, name, &.{ w.buffer, self.arena }, &p, groups * 128, 128);
                } else if (self.knobs.bf16_linear_tile and w.tensor.dtype == .bf16 and w.quant == null and
                    self.knobs.bf16_decode_splitk and rows >= 1 and rows <= 8 and l.input_bf16 and
                    p.m <= 128 and p.n % 128 == 0 and ((metal.is_cuda and w.tensor.offset % 2 == 0) or w.tensor.offset % 8 == 0) and p.x % 4 == 0 and p.xs % 4 == 0)
                {
                    const splitk_vec8 = self.knobs.bf16_decode_wide and p.n % 256 == 0 and w.tensor.offset % 16 == 0;
                    const kname: [:0]const u8 = if (rows == 1)
                        (if (splitk_vec8) "mk_bf16_linear_splitk_vec8" else "mk_bf16_linear_splitk")
                    else
                        (if (splitk_vec8) "mk_bf16_linear_splitk_rows_vec8" else "mk_bf16_linear_splitk_rows");
                    try gpu.dispatch(self.ctx, kname, &.{ w.buffer, self.arena }, &p, @as(usize, p.m) * inkling_plan.splitk_threads, inkling_plan.splitk_threads);
                } else if (self.knobs.bf16_verify_mma and self.knobs.bf16_linear_tile and w.tensor.dtype == .bf16 and w.quant == null and
                    rows >= 1 and rows <= 8 and l.input_bf16 and p.m >= 16384 and p.n % 64 == 0 and ((metal.is_cuda and w.tensor.offset % 2 == 0) or w.tensor.offset % 16 == 0) and
                    p.x % 4 == 0 and p.xs % 4 == 0 and w.tensor.shape[0] >= ((p.m + 15) / 16) * 16)
                {
                    if (w.tensor.shape[0] >= ((p.m + 31) / 32) * 32) {
                        try gpu.dispatch(self.ctx, "mk_bf16_mma_m8n32_direct", &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 31) / 32) * 128, 128);
                    } else {
                        try gpu.dispatch(self.ctx, "mk_bf16_mma_m8n16_direct", &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 15) / 16) * 64, 64);
                    }
                } else if (self.knobs.bf16_verify_mma and self.knobs.bf16_linear_tile and
                    w.tensor.dtype == .bf16 and w.quant == null and
                    rows >= 1 and rows <= 8 and l.input_bf16 and p.m >= 512 and p.m <= 4096 and p.n >= 256 and
                    p.m % 8 == 0 and p.n % 64 == 0 and ((metal.is_cuda and w.tensor.offset % 2 == 0) or w.tensor.offset % 16 == 0) and
                    p.x % 4 == 0 and p.xs % 4 == 0)
                {
                    if (!metal.is_cuda and self.verify_dspark_v2 and rows >= 2 and p.n % 256 == 0) {
                        if (p.m >= 1024) {
                            try gpu.dispatch(self.ctx, "mk_m1_bf16_verify_dspark_nt2_s8_rin", &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 15) / 16) * 256, 256);
                        } else {
                            try gpu.dispatch(self.ctx, "mk_m1_bf16_verify_dspark_nt1_s8_rin", &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                        }
                    } else {
                        try gpu.dispatch(self.ctx, "mk_bf16_mma_m8n8_intg_splitk", &.{ self.arena, w.buffer, self.arena }, &p, @as(usize, p.m / 8) * 128, 128);
                    }
                } else if (self.knobs.bf16_verify_mma and self.knobs.bf16_linear_tile and self.splitk_mma != null and
                    w.tensor.dtype == .bf16 and w.quant == null and
                    rows >= 1 and rows <= 8 and l.input_bf16 and p.m >= 512 and p.m <= 4096 and p.n >= 512 and
                    p.m % 16 == 0 and p.n % 64 == 0 and ((metal.is_cuda and w.tensor.offset % 2 == 0) or w.tensor.offset % 16 == 0) and
                    p.x % 4 == 0 and p.xs % 4 == 0 and p.y % 4 == 0 and p.ys % 4 == 0 and
                    w.tensor.shape[0] >= ((p.m + 15) / 16) * 16)
                {
                    const n_tiles: u32 = p.m / 16;
                    const k_blocks: u32 = p.n / 64;
                    const desired: u32 = (384 + n_tiles - 1) / n_tiles;
                    const max_by_k: u32 = @max(@as(u32, 1), k_blocks / 4);
                    const splits: u32 = @min(@as(u32, 8), @min(desired, max_by_k));
                    p.taps = splits;
                    if (splits == 1) {
                        try gpu.dispatch(self.ctx, "df_bf16_mma_m8n16_direct", &.{ self.arena, w.buffer, self.arena }, &p, @as(usize, n_tiles) * 64, 64);
                    } else {
                        const sbuf = self.splitk_mma.?;
                        self.ctx.nano_dispatch_flags = null;
                        try gpu.dispatch(self.ctx, "df_bf16_mma_m8n16_direct", &.{ self.arena, w.buffer, sbuf }, &p, @as(usize, splits) * n_tiles * 64, 64);
                        try gpu.dispatch(self.ctx, "df_bf16_splitk_reduce", &.{ sbuf, self.arena }, &p, @as(usize, rows) * (p.m / 4), 256);
                        self.force_barrier = true;
                    }
                } else if (self.knobs.bf16_linear_tile and w.tensor.dtype == .bf16 and w.quant == null and p.m % 4 == 0 and p.n % 32 == 0 and
                    (l.input_bf16 or rows <= 8 or p.m < 16 or p.x % 4 != 0 or p.xs % 4 != 0))
                {
                    const tile = self.knobs.bf16_prefill_tile;
                    const full_tile = tile != 0 and rows % tile == 0;
                    const tiles = if (full_tile) rows / tile else if (rows == 1) rows else (rows + 3) / 4;
                    const vector = p.n % 128 == 0 and p.x % 4 == 0 and p.xs % 4 == 0 and ((metal.is_cuda and w.tensor.offset % 2 == 0) or w.tensor.offset % 8 == 0);
                    const wide8 = self.knobs.bf16_decode_wide and vector and p.n % 256 == 0 and w.tensor.offset % 16 == 0;
                    if (!metal.is_cuda and !l.input_bf16 and self.knobs.bf16_verify_mma and rows >= 2 and rows <= 8 and
                        p.n % 128 == 0 and w.tensor.offset % 8 == 0 and p.x % 4 == 0 and p.xs % 4 == 0)
                    {
                        const al16 = w.tensor.offset % 16 == 0;
                        if (p.m > 32768) {
                            const threads = ((@as(usize, p.m) + 31) / 32) * 32;
                            const kn: [:0]const u8 = if (al16) "mk_bf16_verify_dspark_fp32_nt4_s1_al16" else "mk_bf16_verify_dspark_fp32_nt4_s1";
                            try gpu.dispatch(self.ctx, kn, &.{ w.buffer, self.arena }, &p, threads, 32);
                        } else {
                            const threads = ((@as(usize, p.m) + 15) / 16) * 128;
                            const kn: [:0]const u8 = if (al16) "mk_bf16_verify_dspark_fp32_nt2_s4_al16" else "mk_bf16_verify_dspark_fp32_nt2_s4";
                            try gpu.dispatch(self.ctx, kn, &.{ w.buffer, self.arena }, &p, threads, 128);
                        }
                    } else if (rows >= 2 and rows <= 8 and wide8) {
                        try gpu.dispatch(self.ctx, "mk_bf16_linear_1xR_vec8", &.{ w.buffer, self.arena }, &p, @as(usize, p.m) * 32, self.knobs.linear_group);
                    } else if (rows >= 2 and rows <= 8 and vector and self.knobs.bf16_decode_vec) {
                        try gpu.dispatch(self.ctx, "mk_bf16_linear_2xR_vec", &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 1) / 2) * 32, self.knobs.linear_group);
                    } else {
                        const k: [:0]const u8 = if (rows == 1)
                            (if (wide8) "mk_bf16_linear_4x1_vec8" else if (self.knobs.bf16_decode_wide and vector and p.n % 256 == 0) "mk_bf16_linear_4x1_vec8_al8" else if (self.knobs.bf16_decode_vec and vector) "mk_bf16_linear_4x1_vec" else "mk_bf16_linear_4x1")
                        else if (full_tile) switch (tile) {
                            8 => if (self.knobs.bf16_prefill_matrix and vector and rows >= 16) "mk_bf16_linear_4x8_full_vec" else "mk_bf16_linear_4x8_full",
                            16 => "mk_bf16_linear_4x16_full",
                            32 => "mk_bf16_linear_4x32_full",
                            else => unreachable,
                        } else "mk_bf16_linear_4x4";
                        try gpu.dispatch(self.ctx, k, &.{ w.buffer, self.arena }, &p, @as(usize, p.m / 4) * tiles * 32, 128);
                    }
                } else if (!metal.is_cuda and w.tensor.dtype == .bf16 and w.quant == null and rows >= 9 and rows <= 16 and
                    !l.input_bf16 and (p.flags & gpu.flag_round_out) == 0 and
                    p.m <= 512 and p.n >= 512 and p.n % 1024 == 0 and p.x % 4 == 0 and p.xs % 4 == 0)
                {
                    const al16_w = p.w % 16 == 0;
                    const k: [:0]const u8 = if (al16_w) "mk_bf16_fp32_stream_sk4_r1_r16_al16" else "mk_bf16_fp32_stream_sk4_r1_r16";
                    try gpu.dispatch(self.ctx, k, &.{ w.buffer, self.arena }, &p, @as(usize, p.m) * 128, 128);
                } else if (!metal.is_cuda and rows >= 16 and w.tensor.dtype == .bf16 and w.quant == null and
                    p.m >= 16 and p.n % 32 == 0 and p.x % 4 == 0 and p.xs % 4 == 0)
                {
                    if (l.input_bf16) p.flags |= gpu.flag_round_bf16;
                    if (self.knobs.q4_verify_mma and p.n % 32 == 0 and p.w % 8 == 0 and !l.input_bf16 and
                        (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0)
                    {
                        const al16 = p.w % 16 == 0;
                        if (rows <= 64) {
                            const tgs = ((@as(usize, p.m) + 15) / 16) * ((@as(usize, rows) + 15) / 16);
                            const kn: [:0]const u8 = if (al16) "mk_bf16_prefill_16x16_bk32_fp32_al16" else "mk_bf16_prefill_16x16_bk32_fp32_al8";
                            try gpu.dispatch(self.ctx, kn, &.{ w.buffer, self.arena }, &p, tgs * 32, 32);
                        } else {
                            const tgs = ((@as(usize, p.m) + 15) / 16) * ((@as(usize, rows) + 63) / 64);
                            const kn: [:0]const u8 = if (al16) "mk_bf16_prefill_64x16_bk32_fp32_al16" else "mk_bf16_prefill_64x16_bk32_fp32_al8";
                            try gpu.dispatch(self.ctx, kn, &.{ w.buffer, self.arena }, &p, tgs * 64, 64);
                        }
                    } else {
                        const tgs = ((@as(usize, rows) + 15) / 16) * ((@as(usize, p.m) + 31) / 32);
                        try gpu.dispatch(self.ctx, "mk_bf16_prefill_mma_m16n32", &.{ w.buffer, self.arena }, &p, tgs * 128, 128);
                    }
                } else if (!metal.is_cuda and w.tensor.dtype == .bf16 and w.quant == null and rows >= 1 and rows <= 8 and
                    p.n >= 32 and p.n % 32 == 0 and p.x % 4 == 0 and p.xs % 4 == 0)
                {
                    if (l.input_bf16) p.flags |= gpu.flag_round_bf16;
                    p.flags |= rows8PadFlag(self, l.x, orig_row0, l.input_bf16);
                    if (rows == 1 and p.m <= 512 and p.n >= 512 and p.n % 256 == 0 and p.w % 16 == 0 and (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0) {
                        try gpu.dispatch(self.ctx, "mk_m1_bf16_decode_r1_nb", &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 1) / 2) * 64, 64);
                    } else if (rows == 1 and p.m <= 512 and p.n >= 512) {
                        try gpu.dispatch(self.ctx, "mk_bf16_decode_r1_sk2", &.{ w.buffer, self.arena }, &p, @as(usize, p.m) * 64, 64);
                    } else if (rows >= 2 and rows <= 8 and p.m <= 512 and p.n >= 512 and p.n % 512 == 0) {
                        const al16_w = p.w % 16 == 0;
                        if ((p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and p.n % 1024 == 0) {
                            if (self.verify_dspark_v2 and al16_w and p.x % 4 == 0 and p.xs % 4 == 0) {
                                try gpu.dispatch(self.ctx, "mk_m1_bf16_verify_dspark_nt1_s8", &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                            } else if (rows <= 4 and p.n % 2048 == 0) {
                                const k: [:0]const u8 = if (al16_w) "mk_bf16_fp32_stream_sk8_bn2_r4_al16" else "mk_bf16_fp32_stream_sk8_bn2_r4";
                                try gpu.dispatch(self.ctx, k, &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 1) / 2) * 256, 256);
                            } else {
                                const k: [:0]const u8 = if (al16_w) "mk_bf16_fp32_stream_sk4_r1_r8_al16" else "mk_bf16_fp32_stream_sk4_r1_r8";
                                try gpu.dispatch(self.ctx, k, &.{ w.buffer, self.arena }, &p, @as(usize, p.m) * 128, 128);
                            }
                        } else if ((p.flags & gpu.flag_rows8_pad) != 0 and (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0) {
                            try gpu.dispatch(self.ctx, "mk_bf16_fp32_mma_intg_sk8_bn4_128B_fast", &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 3) / 4) * 256, 256);
                        } else {
                            try gpu.dispatch(self.ctx, "mk_bf16_fp32_mma_intg_sk8_bn8", &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                        }
                    } else if (rows >= 2 and rows <= 8 and p.m <= 512 and p.n >= 512 and p.n % 256 == 0) {
                        try gpu.dispatch(self.ctx, "mk_bf16_fp32_mma_intg_sk4_bn8", &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 128, 128);
                    } else if (rows >= 2 and rows <= 8 and p.m <= 512 and p.n >= 512) {
                        try gpu.dispatch(self.ctx, "mk_bf16_verify_r1_sk4", &.{ w.buffer, self.arena }, &p, @as(usize, p.m) * 128, 128);
                    } else {
                        const threads = @as(usize, p.m) * 32;
                        try gpu.dispatch(self.ctx, "mk_bf16_verify_r1", &.{ w.buffer, self.arena }, &p, threads, @min(threads, 128));
                    }
                } else {
                    try gpu.dispatch(self.ctx, "mk_linear_generic", &.{ qb[0], qb[1], qb[2], self.arena }, &p, @as(usize, p.m) * rows * 32, 128);
                }
            },
            .binary => |b| {
                const a = self.words(b.a);
                const bb = self.words(b.b);
                const o = self.words(b.out);
                p.x = a.off;
                p.xs = a.stride;
                p.y = bb.off;
                p.ys = bb.stride;
                p.z = o.off;
                p.zs = o.stride;
                p.n = b.a.width;
                p.every = b.b_every;
                p.kind = @backingInt(b.kind);
                p.act_a = @backingInt(b.a_act);
                p.act_b = @backingInt(b.b_act);
                try gpu.dispatch(self.ctx, "mk_binary", &.{self.arena}, &p, @as(usize, rows) * p.n, 256);
            },
            .row_transform => |t| {
                const x = self.words(t.x);
                const y = self.words(t.out);
                p.x = x.off;
                p.xs = x.stride;
                p.y = y.off;
                p.ys = y.stride;
                p.n = t.out.width;
                p.flags = @backingInt(t.round);
                switch (t.transform) {
                    .copy => {},
                    .softcap => |cap| {
                        p.kind = 1;
                        p.scale = cap;
                    },
                    .log_position_scale => |s| {
                        p.kind = 2;
                        p.m = s.floor;
                        p.scale = s.alpha;
                    },
                }
                try gpu.dispatch(self.ctx, "mk_row_transform", &.{self.arena}, &p, @as(usize, rows) * p.n, 256);
            },
            .grouped_project => |g| {
                const x = self.words(g.x);
                const y = self.words(g.out);
                const w = self.bound[g.weight];
                if (w.quant != null or !w.tensor.dtype.isFloat()) return error.InvalidGroupedProjection;
                if (rows >= 1 and rows <= 8 and (rows == 1 or self.knobs.relative_long_fast) and
                    !(self.knobs.relative_tile_prefill and self.knobs.relative_long_fast and !self.knobs.lsa) and
                    self.relative_half != null and self.stripe_parts != null and self.bias16 == null and
                    !self.cur_traced and self.cur_out_first == 0 and self.tap == null)
                if (self.inline_bias_ok) |ok| if (ok[g.out.state]) {
                    self.inline_bias = .{
                        .state = g.out.state,
                        .r_off = x.off,
                        .r_stride = x.stride,
                        .w_buf = w.buffer,
                        .w_off = w.tensor.offset,
                        .row0 = row0,
                        .rows = rows,
                    };
                    self.force_barrier = true;
                    return;
                };
                p.w = w.tensor.offset;
                p.dtype = @backingInt(w.tensor.dtype);
                p.x = x.off;
                p.xs = x.stride;
                p.y = y.off;
                p.ys = y.stride;
                p.n = g.out.width;
                p.m = g.out.width / g.groups;
                p.dim = g.x.width / g.groups;
                p.flags = @backingInt(g.round);
                // Only distances at or below the last query position can be read.
                p.taps = if (g.causal_prefix) @min(p.m, if (self.cuda_graph_bucket_end != 0) self.cuda_graph_bucket_end else self.position + row0 + rows) else p.m;
                if (self.knobs.relative_bias_d8 and rows % 2 == 0 and p.dim == 16 and w.tensor.dtype == .bf16 and p.m % 8 == 0 and p.w % 2 == 0) {
                    // knobs.relative_bias16: a chunk's bias for the staged tiles, as 16-bit words.
                    const pack16 = if (self.bias16_ok) |ok| self.knobs.bf16_prefill_tile != 0 and rows % 4 == 0 and ok[g.out.state] and g.causal_prefix and g.round == .bf16 and rows >= min_tile_rows and self.tap == null else false;
                    if (pack16) self.bias16 = .{ .state = g.out.state, .row0 = row0, .rows = rows };
                    try gpu.dispatch(self.ctx, if (pack16) "mk_grouped_project_bf16d8_pack" else "mk_grouped_project_bf16d8", &.{ self.arena, w.buffer }, &p, @as(usize, rows / 2) * g.groups * ((p.taps + 7) / 8), 256);
                } else if (self.knobs.bf16_prefill_tile != 0 and rows % 4 == 0 and p.dim == 16 and w.tensor.dtype == .bf16 and p.w % 2 == 0) {
                    const pack16 = if (self.bias16_ok) |ok| ok[g.out.state] and g.causal_prefix and g.round == .bf16 and rows >= min_tile_rows and self.tap == null else false;
                    if (pack16) self.bias16 = .{ .state = g.out.state, .row0 = row0, .rows = rows };
                    try gpu.dispatch(self.ctx, if (pack16) "mk_grouped_project_bf16x4_pack" else "mk_grouped_project_bf16x4", &.{ self.arena, w.buffer }, &p, @as(usize, rows / 4) * g.groups * p.taps, 256);
                } else if (self.knobs.relative_bias_decode and rows >= 1 and p.dim == 16 and w.tensor.dtype == .bf16 and p.m % 8 == 0 and p.w % 2 == 0) {
                    const total_threads = @as(usize, rows) * g.groups * ((p.taps + 7) / 8);
                    try gpu.dispatch(self.ctx, "mk_grouped_project_bf16d8_row1", &.{ self.arena, w.buffer }, &p, total_threads, @min(total_threads, 128));
                } else
                    try gpu.dispatch(self.ctx, "mk_grouped_project", &.{ self.arena, w.buffer }, &p, @as(usize, rows) * g.groups * p.taps, 256);
            },
            .concat => |c| {
                const a = self.words(c.a);
                const b = self.words(c.b);
                const o = self.words(c.out);
                p.x = a.off;
                p.xs = a.stride;
                p.y = b.off;
                p.ys = b.stride;
                p.z = o.off;
                p.zs = o.stride;
                p.n = c.a.width;
                p.m = c.b.width;
                try gpu.dispatch(self.ctx, "mk_concat", &.{self.arena}, &p, @as(usize, rows) * (p.n + p.m), 256);
            },
            .activate => |a| {
                const x = self.words(a.x);
                const o = self.words(a.out);
                p.x = x.off;
                p.xs = x.stride;
                p.z = o.off;
                p.zs = o.stride;
                p.n = a.x.width;
                p.act_a = @backingInt(a.kind);
                p.scale = a.scale;
                try gpu.dispatch(self.ctx, "mk_activate", &.{self.arena}, &p, @as(usize, rows) * p.n, 256);
            },
            .softcapped_swiglu => |s| {
                const gate = self.words(s.gate);
                const up = self.words(s.up);
                const o = self.words(s.out);
                p.x = gate.off;
                p.xs = gate.stride;
                p.y = up.off;
                p.ys = up.stride;
                p.z = o.off;
                p.zs = o.stride;
                p.n = s.gate.width;
                p.eps = s.gate_cap;
                p.scale = s.up_cap;
                p.flags = if (s.round == .bf16) gpu.flag_round_bf16 else 0;
                try gpu.dispatch(self.ctx, "mk_inkling_softcapped_swiglu", &.{self.arena}, &p, @as(usize, rows) * p.n, 256);
            },
            .depth_attention => |d| {
                const bank = self.words(d.bank);
                const partial = self.words(d.partial);
                const o = self.words(d.out);
                const query = self.bound[d.query];
                if (query.quant != null or !query.tensor.dtype.isFloat()) return error.InvalidDepthAttentionQuery;
                p.x = bank.off;
                p.xs = bank.stride;
                p.y = partial.off;
                p.ys = partial.stride;
                p.z = o.off;
                p.zs = o.stride;
                p.n = d.partial.width;
                p.m = d.bank.width / d.partial.width;
                p.heads = p.m + 1;
                p.w = query.tensor.offset + @as(usize, d.query_index) * d.partial.width * query.tensor.dtype.byteSize();
                p.dtype = @backingInt(query.tensor.dtype);
                p.scale = d.scale;
                if (self.knobs.depth_attention_fast and p.heads <= 8 and query.tensor.dtype == .f32 and p.w % 16 == 0 and
                    bank.off % 4 == 0 and bank.stride % 4 == 0 and partial.off % 4 == 0 and partial.stride % 4 == 0 and o.off % 4 == 0 and o.stride % 4 == 0 and
                    (p.n == inkling_plan.hidden or (p.n % 4 == 0 and p.n <= 1024)))
                {
                    const tg: usize = if (p.n == inkling_plan.hidden) inkling_plan.depth_reg_threads else inkling_plan.depth_vec_threads;
                    const kname: [:0]const u8 = if (p.n == inkling_plan.hidden) "mk_depth_attention_reg" else "mk_depth_attention_vec";
                    try gpu.dispatch(self.ctx, kname, &.{ self.arena, query.buffer }, &p, @as(usize, rows) * tg, tg);
                } else {
                    try gpu.dispatch(self.ctx, "mk_depth_attention", &.{ self.arena, query.buffer }, &p, @as(usize, rows) * 256, 256);
                }
            },
            .store => |s| {
                if (self.tree_spec != null and self.program.states[s.dst].kind == .ring) {
                    if (self.tree_conv_gated) |cg| {
                        if (cg[s.dst] != null) {
                            self.tree_conv_u_view.?[s.dst] = s.src;
                            return;
                        }
                    }
                }
                const x = self.words(s.src);
                p.x = x.off;
                p.xs = x.stride;
                p.n = s.src.width;
                p.capacity = if (metal.is_cuda) self.slot_caps[s.dst] else self.stateCapacity(s.dst);
                if (metal.is_cuda and self.program.states[s.dst].kind == .sequence) {
                    p.dtype = self.kv_dtype;
                    p.kv_heads = self.state_kv_heads[s.dst];
                    p.dim = self.state_head_dim[s.dst];
                }
                if (self.relative_half) |hs| if (hs[s.dst]) |half| {
                    if (self.knobs.store_pack_bf16) {
                        try gpu.dispatch(self.ctx, "mk_store_pack_bf16", &.{ self.arena, self.caches[s.dst].?, half }, &p, @as(usize, rows) * p.n, 256);
                        if (self.tree_spec == null) try self.encodeLsaPool(s.dst, row0, rows);
                        return;
                    }
                    try gpu.dispatch(self.ctx, "mk_store", &.{ self.arena, self.caches[s.dst].? }, &p, @as(usize, rows) * p.n, 256);
                    try gpu.dispatch(self.ctx, "mk_pack_bf16", &.{ self.arena, half }, &p, @as(usize, rows) * p.n, 256);
                    if (self.tree_spec == null) try self.encodeLsaPool(s.dst, row0, rows);
                    return;
                };
                try gpu.dispatch(self.ctx, "mk_store", &.{ self.arena, self.caches[s.dst].? }, &p, @as(usize, rows) * p.n, 256);
                if (self.tree_spec == null) try self.encodeLsaPool(s.dst, row0, rows);
            },
            .conv => |c| {
                const w = self.bound[c.weight];
                const o = self.words(c.out);
                p.w = w.tensor.offset;
                p.dtype = @backingInt(w.tensor.dtype);
                p.y = o.off;
                p.ys = o.stride;
                p.n = c.out.width;
                p.taps = c.taps;
                p.every = c.dilation;
                p.capacity = if (metal.is_cuda) self.slot_caps[c.src] else self.stateCapacity(c.src);
                if (self.tree_spec) |spec| {
                    const u_view = self.tree_conv_u_view.?[c.src] orelse return error.MissingConvTreeInput;
                    const gated = self.tree_conv_gated.?[c.src] orelse return error.MissingConvTreeGated;
                    const u = self.words(u_view);
                    p.pos = self.tree_pos0;
                    p.x = u.off;
                    p.xs = u.stride;
                    try gpu.dispatch(self.ctx, "mk_lfm3_conv_tree_verify", &.{ self.caches[c.src].?, w.buffer, self.arena, spec.parent, spec.depth, gated }, &p, @as(usize, rows) * p.n, 256);
                    return;
                }
                try gpu.dispatch(self.ctx, "mk_conv", &.{ self.caches[c.src].?, w.buffer, self.arena }, &p, @as(usize, rows) * p.n, 256);
            },
            .inkling_short_conv => |c| {
                const w = self.bound[c.weight];
                const residual = self.words(c.residual);
                const o = self.words(c.out);
                p.w = w.tensor.offset;
                p.dtype = @backingInt(w.tensor.dtype);
                p.x = residual.off;
                p.xs = residual.stride;
                p.z = o.off;
                p.zs = o.stride;
                p.n = c.out.width;
                p.taps = c.taps;
                p.capacity = if (metal.is_cuda) self.slot_caps[c.src] else self.stateCapacity(c.src);
                p.scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.taps + 1)));
                p.flags = if (c.round == .bf16) 1 else 0;
                const kernel: [:0]const u8 = if (self.knobs.conv_ring and p.capacity >= p.taps) "mk_inkling_short_conv_ring" else "mk_inkling_short_conv";
                try gpu.dispatch(self.ctx, kernel, &.{ self.caches[c.src].?, w.buffer, self.arena }, &p, @as(usize, rows) * p.n, 256);
            },
            .inkling_dynamic_conv => |c| {
                const w = self.bound[c.static_weight];
                const dynamic = self.words(c.dynamic);
                const residual = self.words(c.residual);
                const o = self.words(c.out);
                p.w = w.tensor.offset;
                p.dtype = @backingInt(w.tensor.dtype);
                p.x = dynamic.off;
                p.xs = dynamic.stride;
                p.y = residual.off;
                p.ys = residual.stride;
                p.z = o.off;
                p.zs = o.stride;
                p.n = c.out.width;
                p.heads = c.heads;
                p.taps = c.taps;
                p.capacity = if (metal.is_cuda) self.slot_caps[c.src] else self.stateCapacity(c.src);
                p.scale = 1.0 / @sqrt(@as(f32, @floatFromInt(2 * c.taps + 1)));
                p.flags = if (c.round == .bf16) 1 else 0;
                const kernel: [:0]const u8 = if (self.knobs.conv_ring and p.capacity >= p.taps) "mk_inkling_dynamic_conv_ring" else "mk_inkling_dynamic_conv";
                try gpu.dispatch(self.ctx, kernel, &.{ self.caches[c.src].?, w.buffer, self.arena }, &p, @as(usize, rows) * p.n, 256);
            },
            .inkling_message_merge => |m| {
                const hidden = self.words(m.hidden);
                const message = self.words(m.message);
                const gates = self.words(m.gates);
                const o = self.words(m.out);
                p.x = hidden.off;
                p.xs = hidden.stride;
                p.y = message.off;
                p.ys = message.stride;
                p.z = gates.off;
                p.zs = gates.stride;
                p.w = o.off;
                p.every = o.stride;
                p.n = m.out.width;
                p.flags = if (m.round == .bf16) 1 else 0;
                try gpu.dispatch(self.ctx, "mk_inkling_message_merge", &.{self.arena}, &p, @as(usize, rows) * p.n, 256);
            },
            .rope => |r| {
                const x = self.words(r.x);
                p.x = x.off;
                p.xs = x.stride;
                p.z = self.table_offsets[r.freqs];
                p.heads = r.heads;
                p.dim = r.dim;
                p.rot = r.rot;
                if (r.fast_trig) p.flags |= gpu.flag_fast_trig;
                if (self.tree_spec) |spec| {
                    p.pos = self.tree_pos0;
                    try gpu.dispatch(self.ctx, "mk_lfm3_rope_tree", &.{ self.arena, self.tables, spec.depth }, &p, @as(usize, rows) * r.heads * (r.rot / 2), 64);
                    return;
                }
                try gpu.dispatch(self.ctx, "mk_rope", &.{ self.arena, self.tables }, &p, @as(usize, rows) * r.heads * (r.rot / 2), 64);
            },
            .attention => |a| {
                if (self.tree_spec) |spec| {
                    const q = self.words(a.q);
                    const o = self.words(a.out);
                    p.pos = self.tree_pos0;
                    p.x = q.off;
                    p.xs = q.stride;
                    p.y = o.off;
                    p.ys = o.stride;
                    p.heads = a.heads;
                    p.kv_heads = a.kv_heads;
                    p.dim = a.dim;
                    p.window = a.window;
                    p.scale = a.scale;
                    if (metal.is_cuda) p.dtype = self.kv_dtype;
                    p.capacity = if (metal.is_cuda) self.slot_caps[a.keys] else self.stateCapacity(a.keys);
                    try gpu.dispatch(self.ctx, "mk_lfm3_attn_tree_verify", &.{ self.arena, self.caches[a.keys].?, self.caches[a.values].?, spec.anc_mask, spec.depth }, &p, @as(usize, rows) * a.heads * 256, 256);
                    return;
                }
                if (a.window == 0 and self.d1_mask != null) {
                    const mask = self.d1_mask.?;
                    if (a.dim > 256) return error.InvalidAttentionDim;
                    const q = self.words(a.q);
                    const o = self.words(a.out);
                    p.x = q.off;
                    p.xs = q.stride;
                    p.y = o.off;
                    p.ys = o.stride;
                    p.pad_r = mask.state_len;
                    p.heads = a.heads;
                    p.kv_heads = a.kv_heads;
                    p.dim = a.dim;
                    p.window = 0;
                    p.scale = a.scale;
                    p.flags = if (mask.question_ids != null) 1 else 0;
                    if (metal.is_cuda) p.dtype = self.kv_dtype;
                    p.capacity = if (metal.is_cuda) self.slot_caps[a.keys] else self.stateCapacity(a.keys);
                    const qids_buf = if (mask.question_ids != null) self.d1_qids_buf.? else self.arena;
                    if (a.dim == 128 and !metal.is_cuda and p.capacity > 0 and a.kv_heads > 0 and (a.heads % a.kv_heads) == 0) {
                        if (self.nax_enabled and row0 == 0 and rows >= 64 and rows <= std.math.maxInt(u32) - 63 and
                            q.off % 4 == 0 and q.stride % 4 == 0 and o.off % 4 == 0 and o.stride % 4 == 0)
                        {
                            const t_pad: u32 = (rows + 63) & ~@as(u32, 63);
                            const pack_spec: ?struct { total_heads: usize, need_words: usize } = blk: {
                                const two_kv = std.math.mul(usize, 2, a.kv_heads) catch break :blk null;
                                const total_heads = std.math.add(usize, a.heads, two_kv) catch break :blk null;
                                const row_halfs = std.math.mul(usize, t_pad, 128) catch break :blk null;
                                const total_halfs = std.math.mul(usize, total_heads, row_halfs) catch break :blk null;
                                const need_words = std.math.divCeil(usize, total_halfs, 2) catch break :blk null;
                                break :blk .{ .total_heads = total_heads, .need_words = need_words };
                            };
                            if (pack_spec) |ps| {
                                if (try self.ensureD1QkvF16(ps.need_words)) |qkv_buf| {
                                    p.pad_k = t_pad;
                                    try gpu.dispatch(self.ctx, "mk_m4_d1_pack_qkv_f16", &.{ self.arena, self.caches[a.keys].?, self.caches[a.values].?, qkv_buf }, &p, ps.total_heads * @as(usize, t_pad) * 32, 256);
                                    try gpu.dispatch(self.ctx, "mk_m4_d1_full_attn_nax_64x64", &.{ qkv_buf, self.arena, qids_buf }, &p, @as(usize, t_pad / 64) * a.heads * 128, 128);
                                    return;
                                }
                            }
                        }
                        const kn: [:0]const u8 = if (self.nax_enabled and row0 == 0 and q.off % 4 == 0 and q.stride % 4 == 0 and o.off % 4 == 0 and o.stride % 4 == 0)
                            "mk_m4_d1_full_attn_nax"
                        else
                            "mk_d1_full_attn_flash128";
                        try gpu.dispatch(self.ctx, kn, &.{ self.arena, self.caches[a.keys].?, self.caches[a.values].?, qids_buf }, &p, ((@as(usize, rows) + 31) / 32) * a.heads * 128, 128);
                    } else {
                        try gpu.dispatch(self.ctx, "mk_d1_full_attn_masked", &.{ self.arena, self.caches[a.keys].?, self.caches[a.values].?, qids_buf }, &p, @as(usize, rows) * a.heads * 256, 256);
                    }
                    return;
                }
                if (a.qsa) |qsa| if (self.qsa_layers) |qls| if (qls[a.keys]) |ql| {
                    const k_norm_w = self.bound[qsa.k_norm];
                    if (k_norm_w.quant != null or !k_norm_w.tensor.dtype.isFloat()) return error.InvalidNormWeight;
                    const ik = self.words(qsa.ik);
                    var kp: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = self.position };
                    kp.y = ik.off;
                    kp.ys = ik.stride;
                    kp.w = k_norm_w.tensor.offset;
                    kp.dtype = @backingInt(k_norm_w.tensor.dtype);
                    kp.z = self.table_offsets[qsa.freqs];
                    kp.dim = qsa.dim;
                    kp.rot = qsa.rot;
                    kp.eps = qsa.eps;
                    kp.capacity = ql.raw_cap;
                    kp.m = ql.pooled_cap;
                    kp.every = qsa.compress;
                    try gpu.dispatch(self.ctx, "mk_qsa_update_keys", &.{ self.arena, k_norm_w.buffer, self.tables, ql.raw_k, ql.pooled_k }, &kp, @as(usize, rows) * qsa.dim, qsa.dim);

                    const qv = self.words(a.q);
                    const ov = self.words(a.out);
                    const iqv = self.words(qsa.iq);
                    var ap: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = self.position };
                    ap.x = qv.off;
                    ap.xs = qv.stride;
                    ap.y = ov.off;
                    ap.ys = ov.stride;
                    ap.z = iqv.off;
                    ap.zs = iqv.stride;
                    ap.heads = a.heads;
                    ap.kv_heads = a.kv_heads;
                    ap.dim = a.dim;
                    ap.window = a.window;
                    ap.scale = a.scale;
                    ap.dtype = self.kv_dtype;
                    ap.capacity = self.slot_caps[a.keys];
                    ap.m = ql.pooled_cap;
                    ap.n = qsa.budget;
                    ap.taps = qsa.n_heads;
                    ap.every = qsa.dim;
                    ap.flags = if (self.cuda_graph_bucket_end != 0 and self.cuda_graph_bucket_end <= 2048) 1 else 0;
                    try gpu.dispatch(self.ctx, "mk_qsa_attention", &.{ self.arena, self.caches[a.keys].?, self.caches[a.values].?, ql.pooled_k }, &ap, @as(usize, rows) * a.heads * 256, 256);
                    return;
                };
                if (try encodeDecodeAttention(self, a, null, row0, rows)) return;
                if (try encodeVerifyAttentionGqa6(self, a, null, row0, rows)) return;
                if (try encodeMlxAttention(self, a, null, row0, rows)) return;
                if (try encodeX2Attention(self, a, null, row0, rows)) return; // climb 2, exact prefill
                const q = self.words(a.q);
                const o = self.words(a.out);
                p.x = q.off;
                p.xs = q.stride;
                p.y = o.off;
                p.ys = o.stride;
                p.heads = a.heads;
                p.kv_heads = a.kv_heads;
                p.dim = a.dim;
                p.window = a.window;
                p.scale = a.scale;
                if (metal.is_cuda) p.dtype = self.kv_dtype;
                p.capacity = if (metal.is_cuda) self.slot_caps[a.keys] else self.stateCapacity(a.keys);
                try gpu.dispatch(self.ctx, "mk_attention", &.{ self.arena, self.caches[a.keys].?, self.caches[a.values].? }, &p, @as(usize, rows) * a.heads * 256, 256);
            },
            .relative_attention => |a| {
                const q = self.words(a.q);
                const bias = self.words(a.bias);
                const sink = self.words(a.sink);
                const o = self.words(a.out);
                p.x = q.off;
                p.xs = q.stride;
                p.y = o.off;
                p.ys = o.stride;
                p.z = bias.off;
                p.zs = bias.stride;
                p.s = sink.off;
                p.every = sink.stride;
                p.heads = a.heads;
                p.kv_heads = a.kv_heads;
                p.dim = a.dim;
                p.m = a.relative_extent;
                p.window = a.window;
                p.scale = a.scale;
                p.capacity = self.stateCapacity(a.keys);
                const end = self.position + row0 + rows;
                const visible = if (p.window == 0) end else @min(end, p.window);
                if (try self.encodeRelativeLsa(a, a.out, null, &p, row0, rows, visible)) return;
                // knobs.relative_bias16: a bias written 16-bit is read by the staged tiles
                // over the rows it was written for, or the forward fails.
                if (self.bias16) |b| if (b.state == a.bias.state) {
                    self.bias16 = null;
                    const tiles = self.knobs.relative_tile_prefill and rows >= min_tile_rows and a.dim == 128 and
                        (if (self.relative_half) |hs| hs[a.keys] != null else false);
                    if (!tiles or b.row0 != row0 or b.rows != rows) return error.RelativeBiasLayout;
                    p.flags |= gpu.flag_bias16;
                };
                if (self.tap == null and self.bias16 == null and rows >= 2 and rows <= 8 and self.knobs.relative_long_fast and
                    try encodeRelativeStriped(self, a, a.out, null, &p, visible)) return;
                if (self.knobs.relative_tile_prefill and rows >= 2 and a.dim == 128) {
                    // Chunks that occupy the GPU: the reference's staged tiles, off the mirrors.
                    if (rows >= min_tile_rows) if (self.relative_half) |hs| if (hs[a.keys]) |half_keys| {
                        const kname: [:0]const u8 = if (self.knobs.relative_prefill_fast) "mk_relative_prefill_fast" else "mk_relative_prefill_tiles";
                        try gpu.dispatch(self.ctx, kname, &.{ self.arena, half_keys, hs[a.values].? }, &p, @as(usize, (rows + 31) / 32) * a.heads * 128, 128);
                        return;
                    };
                    if (self.prefill_parts) |records| if (self.relative_half) |hs| if (hs[a.keys]) |half_keys| if (p.capacity >= mirror_pad) {
                        // Two stripes occupy the GPU for a sliding window; an unwindowed walk takes four (`nano attnbench`).
                        p.taps = if (a.window != 0) 2 else max_prefill_stripes;
                        try gpu.dispatch(self.ctx, "mk_relative_prefill_stripes", &.{ self.arena, half_keys, hs[a.values].?, records }, &p, @as(usize, (rows + 31) / 32) * a.heads * p.taps * 128, 128);
                        try gpu.dispatch(self.ctx, "mk_relative_prefill_merge", &.{ self.arena, records }, &p, @as(usize, rows) * a.heads * 128, 128);
                        return;
                    };
                    try gpu.dispatch(self.ctx, "mk_relative_attention_prefill", &.{ self.arena, self.caches[a.keys].?, self.caches[a.values].? }, &p, @as(usize, (rows + 31) / 32) * a.heads * 128, 128);
                    return;
                }
                if (rows == 1 and try encodeRelativeStriped(self, a, a.out, null, &p, visible)) return;
                if (self.relative_parts) |parts| {
                    const split_decode = rows == 1 and visible >= min_relative_split;
                    const split_prefill = rows > 1 and self.knobs.relative_split_prefill and visible >= 256;
                    if (split_decode or split_prefill) {
                        p.taps = @min(max_relative_parts, @max(4, (visible + 31) / 32));
                        var off: u32 = 0;
                        while (off < rows) : (off += p.rows) {
                            p.row0 = row0 + off;
                            p.rows = @min(relative_row_tile, rows - off);
                            const heads = @as(usize, a.heads) * p.rows;
                            const wide = self.knobs.relative_split_4 and split_decode and a.dim == 128 and visible <= p.taps * 32;
                            const group: usize = if (wide) 128 else 32;
                            try gpu.dispatch(self.ctx, if (wide) "mk_relative_split_keys4" else "mk_relative_split_keys", &.{ self.arena, self.caches[a.keys].?, self.caches[a.values].?, parts }, &p, heads * p.taps * group, group);
                            try gpu.dispatch(self.ctx, "mk_relative_split_merge", &.{ self.arena, parts }, &p, heads * 32, 32);
                        }
                        return;
                    }
                }
                try gpu.dispatch(self.ctx, "mk_relative_attention", &.{ self.arena, self.caches[a.keys].?, self.caches[a.values].? }, &p, @as(usize, rows) * a.heads * 32, 32);
            },
            .l2_clip => |c| {
                const x = self.words(c.x);
                const o = self.words(c.out);
                p.x = x.off;
                p.xs = x.stride;
                p.z = o.off;
                p.zs = o.stride;
                p.n = c.group;
                p.heads = c.x.width / c.group;
                p.eps = c.threshold;
                var scale_buf = self.arena;
                if (c.scale) |id| {
                    const w = self.bound[id];
                    if (w.quant != null or !w.tensor.dtype.isFloat()) return error.InvalidL2ClipScale;
                    p.w = w.tensor.offset;
                    p.dtype = @backingInt(w.tensor.dtype);
                    p.flags |= gpu.flag_has_weight;
                    scale_buf = w.buffer;
                }
                try gpu.dispatch(self.ctx, "mk_l2_clip", &.{ self.arena, scale_buf }, &p, @as(usize, rows) * p.heads * 256, 256);
            },
            .route_topk => |r| {
                const logit_view = self.words(r.logits);
                const o = self.words(r.out);
                const correction = self.bound[r.correction];
                if (correction.quant != null or correction.tensor.dtype != .f32) return error.InvalidRouterCorrection;
                p.x = logit_view.off;
                p.xs = logit_view.stride;
                p.y = o.off;
                p.ys = o.stride;
                p.n = r.experts;
                p.m = r.top_k;
                p.s = correction.tensor.offset;
                p.eps = r.eps;
                p.scale = r.scale;
                if (self.expert_tiles != null and rows >= 2 and rows <= 8 and self.knobs.expert_compact_tiles and
                    (self.knobs.expert_nvfp4_fast or self.knobs.expert_block_m64n64) and r.experts <= 128 and r.top_k <= 8)
                {
                    const tile = self.expert_tiles.?;
                    const tile_mode = self.expertTileMode(rows, r.experts, r.top_k);
                    const rk_name: [:0]const u8 = switch (tile_mode) {
                        2 => "mk_route_topk_quad_tiles",
                        1 => "mk_route_topk_pair_tiles",
                        else => "mk_route_topk_group_tiles",
                    };
                    self.ctx.nano_dispatch_flags = null;
                    try gpu.dispatch(self.ctx, rk_name, &.{ self.arena, correction.buffer, tile[0] }, &p, 256, 256);
                    self.expert_routes = .{ .off = o.off, .stride = o.stride, .row0 = row0, .rows = rows, .experts = r.experts, .top_k = r.top_k, .compact = true, .tile_mode = tile_mode };
                } else {
                    try gpu.dispatch(self.ctx, "mk_route_topk", &.{ self.arena, correction.buffer }, &p, @as(usize, rows) * 32, 256);
                }
            },
            .expert_gate_up => |e| {
                const out_bf16 = self.expert_bf16_out;
                defer self.expert_bf16_out = false;
                var ep: gpu.ExpertParams = .{ .rows = rows, .row0 = row0, .k = e.x.width, .n = e.out.width / e.top_k, .experts = e.experts, .top_k = e.top_k, .gate_cap = e.gate_cap, .up_cap = e.up_cap, .round_bf16 = @intFromBool(e.round == .bf16) };
                try self.expertProjection("mk_expert_gate_up", e.bank, e.x, e.routes, e.out, &ep, e.out.width, e.input_bf16);
                if (out_bf16) {
                    const o = self.words(e.out);
                    const rv = self.words(e.routes);
                    self.expert_up_bf16 = .{ .x_off = o.off, .x_stride = o.stride, .r_off = rv.off, .r_stride = rv.stride, .row0 = row0, .rows = rows, .experts = e.experts, .top_k = e.top_k };
                } else {
                    self.expert_up_bf16 = null;
                }
            },
            .expert_down => |e| {
                const u = self.expert_up_bf16;
                self.expert_up_bf16 = null;
                const xv = self.words(e.x);
                const rv = self.words(e.routes);
                self.expert_bf16_in = if (u) |upk|
                    upk.x_off == xv.off and upk.x_stride == xv.stride and upk.r_off == rv.off and upk.r_stride == rv.stride and upk.row0 == row0 and upk.rows == rows and upk.experts == e.experts and upk.top_k == e.top_k
                else
                    false;
                defer self.expert_bf16_in = false;
                var ep: gpu.ExpertParams = .{ .rows = rows, .row0 = row0, .k = e.x.width / e.top_k, .n = e.out.width, .experts = e.experts, .top_k = e.top_k, .round_bf16 = @intFromBool(e.round == .bf16) };
                try self.expertProjection("mk_expert_down", e.bank, e.x, e.routes, e.out, &ep, e.out.width, e.input_bf16);
            },
            .select_halves => |s| {
                const x = self.words(s.x);
                const o = self.words(s.out);
                p.x = x.off;
                p.xs = x.stride;
                p.y = o.off;
                p.ys = o.stride;
                p.n = s.x.width;
                p.m = s.x.width / 2;
                p.heads = s.groups;
                p.dim = s.x.width / (2 * s.groups);
                try gpu.dispatch(self.ctx, "mk_select_halves", &.{self.arena}, &p, @as(usize, rows) * p.n, 256);
            },
            .gated_delta_net => |g| {
                const qkv = self.words(g.qkv);
                const a = self.words(g.a);
                const b = self.words(g.b);
                const o = self.words(g.out);
                const a_log = self.bound[g.a_log];
                const dt_bias = self.bound[g.dt_bias];
                if (a_log.quant != null or !a_log.tensor.dtype.isFloat() or
                    dt_bias.quant != null or !dt_bias.tensor.dtype.isFloat()) return error.InvalidGatedDeltaWeight;
                p.w = a_log.tensor.offset;
                p.dtype = @backingInt(a_log.tensor.dtype);
                p.s = dt_bias.tensor.offset;
                p.sdtype = @backingInt(dt_bias.tensor.dtype);
                p.x = qkv.off;
                p.xs = qkv.stride;
                p.y = a.off;
                p.ys = a.stride;
                p.z = b.off;
                p.zs = b.stride;
                p.every = o.off;
                p.pad_k = o.stride;
                p.kv_heads = g.k_heads;
                p.heads = g.v_heads;
                p.dim = g.k_head_dim;
                p.m = g.v_head_dim;
                p.eps = g.eps;
                const total_simds = @as(usize, g.v_heads) * g.v_head_dim;
                const total_threads = total_simds * 32;
                if (self.gdn_tape_step_active and row0 == 0) {
                    const tapes = self.gdn_tapes orelse return error.MissingGdnTape;
                    const curr_idx: usize = @intCast(self.gdn_tape_curr_idx);
                    const prev_idx: usize = curr_idx ^ 1;
                    p.taps = self.gdn_tape_step_fold;
                    p.capacity = self.gdn_tape_stride;
                    if (g.k_head_dim == 128 and g.v_head_dim % 16 == 0 and rows <= 16 and p.x % 4 == 0 and p.xs % 4 == 0 and p.capacity % 4 == 0) {
                        const v2_threads = @as(usize, g.v_heads) * (g.v_head_dim / 4) * 32;
                        const kname: [:0]const u8 = if (rows <= 8) "mk_gdn_verify_tape_v2" else "mk_gdn_verify_tape_v2_r16";
                        try gpu.dispatch(self.ctx, kname, &.{
                            a_log.buffer,
                            dt_bias.buffer,
                            self.arena,
                            self.caches[g.state].?,
                            tapes[g.state][prev_idx].?,
                            tapes[g.state][curr_idx].?,
                        }, &p, v2_threads, 128);
                    } else {
                        try gpu.dispatch(self.ctx, "mk_gdn_verify_tape", &.{
                            a_log.buffer,
                            dt_bias.buffer,
                            self.arena,
                            self.caches[g.state].?,
                            tapes[g.state][prev_idx].?,
                            tapes[g.state][curr_idx].?,
                        }, &p, total_threads, @min(total_threads, 128));
                    }
                } else if (!metal.is_cuda and rows == 1 and g.k_head_dim == 128 and g.v_head_dim % 4 == 0 and p.x % 4 == 0) {
                    const gdn_threads = @as(usize, g.v_heads) * (g.v_head_dim / 4) * 32;
                    try gpu.dispatch(self.ctx, "mk_m1_gdn_decode_d128_r4", &.{ a_log.buffer, dt_bias.buffer, self.arena, self.caches[g.state].? }, &p, gdn_threads, @min(gdn_threads, 64));
                } else if (!metal.is_cuda and rows >= 16 and g.k_head_dim == 128 and g.v_head_dim == 128 and p.x % 4 == 0 and p.xs % 4 == 0) {
                    if (self.m1_tuned) {
                        const prefill_tgs = @as(usize, g.v_heads) * (g.v_head_dim / 32);
                        try gpu.dispatch(self.ctx, "mk_m1_gdn_prefill_c8_8s_4dv", &.{ a_log.buffer, dt_bias.buffer, self.arena, self.caches[g.state].? }, &p, prefill_tgs * 256, 256);
                    } else {
                        const prefill_tgs = @as(usize, g.v_heads) * (g.v_head_dim / 16);
                        try gpu.dispatch(self.ctx, "mk_gated_delta_net_prefill_c8_4dv", &.{ a_log.buffer, dt_bias.buffer, self.arena, self.caches[g.state].? }, &p, prefill_tgs * 128, 128);
                    }
                } else {
                    const can_snap = metal.is_cuda and self.slots == 1 and rows <= 8 and self.rec_snaps[g.state] != null;
                    const gdn_bit: u32 = if (metal.is_cuda and self.gdn_dtype == 1) 2 else 0;
                    p.flags = if (can_snap) (1 | gdn_bit) else gdn_bit;
                    if (can_snap) {
                        try gpu.dispatch(self.ctx, "mk_gated_delta_net", &.{ a_log.buffer, dt_bias.buffer, self.arena, self.caches[g.state].?, self.rec_snaps[g.state].? }, &p, total_threads, @min(total_threads, 128));
                    } else {
                        try gpu.dispatch(self.ctx, "mk_gated_delta_net", &.{ a_log.buffer, dt_bias.buffer, self.arena, self.caches[g.state].? }, &p, total_threads, @min(total_threads, 128));
                    }
                }
            },
            .argmax => |m| {
                const x = self.words(m.x);
                const o = self.words(m.out);
                if (self.compact_logits and m.x.state == self.program.logits.state and row0 > 0) {
                    p.row0 = 0;
                    p.x = x.off;
                    p.y = o.off + row0 * o.stride;
                } else {
                    p.x = x.off;
                    p.y = o.off;
                }
                p.xs = x.stride;
                p.ys = o.stride;
                p.n = m.x.width;
                if (self.partials) |part| {
                    // decode search: two-stage argmax (decode_argmax = 1).
                    p.every = argmax_groups;
                    p.m = inkling_plan.argmaxSpan(p.n);
                    try gpu.dispatch(self.ctx, "mk_dec_argmax_part", &.{ self.arena, part }, &p, @as(usize, rows) * argmax_groups * 256, 256);
                    try gpu.dispatch(self.ctx, "mk_dec_argmax_final", &.{ self.arena, part }, &p, @as(usize, rows) * 64, 64);
                    return;
                }
                try gpu.dispatch(self.ctx, "mk_argmax", &.{self.arena}, &p, @as(usize, rows) * 1024, 1024);
            },
            .loopcd_contrast => |l| try self.encodeLoopCdContrast(l, row0, rows),
            .hyper_init => |h| {
                const x = self.words(h.x);
                const o = self.words(h.out);
                p.x = x.off;
                p.xs = x.stride;
                p.y = o.off;
                p.ys = o.stride;
                p.n = h.x.width;
                p.heads = h.streams;
                const total = @as(usize, rows) * h.out.width;
                try gpu.dispatch(self.ctx, "mk_hyper_init", &.{self.arena}, &p, total, @min(total, 256));
            },
            .hyper_low_gate => |h| {
                const d = self.words(h.down);
                const o = self.words(h.out);
                p.x = d.off;
                p.xs = d.stride;
                p.y = o.off;
                p.ys = o.stride;
                p.n = h.out.width;
                p.m = h.low_width;
                p.heads = h.streams;
                const total = @as(usize, rows) * p.n;
                try gpu.dispatch(self.ctx, "mk_hyper_low_gate", &.{self.arena}, &p, total, @min(total, 256));
            },
            .hyper_mix => |h| {
                const nv = self.words(h.normed);
                const gv = self.words(h.gate);
                const ov = self.words(h.out);
                p.x = nv.off;
                p.xs = nv.stride;
                p.y = gv.off;
                p.ys = gv.stride;
                p.z = ov.off;
                p.zs = ov.stride;
                p.n = h.out.width;
                p.heads = h.streams;
                if (p.n % 4 == 0 and nv.off % 4 == 0 and nv.stride % 4 == 0 and gv.off % 4 == 0 and gv.stride % 4 == 0 and ov.off % 4 == 0 and ov.stride % 4 == 0) {
                    const total = @as(usize, rows) * (p.n / 4);
                    try gpu.dispatch(self.ctx, "mk_hyper_mix_vec4", &.{self.arena}, &p, total, @min(total, 256));
                } else {
                    const total = @as(usize, rows) * p.n;
                    try gpu.dispatch(self.ctx, "mk_hyper_mix", &.{self.arena}, &p, total, @min(total, 256));
                }
            },
            .hyper_combine => |h| {
                const bv = self.words(h.branch);
                const iv = self.words(h.inject);
                const sv = self.words(h.streams);
                p.x = bv.off;
                p.xs = bv.stride;
                p.y = iv.off;
                p.ys = iv.stride;
                p.z = sv.off;
                p.zs = sv.stride;
                p.n = h.branch.width;
                p.heads = h.inject.width;
                if (p.n % 4 == 0 and bv.off % 4 == 0 and bv.stride % 4 == 0 and sv.off % 4 == 0 and sv.stride % 4 == 0) {
                    const total = @as(usize, rows) * (h.streams.width / 4);
                    try gpu.dispatch(self.ctx, "mk_hyper_combine_vec4", &.{self.arena}, &p, total, @min(total, 256));
                } else {
                    const total = @as(usize, rows) * h.streams.width;
                    try gpu.dispatch(self.ctx, "mk_hyper_combine", &.{self.arena}, &p, total, @min(total, 256));
                }
            },
            .ple_hash => |h| {
                const tok = self.words(h.tokens);
                const ov = self.words(h.out);
                const po = self.ple_meta_offsets orelse return error.MissingPleMetadata;
                const pbuf = self.ple_meta orelse return error.MissingPleMetadata;
                var meta_off: u32 = 0;
                var found = false;
                for (self.program.ops, 0..) |cand, ci| {
                    if (cand == .ple_hash and cand.ple_hash.multipliers.ptr == h.multipliers.ptr) {
                        meta_off = po[ci];
                        found = true;
                        break;
                    }
                }
                if (!found) return error.MissingPleMetadata;
                p.w = meta_off;
                p.x = tok.off;
                p.xs = tok.stride;
                p.y = ov.off;
                p.ys = ov.stride;
                p.n = h.ngram_size;
                p.m = h.heads_per_ngram;
                p.heads = h.out.width;
                p.dim = h.eos_token;
                p.capacity = self.stateCapacity(h.history);
                try gpu.dispatch(self.ctx, "mk_ple_hash", &.{ self.arena, self.caches[h.history].?, pbuf }, &p, rows, @min(rows, 256));
            },
            .ple_gather => |g| {
                const iv = self.words(g.indices);
                const ov = self.words(g.out);
                const head_dim = g.out.width / @as(u32, @intCast(g.tables.len));
                const saved_flags = self.ctx.nano_dispatch_flags;
                defer self.ctx.nano_dispatch_flags = saved_flags;
                for (g.tables, 0..) |tid, hi| {
                    const w = self.bound[tid];
                    const qb = quantBuffers(w);
                    var gp: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = self.position };
                    quantParams(&gp, w);
                    gp.x = iv.off + @as(u32, @intCast(hi));
                    gp.xs = iv.stride;
                    gp.y = ov.off + @as(u32, @intCast(hi)) * head_dim;
                    gp.ys = ov.stride;
                    gp.n = head_dim;
                    // Head 0 synchronizes after ple_hash; remaining heads run concurrently on disjoint output slices.
                    self.ctx.nano_dispatch_flags = if (hi == 0) saved_flags else if (!self.cur_traced and self.tap == null) gpu.d2_concurrent else null;
                    const total = @as(usize, rows) * head_dim;
                    try gpu.dispatch(self.ctx, "mk_embed", &.{ qb[0], qb[1], qb[2], self.arena }, &gp, total, @min(total, 256));
                }
                self.force_barrier = true;
            },
            .ple_gate_conv => |g| {
                const kv = self.words(g.key);
                const vv = self.words(g.value);
                const sv = self.words(g.streams);
                const nk = self.bound[g.norm_key];
                const nq = self.bound[g.norm_query];
                const nc = self.bound[g.norm_conv];
                const cw = self.bound[g.conv_weight];
                const ring_buf = self.caches[g.conv_ring].?;
                const cap = self.stateCapacity(g.conv_ring);
                const H = g.value.width;
                p.x = kv.off;
                p.xs = kv.stride;
                p.y = vv.off;
                p.ys = vv.stride;
                p.z = sv.off;
                p.zs = sv.stride;
                p.w = nk.tensor.offset;
                p.dtype = @backingInt(nk.tensor.dtype);
                p.s = nq.tensor.offset;
                p.sdtype = @backingInt(nq.tensor.dtype);
                p.b = nc.tensor.offset;
                p.bdtype = @backingInt(nc.tensor.dtype);
                p.heads = g.stream_count;
                p.dim = H;
                p.capacity = cap;
                p.eps = g.eps;
                const tg = gpu.normThreads(H);
                try gpu.dispatch(self.ctx, "mk_ple_gate_prep", &.{ self.arena, ring_buf, nk.buffer, nq.buffer, nc.buffer }, &p, @as(usize, rows) * g.stream_count * tg, tg);

                self.ctx.nano_dispatch_flags = null;
                var cp: gpu.Params = .{
                    .rows = rows,
                    .row0 = row0,
                    .pos = self.position,
                    .w = cw.tensor.offset,
                    .dtype = @backingInt(cw.tensor.dtype),
                    .z = sv.off,
                    .zs = sv.stride,
                    .n = g.streams.width,
                    .taps = g.taps,
                    .every = g.dilation,
                    .capacity = cap,
                };
                const total = @as(usize, rows) * g.streams.width;
                try gpu.dispatch(self.ctx, "mk_ple_conv_add", &.{ self.arena, ring_buf, cw.buffer }, &cp, total, @min(total, 256));
            },
            .route_topk_softmax => |r| {
                const lv = self.words(r.logits);
                const ov = self.words(r.out);
                p.x = lv.off;
                p.xs = lv.stride;
                p.y = ov.off;
                p.ys = ov.stride;
                p.n = r.experts;
                p.m = r.top_k;
                if (self.knobs.q4_verify_mma and rows >= 2 and rows <= 8 and r.experts <= 256 and r.top_k <= 16 and
                    @as(usize, rows) * r.top_k <= 128 and self.moe_group_buf != null and self.moe_inter > 0 and self.moe_hidden > 0 and self.tap == null)
                {
                    const gu_ntiles = (self.moe_inter + 3) / 4;
                    const dn_ntiles = (self.moe_hidden + 7) / 8;
                    const use_b4_rt1 = self.m1_tuned or (self.moe_inter == 512 and self.moe_b24_dspark);
                    const use_b28_rt1 = self.moe_b28_dspark and self.moe_b24_dspark and self.moe_inter == 512;
                    const b4_regmma_tgs: u32 = if (use_b28_rt1 and self.moe_b28_sk4) (self.moe_inter + 7) / 8 else if (self.wide_gpu and !use_b4_rt1) (0x8000_0000 | ((self.moe_inter + 1) / 2)) else (self.moe_inter + 31) / 32;
                    p.pad_r = gu_ntiles;
                    p.taps = dn_ntiles;
                    p.kind = b4_regmma_tgs;
                    if (use_b4_rt1) p.flags |= gpu.flag_m1_bucket4;
                    if (use_b28_rt1) p.flags |= gpu.flag_moe_b28_dspark;
                    try gpu.dispatch(self.ctx, "mk_route_topk_softmax_tasks_b4", &.{ self.arena, self.moe_group_buf.? }, &p, 256, 256);
                    self.moe_group_ready = .{ .out_state = r.out.state, .off = ov.off, .stride = ov.stride, .row0 = row0, .rows = rows, .top_k = r.top_k, .experts = r.experts, .gu_ntiles = gu_ntiles, .dn_ntiles = dn_ntiles, .b4_regmma_tgs = b4_regmma_tgs, .bucket4 = true, .b28 = use_b28_rt1 };
                } else {
                    self.moe_group_ready = null;
                    try gpu.dispatch(self.ctx, "mk_route_topk_softmax", &.{self.arena}, &p, @as(usize, rows) * 256, 256);
                }
            },
            .mlx_expert_gate_up => |e| {
                const xv = self.words(e.x);
                const rv = self.words(e.routes);
                const ov = self.words(e.out);
                const gw = self.bound[e.gate_w];
                const uw = self.bound[e.up_w];
                const qg = gw.quant orelse return error.InvalidMlxMoeWeight;
                const qu = uw.quant orelse return error.InvalidMlxMoeWeight;
                const inter = e.out.width / e.top_k;
                var xp: gpu.ParamsX = .{
                    .p = .{
                        .rows = rows,
                        .row0 = row0,
                        .pos = self.position,
                        .x = xv.off,
                        .xs = xv.stride,
                        .y = ov.off,
                        .ys = ov.stride,
                        .z = rv.off,
                        .zs = rv.stride,
                        .n = e.x.width,
                        .m = inter,
                        .heads = e.top_k,
                        .dim = e.experts,
                        .bits = qg.bits,
                        .group = qg.group_size,
                    },
                };
                xp.mat[0] = .{ .w = gw.tensor.offset, .s = qg.scale_offset, .b = qg.bias_offset, .m = inter, .sdtype = qg.scale_dtype, .bdtype = qg.bias_dtype };
                xp.mat[1] = .{ .w = uw.tensor.offset, .s = qu.scale_offset, .b = qu.bias_offset, .m = inter, .sdtype = qu.scale_dtype, .bdtype = qu.bias_dtype };
                const fast_ok = e.x.width == 2048 and qg.bits == 4 and qu.bits == 4 and
                    qg.group_size == 64 and qu.group_size == 64 and
                    qg.scale_dtype == 2 and qg.bias_dtype == 2 and qu.scale_dtype == 2 and qu.bias_dtype == 2 and
                    xv.off % 4 == 0 and xv.stride % 4 == 0;
                const prefill_ok = e.x.width % 64 == 0 and qg.bits == 4 and qu.bits == 4 and
                    qg.group_size == 64 and qu.group_size == 64 and
                    qg.scale_dtype == 2 and qg.bias_dtype == 2 and qu.scale_dtype == 2 and qu.bias_dtype == 2 and
                    xv.off % 4 == 0 and xv.stride % 4 == 0;
                const small_b4_ok = fast_ok and self.knobs.q4_verify_mma and rows >= 2 and rows <= 16 and rows <= self.moe_down_rows and
                    e.experts <= 256 and e.top_k <= 16 and @as(usize, rows) * e.top_k <= 128 and self.moe_group_buf != null and e.x.width % 1024 == 0;
                const wide_stream_ok = fast_ok and self.knobs.q4_verify_mma and !small_b4_ok and
                    rows > 8 and rows <= 96 and rows <= self.moe_down_rows and
                    e.experts <= 256 and e.top_k <= 16 and @as(usize, rows) * e.top_k <= 1024 and
                    inter == 512 and self.moe_group_buf != null and self.moe_down_tmp != null and
                    self.moe_group_buf.?.wordLen() >= 6400 and
                    (xp.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and
                    ov.off % 4 == 0 and ov.stride % 4 == 0;
                self.moe_prefill64_active = false;
                if (wide_stream_ok) {
                    const gb = self.moe_group_buf.?;
                    const gu_ntiles = (inter + 3) / 4;
                    const dn_ntiles: u32 = if (self.moe_hidden > 0) (self.moe_hidden + 7) / 8 else 1;
                    const use_hi_gu = self.wide_gpu and e.x.width == 2048;
                    const b4_regmma_tgs: u32 = if (use_hi_gu) (0x8000_0000 | ((inter + 1) / 2)) else (inter + 31) / 32;
                    self.ctx.nano_dispatch_flags = null;
                    var gp: gpu.Params = .{ .rows = rows, .row0 = row0, .x = rv.off, .xs = rv.stride, .heads = e.top_k, .dim = e.experts, .pad_r = gu_ntiles, .taps = dn_ntiles, .kind = b4_regmma_tgs, .flags = if (self.m1_tuned) gpu.flag_m1_bucket4 else 0 };
                    try gpu.dispatch(self.ctx, "mk_mlx_moe_group_routes_tasks_b4_wide", &.{ self.arena, gb }, &gp, 256, 256);
                    self.moe_group_ready = .{ .out_state = e.routes.state, .off = rv.off, .stride = rv.stride, .row0 = row0, .rows = rows, .top_k = e.top_k, .experts = e.experts, .gu_ntiles = gu_ntiles, .dn_ntiles = dn_ntiles, .b4_regmma_tgs = b4_regmma_tgs, .bucket4 = true, .wide = true };
                    const bufs = [_]metal.Buffer{ gw.buffer, qg.scales, qg.biases, uw.buffer, qu.scales, qu.biases, self.arena, gb };
                    const moe_al16 = gw.tensor.offset % 16 == 0 and uw.tensor.offset % 16 == 0 and
                        qg.scale_offset % 2 == 0 and qg.bias_offset % 2 == 0 and qu.scale_offset % 2 == 0 and qu.bias_offset % 2 == 0 and
                        e.x.width % 32 == 0;
                    if (self.m1_tuned) {
                        try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_gate_up_q4_sk2_64_wb1_fp32_al16" else "mk_m1_mlx_moe_gate_up_q4_sk2_64_wb1_fp32", &bufs, &xp, gb, 0, 32);
                        self.ctx.nano_dispatch_flags = if (!self.cur_traced and self.tap == null) gpu.d2_concurrent else null;
                        try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_gate_up_q4_sk2_64_wb2_fp32_al16" else "mk_m1_mlx_moe_gate_up_q4_sk2_64_wb2_fp32", &bufs, &xp, gb, 12, 128);
                        try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_gate_up_q4_sk2_64_wb3_fp32_al16" else "mk_m1_mlx_moe_gate_up_q4_sk2_64_wb3_fp32", &bufs, &xp, gb, 24, 128);
                        try gpu.dispatchIndirect(self.ctx, "mk_mlx_moe_gate_up_q4_wb4_regmma_fp32", &bufs, &xp, gb, 112, 128);
                    } else {
                        try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_gate_up_q4_sk2_64_wb1_fp32_al16" else "mk_mlx_moe_gate_up_q4_sk2_64_wb1_fp32", &bufs, &xp, gb, 0, 32);
                        self.ctx.nano_dispatch_flags = if (!self.cur_traced and self.tap == null) gpu.d2_concurrent else null;
                        if (use_hi_gu) {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_gate_up_q4_sk2_64_hi_wb2_fp32_al16" else "mk_mlx_moe_gate_up_q4_sk2_64_hi_wb2_fp32", &bufs, &xp, gb, 12, 64);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_gate_up_q4_sk2_64_hi_wb3_fp32_al16" else "mk_mlx_moe_gate_up_q4_sk2_64_hi_wb3_fp32", &bufs, &xp, gb, 24, 64);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_gate_up_q4_sk2_64_hi_wb4_fp32_al16" else "mk_mlx_moe_gate_up_q4_sk2_64_hi_wb4_fp32", &bufs, &xp, gb, 36, 64);
                        } else {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_gate_up_q4_sk2_64_wb2_fp32_al16" else "mk_mlx_moe_gate_up_q4_sk2_64_wb2_fp32", &bufs, &xp, gb, 12, 128);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_gate_up_q4_sk2_64_wb3_fp32_al16" else "mk_mlx_moe_gate_up_q4_sk2_64_wb3_fp32", &bufs, &xp, gb, 24, 128);
                            try gpu.dispatchIndirect(self.ctx, "mk_mlx_moe_gate_up_q4_wb4_regmma_fp32", &bufs, &xp, gb, 112, 128);
                        }
                    }
                    self.ctx.nano_dispatch_flags = null;
                    self.force_barrier = true;
                } else if (prefill_ok and !small_b4_ok and rows > 8 and rows <= self.moe_down_rows and e.experts <= 512 and e.top_k <= 256 and
                    self.moe_group_buf != null and self.moe_max_tiles > 0)
                {
                    self.moe_group_ready = null;
                    const gb = self.moe_group_buf.?;
                    self.ctx.nano_dispatch_flags = null;
                    var gp: gpu.Params = .{ .rows = rows, .row0 = row0, .x = rv.off, .xs = rv.stride, .heads = e.top_k, .dim = e.experts, .pad_k = self.moe_max_tiles };
                    const n_pairs = @as(usize, rows) * e.top_k;
                    xp.p.pad_k = self.moe_max_tiles;
                    if (self.knobs.q4_verify_mma and rows >= 24) {
                        const same_g_buf = gw.buffer.handle == qg.scales.handle and gw.buffer.handle == qg.biases.handle;
                        const same_u_buf = uw.buffer.handle == qu.scales.handle and uw.buffer.handle == qu.biases.handle;
                        const can_sorted = self.moe_down_tmp != null and ov.off % 4 == 0 and ov.stride == e.out.width and e.out.width % 4 == 0 and
                            self.moe_down_tmp.?.wordLen() >= n_pairs * e.x.width;
                        const sorted64_al_ok = self.m1_tuned or (gw.tensor.offset % 16 == 0 and uw.tensor.offset % 16 == 0 and
                            qg.scale_offset % 2 == 0 and qg.bias_offset % 2 == 0 and
                            qu.scale_offset % 2 == 0 and qu.bias_offset % 2 == 0);
                        const can_sorted64 = can_sorted and same_g_buf and same_u_buf and rows >= 512 and
                            (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and e.x.width % 64 == 0 and sorted64_al_ok;
                        if (can_sorted64) {
                            try gpu.dispatch(self.ctx, "mk_mlx_moe_group_prefill64", &.{ self.arena, gb }, &gp, 256, 256);
                            const x_sorted = self.moe_down_tmp.?;
                            var gxp: gpu.Params = .{
                                .rows = rows,
                                .row0 = row0,
                                .x = xv.off,
                                .xs = xv.stride,
                                .n = e.x.width,
                                .heads = e.top_k,
                                .pad_k = self.moe_max_tiles,
                            };
                            const gx_threads = n_pairs * (e.x.width / 4);
                            try gpu.dispatch(self.ctx, "mk_mlx_moe_gather_x", &.{ self.arena, gb, x_sorted }, &gxp, gx_threads, @min(gx_threads, 256));
                            xp.p.flags = p.flags;
                            const dispatch_tiles = @min(n_pairs, n_pairs / 64 + e.experts);
                            const n_tiles16 = (inter + 15) / 16;
                            const k_s64: [:0]const u8 = if (self.m1_tuned) "mk_m1_mlx_moe_gate_up_q4_prefill_sorted64_f16f32" else "mk_mlx_moe_gate_up_q4_prefill_sorted64_f16f32";
                            try gpu.dispatch(self.ctx, k_s64, &.{ gw.buffer, uw.buffer, x_sorted, gb, self.arena }, &xp, dispatch_tiles * n_tiles16 * 128, 128);
                            self.moe_prefill64_active = true;
                        } else {
                            try gpu.dispatch(self.ctx, "mk_mlx_moe_group_prefill32", &.{ self.arena, gb }, &gp, 256, 256);
                            const dispatch_tiles = @min(n_pairs, n_pairs / 32 + e.experts);
                            if (can_sorted) {
                                const x_sorted = self.moe_down_tmp.?;
                                var gxp: gpu.Params = .{
                                    .rows = rows,
                                    .row0 = row0,
                                    .x = xv.off,
                                    .xs = xv.stride,
                                    .n = e.x.width,
                                    .heads = e.top_k,
                                    .pad_k = self.moe_max_tiles,
                                };
                                const gx_threads = n_pairs * (e.x.width / 4);
                                try gpu.dispatch(self.ctx, "mk_mlx_moe_gather_x", &.{ self.arena, gb, x_sorted }, &gxp, gx_threads, @min(gx_threads, 256));
                                if (same_g_buf and same_u_buf) {
                                    xp.p.flags = p.flags;
                                    const n_tiles32 = (inter + 31) / 32;
                                    const k_bn32: [:0]const u8 = if (self.m1_tuned) "mk_m1_mlx_moe_gate_up_q4_prefill_sorted_bn32" else "mk_mlx_moe_gate_up_q4_prefill_sorted_bn32";
                                    try gpu.dispatch(self.ctx, k_bn32, &.{ gw.buffer, uw.buffer, x_sorted, gb, self.arena }, &xp, dispatch_tiles * n_tiles32 * 128, 128);
                                } else {
                                const n_tiles = (inter + 15) / 16;
                                const gp_g: gpu.Params = .{
                                    .rows = rows,
                                    .row0 = row0,
                                    .w = gw.tensor.offset,
                                    .s = qg.scale_offset,
                                    .b = qg.bias_offset,
                                    .sdtype = qg.scale_dtype,
                                    .bdtype = qg.bias_dtype,
                                    .y = ov.off,
                                    .ys = ov.stride,
                                    .n = e.x.width,
                                    .m = inter,
                                    .pad_k = self.moe_max_tiles,
                                };
                                try gpu.dispatch(self.ctx, "mk_mlx_moe_gate_q4_prefill_sorted", &.{ gw.buffer, qg.scales, qg.biases, x_sorted, gb, self.arena }, &gp_g, dispatch_tiles * n_tiles * 64, 64);
                                const gp_u: gpu.Params = .{
                                    .rows = rows,
                                    .row0 = row0,
                                    .w = uw.tensor.offset,
                                    .s = qu.scale_offset,
                                    .b = qu.bias_offset,
                                    .sdtype = qu.scale_dtype,
                                    .bdtype = qu.bias_dtype,
                                    .y = ov.off,
                                    .ys = ov.stride,
                                    .n = e.x.width,
                                    .m = inter,
                                    .pad_k = self.moe_max_tiles,
                                    .flags = p.flags,
                                };
                                    try gpu.dispatch(self.ctx, "mk_mlx_moe_up_mul_q4_prefill_sorted", &.{ uw.buffer, qu.scales, qu.biases, x_sorted, gb, self.arena }, &gp_u, dispatch_tiles * n_tiles * 64, 64);
                                }
                            } else {
                                const n_tiles = (inter + 15) / 16;
                                try gpu.dispatch(self.ctx, "mk_mlx_moe_gate_up_q4_prefill_mlx2", &.{ gw.buffer, qg.scales, qg.biases, uw.buffer, qu.scales, qu.biases, self.arena, gb }, &xp, dispatch_tiles * n_tiles * 64, 64);
                            }
                        }
                    } else {
                        try gpu.dispatch(self.ctx, "mk_mlx_moe_group_prefill", &.{ self.arena, gb }, &gp, 256, 256);
                        const dispatch_tiles = @min(n_pairs, n_pairs / 8 + e.experts);
                        const n_tiles = (inter + 15) / 16;
                        try gpu.dispatch(self.ctx, "mk_mlx_moe_gate_up_q4_prefill_mma", &.{ gw.buffer, qg.scales, qg.biases, uw.buffer, qu.scales, qu.biases, self.arena, gb }, &xp, dispatch_tiles * n_tiles * 32, 32);
                    }
                    self.force_barrier = true;
                } else if (small_b4_ok) {
                    const gb = self.moe_group_buf.?;
                    const round_in = (xp.p.flags & gpu.flag_round_bf16) != 0;
                    if (!round_in) {
                        const gu_ntiles = (inter + 3) / 4;
                        const dn_ntiles: u32 = if (self.moe_hidden > 0) (self.moe_hidden + 7) / 8 else 1;
                        const use_hi_gu = self.wide_gpu and e.x.width == 2048;
                        const saved_flags = self.ctx.nano_dispatch_flags;
                        self.ctx.nano_dispatch_flags = null;
                        const bufs = [_]metal.Buffer{ gw.buffer, qg.scales, qg.biases, uw.buffer, qu.scales, qu.biases, self.arena, gb };
                        const moe_al16 = gw.tensor.offset % 16 == 0 and uw.tensor.offset % 16 == 0 and
                            qg.scale_offset % 2 == 0 and qg.bias_offset % 2 == 0 and qu.scale_offset % 2 == 0 and qu.bias_offset % 2 == 0 and
                            e.x.width % 32 == 0;
                        const use_b24_dspark = self.moe_b24_dspark;
                        const use_b4_grid = self.m1_tuned or (use_b24_dspark and inter == 512);
                        const use_b28 = self.moe_b28_dspark and use_b24_dspark and use_b4_grid and inter == 512;
                        const b4_regmma_tgs: u32 = if (use_b28 and self.moe_b28_sk4) (inter + 7) / 8 else if (use_hi_gu and !use_b4_grid) (0x8000_0000 | ((inter + 1) / 2)) else (inter + 31) / 32;
                        const ready = if (self.moe_group_ready) |gr|
                            gr.bucket4 and !gr.wide and gr.b28 == use_b28 and gr.out_state == e.routes.state and gr.off == rv.off and gr.stride == rv.stride and gr.row0 == row0 and gr.rows == rows and gr.top_k == e.top_k and gr.experts == e.experts and gr.gu_ntiles == gu_ntiles and gr.b4_regmma_tgs == b4_regmma_tgs and (self.moe_hidden == 0 or gr.dn_ntiles == dn_ntiles)
                        else
                            false;
                        if (!ready) {
                            const gflags: u32 = (if (use_b4_grid) gpu.flag_m1_bucket4 else 0) | (if (use_b28) gpu.flag_moe_b28_dspark else 0);
                            var gp: gpu.Params = .{ .rows = rows, .row0 = row0, .x = rv.off, .xs = rv.stride, .heads = e.top_k, .dim = e.experts, .pad_r = gu_ntiles, .taps = dn_ntiles, .kind = b4_regmma_tgs, .flags = gflags };
                            try gpu.dispatch(self.ctx, "mk_mlx_moe_group_routes_tasks_b4", &.{ self.arena, gb }, &gp, 256, 256);
                            self.moe_group_ready = .{ .out_state = e.routes.state, .off = rv.off, .stride = rv.stride, .row0 = row0, .rows = rows, .top_k = e.top_k, .experts = e.experts, .gu_ntiles = gu_ntiles, .dn_ntiles = dn_ntiles, .b4_regmma_tgs = b4_regmma_tgs, .bucket4 = true, .wide = false, .b28 = use_b28 };
                        } else {
                            // Restore incoming barrier flag for b1 when task builder did not emit a barrier.
                            self.ctx.nano_dispatch_flags = saved_flags;
                        }
                        if (self.m1_tuned) {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_gate_up_q4_sk2_64_b1_fp32_al16" else "mk_m1_mlx_moe_gate_up_q4_sk2_64_b1_fp32", &bufs, &xp, gb, 0, 32);
                        } else {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_gate_up_q4_sk2_64_b1_fp32_al16" else "mk_mlx_moe_gate_up_q4_sk2_64_b1_fp32", &bufs, &xp, gb, 0, 32);
                        }
                        self.ctx.nano_dispatch_flags = if (!self.cur_traced and self.tap == null) gpu.d2_concurrent else null;
                        if (use_b28) {
                            const kn: [:0]const u8 = if (self.moe_b28_sk4)
                                (if (moe_al16) "mk_m1_mlx_moe_gate_up_q4_b28_sk4_dspark_al16" else "mk_m1_mlx_moe_gate_up_q4_b28_sk4_dspark")
                            else
                                (if (moe_al16) "mk_m1_mlx_moe_gate_up_q4_b28_dspark_al16" else "mk_m1_mlx_moe_gate_up_q4_b28_dspark");
                            try gpu.dispatchIndirect(self.ctx, kn, &bufs, &xp, gb, 12, 128);
                        } else if (use_b24_dspark and use_b4_grid) {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_gate_up_q4_b2_dspark_al16" else "mk_m1_mlx_moe_gate_up_q4_b2_dspark", &bufs, &xp, gb, 12, 128);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_gate_up_q4_b3_dspark_al16" else "mk_m1_mlx_moe_gate_up_q4_b3_dspark", &bufs, &xp, gb, 24, 128);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_gate_up_q4_b4_dspark_al16" else "mk_m1_mlx_moe_gate_up_q4_b4_dspark", &bufs, &xp, gb, 112, 128);
                        } else if (self.m1_tuned) {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_gate_up_q4_sk2_64_b2_fp32_al16" else "mk_m1_mlx_moe_gate_up_q4_sk2_64_b2_fp32", &bufs, &xp, gb, 12, 128);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_gate_up_q4_sk2_64_b3_fp32_al16" else "mk_m1_mlx_moe_gate_up_q4_sk2_64_b3_fp32", &bufs, &xp, gb, 24, 128);
                            try gpu.dispatchIndirect(self.ctx, "mk_mlx_moe_gate_up_q4_b4_regmma_fp32", &bufs, &xp, gb, 112, 128);
                        } else if (use_hi_gu) {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_gate_up_q4_sk2_64_hi_b2_fp32_al16" else "mk_mlx_moe_gate_up_q4_sk2_64_hi_b2_fp32", &bufs, &xp, gb, 12, 64);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_gate_up_q4_sk2_64_hi_b3_fp32_al16" else "mk_mlx_moe_gate_up_q4_sk2_64_hi_b3_fp32", &bufs, &xp, gb, 24, 64);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_gate_up_q4_sk2_64_hi_b4_fp32_al16" else "mk_mlx_moe_gate_up_q4_sk2_64_hi_b4_fp32", &bufs, &xp, gb, 36, 64);
                        } else {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_gate_up_q4_sk2_64_b2_fp32_al16" else "mk_mlx_moe_gate_up_q4_sk2_64_b2_fp32", &bufs, &xp, gb, 12, 128);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_gate_up_q4_sk2_64_b3_fp32_al16" else "mk_mlx_moe_gate_up_q4_sk2_64_b3_fp32", &bufs, &xp, gb, 24, 128);
                            try gpu.dispatchIndirect(self.ctx, "mk_mlx_moe_gate_up_q4_b4_regmma_fp32", &bufs, &xp, gb, 112, 128);
                        }
                        self.ctx.nano_dispatch_flags = null;
                    } else {
                        const gu_ntiles = (inter + 3) / 4;
                        const dn_ntiles: u32 = if (self.moe_hidden > 0) (self.moe_hidden + 7) / 8 else 1;
                        self.ctx.nano_dispatch_flags = null;
                        const ready = if (self.moe_group_ready) |gr|
                            !gr.bucket4 and gr.out_state == e.routes.state and gr.off == rv.off and gr.stride == rv.stride and gr.row0 == row0 and gr.rows == rows and gr.top_k == e.top_k and gr.experts == e.experts and gr.gu_ntiles == gu_ntiles and (self.moe_hidden == 0 or gr.dn_ntiles == dn_ntiles)
                        else
                            false;
                        if (!ready) {
                            var gp: gpu.Params = .{ .rows = rows, .row0 = row0, .x = rv.off, .xs = rv.stride, .heads = e.top_k, .dim = e.experts, .pad_r = gu_ntiles, .taps = dn_ntiles };
                            try gpu.dispatch(self.ctx, "mk_mlx_moe_group_routes_tasks", &.{ self.arena, gb }, &gp, 256, 256);
                            self.moe_group_ready = .{ .out_state = e.routes.state, .off = rv.off, .stride = rv.stride, .row0 = row0, .rows = rows, .top_k = e.top_k, .experts = e.experts, .gu_ntiles = gu_ntiles, .dn_ntiles = dn_ntiles, .bucket4 = false };
                        }
                        try gpu.dispatchIndirect(self.ctx, "mk_mlx_moe_gate_up_q4_unified_fp32", &.{ gw.buffer, qg.scales, qg.biases, uw.buffer, qu.scales, qu.biases, self.arena, gb }, &xp, gb, 0, 128);
                        self.force_barrier = true;
                    }
                } else {
                    self.moe_group_ready = null;
                    if (fast_ok and rows == 1 and inter % 8 == 0 and (xp.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0) {
                        if (self.m1_sh_glu_defer) |gdef| {
                            self.m1_sh_glu_defer = null;
                            self.ctx.nano_dispatch_flags = null;
                            const shgw = self.bound[gdef.g_w];
                            const shuw = self.bound[gdef.u_w];
                            xp.mat[2] = mat(self, shgw, gdef.out);
                            xp.mat[3] = mat(self, shuw, gdef.out);
                            if (self.m1_sh_route_defer) |rdef| {
                                self.m1_sh_route_defer = null;
                                const shsw = self.bound[rdef.scalar_w];
                                const rlv = self.words(rdef.logits);
                                xp.mat[4] = mat(self, shsw, rdef.scalar_out);
                                xp.mat[5].y = rlv.off;
                                xp.mat[5].ys = rlv.stride;
                                const simds = (@as(usize, e.top_k) + 1) * (inter / 8) + 2;
                                try gpu.dispatch(self.ctx, "mk_m1_moe_gate_up_shared_route_2p_r8_hx", &.{ gw.buffer, uw.buffer, shgw.buffer, shuw.buffer, shsw.buffer, self.arena }, &xp, simds * 32, 64);
                                self.x2Written(rdef.scalar_out);
                                self.prepWritten(rdef.scalar_out);
                                self.x2Written(e.routes);
                                self.prepWritten(e.routes);
                            } else {
                                const simds = (@as(usize, e.top_k) + 1) * (inter / 8);
                                try gpu.dispatch(self.ctx, "mk_m1_moe_gate_up_shared_2p_r8_hx", &.{ gw.buffer, uw.buffer, shgw.buffer, shuw.buffer, self.arena }, &xp, simds * 32, @min(simds * 32, 64));
                            }
                            self.force_barrier = true;
                        } else {
                            const simds = @as(usize, e.top_k) * (inter / 8);
                            try gpu.dispatch(self.ctx, "mk_m1_moe_gate_up_2p_r8_hx", &.{ gw.buffer, qg.scales, qg.biases, uw.buffer, qu.scales, qu.biases, self.arena }, &xp, simds * 32, @min(simds * 32, 64));
                        }
                    } else if (fast_ok and rows == 1) {
                        const r_tiles = (inter + 1) / 2;
                        const simds = @as(usize, rows) * e.top_k * r_tiles;
                        try gpu.dispatch(self.ctx, "mk_mlx_moe_gate_up_q4_fast_r2", &.{ gw.buffer, qg.scales, qg.biases, uw.buffer, qu.scales, qu.biases, self.arena }, &xp, simds * 32, @min(simds * 32, 128));
                    } else {
                        const r_tiles = (inter + 1) / 2;
                        const simds = @as(usize, rows) * e.top_k * r_tiles;
                        try gpu.dispatch(self.ctx, "mk_mlx_moe_gate_up_q4", &.{ gw.buffer, qg.scales, qg.biases, uw.buffer, qu.scales, qu.biases, self.arena }, &xp, simds * 32, @min(simds * 32, 128));
                    }
                }
            },
            .mlx_expert_down => |e| {
                const xv = self.words(e.x);
                const rv = self.words(e.routes);
                const ov = self.words(e.out);
                const dw = self.bound[e.down_w];
                const qd = dw.quant orelse return error.InvalidMlxMoeWeight;
                const k_dim = e.x.width / e.top_k;
                p.w = dw.tensor.offset;
                p.s = qd.scale_offset;
                p.b = qd.bias_offset;
                p.sdtype = qd.scale_dtype;
                p.bdtype = qd.bias_dtype;
                p.bits = qd.bits;
                p.group = qd.group_size;
                p.x = xv.off;
                p.xs = xv.stride;
                p.y = ov.off;
                p.ys = ov.stride;
                p.z = rv.off;
                p.zs = rv.stride;
                p.n = k_dim;
                p.m = e.out.width;
                p.heads = e.top_k;
                p.dim = e.experts;
                const fast_ok = k_dim == 512 and qd.bits == 4 and qd.group_size == 64 and
                    qd.scale_dtype == 2 and qd.bias_dtype == 2 and
                    xv.off % 4 == 0 and xv.stride % 4 == 0 and e.out.width % 4 == 0 and ov.off % 4 == 0 and ov.stride % 4 == 0;
                const prefill_ok = k_dim % 64 == 0 and qd.bits == 4 and qd.group_size == 64 and
                    qd.scale_dtype == 2 and qd.bias_dtype == 2 and
                    xv.off % 4 == 0 and xv.stride % 4 == 0 and e.out.width % 4 == 0 and ov.off % 4 == 0 and ov.stride % 4 == 0;
                const dn_ntiles_w = (e.out.width + 7) / 8;
                const wide_tasks_ok = if (self.moe_group_ready) |gr|
                    gr.bucket4 and gr.wide and gr.out_state == e.routes.state and gr.off == rv.off and gr.stride == rv.stride and gr.row0 == row0 and gr.rows == rows and gr.top_k == e.top_k and gr.experts == e.experts and gr.dn_ntiles == dn_ntiles_w
                else
                    false;
                const use_sorted64 = self.moe_prefill64_active;
                self.moe_prefill64_active = false;
                const small_b4_dn_ok = fast_ok and self.knobs.q4_verify_mma and rows >= 2 and rows <= 16 and rows <= self.moe_down_rows and
                    e.experts <= 256 and e.top_k <= 16 and @as(usize, rows) * e.top_k <= 128 and
                    self.moe_group_buf != null and self.moe_down_tmp != null;
                if (fast_ok and self.knobs.q4_verify_mma and wide_tasks_ok and
                    rows > 8 and rows <= 96 and rows <= self.moe_down_rows and
                    e.experts <= 256 and e.top_k <= 16 and @as(usize, rows) * e.top_k <= 1024 and
                    self.moe_group_buf != null and self.moe_down_tmp != null and
                    self.moe_group_buf.?.wordLen() >= 6400 and
                    (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0)
                {
                    const gb = self.moe_group_buf.?;
                    self.moe_group_ready = null;
                    self.ctx.nano_dispatch_flags = null;
                    const bufs = [_]metal.Buffer{ dw.buffer, qd.scales, qd.biases, self.arena, gb, self.moe_down_tmp.? };
                    const moe_al16 = dw.tensor.offset % 16 == 0 and qd.scale_offset % 2 == 0 and qd.bias_offset % 2 == 0 and
                        (@as(usize, e.out.width) * (k_dim / 2)) % 16 == 0;
                    if (self.m1_tuned) {
                        try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_down_q4_s1_bn4_wb1_fp32_al16" else "mk_m1_mlx_moe_down_q4_s1_bn4_wb1_fp32", &bufs, &p, gb, 48, 32);
                        self.ctx.nano_dispatch_flags = if (!self.cur_traced and self.tap == null) gpu.d2_concurrent else null;
                        try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_down_q4_s1_bn4_wb2_fp32_al16" else "mk_m1_mlx_moe_down_q4_s1_bn4_wb2_fp32", &bufs, &p, gb, 60, 32);
                        try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_down_q4_s1_bn4_wb3_fp32_al16" else "mk_m1_mlx_moe_down_q4_s1_bn4_wb3_fp32", &bufs, &p, gb, 72, 32);
                        try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_down_q4_s1_bn4_wb4_fp32_al16" else "mk_m1_mlx_moe_down_q4_s1_bn4_wb4_fp32", &bufs, &p, gb, 84, 32);
                    } else {
                        try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_down_q4_s1_bn4_wb1_fp32_al16" else "mk_mlx_moe_down_q4_s1_bn4_wb1_fp32", &bufs, &p, gb, 48, 32);
                        self.ctx.nano_dispatch_flags = if (!self.cur_traced and self.tap == null) gpu.d2_concurrent else null;
                        try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_down_q4_s2_bn2_wb2_fp32_al16" else "mk_mlx_moe_down_q4_s2_bn2_wb2_fp32", &bufs, &p, gb, 128, 128);
                        try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_down_q4_s2_bn2_wb3_fp32_al16" else "mk_mlx_moe_down_q4_s2_bn2_wb3_fp32", &bufs, &p, gb, 140, 128);
                        try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_down_q4_s2_bn2_wb4_fp32_al16" else "mk_mlx_moe_down_q4_s2_bn2_wb4_fp32", &bufs, &p, gb, 152, 128);
                    }
                    self.ctx.nano_dispatch_flags = null;
                    if (self.moe_defer_reduce) {
                        self.moe_down_deferred = .{ .out_state = e.out.state, .out_off = ov.off, .out_stride = ov.stride, .row0 = row0, .rows = rows, .top_k = e.top_k, .width = e.out.width };
                    } else {
                        const red_threads = @as(usize, rows) * (e.out.width / 4);
                        try gpu.dispatch(self.ctx, "mk_mlx_moe_reduce_slots", &.{ self.moe_down_tmp.?, self.arena }, &p, red_threads, @min(red_threads, 256));
                    }
                    self.force_barrier = true;
                } else if (prefill_ok and !small_b4_dn_ok and rows > 8 and rows <= self.moe_down_rows and e.experts <= 512 and e.top_k <= 256 and
                    self.moe_group_buf != null and self.moe_down_tmp != null and self.moe_max_tiles > 0)
                {
                    self.ctx.nano_dispatch_flags = null;
                    const n_pairs = @as(usize, rows) * e.top_k;
                    p.pad_k = self.moe_max_tiles;
                    if (self.knobs.q4_verify_mma and rows >= 24) {
                        const use_sorted = xv.stride == e.x.width and self.moe_down_tmp.?.wordLen() >= n_pairs * e.out.width;
                        const dn_s64_al_ok = self.m1_tuned or (dw.tensor.offset % 16 == 0 and qd.scale_offset % 2 == 0 and qd.bias_offset % 2 == 0);
                        if (use_sorted64 and use_sorted and (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and k_dim % 64 == 0 and dn_s64_al_ok)
                        {
                            const dispatch_tiles = @min(n_pairs, n_pairs / 64 + e.experts);
                            const n_tiles32 = (e.out.width + 31) / 32;
                            if (self.m1_tuned) {
                                try gpu.dispatch(self.ctx, "mk_m1_mlx_moe_down_q4_prefill_sorted64_f16f32", &.{ dw.buffer, qd.scales, qd.biases, self.arena, self.moe_group_buf.?, self.moe_down_tmp.? }, &p, dispatch_tiles * n_tiles32 * 128, 128);
                            } else {
                                try gpu.dispatch(self.ctx, "mk_mlx_moe_down_q4_prefill_sorted64_f16f32", &.{ dw.buffer, qd.scales, qd.biases, self.arena, self.moe_group_buf.?, self.moe_down_tmp.? }, &p, dispatch_tiles * n_tiles32 * 128, 128);
                            }
                        } else {
                            const dispatch_tiles = @min(n_pairs, n_pairs / 32 + e.experts);
                            if (use_sorted) {
                                const n_tiles16 = (e.out.width + 15) / 16;
                                const k_bn16: [:0]const u8 = if (self.m1_tuned) "mk_m1_mlx_moe_down_q4_prefill_sorted_2s_bn16_db" else "mk_mlx_moe_down_q4_prefill_sorted_2s_bn16_db";
                                try gpu.dispatch(self.ctx, k_bn16, &.{ dw.buffer, qd.scales, qd.biases, self.arena, self.moe_group_buf.?, self.moe_down_tmp.? }, &p, dispatch_tiles * n_tiles16 * 64, 64);
                            } else {
                                const n_tiles = (e.out.width + 15) / 16;
                                try gpu.dispatch(self.ctx, "mk_mlx_moe_down_q4_prefill_mlx2", &.{ dw.buffer, qd.scales, qd.biases, self.arena, self.moe_group_buf.?, self.moe_down_tmp.? }, &p, dispatch_tiles * n_tiles * 64, 64);
                            }
                        }
                    } else {
                        const dispatch_tiles = @min(n_pairs, n_pairs / 8 + e.experts);
                        const n_tiles = (e.out.width + 15) / 16;
                        try gpu.dispatch(self.ctx, "mk_mlx_moe_down_q4_prefill_mma", &.{ dw.buffer, qd.scales, qd.biases, self.arena, self.moe_group_buf.?, self.moe_down_tmp.? }, &p, dispatch_tiles * n_tiles * 32, 32);
                    }
                    if (self.moe_defer_reduce) {
                        self.moe_down_deferred = .{ .out_state = e.out.state, .out_off = ov.off, .out_stride = ov.stride, .row0 = row0, .rows = rows, .top_k = e.top_k, .width = e.out.width };
                    } else {
                        const red_threads = @as(usize, rows) * (e.out.width / 4);
                        try gpu.dispatch(self.ctx, "mk_mlx_moe_reduce_slots", &.{ self.moe_down_tmp.?, self.arena }, &p, red_threads, @min(red_threads, 256));
                    }
                    self.force_barrier = true;
                } else if (small_b4_dn_ok) {
                    const gb = self.moe_group_buf.?;
                    const round_in = (p.flags & gpu.flag_round_bf16) != 0;
                    if (!round_in) {
                        const dn_ntiles = (e.out.width + 7) / 8;
                        const saved_flags = self.ctx.nano_dispatch_flags;
                        self.ctx.nano_dispatch_flags = null;
                        const moe_al16 = dw.tensor.offset % 16 == 0 and qd.scale_offset % 2 == 0 and qd.bias_offset % 2 == 0 and
                            (@as(usize, e.out.width) * (k_dim / 2)) % 16 == 0;
                        const use_b24_dspark = k_dim == 512 and self.moe_b24_dspark;
                        const use_b4_grid = self.m1_tuned or use_b24_dspark;
                        const use_b28 = self.moe_b28_dspark and use_b24_dspark and use_b4_grid;
                        const tasks_ok = if (self.moe_group_ready) |gr|
                            gr.bucket4 and !gr.wide and gr.b28 == use_b28 and gr.out_state == e.routes.state and gr.off == rv.off and gr.stride == rv.stride and gr.row0 == row0 and gr.rows == rows and gr.top_k == e.top_k and gr.experts == e.experts and gr.dn_ntiles == dn_ntiles
                        else
                            false;
                        self.moe_group_ready = null;
                        const bufs = [_]metal.Buffer{ dw.buffer, qd.scales, qd.biases, self.arena, gb, self.moe_down_tmp.? };
                        if (!tasks_ok) {
                            const gflags: u32 = (if (use_b4_grid) gpu.flag_m1_bucket4 else 0) | (if (use_b28) gpu.flag_moe_b28_dspark else 0);
                            var gp: gpu.Params = .{ .rows = rows, .row0 = row0, .x = rv.off, .xs = rv.stride, .heads = e.top_k, .dim = e.experts, .pad_r = 1, .taps = dn_ntiles, .flags = gflags };
                            try gpu.dispatch(self.ctx, "mk_mlx_moe_group_routes_tasks_b4", &.{ self.arena, gb }, &gp, 256, 256);
                        } else {
                            self.ctx.nano_dispatch_flags = saved_flags;
                        }
                        if (self.m1_tuned) {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_down_q4_s2_bn2_b1_fp32_al16" else "mk_m1_mlx_moe_down_q4_s2_bn2_b1_fp32", &bufs, &p, gb, 48, 64);
                        } else {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_down_q4_s2_bn2_b1_fp32_al16" else "mk_mlx_moe_down_q4_s2_bn2_b1_fp32", &bufs, &p, gb, 48, 64);
                        }
                        self.ctx.nano_dispatch_flags = if (!self.cur_traced and self.tap == null) gpu.d2_concurrent else null;
                        if (use_b28) {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_down_q4_b28_dspark_al16" else "mk_m1_mlx_moe_down_q4_b28_dspark", &bufs, &p, gb, 60, 64);
                        } else if (use_b24_dspark and use_b4_grid) {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_down_q4_b2_dspark_al16" else "mk_m1_mlx_moe_down_q4_b2_dspark", &bufs, &p, gb, 60, 128);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_down_q4_b3_dspark_al16" else "mk_m1_mlx_moe_down_q4_b3_dspark", &bufs, &p, gb, 72, 128);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_down_q4_b4_dspark_al16" else "mk_m1_mlx_moe_down_q4_b4_dspark", &bufs, &p, gb, 84, 128);
                        } else if (self.m1_tuned) {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_down_q4_s2_bn2_b2_fp32_al16" else "mk_m1_mlx_moe_down_q4_s2_bn2_b2_fp32", &bufs, &p, gb, 60, 128);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_down_q4_s2_bn2_b3_fp32_al16" else "mk_m1_mlx_moe_down_q4_s2_bn2_b3_fp32", &bufs, &p, gb, 72, 128);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_m1_mlx_moe_down_q4_s2_bn2_b4_fp32_al16" else "mk_m1_mlx_moe_down_q4_s2_bn2_b4_fp32", &bufs, &p, gb, 84, 128);
                        } else {
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_down_q4_s2_bn2_b2_fp32_al16" else "mk_mlx_moe_down_q4_s2_bn2_b2_fp32", &bufs, &p, gb, 60, 128);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_down_q4_s2_bn2_b3_fp32_al16" else "mk_mlx_moe_down_q4_s2_bn2_b3_fp32", &bufs, &p, gb, 72, 128);
                            try gpu.dispatchIndirect(self.ctx, if (moe_al16) "mk_mlx_moe_down_q4_s2_bn2_b4_fp32_al16" else "mk_mlx_moe_down_q4_s2_bn2_b4_fp32", &bufs, &p, gb, 84, 128);
                        }
                        self.ctx.nano_dispatch_flags = null;
                    } else {
                        const dn_ntiles = (e.out.width + 7) / 8;
                        self.ctx.nano_dispatch_flags = null;
                        const tasks_ok = if (self.moe_group_ready) |gr|
                            !gr.bucket4 and gr.out_state == e.routes.state and gr.off == rv.off and gr.stride == rv.stride and gr.row0 == row0 and gr.rows == rows and gr.top_k == e.top_k and gr.experts == e.experts and gr.dn_ntiles == dn_ntiles
                        else
                            false;
                        self.moe_group_ready = null;
                        if (!tasks_ok) {
                            var gp: gpu.Params = .{ .rows = rows, .row0 = row0, .x = rv.off, .xs = rv.stride, .heads = e.top_k, .dim = e.experts, .pad_r = 1, .taps = dn_ntiles };
                            try gpu.dispatch(self.ctx, "mk_mlx_moe_group_routes_tasks", &.{ self.arena, gb }, &gp, 256, 256);
                        }
                        try gpu.dispatchIndirect(self.ctx, "mk_mlx_moe_down_q4_unified_fp32", &.{ dw.buffer, qd.scales, qd.biases, self.arena, gb, self.moe_down_tmp.? }, &p, gb, 12, 128);
                    }
                    if (self.moe_defer_reduce) {
                        self.moe_down_deferred = .{ .out_state = e.out.state, .out_off = ov.off, .out_stride = ov.stride, .row0 = row0, .rows = rows, .top_k = e.top_k, .width = e.out.width };
                        self.force_barrier = true;
                    } else {
                        const red_threads = @as(usize, rows) * (e.out.width / 4);
                        try gpu.dispatch(self.ctx, "mk_mlx_moe_reduce_slots", &.{ self.moe_down_tmp.?, self.arena }, &p, red_threads, @min(red_threads, 256));
                        self.force_barrier = true;
                    }
                } else if (fast_ok and rows == 1 and (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0) {
                    const use_r8 = (e.out.width % 8 == 0);
                    const threads = if (use_r8) (@as(usize, e.out.width) / 8) * 32 else ((@as(usize, e.out.width) + 3) / 4) * 32;
                    const tg_dn: usize = if (use_r8) @min(threads, 64) else @min(threads, 128);
                    if (self.m1_sh_down_defer) |def| {
                        self.m1_sh_down_defer = null;
                        self.ctx.nano_dispatch_flags = null;
                        var mx: gpu.ParamsX = .{ .p = p, .count = 2 };
                        if (def.combine_out) |cout| {
                            const cv = self.words(cout);
                            mx.p.y = cv.off;
                            mx.p.ys = cv.stride;
                            self.m1_skip_shared_gate_add = true;
                        } else {
                            self.m1_sh_already_combined = true;
                        }
                        const shw = self.bound[def.linear.w];
                        const qsh = shw.quant.?;
                        const shx = self.words(def.linear.x);
                        const shg = self.words(def.sh_scalar);
                        mx.mat[0] = .{ .w = shw.tensor.offset, .s = qsh.scale_offset, .b = qsh.bias_offset, .m = def.linear.out.width, .y = shx.off, .ys = shx.stride, .sdtype = qsh.scale_dtype, .bdtype = qsh.bias_dtype };
                        mx.mat[1] = .{ .y = shg.off, .ys = shg.stride };
                        const shb = Engine.quantBuffers(shw);
                        const kdn: [:0]const u8 = if (use_r8) "mk_m1_moe_down_shared_nb_r8" else "mk_m1_moe_down_shared_nb_r4";
                        try gpu.dispatch(self.ctx, kdn, &.{ dw.buffer, qd.scales, qd.biases, shb[0], shb[1], shb[2], self.arena }, &mx, threads, tg_dn);
                    } else {
                        const kdn: [:0]const u8 = if (use_r8) "mk_m1_moe_down_nb_r8" else "mk_m1_moe_down_nb_r4";
                        try gpu.dispatch(self.ctx, kdn, &.{ dw.buffer, qd.scales, qd.biases, self.arena }, &p, threads, tg_dn);
                    }
                } else if (fast_ok) {
                    const f_tiles = (e.out.width + 3) / 4;
                    try gpu.dispatch(self.ctx, "mk_mlx_moe_down_q4_g64_fast", &.{ dw.buffer, qd.scales, qd.biases, self.arena }, &p, @as(usize, rows) * f_tiles * 256, 256);
                } else {
                    const r_tiles = (e.out.width + 1) / 2;
                    try gpu.dispatch(self.ctx, "mk_mlx_moe_down_q4", &.{ dw.buffer, qd.scales, qd.biases, self.arena }, &p, @as(usize, rows) * r_tiles * 256, 256);
                }
            },
            .qsa_attention => |a| try self.encodeQsaAttention(a, row0, rows),
            .hc_broadcast => |h| {
                const x = self.words(h.x);
                const o = self.words(h.out);
                p.x = x.off;
                p.xs = x.stride;
                p.y = o.off;
                p.ys = o.stride;
                p.n = h.x.width;
                p.heads = h.hc;
                try gpu.dispatch(self.ctx, "mk_hc_broadcast", &.{self.arena}, &p, @as(usize, rows) * h.out.width, 256);
            },
            .hc_mix => |h| {
                const xn = self.words(h.xn);
                const g = self.words(h.g);
                const o = self.words(h.out);
                p.x = xn.off;
                p.xs = xn.stride;
                p.y = g.off;
                p.ys = g.stride;
                p.z = o.off;
                p.zs = o.stride;
                p.n = h.out.width;
                p.heads = h.hc;
                try gpu.dispatch(self.ctx, "mk_hc_mix", &.{self.arena}, &p, @as(usize, rows) * h.out.width, 256);
            },
            .hc_write => |h| {
                const r = self.words(h.r);
                const bo = self.words(h.bo);
                const inj = self.words(h.inj);
                p.x = r.off;
                p.xs = r.stride;
                p.y = bo.off;
                p.ys = bo.stride;
                p.z = inj.off;
                p.zs = inj.stride;
                p.n = h.bo.width;
                p.heads = h.hc;
                try gpu.dispatch(self.ctx, "mk_hc_write", &.{self.arena}, &p, @as(usize, rows) * h.r.width, 256);
            },
            .ple_gather_cuda => |g| {
                const o = self.words(g.out);
                _ = self.program.states[g.tok_ring];
                p.y = o.off;
                p.ys = o.stride;
                p.n = g.out.width;
                p.capacity = self.slot_caps[g.tok_ring];
                const desc_buf = self.findPleAux(g.prefix) orelse return error.MissingWeight;
                const tr_buf = self.caches[g.tok_ring] orelse return error.MissingBackingCache;
                try gpu.dispatch(self.ctx, "mk_ple_gather", &.{ desc_buf, tr_buf, self.arena }, &p, @as(usize, rows) * p.n, 256);
            },
            .ple_gate_broadcast => |g| {
                const nk = self.words(g.nk);
                const nq = self.words(g.nq);
                const val = self.words(g.val);
                const o = self.words(g.out);
                p.x = nk.off;
                p.xs = nk.stride;
                p.y = nq.off;
                p.ys = nq.stride;
                p.z = val.off;
                p.zs = val.stride;
                p.every = o.off;
                p.pad_k = o.stride;
                p.n = g.val.width;
                p.heads = g.hc;
                try gpu.dispatch(self.ctx, "mk_ple_gate_broadcast", &.{self.arena}, &p, @as(usize, rows) * g.hc * 256, 256);
            },
            .route_softmax_topk => |r| {
                const lg = self.words(r.logits);
                const o = self.words(r.out);
                p.x = lg.off;
                p.xs = lg.stride;
                p.y = o.off;
                p.ys = o.stride;
                p.m = r.experts;
                p.dim = r.top_k;
                p.eps = r.eps;
                try gpu.dispatch(self.ctx, "mk_route_softmax_topk", &.{self.arena}, &p, @as(usize, rows) * 32, 128);
            },
            .expert_moe_modelopt => |e| {
                const x = self.words(e.x);
                const r = self.words(e.routes);
                const o = self.words(e.out);
                p.x = x.off;
                p.xs = x.stride;
                p.y = r.off;
                p.ys = r.stride;
                p.z = o.off;
                p.zs = o.stride;
                p.n = e.hidden;
                p.m = e.intermediate;
                p.dim = e.top_k;
                p.heads = e.experts;
                const desc_buf = self.findModelOptAux(e.layer_prefix) orelse return error.MissingWeight;
                const mid_buf = self.moe_mid orelse return error.MissingBackingCache;
                const gu_threads = @as(usize, rows) * e.top_k * e.intermediate * 32;
                try gpu.dispatch(self.ctx, "mk_moe_modelopt_gate_up", &.{ desc_buf, self.arena, mid_buf }, &p, gu_threads, 128);
                const dn_threads = @as(usize, rows) * e.hidden * 32;
                try gpu.dispatch(self.ctx, "mk_moe_modelopt_down", &.{ desc_buf, self.arena, mid_buf }, &p, dn_threads, 128);
            },
        }
    }

    fn findPleAux(self: *const Engine, prefix: []const u8) ?metal.Buffer {
        for (self.program.ops, 0..) |op, i| if (op == .ple_gather_cuda and op.ple_gather_cuda.prefix.ptr == prefix.ptr) return self.op_aux[i];
        return null;
    }
    fn findModelOptAux(self: *const Engine, prefix: []const u8) ?metal.Buffer {
        for (self.program.ops, 0..) |op, i| if (op == .expert_moe_modelopt and op.expert_moe_modelopt.layer_prefix.ptr == prefix.ptr) return self.op_aux[i];
        return null;
    }

    fn flushDeferredMoeReduce(self: *Engine) !void {
        const d = self.moe_down_deferred orelse return;
        self.moe_down_deferred = null;
        const prev_flags = self.ctx.nano_dispatch_flags;
        self.ctx.nano_dispatch_flags = null;
        defer self.ctx.nano_dispatch_flags = prev_flags;
        var p: gpu.Params = .{
            .rows = d.rows,
            .row0 = d.row0,
            .y = d.out_off,
            .ys = d.out_stride,
            .m = d.width,
            .heads = d.top_k,
        };
        const red_threads = @as(usize, d.rows) * (d.width / 4);
        try gpu.dispatch(self.ctx, "mk_mlx_moe_reduce_slots", &.{ self.moe_down_tmp.?, self.arena }, &p, red_threads, @min(red_threads, 256));
        self.force_barrier = true;
    }

    fn encodeLoopCdContrast(self: *Engine, l: @FieldType(ir.Op, "loopcd_contrast"), row0: u32, rows: u32) !void {
        var p: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = self.position };
        const strong = self.words(l.strong);
        const weak = self.words(l.weak);
        const out = self.words(l.out);
        p.x = strong.off;
        p.xs = strong.stride;
        p.y = weak.off;
        p.ys = weak.stride;
        p.z = out.off;
        p.zs = out.stride;
        p.n = l.strong.width;
        p.scale = l.omega;
        p.flags = @backingInt(l.round);
        if (l.adaptive) {
            if (p.n >= 4096) if (self.partials) |part| {
                p.every = argmax_groups;
                p.m = inkling_plan.argmaxSpan(p.n);
                try gpu.dispatch(self.ctx, "mk_loopcd_adaptive_part", &.{ self.arena, part }, &p, @as(usize, rows) * argmax_groups * 256, 256);
                try gpu.dispatch(self.ctx, "mk_loopcd_adaptive_apply", &.{ self.arena, part }, &p, @as(usize, rows) * argmax_groups * 256, 256);
                return;
            };
            try gpu.dispatch(self.ctx, "mk_loopcd_contrast_adaptive", &.{self.arena}, &p, @as(usize, rows) * 256, 256);
        } else {
            try gpu.dispatch(self.ctx, "mk_loopcd_contrast_fixed", &.{self.arena}, &p, @as(usize, rows) * p.n, 256);
        }
    }

    fn encodeQsaAttention(self: *Engine, a: @FieldType(ir.Op, "qsa_attention"), row0: u32, rows: u32) !void {
        const inv = self.words(a.in);
        const ov = self.words(a.out);
        const q_dim = a.heads * a.dim;
        const kv_dim = a.kv_heads * a.dim;
        const k_cap = self.stateCapacity(a.k_cache);
        const rk_cap = self.stateCapacity(a.idx_raw_k);
        const bk_cap = self.stateCapacity(a.idx_block_k);
        const qn = self.bound[a.q_norm];
        const kn = self.bound[a.k_norm];
        const iqn = self.bound[a.idx_q_norm];
        const ikn = self.bound[a.idx_k_norm];
        const qq = self.qsa_q orelse return error.MissingQsaScratch;
        const kv_end = self.position + row0 + rows;
        const is_sparse = kv_end > a.budget;

        const saved_flags = self.ctx.nano_dispatch_flags;
        defer self.ctx.nano_dispatch_flags = saved_flags;
        self.ctx.nano_dispatch_flags = null;

        {
            var qp: gpu.Params = .{
                .rows = rows,
                .row0 = row0,
                .pos = self.position,
                .x = inv.off,
                .xs = inv.stride,
                .z = self.table_offsets[a.freqs],
                .w = qn.tensor.offset,
                .dtype = @backingInt(qn.tensor.dtype),
                .s = kn.tensor.offset,
                .sdtype = @backingInt(kn.tensor.dtype),
                .heads = a.heads,
                .kv_heads = a.kv_heads,
                .dim = a.dim,
                .rot = a.rot,
                .capacity = k_cap,
                .eps = a.eps,
            };
            const units = @as(usize, rows) * (a.heads + a.kv_heads);
            if (self.mrope_enabled) {
                const mp = self.mrope_pos_buf orelse return error.MissingMropePos;
                if (a.dim == 256 and a.rot == 64) {
                    try gpu.dispatch(self.ctx, "mk_qsa_prep_qkv_r64_mrope", &.{
                        self.arena,
                        qq,
                        qn.buffer,
                        kn.buffer,
                        self.tables,
                        self.caches[a.k_cache].?,
                        self.caches[a.v_cache].?,
                        mp,
                    }, &qp, units * 32, 32);
                } else {
                    const tgs = (units + 3) / 4;
                    try gpu.dispatch(self.ctx, "mk_qsa_prep_qkv_mrope", &.{
                        self.arena,
                        qq,
                        qn.buffer,
                        kn.buffer,
                        self.tables,
                        self.caches[a.k_cache].?,
                        self.caches[a.v_cache].?,
                        mp,
                    }, &qp, tgs * 128, 128);
                }
            } else if (a.dim == 256 and a.rot == 64) {
                try gpu.dispatch(self.ctx, "mk_qsa_prep_qkv_r64", &.{
                    self.arena,
                    qq,
                    qn.buffer,
                    kn.buffer,
                    self.tables,
                    self.caches[a.k_cache].?,
                    self.caches[a.v_cache].?,
                }, &qp, units * 32, 32);
            } else {
                const tgs = (units + 3) / 4;
                try gpu.dispatch(self.ctx, "mk_qsa_prep_qkv", &.{
                    self.arena,
                    qq,
                    qn.buffer,
                    kn.buffer,
                    self.tables,
                    self.caches[a.k_cache].?,
                    self.caches[a.v_cache].?,
                }, &qp, tgs * 128, 128);
            }
        }

        const abs0 = self.position + row0;
        const first_r = (a.compress_ratio - 1 - (abs0 % a.compress_ratio)) % a.compress_ratio;
        const n_out: u32 = if (rows > first_r) (rows - first_r + a.compress_ratio - 1) / a.compress_ratio else 0;
        var pooled_blocks = false;
        if (a.idx_dim == 128 and a.rot == 64 and rk_cap >= rows + a.compress_ratio - 1) {
            var ip: gpu.Params = .{
                .rows = rows,
                .row0 = row0,
                .pos = self.position,
                .x = inv.off,
                .xs = inv.stride,
                .y = 2 * q_dim + 2 * kv_dim,
                .z = self.table_offsets[a.freqs],
                .w = iqn.tensor.offset,
                .dtype = @backingInt(iqn.tensor.dtype),
                .s = ikn.tensor.offset,
                .sdtype = @backingInt(ikn.tensor.dtype),
                .heads = a.idx_heads,
                .dim = a.idx_dim,
                .rot = a.rot,
                .every = a.compress_ratio,
                .capacity = rk_cap,
                .pad_k = bk_cap,
                .pad_r = n_out,
                .eps = a.eps,
                .kind = @intFromBool(is_sparse),
                .flags = 1,
            };
            const iq_units: usize = if (is_sparse) @as(usize, rows) * a.idx_heads else 0;
            const total_units = iq_units + rows + n_out;
            self.ctx.nano_dispatch_flags = if (self.knobs.concurrent_scratch and !self.cur_traced and self.tap == null) gpu.d2_concurrent else null;
            if (self.mrope_enabled) {
                const mp = self.mrope_pos_buf orelse return error.MissingMropePos;
                try gpu.dispatch(self.ctx, "mk_qsa_prep_idx_pool_mrope", &.{
                    self.arena,
                    self.qsa_iq orelse qq,
                    iqn.buffer,
                    ikn.buffer,
                    self.tables,
                    self.caches[a.idx_raw_k].?,
                    self.caches[a.idx_block_k].?,
                    mp,
                }, &ip, total_units * 32, 32);
            } else {
                try gpu.dispatch(self.ctx, "mk_qsa_prep_idx_pool", &.{
                    self.arena,
                    self.qsa_iq orelse qq,
                    iqn.buffer,
                    ikn.buffer,
                    self.tables,
                    self.caches[a.idx_raw_k].?,
                    self.caches[a.idx_block_k].?,
                }, &ip, total_units * 32, 32);
            }
            self.ctx.nano_dispatch_flags = null;
        } else {
            {
                var ip: gpu.Params = .{
                    .rows = rows,
                    .row0 = row0,
                    .pos = self.position,
                    .x = inv.off,
                    .xs = inv.stride,
                    .y = 2 * q_dim + 2 * kv_dim,
                    .z = self.table_offsets[a.freqs],
                    .w = iqn.tensor.offset,
                    .dtype = @backingInt(iqn.tensor.dtype),
                    .heads = a.idx_heads,
                    .dim = a.idx_dim,
                    .rot = a.rot,
                    .capacity = rk_cap,
                    .eps = a.eps,
                    .kind = @intFromBool(is_sparse),
                };
                const units = @as(usize, rows) * (if (is_sparse) a.idx_heads + 1 else 1);
                const tgs = (units + 3) / 4;
                self.ctx.nano_dispatch_flags = if (self.knobs.concurrent_scratch and !self.cur_traced and self.tap == null) gpu.d2_concurrent else null;
                if (self.mrope_enabled) {
                    const mp = self.mrope_pos_buf orelse return error.MissingMropePos;
                    try gpu.dispatch(self.ctx, "mk_qsa_prep_idx_mrope", &.{
                        self.arena,
                        self.qsa_iq orelse qq,
                        iqn.buffer,
                        self.tables,
                        self.caches[a.idx_raw_k].?,
                        mp,
                    }, &ip, tgs * 128, 128);
                } else {
                    try gpu.dispatch(self.ctx, "mk_qsa_prep_idx", &.{
                        self.arena,
                        self.qsa_iq orelse qq,
                        iqn.buffer,
                        self.tables,
                        self.caches[a.idx_raw_k].?,
                    }, &ip, tgs * 128, 128);
                }
                self.ctx.nano_dispatch_flags = null;
            }

            if (rows > first_r) {
                var pp: gpu.Params = .{
                    .rows = rows,
                    .row0 = row0,
                    .pos = self.position,
                    .z = self.table_offsets[a.freqs],
                    .w = ikn.tensor.offset,
                    .dtype = @backingInt(ikn.tensor.dtype),
                    .dim = a.idx_dim,
                    .rot = a.rot,
                    .every = a.compress_ratio,
                    .capacity = rk_cap,
                    .pad_k = bk_cap,
                    .eps = a.eps,
                    .flags = 1,
                };
                const tgs = (@as(usize, n_out) + 3) / 4;
                if (self.mrope_enabled) {
                    const mp = self.mrope_pos_buf orelse return error.MissingMropePos;
                    try gpu.dispatch(self.ctx, "mk_qsa_pool_blocks_packed_mrope", &.{
                        self.caches[a.idx_raw_k].?,
                        self.caches[a.idx_block_k].?,
                        ikn.buffer,
                        self.tables,
                        mp,
                    }, &pp, tgs * 128, 128);
                } else {
                    try gpu.dispatch(self.ctx, "mk_qsa_pool_blocks_packed", &.{
                        self.caches[a.idx_raw_k].?,
                        self.caches[a.idx_block_k].?,
                        ikn.buffer,
                        self.tables,
                    }, &pp, tgs * 128, 128);
                }
                pooled_blocks = true;
            }
        }

        if (!is_sparse) {
            if (rows <= 16 and a.heads == 8 * a.kv_heads and a.dim == 256 and self.qsa_partials != null and
                inv.off % 4 == 0 and inv.stride % 4 == 0 and ov.off % 4 == 0 and ov.stride % 4 == 0)
            {
                const vis = self.position + row0 + rows;
                const use_mma = vis >= 64;
                const n_tiles = (vis + 31) / 32;
                const target_s: u32 = if (rows <= 2) 32 else if (rows <= 4) 16 else if (rows <= 8) 8 else 4;
                const stripes: u32 = if (use_mma) @min(@as(u32, 32), @max(@as(u32, 1), @min(n_tiles, target_s))) else 8;
                const kname: [:0]const u8 = if (use_mma) "mk_qsa_attn_dense_striped_mma" else "mk_qsa_attn_dense_striped";
                var ap: gpu.Params = .{
                    .rows = rows,
                    .row0 = row0,
                    .pos = self.position,
                    .x = inv.off,
                    .xs = inv.stride,
                    .y = ov.off,
                    .ys = ov.stride,
                    .heads = a.heads,
                    .kv_heads = a.kv_heads,
                    .dim = a.dim,
                    .taps = stripes,
                    .capacity = k_cap,
                    .scale = a.scale,
                };
                if (pooled_blocks and self.knobs.concurrent_scratch and !self.cur_traced and self.tap == null) {
                    self.ctx.nano_dispatch_flags = gpu.d2_concurrent;
                }
                try gpu.dispatch(self.ctx, kname, &.{
                    qq,
                    self.caches[a.k_cache].?,
                    self.caches[a.v_cache].?,
                    self.qsa_partials.?,
                }, &ap, @as(usize, rows) * a.kv_heads * stripes * 256, 256);
                self.ctx.nano_dispatch_flags = null;
                if (self.qsa_merge_fast and stripes <= 32) {
                    const mthreads = @as(usize, rows) * a.heads * 64;
                    try gpu.dispatch(self.ctx, "mk_qsa_attn_merge_fast", &.{
                        self.arena,
                        self.qsa_partials.?,
                    }, &ap, mthreads, 64);
                } else {
                    const mthreads = @as(usize, rows) * a.heads * 32;
                    try gpu.dispatch(self.ctx, "mk_qsa_attn_merge", &.{
                        self.arena,
                        self.qsa_partials.?,
                    }, &ap, mthreads, 32);
                }
                return;
            }
            var ap: gpu.Params = .{
                .rows = rows,
                .row0 = row0,
                .pos = self.position,
                .x = inv.off,
                .xs = inv.stride,
                .y = ov.off,
                .ys = ov.stride,
                .heads = a.heads,
                .kv_heads = a.kv_heads,
                .dim = a.dim,
                .capacity = k_cap,
                .scale = a.scale,
            };
            const use_fast = rows > 8 and a.heads == 8 * a.kv_heads and a.dim == 256 and
                inv.off % 4 == 0 and inv.stride % 4 == 0 and ov.off % 4 == 0 and ov.stride % 4 == 0;
            const use_mma = use_fast and k_cap >= 8 and k_cap % 8 == 0 and self.position + row0 + rows <= k_cap;
            const fast_tgs = ((@as(usize, rows) + 1) / 2) * a.kv_heads;
            const dense_kname: [:0]const u8 = if (use_mma) (if (self.m1_tuned) "mk_m1_qsa_attn_dense_prefill_mma" else "mk_qsa_attn_dense_prefill_mma") else if (use_fast) "mk_qsa_attn_dense_prefill_gqa8_2r" else "mk_qsa_attn_dense";
            try gpu.dispatch(self.ctx, dense_kname, &.{
                self.arena,
                qq,
                self.caches[a.k_cache].?,
                self.caches[a.v_cache].?,
            }, &ap, if (use_fast) fast_tgs * 256 else @as(usize, rows) * a.heads * 256, 256);
            return;
        }

        const iq = self.qsa_iq orelse return error.MissingQsaScratch;
        const sel = self.qsa_sel orelse return error.MissingQsaScratch;
        const scores = self.qsa_scores orelse return error.MissingQsaScratch;
        const top_blocks = a.budget / a.compress_ratio;
        const n_blocks_max = kv_end / a.compress_ratio;
        const chunk = @max(@as(u32, 1), self.qsa_score_rows);

        var c0: u32 = 0;
        while (c0 < rows) : (c0 += chunk) {
            const cr = @min(chunk, rows - c0);
            var sp: gpu.Params = .{
                .rows = cr,
                .row0 = row0 + c0,
                .pad_r = c0,
                .pos = self.position,
                .n = top_blocks,
                .m = n_blocks_max,
                .heads = a.idx_heads,
                .dim = a.idx_dim,
                .every = a.compress_ratio,
                .capacity = bk_cap,
                .flags = 1,
            };
            if (n_blocks_max > top_blocks) {
                if (cr >= 1 and cr <= 8 and a.idx_dim == 128 and a.idx_heads == 4) {
                    const tgs = (@as(usize, n_blocks_max) + 31) / 32;
                    try gpu.dispatch(self.ctx, "mk_qsa_score_blocks_verify_mma", &.{ iq, self.caches[a.idx_block_k].?, scores }, &sp, tgs * 128, 128);
                } else if (cr > 8 and a.idx_dim == 128 and a.idx_heads == 4) {
                    const mma_tgs = ((@as(usize, cr) + 31) / 32) * ((@as(usize, n_blocks_max) + 31) / 32);
                    try gpu.dispatch(self.ctx, "mk_qsa_score_blocks_mma", &.{ iq, self.caches[a.idx_block_k].?, scores }, &sp, mma_tgs * 128, 128);
                } else {
                    const sthreads = @as(usize, cr) * n_blocks_max * 32;
                    try gpu.dispatch(self.ctx, "mk_qsa_score_blocks", &.{ iq, self.caches[a.idx_block_k].?, scores }, &sp, sthreads, @min(sthreads, 128));
                }
            }
            const use_fast_topk = n_blocks_max > 2048 and
                (if (std.c.getenv("NANO_QSA_FAST_TOPK")) |v| v[0] != '0' else true);
            if (use_fast_topk) {
                if (cr == 1) {
                    try gpu.dispatch(self.ctx, "mk_qsa_topk_exact_1024", &.{ scores, sel }, &sp, 1024, 1024);
                } else {
                    try gpu.dispatch(self.ctx, "mk_qsa_topk_exact_512", &.{ scores, sel }, &sp, @as(usize, cr) * 512, 512);
                }
            } else {
                try gpu.dispatch(self.ctx, "mk_qsa_topk_blocks", &.{ scores, sel }, &sp, @as(usize, cr) * 256, 256);
            }
        }

        if (rows <= 16 and a.heads == 8 * a.kv_heads and a.dim == 256 and self.qsa_partials != null and
            inv.off % 4 == 0 and inv.stride % 4 == 0 and ov.off % 4 == 0 and ov.stride % 4 == 0)
        {
            const use_mma = a.compress_ratio == 4;
            const n_tiles = (top_blocks + 7) / 8;
            const target_s: u32 = if (rows <= 2) 32 else if (rows <= 4) 16 else if (rows <= 8) 8 else 4;
            const vis = @min(kv_end, a.budget + a.compress_ratio);
            const stripes: u32 = if (use_mma)
                @min(@as(u32, 32), @max(@as(u32, 1), @min(n_tiles, target_s)))
            else if (vis <= 256) 8 else if (vis <= 1024) 16 else 32;
            const kname: [:0]const u8 = if (use_mma) "mk_qsa_attn_sparse_striped_mma" else "mk_qsa_attn_sparse_striped";
            var ap: gpu.Params = .{
                .rows = rows,
                .row0 = row0,
                .pos = self.position,
                .x = inv.off,
                .xs = inv.stride,
                .y = ov.off,
                .ys = ov.stride,
                .m = top_blocks,
                .heads = a.heads,
                .kv_heads = a.kv_heads,
                .dim = a.dim,
                .taps = stripes,
                .every = a.compress_ratio,
                .capacity = k_cap,
                .scale = a.scale,
            };
            try gpu.dispatch(self.ctx, kname, &.{
                qq,
                self.caches[a.k_cache].?,
                self.caches[a.v_cache].?,
                self.qsa_partials.?,
                sel,
            }, &ap, @as(usize, rows) * a.kv_heads * stripes * 256, 256);
            if (self.qsa_merge_fast and stripes <= 32) {
                const mthreads = @as(usize, rows) * a.heads * 64;
                try gpu.dispatch(self.ctx, "mk_qsa_attn_merge_fast", &.{
                    self.arena,
                    self.qsa_partials.?,
                }, &ap, mthreads, 64);
            } else {
                const mthreads = @as(usize, rows) * a.heads * 32;
                try gpu.dispatch(self.ctx, "mk_qsa_attn_merge", &.{
                    self.arena,
                    self.qsa_partials.?,
                }, &ap, mthreads, 32);
            }
            return;
        }
        var ap: gpu.Params = .{
            .rows = rows,
            .row0 = row0,
            .pos = self.position,
            .x = inv.off,
            .xs = inv.stride,
            .y = ov.off,
            .ys = ov.stride,
            .m = top_blocks,
            .heads = a.heads,
            .kv_heads = a.kv_heads,
            .dim = a.dim,
            .every = a.compress_ratio,
            .capacity = k_cap,
            .scale = a.scale,
        };
        if (rows > 8 and a.heads == 8 * a.kv_heads and a.dim == 256 and a.compress_ratio == 4 and
            inv.off % 4 == 0 and inv.stride % 4 == 0 and ov.off % 4 == 0 and ov.stride % 4 == 0)
        {
            try gpu.dispatch(self.ctx, "mk_qsa_attn_sparse_prefill_4s_mma", &.{
                self.arena,
                qq,
                self.caches[a.k_cache].?,
                self.caches[a.v_cache].?,
                sel,
            }, &ap, @as(usize, rows) * a.kv_heads * 128, 128);
            return;
        }
        try gpu.dispatch(self.ctx, "mk_qsa_attn_sparse", &.{
            self.arena,
            qq,
            self.caches[a.k_cache].?,
            self.caches[a.v_cache].?,
            sel,
        }, &ap, @as(usize, rows) * a.heads * 256, 256);
    }

    fn lsaBaseParams(self: *const Engine, layer: LsaLayer, a: @FieldType(ir.Op, "relative_attention"), out_view: ir.View, row0: u32, rows: u32, row_step: u32) gpu.LSAParams {
        const lay = self.lsa_layout;
        const q = self.words(a.q);
        const sink = self.words(a.sink);
        const bias = self.words(a.bias);
        const o = self.words(out_view);
        return .{
            .off_head_scores = lay.off_head_scores,
            .off_tg_stats = lay.off_tg_stats,
            .off_head_lse = lay.off_head_lse,
            .off_scores = lay.off_scores,
            .off_hist = lay.off_hist,
            .off_cand_count = lay.off_cand_count,
            .off_cand_m = lay.off_cand_m,
            .off_cand_u = lay.off_cand_u,
            .off_fine_cand = lay.off_fine_cand,
            .off_fine_count = lay.off_fine_count,
            .rows = rows,
            .row0 = row0,
            .pos0 = self.position + row0,
            .row_step = row_step,
            .dim = a.dim,
            .heads = a.heads,
            .kv_heads = a.kv_heads,
            .capacity = layer.capacity,
            .q_off = q.off,
            .q_stride = q.stride,
            .sink_off = sink.off,
            .sink_stride = sink.stride,
            .bias_off = bias.off,
            .bias_stride = bias.stride,
            .out_off = o.off,
            .out_stride = o.stride,
            .m = a.relative_extent,
            .budget_blocks = self.knobs.lsa_budget / 4,
            .window_blocks = self.knobs.lsa_window / 4,
            .coarse_cap = lay.coarse_cap,
            .pooled_meta_bytes = layer.pooled_meta_bytes,
            .pooled_row_bytes = layer.pooled_row_bytes,
            .list_stride = lay.list_stride,
            .score_stride = lay.score_stride,
            .head_score_stride = lay.head_score_stride,
            .cand_cap = lay.cand_cap,
            .score_tiles_x = lay.score_tiles_x,
            .has_sink = 1,
            .scale = a.scale,
        };
    }

    /// Pool newly completed 4-token fine and 16-token coarse Q4 key blocks for global LSA caches.
    fn encodeLsaPool(self: *Engine, state_id: ir.StateId, row0: u32, rows: u32) !void {
        const ls = self.lsa_layers orelse return;
        const layer = ls[state_id] orelse return;
        const fine = layer.fine orelse return;
        const p_start = self.position + row0;
        const p_end = p_start + rows;
        const start_fine = p_start / 4;
        const end_fine = @min(layer.capacity / 4, p_end / 4);
        if (end_fine <= start_fine) return;

        self.ctx.nano_dispatch_flags = null;
        self.force_barrier = true;

        var lp: gpu.LSAParams = .{
            .dim = layer.dim,
            .kv_heads = layer.kv_heads,
            .capacity = layer.capacity,
            .pooled_meta_bytes = layer.pooled_meta_bytes,
            .pooled_row_bytes = layer.pooled_row_bytes,
            .start_blk = start_fine,
            .num_blks = end_fine - start_fine,
        };
        const half_k = if (self.relative_half) |hs| hs[state_id] else null;
        if (half_k) |hk| {
            try gpu.dispatch(self.ctx, "mk_lsa_pool_fine_bf16", &.{ hk, fine }, &lp, @as(usize, lp.num_blks) * 128, 128);
        } else {
            try gpu.dispatch(self.ctx, "mk_lsa_pool_fine_f32", &.{ self.caches[state_id].?, fine }, &lp, @as(usize, lp.num_blks) * 128, 128);
        }
        if (layer.coarse) |coarse| {
            const start_coarse = p_start / 16;
            const end_coarse = @min(layer.capacity / 16, p_end / 16);
            if (end_coarse > start_coarse) {
                lp.start_blk = start_coarse;
                lp.num_blks = end_coarse - start_coarse;
                try gpu.dispatch(self.ctx, "mk_lsa_pool_coarse", &.{ fine, coarse }, &lp, @as(usize, lp.num_blks) * 128, 128);
            }
        }
    }

    pub fn lsaDecodeScoreTile(item_lim: u32) u32 {
        if (item_lim <= 2048) return 8;
        if (item_lim <= 4096) return 16;
        if (item_lim <= 8192) return 32;
        if (item_lim <= 16384) return 64;
        return 256;
    }

    pub fn lsaDecodeAggTile(n_items: u32) u32 {
        if (n_items <= 512) return 16;
        if (n_items <= 2048) return 32;
        if (n_items <= 4096) return 64;
        return 128;
    }

    fn encodeLsaSelect(
        self: *Engine,
        layer: LsaLayer,
        a: @FieldType(ir.Op, "relative_attention"),
        row0: u32,
        rows: u32,
        row_step: u32,
        block_list: metal.Buffer,
        block_count: metal.Buffer,
    ) !void {
        const scratch = self.lsa_scratch.?;
        const fine = layer.fine.?;
        const lay = self.lsa_layout;
        var lp = self.lsaBaseParams(layer, a, a.out, row0, rows, row_step);

        const budget_blocks = lp.budget_blocks;
        const window_blocks = lp.window_blocks;
        const coarse_thresh_blocks = self.knobs.lsa_coarse_threshold / 4;
        const max_total_blocks = (self.position + row0 + rows) / 4;
        const max_mid = if (max_total_blocks > 1 + window_blocks) max_total_blocks - 1 - window_blocks else 0;
        const two_stage = (layer.coarse != null) and coarse_thresh_blocks > 0 and max_mid > coarse_thresh_blocks and
            window_blocks >= 4 and (max_total_blocks / 4) > lay.coarse_cap;

        const total_units: u32 = if (row_step > 1) (rows + row_step - 1) / row_step else rows;
        var unit0: u32 = 0;
        while (unit0 < total_units) {
            const u_cnt = @min(lay.select_units, total_units - unit0);
            const batch_max_r = @min((unit0 + u_cnt) * row_step - 1, rows - 1);
            const batch_total_blocks = (self.position + row0 + batch_max_r + 1) / 4;
            const batch_mid_end = if (batch_total_blocks > 1 + budget_blocks + window_blocks) batch_total_blocks - window_blocks else 0;
            const batch_num_mid = if (batch_mid_end > 1) batch_mid_end - 1 else 0;
            const fast_dec = (u_cnt == 1 and a.dim == 128 and a.heads <= 32);

            lp.unit_offset = unit0;
            lp.units = u_cnt;
            if (!two_stage) {
                lp.stage_mode = 0;
                if (fast_dec) {
                    const dtile = Engine.lsaDecodeScoreTile(batch_total_blocks);
                    lp.tile_items = dtile;
                    lp.score_tiles_x = @max((batch_total_blocks + dtile - 1) / dtile, 1);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_score_dec", &.{ self.arena, fine, scratch }, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
                    const agg0 = Engine.lsaDecodeAggTile(batch_num_mid);
                    lp.bq_tile = agg0;
                    const agg0_tiles = @max((batch_num_mid + agg0 - 1) / agg0, 1);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_agg_hist_dec", &.{ self.arena, scratch }, &lp, @as(usize, agg0_tiles) * 256, 256);
                    if (batch_num_mid <= 1024) {
                        try gpu.dispatch(self.ctx, "mk_lsa_mh_finalize_dec", &.{ scratch, block_list, block_count }, &lp, 256, 256);
                    } else {
                        lp.tile_items = 256;
                        lp.score_tiles_x = @max((batch_num_mid + 255) / 256, 1);
                        try gpu.dispatch(self.ctx, "mk_lsa_mh_collect", &.{scratch}, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
                        try gpu.dispatch(self.ctx, "mk_lsa_mh_finalize", &.{ scratch, block_list, block_count }, &lp, 256, 256);
                    }
                } else {
                    lp.tile_items = 256;
                    lp.bq_tile = @min(u_cnt, 4);
                    lp.score_tiles_x = @max((batch_total_blocks + 255) / 256, 1);
                    const y_groups = (u_cnt + lp.bq_tile - 1) / lp.bq_tile;
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_score", &.{ self.arena, fine, scratch }, &lp, @as(usize, y_groups) * lp.score_tiles_x * 256, 256);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_reduce_lse", &.{ self.arena, scratch }, &lp, @as(usize, u_cnt) * a.heads * 32, 32);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_agg_hist", &.{scratch}, &lp, @as(usize, u_cnt) * lp.score_tiles_x * 256, 256);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_collect", &.{scratch}, &lp, @as(usize, u_cnt) * lp.score_tiles_x * 256, 256);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_finalize", &.{ scratch, block_list, block_count }, &lp, @as(usize, u_cnt) * 256, 256);
                }
            } else {
                const batch_coarse = @max(batch_total_blocks / 4, 1);
                lp.stage_mode = 1;
                if (fast_dec) {
                    const dtile1 = Engine.lsaDecodeScoreTile(batch_coarse);
                    lp.tile_items = dtile1;
                    lp.score_tiles_x = @max((batch_coarse + dtile1 - 1) / dtile1, 1);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_score_dec", &.{ self.arena, layer.coarse.?, scratch }, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
                    const agg1 = Engine.lsaDecodeAggTile(batch_coarse);
                    lp.bq_tile = agg1;
                    const agg1_tiles = @max((batch_coarse + agg1 - 1) / agg1, 1);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_agg_hist_dec", &.{ self.arena, scratch }, &lp, @as(usize, agg1_tiles) * 256, 256);
                    if (batch_coarse <= 1024) {
                        try gpu.dispatch(self.ctx, "mk_lsa_mh_finalize_dec", &.{ scratch, block_list, block_count }, &lp, 256, 256);
                    } else {
                        lp.tile_items = 256;
                        lp.score_tiles_x = @max((batch_coarse + 255) / 256, 1);
                        try gpu.dispatch(self.ctx, "mk_lsa_mh_collect", &.{scratch}, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
                        try gpu.dispatch(self.ctx, "mk_lsa_mh_coarse_expand", &.{scratch}, &lp, 256, 256);
                    }
                } else {
                    lp.tile_items = 256;
                    lp.bq_tile = @min(u_cnt, 4);
                    lp.score_tiles_x = @max((batch_coarse + 255) / 256, 1);
                    const y_groups = (u_cnt + lp.bq_tile - 1) / lp.bq_tile;
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_score", &.{ self.arena, layer.coarse.?, scratch }, &lp, @as(usize, y_groups) * lp.score_tiles_x * 256, 256);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_reduce_lse", &.{ self.arena, scratch }, &lp, @as(usize, u_cnt) * a.heads * 32, 32);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_agg_hist", &.{scratch}, &lp, @as(usize, u_cnt) * lp.score_tiles_x * 256, 256);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_collect", &.{scratch}, &lp, @as(usize, u_cnt) * lp.score_tiles_x * 256, 256);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_coarse_expand", &.{scratch}, &lp, @as(usize, u_cnt) * 256, 256);
                }

                const s2_fine_max = @min(batch_num_mid, lay.coarse_cap * 4);
                const s2_max_items = s2_fine_max + 1 + window_blocks;
                lp.stage_mode = 2;
                lp.bq_tile = 1;
                if (fast_dec) {
                    const dtile2 = Engine.lsaDecodeScoreTile(s2_max_items);
                    lp.tile_items = dtile2;
                    lp.score_tiles_x = @max((s2_max_items + dtile2 - 1) / dtile2, 1);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_score_dec", &.{ self.arena, fine, scratch }, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
                    const agg2 = Engine.lsaDecodeAggTile(s2_fine_max);
                    lp.bq_tile = agg2;
                    const agg2_tiles = @max((s2_fine_max + agg2 - 1) / agg2, 1);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_agg_hist_dec", &.{ self.arena, scratch }, &lp, @as(usize, agg2_tiles) * 256, 256);
                    if (s2_fine_max <= 1024) {
                        try gpu.dispatch(self.ctx, "mk_lsa_mh_finalize_dec", &.{ scratch, block_list, block_count }, &lp, 256, 256);
                    } else {
                        lp.tile_items = 256;
                        lp.score_tiles_x = @max((s2_fine_max + 255) / 256, 1);
                        try gpu.dispatch(self.ctx, "mk_lsa_mh_collect", &.{scratch}, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
                        try gpu.dispatch(self.ctx, "mk_lsa_mh_finalize", &.{ scratch, block_list, block_count }, &lp, 256, 256);
                    }
                } else {
                    lp.tile_items = 256;
                    lp.score_tiles_x = @max((s2_max_items + 255) / 256, 1);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_score", &.{ self.arena, fine, scratch }, &lp, @as(usize, u_cnt) * lp.score_tiles_x * 256, 256);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_reduce_lse", &.{ self.arena, scratch }, &lp, @as(usize, u_cnt) * a.heads * 32, 32);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_agg_hist", &.{scratch}, &lp, @as(usize, u_cnt) * lp.score_tiles_x * 256, 256);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_collect", &.{scratch}, &lp, @as(usize, u_cnt) * lp.score_tiles_x * 256, 256);
                    try gpu.dispatch(self.ctx, "mk_lsa_mh_finalize", &.{ scratch, block_list, block_count }, &lp, @as(usize, u_cnt) * 256, 256);
                }
            }
            unit0 += u_cnt;
        }
    }

    fn ensureLsaSelected(self: *Engine, layer: LsaLayer, a: @FieldType(ir.Op, "relative_attention"), row0: u32, rows: u32, row_step: u32) !void {
        const block_list = self.lsa_block_lists.?[layer.reuse_slot];
        const block_count = self.lsa_block_counts.?[layer.reuse_slot];
        const key: LsaSlotKey = .{ .row0 = row0, .rows = rows, .row_step = row_step };
        if (layer.donor_state) |donor_id| {
            if (self.lsa_slot_valid) |sv| if (sv[layer.reuse_slot]) |prev| if (std.meta.eql(prev, key)) return;
            const donor_layer = self.lsa_layers.?[donor_id].?;
            try self.encodeLsaSelect(donor_layer, a, row0, rows, row_step, block_list, block_count);
            return;
        }
        try self.encodeLsaSelect(layer, a, row0, rows, row_step, block_list, block_count);
        if (self.lsa_slot_valid) |sv| sv[layer.reuse_slot] = key;
    }

    fn lsaActive(self: *const Engine, a: @FieldType(ir.Op, "relative_attention"), row0: u32, rows: u32) bool {
        if (self.tap != null or a.window != 0) return false;
        const ls = self.lsa_layers orelse return false;
        if (ls[a.keys] == null or self.lsa_block_lists == null or self.lsa_block_counts == null) return false;
        const max_total_blocks = (self.position + row0 + rows) / 4;
        const dense_thresh = 1 + (self.knobs.lsa_budget / 4) + (self.knobs.lsa_window / 4);
        return max_total_blocks > dense_thresh;
    }

    /// Dispatch Multi-Head Q4 LSA selection and sparse attention when past the dense bypass threshold.
    fn encodeRelativeLsa(self: *Engine, a: @FieldType(ir.Op, "relative_attention"), out_view: ir.View, gate_view: ?ir.View, p: *gpu.Params, row0: u32, rows: u32, visible: u32) !bool {
        _ = visible;
        if (self.tap != null or a.window != 0) return false;
        const ls = self.lsa_layers orelse return false;
        const layer = ls[a.keys] orelse return false;
        const block_lists = self.lsa_block_lists orelse return false;
        const block_counts = self.lsa_block_counts orelse return false;
        const block_list = block_lists[layer.reuse_slot];
        const block_count = block_counts[layer.reuse_slot];

        const max_total_blocks = (self.position + row0 + rows) / 4;
        const dense_thresh = 1 + (self.knobs.lsa_budget / 4) + (self.knobs.lsa_window / 4);
        if (max_total_blocks <= dense_thresh) return false;

        self.ctx.nano_dispatch_flags = null;
        self.force_barrier = true;

        // Fast BF16 striped sparse decode/verify (rows = 1..8, supports inline relative bias + fused gate merge).
        if (rows >= 1 and rows <= 8 and (rows < 8 or self.cur_T <= 8 or !self.knobs.relative_tile_prefill) and rows <= self.batch and self.knobs.relative_long_fast and a.dim == 128 and a.heads == a.kv_heads * 3) {
            if (self.relative_half) |hs| if (hs[a.keys]) |half_keys| if (self.stripe_parts) |parts| {
                try self.ensureLsaSelected(layer, a, row0, rows, 1);
                const inline_bias: @FieldType(Engine, "inline_bias") = if (self.inline_bias) |ib| blk: {
                    if (ib.state == a.bias.state and ib.row0 == p.row0 and ib.rows == p.rows) {
                        self.inline_bias = null;
                        break :blk ib;
                    }
                    break :blk null;
                } else null;
                var lp = self.lsaBaseParams(layer, a, out_view, row0, rows, 1);
                const max_sparse_keys = @min(self.position + row0 + rows, dense_thresh * 4 + 3);
                const cap_parts = @as(u32, @intCast(parts.wordLen() / (@as(usize, rows) * a.heads * 130)));
                lp.taps = @min(@min(Engine.max_stripe_parts, cap_parts), @max(@as(u32, 1), Engine.stripeParts(max_sparse_keys, true)));
                p.taps = lp.taps;
                p.flags |= gpu.flag_fixed_taps;
                const rows_u: usize = @as(usize, rows);
                if (inline_bias) |ib| {
                    lp.bias_off = ib.r_off;
                    lp.bias_stride = ib.r_stride;
                    lp.rel_w_off = ib.w_off;
                    try gpu.dispatch(self.ctx, "mk_relative_lsa_decode_keys_inline_fast", &.{
                        self.arena, half_keys, hs[a.values].?, parts, block_list, block_count, ib.w_buf,
                    }, &lp, rows_u * @as(usize, a.kv_heads) * lp.taps * 256, 256);
                } else {
                    try gpu.dispatch(self.ctx, "mk_relative_lsa_decode_keys_fast", &.{
                        self.arena, half_keys, hs[a.values].?, parts, block_list, block_count,
                    }, &lp, rows_u * @as(usize, a.kv_heads) * lp.taps * 256, 256);
                }
                const o = self.words(out_view);
                p.y = o.off;
                p.ys = o.stride;
                if (gate_view) |gv| {
                    const g = self.words(gv);
                    p.z = g.off;
                    p.zs = g.stride;
                    p.flags |= gpu.flag_round_bf16 | gpu.flag_round_out;
                    try gpu.dispatch(self.ctx, "mk_relative_long_merge_gated", &.{ self.arena, parts }, p, rows_u * @as(usize, a.heads) * 128, 128);
                } else {
                    try gpu.dispatch(self.ctx, "mk_relative_long_merge_fast", &.{ self.arena, parts }, p, rows_u * @as(usize, a.heads) * 128, 128);
                }
                return true;
            };
        }

        if (gate_view != null) return false;

        // If a single-row grouped_project deferred inline_bias without fast decode path, execute it now.
        if (rows == 1) if (self.inline_bias) |ib| if (ib.state == a.bias.state and ib.row0 == p.row0 and ib.rows == p.rows) return false;

        // Fast tiled BF16 MMA sparse prefill when mirrors exist.
        if (rows >= 8 and self.knobs.relative_tile_prefill and a.dim == 128) {
            if (self.relative_half) |hs| if (hs[a.keys]) |half_keys| {
                try self.ensureLsaSelected(layer, a, row0, rows, 32);
                const lp = self.lsaBaseParams(layer, a, out_view, row0, rows, 32);
                try gpu.dispatch(self.ctx, "mk_relative_lsa_prefill", &.{
                    self.arena, half_keys, hs[a.values].?, block_list, block_count,
                }, &lp, @as(usize, (rows + 31) / 32) * a.heads * 128, 128);
                return true;
            };
        }

        // General FP32 sparse reference attention.
        try self.ensureLsaSelected(layer, a, row0, rows, 1);
        const lp = self.lsaBaseParams(layer, a, out_view, row0, rows, 1);
        try gpu.dispatch(self.ctx, "mk_relative_lsa_ref", &.{
            self.arena, self.caches[a.keys].?, self.caches[a.values].?, block_list, block_count,
        }, &lp, @as(usize, rows) * a.heads * 32, 32);
        return true;
    }
};

fn envNotZero(name: [:0]const u8) bool {
    const raw = std.c.getenv(name.ptr) orelse return true;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t");
    return !std.mem.eql(u8, s, "0");
}

fn envIsOne(name: [:0]const u8) bool {
    const raw = std.c.getenv(name.ptr) orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t");
    return std.mem.eql(u8, s, "1");
}

fn mat(self: *const Engine, w: weights.Weight, out: ir.View) gpu.Mat {
    const o = self.words(out);
    const q = w.quant.?;
    return .{ .w = w.tensor.offset, .s = q.scale_offset, .b = q.bias_offset, .m = out.width, .y = o.off, .ys = o.stride, .sdtype = q.scale_dtype, .bdtype = q.bias_dtype };
}

fn verifyQ4MmaWeight(w: weights.Weight, k: u32) bool {
    const q = w.quant orelse return false;
    return q.bits == 4 and q.group_size == 64 and k % 64 == 0;
}

fn rows8PadFlag(self: *const Engine, view: ir.View, row0: u32, input_bf16: bool) u32 {
    if (input_bf16) return 0;
    const s = self.program.states[view.state];
    if (s.kind != .scratch) return 0;
    return if (row0 + 8 <= s.capacity(self.batch, self.context)) gpu.flag_rows8_pad else 0;
}

fn rows16PadOk(self: *const Engine, view: ir.View, row0: u32, input_bf16: bool) bool {
    if (input_bf16) return false;
    const s = self.program.states[view.state];
    if (s.kind != .scratch) return false;
    return row0 + 16 <= s.capacity(self.batch, self.context);
}

fn staticFusedQ4(self: *const Engine, x: *const gpu.ParamsX) bool {
    if (!self.knobs.decode_q4_static or self.knobs.decode_rows != 2 or self.knobs.decode_tokens != 1 or
        x.p.rows != 1 or x.p.n != 2048 or x.p.group != 64) return false;
    for (x.mat[0..x.count]) |m| if (m.sdtype != 2 or m.bdtype != 2) return false;
    return true;
}

fn staticFastR1Q4(self: *const Engine, x: *const gpu.ParamsX) bool {
    if (!self.knobs.decode_q4_static or self.knobs.decode_rows != 1 or self.knobs.decode_tokens != 1 or
        x.p.rows != 1 or x.p.n != 2048 or x.p.group != 64 or x.p.x % 4 != 0 or x.p.xs % 4 != 0) return false;
    for (x.mat[0..x.count]) |m| if (m.sdtype != 2 or m.bdtype != 2) return false;
    return true;
}

fn linearTile(self: *const Engine, rows: u32) struct { r: u32, t: u32 } {
    return if (rows == 1) .{ .r = self.knobs.decode_rows, .t = self.knobs.decode_tokens } else .{ .r = self.knobs.prefill_rows, .t = self.knobs.prefill_tokens };
}

fn encodeControllerMerge(self: *Engine, ops: []const ir.Op, i: u32, rows: u32, p: *gpu.Params) !bool {
    const l0 = ops[i].linear;
    const l1 = ops[i + 1].linear;
    const m = ops[i + 2].inkling_message_merge;
    const w0 = self.bound[l0.w];
    const w1 = self.bound[l1.w];
    if (rows == 0 or rows > 8 or w0.tensor.dtype != .bf16 or w0.quant != null or
        w1.tensor.dtype != .bf16 or w1.quant != null or
        m.out.width % 4 != 0 or w0.tensor.offset % 2 != 0 or w1.tensor.offset % 2 != 0) return false;
    const xin = self.words(l0.x);
    const hid = self.words(m.hidden);
    const msg = self.words(m.message);
    const out = self.words(m.out);
    p.w = w0.tensor.offset;
    p.s = w1.tensor.offset;
    p.x = xin.off;
    p.xs = xin.stride;
    p.y = hid.off;
    p.ys = hid.stride;
    p.z = msg.off;
    p.zs = msg.stride;
    p.every = out.off;
    p.pad_k = out.stride;
    p.n = l0.x.width;
    p.m = m.out.width;
    if (m.round == .bf16) p.flags |= gpu.flag_round_bf16;
    if (self.knobs.bf16_verify_mma and self.knobs.bf16_linear_tile and l0.input_bf16 and l1.input_bf16 and
        p.n == 64 and p.m % 16 == 0 and w0.tensor.offset % 16 == 0 and w1.tensor.offset % 16 == 0 and
        xin.off % 4 == 0 and xin.stride % 4 == 0)
    {
        try gpu.dispatch(self.ctx, "mk_bf16_controller_merge_mma", &.{ w0.buffer, w1.buffer, self.arena }, p, @as(usize, p.m / 16) * 64, 64);
        return true;
    }
    try gpu.dispatch(self.ctx, "mk_bf16_controller_merge", &.{ w0.buffer, w1.buffer, self.arena }, p, @as(usize, rows) * ((@as(usize, p.m) + 3) / 4) * 32, self.knobs.linear_group);
    return true;
}

fn encodeGdnPrepConvSilu(self: *Engine, ops: []const ir.Op, i: u32, row0: u32, rows: u32) !void {
    const st = ops[i].store;
    const cv = ops[i + 1].conv;
    const act = ops[i + 2].activate;
    const w = self.bound[cv.weight];
    const xv = self.words(st.src);
    const ov = self.words(act.out);
    var p: gpu.Params = .{
        .rows = rows,
        .row0 = row0,
        .pos = self.position,
        .w = w.tensor.offset,
        .dtype = @backingInt(w.tensor.dtype),
        .x = xv.off,
        .xs = xv.stride,
        .y = ov.off,
        .ys = ov.stride,
        .n = st.src.width,
        .taps = cv.taps,
        .capacity = self.stateCapacity(cv.src),
    };
    if (rows > 16 and cv.taps <= 8) {
        self.ctx.nano_dispatch_flags = null;
        const conv_threads = @as(usize, (rows + 31) / 32) * p.n;
        try gpu.dispatch(self.ctx, "mk_gdn_conv_silu_parallel32", &.{ self.caches[cv.src].?, w.buffer, self.arena }, &p, conv_threads, @min(conv_threads, 256));
        const tail = @min(rows, @max(cv.taps - 1, 1));
        var tp = p;
        tp.rows = tail;
        tp.row0 = row0 + (rows - tail);
        const tail_threads = @as(usize, tail) * p.n;
        try gpu.dispatch(self.ctx, "mk_gdn_ring_update_tail", &.{ self.caches[cv.src].?, self.arena }, &tp, tail_threads, @min(tail_threads, 256));
        self.force_barrier = true;
    } else {
        try gpu.dispatch(self.ctx, "mk_gdn_prep_conv_silu", &.{ self.caches[cv.src].?, w.buffer, self.arena }, &p, p.n, @min(p.n, 256));
    }
}

/// Fused steps (plan.zig); each kernel reproduces the reference arithmetic.
fn encodeFused(self: *Engine, step: plan.Step, row0: u32, rows: u32) !void {
    const ops = self.program.ops;
    var p: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = self.position };
    switch (step) {
        .op => unreachable,
        .router_topk => |i| {
            const l = ops[i].linear;
            const r = ops[i + 1].route_topk_softmax;
            const w = self.bound[l.w];
            const xv = self.words(l.x);
            const ov = self.words(r.out);
            p.w = w.tensor.offset;
            p.dtype = @backingInt(w.tensor.dtype);
            p.x = xv.off;
            p.xs = xv.stride;
            p.y = ov.off;
            p.ys = ov.stride;
            p.n = l.x.width;
            p.m = r.experts;
            p.heads = r.top_k;
            try gpu.dispatch(self.ctx, "mk_qwen4_router_bf16_topk", &.{ w.buffer, self.arena }, &p, @as(usize, rows) * 256, 256);
        },
        .sh_scalar_route_softmax => |i| {
            const l = ops[i].linear;
            const r = ops[i + 1].route_topk_softmax;
            const sw = self.bound[l.w];
            const lx = self.words(l.x);
            const lo = self.words(l.out);
            const rlv = self.words(r.logits);
            const rov = self.words(r.out);
            if (self.knobs.q4_verify_mma and rows >= 2 and rows <= 16 and lx.off % 4 == 0 and lx.stride % 4 == 0 and
                verifyQ4MmaWeight(sw, l.x.width) and l.x.width % 1024 == 0 and r.experts <= 256 and r.top_k <= 16 and
                @as(usize, rows) * r.top_k <= 128 and self.moe_group_buf != null and self.moe_inter > 0 and self.moe_hidden > 0 and self.tap == null)
            {
                const gu_ntiles = (self.moe_inter + 3) / 4;
                const dn_ntiles = (self.moe_hidden + 7) / 8;
                var mx: gpu.ParamsX = .{ .p = p, .count = 1 };
                mx.p.x = rlv.off;
                mx.p.xs = rlv.stride;
                mx.p.y = rov.off;
                mx.p.ys = rov.stride;
                mx.p.z = lx.off;
                mx.p.zs = lx.stride;
                mx.p.every = lo.off;
                mx.p.pad_k = lo.stride;
                mx.p.n = r.experts;
                mx.p.m = r.top_k;
                const use_b4_grid_rt = self.m1_tuned or (self.moe_inter == 512 and self.moe_b24_dspark);
                const use_b28_rt = self.moe_b28_dspark and self.moe_b24_dspark and self.moe_inter == 512;
                const b4_regmma_tgs: u32 = if (use_b28_rt and self.moe_b28_sk4) (self.moe_inter + 7) / 8 else if (self.wide_gpu and !use_b4_grid_rt and l.x.width == 2048) (0x8000_0000 | ((self.moe_inter + 1) / 2)) else (self.moe_inter + 31) / 32;
                mx.p.dim = l.x.width;
                mx.p.pad_r = gu_ntiles;
                mx.p.taps = dn_ntiles;
                mx.p.kind = b4_regmma_tgs;
                if (l.input_bf16) mx.p.flags |= gpu.flag_round_bf16;
                if (use_b4_grid_rt) mx.p.flags |= gpu.flag_m1_bucket4;
                if (use_b28_rt) mx.p.flags |= gpu.flag_moe_b28_dspark;
                mx.mat[0] = mat(self, sw, l.out);
                const qb = Engine.quantBuffers(sw);
                try gpu.dispatch(self.ctx, "mk_qwen4_sh_scalar_route_tasks_b4", &.{ qb[0], qb[1], qb[2], self.arena, self.moe_group_buf.? }, &mx, 256, 256);
                self.moe_group_ready = .{ .out_state = r.out.state, .off = rov.off, .stride = rov.stride, .row0 = row0, .rows = rows, .top_k = r.top_k, .experts = r.experts, .gu_ntiles = gu_ntiles, .dn_ntiles = dn_ntiles, .b4_regmma_tgs = b4_regmma_tgs, .bucket4 = true, .b28 = use_b28_rt };
                self.x2Written(l.out);
                self.prepWritten(l.out);
            } else if (rows == 1 and !l.input_bf16 and verifyQ4MmaWeight(sw, l.x.width) and
                sw.quant.?.scale_dtype == 2 and sw.quant.?.bias_dtype == 2 and
                l.x.width >= 1024 and l.x.width % 1024 == 0 and l.out.width == 1 and
                r.experts <= 256 and r.top_k > 0 and r.top_k <= 32 and lx.off % 4 == 0 and
                (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0)
            {
                self.moe_group_ready = null;
                var mx: gpu.ParamsX = .{ .p = p, .count = 1 };
                mx.p.x = rlv.off;
                mx.p.xs = rlv.stride;
                mx.p.y = rov.off;
                mx.p.ys = rov.stride;
                mx.p.z = lx.off;
                mx.p.zs = lx.stride;
                mx.p.every = lo.off;
                mx.p.pad_k = lo.stride;
                mx.p.n = r.experts;
                mx.p.m = r.top_k;
                mx.p.dim = l.x.width;
                mx.mat[0] = mat(self, sw, l.out);
                const qb = Engine.quantBuffers(sw);
                try gpu.dispatch(self.ctx, "mk_m1_sh_scalar_route_r1", &.{ qb[0], qb[1], qb[2], self.arena }, &mx, 64, 64);
                self.x2Written(l.out);
                self.prepWritten(l.out);
            } else {
                self.moe_group_ready = null;
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                try self.encode(ops[i], row0, rows);
                try self.encode(ops[i + 1], row0, rows);
            }
        },
        .gdn_prep_conv_silu => |i| try encodeGdnPrepConvSilu(self, ops, i, row0, rows),
        .gdn_conv_delta => |i| {
            const st = ops[i].store;
            const cv = ops[i + 1].conv;
            const g = ops[i + 3].gated_delta_net;
            const cw = self.bound[cv.weight];
            const a_log = self.bound[g.a_log];
            const dt_bias = self.bound[g.dt_bias];
            const xv = self.words(st.src);
            const av = self.words(g.a);
            const bv = self.words(g.b);
            const ov = self.words(g.out);
            const ring_cap = self.stateCapacity(cv.src);
            if (self.gdn_tape_step_active and row0 == 0 and rows <= 16 and cv.taps == 4 and
                g.k_head_dim == 128 and g.v_head_dim % 16 == 0 and g.v_heads % g.k_heads == 0 and
                ring_cap >= rows + 3 and xv.off % 4 == 0 and xv.stride % 4 == 0 and
                2 * g.k_heads * 128 + g.v_heads * g.v_head_dim == st.src.width and
                self.gdn_tape_stride % 4 == 0 and self.tap == null and
                cw.quant == null and cw.tensor.dtype.isFloat() and
                a_log.quant == null and a_log.tensor.dtype.isFloat() and
                dt_bias.quant == null and dt_bias.tensor.dtype.isFloat())
            {
                const tapes = self.gdn_tapes orelse return error.MissingGdnTape;
                const curr_idx: usize = @intCast(self.gdn_tape_curr_idx);
                const prev_idx: usize = curr_idx ^ 1;
                var mx: gpu.ParamsX = .{ .p = p, .count = 1 };
                mx.p.w = a_log.tensor.offset;
                mx.p.dtype = @backingInt(a_log.tensor.dtype);
                mx.p.s = dt_bias.tensor.offset;
                mx.p.sdtype = @backingInt(dt_bias.tensor.dtype);
                mx.p.x = xv.off;
                mx.p.xs = xv.stride;
                mx.p.y = av.off;
                mx.p.ys = av.stride;
                mx.p.z = bv.off;
                mx.p.zs = bv.stride;
                mx.p.every = ov.off;
                mx.p.pad_k = ov.stride;
                mx.p.kv_heads = g.k_heads;
                mx.p.heads = g.v_heads;
                mx.p.dim = g.k_head_dim;
                mx.p.m = g.v_head_dim;
                mx.p.eps = g.eps;
                mx.p.taps = self.gdn_tape_step_fold;
                mx.p.capacity = self.gdn_tape_stride;
                mx.mat[0].w = cw.tensor.offset;
                mx.mat[0].sdtype = @backingInt(cw.tensor.dtype);
                mx.mat[0].m = ring_cap;
                mx.mat[0].y = st.src.width;
                const use_8s = rows <= 8 and g.v_head_dim % 32 == 0;
                const kname: [:0]const u8 = if (rows <= 4)
                    (if (use_8s) "mk_gdn_conv_verify_tape_r4_8s" else "mk_gdn_conv_verify_tape_r4")
                else if (rows <= 8)
                    (if (use_8s) "mk_gdn_conv_verify_tape_r8_8s" else "mk_gdn_conv_verify_tape_r8")
                else
                    "mk_gdn_conv_verify_tape_r16";
                const vthreads = @as(usize, g.v_heads) * (g.v_head_dim / 4) * 32;
                try gpu.dispatch(self.ctx, kname, &.{
                    a_log.buffer,
                    dt_bias.buffer,
                    self.arena,
                    self.caches[g.state].?,
                    tapes[g.state][prev_idx].?,
                    tapes[g.state][curr_idx].?,
                    self.caches[cv.src].?,
                    cw.buffer,
                }, &mx, vthreads, if (use_8s) 256 else 128);
            } else {
                try encodeGdnPrepConvSilu(self, ops, i, row0, rows);
                self.ctx.nano_dispatch_flags = null;
                try self.encode(ops[i + 3], row0, rows);
            }
        },
        .gdn_norm_gate => |i| {
            const n = ops[i].rmsnorm;
            const b = ops[i + 1].binary;
            const w = self.bound[n.weight.?];
            const xv = self.words(n.x);
            const zv = self.words(b.b);
            const ov = self.words(b.out);
            const dtype_ok = w.tensor.dtype == .bf16 or w.tensor.dtype == .f16 or w.tensor.dtype == .f32;
            if (dtype_ok and xv.off % 4 == 0 and xv.stride % 4 == 0 and zv.off % 4 == 0 and zv.stride % 4 == 0 and ov.off % 4 == 0 and ov.stride % 4 == 0) {
                p.w = w.tensor.offset;
                p.dtype = @backingInt(w.tensor.dtype);
                p.x = xv.off;
                p.xs = xv.stride;
                p.z = zv.off;
                p.zs = zv.stride;
                p.y = ov.off;
                p.ys = ov.stride;
                p.eps = n.eps;
                p.heads = n.x.width / 128;
                p.act_b = @backingInt(b.b_act);
                const total = @as(usize, rows) * p.heads * 32;
                try gpu.dispatch(self.ctx, "mk_gdn_norm_gate", &.{ w.buffer, self.arena }, &p, total, 32);
            } else {
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                try self.encode(ops[i], row0, rows);
                try self.encode(ops[i + 1], row0, rows);
            }
        },
        .bf16_cast => |i| try self.encodeRound(ops[i], row0, rows, true),
        .projections => |m| {
            const l0 = ops[m.first].linear;
            const xin = self.words(l0.x);
            const w0_proj = self.bound[l0.w];
            if (!metal.is_cuda) if (w0_proj.quant) |q0| if (q0.bits == 8) {
                var valid_q8 = !l0.input_bf16 and rows > 0;
                var all_al16 = true;
                var simds: usize = 0;
                for (0..m.count) |k| {
                    const lk = ops[m.first + k].linear;
                    const wk = self.bound[lk.w];
                    if (lk.input_bf16 or !q8Fast(wk, lk.x.width)) {
                        valid_q8 = false;
                        break;
                    }
                    const qk = wk.quant.?;
                    if (qk.group_size != q0.group_size or
                        @intFromPtr(wk.buffer.handle) != @intFromPtr(w0_proj.buffer.handle) or
                        @intFromPtr(qk.scales.handle) != @intFromPtr(w0_proj.buffer.handle) or
                        @intFromPtr(qk.biases.handle) != @intFromPtr(w0_proj.buffer.handle))
                    {
                        valid_q8 = false;
                        break;
                    }
                    if (wk.tensor.offset % 16 != 0) all_al16 = false;
                    simds += (@as(usize, lk.out.width) + 3) / 4;
                }
                const q8_verify_dspark = rows >= 2 and rows <= 8 and l0.x.width % 32 == 0 and
                    q0.group_size >= 32 and q0.group_size % 32 == 0 and xin.off % 4 == 0 and xin.stride % 4 == 0;
                if (valid_q8 and (rows == 1 or q8_verify_dspark or (rows > 8 and l0.x.width % 64 == 0))) {
                    var x: gpu.ParamsX = .{ .p = p, .count = m.count };
                    x.p.x = xin.off;
                    x.p.xs = xin.stride;
                    x.p.n = l0.x.width;
                    x.p.group = q0.group_size;
                    var dspark_tgs: usize = 0;
                    for (0..m.count) |k| {
                        const lk = ops[m.first + k].linear;
                        x.mat[k] = mat(self, self.bound[lk.w], lk.out);
                        dspark_tgs += (@as(usize, lk.out.width) + 15) / 16;
                        self.x2Written(lk.out);
                        self.prepWritten(lk.out);
                    }
                    if (rows == 1) {
                        const threads = simds * 32;
                        const kn: [:0]const u8 = if (all_al16) "mk_multi_q8_r4_al16" else "mk_multi_q8_r4";
                        try gpu.dispatch(self.ctx, kn, &.{ w0_proj.buffer, self.arena }, &x, threads, @min(threads, 128));
                    } else if (rows <= 8) {
                        const kn: [:0]const u8 = if (all_al16) "mk_multi_q8_verify_dspark_nt2_s4_al16" else "mk_multi_q8_verify_dspark_nt2_s4";
                        try gpu.dispatch(self.ctx, kn, &.{ w0_proj.buffer, self.arena }, &x, dspark_tgs * 128, 128);
                    } else {
                        const bm: usize = if (rows > 48) 64 else 32;
                        const m_tiles = (@as(usize, rows) + bm - 1) / bm;
                        var tgs: usize = 0;
                        for (0..m.count) |k| {
                            const lk = ops[m.first + k].linear;
                            tgs += ((@as(usize, lk.out.width) + 15) / 16) * m_tiles;
                        }
                        const kn: [:0]const u8 = if (rows > 48)
                            (if (all_al16) "mk_q8_prefill_multi_64x16_al16" else "mk_q8_prefill_multi_64x16")
                        else
                            (if (all_al16) "mk_q8_prefill_multi_32x16_al16" else "mk_q8_prefill_multi_32x16");
                        try gpu.dispatch(self.ctx, kn, &.{ w0_proj.buffer, self.arena }, &x, tgs * 64, 64);
                    }
                } else {
                    self.ctx.nano_dispatch_flags = null;
                    self.force_barrier = true;
                    for (0..m.count) |k| try self.encode(ops[m.first + k], row0, rows);
                }
                return;
            };
            if (!metal.is_cuda) if (w0_proj.quant) |q0| if (q0.bits == 4 and q0.group_size == 32) {
                var valid_g32 = !l0.input_bf16 and rows > 0 and l0.x.width % 32 == 0 and xin.off % 4 == 0 and xin.stride % 4 == 0;
                var all_al16 = true;
                var simds: usize = 0;
                for (0..m.count) |k| {
                    const lk = ops[m.first + k].linear;
                    const wk = self.bound[lk.w];
                    if (lk.input_bf16 or !q4Fast(wk, lk.x.width)) {
                        valid_g32 = false;
                        break;
                    }
                    const qk = wk.quant.?;
                    if (qk.group_size != 32 or qk.scale_dtype > 2 or qk.bias_dtype > 2 or
                        @intFromPtr(wk.buffer.handle) != @intFromPtr(w0_proj.buffer.handle) or
                        @intFromPtr(qk.scales.handle) != @intFromPtr(w0_proj.buffer.handle) or
                        @intFromPtr(qk.biases.handle) != @intFromPtr(w0_proj.buffer.handle))
                    {
                        valid_g32 = false;
                        break;
                    }
                    if (wk.tensor.offset % 16 != 0) all_al16 = false;
                    simds += (@as(usize, lk.out.width) + 3) / 4;
                }
                if (valid_g32 and rows >= 1 and rows <= 8) {
                    var x: gpu.ParamsX = .{ .p = p, .count = m.count };
                    x.p.x = xin.off;
                    x.p.xs = xin.stride;
                    x.p.n = l0.x.width;
                    x.p.group = 32;
                    var dspark_tgs: usize = 0;
                    for (0..m.count) |k| {
                        const lk = ops[m.first + k].linear;
                        x.mat[k] = mat(self, self.bound[lk.w], lk.out);
                        dspark_tgs += (@as(usize, lk.out.width) + 15) / 16;
                        self.x2Written(lk.out);
                        self.prepWritten(lk.out);
                    }
                    if (rows == 1) {
                        const threads = simds * 32;
                        const kn: [:0]const u8 = if (all_al16) "mk_multi_q4_g32_r4_al16" else "mk_multi_q4_g32_r4";
                        try gpu.dispatch(self.ctx, kn, &.{ w0_proj.buffer, self.arena }, &x, threads, @min(threads, 128));
                    } else {
                        const kn: [:0]const u8 = if (all_al16) "mk_multi_q4_g32_verify_dspark_nt2_s4_al16" else "mk_multi_q4_g32_verify_dspark_nt2_s4";
                        try gpu.dispatch(self.ctx, kn, &.{ w0_proj.buffer, self.arena }, &x, dspark_tgs * 128, 128);
                    }
                    return;
                } else if (rows <= 8) {
                    self.ctx.nano_dispatch_flags = null;
                    self.force_barrier = true;
                    for (0..m.count) |k| try self.encode(ops[m.first + k], row0, rows);
                    return;
                }
            };
            if (self.knobs.q4_verify_mma and rows >= 2 and rows <= 16 and xin.off % 4 == 0 and xin.stride % 4 == 0) {
                const w0 = self.bound[l0.w];
                const all_q4_g64 = verifyQ4MmaWeight(w0, l0.x.width) and blk: {
                    for (0..m.count) |k| {
                        const wk = self.bound[ops[m.first + k].linear.w];
                        const qk = wk.quant orelse break :blk false;
                        if (qk.bits != 4 or qk.group_size != 64 or qk.scales.handle != w0.buffer.handle or qk.biases.handle != w0.buffer.handle) break :blk false;
                    }
                    break :blk true;
                };
                if (all_q4_g64) {
                    var x: gpu.ParamsX = .{ .p = p, .count = m.count };
                    x.p.x = xin.off;
                    x.p.xs = xin.stride;
                    x.p.n = l0.x.width;
                    x.p.group = 64;
                    if (l0.input_bf16) x.p.flags |= gpu.flag_round_bf16;
                    if (rows <= 8) x.p.flags |= rows8PadFlag(self, l0.x, row0, l0.input_bf16);
                    if (x.p.n % 64 == 0) {
                        var total_tiles: usize = 0;
                        var stream_tiles: usize = 0;
                        var all_bf16_sb = true;
                        var all_al16 = true;
                        for (0..m.count) |k| {
                            const lk = ops[m.first + k].linear;
                            x.mat[k] = mat(self, self.bound[lk.w], lk.out);
                            if (x.mat[k].sdtype != 2 or x.mat[k].bdtype != 2) all_bf16_sb = false;
                            if (x.mat[k].w % 16 != 0 or x.mat[k].s % 2 != 0 or x.mat[k].b % 2 != 0) all_al16 = false;
                            total_tiles += (@as(usize, lk.out.width) + 15) / 16;
                            stream_tiles += (@as(usize, lk.out.width) + 3) / 4;
                        }
                        if (rows >= 9 and rows <= 16) {
                            if (all_bf16_sb and all_al16 and (x.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0) {
                                var m1_t64: usize = 0;
                                var m8_tiles: usize = 0;
                                for (0..m.count) |k| {
                                    const lk = ops[m.first + k].linear;
                                    m1_t64 += (@as(usize, lk.out.width) + 63) / 64;
                                    m8_tiles += (@as(usize, lk.out.width) + 7) / 8;
                                    self.x2Written(lk.out);
                                    self.prepWritten(lk.out);
                                }
                                if (x.p.n % 1024 == 0 and rows16PadOk(self, l0.x, row0, l0.input_bf16)) {
                                    try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_multi_sk8_bn8_m16_u4_fast_al16", &.{ w0.buffer, self.arena }, &x, m8_tiles * 256, 256);
                                } else if (x.p.n % 512 == 0 and rows16PadOk(self, l0.x, row0, l0.input_bf16)) {
                                    try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_multi_sk4_bn8_m16_u4_fast_al16", &.{ w0.buffer, self.arena }, &x, m8_tiles * 128, 128);
                                } else if (x.p.n % 256 == 0 and rows16PadOk(self, l0.x, row0, l0.input_bf16)) {
                                    try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_multi_sk4_bn16_m16_bk32_fast_al16", &.{ w0.buffer, self.arena }, &x, total_tiles * 128, 128);
                                } else {
                                    const kname: [:0]const u8 = if (x.p.n % 128 == 0) "mk_m1_multi_q4_regmma_8s_nt1_m16_k128_al16" else "mk_m1_multi_q4_regmma_8s_nt1_m16_k64_al16";
                                    try gpu.dispatch(self.ctx, kname, &.{ w0.buffer, self.arena }, &x, m1_t64 * 256, 256);
                                }
                                return;
                            }
                        } else {
                            for (0..m.count) |k| {
                                const lk = ops[m.first + k].linear;
                                self.x2Written(lk.out);
                                self.prepWritten(lk.out);
                            }
                            if (rows >= 2 and rows <= 8 and all_bf16_sb and all_al16 and (x.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and x.p.n % 512 == 0 and
                                (if (std.c.getenv("NANO_VERIFY_DSPARK")) |v| v[0] != '0' else true))
                            {
                                var t24: usize = 0;
                                for (0..m.count) |k| t24 += (@as(usize, ops[m.first + k].linear.out.width) + 23) / 24;
                                try gpu.dispatch(self.ctx, "mk_m1_multi_q4_verify_dspark_nt3_s4", &.{ w0.buffer, self.arena }, &x, t24 * 128, 128);
                            } else if (rows == 2 and all_bf16_sb and (x.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and x.p.n % 1024 == 0) {
                                try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_multi_stream_r2", &.{ w0.buffer, self.arena }, &x, stream_tiles * 128, 128);
                            } else if (rows >= 3 and rows <= 8 and all_bf16_sb and all_al16 and (x.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and x.p.n % 256 == 0) {
                                var m1_t64: usize = 0;
                                for (0..m.count) |k| m1_t64 += (@as(usize, ops[m.first + k].linear.out.width) + 63) / 64;
                                try gpu.dispatch(self.ctx, "mk_m1_multi_q4_regmma_8s_nt1_k256_h2_al16", &.{ w0.buffer, self.arena }, &x, m1_t64 * 256, 256);
                            } else if (rows >= 3 and rows <= 8 and all_bf16_sb and all_al16 and (x.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and x.p.n % 128 == 0) {
                                var m1_t64: usize = 0;
                                for (0..m.count) |k| m1_t64 += (@as(usize, ops[m.first + k].linear.out.width) + 63) / 64;
                                try gpu.dispatch(self.ctx, "mk_m1_multi_q4_regmma_4s_nt2_k128_db_al16", &.{ w0.buffer, self.arena }, &x, m1_t64 * 128, 128);
                            } else if (rows >= 3 and rows <= 8 and all_bf16_sb and (x.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and x.p.n % 256 == 0) {
                                const kname: [:0]const u8 = if (all_al16) "mk_q4_g64_fp32_regmma_multi_sk4_nt2_k64_al16" else "mk_q4_g64_fp32_regmma_multi_sk4_nt2_k64";
                                try gpu.dispatch(self.ctx, kname, &.{ w0.buffer, self.arena }, &x, total_tiles * 128, 128);
                            } else if (all_bf16_sb and (x.p.flags & gpu.flag_rows8_pad) != 0 and (x.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and x.p.n % 256 == 0) {
                                const kname: [:0]const u8 = if (all_al16) "mk_q4_g64_fp32_mma_multi_sk4_bn16_bk32_fast_al16" else "mk_q4_g64_fp32_mma_multi_sk4_bn16_bk32_fast";
                                try gpu.dispatch(self.ctx, kname, &.{ w0.buffer, self.arena }, &x, total_tiles * 128, 128);
                            } else {
                                try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_multi_1s_bn16_bk32", &.{ w0.buffer, self.arena }, &x, total_tiles * 32, 32);
                            }
                            return;
                        }
                    } else if (rows <= 8) {
                        var total_tiles: usize = 0;
                        for (0..m.count) |k| {
                            const lk = ops[m.first + k].linear;
                            x.mat[k] = mat(self, self.bound[lk.w], lk.out);
                            total_tiles += (@as(usize, lk.out.width) + 15) / 16;
                            self.x2Written(lk.out);
                            self.prepWritten(lk.out);
                        }
                        try gpu.dispatch(self.ctx, "mk_mlx_q4_g64_multi_s1_m8n16", &.{ w0.buffer, self.arena }, &x, total_tiles * 32, 32);
                        return;
                    }
                }
            }
            if (rows > 8 and self.knobs.q4_verify_mma and xin.off % 2 == 0 and xin.stride % 2 == 0 and
                (if (w0_proj.quant) |q| q.group_size == 64 else false))
            {
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                var done: [4]bool = @splat(false);
                try encodeQ4Mlx2Multi(self, ops[m.first..][0..m.count], &done, row0, rows, p.flags);
                for (0..m.count) |k| if (!done[k]) try self.encode(ops[m.first + k], row0, rows);
            } else if (rows > 1 and (self.prep != null or self.splitk != null or self.x2prep != null)) {
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                // prefill-mlx (knob mlx_multi): the unsplit ones in one launch, the rest alone.
                var done: [4]bool = @splat(false);
                if (self.knobs.mlx_multi and self.splitk != null) try encodeMlxMulti(self, ops[m.first..][0..m.count], &done, row0, rows);
                // prefill objective (prefill search): one prep, then each matrix-matrix linear;
                // prefill-mlx: each linear on its own, as MLX runs them.
                for (0..m.count) |k| if (!done[k]) try self.encode(ops[m.first + k], row0, rows);
            } else {
                var x: gpu.ParamsX = .{ .p = p, .count = m.count };
                x.p.x = xin.off;
                x.p.xs = xin.stride;
                x.p.n = l0.x.width;
                x.p.group = self.bound[l0.w].quant.?.group_size;
                const tile = linearTile(self, rows);
                const tiles_t = (@as(usize, rows) + tile.t - 1) / tile.t;
                var simds: usize = 0;
                for (0..m.count) |k| {
                    const l = ops[m.first + k].linear;
                    x.mat[k] = mat(self, self.bound[l.w], l.out);
                    simds += ((@as(usize, l.out.width) + tile.r - 1) / tile.r) * tiles_t;
                }
                var all_bf16 = (rows == 1 and x.p.n == 2048 and x.p.group == 64 and x.p.x % 4 == 0 and (x.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0);
                var all_m4 = true;
                var all_al16 = true;
                var m1_simds: usize = 0;
                if (all_bf16) {
                    for (0..m.count) |k| {
                        if (x.mat[k].sdtype != 2 or x.mat[k].bdtype != 2) all_bf16 = false;
                        const w_m = ops[m.first + k].linear.out.width;
                        if (w_m % 4 != 0) all_m4 = false;
                        if (x.mat[k].w % 16 != 0 or x.mat[k].s % 2 != 0 or x.mat[k].b % 2 != 0) all_al16 = false;
                        m1_simds += (@as(usize, w_m) + 3) / 4;
                    }
                }
                if (all_bf16) {
                    const threads = m1_simds * 32;
                    const kname: [:0]const u8 = if (all_m4 and all_al16) "mk_m1_multi_q4_k2048_r4_al16" else if (all_m4) "mk_m1_multi_q4_k2048_r4_nb" else "mk_m1_multi_q4_k2048_r4";
                    try gpu.dispatch(self.ctx, kname, &.{ self.bound[l0.w].buffer, self.arena }, &x, threads, @min(threads, 64));
                } else {
                    const kernel = if (staticFastR1Q4(self, &x)) "mk_multi_q4_fast_r1_2048" else if (staticFusedQ4(self, &x)) "mk_multi_q4_static_2048" else tileKernel("mk_multi_q4", tile.r, tile.t);
                    try gpu.dispatch(self.ctx, kernel, &.{ self.bound[l0.w].buffer, self.arena }, &x, simds * 32, self.knobs.linear_group);
                }
            }
        },
        .glu => |i| {
            const l0 = ops[i].linear;
            const l1 = ops[i + 1].linear;
            const b = ops[i + 2].binary;
            const gxin = self.words(l0.x);
            const gw0 = self.bound[l0.w];
            const gw1 = self.bound[l1.w];
            if (!metal.is_cuda) if (gw0.quant) |q0| if (q0.bits == 8) {
                const gw1_ok = if (gw1.quant) |q1| q1.bits == 8 and q1.group_size == q0.group_size and
                    @intFromPtr(gw1.buffer.handle) == @intFromPtr(gw0.buffer.handle) and
                    @intFromPtr(q1.scales.handle) == @intFromPtr(gw0.buffer.handle) and
                    @intFromPtr(q1.biases.handle) == @intFromPtr(gw0.buffer.handle) else false;
                const q0_ok = q8Fast(gw0, l0.x.width) and q8Fast(gw1, l1.x.width) and gw1_ok and
                    @intFromPtr(q0.scales.handle) == @intFromPtr(gw0.buffer.handle) and
                    @intFromPtr(q0.biases.handle) == @intFromPtr(gw0.buffer.handle) and
                    !l0.input_bf16 and !l1.input_bf16 and l0.out.width == l1.out.width;
                if (q0_ok) {
                    var x: gpu.ParamsX = .{ .p = p, .count = 2, .act_a = @backingInt(b.a_act), .act_b = @backingInt(b.b_act), .kind = @backingInt(b.kind) };
                    const o = self.words(b.out);
                    x.p.x = gxin.off;
                    x.p.xs = gxin.stride;
                    x.p.y = o.off;
                    x.p.ys = o.stride;
                    x.p.n = l0.x.width;
                    x.p.group = q0.group_size;
                    x.mat[0] = mat(self, gw0, l0.out);
                    x.mat[1] = mat(self, gw1, l1.out);
                    const al16 = x.mat[0].w % 16 == 0 and x.mat[1].w % 16 == 0;
                    if (rows == 1) {
                        const threads = ((@as(usize, l0.out.width) + 3) / 4) * 32;
                        const kn: [:0]const u8 = if (al16) "mk_glu_q8_r4_al16" else "mk_glu_q8_r4";
                        try gpu.dispatch(self.ctx, kn, &.{ gw0.buffer, self.arena }, &x, threads, @min(threads, 128));
                    } else if (rows <= 8 and x.p.n % 32 == 0 and q0.group_size >= 32 and q0.group_size % 32 == 0 and gxin.off % 4 == 0 and gxin.stride % 4 == 0) {
                        const threads = ((@as(usize, l0.out.width) + 7) / 8) * 128;
                        const kn: [:0]const u8 = if (al16) "mk_glu_q8_verify_dspark_nt1_s4_al16" else "mk_glu_q8_verify_dspark_nt1_s4";
                        try gpu.dispatch(self.ctx, kn, &.{ gw0.buffer, self.arena }, &x, threads, 128);
                    } else if (rows <= 8 or x.p.n % 64 != 0) {
                        const threads = ((@as(usize, l0.out.width) + 1) / 2) * 32;
                        const kn: [:0]const u8 = if (al16) "mk_glu_q8_verify_r2_al16" else "mk_glu_q8_verify_r2";
                        try gpu.dispatch(self.ctx, kn, &.{ gw0.buffer, self.arena }, &x, threads, @min(threads, 128));
                    } else {
                        const bm: usize = if (rows > 48) 64 else 32;
                        const tgs = ((@as(usize, l0.out.width) + 15) / 16) * ((@as(usize, rows) + bm - 1) / bm);
                        const kn: [:0]const u8 = if (rows > 48)
                            (if (al16) "mk_q8_prefill_glu_64x16_al16" else "mk_q8_prefill_glu_64x16")
                        else
                            (if (al16) "mk_q8_prefill_glu_32x16_al16" else "mk_q8_prefill_glu_32x16");
                        try gpu.dispatch(self.ctx, kn, &.{ gw0.buffer, self.arena }, &x, tgs * 128, 128);
                    }
                    self.x2Written(b.out);
                    self.prepWritten(b.out);
                } else {
                    self.ctx.nano_dispatch_flags = null;
                    self.force_barrier = true;
                    for (0..3) |k| try self.encode(ops[i + k], row0, rows);
                    self.x2Written(b.out);
                    self.prepWritten(b.out);
                }
                return;
            };
            if (!metal.is_cuda) if (gw0.quant) |q0| if (q0.bits == 4 and q0.group_size == 32 and rows <= 8) {
                const gw1_ok = if (gw1.quant) |q1| q1.bits == 4 and q1.group_size == 32 and
                    @intFromPtr(gw1.buffer.handle) == @intFromPtr(gw0.buffer.handle) and
                    @intFromPtr(q1.scales.handle) == @intFromPtr(gw0.buffer.handle) and
                    @intFromPtr(q1.biases.handle) == @intFromPtr(gw0.buffer.handle) else false;
                const q0_ok = q4Fast(gw0, l0.x.width) and q4Fast(gw1, l1.x.width) and gw1_ok and
                    l0.x.width % 32 == 0 and gxin.off % 4 == 0 and gxin.stride % 4 == 0 and
                    q0.scale_dtype <= 2 and q0.bias_dtype <= 2 and
                    gw1.quant.?.scale_dtype <= 2 and gw1.quant.?.bias_dtype <= 2 and
                    @intFromPtr(q0.scales.handle) == @intFromPtr(gw0.buffer.handle) and
                    @intFromPtr(q0.biases.handle) == @intFromPtr(gw0.buffer.handle) and
                    !l0.input_bf16 and !l1.input_bf16 and l0.out.width == l1.out.width;
                if (q0_ok) {
                    var x: gpu.ParamsX = .{ .p = p, .count = 2, .act_a = @backingInt(b.a_act), .act_b = @backingInt(b.b_act), .kind = @backingInt(b.kind) };
                    const o = self.words(b.out);
                    x.p.x = gxin.off;
                    x.p.xs = gxin.stride;
                    x.p.y = o.off;
                    x.p.ys = o.stride;
                    x.p.n = l0.x.width;
                    x.p.group = 32;
                    x.mat[0] = mat(self, gw0, l0.out);
                    x.mat[1] = mat(self, gw1, l1.out);
                    const al16 = x.mat[0].w % 16 == 0 and x.mat[1].w % 16 == 0;
                    if (rows == 1) {
                        const threads = ((@as(usize, l0.out.width) + 3) / 4) * 32;
                        const kn: [:0]const u8 = if (al16) "mk_glu_q4_g32_r4_al16" else "mk_glu_q4_g32_r4";
                        try gpu.dispatch(self.ctx, kn, &.{ gw0.buffer, self.arena }, &x, threads, @min(threads, 128));
                    } else {
                        const threads = ((@as(usize, l0.out.width) + 7) / 8) * 128;
                        const kn: [:0]const u8 = if (al16) "mk_glu_q4_g32_verify_dspark_nt1_s4_al16" else "mk_glu_q4_g32_verify_dspark_nt1_s4";
                        try gpu.dispatch(self.ctx, kn, &.{ gw0.buffer, self.arena }, &x, threads, 128);
                    }
                    self.x2Written(b.out);
                    self.prepWritten(b.out);
                    return;
                }
            };
            if (!metal.is_cuda and gw0.quant == null and gw1.quant == null and gw0.tensor.dtype == .bf16 and gw1.tensor.dtype == .bf16 and
                !l0.input_bf16 and !l1.input_bf16)
            {
                const al8 = gw0.tensor.offset % 8 == 0 and gw1.tensor.offset % 8 == 0;
                const al16 = gw0.tensor.offset % 16 == 0 and gw1.tensor.offset % 16 == 0;
                const o = self.words(b.out);
                if (l0.out.width == l1.out.width and al8 and ((rows == 1 and l0.x.width % 128 == 0 and gxin.off % 4 == 0 and gxin.stride % 4 == 0) or
                    (rows >= 2 and rows <= 8 and l0.x.width % 128 == 0 and gxin.off % 4 == 0 and gxin.stride % 4 == 0) or
                    (rows > 8 and l0.x.width % 32 == 0 and gxin.off % 2 == 0 and gxin.stride % 2 == 0)))
                {
                    var x: gpu.ParamsX = .{ .p = p, .count = 2, .act_a = @backingInt(b.a_act), .act_b = @backingInt(b.b_act), .kind = @backingInt(b.kind) };
                    x.p.x = gxin.off;
                    x.p.xs = gxin.stride;
                    x.p.y = o.off;
                    x.p.ys = o.stride;
                    x.p.n = l0.x.width;
                    x.mat[0] = .{ .w = gw0.tensor.offset, .m = l0.out.width, .y = o.off, .ys = o.stride };
                    x.mat[1] = .{ .w = gw1.tensor.offset, .m = l1.out.width, .y = o.off, .ys = o.stride };
                    if (rows == 1) {
                        const threads = ((@as(usize, l0.out.width) + 3) / 4) * 32;
                        const kn: [:0]const u8 = if (al16) "mk_glu_bf16_4x1_vec8_al16" else "mk_glu_bf16_4x1_vec8";
                        try gpu.dispatch(self.ctx, kn, &.{ gw0.buffer, gw1.buffer, self.arena }, &x, threads, @min(threads, 128));
                    } else if (rows <= 8) {
                        const threads = ((@as(usize, l0.out.width) + 7) / 8) * 128;
                        const kn: [:0]const u8 = if (al16) "mk_glu_bf16_verify_dspark_fp32_nt1_s4_al16" else "mk_glu_bf16_verify_dspark_fp32_nt1_s4";
                        try gpu.dispatch(self.ctx, kn, &.{ gw0.buffer, gw1.buffer, self.arena }, &x, threads, 128);
                    } else {
                        const tgs = ((@as(usize, l0.out.width) + 15) / 16) * ((@as(usize, rows) + 31) / 32);
                        const kn: [:0]const u8 = if (al16) "mk_glu_bf16_prefill_32x16_bk32_fp32_al16" else "mk_glu_bf16_prefill_32x16_bk32_fp32";
                        try gpu.dispatch(self.ctx, kn, &.{ gw0.buffer, gw1.buffer, self.arena }, &x, tgs * 128, 128);
                    }
                } else {
                    self.ctx.nano_dispatch_flags = null;
                    self.force_barrier = true;
                    for (0..3) |k| try self.encode(ops[i + k], row0, rows);
                }
                self.x2Written(b.out);
                self.prepWritten(b.out);
                return;
            }
            if (gw0.quant == null or gw1.quant == null) {
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                for (0..3) |k| try self.encode(ops[i + k], row0, rows);
                self.x2Written(b.out);
                self.prepWritten(b.out);
                return;
            }
            if (self.knobs.q4_verify_mma and rows >= 2 and rows <= 8 and gxin.off % 4 == 0 and gxin.stride % 4 == 0 and
                b.kind == .mul and b.a_act == .silu and b.b_act == .identity and
                verifyQ4MmaWeight(gw0, l0.x.width) and verifyQ4MmaWeight(gw1, l1.x.width))
            {
                var x: gpu.ParamsX = .{ .p = p, .count = 2, .act_a = @backingInt(b.a_act), .act_b = @backingInt(b.b_act), .kind = @backingInt(b.kind) };
                if (l0.input_bf16) x.p.flags |= gpu.flag_round_bf16;
                x.p.flags |= rows8PadFlag(self, l0.x, row0, l0.input_bf16);
                const o = self.words(b.out);
                x.p.x = gxin.off;
                x.p.xs = gxin.stride;
                x.p.y = o.off;
                x.p.ys = o.stride;
                x.p.n = l0.x.width;
                x.p.group = 64;
                x.mat[0] = mat(self, gw0, l0.out);
                x.mat[1] = mat(self, gw1, l1.out);
                if (x.p.n % 512 == 0) {
                    const stream_glu = (x.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and
                        x.mat[0].sdtype == 2 and x.mat[0].bdtype == 2 and x.mat[1].sdtype == 2 and x.mat[1].bdtype == 2;
                    if (stream_glu and x.p.n == 2048 and l0.out.width <= 1024) {
                        const glu_al16 = x.mat[0].w % 16 == 0 and x.mat[0].s % 2 == 0 and x.mat[0].b % 2 == 0 and
                            x.mat[1].w % 16 == 0 and x.mat[1].s % 2 == 0 and x.mat[1].b % 2 == 0;
                        const glu_min_rows: u32 = if (self.m1_tuned and !self.moe_b28_sk4) 5 else 2;
                        if (glu_al16 and rows >= glu_min_rows and rows <= 8 and (if (std.c.getenv("NANO_VERIFY_DSPARK")) |v| v[0] != '0' else true)) {
                            try gpu.dispatch(self.ctx, "mk_m1_glu_q4_verify_dspark_nt1_s8", &.{ gw0.buffer, self.arena }, &x, ((@as(usize, l0.out.width) + 7) / 8) * 256, 256);
                        } else if (glu_al16 and (!self.wide_gpu or rows <= 4)) {
                            const k: [:0]const u8 = if (rows <= 4) "mk_m1_glu_q4_k2048_v4_al16" else "mk_m1_glu_q4_k2048_v8_al16";
                            const threads = @as(usize, l0.out.width) * 32;
                            try gpu.dispatch(self.ctx, k, &.{ gw0.buffer, self.arena }, &x, threads, @min(threads, 64));
                        } else if (glu_al16) {
                            const k: [:0]const u8 = if (rows <= 4) "mk_q4_g64_fp32_glu_stream_sk2_r4_al16" else "mk_q4_g64_fp32_glu_stream_sk2_r8_al16";
                            try gpu.dispatch(self.ctx, k, &.{ gw0.buffer, self.arena }, &x, @as(usize, l0.out.width) * 64, 64);
                        } else {
                            const k: [:0]const u8 = if (rows <= 4)
                                (if (glu_al16) "mk_q4_g64_fp32_glu_stream_sk2_r4_al16" else "mk_q4_g64_fp32_glu_stream_sk2_r4")
                            else
                                (if (glu_al16) "mk_q4_g64_fp32_glu_stream_sk2_r8_al16" else "mk_q4_g64_fp32_glu_stream_sk2_r8");
                            try gpu.dispatch(self.ctx, k, &.{ gw0.buffer, self.arena }, &x, @as(usize, l0.out.width) * 64, 64);
                        }
                    } else {
                        const fast_glu = x.p.n % 1024 == 0 and (x.p.flags & gpu.flag_rows8_pad) != 0 and stream_glu;
                        const k = if (fast_glu) "mk_q4_g64_fp32_mma_glu_intg_sk8_bn8_u4_fast" else "mk_q4_g64_fp32_mma_glu_intg_sk8_bn8";
                        try gpu.dispatch(self.ctx, k, &.{ gw0.buffer, self.arena }, &x, ((@as(usize, l0.out.width) + 7) / 8) * 256, 256);
                    }
                } else if (x.p.n % 1024 == 0) {
                    try gpu.dispatch(self.ctx, "mk_q4_g64_glu_verify_u4", &.{ gw0.buffer, self.arena }, &x, ((@as(usize, l0.out.width) + 3) / 4) * 128, 128);
                } else {
                    try gpu.dispatch(self.ctx, "mk_mlx_q4_g64_glu_verify_r1", &.{ gw0.buffer, self.arena }, &x, @as(usize, l0.out.width) * 32, 128);
                }
                self.x2Written(b.out);
                self.prepWritten(b.out);
                return;
            }
            if (self.knobs.q4_verify_mma and rows >= 9 and rows <= 16 and gxin.off % 4 == 0 and gxin.stride % 4 == 0 and
                !l0.input_bf16 and (p.flags & gpu.flag_round_out) == 0 and
                b.kind == .mul and b.a_act == .silu and b.b_act == .identity and
                l0.x.width == 2048 and l0.out.width <= 1024 and l0.out.width == l1.out.width and
                verifyQ4MmaWeight(gw0, l0.x.width) and verifyQ4MmaWeight(gw1, l1.x.width) and
                gw0.quant.?.scale_dtype == 2 and gw0.quant.?.bias_dtype == 2 and
                gw1.quant.?.scale_dtype == 2 and gw1.quant.?.bias_dtype == 2 and
                @intFromPtr(gw0.quant.?.scales.handle) == @intFromPtr(gw0.buffer.handle) and
                @intFromPtr(gw0.quant.?.biases.handle) == @intFromPtr(gw0.buffer.handle) and
                @intFromPtr(gw1.buffer.handle) == @intFromPtr(gw0.buffer.handle) and
                @intFromPtr(gw1.quant.?.scales.handle) == @intFromPtr(gw0.buffer.handle) and
                @intFromPtr(gw1.quant.?.biases.handle) == @intFromPtr(gw0.buffer.handle))
            {
                var x: gpu.ParamsX = .{ .p = p, .count = 2, .act_a = @backingInt(b.a_act), .act_b = @backingInt(b.b_act), .kind = @backingInt(b.kind) };
                const o = self.words(b.out);
                x.p.x = gxin.off;
                x.p.xs = gxin.stride;
                x.p.y = o.off;
                x.p.ys = o.stride;
                x.p.n = l0.x.width;
                x.p.group = 64;
                x.mat[0] = mat(self, gw0, l0.out);
                x.mat[1] = mat(self, gw1, l1.out);
                const glu_al16 = x.mat[0].w % 16 == 0 and x.mat[0].s % 2 == 0 and x.mat[0].b % 2 == 0 and
                    x.mat[1].w % 16 == 0 and x.mat[1].s % 2 == 0 and x.mat[1].b % 2 == 0;
                if (glu_al16 and rows16PadOk(self, l0.x, row0, l0.input_bf16)) {
                    try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_glu_intg_sk8_bn8_m16_u4_fast_al16", &.{ gw0.buffer, self.arena }, &x, ((@as(usize, l0.out.width) + 7) / 8) * 256, 256);
                } else {
                    const k: [:0]const u8 = if (glu_al16) "mk_q4_g64_fp32_glu_stream_sk2_r16_al16" else "mk_q4_g64_fp32_glu_stream_sk2_r16";
                    try gpu.dispatch(self.ctx, k, &.{ gw0.buffer, self.arena }, &x, @as(usize, l0.out.width) * 64, 64);
                }
                self.x2Written(b.out);
                self.prepWritten(b.out);
                return;
            }
            if (self.knobs.q4_verify_mma and rows > 8 and l0.out.width == l1.out.width and gxin.off % 2 == 0 and gxin.stride % 2 == 0 and
                verifyQ4MmaWeight(gw0, l0.x.width) and verifyQ4MmaWeight(gw1, l1.x.width) and
                gw0.quant.?.scale_dtype == 2 and gw0.quant.?.bias_dtype == 2 and
                gw1.quant.?.scale_dtype == 2 and gw1.quant.?.bias_dtype == 2 and
                @intFromPtr(gw0.quant.?.scales.handle) == @intFromPtr(gw0.buffer.handle) and
                @intFromPtr(gw0.quant.?.biases.handle) == @intFromPtr(gw0.buffer.handle) and
                @intFromPtr(gw1.buffer.handle) == @intFromPtr(gw0.buffer.handle) and
                @intFromPtr(gw1.quant.?.scales.handle) == @intFromPtr(gw0.buffer.handle) and
                @intFromPtr(gw1.quant.?.biases.handle) == @intFromPtr(gw0.buffer.handle))
            {
                var x: gpu.ParamsX = .{ .p = p, .count = 2, .act_a = @backingInt(b.a_act), .act_b = @backingInt(b.b_act), .kind = @backingInt(b.kind) };
                if (l0.input_bf16) x.p.flags |= gpu.flag_round_bf16;
                x.p.flags |= rows8PadFlag(self, l0.x, row0, l0.input_bf16);
                const o = self.words(b.out);
                x.p.x = gxin.off;
                x.p.xs = gxin.stride;
                x.p.y = o.off;
                x.p.ys = o.stride;
                x.p.n = l0.x.width;
                x.p.group = 64;
                x.mat[0] = mat(self, gw0, l0.out);
                x.mat[1] = mat(self, gw1, l1.out);
                if (rows > 8 and rows <= 64 and (x.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and !l0.input_bf16 and
                    x.p.n % 64 == 0 and x.p.x % 2 == 0 and x.p.xs % 2 == 0 and
                    x.mat[0].w % 16 == 0 and x.mat[0].s % 2 == 0 and x.mat[0].b % 2 == 0 and
                    x.mat[1].w % 16 == 0 and x.mat[1].s % 2 == 0 and x.mat[1].b % 2 == 0)
                {
                    const tgs = ((@as(usize, l0.out.width) + 15) / 16) * ((@as(usize, rows) + 15) / 16);
                    try gpu.dispatch(self.ctx, "mk_q4_g64_prefill_glu_16x16_bk64_fp32_al16", &.{ gw0.buffer, self.arena }, &x, tgs * 64, 64);
                } else if (rows > 128 and (x.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and !l0.input_bf16 and
                    x.p.n % 64 == 0 and x.p.x % 2 == 0 and x.p.xs % 2 == 0 and
                    x.mat[0].w % 16 == 0 and x.mat[0].s % 2 == 0 and x.mat[0].b % 2 == 0 and
                    x.mat[1].w % 16 == 0 and x.mat[1].s % 2 == 0 and x.mat[1].b % 2 == 0)
                {
                    const tgs = ((@as(usize, l0.out.width) + 15) / 16) * ((@as(usize, rows) + 63) / 64);
                    const k_glu: [:0]const u8 = if (self.m1_tuned) "mk_m1_q4_g64_prefill_glu_64x16_bk64_f16f32_al16" else "mk_q4_g64_prefill_glu_64x16_bk64_f16f32_al16";
                    try gpu.dispatch(self.ctx, k_glu, &.{ gw0.buffer, self.arena }, &x, tgs * 128, 128);
                } else {
                    const tgs = ((@as(usize, l0.out.width) + 15) / 16) * ((@as(usize, rows) + 63) / 64);
                    try gpu.dispatch(self.ctx, "mk_mlx2_glu_bf16_g64", &.{ gw0.buffer, self.arena }, &x, tgs * 64, 64);
                }
                self.x2Written(b.out);
                self.prepWritten(b.out);
                return;
            }
            if (rows > 1 and self.x2prep != null) {
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                // climb 2, exact prefill: gate, up and the product as the reference's three operations.
                for (0..3) |k| try self.encode(ops[i + k], row0, rows);
                self.x2Written(b.out);
                self.prepWritten(b.out);
                return;
            }
            if (rows > 1 and self.splitk != null and mlxApplies(self.bound[l0.w], l0.x.width, l0.out.width, rows) and
                mlxApplies(self.bound[l1.w], l1.x.width, l1.out.width, rows))
            {
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                // prefill-mlx: gate, up and the silu product as MLX runs them, three operations
                // (with mlx_multi gate and up in one launch when neither is split).
                // c2-prefill-mlx (knob mlx_glu2): gate, up and the product in one launch.
                if (self.knobs.mlx_glu2 and try encodeMlx2Glu(self, l0, l1, b, row0, rows)) {
                    self.prepWritten(b.out);
                    return;
                }
                var done: [4]bool = @splat(false);
                if (self.knobs.mlx_multi) try encodeMlxMulti(self, ops[i..][0..2], &done, row0, rows);
                for (0..3) |k| if (k == 2 or !done[k]) try self.encode(ops[i + k], row0, rows);
                self.prepWritten(b.out);
                return;
            }
            var x: gpu.ParamsX = .{ .p = p, .count = 2, .act_a = @backingInt(b.a_act), .act_b = @backingInt(b.b_act), .kind = @backingInt(b.kind) };
            const xin = self.words(l0.x);
            const o = self.words(b.out);
            x.p.x = xin.off;
            x.p.xs = xin.stride;
            x.p.y = o.off;
            x.p.ys = o.stride;
            x.p.n = l0.x.width;
            x.p.group = self.bound[l0.w].quant.?.group_size;
            x.mat[0] = mat(self, self.bound[l0.w], l0.out);
            x.mat[1] = mat(self, self.bound[l1.w], l1.out);
            if (rows > 1 and self.prep != null) {
                // prefill objective (prefill search)
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                x.p.z = try self.prepare(l0.x, row0, rows);
                const k = self.knobs;
                const wbuf = self.bound[l0.w].buffer;
                const simds = ((@as(usize, l0.out.width) + k.mm_rows - 1) / k.mm_rows) * ((@as(usize, rows) + k.mm_tokens - 1) / k.mm_tokens);
                try gpu.dispatch(self.ctx, mmKernel("mk_mm_glu_q4", k), &.{ wbuf, self.arena, self.prep.? }, &x, simds * 32, k.mm_group);
                self.prepWritten(b.out);
                return;
            }
            if (rows == 1 and x.p.n == 2048 and x.p.group == 64 and x.p.x % 4 == 0 and
                x.mat[0].sdtype == 2 and x.mat[0].bdtype == 2 and x.mat[1].sdtype == 2 and x.mat[1].bdtype == 2 and
                (x.p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0)
            {
                const threads = @as(usize, l0.out.width) * 32;
                try gpu.dispatch(self.ctx, "mk_m1_glu_q4_k2048_r1", &.{ self.bound[l0.w].buffer, self.arena }, &x, threads, @min(threads, 128));
            } else {
                const tile = linearTile(self, rows);
                const simds = ((@as(usize, l0.out.width) + tile.r - 1) / tile.r) * ((@as(usize, rows) + tile.t - 1) / tile.t);
                const kernel = if (staticFastR1Q4(self, &x)) "mk_glu_q4_fast_r1_2048" else if (staticFusedQ4(self, &x)) "mk_glu_q4_static_2048" else tileKernel("mk_glu_q4", tile.r, tile.t);
                try gpu.dispatch(self.ctx, kernel, &.{ self.bound[l0.w].buffer, self.arena }, &x, simds * 32, self.knobs.linear_group);
            }
        },
        .norms => |i| {
            const n1 = ops[i].rmsnorm;
            const add = ops[i + 1].binary;
            const n2 = ops[i + 2].rmsnorm;
            const w1 = self.bound[n1.weight.?];
            const w2 = self.bound[n2.weight.?];
            const y = self.words(n1.x);
            const r = self.words(add.out);
            const o = self.words(n2.out);
            p.x = y.off;
            p.xs = y.stride;
            p.y = r.off;
            p.ys = r.stride;
            p.z = o.off;
            p.zs = o.stride;
            p.n = n1.group;
            p.eps = n1.eps;
            p.w = w1.tensor.offset;
            p.dtype = @backingInt(w1.tensor.dtype);
            p.s = w2.tensor.offset;
            p.sdtype = @backingInt(w2.tensor.dtype);
            // The add's operand order: r + t (kind 0) or t + r (kind 1).
            p.kind = if (add.a.state == n1.out.state and add.a.col == n1.out.col) 1 else 0;
            const tg = gpu.normThreads(n1.group);
            // decode climb 2 (knob d2_norm_regs): operands in registers, single-row forwards.
            const regs = self.knobs.d2_norm_regs and rows == 1 and n1.group <= 4 * tg;
            try gpu.dispatch(self.ctx, if (regs) "mk_d2_norm_add_norm" else "mk_norm_add_norm", &.{ w1.buffer, self.arena }, &p, @as(usize, rows) * tg, tg);
        },
        .conv => |i| {
            const m0 = ops[i].binary;
            const cv = ops[i + 2].conv;
            const m1 = ops[i + 3].binary;
            const w = self.bound[cv.weight];
            const conv_left = m1.a.state == cv.out.state and m1.a.col == cv.out.col;
            const other = if (conv_left) m1.b else m1.a;
            const a = self.words(m0.a);
            const b = self.words(m0.b);
            const c = self.words(other);
            const o = self.words(m1.out);
            p.x = a.off;
            p.xs = a.stride;
            p.y = b.off;
            p.ys = b.stride;
            p.z = c.off;
            p.zs = c.stride;
            p.m = o.off;
            p.every = o.stride;
            p.n = cv.out.width;
            p.taps = cv.taps;
            p.w = w.tensor.offset;
            p.dtype = @backingInt(w.tensor.dtype);
            p.capacity = self.stateCapacity(cv.src);
            p.act_a = @as(u32, @backingInt(m0.a_act)) | (@as(u32, @backingInt(m0.b_act)) << 2);
            p.act_b = @as(u32, @backingInt(m1.a_act)) | (@as(u32, @backingInt(m1.b_act)) << 2);
            p.kind = @intFromBool(conv_left);
            if (rows > 1 and self.knobs.conv_rows) {
                // prefill-mlx (exact): store every row's product, then convolve all rows in parallel.
                try gpu.dispatch(self.ctx, "mk_gated_conv_store", &.{ self.caches[cv.src].?, self.arena }, &p, @as(usize, rows) * p.n, 256);
                // c2-prefill-mlx (knob conv_rows2): the same arithmetic without a modulo per tap.
                const rows_kernel: [:0]const u8 = if (self.knobs.conv_rows2) "mk_gated_conv_rows2" else "mk_gated_conv_rows";
                try gpu.dispatch(self.ctx, rows_kernel, &.{ self.caches[cv.src].?, w.buffer, self.arena }, &p, @as(usize, rows) * p.n, 256);
                return;
            }
            try gpu.dispatch(self.ctx, "mk_gated_conv", &.{ self.caches[cv.src].?, w.buffer, self.arena }, &p, p.n, 64);
        },
        .shared_gate_add => |i| {
            if (self.m1_skip_shared_gate_add) {
                self.m1_skip_shared_gate_add = false;
                return;
            }
            const m0 = ops[i].binary;
            const a1 = ops[i + 1].binary;
            const other = if (a1.b.state == m0.out.state and a1.b.col == m0.out.col and a1.b.width == m0.out.width) a1.a else a1.b;
            const ov = self.words(other);
            const sv = self.words(m0.a);
            const gv = self.words(m0.b);
            const dv = self.words(a1.out);
            if (m0.a.width % 4 == 0 and ov.off % 4 == 0 and ov.stride % 4 == 0 and
                sv.off % 4 == 0 and sv.stride % 4 == 0 and dv.off % 4 == 0 and dv.stride % 4 == 0)
            {
                p.x = ov.off;
                p.xs = ov.stride;
                p.y = sv.off;
                p.ys = sv.stride;
                p.z = gv.off;
                p.zs = gv.stride;
                p.every = dv.off;
                p.pad_k = dv.stride;
                p.n = m0.a.width / 4;
                const threads = @as(usize, rows) * p.n;
                try gpu.dispatch(self.ctx, "mk_qwen4_shared_gate_add", &.{self.arena}, &p, threads, @min(threads, 256));
            } else {
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                try self.encode(ops[i], row0, rows);
                try self.encode(ops[i + 1], row0, rows);
            }
        },
        .hyper_down_gate => |i| {
            const l = ops[i].linear;
            const h = ops[i + 1].hyper_low_gate;
            const w = self.bound[l.w];
            Engine.quantParams(&p, w);
            const x = self.words(l.x);
            const o = self.words(h.out);
            p.x = x.off;
            p.xs = x.stride;
            p.y = o.off;
            p.ys = o.stride;
            p.n = l.x.width;
            p.m = h.out.width;
            p.pad_k = h.low_width;
            p.heads = h.streams;
            const qb = Engine.quantBuffers(w);
            if (rows == 1 and !l.input_bf16 and verifyQ4MmaWeight(w, p.n) and p.sdtype == 2 and p.bdtype == 2 and
                p.n == 8192 and p.m % 4 == 0 and x.off % 4 == 0 and (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0)
            {
                const al16 = (p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0);
                const kn: [:0]const u8 = if (al16) "mk_m1_hyper_down_gate_r4_s8_al16" else "mk_m1_hyper_down_gate_r4_s8";
                try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena }, &p, (@as(usize, p.m) / 4) * 256, 256);
            } else if (rows == 1 and !l.input_bf16 and verifyQ4MmaWeight(w, p.n) and p.sdtype == 2 and p.bdtype == 2 and
                p.n == 8192 and x.off % 4 == 0 and (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0)
            {
                try gpu.dispatch(self.ctx, "mk_m1_hyper_down_gate_k8192", &.{ qb[0], qb[1], qb[2], self.arena }, &p, @as(usize, p.m) * 128, 128);
            } else if (rows == 1 and !l.input_bf16 and verifyQ4MmaWeight(w, p.n) and p.sdtype == 2 and p.bdtype == 2 and
                p.n >= 512 and p.n % 512 == 0 and x.off % 4 == 0 and x.stride % 4 == 0)
            {
                try gpu.dispatch(self.ctx, "mk_q4_g64_hyper_down_gate_r1", &.{ qb[0], qb[1], qb[2], self.arena }, &p, @as(usize, p.m) * 128, 128);
            } else if (self.knobs.q4_verify_mma and rows >= 2 and rows <= 8 and verifyQ4MmaWeight(w, p.n) and
                p.n >= 512 and p.n % 512 == 0 and p.m <= 512 and x.off % 4 == 0 and x.stride % 4 == 0)
            {
                if (l.input_bf16) p.flags |= gpu.flag_round_bf16;
                p.flags |= rows8PadFlag(self, l.x, row0, l.input_bf16);
                const fast_q4 = (p.flags & gpu.flag_rows8_pad) != 0 and (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and p.sdtype == 2 and p.bdtype == 2;
                const stream_q4 = (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and p.sdtype == 2 and p.bdtype == 2;
                const al16 = p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0;
                if (p.n == 8192) {
                    const hd_min_rows: u32 = if (self.m1_tuned and !self.moe_b28_sk4) 5 else 2;
                    if (stream_q4 and al16 and rows >= hd_min_rows and rows <= 8 and (if (std.c.getenv("NANO_VERIFY_DSPARK")) |v| v[0] != '0' else true)) {
                        try gpu.dispatch(self.ctx, "mk_m1_hyper_down_gate_dspark_nt1_s8", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                    } else if (!self.wide_gpu and stream_q4 and al16 and rows >= 5 and rows <= 8) {
                        try gpu.dispatch(self.ctx, "mk_m1_hyper_down_gate_sk8_mma_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                    } else if (self.m1_tuned and stream_q4 and al16 and p.m % 2 == 0) {
                        const k: [:0]const u8 = if (rows <= 4) "mk_m1_hyper_down_gate_v4_al16" else "mk_m1_hyper_down_gate_v8_al16";
                        try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, (@as(usize, p.m) / 2) * 256, 256);
                    } else if (stream_q4 and rows <= 4) {
                        const k: [:0]const u8 = if (al16) "mk_q4_g64_fp32_stream_sk16_bn1_r4_al16" else "mk_q4_g64_fp32_stream_sk16_bn1_r4";
                        try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, @as(usize, p.m) * 256, 256);
                    } else if (stream_q4 and rows >= 5) {
                        const k: [:0]const u8 = if (al16) "mk_q4_g64_fp32_stream_sk4_bn2_r8_al16" else "mk_q4_g64_fp32_stream_sk4_bn2_r8";
                        try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 1) / 2) * 128, 128);
                    } else {
                        const k = if (fast_q4) "mk_q4_g64_fp32_mma_intg_sk16_bn8_u4_fast" else "mk_q4_g64_fp32_mma_intg_sk16_bn8";
                        try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 512, 512);
                    }
                } else {
                    const k = if (fast_q4 and p.n % 1024 == 0) "mk_q4_g64_fp32_mma_intg_sk8_bn8_u4_fast" else "mk_q4_g64_fp32_mma_intg_sk8_bn8";
                    try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                }
            } else if (self.knobs.q4_verify_mma and rows >= 9 and rows <= 16 and verifyQ4MmaWeight(w, p.n) and
                p.n == 8192 and !l.input_bf16 and (p.flags & gpu.flag_round_out) == 0 and
                p.sdtype == 2 and p.bdtype == 2 and p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0 and
                x.off % 4 == 0 and x.stride % 4 == 0)
            {
                if (rows16PadOk(self, l.x, row0, l.input_bf16)) {
                    try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_mma_intg_sk8_bn8_m16_u4_fast_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 256, 256);
                } else if (p.m % 2 == 0) {
                    try gpu.dispatch(self.ctx, "mk_q4_g64_fp32_stream_sk8_bn2_r16_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, (@as(usize, p.m) / 2) * 256, 256);
                } else {
                    self.ctx.nano_dispatch_flags = null;
                    self.force_barrier = true;
                    try self.encode(ops[i], row0, rows);
                    try self.encode(ops[i + 1], row0, rows);
                }
            } else {
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                try self.encode(ops[i], row0, rows);
                try self.encode(ops[i + 1], row0, rows);
            }
            self.x2Written(h.out);
            self.prepWritten(h.out);
        },
        .hyper_up_mix => |i| {
            const l = ops[i].linear;
            const hm = ops[i + 1].hyper_mix;
            const w = self.bound[l.w];
            Engine.quantParams(&p, w);
            const x = self.words(l.x);
            const nv = self.words(hm.normed);
            const ov = self.words(hm.out);
            p.x = x.off;
            p.xs = x.stride;
            p.z = nv.off;
            p.zs = nv.stride;
            p.y = ov.off;
            p.ys = ov.stride;
            p.n = l.x.width;
            p.m = hm.out.width;
            p.heads = hm.streams;
            const qb = Engine.quantBuffers(w);
            if (rows == 1 and !l.input_bf16 and verifyQ4MmaWeight(w, p.n) and p.sdtype == 2 and p.bdtype == 2 and
                hm.streams == 4 and p.n == 256 and p.m % 2 == 0 and x.off % 4 == 0 and (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0)
            {
                const threads = (@as(usize, p.m) / 2) * 32;
                const al16 = (p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0);
                const kn: [:0]const u8 = if (al16) "mk_m1_hyper_up_mix_8l_r2_al16" else "mk_m1_hyper_up_mix_8l_r2";
                try gpu.dispatch(self.ctx, kn, &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, @min(threads, 128));
            } else if (rows == 1 and !l.input_bf16 and verifyQ4MmaWeight(w, p.n) and p.sdtype == 2 and p.bdtype == 2 and
                hm.streams == 4 and p.n == 256 and x.off % 4 == 0 and (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0)
            {
                const threads = ((@as(usize, p.m) + 3) / 4) * 32;
                try gpu.dispatch(self.ctx, "mk_m1_hyper_up_mix_r4", &.{ qb[0], qb[1], qb[2], self.arena }, &p, threads, @min(threads, 128));
            } else if (self.knobs.q4_verify_mma and rows >= 2 and rows <= 8 and verifyQ4MmaWeight(w, p.n) and
                hm.streams == 4 and p.n == 256 and x.off % 4 == 0 and x.stride % 4 == 0)
            {
                if (l.input_bf16) p.flags |= gpu.flag_round_bf16;
                p.flags |= rows8PadFlag(self, l.x, row0, l.input_bf16);
                const fast_q4 = (p.flags & gpu.flag_rows8_pad) != 0 and (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and p.sdtype == 2 and p.bdtype == 2;
                const stream_q4 = (p.flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0 and p.sdtype == 2 and p.bdtype == 2;
                if (stream_q4) {
                    const al16 = p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0;
                    if (al16 and (if (std.c.getenv("NANO_HYPER_UP_DSPARK")) |v| v[0] != '0' else true)) {
                        try gpu.dispatch(self.ctx, "mk_m1_hyper_up_mix_dspark_s4", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 128, 128);
                    } else {
                        const k: [:0]const u8 = if (al16) "mk_q4_g64_hyper_up_mix_regmma_4s_nt1_al16" else "mk_q4_g64_hyper_up_mix_regmma_4s_nt1";
                        try gpu.dispatch(self.ctx, k, &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 128, 128);
                    }
                } else if (fast_q4) {
                    try gpu.dispatch(self.ctx, "mk_q4_g64_hyper_up_mix_fp32_4s_u4_fast", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 128, 128);
                } else {
                    try gpu.dispatch(self.ctx, "mk_q4_g64_hyper_up_mix_fp32_4s", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 128, 128);
                }
            } else if (self.knobs.q4_verify_mma and rows >= 2 and rows <= 8 and verifyQ4MmaWeight(w, p.n) and
                hm.streams == 4 and p.n % 256 == 0 and x.off % 4 == 0 and x.stride % 4 == 0)
            {
                if (l.input_bf16) p.flags |= gpu.flag_round_bf16;
                try gpu.dispatch(self.ctx, "mk_q4_g64_hyper_up_mix_mma", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 15) / 16) * 128, 128);
            } else if (self.knobs.q4_verify_mma and rows >= 9 and rows <= 16 and verifyQ4MmaWeight(w, p.n) and
                hm.streams == 4 and p.n == 256 and !l.input_bf16 and (p.flags & gpu.flag_round_out) == 0 and
                p.sdtype == 2 and p.bdtype == 2 and p.w % 16 == 0 and p.s % 2 == 0 and p.b % 2 == 0 and
                x.off % 4 == 0 and x.stride % 4 == 0)
            {
                try gpu.dispatch(self.ctx, "mk_q4_g64_hyper_up_mix_regmma_4s_nt1_m16_al16", &.{ qb[0], qb[1], qb[2], self.arena }, &p, ((@as(usize, p.m) + 7) / 8) * 128, 128);
            } else {
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                try self.encode(ops[i], row0, rows);
                try self.encode(ops[i + 1], row0, rows);
            }
            self.x2Written(hm.out);
            self.prepWritten(hm.out);
        },
        .hyper_combine_norm => |i| {
            const hc = ops[i].hyper_combine;
            const n = ops[i + 1].rmsnorm;
            const b = self.words(hc.branch);
            const inj = self.words(hc.inject);
            const s = self.words(hc.streams);
            const o = self.words(n.out);
            p.x = b.off;
            p.xs = b.stride;
            p.y = inj.off;
            p.ys = inj.stride;
            p.z = s.off;
            p.zs = s.stride;
            p.every = o.off;
            p.pad_k = o.stride;
            p.n = n.group;
            p.heads = hc.inject.width;
            p.eps = n.eps;
            if (n.round_normalized == .bf16) p.flags |= gpu.flag_round_bf16;
            var wbuf = self.arena;
            var w_ok = true;
            if (n.weight) |id| {
                const w = self.bound[id];
                p.w = w.tensor.offset;
                p.dtype = @backingInt(w.tensor.dtype);
                p.flags |= gpu.flag_has_weight;
                wbuf = w.buffer;
                w_ok = w.tensor.dtype.isFloat();
            }
            const tg = gpu.normThreads(n.group);
            const align_ok = w_ok and p.n % 4 == 0 and p.n <= 16 * tg and
                b.off % 4 == 0 and b.stride % 4 == 0 and
                s.off % 4 == 0 and s.stride % 4 == 0 and
                o.off % 4 == 0 and o.stride % 4 == 0;
            if (align_ok) {
                if (self.hc_norm_512 and p.n == 2048) {
                    try gpu.dispatch(self.ctx, "mk_hyper_combine_rmsnorm_vec_512", &.{ wbuf, self.arena }, &p, @as(usize, rows) * p.heads * 512, 512);
                } else {
                    try gpu.dispatch(self.ctx, "mk_hyper_combine_rmsnorm_vec", &.{ wbuf, self.arena }, &p, @as(usize, rows) * p.heads * tg, tg);
                }
            } else {
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                try self.encode(ops[i], row0, rows);
                try self.encode(ops[i + 1], row0, rows);
            }
            self.x2Written(hc.streams);
            self.prepWritten(hc.streams);
            self.x2Written(n.out);
            self.prepWritten(n.out);
        },
        .shared_combine_norm => |i| {
            const m0 = ops[i].binary;
            const a1 = ops[i + 1].binary;
            const other = if (a1.b.state == m0.out.state and a1.b.col == m0.out.col and a1.b.width == m0.out.width) a1.a else a1.b;
            const hc = ops[i + 2].hyper_combine;
            const n = ops[i + 3].rmsnorm;
            const ov = self.words(other);
            const shv = self.words(m0.a);
            const shgv = self.words(m0.b);
            const inj = self.words(hc.inject);
            const s = self.words(hc.streams);
            const o = self.words(n.out);
            var x: gpu.ParamsX = .{ .p = p, .count = 2 };
            x.p.x = ov.off;
            x.p.xs = ov.stride;
            x.p.y = inj.off;
            x.p.ys = inj.stride;
            x.p.z = s.off;
            x.p.zs = s.stride;
            x.p.every = o.off;
            x.p.pad_k = o.stride;
            x.p.n = n.group;
            x.p.heads = hc.inject.width;
            x.p.eps = n.eps;
            if (n.round_normalized == .bf16) x.p.flags |= gpu.flag_round_bf16;
            x.mat[0].y = shv.off;
            x.mat[0].ys = shv.stride;
            x.mat[1].y = shgv.off;
            x.mat[1].ys = shgv.stride;
            var wbuf = self.arena;
            var w_ok = true;
            if (n.weight) |id| {
                const w = self.bound[id];
                x.p.w = w.tensor.offset;
                x.p.dtype = @backingInt(w.tensor.dtype);
                x.p.flags |= gpu.flag_has_weight;
                wbuf = w.buffer;
                w_ok = w.tensor.dtype.isFloat();
            }
            const tg = gpu.normThreads(n.group);
            const align_ok = w_ok and x.p.n % 4 == 0 and x.p.n <= 16 * tg and
                ov.off % 4 == 0 and ov.stride % 4 == 0 and
                shv.off % 4 == 0 and shv.stride % 4 == 0 and
                s.off % 4 == 0 and s.stride % 4 == 0 and
                o.off % 4 == 0 and o.stride % 4 == 0;
            if (align_ok) {
                const use_512 = self.hc_norm_512 and x.p.n == 2048;
                const htg: usize = if (use_512) 512 else tg;
                if (self.m1_sh_already_combined) {
                    self.m1_sh_already_combined = false;
                    const kn: [:0]const u8 = if (use_512) "mk_hyper_combine_rmsnorm_vec_512" else "mk_hyper_combine_rmsnorm_vec";
                    try gpu.dispatch(self.ctx, kn, &.{ wbuf, self.arena }, &x.p, @as(usize, rows) * x.p.heads * htg, htg);
                } else if (self.moe_down_deferred) |d| {
                    if (d.out_state == other.state and d.out_off == ov.off and d.out_stride == ov.stride and
                        d.row0 == row0 and d.rows == rows and d.width == n.group and self.moe_down_tmp != null)
                    {
                        self.moe_down_deferred = null;
                        x.p.taps = d.top_k;
                        const kn: [:0]const u8 = if (use_512) "mk_qwen4_moe_reduce_shared_combine_norm_512" else "mk_qwen4_moe_reduce_shared_combine_norm";
                        try gpu.dispatch(self.ctx, kn, &.{ wbuf, self.arena, self.moe_down_tmp.? }, &x, @as(usize, rows) * x.p.heads * htg, htg);
                    } else {
                        try self.flushDeferredMoeReduce();
                        self.ctx.nano_dispatch_flags = null;
                        self.force_barrier = true;
                        const kn: [:0]const u8 = if (use_512) "mk_qwen4_shared_combine_rmsnorm_vec_512" else "mk_qwen4_shared_combine_rmsnorm_vec";
                        try gpu.dispatch(self.ctx, kn, &.{ wbuf, self.arena }, &x, @as(usize, rows) * x.p.heads * htg, htg);
                    }
                } else {
                    const kn: [:0]const u8 = if (use_512) "mk_qwen4_shared_combine_rmsnorm_vec_512" else "mk_qwen4_shared_combine_rmsnorm_vec";
                    try gpu.dispatch(self.ctx, kn, &.{ wbuf, self.arena }, &x, @as(usize, rows) * x.p.heads * htg, htg);
                }
            } else {
                try self.flushDeferredMoeReduce();
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                try self.encode(ops[i], row0, rows);
                try self.encode(ops[i + 1], row0, rows);
                try self.encode(ops[i + 2], row0, rows);
                try self.encode(ops[i + 3], row0, rows);
            }
            self.x2Written(hc.streams);
            self.prepWritten(hc.streams);
            self.x2Written(n.out);
            self.prepWritten(n.out);
        },
        .gate => |i| {
            const a = ops[i].attention;
            const b = ops[i + 1].binary;
            if (try encodeDecodeAttention(self, a, b, row0, rows)) return;
            if (try encodeMlxAttention(self, a, b, row0, rows)) return;
            if (try encodeX2Attention(self, a, b, row0, rows)) return; // climb 2, exact prefill
            const q = self.words(a.q);
            const o = self.words(b.out);
            const g = self.words(b.b);
            p.x = q.off;
            p.xs = q.stride;
            p.y = o.off;
            p.ys = o.stride;
            p.z = g.off;
            p.zs = g.stride;
            p.act_b = @backingInt(b.b_act);
            p.heads = a.heads;
            p.kv_heads = a.kv_heads;
            p.dim = a.dim;
            p.window = a.window;
            p.scale = a.scale;
            p.capacity = self.stateCapacity(a.keys);
            try gpu.dispatch(self.ctx, "mk_attention_gated", &.{ self.arena, self.caches[a.keys].?, self.caches[a.values].? }, &p, @as(usize, rows) * a.heads * 256, 256);
        },
        .attn_prep => |i| try encodeAttnPrep(self, i, row0, rows),
        .attn_prep_nonorm => |i| try encodeAttnPrepNoNorm(self, i, row0, rows),
        .add_norm => |m| {
            const b = ops[m.first].binary;
            const norm_idx = m.first + 1 + @as(u32, @intFromBool(m.round_add));
            const n = ops[norm_idx].rmsnorm;
            const a = self.words(b.a);
            const other = self.words(b.b);
            const res = self.words(b.out);
            const out = self.words(n.out);
            if (rows == 1 and n.group == 2048 and !m.round_add and !m.round_out and n.round_normalized == .none and n.weight != null) {
                const w = self.bound[n.weight.?];
                p.x = a.off + row0 * a.stride;
                p.y = other.off + row0 * other.stride;
                p.z = res.off + row0 * res.stride;
                p.every = out.off + row0 * out.stride;
                p.w = w.tensor.offset;
                p.dtype = @backingInt(w.tensor.dtype);
                p.eps = n.eps;
                try gpu.dispatch(self.ctx, "mk_add_norm_2048", &.{ w.buffer, self.arena }, &p, 512, 512);
                return;
            }
            const tg = gpu.normThreads(n.group);
            const aligned = n.group % 4 == 0 and n.group <= 4 * tg and a.off % 4 == 0 and a.stride % 4 == 0 and
                other.off % 4 == 0 and other.stride % 4 == 0 and res.off % 4 == 0 and res.stride % 4 == 0 and
                out.off % 4 == 0 and out.stride % 4 == 0 and
                (if (n.weight) |id| ((self.bound[id].tensor.dtype == .bf16 and self.bound[id].tensor.offset % 2 == 0) or
                    (self.bound[id].tensor.dtype == .f16 and self.bound[id].tensor.offset % 2 == 0) or
                    (self.bound[id].tensor.dtype == .f32 and self.bound[id].tensor.offset % 4 == 0)) else true);
            if (aligned) {
                var wbuf = self.arena;
                if (n.weight) |id| {
                    const w = self.bound[id];
                    p.w = w.tensor.offset;
                    p.dtype = @backingInt(w.tensor.dtype);
                    p.flags |= gpu.flag_has_weight;
                    wbuf = w.buffer;
                }
                if (m.round_add) p.flags |= 64;
                if (n.round_normalized == .bf16) p.flags |= gpu.flag_round_bf16;
                if (m.round_out) p.flags |= gpu.flag_round_out;
                p.x = a.off;
                p.xs = a.stride;
                p.y = other.off;
                p.ys = other.stride;
                p.z = res.off;
                p.zs = res.stride;
                p.every = out.off;
                p.pad_k = out.stride;
                p.n = n.group;
                p.eps = n.eps;
                try gpu.dispatch(self.ctx, "mk_add_norm_vec", &.{ wbuf, self.arena }, &p, @as(usize, rows) * tg, tg);
            } else {
                self.ctx.nano_dispatch_flags = null;
                for (0..m.ops_len) |k| try self.encode(ops[m.first + k], row0, rows);
            }
        },
        .controller_merge => |i| {
            var mp = p;
            if (try encodeControllerMerge(self, ops, i, rows, &mp)) return;
            self.ctx.nano_dispatch_flags = null;
            self.force_barrier = true;
            for (0..3) |k| try self.encode(ops[i + k], row0, rows);
        },
        .controller_merge_norm => |cmn| {
            const ops_base = cmn.first;
            if (rows <= 8) {
                var mp = p;
                const fused_merge = if (self.knobs.fuse_controller_merge) try encodeControllerMerge(self, ops, ops_base, rows, &mp) else false;
                self.ctx.nano_dispatch_flags = null;
                if (!fused_merge) {
                    self.force_barrier = true;
                    for (0..3) |k| try self.encode(ops[ops_base + k], row0, rows);
                }
                try self.encodeRound(ops[ops_base + 3], row0, rows, cmn.round_out);
                return;
            }
            self.ctx.nano_dispatch_flags = null;
            self.force_barrier = true;
            try self.encode(ops[ops_base], row0, rows);
            try self.encode(ops[ops_base + 1], row0, rows);
            const m = ops[ops_base + 2].inkling_message_merge;
            const n = ops[ops_base + 3].rmsnorm;
            const hid = self.words(m.hidden);
            const msg = self.words(m.message);
            const gates = self.words(m.gates);
            const out = self.words(n.out);
            const tg = gpu.normThreads(n.group);
            const aligned = n.group % 4 == 0 and n.group <= 4 * tg and hid.off % 4 == 0 and hid.stride % 4 == 0 and
                msg.off % 4 == 0 and msg.stride % 4 == 0 and gates.off % 4 == 0 and gates.stride % 4 == 0 and
                out.off % 4 == 0 and out.stride % 4 == 0 and
                (if (n.weight) |id| ((self.bound[id].tensor.dtype == .bf16 and self.bound[id].tensor.offset % 8 == 0) or
                    (self.bound[id].tensor.dtype == .f32 and self.bound[id].tensor.offset % 16 == 0)) else true);
            if (aligned) {
                var np: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = self.position, .x = hid.off, .xs = hid.stride, .y = msg.off, .ys = msg.stride, .z = gates.off, .zs = gates.stride, .every = out.off, .pad_k = out.stride, .n = n.group, .eps = n.eps };
                var wbuf = self.arena;
                if (n.weight) |id| {
                    const w = self.bound[id];
                    np.w = w.tensor.offset;
                    np.dtype = @backingInt(w.tensor.dtype);
                    np.flags |= gpu.flag_has_weight;
                    wbuf = w.buffer;
                }
                if (m.round == .bf16) np.flags |= 64;
                if (n.round_normalized == .bf16) np.flags |= gpu.flag_round_bf16;
                if (cmn.round_out) np.flags |= gpu.flag_round_out;
                try gpu.dispatch(self.ctx, "mk_inkling_merge_norm_vec", &.{ wbuf, self.arena }, &np, @as(usize, rows) * tg, tg);
            } else {
                try self.encode(ops[ops_base + 2], row0, rows);
                try self.encodeRound(ops[ops_base + 3], row0, rows, cmn.round_out);
            }
        },
        .bf16_projections => |m| {
            var cursor = m.first;
            var aligned = rows >= 1 and rows <= 8 and self.knobs.bf16_linear_tile;
            var simds: usize = 0;
            var x: gpu.ParamsX = .{ .p = p, .count = m.count, .kind = m.round_mask };
            const l0 = ops[m.first].linear;
            const w0 = self.bound[l0.w];
            const xin = self.words(l0.x);
            x.p.x = xin.off;
            x.p.xs = xin.stride;
            x.p.n = l0.x.width;
            if (metal.is_cuda and l0.input_bf16) x.p.flags |= gpu.flag_round_bf16;
            if (xin.off % 4 != 0 or xin.stride % 4 != 0 or x.p.n % 128 != 0) aligned = false;
            var wide8 = aligned and self.knobs.bf16_decode_wide and x.p.n % 256 == 0;
            var mma_ok = rows >= 1 and rows <= 8 and self.knobs.bf16_verify_mma and self.knobs.bf16_linear_tile and
                x.p.n % 64 == 0 and xin.off % 4 == 0 and xin.stride % 4 == 0;
            var mma_tiles: usize = 0;
            for (0..m.count) |k| {
                const l = ops[cursor].linear;
                const w = self.bound[l.w];
                const out = self.words(l.out);
                const w_off_ok8 = (metal.is_cuda and w.tensor.offset % 2 == 0) or (w.tensor.offset % 8 == 0);
                const w_off_ok16 = (metal.is_cuda and w.tensor.offset % 2 == 0) or (w.tensor.offset % 16 == 0);
                if (w.tensor.dtype != .bf16 or w.quant != null or !w_off_ok8 or l.out.width % 4 != 0) aligned = false;
                if (!w_off_ok16) wide8 = false;
                if (!l.input_bf16 or w.tensor.dtype != .bf16 or w.quant != null or !w_off_ok16 or l.out.width % 8 != 0) mma_ok = false;
                mma_tiles += (l.out.width + 15) / 16;
                x.mat[k] = .{ .w = w.tensor.offset, .m = l.out.width, .y = out.off, .ys = out.stride };
                simds += l.out.width / 4;
                const rounded = ((m.round_mask >> @intCast(k)) & 1) != 0;
                cursor += if (rounded) @as(u32, 2) else 1;
            }
            const cuda_multi_ok = if (metal.is_cuda and rows > 8 and self.knobs.bf16_linear_tile and l0.input_bf16 and x.p.n % 2 == 0) blk_cm: {
                var cm_ok = true;
                var cm_cur = m.first;
                for (0..m.count) |ck| {
                    const cl = ops[cm_cur].linear;
                    const cw = self.bound[cl.w];
                    if (cw.tensor.dtype != .bf16 or cw.quant != null or cw.buffer.handle != w0.buffer.handle) {
                        cm_ok = false;
                        break;
                    }
                    const cr = ((m.round_mask >> @intCast(ck)) & 1) != 0;
                    cm_cur += if (cr) @as(u32, 2) else 1;
                }
                break :blk_cm cm_ok;
            } else false;
            if (mma_ok) {
                try gpu.dispatch(self.ctx, "mk_multi_bf16_mma_m8n16_direct", &.{ w0.buffer, self.arena }, &x, mma_tiles * 64, 64);
            } else if (cuda_multi_ok) {
                try gpu.dispatch(self.ctx, "mk_multi_bf16_2xR_vec", &.{ w0.buffer, self.arena }, &x, 256, 256);
            } else if (!metal.is_cuda and !l0.input_bf16 and rows == 1 and aligned and self.knobs.bf16_decode_wide and x.p.n % 256 == 0 and !wide8) {
                try gpu.dispatch(self.ctx, "mk_multi_bf16_4x1_vec8_al8", &.{ w0.buffer, self.arena }, &x, simds * 32, @min(simds * 32, self.knobs.linear_group));
            } else if (aligned and (self.knobs.bf16_decode_vec or wide8) and (metal.is_cuda or l0.input_bf16 or rows == 1)) {
                const kname: [:0]const u8 = if (rows == 1)
                    (if (wide8) "mk_multi_bf16_4x1_vec8" else "mk_multi_bf16_4x1_vec")
                else if (wide8)
                    "mk_multi_bf16_2xR_vec8"
                else
                    "mk_multi_bf16_2xR_vec";
                const threads: usize = if (rows == 1) simds * 32 else simds * 2 * 32;
                try gpu.dispatch(self.ctx, kname, &.{ w0.buffer, self.arena }, &x, threads, self.knobs.linear_group);
            } else {
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                cursor = m.first;
                for (0..m.count) |k| {
                    const rounded = ((m.round_mask >> @intCast(k)) & 1) != 0;
                    try self.encodeRound(ops[cursor], row0, rows, rounded);
                    cursor += if (rounded) @as(u32, 2) else 1;
                }
            }
        },
        .head_softcap => |i| {
            const l = ops[i].linear;
            const cap = ops[i + 2].row_transform;
            const w = self.bound[l.w];
            const xin = self.words(l.x);
            const out = self.words(cap.out);
            if (rows >= 1 and rows <= 8 and self.knobs.bf16_verify_mma and self.knobs.bf16_linear_tile and
                cap.out.width >= 16384 and l.input_bf16 and w.tensor.dtype == .bf16 and w.quant == null and
                l.x.width % 64 == 0 and xin.off % 4 == 0 and xin.stride % 4 == 0 and w.tensor.offset % 16 == 0 and
                w.tensor.shape[0] >= ((@as(u64, cap.out.width) + 15) / 16) * 16)
            {
                p.w = w.tensor.offset;
                p.x = xin.off;
                p.xs = xin.stride;
                p.y = out.off;
                p.ys = out.stride;
                p.n = l.x.width;
                p.m = cap.out.width;
                p.scale = cap.transform.softcap;
                if (w.tensor.shape[0] >= ((@as(u64, p.m) + 31) / 32) * 32) {
                    try gpu.dispatch(self.ctx, "mk_bf16_mma_m8n32_softcap_direct", &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 31) / 32) * 128, 128);
                } else {
                    try gpu.dispatch(self.ctx, "mk_bf16_mma_m8n16_softcap_direct", &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 15) / 16) * 64, 64);
                }
            } else {
                const vector = l.x.width % 128 == 0 and xin.off % 4 == 0 and xin.stride % 4 == 0 and w.tensor.offset % 8 == 0;
                if (rows >= 1 and rows <= 8 and self.knobs.bf16_linear_tile and w.tensor.dtype == .bf16 and w.quant == null and vector and (self.knobs.bf16_decode_vec or self.knobs.bf16_decode_wide)) {
                    p.w = w.tensor.offset;
                    p.x = xin.off;
                    p.xs = xin.stride;
                    p.y = out.off;
                    p.ys = out.stride;
                    p.n = l.x.width;
                    p.m = cap.out.width;
                    p.scale = cap.transform.softcap;
                    const wide8 = self.knobs.bf16_decode_wide and p.n % 256 == 0 and w.tensor.offset % 16 == 0;
                    const kname: [:0]const u8 = if (rows == 1)
                        (if (wide8) "mk_bf16_linear_4x1_softcap_vec8" else "mk_bf16_linear_4x1_softcap")
                    else if (wide8)
                        "mk_bf16_linear_2xR_softcap_vec8"
                    else
                        "mk_bf16_linear_2xR_softcap";
                    const threads: usize = if (rows == 1) ((@as(usize, p.m) + 3) / 4) * 32 else ((@as(usize, p.m) + 1) / 2) * 32;
                    try gpu.dispatch(self.ctx, kname, &.{ w.buffer, self.arena }, &p, threads, self.knobs.linear_group);
                } else {
                    self.ctx.nano_dispatch_flags = null;
                    for (0..3) |k| try self.encode(ops[i + k], row0, rows);
                }
            }
        },
        .head_softcap_loopcd => |i| {
            const l0 = ops[i].linear;
            const cap0 = ops[i + 2].row_transform;
            const l1 = ops[i + 3].linear;
            const cap1 = ops[i + 5].row_transform;
            const cd = ops[i + 6].loopcd_contrast;
            const w = self.bound[l0.w];
            const xs = self.words(l0.x);
            const xw = self.words(l1.x);
            const out = self.words(cap0.out);
            const weak_out = self.words(cap1.out);
            if (rows >= 1 and rows <= 8 and self.knobs.bf16_verify_mma and self.knobs.bf16_linear_tile and
                cap0.out.width >= 16384 and l0.input_bf16 and l1.input_bf16 and
                w.tensor.dtype == .bf16 and w.quant == null and
                l0.x.width % 64 == 0 and xs.off % 4 == 0 and xs.stride % 4 == 0 and
                xw.off % 4 == 0 and xw.stride % 4 == 0 and w.tensor.offset % 16 == 0 and
                w.tensor.shape[0] >= ((@as(u64, cap0.out.width) + 15) / 16) * 16)
            {
                p.w = w.tensor.offset;
                p.x = xs.off;
                p.xs = xs.stride;
                p.z = xw.off;
                p.zs = xw.stride;
                p.y = out.off;
                p.ys = out.stride;
                p.every = weak_out.off;
                p.pad_k = weak_out.stride;
                p.n = l0.x.width;
                p.m = cap0.out.width;
                p.scale = cap0.transform.softcap;
                p.eps = cd.omega;
                if (w.tensor.shape[0] >= ((@as(u64, p.m) + 31) / 32) * 32) {
                    const kname: [:0]const u8 = if (!cd.adaptive) "mk_bf16_mma_m8n32_softcap_loopcd_direct" else "mk_bf16_mma_m8n32_softcap_dual_direct";
                    try gpu.dispatch(self.ctx, kname, &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 31) / 32) * 128, 128);
                } else {
                    const kname: [:0]const u8 = if (!cd.adaptive) "mk_bf16_mma_m8n16_softcap_loopcd_direct" else "mk_bf16_mma_m8n16_softcap_dual_direct";
                    try gpu.dispatch(self.ctx, kname, &.{ w.buffer, self.arena }, &p, ((@as(usize, p.m) + 15) / 16) * 64, 64);
                }
                if (cd.adaptive) {
                    self.ctx.nano_dispatch_flags = null;
                    try self.encodeLoopCdContrast(cd, row0, rows);
                }
            } else {
                const vector = l0.x.width % 128 == 0 and xs.off % 4 == 0 and xs.stride % 4 == 0 and
                    xw.off % 4 == 0 and xw.stride % 4 == 0 and w.tensor.offset % 8 == 0;
                if (rows >= 1 and rows <= 8 and self.knobs.bf16_linear_tile and w.tensor.dtype == .bf16 and w.quant == null and vector and (self.knobs.bf16_decode_vec or self.knobs.bf16_decode_wide)) {
                    p.w = w.tensor.offset;
                    p.x = xs.off;
                    p.xs = xs.stride;
                    p.z = xw.off;
                    p.zs = xw.stride;
                    p.y = out.off;
                    p.ys = out.stride;
                    p.every = weak_out.off;
                    p.pad_k = weak_out.stride;
                    p.n = l0.x.width;
                    p.m = cap0.out.width;
                    p.scale = cap0.transform.softcap;
                    p.eps = cd.omega;
                    const wide8 = self.knobs.bf16_decode_wide and p.n % 256 == 0 and w.tensor.offset % 16 == 0;
                    const kname: [:0]const u8 = if (rows == 1) (if (!cd.adaptive)
                        (if (wide8) "mk_bf16_linear_4x2_softcap_loopcd_vec8" else "mk_bf16_linear_4x2_softcap_loopcd")
                    else
                        (if (wide8) "mk_bf16_linear_4x2_softcap_dual_vec8" else "mk_bf16_linear_4x2_softcap_dual")) else (if (!cd.adaptive)
                        (if (wide8) "mk_bf16_linear_1xR_softcap_loopcd_vec8" else "mk_bf16_linear_1xR_softcap_loopcd")
                    else
                        (if (wide8) "mk_bf16_linear_1xR_softcap_dual_vec8" else "mk_bf16_linear_1xR_softcap_dual"));
                    const threads: usize = if (rows == 1) ((@as(usize, p.m) + 3) / 4) * 32 else @as(usize, p.m) * 32;
                    try gpu.dispatch(self.ctx, kname, &.{ w.buffer, self.arena }, &p, threads, self.knobs.linear_group);
                    if (cd.adaptive) {
                        self.ctx.nano_dispatch_flags = null;
                        try self.encodeLoopCdContrast(cd, row0, rows);
                    }
                } else {
                    self.ctx.nano_dispatch_flags = null;
                    for (0..7) |k| try self.encode(ops[i + k], row0, rows);
                }
            }
        },
        .controller_depth_norms => |i| {
            const d = ops[i].depth_attention;
            const n1 = ops[i + 1].rmsnorm;
            const bank = self.words(d.bank);
            const partial = self.words(d.partial);
            const msg = self.words(d.out);
            const inp = self.words(n1.x);
            const cat0 = self.words(n1.out);
            const query = self.bound[d.query];
            const width = d.partial.width;
            const heads = d.bank.width / width + 1;
            const q_off = query.tensor.offset + @as(usize, d.query_index) * width * query.tensor.dtype.byteSize();
            if (heads <= 8 and query.tensor.dtype == .f32 and q_off % 16 == 0 and
                bank.off % 4 == 0 and bank.stride % 4 == 0 and partial.off % 4 == 0 and partial.stride % 4 == 0 and
                msg.off % 4 == 0 and msg.stride % 4 == 0 and inp.off % 4 == 0 and inp.stride % 4 == 0 and
                cat0.off % 4 == 0 and cat0.stride % 4 == 0 and width % 4 == 0 and
                (width == inkling_plan.hidden or width <= 1024))
            {
                p.w = q_off;
                p.dtype = @backingInt(query.tensor.dtype);
                p.x = bank.off;
                p.xs = bank.stride;
                p.y = partial.off;
                p.ys = partial.stride;
                p.z = msg.off;
                p.zs = msg.stride;
                p.every = inp.off;
                p.pad_k = inp.stride;
                p.rot = cat0.off;
                p.kind = cat0.stride;
                p.n = width;
                p.m = heads - 1;
                p.heads = heads;
                p.eps = n1.eps;
                p.scale = d.scale;
                p.flags = gpu.flag_round_out;
                const tg: usize = if (width == inkling_plan.hidden) inkling_plan.depth_reg_threads else inkling_plan.depth_vec_threads;
                const kname: [:0]const u8 = if (width == inkling_plan.hidden) "mk_controller_depth_norms_2304" else "mk_controller_depth_norms_vec";
                try gpu.dispatch(self.ctx, kname, &.{ self.arena, query.buffer }, &p, @as(usize, rows) * tg, tg);
            } else {
                self.ctx.nano_dispatch_flags = null;
                for (0..5) |k| try self.encode(ops[i + k], row0, rows);
            }
        },
        .depth_norm => |m| {
            const d = ops[m.first].depth_attention;
            const n = ops[m.first + 1].rmsnorm;
            const bank = self.words(d.bank);
            const partial = self.words(d.partial);
            const out = self.words(n.out);
            const query = self.bound[d.query];
            const width = d.partial.width;
            const heads = d.bank.width / width + 1;
            const q_off = query.tensor.offset + @as(usize, d.query_index) * width * query.tensor.dtype.byteSize();
            const w_ok = if (n.weight) |id| ((self.bound[id].tensor.dtype == .bf16 and self.bound[id].tensor.offset % 8 == 0) or
                (self.bound[id].tensor.dtype == .f32 and self.bound[id].tensor.offset % 16 == 0)) else true;
            if (heads <= 8 and query.tensor.dtype == .f32 and q_off % 16 == 0 and w_ok and
                bank.off % 4 == 0 and bank.stride % 4 == 0 and partial.off % 4 == 0 and partial.stride % 4 == 0 and
                out.off % 4 == 0 and out.stride % 4 == 0 and width % 4 == 0 and
                (width == inkling_plan.hidden or width <= 1024))
            {
                var wbuf = self.arena;
                if (n.weight) |id| {
                    const w = self.bound[id];
                    p.s = w.tensor.offset;
                    p.sdtype = @backingInt(w.tensor.dtype);
                    p.flags |= gpu.flag_has_weight;
                    wbuf = w.buffer;
                }
                if (n.round_normalized == .bf16) p.flags |= gpu.flag_round_bf16;
                if (m.round_out) p.flags |= gpu.flag_round_out;
                p.w = q_off;
                p.dtype = @backingInt(query.tensor.dtype);
                p.x = bank.off;
                p.xs = bank.stride;
                p.y = partial.off;
                p.ys = partial.stride;
                p.z = out.off;
                p.zs = out.stride;
                p.n = width;
                p.m = heads - 1;
                p.heads = heads;
                p.eps = n.eps;
                p.scale = d.scale;
                const tg: usize = if (width == inkling_plan.hidden) inkling_plan.depth_reg_threads else inkling_plan.depth_vec_threads;
                const kname: [:0]const u8 = if (width == inkling_plan.hidden) "mk_depth_norm_2304" else "mk_depth_norm_vec";
                try gpu.dispatch(self.ctx, kname, &.{ self.arena, query.buffer, wbuf }, &p, @as(usize, rows) * tg, tg);
            } else {
                self.ctx.nano_dispatch_flags = null;
                for (0..m.ops_len) |k| try self.encode(ops[m.first + k], row0, rows);
            }
        },
        .inkling_conv => |i| {
            const c = ops[i + 1].inkling_short_conv;
            const capacity = self.stateCapacity(c.src);
            if (rows >= 1 and rows <= 8 and self.knobs.conv_ring and c.taps >= 1 and c.taps <= 8 and capacity >= c.taps + (if (rows > 1) rows else 0)) {
                const w = self.bound[c.weight];
                const residual = self.words(c.residual);
                const o = self.words(c.out);
                p.w = w.tensor.offset;
                p.dtype = @backingInt(w.tensor.dtype);
                p.x = residual.off;
                p.xs = residual.stride;
                p.z = o.off;
                p.zs = o.stride;
                p.n = c.out.width;
                p.taps = c.taps;
                p.capacity = capacity;
                p.scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.taps + 1)));
                p.flags = if (c.round == .bf16) gpu.flag_round_bf16 else 0;
                const kname: [:0]const u8 = if (rows == 1) "mk_store_inkling_short_conv_ring" else "mk_store_inkling_short_conv_ring_batch";
                try gpu.dispatch(self.ctx, kname, &.{ self.caches[c.src].?, w.buffer, self.arena }, &p, @as(usize, rows) * p.n, 256);
            } else {
                self.ctx.nano_dispatch_flags = null;
                self.force_barrier = true;
                try self.encode(ops[i], row0, rows);
                try self.encode(ops[i + 1], row0, rows);
            }
        },
        .relative_gate => |i| {
            const a = ops[i].relative_attention;
            const b = ops[i + 2].binary;
            const visible = if (a.window == 0) self.position + row0 + rows else @min(self.position + row0 + rows, a.window);
            if (self.tap == null and rows >= 1 and rows <= 8 and self.knobs.relative_long_fast and self.bias16 == null) {
                const q = self.words(a.q);
                const bias = self.words(a.bias);
                const sink = self.words(a.sink);
                p.x = q.off;
                p.xs = q.stride;
                p.z = bias.off;
                p.zs = bias.stride;
                p.s = sink.off;
                p.every = sink.stride;
                p.heads = a.heads;
                p.kv_heads = a.kv_heads;
                p.dim = a.dim;
                p.m = a.relative_extent;
                p.window = a.window;
                p.scale = a.scale;
                p.capacity = self.stateCapacity(a.keys);
                if (self.lsaActive(a, row0, rows)) {
                    if (try self.encodeRelativeLsa(a, b.out, b.b, &p, row0, rows, visible)) return;
                    // Never fall through to dense encodeRelativeStriped when LSA is active.
                } else {
                    if (try encodeRelativeStriped(self, a, b.out, b.b, &p, visible)) return;
                }
            }
            self.ctx.nano_dispatch_flags = null;
            try self.encode(ops[i], row0, rows);
            try self.encode(ops[i + 1], row0, rows);
            if (self.knobs.fuse_bf16_cast) {
                try self.encodeRound(ops[i + 2], row0, rows, true);
            } else {
                try self.encode(ops[i + 2], row0, rows);
                try self.encode(ops[i + 3], row0, rows);
            }
        },
        .qkvr_sconv_prep => |i| try encodeQkvrPrep(self, true, true, i, row0, rows),
        .qkvr_dyn_prep => |i| try encodeQkvrPrep(self, false, true, i, row0, rows),
        .qkv_sconv_prep => |i| try encodeQkvrPrep(self, true, false, i, row0, rows),
        .qkv_dyn_prep => |i| try encodeQkvrPrep(self, false, false, i, row0, rows),
    }
}

fn encodeQkvrPrep(self: *Engine, comptime sconv: bool, comptime has_r: bool, i: u32, row0: u32, rows: u32) !void {
    const ops = self.program.ops;
    const ops_len: usize = if (sconv) (if (has_r) 15 else 12) else (if (has_r) 13 else 9);
    const tail = if (sconv) i + 4 else i;
    const nv = ops[tail].rmsnorm;
    const cl_q = ops[tail + 2].l2_clip;
    const cl_k = ops[tail + 4].l2_clip;
    const gp_idx = if (sconv) i + 12 else i + 10;
    const st_off = if (has_r) gp_idx + 1 else tail + 6 + @intFromBool(!sconv);
    const st_k = ops[st_off].store;
    const st_v = ops[st_off + 1].store;
    const q = self.words(cl_q.x);
    const dim = cl_q.group;
    const heads = cl_q.x.width / dim;
    const kv_heads = st_k.src.width / dim;
    const wq = self.bound[cl_q.scale.?];
    const keys_cap = self.stateCapacity(st_k.dst);
    const vals_cap = self.stateCapacity(st_v.dst);
    var can_fuse = self.tap == null and self.relative_half != null and dim == 128 and
        wq.quant == null and wq.tensor.dtype.isFloat() and
        q.off % 4 == 0 and q.stride % 4 == 0;
    var r_off: u32 = 0;
    var r_stride: u32 = 0;
    var rel_dim: u32 = 0;
    var wr_w: usize = 0;
    var wr_dtype: u32 = 0;
    var wr_thresh: u32 = 0;
    var wr_buf = wq.buffer;
    if (has_r) {
        const cl_r = ops[tail + 6].l2_clip;
        const r = self.words(cl_r.x);
        const wr = self.bound[cl_r.scale.?];
        r_off = r.off;
        r_stride = r.stride;
        rel_dim = cl_r.group;
        wr_w = wr.tensor.offset;
        wr_dtype = @backingInt(wr.tensor.dtype);
        wr_thresh = @bitCast(cl_r.threshold);
        wr_buf = wr.buffer;
        if (rel_dim != 16 or wr.quant != null or !wr.tensor.dtype.isFloat() or r.off % 4 != 0 or r.stride % 4 != 0) can_fuse = false;
    }
    var half_k: metal.Buffer = undefined;
    var half_v: metal.Buffer = undefined;
    if (can_fuse) {
        const hs = self.relative_half.?;
        if (hs[st_k.dst]) |hk| half_k = hk else can_fuse = false;
        if (hs[st_v.dst]) |hv| half_v = hv else can_fuse = false;
    }
    var x: gpu.ParamsX = .{ .p = .{
        .rows = rows,
        .row0 = row0,
        .pos = self.position,
        .x = q.off,
        .xs = q.stride,
        .y = r_off,
        .ys = r_stride,
        .heads = heads,
        .kv_heads = kv_heads,
        .dim = dim,
        .rot = rel_dim,
        .every = keys_cap,
        .pad_k = vals_cap,
        .eps = nv.eps,
    } };
    x.mat[0] = .{ .w = wq.tensor.offset, .sdtype = @backingInt(wq.tensor.dtype), .m = @bitCast(cl_q.threshold) };
    x.mat[1] = .{ .w = wr_w, .sdtype = wr_dtype, .m = wr_thresh, .pad = @bitCast(cl_k.threshold) };
    const unit_heads = if (has_r) 2 * heads else heads;

    if (can_fuse) {
        if (sconv) {
            const c_k = ops[i + 1].inkling_short_conv;
            const c_v = ops[i + 3].inkling_short_conv;
            const k_ring_cap = self.stateCapacity(c_k.src);
            const v_ring_cap = self.stateCapacity(c_v.src);
            const kin = self.words(c_k.residual);
            const vin = self.words(c_v.residual);
            const wk = self.bound[c_k.weight];
            const wv = self.bound[c_v.weight];
            if (wk.quant != null or !wk.tensor.dtype.isFloat() or wv.quant != null or !wv.tensor.dtype.isFloat() or
                wk.buffer.handle != wv.buffer.handle or wk.buffer.handle != wq.buffer.handle or (has_r and wk.buffer.handle != wr_buf.handle) or
                kin.off % 4 != 0 or kin.stride % 4 != 0 or vin.off % 4 != 0 or vin.stride % 4 != 0 or
                k_ring_cap < c_k.taps or v_ring_cap < c_v.taps or
                ((self.position + row0 != 0 or self.cuda_graph_bucket_end != 0) and (k_ring_cap < rows + c_k.taps - 1 or v_ring_cap < rows + c_v.taps - 1)))
            {
                can_fuse = false;
            } else {
                x.p.taps = c_k.taps;
                x.p.scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c_k.taps + 1)));
                x.mat[2] = .{ .w = wk.tensor.offset, .sdtype = @backingInt(wk.tensor.dtype), .m = k_ring_cap, .y = kin.off, .ys = kin.stride };
                x.mat[3] = .{ .w = wv.tensor.offset, .sdtype = @backingInt(wv.tensor.dtype), .m = v_ring_cap, .y = vin.off, .ys = vin.stride };
                const total_threads = @as(usize, rows) * (unit_heads + 2 * kv_heads) * 32;
                const tg: usize = if (rows == 1) 32 else 128;
                try gpu.dispatch(self.ctx, "mk_inkling_qkvr_sconv_fused", &.{
                    self.arena, self.caches[c_k.src].?, self.caches[c_v.src].?,
                    self.caches[st_k.dst].?, half_k, self.caches[st_v.dst].?, half_v, wk.buffer,
                }, &x, total_threads, tg);
            }
        } else {
            const ck_v = self.words(cl_k.x);
            const cv_v = self.words(nv.x);
            const tau = ops[if (has_r) i + 8 else i + 6].row_transform.transform.log_position_scale;
            if (ck_v.off % 4 != 0 or ck_v.stride % 4 != 0 or cv_v.off % 4 != 0 or cv_v.stride % 4 != 0) {
                can_fuse = false;
            } else {
                x.p.m = tau.floor;
                x.p.scale = tau.alpha;
                x.mat[2] = .{ .y = ck_v.off, .ys = ck_v.stride };
                x.mat[3] = .{ .y = cv_v.off, .ys = cv_v.stride };
                const total_threads = @as(usize, rows) * (unit_heads + 2 * kv_heads) * 32;
                const tg: usize = if (rows == 1) 32 else 128;
                try gpu.dispatch(self.ctx, "mk_inkling_qkvr_dyn_prep_fused", &.{
                    self.arena, self.caches[st_k.dst].?, half_k, self.caches[st_v.dst].?, half_v, wq.buffer, wr_buf,
                }, &x, total_threads, tg);
            }
        }
    }
    const trim_first = if (self.capture) |cap| @min(self.cur_out_first, cap.row0) else self.cur_out_first;
    if (can_fuse) {
        if (!sconv) try self.encodeLsaPool(st_k.dst, row0, rows);
        self.ctx.nano_dispatch_flags = null;
        if (!has_r) return;
        const gp_row0 = if (!self.cur_traced and self.tap == null) if (self.op_needs) |needs| @min(row0 + rows, needs[gp_idx].firstRow(self.cur_T, trim_first, self.knobs.tail_trim)) else row0 else row0;
        if (gp_row0 < row0 + rows) try self.encode(ops[gp_idx], gp_row0, row0 + rows - gp_row0);
        return;
    }
    self.ctx.nano_dispatch_flags = null;
    for (0..ops_len) |k| {
        const op_idx = i + @as(u32, @intCast(k));
        const r0 = if (!self.cur_traced and self.tap == null) if (self.op_needs) |needs| @min(row0 + rows, needs[op_idx].firstRow(self.cur_T, trim_first, self.knobs.tail_trim)) else row0 else row0;
        if (r0 < row0 + rows) try self.encode(ops[op_idx], r0, row0 + rows - r0);
    }
}

fn encodeRelativeStriped(self: *Engine, a: @FieldType(ir.Op, "relative_attention"), out_view: ir.View, gate_view: ?ir.View, p: *gpu.Params, visible: u32) !bool {
    const hs = self.relative_half orelse return false;
    const half_keys = hs[a.keys] orelse return false;
    if (a.dim != 128 or a.heads != a.kv_heads * 3) return false;
    if (p.rows == 0 or p.rows > 8 or p.rows > self.batch) return false;
    const fast = self.knobs.relative_long_fast;
    if (p.rows > 1 and !fast) return false;
    const parts = self.stripe_parts orelse return false;
    if (gate_view != null and !fast) return false;
    var use_mma = false;
    var taps: u32 = 0;
    if (fast and self.knobs.relative_tile_prefill and p.capacity >= Engine.mirror_pad) {
        const max_rows = @min(self.batch, 8);
        const cap_parts_fixed: u32 = @intCast(@min(@as(usize, Engine.max_stripe_parts), parts.wordLen() / (@as(usize, max_rows) * a.heads * 130)));
        if (cap_parts_fixed > 0) {
            const stripe_span: u32 = if (cap_parts_fixed == 1)
                self.context
            else if (a.window == 0)
                @max(@as(u32, 32), (((self.context + cap_parts_fixed - 1) / cap_parts_fixed) + 31) & ~@as(u32, 31))
            else
                @max(@as(u32, 32), ((((a.window + 7) + (cap_parts_fixed - 1) - 1) / (cap_parts_fixed - 1)) + 31) & ~@as(u32, 31));
            const pos0 = self.position + p.row0;
            const pos_last = pos0 + p.rows - 1;
            const vis0: u32 = if (a.window == 0) pos0 + 1 else @min(pos0 + 1, a.window);
            const first_min: u32 = pos0 + 1 - vis0;
            const block_start: u32 = if (self.cuda_graph_bucket_end != 0)
                0
            else
                (first_min / stripe_span) * stripe_span;
            const fixed_taps: u32 = if (self.cuda_graph_bucket_end != 0)
                (if (a.window == 0 or self.cuda_graph_bucket_end <= a.window)
                    (self.cuda_graph_bucket_end + stripe_span - 1) / stripe_span
                else
                    @min(cap_parts_fixed, (a.window + p.rows + 2 * stripe_span - 2) / stripe_span))
            else
                ((pos_last + 1) - block_start + stripe_span - 1) / stripe_span;
            if (fixed_taps <= cap_parts_fixed) {
                use_mma = true;
                taps = fixed_taps;
                p.rot = block_start;
                p.kind = stripe_span;
            }
        }
    }
    if (!use_mma) {
        if (p.rows > 1 and !fast) return false;
        taps = if (p.rows == 1) Engine.stripeParts(visible, fast) else blk: {
            var max_taps: u32 = 1;
            var r_i: u32 = 0;
            while (r_i < p.rows) : (r_i += 1) {
                const pos_r = self.position + p.row0 + r_i;
                const vis_r = if (a.window == 0) pos_r + 1 else @min(pos_r + 1, a.window);
                max_taps = @max(max_taps, Engine.stripeParts(vis_r, fast));
            }
            break :blk max_taps;
        };
        if (taps > Engine.max_stripe_parts) return false;
    }
    const inline_bias: @FieldType(Engine, "inline_bias") = if (self.inline_bias) |ib| blk: {
        if (ib.state == a.bias.state and ib.row0 == p.row0 and ib.rows == p.rows) {
            if (!fast) return false;
            self.inline_bias = null;
            break :blk ib;
        }
        break :blk null;
    } else null;
    p.taps = taps;
    if (use_mma) p.flags |= gpu.flag_fixed_taps;
    const rows_u: usize = @as(usize, p.rows);
    const threads: usize = if (use_mma) 96 else if (fast) 256 else Engine.stripe_threads;
    const keys_kernel: [:0]const u8 = if (use_mma)
        (if (inline_bias != null) "mk_relative_mma_keys_inline" else "mk_relative_mma_keys")
    else if (inline_bias != null)
        "mk_relative_long_keys_inline_fast"
    else if (fast)
        "mk_relative_long_keys_fast"
    else
        "mk_relative_long_keys";
    const grid_rows: usize = if (use_mma) 1 else rows_u;
    if (inline_bias) |ib| {
        p.z = ib.r_off;
        p.zs = ib.r_stride;
        p.w = ib.w_off;
        try gpu.dispatch(self.ctx, keys_kernel, &.{ self.arena, half_keys, hs[a.values].?, parts, ib.w_buf }, p, grid_rows * @as(usize, a.kv_heads) * p.taps * threads, threads);
    } else {
        try gpu.dispatch(self.ctx, keys_kernel, &.{ self.arena, half_keys, hs[a.values].?, parts }, p, grid_rows * @as(usize, a.kv_heads) * p.taps * threads, threads);
    }
    self.ctx.nano_dispatch_flags = null;
    const o = self.words(out_view);
    p.y = o.off;
    p.ys = o.stride;
    if (gate_view) |gv| {
        const g = self.words(gv);
        p.z = g.off;
        p.zs = g.stride;
        p.flags |= gpu.flag_round_bf16 | gpu.flag_round_out;
        try gpu.dispatch(self.ctx, "mk_relative_long_merge_gated", &.{ self.arena, parts }, p, rows_u * @as(usize, a.heads) * 128, 128);
    } else {
        const merge_kernel: [:0]const u8 = if (fast) "mk_relative_long_merge_fast" else "mk_relative_long_merge";
        try gpu.dispatch(self.ctx, merge_kernel, &.{ self.arena, parts }, p, rows_u * @as(usize, a.heads) * 128, 128);
    }
    return true;
}

// ---- decode search ----

/// Split decode attention (knob decode_attention = 2 or 3, decode.metal): one row,
/// head dim up to 256 with ceil(dim / 32) in {1, 2, 4, 8}, up to 8 query heads per KV head.
/// Returns false (caller encodes the reference kernel) when it does not apply.
fn encodeDecodeAttention(self: *Engine, a: @FieldType(ir.Op, "attention"), gate: ?@FieldType(ir.Op, "binary"), row0: u32, rows: u32) !bool {
    if (self.knobs.decode_attention == 0 or rows != 1 or self.scores == null or self.cuda_graph_bucket_end != 0) return false;
    if (a.dim == 0 or a.dim > 256 or a.heads % a.kv_heads != 0) return false;
    const E = (a.dim + 31) / 32;
    const G = a.heads / a.kv_heads;
    if (!pow2upto8(E) or (!pow2upto8(G) and (metal.is_cuda or G != 6))) return false;
    const k = self.program.states[a.keys];
    const capacity = self.stateCapacity(a.keys);
    const position = self.position + row0;
    const start: u32 = if (a.window != 0 and position + 1 > a.window) position + 1 - a.window else 0;
    const span = position - start + 1;
    if (span > self.scores_stride or @as(usize, a.heads) * self.scores_stride > self.scores.?.wordLen()) return false;
    const q = self.words(a.q);
    var p: gpu.Params = .{ .rows = 1, .row0 = row0, .pos = self.position };
    p.x = q.off;
    p.xs = q.stride;
    p.heads = a.heads;
    p.kv_heads = a.kv_heads;
    p.dim = a.dim;
    p.window = a.window;
    p.scale = a.scale;
    p.capacity = capacity;
    p.every = self.scores_stride;
    const chunks = (span + dec_chunk - 1) / dec_chunk;
    p.m = chunks;
    const names = comptime blk: {
        var n: [4][4][:0]const u8 = undefined;
        for (.{ 1, 2, 4, 8 }, 0..) |e, i| for (.{ 1, 2, 4, 8 }, 0..) |g, j| {
            n[i][j] = std.fmt.comptimePrint("mk_dec_scores_e{d}_g{d}", .{ e, g });
        };
        break :blk n;
    };
    const scores = self.scores.?;
    const linear = self.knobs.decode_attention == 3 and a.window == 0 and position < capacity and
        k.kind == .sequence and self.program.states[a.values].kind == .sequence and (G == 4 or G == 6) and (a.dim == 64 or a.dim == 128);
    const g6_names = [4][:0]const u8{
        "mk_dec_scores_e1_g6",
        "mk_dec_scores_e2_g6",
        "mk_dec_scores_e4_g6",
        "mk_dec_scores_e8_g6",
    };
    const scores_name = if (linear)
        (if (G == 6) (if (a.dim == 64) "mk_dec_scores_linear_e2_g6" else "mk_dec_scores_linear_e4_g6") else if (a.dim == 64) "mk_dec_scores_linear_e2_g4" else "mk_dec_scores_linear_e4_g4")
    else if (G == 6)
        g6_names[std.math.log2_int(u32, E)]
    else
        names[std.math.log2_int(u32, E)][std.math.log2_int(u32, G)];
    try gpu.dispatch(self.ctx, scores_name, &.{ self.arena, self.caches[a.keys].?, scores }, &p, @as(usize, a.kv_heads) * chunks * 32, 256);
    const o = if (gate) |b| self.words(b.out) else self.words(a.out);
    p.y = o.off;
    p.ys = o.stride;
    if (gate) |b| {
        const g = self.words(b.b);
        p.z = g.off;
        p.zs = g.stride;
        p.act_b = @backingInt(b.b_act);
        p.flags |= gpu.flag_dec_gated;
    }
    try gpu.dispatch(self.ctx, if (linear) "mk_dec_chain_linear" else "mk_dec_chain_block", &.{ self.arena, self.caches[a.values].?, scores }, &p, @as(usize, a.heads) * E * 256, 256);
    return true;
}

/// Striped FP32 GQA-6 verify attention for rows=2..8, dim=128, heads=6*kv_heads.
fn encodeVerifyAttentionGqa6(self: *Engine, a: @FieldType(ir.Op, "attention"), gate: ?@FieldType(ir.Op, "binary"), row0: u32, rows: u32) !bool {
    if (metal.is_cuda) return false;
    const parts = self.verify_att_parts orelse return false;
    if (self.knobs.decode_attention == 0 or rows < 2 or rows > 8 or gate != null) return false;
    if (a.dim != 128 or a.kv_heads == 0 or a.heads != a.kv_heads * 6 or a.heads > self.verify_att_heads) return false;
    if (self.program.states[a.keys].kind != .sequence or self.program.states[a.values].kind != .sequence) return false;
    const first = self.position + row0;
    const kL = first + rows;
    const origin: u32 = if (a.window != 0 and first + 1 > a.window) first + 1 - a.window else 0;
    const span = kL - origin;
    const num_tiles = (span + 15) / 16;
    const stripes: u32 = @min(@as(u32, 16), @min(num_tiles, @max(@as(u32, 1), (span + 63) / 64)));
    const q = self.words(a.q);
    const o = self.words(a.out);
    var p: gpu.Params = .{
        .rows = rows,
        .row0 = row0,
        .pos = self.position,
        .x = q.off,
        .xs = q.stride,
        .y = o.off,
        .ys = o.stride,
        .heads = a.heads,
        .kv_heads = a.kv_heads,
        .dim = a.dim,
        .window = a.window,
        .scale = a.scale,
        .capacity = self.stateCapacity(a.keys),
        .taps = stripes,
    };
    try gpu.dispatch(self.ctx, "mk_verify_attn_gqa6_fp32_keys", &.{ self.arena, self.caches[a.keys].?, self.caches[a.values].?, parts }, &p, @as(usize, a.kv_heads) * stripes * 192, 192);
    const merge_threads = @as(usize, rows) * a.heads * 32;
    try gpu.dispatch(self.ctx, "mk_verify_attn_gqa6_fp32_merge", &.{ self.arena, parts }, &p, merge_threads, @min(merge_threads, 128));
    return true;
}
// ---- climb 2, exact prefill ----

/// Batched exact attention (knob x2_attention, exact2.metal): scores, softmax
/// scalars, value chains and merge for rows > 1, head dim 97..128 and 4 query heads
/// per KV head (the compiled variants); otherwise false (the reference runs).
fn encodeX2Attention(self: *Engine, a: @FieldType(ir.Op, "attention"), gate: ?@FieldType(ir.Op, "binary"), row0: u32, rows: u32) !bool {
    const bufs = self.x2att orelse return false;
    if (rows < 2 or self.cuda_graph_bucket_end != 0 or !exact2.attentionApplies(a.heads, a.kv_heads, a.dim)) return false;
    const capacity = self.stateCapacity(a.keys);
    const span = if (a.window != 0) @min(a.window, capacity) else capacity;
    if (span > self.x2att_stride or a.heads * self.x2att_stride * @as(usize, self.x2att_rows) > bufs[0].wordLen()) return false;
    const q = self.words(a.q);
    const o = if (gate) |b| self.words(b.out) else self.words(a.out);
    var p: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = self.position, .x = q.off, .xs = q.stride, .y = o.off, .ys = o.stride, .heads = a.heads, .kv_heads = a.kv_heads, .dim = a.dim, .window = a.window, .capacity = capacity, .scale = a.scale, .every = self.x2att_stride };
    if (gate) |b| {
        const g = self.words(b.b);
        p.z = g.off;
        p.zs = g.stride;
        p.act_b = @backingInt(b.b_act);
        p.flags |= exact2.att_gated;
    }
    try exact2.encodeAttention(self.ctx, self.arena, self.caches[a.keys].?, self.caches[a.values].?, bufs, &p, self.x2att_rows);
    return true;
}

/// Fused attention prep (knob fuse_attn_prep, plan.matchAttnPrep): mk_dec_attn_prep.
fn encodeAttnPrep(self: *Engine, i: u32, row0: u32, rows: u32) !void {
    const ops = self.program.ops;
    const n1 = ops[i].rmsnorm;
    const n2 = ops[i + 1].rmsnorm;
    const r1 = ops[i + 2].rope;
    const r2 = ops[i + 3].rope;
    const s1 = ops[i + 4].store;
    const s2 = ops[i + 5].store;
    const wq = self.bound[n1.weight.?];
    const wk = self.bound[n2.weight.?];
    const q = self.words(n1.x);
    const k = self.words(n2.x);
    const v = self.words(s2.src);
    var p: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = self.position };
    p.x = q.off;
    p.xs = q.stride;
    p.y = k.off;
    p.ys = k.stride;
    p.z = v.off;
    p.zs = v.stride;
    p.heads = r1.heads;
    p.kv_heads = r2.heads;
    p.dim = r1.dim;
    p.rot = r1.rot;
    p.n = self.table_offsets[r1.freqs];
    p.eps = n1.eps;
    p.w = wq.tensor.offset;
    p.dtype = @backingInt(wq.tensor.dtype);
    p.s = wk.tensor.offset;
    p.sdtype = @backingInt(wk.tensor.dtype);
    p.capacity = self.stateCapacity(s1.dst);
    if (r1.fast_trig) p.flags |= gpu.flag_fast_trig;
    const tg = gpu.normThreads(r1.dim);
    const units = @as(usize, r1.heads) + 2 * @as(usize, r2.heads);
    try gpu.dispatch(self.ctx, "mk_dec_attn_prep", &.{ wq.buffer, wk.buffer, self.arena, self.tables, self.caches[s1.dst].?, self.caches[s2.dst].? }, &p, @as(usize, rows) * units * tg, tg);
}

fn encodeAttnPrepNoNorm(self: *Engine, i: u32, row0: u32, rows: u32) !void {
    const ops = self.program.ops;
    if (metal.is_cuda) {
        self.ctx.nano_dispatch_flags = null;
        self.force_barrier = true;
        for (0..4) |k| try self.encode(ops[i + k], row0, rows);
        return;
    }
    const r1 = ops[i].rope;
    const r2 = ops[i + 1].rope;
    const s1 = ops[i + 2].store;
    const s2 = ops[i + 3].store;
    const q = self.words(r1.x);
    const k = self.words(r2.x);
    const v = self.words(s2.src);
    var p: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = self.position };
    p.x = q.off;
    p.xs = q.stride;
    p.y = k.off;
    p.ys = k.stride;
    p.z = v.off;
    p.zs = v.stride;
    p.heads = r1.heads;
    p.kv_heads = r2.heads;
    p.dim = r1.dim;
    p.rot = r1.rot;
    p.n = self.table_offsets[r1.freqs];
    p.capacity = self.stateCapacity(s1.dst);
    if (r1.fast_trig) p.flags |= gpu.flag_fast_trig;
    const tg = gpu.normThreads(@max(r1.rot / 2, @as(u32, 64)));
    const units = @as(usize, r1.heads) + 2 * @as(usize, r2.heads);
    try gpu.dispatch(self.ctx, "mk_dec_attn_prep_nonorm", &.{ self.arena, self.tables, self.caches[s1.dst].?, self.caches[s2.dst].? }, &p, @as(usize, rows) * units * tg, tg);
}

// ---- decode climb 2 ----

/// Knob d2_gate. Forward one token at self.position: if its forward is already
/// committed and waiting at the gate, write the token with its generation and
/// open the gate; otherwise encode and commit it now. Then encode and commit the
/// next position's forward behind a new gate, spin until this token's argmax
/// word is written (the argmax is the forward's last launch, so every launch has
/// run), and return. Buffer failures surface at the next reap or settle. A
/// non-finite result whose embedding saw a stale generation (the gate gave up
/// before the host opened it) is recomputed synchronously.
pub fn isSlowGatedToken(spins: u32, spins_limit: u32, token_s: f64, ungated_s: f64) bool {
    if (spins_limit <= 16) return false;
    const high_spins = spins >= spins_limit / 2;
    const slow_wall = ungated_s > 0 and token_s > ungated_s * 1.45;
    return high_spins or slow_wall;
}

pub fn shouldDisableD2Gate(spins_limit: u32, redos: u64, slow_streak: u32) bool {
    if (spins_limit <= 16) return false;
    return redos >= 2 or slow_streak >= 3;
}

fn d2GatedForward(self: *Engine, token: u32) !void {
    const gate = self.d2_gate_buf.?;
    const gw = gate.structs(u32);
    const nx = self.words(self.program.next);
    const watch: *volatile u32 = @ptrCast(&self.arena.structs(u32)[nx.off]);
    const sentinel: u32 = 0xfffffffe;
    const pos = self.position;
    const before = self.ctx.stats();
    const t_begin = io.now() catch 0;
    // Launches of the forward that computes this token (encoded now or by the previous call).
    var own_dispatches: u64 = self.d2_ahead_dispatches;
    // The last forward's logits are not wanted past this point.
    self.d2_last = null;
    self.d2_kept = false;
    if (self.d2_ahead != null and self.d2_ahead.? != pos) try self.d2Release();
    const was_gated = self.d2_ahead != null;
    // With no forward waiting, a raised gate[1] is left over from one that gave up
    // and was released: from here on it has to mean a forward committed in this call.
    if (!was_gated) @atomicStore(u32, &gw[1], 0, .release);
    watch.* = sentinel;
    if (self.d2_ahead) |_| {
        @atomicStore(u32, &gw[0], (self.d2_ahead_gen << @intCast(inkling_plan.d2_gen_shift)) | token, .release);
        self.d2_ahead = null;
    } else {
        const tok = self.words(self.program.tokens);
        self.arena.structs(u32)[tok.off] = token;
        const s0 = self.ctx.stats();
        try d2Encode(self, pos, null);
        try gpu.commitAsync(self.ctx);
        own_dispatches = self.ctx.stats().dispatches - s0.dispatches;
    }
    const t_encoded = io.now() catch 0;
    // The next position's forward, behind a gate.
    const ahead = pos + 1 < self.context;
    if (ahead) {
        const s0 = self.ctx.stats();
        self.d2_gen = (self.d2_gen + 1) & 0xfff;
        try d2Encode(self, pos + 1, self.d2_gen);
        try gpu.commitAsync(self.ctx);
        self.d2_ahead = pos + 1;
        self.d2_ahead_gen = self.d2_gen;
        self.d2_ahead_dispatches = self.ctx.stats().dispatches - s0.dispatches;
    }
    // This token's buffer is the newest one not waiting at the gate.
    const n = gpu.pending(self.ctx);
    try gpu.spin(self.ctx, n - 1 - @intFromBool(ahead), watch, sentinel);
    const t_done = io.now() catch 0;
    try gpu.reap(self.ctx);
    var result = watch.*;
    if (result >= sentinel) {
        // Non-finite logits, or no argmax written after the sentinel (the forward
        // ran before the host opened its gate): wait for the buffer, then decide.
        try gpu.drain(self.ctx, @intFromBool(ahead));
        var gave_up = @atomicLoad(u32, &gw[1], .acquire) != 0;
        if (!gave_up and ahead) {
            // The ahead gated buffer may have timed out and clobbered `watch` before
            // its relaxed `gw[1]` write became host-visible. Drain it first, then check
            // `gw[1]`; if it had not timed out, recompute `pos` cleanly (preserving any
            // genuine NonFiniteLogits without counting a gate redo).
            try self.d2Release();
            gave_up = @atomicLoad(u32, &gw[1], .acquire) != 0;
            if (!gave_up) {
                watch.* = sentinel;
                const tok = self.words(self.program.tokens);
                self.arena.structs(u32)[tok.off] = token;
                try d2Encode(self, pos, null);
                try self.ctx.finish();
            }
        }
        if (gave_up) {
            try self.d2Release();
            @atomicStore(u32, &gw[1], 0, .release);
            self.d2_redos += 1;
            watch.* = sentinel;
            const tok = self.words(self.program.tokens);
            self.arena.structs(u32)[tok.off] = token;
            try d2Encode(self, pos, null);
            try self.ctx.finish();
        }
        result = watch.*;
        if (result == sentinel) return error.GateProtocol;
    }
    // From here `next` and `logits` are this token's (d2Settle below keeps the logits).
    self.d2_last = result;
    self.d2_last_token = token;
    self.d2_last_pos = pos;
    const t_end = io.now() catch t_done;
    const token_s = t_end - t_begin;
    if (!was_gated) {
        if (token_s > 0) self.d2_ungated_s = if (self.d2_ungated_s == 0) token_s else @min(self.d2_ungated_s, token_s);
    } else {
        const spins = @atomicLoad(u32, &gw[2], .acquire);
        self.d2_gate_spins_max = @max(self.d2_gate_spins_max, spins);
        if (self.knobs.d2_gate_spins > 16) {
            if (isSlowGatedToken(spins, self.knobs.d2_gate_spins, token_s, self.d2_ungated_s)) {
                self.d2_slow_streak += 1;
            } else {
                self.d2_slow_streak = 0;
            }
            if (shouldDisableD2Gate(self.knobs.d2_gate_spins, self.d2_redos, self.d2_slow_streak)) {
                try self.d2Settle();
                self.d2_gate_disabled = true;
                std.debug.print("nano: d2_gate auto-disabled (redos={d}, spins={d}/{d}); falling back to ungated decode\n", .{ self.d2_redos, spins, self.knobs.d2_gate_spins });
            }
        }
    }
    const after = self.ctx.stats();
    self.last = .{ .dispatches = own_dispatches, .submissions = 1, .gpu_seconds = after.gpu_seconds - before.gpu_seconds, .encode_seconds = t_encoded - t_begin, .wait_seconds = t_done - t_encoded };
    self.position = pos + 1;
    self.out_first = 0;
    self.out_end = 1;
}

/// Knob d2_gate is used only when a forward run past the last read token (the one
/// waiting at the gate, run on a stale or repeated token) cannot clobber a ring
/// row that a recomputation of that token still reads: every ring that wraps
/// keeps at least one row beyond its horizon plus the current row (capacity >=
/// horizon + 2, i.e. batch >= 2). Otherwise the engine decodes ungated.
fn gcdU32(a_in: u32, b_in: u32) u32 {
    var a = a_in;
    var b = b_in;
    while (b != 0) {
        const t = a % b;
        a = b;
        b = t;
    }
    return a;
}

fn d2GateSafe(p: *const ir.Program, cache_caps: []const u32, context: u32) bool {
    for (p.states, 0..) |st, i| switch (st.kind) {
        .recurrent => return false,
        .ring => {
            const cap = cache_caps[i];
            if (cap < context and cap < st.horizon + 2) return false;
        },
        else => {},
    };
    return true;
}

/// Encode the whole program for one row at position `pos`; `gen` set: a gate
/// first, and the embedding reads the gate word (mk_d2_embed_gated).
fn d2Encode(self: *Engine, pos: u32, gen: ?u32) !void {
    const saved = self.position;
    self.position = pos;
    defer self.position = saved;
    self.cur_T = 1;
    self.cur_out_first = 0;
    self.cur_traced = false;
    self.prep_key = null;
    self.x2_key = null; // exact prefill's prepared inputs: single-row forwards never use them
    self.expert_routes = null;
    self.expert_up_bf16 = null;
    self.bias16 = null;
    self.inline_bias = null;
    if (self.lsa_slot_valid) |sv| @memset(sv, null);
    self.force_barrier = false;
    self.moe_group_ready = null;
    if (gen) |g| {
        // Keep mk_d2_gate_packed sequential on `arena` (no d2_concurrent) so Metal tracks the RAW hazard from CB(k).
        var p: gpu.Params = .{ .every = g, .n = self.knobs.d2_gate_spins };
        try gpu.dispatch(self.ctx, "mk_d2_gate_packed", &.{ self.d2_gate_buf.?, self.arena }, &p, 32, 32);
    }
    for (self.steps, 0..) |step, step_i| {
        if (self.independent_launches) |v| {
            // When gated, step 0 needs a barrier after mk_d2_gate_packed before running.
            if (((gen == null and step_i == 0) or (step_i > 0 and v[step_i])) and !self.force_barrier) self.ctx.nano_dispatch_flags = gpu.d2_concurrent;
        }
        self.force_barrier = false;
        defer self.ctx.nano_dispatch_flags = null;
        switch (step) {
            .op => |i| {
                const op = self.program.ops[i];
                self.expert_bf16_out = false;
                if (self.knobs.expert_bf16_io and op == .expert_gate_up and step_i + 1 < self.steps.len and self.steps[step_i + 1] == .op) {
                    const next_op = self.program.ops[self.steps[step_i + 1].op];
                    if (next_op == .expert_down and self.canPairExpertBf16(op.expert_gate_up, next_op.expert_down, 1)) {
                        self.expert_bf16_out = true;
                    }
                }
                defer self.expert_bf16_out = false;
                if (gen != null and op == .embed) try d2EncodeEmbed(self, op.embed, gen.?) else try self.encode(op, 0, 1);
            },
            else => {
                self.expert_routes = null;
                self.expert_up_bf16 = null;
                try encodeFused(self, step, 0, 1);
            },
        }
    }
}

fn d2EncodeEmbed(self: *Engine, e: @FieldType(ir.Op, "embed"), gen: u32) !void {
    var p: gpu.Params = .{ .rows = 1, .row0 = 0, .pos = self.position };
    const w = self.bound[e.table];
    Engine.quantParams(&p, w);
    const o = self.words(e.out);
    p.y = o.off;
    p.ys = o.stride;
    p.n = e.out.width;
    p.every = gen;
    if (e.round == .bf16) p.flags |= gpu.flag_round_bf16;
    const qb = Engine.quantBuffers(w);
    try gpu.dispatch(self.ctx, "mk_d2_embed_gated", &.{ qb[0], qb[1], qb[2], self.arena, self.d2_gate_buf.? }, &p, p.n, 256);
}

// ---- prefill-mlx (exact) ----

/// knobs.scratch_reuse: arena offsets (words) for the tokens and scratch states,
/// sharing words between states that are never live together; returns the arena
/// length. A state is live from the first op that touches it to the last, plus
/// `reuse_margin` ops: with knobs.concurrent_scratch up to 16 single-launch steps
/// (at most two ops each) run without a barrier between them, so a state's words
/// are handed on only once every launch that could still be using them has been
/// ordered before the next writer. The token ids, the logits and the argmax are
/// read by the host after the forward and keep their own words. Offsets stay
/// multiples of 64 words, as the unpacked layout's are.
fn ringCanCompact(program: *const ir.Program, steps: []const plan.Step, ring_id: ir.StateId) bool {
    var used_by_gdn = false;
    for (steps) |step| switch (step) {
        .gdn_prep_conv_silu, .gdn_conv_delta => |first_idx| {
            const cv = program.ops[first_idx + 1].conv;
            if (cv.src == ring_id) {
                if (cv.taps > 8) return false;
                used_by_gdn = true;
            }
            if (step == .gdn_conv_delta and program.ops[first_idx + 3].gated_delta_net.state == ring_id) return false;
        },
        else => {
            const first_idx = step.first();
            for (program.ops[first_idx..][0..step.len()]) |op| switch (op) {
                .store => |st| if (st.dst == ring_id) return false,
                .conv => |c| if (c.src == ring_id) return false,
                .inkling_short_conv => |c| if (c.src == ring_id) return false,
                .inkling_dynamic_conv => |c| if (c.src == ring_id) return false,
                .attention => |a| if (a.keys == ring_id or a.values == ring_id) return false,
                .relative_attention => |a| if (a.keys == ring_id or a.values == ring_id) return false,
                .ple_gate_conv => |p| if (p.conv_ring == ring_id) return false,
                .qsa_attention => |a| if (a.k_cache == ring_id or a.v_cache == ring_id or a.idx_raw_k == ring_id or a.idx_block_k == ring_id) return false,
                .ple_hash => |h| if (h.history == ring_id) return false,
                .gated_delta_net => |g| if (g.state == ring_id) return false,
                else => {},
            };
        },
    };
    return used_by_gdn;
}

const CompactLogitsPlan = struct {
    lm_head_op: u32,
    argmax_op: ?u32,
};

fn detectCompactLogits(program: *const ir.Program, steps: []const plan.Step, effective_head_start: u32) ?CompactLogitsPlan {
    const logits_id = program.logits.state;
    const next_id = program.next.state;
    if (logits_id == next_id) return null;
    if (program.logits.col != 0 or program.next.col != 0) return null;
    const logits_state = program.states[logits_id];
    const next_state = program.states[next_id];
    if (logits_state.kind != .scratch or logits_state.rows != 0) return null;
    if (next_state.kind != .scratch) return null;

    for (program.traces) |t| {
        if (t.view.state == logits_id or t.view.state == next_id) return null;
    }
    if (program.embed_hook) |eh| {
        if (eh.view.state == logits_id or eh.view.state == next_id) return null;
    }
    if (program.draft_final_norm) |dfn| {
        if (dfn.view.state == logits_id or dfn.view.state == next_id) return null;
    }

    const min_head = @max(program.head_start, effective_head_start);
    var lm_head_op: ?u32 = null;
    var argmax_op: ?u32 = null;
    for (program.ops, 0..) |op, idx| {
        const op_i: u32 = @intCast(idx);
        var reads: [3]?ir.View = undefined;
        var write: ?ir.View = null;
        plan.access(op, &reads, &write);
        for (reads) |mr| if (mr) |r| {
            if (r.state == next_id) return null;
            if (r.state == logits_id) {
                if (op != .argmax or argmax_op != null or op_i < min_head) return null;
                if (op.argmax.x.width != program.logits.width) return null;
                argmax_op = op_i;
            }
        };
        if (write) |w| {
            if (w.state == logits_id) {
                if (op != .linear or lm_head_op != null or op_i < min_head) return null;
                if (op.linear.out.width != logits_state.width or op.linear.out.col != 0) return null;
                if (op.linear.x.state == logits_id or op.linear.x.state == next_id) return null;
                lm_head_op = op_i;
            } else if (w.state == next_id) {
                if (op != .argmax or argmax_op != op_i) return null;
            }
        }
    }

    const lm_idx = lm_head_op orelse return null;
    if (argmax_op) |am_idx| {
        if (am_idx <= lm_idx) return null;
    }
    for (program.traces) |t| if (t.after_op >= lm_idx) return null;
    if (program.draft_final_norm) |dfn| if (dfn.after_op >= lm_idx) return null;

    var lm_unfused = false;
    var am_unfused = argmax_op == null;
    for (steps) |s| switch (s) {
        .op => |i| {
            if (i == lm_idx) lm_unfused = true;
            if (argmax_op) |am_idx| {
                if (i == am_idx) am_unfused = true;
            }
        },
        else => {},
    };
    if (!lm_unfused or !am_unfused) return null;
    return .{ .lm_head_op = lm_idx, .argmax_op = argmax_op };
}

pub fn packScratch(gpa: std.mem.Allocator, program: *const ir.Program, batch: u32, context: u32, offsets: []u32) !usize {
    const res = try packScratchWithLogitsCap(gpa, program, batch, context, offsets, null, 0);
    return res.total;
}

pub fn packScratchWithLogitsCap(
    gpa: std.mem.Allocator,
    program: *const ir.Program,
    batch: u32,
    context: u32,
    offsets: []u32,
    compact_logits_state: ?ir.StateId,
    logits_cap: u32,
) !struct { total: usize, logits_base: usize } {
    const reuse_margin: u32 = 40;
    const never: u32 = std.math.maxInt(u32);
    const n = program.states.len;
    const first = try gpa.alloc(u32, n);
    defer gpa.free(first);
    const last = try gpa.alloc(u32, n);
    defer gpa.free(last);
    @memset(first, never);
    @memset(last, 0);
    for (program.ops, 0..) |op, i| {
        var reads: [3]?ir.View = undefined;
        var write: ?ir.View = null;
        plan.access(op, &reads, &write);
        for ([_]?ir.View{ reads[0], reads[1], reads[2], write }) |view| if (view) |v| {
            first[v.state] = @min(first[v.state], @as(u32, @intCast(i)));
            last[v.state] = @intCast(i);
        };
    }
    for ([_]ir.StateId{ program.tokens.state, program.logits.state, program.next.state }) |id| {
        first[id] = 0;
        last[id] = never;
    }
    for (program.traces) |t| last[t.view.state] = never; // read by the host during traced forwards
    if (program.draft_final_norm) |dfn| last[dfn.view.state] = never; // read by draft capture
    const order = try gpa.alloc(u32, n);
    defer gpa.free(order);
    var count: usize = 0;
    for (program.states, 0..) |s, i| {
        offsets[i] = 0;
        if (s.kind == .tokens or s.kind == .scratch) {
            if (compact_logits_state != null and i == compact_logits_state.?) continue;
            if (first[i] == never) { // touched by no op: its own words from op 0
                first[i] = 0;
                last[i] = never;
            }
            order[count] = @intCast(i);
            count += 1;
        }
    }
    const Ctx = struct {
        first: []const u32,
        fn lessThan(c: @This(), a: u32, b: u32) bool {
            return if (c.first[a] != c.first[b]) c.first[a] < c.first[b] else a < b;
        }
    };
    std.mem.sort(u32, order[0..count], Ctx{ .first = first }, Ctx.lessThan);
    const Block = struct { off: usize, len: usize, free_from: u32 };
    var live: std.ArrayList(Block) = .empty; // free_from: the first op that may take the words
    defer live.deinit(gpa);
    var free: std.ArrayList(Block) = .empty;
    defer free.deinit(gpa);
    var total: usize = 0;
    for (order[0..count]) |id| {
        const s = program.states[id];
        const need = (@as(usize, s.capacity(batch, context)) * s.width + 63) / 64 * 64;
        var k: usize = 0;
        while (k < live.items.len) {
            if (live.items[k].free_from <= first[id]) {
                try free.append(gpa, live.swapRemove(k));
            } else k += 1;
        }
        var best: ?usize = null;
        for (free.items, 0..) |b, j| {
            if (b.len >= need and (best == null or b.len < free.items[best.?].len)) best = j;
        }
        var off: usize = undefined;
        if (best) |j| {
            off = free.items[j].off;
            if (free.items[j].len == need) {
                _ = free.swapRemove(j);
            } else {
                free.items[j].off += need;
                free.items[j].len -= need;
            }
        } else {
            off = total;
            total += need;
        }
        offsets[id] = std.math.cast(u32, off) orelse return error.ArenaTooLarge;
        if (last[id] != never) try live.append(gpa, .{ .off = off, .len = need, .free_from = last[id] +| (reuse_margin + 1) });
    }
    var logits_base: usize = 0;
    if (compact_logits_state) |lid| {
        const ls = program.states[lid];
        total = (total + 63) / 64 * 64;
        logits_base = total;
        offsets[lid] = std.math.cast(u32, total) orelse return error.ArenaTooLarge;
        total += (@as(usize, logits_cap) * ls.width + 63) / 64 * 64;
    }
    if (total > std.math.maxInt(u32)) return error.ArenaTooLarge;
    return .{ .total = total, .logits_base = logits_base };
}

test "packed scratch: states share words only when their lifetimes are a margin apart" {
    const inkling = @import("inkling2_loop.zig");
    var p = try inkling.build(std.testing.allocator, inkling.test_config);
    defer p.deinit();
    const gpa = std.testing.allocator;
    const offsets = try gpa.alloc(u32, p.states.len);
    defer gpa.free(offsets);
    const batch = 8;
    const total = try packScratch(gpa, &p, batch, 64, offsets);
    var plain: usize = 0;
    for (p.states) |s| if (s.kind == .tokens or s.kind == .scratch) {
        plain += (@as(usize, s.capacity(batch, 64)) * s.width + 63) / 64 * 64;
    };
    try std.testing.expect(total * 4 < plain);
    // Recompute every state's op span and check each pair that shares words.
    const first = try gpa.alloc(u32, p.states.len);
    defer gpa.free(first);
    const last = try gpa.alloc(u32, p.states.len);
    defer gpa.free(last);
    @memset(first, std.math.maxInt(u32));
    @memset(last, 0);
    for (p.ops, 0..) |op, i| {
        var reads: [3]?ir.View = undefined;
        var write: ?ir.View = null;
        plan.access(op, &reads, &write);
        for ([_]?ir.View{ reads[0], reads[1], reads[2], write }) |view| if (view) |v| {
            first[v.state] = @min(first[v.state], @as(u32, @intCast(i)));
            last[v.state] = @intCast(i);
        };
    }
    // Sweep by offset: an interval tree is not needed, the live set at any word is small.
    const Span = struct { off: usize, end: usize, id: u32 };
    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(gpa);
    for (p.states, 0..) |s, i| if (s.kind == .tokens or s.kind == .scratch) {
        const len = @as(usize, s.capacity(batch, 64)) * s.width;
        try std.testing.expect(offsets[i] % 64 == 0 and offsets[i] + len <= total);
        try spans.append(gpa, .{ .off = offsets[i], .end = offsets[i] + len, .id = @intCast(i) });
    };
    const byOff = struct {
        fn lessThan(_: void, a: Span, b: Span) bool {
            return a.off < b.off;
        }
    }.lessThan;
    std.mem.sort(Span, spans.items, {}, byOff);
    var shared: usize = 0;
    for (spans.items, 0..) |a, i| {
        for (spans.items[i + 1 ..]) |b| {
            if (b.off >= a.end) break;
            shared += 1;
            for ([_]ir.StateId{ p.tokens.state, p.logits.state, p.next.state }) |keep| {
                try std.testing.expect(a.id != keep and b.id != keep);
            }
            const gap = if (first[a.id] > last[b.id]) first[a.id] - last[b.id] else if (first[b.id] > last[a.id]) first[b.id] - last[a.id] else 0;
            try std.testing.expect(gap > 40);
        }
    }
    try std.testing.expect(shared > 0);
}

/// knobs.tail_trim: the rows of a forward of T rows that an op has to compute: the
/// last `tail`, and, with `logits`, the rows with logits and `before` rows ahead of
/// the first of them.
pub const RowNeed = struct {
    tail: u32 = 0,
    logits: bool = false,
    before: u32 = 0,

    pub const all: RowNeed = .{ .tail = std.math.maxInt(u32) };

    pub fn merge(a: RowNeed, b: RowNeed) RowNeed {
        return .{ .tail = @max(a.tail, b.tail), .logits = a.logits or b.logits, .before = @max(if (a.logits) a.before else 0, if (b.logits) b.before else 0) };
    }
    /// The need of an input an op reads up to `rows` rows behind each row it computes.
    pub fn back(a: RowNeed, rows: u32) RowNeed {
        return .{ .tail = if (a.tail == 0) 0 else a.tail +| rows, .logits = a.logits, .before = if (a.logits) a.before +| rows else 0 };
    }
    /// The first row to compute (T: none) when rows [out_first, T) have logits and a
    /// trimmed op keeps at least `floor` of the last rows.
    pub fn firstRow(a: RowNeed, T: u32, out_first: u32, floor: u32) u32 {
        const from_tail = if (a.tail == 0) T else T -| @max(a.tail, floor);
        return @min(from_tail, if (a.logits) out_first -| a.before else T);
    }
};

/// knobs.tail_trim: per op, the rows something still reads. Walking the program
/// backwards, a state's need is the largest any later reader has of it; an op needs
/// what its output's state does. A sequence cache needs every row. A ring cache
/// needs its horizon's worth of the last rows for the forwards that follow, and what
/// this forward's own readers reach back to: a convolution reads `taps - 1` rows
/// behind each row it computes, windowed attention `window - 1`. Head ops run on the
/// rows with logits. Any other op computes each row from the same row of its inputs;
/// an op kind not listed here keeps every row, and so do its inputs.
pub fn rowNeeds(gpa: std.mem.Allocator, p: *const ir.Program) ![]RowNeed {
    const needs = try gpa.alloc(RowNeed, p.ops.len);
    errdefer gpa.free(needs);
    const demand = try gpa.alloc(RowNeed, p.states.len);
    defer gpa.free(demand);
    for (p.states, demand) |s, *d| d.* = switch (s.kind) {
        .sequence, .recurrent => RowNeed.all,
        .ring => .{ .tail = s.horizon },
        else => .{},
    };
    for ([_]ir.View{ p.logits, p.next }) |v| demand[v.state] = demand[v.state].merge(.{ .logits = true });
    var i = p.ops.len;
    while (i > 0) {
        i -= 1;
        const op = p.ops[i];
        var reads: [3]?ir.View = undefined;
        var write: ?ir.View = null;
        plan.access(op, &reads, &write);
        const row_wise = switch (op) {
            .embed, .rmsnorm, .linear, .binary, .concat, .activate, .row_transform, .grouped_project, .softcapped_swiglu, .l2_clip, .depth_attention, .inkling_message_merge, .loopcd_contrast, .rope, .route_topk, .route_topk_softmax, .expert_gate_up, .expert_down, .mlx_expert_gate_up, .mlx_expert_down, .hyper_init, .hyper_low_gate, .hyper_mix, .hyper_combine, .ple_gather, .select_halves, .argmax, .hc_broadcast, .hc_mix, .hc_write, .ple_gate_broadcast, .route_softmax_topk, .expert_moe_modelopt => true,
            else => false,
        };
        var need: RowNeed = if (write) |w| demand[w.state] else .{};
        if (i >= p.head_start) need = if (row_wise) .{ .logits = true } else RowNeed.all;
        switch (op) {
            .store => |s| need = demand[s.dst],
            .inkling_short_conv => |c| demand[c.src] = demand[c.src].merge(need.back(c.taps - 1)),
            .inkling_dynamic_conv => |c| demand[c.src] = demand[c.src].merge(need.back(c.taps - 1)),
            .relative_attention => |a| for ([_]ir.StateId{ a.keys, a.values }) |id| {
                demand[id] = demand[id].merge(if (a.window == 0) RowNeed.all else need.back(a.window - 1));
            },
            .conv => |c| {
                need = RowNeed.all;
                demand[c.src] = RowNeed.all;
            },
            .gated_delta_net => |g| {
                need = RowNeed.all;
                demand[g.state] = RowNeed.all;
            },
            .ple_gather_cuda => |g| {
                need = RowNeed.all;
                demand[g.tok_ring] = RowNeed.all;
            },
            .attention => |a| {
                need = RowNeed.all;
                demand[a.keys] = RowNeed.all;
                demand[a.values] = RowNeed.all;
            },
            .ple_hash => |h| {
                need = RowNeed.all;
                demand[h.history] = RowNeed.all;
            },
            .ple_gate_conv => |g| {
                need = RowNeed.all;
                demand[g.conv_ring] = RowNeed.all;
            },
            .qsa_attention => |a| {
                need = RowNeed.all;
                demand[a.k_cache] = RowNeed.all;
                demand[a.v_cache] = RowNeed.all;
                demand[a.idx_raw_k] = RowNeed.all;
                demand[a.idx_block_k] = RowNeed.all;
            },
            else => if (!row_wise) {
                need = RowNeed.all;
            },
        }
        needs[i] = need;
        for (reads) |r| if (r) |v| {
            demand[v.state] = demand[v.state].merge(need);
        };
    }
    return needs;
}

test "tail_trim: only the last visit's attention output and feed-forward are trimmed" {
    const inkling = @import("inkling2_loop.zig");
    var p = try inkling.build(std.testing.allocator, inkling.test_config);
    defer p.deinit();
    const needs = try rowNeeds(std.testing.allocator, &p);
    defer std.testing.allocator.free(needs);
    const all = std.math.maxInt(u32);
    var attentions: usize = 0;
    var feed_forwards: usize = 0;
    var first_trimmed: ?usize = null;
    var last_cache_store: usize = 0;
    for (p.ops, needs, 0..) |op, need, i| {
        if (i < p.head_start and need.tail != all and first_trimmed == null) first_trimmed = i;
        switch (op) {
            .store => |s| if (p.states[s.dst].kind == .sequence) {
                try std.testing.expectEqual(@as(u32, all), need.tail);
                last_cache_store = i;
            },
            .relative_attention => {
                attentions += 1;
                // 48 visits: the last one's output feeds a 4-tap convolution whose
                // output feeds the feed-forward's, so six rows back from each end.
                if (attentions == 48) try std.testing.expectEqual(RowNeed{ .tail = 6, .logits = true, .before = 6 }, need) else try std.testing.expectEqual(@as(u32, all), need.tail);
            },
            .expert_down => {
                feed_forwards += 1;
                if (feed_forwards == 48) try std.testing.expectEqual(RowNeed{ .tail = 3, .logits = true, .before = 3 }, need) else try std.testing.expectEqual(@as(u32, all), need.tail);
            },
            else => {},
        }
    }
    try std.testing.expectEqual(@as(usize, 48), attentions);
    // Nothing is trimmed before the last visit: its first trimmed op comes after
    // the 47th visit's feed-forward, and its K and V are stored for every row.
    var seen: usize = 0;
    for (p.ops[0..first_trimmed.?]) |op| seen += @intFromBool(op == .expert_down);
    try std.testing.expectEqual(@as(usize, 47), seen);
    try std.testing.expect(last_cache_store > first_trimmed.?);
    // The first row an op computes: a chunk without logits, the last chunk of a
    // prompt, a single decode row, and a floor that keeps full-chunk kernels.
    const need: RowNeed = .{ .tail = 6, .logits = true, .before = 6 };
    try std.testing.expectEqual(@as(u32, 4090), need.firstRow(4096, 4096, 1));
    try std.testing.expectEqual(@as(u32, 4089), need.firstRow(4096, 4095, 1));
    try std.testing.expectEqual(@as(u32, 0), need.firstRow(1, 0, 1));
    try std.testing.expectEqual(@as(u32, 3584), need.firstRow(4096, 4095, 512));
    try std.testing.expectEqual(@as(u32, 0), need.firstRow(4096, 0, 512));
    try std.testing.expectEqual(@as(u32, 0), RowNeed.all.firstRow(4096, 4096, 1));
    try std.testing.expectEqual(@as(u32, 4096), (RowNeed{}).firstRow(4096, 4096, 512));
    try std.testing.expectEqual(@as(u32, 7), (RowNeed{ .logits = true }).firstRow(8, 7, 512));
}

/// knobs.head_trim: one past the last op that writes a persistent state (a store):
/// what follows feeds only the logits, so rows without logits can skip it (stock
/// MLX's chunked prefill evaluates only the caches, so its lazy graph skips the same
/// ops). Every row it still runs keeps its own expression tree.
pub fn trimmedHead(p: *const ir.Program) u32 {
    var last: ?usize = null;
    for (p.ops, 0..) |op, i| switch (op) {
        .store, .gated_delta_net, .ple_hash, .ple_gate_conv, .qsa_attention => last = i,
        else => {},
    };
    const t: u32 = if (last) |i| @intCast(i + 1) else 0;
    return @min(t, p.head_start);
}

/// Replace any fused step that straddles `boundary` by its ops, one step each
/// (the reference schedule for those ops); frees `steps`.
fn splitAcross(gpa: std.mem.Allocator, steps: []plan.Step, boundary: u32) ![]plan.Step {
    defer gpa.free(steps);
    var out: std.ArrayList(plan.Step) = .empty;
    errdefer out.deinit(gpa);
    for (steps) |st| {
        const f = st.first();
        const n = st.len();
        if (std.meta.activeTag(st) != .op and f < boundary and f + n > boundary) {
            for (0..n) |k| try out.append(gpa, .{ .op = f + @as(u32, @intCast(k)) });
        } else try out.append(gpa, st);
    }
    return out.toOwnedSlice(gpa);
}

test "stripe records are sized for every key count up to the context" {
    for ([_]bool{ false, true }) |fast| {
        for ([_]u32{ 1, 127, 2048, 2049, 4120, 16384, 16385, 20000, 32792, 70000 }) |context| {
            var most: u32 = 0;
            var visible: u32 = 1;
            while (visible <= context) : (visible += 1) most = @max(most, Engine.stripeParts(visible, fast));
            try std.testing.expectEqual(most, Engine.maxStripeParts(context, fast));
        }
    }
}

test "head_trim: boundary after the last store; split steps cover every op once and straddle neither boundary" {
    const lfm3 = @import("lfm3.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const config =
        \\{"model_type":"lfm3","hidden_size":64,"num_hidden_layers":3,"layer_types":["conv","full_attention","conv"],
        \\"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":96,"conv_L_cache":3,"norm_eps":1e-5,
        \\"vocab_size":40,"eos_token_id":[7],"sliding_window":4,"max_position_embeddings":128,
        \\"rope_parameters":{"full_attention":{"partial_rotary_factor":0.5,"rope_theta":1000000.0},"sliding_attention":{"rope_theta":10000}}}
    ;
    var p = try lfm3.build(std.testing.allocator, config, .{ .context = undefined, .has = struct {
        fn f(_: *const anyopaque, _: []const u8) bool {
            return true;
        }
    }.f }, .{});
    defer p.deinit();
    const t = trimmedHead(&p);
    try std.testing.expect(t < p.head_start);
    try std.testing.expect(p.ops[t - 1] == .store);
    for (p.ops[t..]) |op| try std.testing.expect(op != .store);
    var planned = p;
    planned.head_start = t;
    const info = try a.alloc(plan.WeightInfo, p.weights.len);
    @memset(info, .{ .q4 = true, .buffer = 1 });
    const steps = try splitAcross(a, try plan.build(a, &planned, .{ .projections = true, .glu = true, .norms = true, .conv = true, .gate = true }, info), p.head_start);
    var next: u32 = 0;
    for (steps) |st| {
        try std.testing.expectEqual(next, st.first());
        const end = st.first() + st.len();
        for ([_]u32{ t, p.head_start }) |b| try std.testing.expect(!(st.first() < b and end > b));
        next = end;
    }
    try std.testing.expectEqual(@as(u32, @intCast(p.ops.len)), next);
}

// ---- prefill-mlx (mlx-arith tier) ----

/// Words of the split-K partials: split * M * N <= 512 threadgroups x 32 x 32 (mlxSplitK).
pub const mlx_splitk_words: usize = 512 * 32 * 32;

/// MLX runs its steel attention (ported: mk_mlx_attention*) for float32 queries
/// longer than 8 rows; head dim 128 is the instantiation ported here.
pub fn mlxAttentionApplies(rows: u32, heads: u32, kv_heads: u32, dim: u32) bool {
    return rows > 8 and dim == 128 and kv_heads != 0 and heads % kv_heads == 0;
}

/// Encode MLX's attention for p.rows query rows (p: rows, row0, pos, heads,
/// kv_heads, dim, window, scale, capacity, x/xs, y/ys; gated: z/zs, act_b).
pub fn mlxAttention(ctx: metal.Context, arena: metal.Buffer, keys: metal.Buffer, values: metal.Buffer, p: *const gpu.Params, gated: bool) !void {
    const tgs = @as(usize, (p.rows + 31) / 32) * p.heads;
    try gpu.dispatch(ctx, if (gated) "mk_mlx_attention_gated" else "mk_mlx_attention", &.{ arena, keys, values }, p, tgs * 128, 128);
}

/// knobs.mlx_attention: MLX's attention for a multi-row forward, with the
/// sigmoid-gate epilogue when `gate` is given; false when it does not apply.
fn encodeMlxAttention(self: *Engine, a: @FieldType(ir.Op, "attention"), gate: ?@FieldType(ir.Op, "binary"), row0: u32, rows: u32) !bool {
    if (!self.knobs.mlx_attention or self.cuda_graph_bucket_end != 0 or !mlxAttentionApplies(rows, a.heads, a.kv_heads, a.dim)) return false;
    const q = self.words(a.q);
    var p: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = self.position };
    p.x = q.off;
    p.xs = q.stride;
    const o = if (gate) |b| self.words(b.out) else self.words(a.out);
    p.y = o.off;
    p.ys = o.stride;
    if (gate) |b| {
        const g = self.words(b.b);
        p.z = g.off;
        p.zs = g.stride;
        p.act_b = @backingInt(b.b_act);
    }
    p.heads = a.heads;
    p.kv_heads = a.kv_heads;
    p.dim = a.dim;
    p.window = a.window;
    p.scale = a.scale;
    p.capacity = self.stateCapacity(a.keys);
    // c2-prefill-mlx (knob mlx_attention2): the same arithmetic, rescheduled.
    if (self.knobs.mlx_attention2 and mlx2AttentionApplies(&p)) {
        try mlx2Attention(self.ctx, self.arena, self.caches[a.keys].?, self.caches[a.values].?, &p, gate != null);
        return true;
    }
    try mlxAttention(self.ctx, self.arena, self.caches[a.keys].?, self.caches[a.values].?, &p, gate != null);
    return true;
}

fn encodeQ4Mlx2Multi(self: *Engine, lin: []const ir.Op, done: *[4]bool, row0: u32, rows: u32, op_flags: u32) !void {
    var x: gpu.ParamsX = .{ .p = .{ .rows = rows, .row0 = row0, .pos = self.position } };
    var pick: [4]usize = undefined;
    var buf: ?metal.Buffer = null;
    var tgs: usize = 0;
    var tgs_32: usize = 0;
    var tgs_64: usize = 0;
    const m_tiles = (@as(usize, rows) + 63) / 64;
    const m_tiles_32 = (@as(usize, rows) + 31) / 32;
    var all_fast_al16 = rows > 8 and rows <= 64 and (op_flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0;
    var all_long_f16_al16 = rows > 128 and (op_flags & (gpu.flag_round_bf16 | gpu.flag_round_out)) == 0;
    for (lin, 0..) |op, k| {
        const l = op.linear;
        const w = self.bound[l.w];
        if (!verifyQ4MmaWeight(w, l.x.width)) continue;
        const q = w.quant.?;
        if (q.scale_dtype != 2 or q.bias_dtype != 2) continue;
        if (@intFromPtr(q.scales.handle) != @intFromPtr(w.buffer.handle) or @intFromPtr(q.biases.handle) != @intFromPtr(w.buffer.handle)) continue;
        const mt = mat(self, w, l.out);
        if (x.count > 0) {
            const l0 = lin[pick[0]].linear;
            if (@intFromPtr(w.buffer.handle) != @intFromPtr(buf.?.handle) or l.x.state != l0.x.state or l.x.col != l0.x.col or l.x.width != l0.x.width) continue;
        } else {
            const xin = self.words(l.x);
            if (xin.off % 2 != 0 or xin.stride % 2 != 0) continue;
            x.p.x = xin.off;
            x.p.xs = xin.stride;
            x.p.n = l.x.width;
            x.p.group = 64;
            buf = w.buffer;
            if (l.x.width % 64 != 0) {
                all_fast_al16 = false;
                all_long_f16_al16 = false;
            }
        }
        if (l.input_bf16 or mt.w % 16 != 0 or mt.s % 2 != 0 or mt.b % 2 != 0) {
            all_fast_al16 = false;
            all_long_f16_al16 = false;
        }
        x.mat[x.count] = mt;
        pick[x.count] = k;
        x.count += 1;
        tgs += ((@as(usize, l.out.width) + 15) / 16) * m_tiles;
        tgs_32 += ((@as(usize, l.out.width) + 15) / 16) * m_tiles_32;
        tgs_64 += ((@as(usize, l.out.width) + 31) / 32) * m_tiles;
    }
    if (x.count < 2) return;
    if (all_fast_al16) {
        try gpu.dispatch(self.ctx, "mk_q4_g64_prefill_multi_32x16_bk64_fp32_al16", &.{ buf.?, self.arena }, &x, tgs_32 * 64, 64);
    } else if (all_long_f16_al16) {
        const k_pm: [:0]const u8 = if (self.m1_tuned) "mk_m1_q4_g64_prefill_multi_64x32_bk64_f16f32_al16" else "mk_q4_g64_prefill_multi_64x32_bk64_f16f32_al16";
        try gpu.dispatch(self.ctx, k_pm, &.{ buf.?, self.arena }, &x, tgs_64 * 64, 64);
    } else {
        try gpu.dispatch(self.ctx, "mk_mlx2_multi_bf16_g64", &.{ buf.?, self.arena }, &x, tgs * 64, 64);
    }
    for (pick[0..x.count]) |k| {
        done[k] = true;
        self.x2Written(lin[k].linear.out);
        self.prepWritten(lin[k].linear.out);
    }
}

/// knob mlx_multi: the linears among `lin` (all reading one view) that MLX would run
/// unsplit, in one mk_mlx_qmm_multi launch when there are at least two of them on one
/// weight buffer with one group and scale dtype; marks them in `done`.
fn encodeMlxMulti(self: *Engine, lin: []const ir.Op, done: *[4]bool, row0: u32, rows: u32) !void {
    var x: gpu.ParamsX = .{ .p = .{ .rows = rows, .row0 = row0, .pos = self.position } };
    var pick: [4]usize = undefined;
    var buf: ?metal.Buffer = null;
    var tgs: usize = 0;
    for (lin, 0..) |op, k| {
        const l = op.linear;
        const w = self.bound[l.w];
        if (!mlxApplies(w, l.x.width, l.out.width, rows) or mlxSplitK(rows, l.out.width, l.x.width, w.quant.?.group_size) != 1) continue;
        // One buffer binding: codes, scales and biases must all live in the weight's buffer.
        if (@intFromPtr(w.quant.?.scales.handle) != @intFromPtr(w.buffer.handle) or @intFromPtr(w.quant.?.biases.handle) != @intFromPtr(w.buffer.handle)) continue;
        const mt = mat(self, w, l.out);
        if (x.count > 0) {
            const l0 = lin[pick[0]].linear;
            if (@intFromPtr(w.buffer.handle) != @intFromPtr(buf.?.handle) or w.quant.?.group_size != x.p.group or
                mt.sdtype != x.mat[0].sdtype or l.x.state != l0.x.state or l.x.col != l0.x.col or l.x.width != l0.x.width) continue;
        } else {
            const xin = self.words(l.x);
            x.p.x = xin.off;
            x.p.xs = xin.stride;
            x.p.n = l.x.width;
            x.p.group = w.quant.?.group_size;
            buf = w.buffer;
        }
        x.mat[x.count] = mt;
        pick[x.count] = k;
        x.count += 1;
        tgs += @as(usize, (l.out.width + 31) / 32) * ((rows + 31) / 32);
    }
    if (x.count < 2) return;
    // c2-prefill-mlx (knob mlx_qmm2): the same products (each unsplit, checked above) through mk_mlx2_multi.
    if (self.knobs.mlx_qmm2 and x.p.n % 64 == 0 and x.p.x % 2 == 0 and x.p.xs % 2 == 0) {
        var tgs2: usize = 0;
        for (x.mat[0..x.count]) |mt| tgs2 += @as(usize, (mt.m + mlx2_bn - 1) / mlx2_bn) * ((rows + mlx2_bm - 1) / mlx2_bm);
        try gpu.dispatch(self.ctx, mlx2Name("multi", x.mat[0].sdtype, x.p.group), &.{ buf.?, self.arena }, &x, tgs2 * 64, 64);
        for (pick[0..x.count]) |k| done[k] = true;
        return;
    }
    const names = [3][3][:0]const u8{
        .{ "mk_mlx_qmm_multi_f32_g32", "mk_mlx_qmm_multi_f32_g64", "mk_mlx_qmm_multi_f32_g128" },
        .{ "mk_mlx_qmm_multi_f16_g32", "mk_mlx_qmm_multi_f16_g64", "mk_mlx_qmm_multi_f16_g128" },
        .{ "mk_mlx_qmm_multi_bf16_g32", "mk_mlx_qmm_multi_bf16_g64", "mk_mlx_qmm_multi_bf16_g128" },
    };
    const g: usize = switch (x.p.group) {
        32 => 0,
        64 => 1,
        else => 2,
    };
    try gpu.dispatch(self.ctx, names[x.mat[0].sdtype][g], &.{ buf.?, self.arena }, &x, tgs * 128, 128);
    for (pick[0..x.count]) |k| done[k] = true;
}

/// MLX's get_qmv_batch_limit (quantized.cpp) for Ultra GPUs (architecture size
/// 'd', any generation; this repository's machine is an M3 Ultra, applegpu_g15d).
/// Other sizes have other rows in MLX's table and are not encoded here.
/// Below it stock MLX runs a matrix-vector kernel (qmv_wide), which is not
/// ported, so those batches keep the exact kernels.
pub fn mlxVectorLimit(k: u32, n: u32) u32 {
    if (k <= 2048 and n <= 2048) return 32;
    if (k <= 4096 and n <= 4096) return 18;
    return 12;
}

/// MLX qmm_splitk's number of K partitions for an [M, K] x [N, K]^T product
/// (1: it falls back to plain qmm_t).
pub fn mlxSplitK(m: u32, n: u32, k: u32, group: u32) u32 {
    const tgs = ((n + 31) / 32) * ((m + 31) / 32);
    var split: u32 = @max(1, 512 / tgs);
    const k_align: u32 = if (group > 32) group else 32;
    split = @min(split, k / k_align);
    while (split > 1 and k % (split * k_align) != 0) split -= 1;
    return @max(split, 1);
}

/// The MLX-arithmetic linear applies: 4-bit, group 32/64/128, K a multiple of
/// 32, even offsets (as the fast reference), scales and biases of one dtype
/// (float32, float16 or bfloat16: one kernel each), and at least MLX's vector limit of rows.
pub fn mlxApplies(w: weights.Weight, k: u32, n: u32, rows: u32) bool {
    const q = w.quant orelse return false;
    return q4Fast(w, k) and (q.group_size == 32 or q.group_size == 64 or q.group_size == 128) and k % 32 == 0 and
        q.scale_dtype == q.bias_dtype and q.scale_dtype <= 2 and rows >= mlxVectorLimit(k, n);
}

/// Encode stock MLX's quantized_matmul(transpose) for p.rows tokens: p.n = K,
/// p.m = N, x/xs, y/ys, and the weight's w/s/b/sdtype/bdtype/group. Same grid,
/// tiles and split as MLX; returns the split. `splitk` holds mlx_splitk_words.
pub fn mlxLinear(ctx: metal.Context, qb: [3]metal.Buffer, arena: metal.Buffer, splitk: metal.Buffer, p: *gpu.Params) !u32 {
    const split = mlxSplitK(p.rows, p.m, p.n, p.group);
    const tgs = @as(usize, (p.m + 31) / 32) * ((p.rows + 31) / 32);
    p.kind = split;
    p.dim = p.n / split;
    const g: usize = switch (p.group) {
        32 => 0,
        64 => 1,
        128 => 2,
        else => return error.NotPorted,
    };
    if (p.sdtype != p.bdtype or p.sdtype > 2) return error.NotPorted;
    const dt: usize = p.sdtype;
    if (split > 1) {
        if (@as(usize, split) * p.rows * p.m > mlx_splitk_words) return error.SplitKOverflow;
        const names = [3][3][:0]const u8{
            .{ "mk_mlx_qmm_t_splitk_f32_g32", "mk_mlx_qmm_t_splitk_f32_g64", "mk_mlx_qmm_t_splitk_f32_g128" },
            .{ "mk_mlx_qmm_t_splitk_f16_g32", "mk_mlx_qmm_t_splitk_f16_g64", "mk_mlx_qmm_t_splitk_f16_g128" },
            .{ "mk_mlx_qmm_t_splitk_bf16_g32", "mk_mlx_qmm_t_splitk_bf16_g64", "mk_mlx_qmm_t_splitk_bf16_g128" },
        };
        try gpu.dispatch(ctx, names[dt][g], &.{ qb[0], qb[1], qb[2], arena, splitk }, p, tgs * split * 128, 128);
        try gpu.dispatch(ctx, "mk_mlx_splitk_accum", &.{ splitk, arena }, p, @as(usize, p.rows) * p.m, 256);
    } else {
        const names = [3][3][:0]const u8{
            .{ "mk_mlx_qmm_t_f32_g32", "mk_mlx_qmm_t_f32_g64", "mk_mlx_qmm_t_f32_g128" },
            .{ "mk_mlx_qmm_t_f16_g32", "mk_mlx_qmm_t_f16_g64", "mk_mlx_qmm_t_f16_g128" },
            .{ "mk_mlx_qmm_t_bf16_g32", "mk_mlx_qmm_t_bf16_g64", "mk_mlx_qmm_t_bf16_g128" },
        };
        try gpu.dispatch(ctx, names[dt][g], &.{ qb[0], qb[1], qb[2], arena, splitk }, p, tgs * 128, 128);
    }
    return split;
}

// ---- c2-prefill-mlx (prefill, mlx-arith tier) ----

/// mk_mlx2_* tile (mlx2.metal): 64 tokens x 16 outputs per matrix, 64 threads.
pub const mlx2_bm: u32 = 64;
pub const mlx2_bn: u32 = 16;

/// The restructured kernels reproduce stock's unsplit affine_qmm_t only: MLX's split
/// for this product must be 1 (partitions are part of its bits). They also need K a
/// multiple of their K block and x fragments 8-byte aligned (even word offset and
/// row stride). p: rows, n = K, m = N, group, x/xs.
pub fn mlx2Applies(p: *const gpu.Params, kblock: u32) bool {
    return mlxSplitK(p.rows, p.m, p.n, p.group) == 1 and p.n % kblock == 0 and p.x % 2 == 0 and p.xs % 2 == 0 and
        (p.group == 32 or p.group == 64 or p.group == 128) and p.sdtype <= 2;
}

fn mlx2Name(comptime kind: []const u8, sdtype: u32, group: u32) [:0]const u8 {
    const names = comptime blk: {
        var n: [3][3][:0]const u8 = undefined;
        for (.{ "f32", "f16", "bf16" }, 0..) |dt, i| for (.{ 32, 64, 128 }, 0..) |g, j| {
            n[i][j] = std.fmt.comptimePrint("mk_mlx2_{s}_{s}_g{d}", .{ kind, dt, g });
        };
        break :blk n;
    };
    const g: usize = switch (group) {
        32 => 0,
        64 => 1,
        else => 2,
    };
    return names[@min(sdtype, 2)][g];
}

/// knob mlx_qmm2: one product stock MLX runs unsplit (mlxApplies and mlx2Applies(p, 64)),
/// through mk_mlx2_qmm; p as for mlxLinear.
pub fn mlx2Linear(ctx: metal.Context, qb: [3]metal.Buffer, arena: metal.Buffer, p: *const gpu.Params) !void {
    if (p.sdtype != p.bdtype or !mlx2Applies(p, 64)) return error.NotPorted;
    const tgs = @as(usize, (p.m + mlx2_bn - 1) / mlx2_bn) * ((p.rows + mlx2_bm - 1) / mlx2_bm);
    try gpu.dispatch(ctx, mlx2Name("qmm", p.sdtype, p.group), &.{ qb[0], qb[1], qb[2], arena }, p, tgs * 64, 64);
}

/// knob mlx_glu2: gate l0, up l1 and their product b (a GLU step of plan.zig) in one
/// mk_mlx2_glu launch, when both products are ones stock MLX runs unsplit with the
/// same weight buffer (codes, scales and biases), group and scale dtype. False when
/// it does not apply (the caller then runs them as before).
pub fn mlx2Glu(ctx: metal.Context, wbuf: metal.Buffer, arena: metal.Buffer, x: *const gpu.ParamsX) !void {
    if (x.count != 2 or x.mat[0].m != x.mat[1].m or x.mat[0].sdtype != x.mat[1].sdtype or x.mat[0].sdtype != x.mat[0].bdtype or
        x.mat[1].sdtype != x.mat[1].bdtype) return error.NotPorted;
    var q = x.p;
    q.m = x.mat[0].m;
    q.sdtype = x.mat[0].sdtype;
    if (!mlx2Applies(&q, 32)) return error.NotPorted;
    const tgs = @as(usize, (q.m + mlx2_bn - 1) / mlx2_bn) * ((q.rows + mlx2_bm - 1) / mlx2_bm);
    try gpu.dispatch(ctx, mlx2Name("glu", q.sdtype, q.group), &.{ wbuf, arena }, x, tgs * 64, 64);
}

fn encodeMlx2Glu(self: *Engine, l0: @FieldType(ir.Op, "linear"), l1: @FieldType(ir.Op, "linear"), b: @FieldType(ir.Op, "binary"), row0: u32, rows: u32) !bool {
    const w0 = self.bound[l0.w];
    const w1 = self.bound[l1.w];
    for ([_]weights.Weight{ w0, w1 }) |w| {
        if (@intFromPtr(w.buffer.handle) != @intFromPtr(w0.buffer.handle) or
            @intFromPtr(w.quant.?.scales.handle) != @intFromPtr(w0.buffer.handle) or
            @intFromPtr(w.quant.?.biases.handle) != @intFromPtr(w0.buffer.handle)) return false;
    }
    if (w0.quant.?.group_size != w1.quant.?.group_size) return false;
    var x: gpu.ParamsX = .{ .p = .{ .rows = rows, .row0 = row0, .pos = self.position }, .count = 2, .act_a = @backingInt(b.a_act), .act_b = @backingInt(b.b_act), .kind = @backingInt(b.kind) };
    const xin = self.words(l0.x);
    const o = self.words(b.out);
    x.p.x = xin.off;
    x.p.xs = xin.stride;
    x.p.y = o.off;
    x.p.ys = o.stride;
    x.p.n = l0.x.width;
    x.p.group = w0.quant.?.group_size;
    x.mat[0] = mat(self, w0, l0.out);
    x.mat[1] = mat(self, w1, l1.out);
    var q = x.p;
    q.m = x.mat[0].m;
    q.sdtype = x.mat[0].sdtype;
    if (x.mat[0].m != x.mat[1].m or x.mat[0].sdtype != x.mat[1].sdtype or x.mat[0].sdtype != x.mat[0].bdtype or !mlx2Applies(&q, 32)) return false;
    try mlx2Glu(self.ctx, w0.buffer, self.arena, &x);
    return true;
}

/// knob mlx_attention2: the query fragments are read as float2 (even offset and row stride).
pub fn mlx2AttentionApplies(p: *const gpu.Params) bool {
    return p.x % 2 == 0 and p.xs % 2 == 0;
}

/// mk_mlx2_attention[_gated]: mlxAttention's arithmetic and parameters, rescheduled.
pub fn mlx2Attention(ctx: metal.Context, arena: metal.Buffer, keys: metal.Buffer, values: metal.Buffer, p: *const gpu.Params, gated: bool) !void {
    if (!mlx2AttentionApplies(p)) return error.NotPorted;
    const tgs = @as(usize, (p.rows + 31) / 32) * p.heads;
    try gpu.dispatch(ctx, if (gated) "mk_mlx2_attention_gated" else "mk_mlx2_attention", &.{ arena, keys, values }, p, tgs * 128, 128);
}

/// Slices per row of the two-stage argmax.
const argmax_groups: u32 = inkling_plan.argmax_groups;

/// Positions per SIMD group in mk_dec_scores (MK_DEC_CHUNK in decode.metal).
const dec_chunk: u32 = 8;
fn pow2upto8(v: u32) bool {
    return v == 1 or v == 2 or v == 4 or v == 8;
}

fn tileKernel(comptime base: []const u8, rows: u32, tokens: u32) [:0]const u8 {
    const r: usize = switch (rows) {
        1 => 0,
        2 => 1,
        4 => 2,
        else => 3,
    };
    const t: usize = switch (tokens) {
        1 => 0,
        2 => 1,
        else => 2,
    };
    const names = comptime blk: {
        var n: [4][3][:0]const u8 = undefined;
        for (.{ 1, 2, 4, 8 }, 0..) |rr, i| for (.{ 1, 2, 4 }, 0..) |tt, j| {
            n[i][j] = std.fmt.comptimePrint("{s}_r{d}_t{d}", .{ base, rr, tt });
        };
        break :blk n;
    };
    return names[r][t];
}

/// prefill objective (prefill search): the compiled matrix-matrix variant for the knobs.
fn mmKernel(comptime base: []const u8, k: Knobs) [:0]const u8 {
    const names = comptime blk: {
        var n: [Knobs.mm_tiles.len][:0]const u8 = undefined;
        for (Knobs.mm_tiles, 0..) |t, i| n[i] = std.fmt.comptimePrint("{s}_r{d}_t{d}_{s}", .{ base, t[0], t[1], if (t[2]) "h" else "f" });
        break :blk n;
    };
    for (Knobs.mm_tiles, 0..) |t, i| if (t[0] == k.mm_rows and t[1] == k.mm_tokens and t[2] == k.mm_half) return names[i];
    unreachable; // Knobs.validate admits only compiled tiles
}

pub fn q4Fast(w: weights.Weight, cols: u32) bool {
    const q = w.quant orelse return false;
    // mk_word and mk_load handle arbitrary byte offsets safely (safetensors
    // shard data sections can start at odd byte boundaries).
    return q.bits == 4 and q.group_size % 16 == 0 and cols % 16 == 0;
}

pub fn q8Fast(w: weights.Weight, cols: u32) bool {
    const q = w.quant orelse return false;
    return q.bits == 8 and (q.group_size == 32 or q.group_size == 64 or q.group_size == 128) and
        cols % 16 == 0 and cols % q.group_size == 0 and q.scale_dtype <= 2 and q.bias_dtype <= 2;
}

/// Group size from config.json's MLX "quantization" object (0 = unquantized).
/// For mixed-quantization configs where top-level `mode` is non-affine (e.g.
/// "nvfp4"), scan per-tensor overrides for an `"affine"` entry's `group_size`.
pub fn quantGroup(a: std.mem.Allocator, config_bytes: []const u8) !u32 {
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, config_bytes, .{});
    if (parsed != .object) return error.InvalidConfig;
    const q = parsed.object.get("quantization") orelse parsed.object.get("quantization_config") orelse return 0;
    if (q != .object) return error.InvalidConfig;
    if (q.object.get("mode")) |m| {
        if (m != .string) return error.InvalidConfig;
        if (!std.mem.eql(u8, m.string, "affine")) {
            var it = q.object.iterator();
            while (it.next()) |entry| {
                if (entry.value_ptr.* != .object) continue;
                const child = entry.value_ptr.object;
                const cm = child.get("mode") orelse continue;
                if (cm == .string and std.mem.eql(u8, cm.string, "affine")) {
                    const g = child.get("group_size") orelse return error.InvalidConfig;
                    return switch (g) {
                        .integer => |n| std.math.cast(u32, n) orelse error.InvalidConfig,
                        else => error.InvalidConfig,
                    };
                }
            }
            return 0;
        }
    }
    const g = q.object.get("group_size") orelse return error.InvalidConfig;
    return switch (g) {
        .integer => |n| std.math.cast(u32, n) orelse error.InvalidConfig,
        else => error.InvalidConfig,
    };
}

const PleDeviceDesc = extern struct {
    shard_ptrs: [128]u64 = @splat(0),
    vocab: [32]u64 = @splat(0),
    offsets: [32]u64 = @splat(0),
    mult: [8]u64 = @splat(0),
    shard_rows: u64 = 0,
    weight_scale: f32 = 1.0,
    ngram_size: u32 = 0,
    heads_per_ngram: u32 = 0,
    head_dim: u32 = 0,
    eos_token_id: u32 = 0,
    shard_parts: u32 = 0,
    _pad: u32 = 0,

    comptime {
        if (@sizeOf(PleDeviceDesc) != 1640) @compileError("PleDeviceDesc size mismatch");
    }
};

const ModelOptExpertDesc = extern struct {
    gate_w: u64,
    gate_s: u64,
    gate_s2: f32,
    up_s2: f32,
    up_w: u64,
    up_s: u64,
    down_w: u64,
    down_s: u64,
    down_s2: f32,
    _pad: u32 = 0,

    comptime {
        if (@sizeOf(ModelOptExpertDesc) != 64) @compileError("ModelOptExpertDesc size mismatch");
    }
};

fn buildPleDesc(
    gpa: std.mem.Allocator,
    ctx: metal.Context,
    store: *const weights.Store,
    g: @FieldType(ir.Op, "ple_gather_cuda"),
) !metal.Buffer {
    var desc: PleDeviceDesc = .{
        .ngram_size = g.ngram_size,
        .heads_per_ngram = g.heads_per_ngram,
        .head_dim = g.head_dim,
        .eos_token_id = g.eos_token_id,
        .shard_parts = g.shard_parts,
    };
    const n_heads = (g.ngram_size - 1) * g.heads_per_ngram;
    if (n_heads > 32 or g.ngram_size > 8 or g.shard_parts > 128) return error.InvalidShape;

    const mult_name = try std.fmt.allocPrint(gpa, "{s}.layer_multipliers", .{g.prefix});
    defer gpa.free(mult_name);
    const mult_hw = (try store.findWithHost(mult_name)) orelse return error.MissingWeight;
    if (mult_hw.weight.tensor.dtype != .i64 or mult_hw.host.len != @as(usize, g.ngram_size) * 8) return error.WeightShapeMismatch;
    for (0..g.ngram_size) |idx| {
        desc.mult[idx] = std.mem.readInt(u64, mult_hw.host[idx * 8 ..][0..8], .little);
    }

    const vocab_name = try std.fmt.allocPrint(gpa, "{s}.ngram_heads_vocab_sizes", .{g.prefix});
    defer gpa.free(vocab_name);
    const vocab_hw = (try store.findWithHost(vocab_name)) orelse return error.MissingWeight;
    if (vocab_hw.weight.tensor.dtype != .i64 or vocab_hw.host.len != @as(usize, n_heads) * 8) return error.WeightShapeMismatch;
    for (0..n_heads) |idx| {
        const v = std.mem.readInt(i64, vocab_hw.host[idx * 8 ..][0..8], .little);
        if (v <= 0) return error.WeightShapeMismatch;
        desc.vocab[idx] = @intCast(v);
    }

    const off_name = try std.fmt.allocPrint(gpa, "{s}.ngram_heads_offsets", .{g.prefix});
    defer gpa.free(off_name);
    const off_hw = (try store.findWithHost(off_name)) orelse return error.MissingWeight;
    if (off_hw.weight.tensor.dtype != .i64 or off_hw.host.len != @as(usize, n_heads) * 8) return error.WeightShapeMismatch;
    for (0..n_heads) |idx| {
        const v = std.mem.readInt(i64, off_hw.host[idx * 8 ..][0..8], .little);
        if (v < 0) return error.WeightShapeMismatch;
        desc.offsets[idx] = @intCast(v);
    }

    const ws_name = try std.fmt.allocPrint(gpa, "{s}.ngram_embedding.weight_scale", .{g.prefix});
    defer gpa.free(ws_name);
    const ws_hw = (try store.findWithHost(ws_name)) orelse return error.MissingWeight;
    if (ws_hw.weight.tensor.dtype != .f32 or ws_hw.host.len != 4) return error.WeightShapeMismatch;
    desc.weight_scale = @bitCast(std.mem.readInt(u32, ws_hw.host[0..4], .little));

    var name_buf: [256]u8 = undefined;
    for (0..g.shard_parts) |sp| {
        const sname = try std.fmt.bufPrint(&name_buf, "{s}.ngram_embedding.shard_{d}.weight", .{ g.prefix, sp });
        const w = (try store.find(sname)) orelse return error.MissingWeight;
        if (w.tensor.dtype != .f8_e4m3 or w.tensor.shape.len != 2 or w.tensor.shape[1] != g.head_dim) return error.WeightShapeMismatch;
        if (sp == 0) {
            desc.shard_rows = @intCast(w.tensor.shape[0]);
        } else if (w.tensor.shape[0] != desc.shard_rows) {
            return error.WeightShapeMismatch;
        }
        const saddr = w.buffer.address() + w.tensor.offset;
        if (saddr == 0) return error.MissingWeight;
        desc.shard_ptrs[sp] = saddr;
    }
    for (0..n_heads) |idx| {
        if (desc.offsets[idx] + desc.vocab[idx] > @as(u64, g.shard_parts) * desc.shard_rows) {
            return error.WeightShapeMismatch;
        }
    }

    const buf = try ctx.alloc(@sizeOf(PleDeviceDesc) / @sizeOf(f32));
    errdefer buf.deinit();
    try buf.upload(ctx, 0, std.mem.asBytes(&desc));
    return buf;
}

fn readScalarF32(store: *const weights.Store, name: []const u8) !f32 {
    const hw = (try store.findWithHost(name)) orelse return error.MissingWeight;
    if (hw.weight.tensor.dtype != .f32 or hw.host.len != 4) return error.WeightShapeMismatch;
    return @bitCast(std.mem.readInt(u32, hw.host[0..4], .little));
}

fn readRawAddr(store: *const weights.Store, name: []const u8, dtype: weights.st.DType, r: u32, c: u32) !u64 {
    const w = (try store.find(name)) orelse return error.MissingWeight;
    if (w.tensor.dtype != dtype or w.tensor.shape.len != 2 or w.tensor.shape[0] != r or w.tensor.shape[1] != c) {
        return error.WeightShapeMismatch;
    }
    const addr = w.buffer.address() + w.tensor.offset;
    if (addr == 0) return error.MissingWeight;
    return addr;
}

fn buildModelOptExperts(
    gpa: std.mem.Allocator,
    ctx: metal.Context,
    store: *const weights.Store,
    e: @FieldType(ir.Op, "expert_moe_modelopt"),
) !metal.Buffer {
    const descs = try gpa.alloc(ModelOptExpertDesc, e.experts);
    defer gpa.free(descs);
    var nbuf: [256]u8 = undefined;
    for (0..e.experts) |ex| {
        const gw_n = try std.fmt.bufPrint(&nbuf, "{s}.{d}.gate_proj.weight", .{ e.layer_prefix, ex });
        const gw = try readRawAddr(store, gw_n, .u8, e.intermediate, e.hidden / 2);
        const gs_n = try std.fmt.bufPrint(&nbuf, "{s}.{d}.gate_proj.weight_scale", .{ e.layer_prefix, ex });
        const gs = try readRawAddr(store, gs_n, .f8_e4m3, e.intermediate, e.hidden / 16);
        const gs2_n = try std.fmt.bufPrint(&nbuf, "{s}.{d}.gate_proj.weight_scale_2", .{ e.layer_prefix, ex });
        const gs2 = try readScalarF32(store, gs2_n);

        const uw_n = try std.fmt.bufPrint(&nbuf, "{s}.{d}.up_proj.weight", .{ e.layer_prefix, ex });
        const uw = try readRawAddr(store, uw_n, .u8, e.intermediate, e.hidden / 2);
        const us_n = try std.fmt.bufPrint(&nbuf, "{s}.{d}.up_proj.weight_scale", .{ e.layer_prefix, ex });
        const us = try readRawAddr(store, us_n, .f8_e4m3, e.intermediate, e.hidden / 16);
        const us2_n = try std.fmt.bufPrint(&nbuf, "{s}.{d}.up_proj.weight_scale_2", .{ e.layer_prefix, ex });
        const us2 = try readScalarF32(store, us2_n);

        const dw_n = try std.fmt.bufPrint(&nbuf, "{s}.{d}.down_proj.weight", .{ e.layer_prefix, ex });
        const dw = try readRawAddr(store, dw_n, .u8, e.hidden, e.intermediate / 2);
        const ds_n = try std.fmt.bufPrint(&nbuf, "{s}.{d}.down_proj.weight_scale", .{ e.layer_prefix, ex });
        const ds = try readRawAddr(store, ds_n, .f8_e4m3, e.hidden, e.intermediate / 16);
        const ds2_n = try std.fmt.bufPrint(&nbuf, "{s}.{d}.down_proj.weight_scale_2", .{ e.layer_prefix, ex });
        const ds2 = try readScalarF32(store, ds2_n);

        descs[ex] = .{
            .gate_w = gw,
            .gate_s = gs,
            .gate_s2 = gs2,
            .up_s2 = us2,
            .up_w = uw,
            .up_s = us,
            .down_w = dw,
            .down_s = ds,
            .down_s2 = ds2,
        };
    }
    const buf = try ctx.alloc(@as(usize, e.experts) * (@sizeOf(ModelOptExpertDesc) / @sizeOf(f32)));
    errdefer buf.deinit();
    try buf.upload(ctx, 0, std.mem.sliceAsBytes(descs));
    return buf;
}

pub fn modelType(a: std.mem.Allocator, config_bytes: []const u8) ![]const u8 {
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, config_bytes, .{});
    if (parsed != .object) return error.InvalidConfig;
    const t = parsed.object.get("model_type") orelse return error.MissingModelType;
    if (t != .string) return error.InvalidConfig;
    return t.string;
}

test "Engine stripeParts, maxStripeParts, and 1M context LsaScratchLayout" {
    try std.testing.expectEqual(@as(u32, 1024), Engine.stripeParts(1_048_576, true));
    try std.testing.expectEqual(@as(u32, 1024), Engine.maxStripeParts(1_048_576, true));
    try std.testing.expectEqual(@as(u32, 513), Engine.stripeParts(524_289, true));
    const lay = Engine.LsaScratchLayout.init(16, 24, 1_048_576, 64, 256, 2048);
    try std.testing.expect(lay.total_bytes > 0);
    try std.testing.expect(lay.score_tiles_x >= 256);
    try std.testing.expectEqual(@as(u32, 321), lay.list_stride);
}

test "Engine d2_gate backoff helpers preserve spins<=16 stress tests and disable on redos or slow streaks" {
    try std.testing.expect(!isSlowGatedToken(1, 1, 0.2, 0.02));
    try std.testing.expect(!shouldDisableD2Gate(1, 16, 10));
    try std.testing.expect(!shouldDisableD2Gate(16, 5, 5));

    try std.testing.expect(!isSlowGatedToken(50_000, 200_000, 0.021, 0.018));
    try std.testing.expect(isSlowGatedToken(100_000, 200_000, 0.018, 0.018));
    try std.testing.expect(isSlowGatedToken(10, 20_000_000, 0.080, 0.020));

    try std.testing.expect(!shouldDisableD2Gate(200_000, 1, 2));
    try std.testing.expect(shouldDisableD2Gate(200_000, 2, 0));
    try std.testing.expect(shouldDisableD2Gate(20_000_000, 0, 3));
}

test "quantGroup supports unquantized, uniform affine, and mixed OptiQ quantization configs" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try std.testing.expectEqual(@as(u32, 0), try quantGroup(a, "{}"));
    try std.testing.expectEqual(@as(u32, 64), try quantGroup(a, "{\"quantization\":{\"group_size\":64,\"bits\":4}}"));
    try std.testing.expectEqual(@as(u32, 64), try quantGroup(a, "{\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}}"));
    try std.testing.expectEqual(@as(u32, 32), try quantGroup(a, "{\"quantization_config\":{\"group_size\":32,\"bits\":4,\"mode\":\"affine\"}}"));
    try std.testing.expectEqual(@as(u32, 0), try quantGroup(a, "{\"quantization\":{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\"}}"));
    try std.testing.expectEqual(@as(u32, 64), try quantGroup(a,
        \\{"quantization":{"group_size":16,"bits":4,"mode":"nvfp4","model.language_model.embed_tokens":{"bits":8,"group_size":64,"mode":"affine"}}}
    ));
}

test "forwardD1Prefix + forwardD1Delta matches uncached forwardD1" {
    if (@import("builtin").os.tag == .ios or metal.is_cuda) return error.SkipZigTest;
    const c_fs = struct {
        extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
        extern "c" fn unlink([*:0]const u8) c_int;
        extern "c" fn rmdir([*:0]const u8) c_int;
    };

    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const vocab: u32 = 16;
    const H: u32 = 8;
    const heads: u32 = 2;
    const kv_heads: u32 = 1;
    const dim: u32 = 4;
    const taps: u32 = 3;
    const slide_window: u32 = 4;

    var p: ir.Program = .{
        .arena = std.heap.ArenaAllocator.init(gpa),
        .meta = undefined,
        .weights = &.{},
        .states = &.{},
        .tables = &.{},
        .ops = &.{},
        .head_start = 25,
        .traces = &.{},
        .tokens = .{ .state = 0, .width = 1 },
        .logits = .{ .state = 15, .width = vocab },
        .next = .{ .state = 15, .width = 1 },
    };
    defer p.deinit();
    const pa = p.arena.allocator();

    p.meta = .{
        .model_type = "lfm3_vl",
        .vocab = vocab,
        .eos = try pa.dupe(u32, &.{15}),
        .max_context = 32,
    };
    p.states = try pa.dupe(ir.State, &.{
        .{ .name = "tok", .kind = .tokens, .width = 1 },
        .{ .name = "h", .kind = .scratch, .width = H },
        .{ .name = "n1", .kind = .scratch, .width = H },
        .{ .name = "ring", .kind = .ring, .width = H, .horizon = taps },
        .{ .name = "cv", .kind = .scratch, .width = H },
        .{ .name = "h2", .kind = .scratch, .width = H },
        .{ .name = "n2", .kind = .scratch, .width = H },
        .{ .name = "q", .kind = .scratch, .width = H },
        .{ .name = "k", .kind = .scratch, .width = dim },
        .{ .name = "v", .kind = .scratch, .width = dim },
        .{ .name = "kcache", .kind = .sequence, .width = dim },
        .{ .name = "vcache", .kind = .sequence, .width = dim },
        .{ .name = "ao", .kind = .scratch, .width = H },
        .{ .name = "h3", .kind = .scratch, .width = H },
        .{ .name = "nf", .kind = .scratch, .width = H },
        .{ .name = "logits", .kind = .scratch, .width = vocab },
        .{ .name = "pos", .kind = .position, .width = 1 },
        .{ .name = "n3", .kind = .scratch, .width = H },
        .{ .name = "skcache", .kind = .ring, .width = dim, .horizon = slide_window - 1 },
        .{ .name = "svcache", .kind = .ring, .width = dim, .horizon = slide_window - 1 },
        .{ .name = "sao", .kind = .scratch, .width = H },
        .{ .name = "h4", .kind = .scratch, .width = H },
    });
    const w_specs = [_]ir.Weight{
        .{ .name = "embed.weight", .shape = try pa.dupe(usize, &.{ vocab, H }) },
        .{ .name = "n1.weight", .shape = try pa.dupe(usize, &.{H}) },
        .{ .name = "conv.weight", .shape = try pa.dupe(usize, &.{ H, taps }) },
        .{ .name = "n2.weight", .shape = try pa.dupe(usize, &.{H}) },
        .{ .name = "q.weight", .shape = try pa.dupe(usize, &.{ H, H }) },
        .{ .name = "k.weight", .shape = try pa.dupe(usize, &.{ dim, H }) },
        .{ .name = "v.weight", .shape = try pa.dupe(usize, &.{ dim, H }) },
        .{ .name = "nf.weight", .shape = try pa.dupe(usize, &.{H}) },
        .{ .name = "sn3.weight", .shape = try pa.dupe(usize, &.{H}) },
        .{ .name = "sq.weight", .shape = try pa.dupe(usize, &.{ H, H }) },
        .{ .name = "sk.weight", .shape = try pa.dupe(usize, &.{ dim, H }) },
        .{ .name = "sv.weight", .shape = try pa.dupe(usize, &.{ dim, H }) },
    };
    p.weights = try pa.dupe(ir.Weight, &w_specs);
    const freqs = try pa.dupe(f32, &.{ 1.0, 0.25 });
    p.tables = try pa.dupe([]const f32, &.{freqs});
    p.traces = try pa.dupe(ir.Trace, &.{.{ .after_op = 0, .view = .{ .state = 1, .width = H } }});
    p.ops = try pa.dupe(ir.Op, &.{
        .{ .embed = .{ .table = 0, .tokens = .{ .state = 0, .width = 1 }, .out = .{ .state = 1, .width = H } } },
        .{ .rmsnorm = .{ .x = .{ .state = 1, .width = H }, .weight = 1, .out = .{ .state = 2, .width = H }, .group = H, .eps = 1e-5 } },
        .{ .store = .{ .src = .{ .state = 2, .width = H }, .dst = 3 } },
        .{ .conv = .{ .src = 3, .weight = 2, .out = .{ .state = 4, .width = H }, .taps = taps, .dilation = 1 } },
        .{ .binary = .{ .kind = .add, .a = .{ .state = 1, .width = H }, .b = .{ .state = 4, .width = H }, .out = .{ .state = 5, .width = H } } },
        .{ .rmsnorm = .{ .x = .{ .state = 5, .width = H }, .weight = 3, .out = .{ .state = 6, .width = H }, .group = H, .eps = 1e-5 } },
        .{ .linear = .{ .w = 4, .x = .{ .state = 6, .width = H }, .out = .{ .state = 7, .width = H } } },
        .{ .linear = .{ .w = 5, .x = .{ .state = 6, .width = H }, .out = .{ .state = 8, .width = dim } } },
        .{ .linear = .{ .w = 6, .x = .{ .state = 6, .width = H }, .out = .{ .state = 9, .width = dim } } },
        .{ .rope = .{ .x = .{ .state = 7, .width = H }, .heads = heads, .dim = dim, .rot = dim, .freqs = 0 } },
        .{ .rope = .{ .x = .{ .state = 8, .width = dim }, .heads = kv_heads, .dim = dim, .rot = dim, .freqs = 0 } },
        .{ .store = .{ .src = .{ .state = 8, .width = dim }, .dst = 10 } },
        .{ .store = .{ .src = .{ .state = 9, .width = dim }, .dst = 11 } },
        .{ .attention = .{ .q = .{ .state = 7, .width = H }, .keys = 10, .values = 11, .out = .{ .state = 12, .width = H }, .heads = heads, .kv_heads = kv_heads, .dim = dim, .window = 0, .scale = 0.5 } },
        .{ .binary = .{ .kind = .add, .a = .{ .state = 5, .width = H }, .b = .{ .state = 12, .width = H }, .out = .{ .state = 13, .width = H } } },
        .{ .rmsnorm = .{ .x = .{ .state = 13, .width = H }, .weight = 8, .out = .{ .state = 17, .width = H }, .group = H, .eps = 1e-5 } },
        .{ .linear = .{ .w = 9, .x = .{ .state = 17, .width = H }, .out = .{ .state = 7, .width = H } } },
        .{ .linear = .{ .w = 10, .x = .{ .state = 17, .width = H }, .out = .{ .state = 8, .width = dim } } },
        .{ .linear = .{ .w = 11, .x = .{ .state = 17, .width = H }, .out = .{ .state = 9, .width = dim } } },
        .{ .rope = .{ .x = .{ .state = 7, .width = H }, .heads = heads, .dim = dim, .rot = dim, .freqs = 0 } },
        .{ .rope = .{ .x = .{ .state = 8, .width = dim }, .heads = kv_heads, .dim = dim, .rot = dim, .freqs = 0 } },
        .{ .store = .{ .src = .{ .state = 8, .width = dim }, .dst = 18 } },
        .{ .store = .{ .src = .{ .state = 9, .width = dim }, .dst = 19 } },
        .{ .attention = .{ .q = .{ .state = 7, .width = H }, .keys = 18, .values = 19, .out = .{ .state = 20, .width = H }, .heads = heads, .kv_heads = kv_heads, .dim = dim, .window = slide_window, .scale = 0.5 } },
        .{ .binary = .{ .kind = .add, .a = .{ .state = 13, .width = H }, .b = .{ .state = 20, .width = H }, .out = .{ .state = 21, .width = H } } },
        .{ .rmsnorm = .{ .x = .{ .state = 21, .width = H }, .weight = 7, .out = .{ .state = 14, .width = H }, .group = H, .eps = 1e-5 } },
        .{ .linear = .{ .w = 0, .x = .{ .state = 14, .width = H }, .out = .{ .state = 15, .width = vocab } } },
    });

    // Write minimal contiguous F32 safetensors shard to a temp dir.
    var hdr: std.ArrayList(u8) = .empty;
    var data: std.ArrayList(u8) = .empty;
    try hdr.append(a, '{');
    for (p.weights, 0..) |w, wi| {
        var count: usize = 1;
        for (w.shape) |d| count *= d;
        const off = data.items.len;
        const out = try data.addManyAsSlice(a, count * 4);
        const is_norm = std.mem.endsWith(u8, w.name, "n1.weight") or
            std.mem.endsWith(u8, w.name, "n2.weight") or
            std.mem.endsWith(u8, w.name, "n3.weight") or
            std.mem.endsWith(u8, w.name, "nf.weight");
        for (0..count) |j| {
            const varied = @as(f32, @floatFromInt(@as(i32, @intCast((j * 13 + wi * 17 + 5) % 19)) - 9)) / 32.0;
            const val: f32 = if (is_norm) 1.0 + varied else varied;
            std.mem.writeInt(u32, out[j * 4 ..][0..4], @bitCast(val), .little);
        }
        try hdr.appendSlice(a, try std.fmt.allocPrint(a, "{s}\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{ if (wi == 0) "" else ",", w.name }));
        for (w.shape, 0..) |d, di| try hdr.appendSlice(a, try std.fmt.allocPrint(a, "{s}{d}", .{ if (di == 0) "" else ",", d }));
        try hdr.appendSlice(a, try std.fmt.allocPrint(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, data.items.len }));
    }
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr.items.len, .little);

    var tmp = "/tmp/nano-d1-prefix-XXXXXX".*;
    const dir = std.mem.span(c_fs.mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = c_fs.rmdir(dir);
    const path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = c_fs.unlink(path);
    try io.writeFile(a, path, try std.mem.concat(a, u8, &.{ &len_le, hdr.items, data.items }));

    const ctx = try gpu.open();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();
    var eng = try Engine.init(gpa, &p, ctx, &store, .{ .batch = 16 }, 32);
    defer eng.deinit();
    try std.testing.expect(eng.supportsD1Prefix());

    const prefix = [_]u32{ 1, 3, 5, 7, 2, 4 };
    const delta1 = [_]u32{ 6, 8, 9, 10 };
    const delta2 = [_]u32{ 11, 4, 12, 3, 1 };
    const full1 = prefix ++ delta1;
    const full2 = prefix ++ delta2;

    const c1_pos = [_]u32{ 7, 9 };
    const c1_ids = [_]u32{ 2, 5, 13, 0, 7 };
    const c1_off = [_]u32{ 0, 3 };
    const c1_cnt = [_]u32{ 3, 2 };
    const p1_pos = [_]u32{ 6, 9 };

    const c2_pos = [_]u32{ 6, 10 };
    const c2_ids = [_]u32{ 1, 4, 8, 14 };
    const c2_off = [_]u32{ 0, 2 };
    const c2_cnt = [_]u32{ 2, 2 };
    const p2_pos = [_]u32{ 8, 10 };

    for ([_]u32{ @intCast(prefix.len), 0 }) |mode_state_len| {
        var snap = try eng.forwardD1Prefix(&prefix, mode_state_len, 16, null, true);
        defer snap.deinit();
        try std.testing.expectEqual(@as(usize, 3), snap.rings.len);

        var c1_cached: [c1_ids.len]f32 = undefined;
        var p1_cached: [p1_pos.len * prefix.len]f32 = undefined;
        try eng.forwardD1Delta(&snap, &delta1, &c1_pos, &c1_ids, &c1_off, &c1_cnt, &p1_pos, @intCast(prefix.len), &c1_cached, &p1_cached);

        var c2_cached: [c2_ids.len]f32 = undefined;
        var p2_cached: [p2_pos.len * prefix.len]f32 = undefined;
        try eng.forwardD1Delta(&snap, &delta2, &c2_pos, &c2_ids, &c2_off, &c2_cnt, &p2_pos, @intCast(prefix.len), &c2_cached, &p2_cached);

        var c1_ref: [c1_ids.len]f32 = undefined;
        var p1_ref: [p1_pos.len * prefix.len]f32 = undefined;
        try eng.forwardD1(&full1, .{ .state_len = mode_state_len, .question_ids = null }, null, &c1_pos, &c1_ids, &c1_off, &c1_cnt, &p1_pos, @intCast(prefix.len), &c1_ref, &p1_ref);

        try std.testing.expectError(
            error.StaleD1PrefixSnapshot,
            eng.forwardD1Delta(&snap, &delta1, &c1_pos, &c1_ids, &c1_off, &c1_cnt, &p1_pos, @intCast(prefix.len), &c1_cached, &p1_cached),
        );

        var c2_ref: [c2_ids.len]f32 = undefined;
        var p2_ref: [p2_pos.len * prefix.len]f32 = undefined;
        try eng.forwardD1(&full2, .{ .state_len = mode_state_len, .question_ids = null }, null, &c2_pos, &c2_ids, &c2_off, &c2_cnt, &p2_pos, @intCast(prefix.len), &c2_ref, &p2_ref);

        for (c1_ref, c1_cached) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-3);
        for (p1_ref, p1_cached) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-3);
        for (c2_ref, c2_cached) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-3);
        for (p2_ref, p2_cached) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-3);
    }
}
