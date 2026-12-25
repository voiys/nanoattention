//! Strict safetensors mmap loader supporting single-file and sharded checkpoints,
//! weight-only FP8 linear bindings, diffusers split-QKV fusion, and diffusers VAE key rewriting.
//!
//! Safety contract: callers must finish all GPU work (`ctx.finish()`) before calling
//! `Store.deinit()` or `OwnedTensor.deinit()`.
const std = @import("std");
const weights_pkg = @import("weights");
pub const metal = weights_pkg.metal;
pub const st = weights_pkg.st;

extern fn fm_is_metal4(*anyopaque) c_int;

inline fn isMetal4(ctx: metal.Context) bool {
    return fm_is_metal4(ctx.handle) != 0;
}

pub const TensorRef = struct {
    buffer: metal.Buffer,
    host_bytes: []const u8,
    offset: usize,
    len: usize,
    dtype: st.DType,
    shape: []const usize,

    pub fn sliceBytes(self: TensorRef) []const u8 {
        return self.host_bytes[self.offset..][0..self.len];
    }

    pub fn rank(self: TensorRef) usize {
        return self.shape.len;
    }

    pub fn dim(self: TensorRef, i: usize) usize {
        return self.shape[i];
    }

    pub fn numElems(self: TensorRef) usize {
        var n: usize = 1;
        for (self.shape) |d| n *= d;
        return n;
    }
};

pub const OwnedTensor = struct {
    buffer: metal.Buffer,
    shape_buf: [4]usize = .{ 0, 0, 0, 0 },
    rank_val: usize = 0,
    dtype: st.DType,

    /// Borrows `self.shape_buf`; keep `OwnedTensor` alive while using the returned `TensorRef`.
    pub fn ref(self: *const OwnedTensor) TensorRef {
        return .{
            .buffer = self.buffer,
            .host_bytes = self.buffer.structs(u8),
            .offset = 0,
            .len = self.buffer.len,
            .dtype = self.dtype,
            .shape = self.shape_buf[0..self.rank_val],
        };
    }

    /// Caller must ensure all GPU work referencing this tensor has finished.
    pub fn deinit(self: *OwnedTensor) void {
        self.buffer.deinit();
        self.* = undefined;
    }
};

pub const LinearWeight = struct {
    w: TensorRef,
    scale: ?TensorRef = null,
    bias: ?TensorRef = null,

    pub fn isFp8(self: LinearWeight) bool {
        return self.w.dtype == .f8_e4m3;
    }

    pub fn outFeatures(self: LinearWeight) u32 {
        return @intCast(self.w.shape[0]);
    }

    pub fn inFeatures(self: LinearWeight) u32 {
        return @intCast(self.w.shape[1]);
    }
};

const Shard = struct {
    mapping: metal.Mapping,
    buffer: metal.Buffer,
    header: st.Header,

    fn deinit(self: *Shard) void {
        self.header.deinit();
        self.buffer.deinit();
        self.mapping.deinit();
    }
};

const TensorLoc = struct {
    shard_idx: usize,
    tensor: st.Tensor,
};

pub const Store = struct {
    allocator: std.mem.Allocator,
    shards: std.ArrayList(Shard) = .empty,
    index: std.StringHashMapUnmanaged(TensorLoc) = .empty,
    total_bytes: usize = 0,

    pub fn openFile(gpa: std.mem.Allocator, ctx: metal.Context, path: []const u8) !Store {
        var self: Store = .{ .allocator = gpa };
        errdefer self.deinit();
        _ = try self.addShard(ctx, path);
        return self;
    }

    pub fn openIndexedOrSingle(
        gpa: std.mem.Allocator,
        ctx: metal.Context,
        dir: []const u8,
        index_name: []const u8,
        fallback_single_name: []const u8,
    ) !Store {
        const index_path = try std.fs.path.join(gpa, &.{ dir, index_name });
        defer gpa.free(index_path);

        const exists = try fileExists(gpa, index_path);
        if (!exists) {
            const single_path = try std.fs.path.join(gpa, &.{ dir, fallback_single_name });
            defer gpa.free(single_path);
            return openFile(gpa, ctx, single_path);
        }

        const index_map = try metal.Mapping.open(gpa, index_path);
        defer index_map.deinit();

        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, index_map.bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidWeightIndex;
        const weight_map = parsed.value.object.get("weight_map") orelse return error.InvalidWeightIndex;
        if (weight_map != .object or weight_map.object.count() == 0) return error.InvalidWeightIndex;

        var self: Store = .{ .allocator = gpa };
        errdefer self.deinit();

        var shard_names: std.StringHashMapUnmanaged(usize) = .empty;
        defer shard_names.deinit(gpa);

        var iter = weight_map.object.iterator();
        while (iter.next()) |entry| {
            if (entry.value_ptr.* != .string) return error.InvalidWeightIndex;
            const shard_name = entry.value_ptr.string;
            if (!isSafeShardName(shard_name)) return error.UnsafeShardPath;

            const gop = try shard_names.getOrPut(gpa, shard_name);
            if (!gop.found_existing) {
                const shard_path = try std.fs.path.join(gpa, &.{ dir, shard_name });
                defer gpa.free(shard_path);
                gop.value_ptr.* = try self.addShard(ctx, shard_path);
            }
            const shard_idx = gop.value_ptr.*;
            if (self.shards.items[shard_idx].header.get(entry.key_ptr.*) == null) {
                std.debug.print("Weight index references missing tensor '{s}' in shard '{s}'\n", .{ entry.key_ptr.*, shard_name });
                return error.IndexTensorMissing;
            }
        }
        return self;
    }

    fn addShard(self: *Store, ctx: metal.Context, path: []const u8) !usize {
        const mapping = try metal.Mapping.open(self.allocator, path);
        errdefer mapping.deinit();
        var header = try st.Header.parse(self.allocator, mapping.bytes);
        errdefer header.deinit();
        const buffer = try ctx.wrap(mapping);
        errdefer buffer.deinit();

        const shard_idx = self.shards.items.len;
        try self.shards.append(self.allocator, .{
            .mapping = mapping,
            .buffer = buffer,
            .header = header,
        });
        errdefer _ = self.shards.pop();

        // Keys live inside `shard.header` until `Store.deinit()`.
        var it = self.shards.items[shard_idx].header.tensors.iterator();
        while (it.next()) |entry| {
            const gop = try self.index.getOrPut(self.allocator, entry.key_ptr.*);
            if (gop.found_existing) {
                std.debug.print("Duplicate tensor across shards: {s}\n", .{entry.key_ptr.*});
                return error.DuplicateWeight;
            }
            gop.value_ptr.* = .{ .shard_idx = shard_idx, .tensor = entry.value_ptr.* };
        }
        self.total_bytes += mapping.bytes.len;
        return shard_idx;
    }

    pub fn resident(self: *const Store, ctx: metal.Context) !void {
        if (isMetal4(ctx)) return;
        for (self.shards.items) |shard| try ctx.resident(shard.buffer);
    }

    /// Releases GPU buffers before unmapping backing files. Caller must finish GPU work first.
    pub fn deinit(self: *Store) void {
        self.index.deinit(self.allocator);
        for (self.shards.items) |*shard| shard.deinit();
        self.shards.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn get(self: *const Store, name: []const u8) ?TensorRef {
        const loc = self.index.get(name) orelse return null;
        const shard = &self.shards.items[loc.shard_idx];
        return .{
            .buffer = shard.buffer,
            .host_bytes = shard.mapping.bytes,
            .offset = loc.tensor.offset,
            .len = loc.tensor.len,
            .dtype = loc.tensor.dtype,
            .shape = loc.tensor.shape,
        };
    }

    pub fn require(self: *const Store, name: []const u8) !TensorRef {
        return self.get(name) orelse {
            std.debug.print("Missing checkpoint tensor: {s}\n", .{name});
            return error.MissingWeight;
        };
    }
};

pub fn isSafeShardName(name: []const u8) bool {
    return name.len > 0 and
        std.mem.indexOfAny(u8, name, "/\\") == null and
        std.mem.indexOfScalar(u8, name, 0) == null and
        !std.mem.eql(u8, name, ".") and
        !std.mem.eql(u8, name, "..");
}

fn fileExists(gpa: std.mem.Allocator, path: []const u8) !bool {
    const z = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(z);
    const rc = std.c.access(z, 0);
    if (rc == 0) return true;
    const err = std.c.errno(rc);
    if (err == .NOENT) return false;
    return error.IndexAccessFailed;
}

/// Resolves `<key_prefix>.weight` plus optional `.weight_scale` (FP8) and `.bias`.
pub fn resolveLinear(store: *const Store, key_prefix: []const u8) !?LinearWeight {
    var key_buf: [512]u8 = undefined;
    const w_key = std.fmt.bufPrint(&key_buf, "{s}.weight", .{key_prefix}) catch return error.KeyTooLong;
    const w = store.get(w_key) orelse return null;
    if (w.shape.len != 2) return error.WeightShapeMismatch;

    const s_key = std.fmt.bufPrint(&key_buf, "{s}.weight_scale", .{key_prefix}) catch return error.KeyTooLong;
    const scale = store.get(s_key);

    const b_key = std.fmt.bufPrint(&key_buf, "{s}.bias", .{key_prefix}) catch return error.KeyTooLong;
    const bias = store.get(b_key);

    if (w.dtype == .f8_e4m3) {
        const s = scale orelse return error.MissingWeightScale;
        if (s.dtype != .f32) return error.WeightDTypeMismatch;
        const ok_shape = (s.shape.len == 1 and s.shape[0] == w.shape[0]) or
            (s.shape.len == 2 and s.shape[0] == w.shape[0] and s.shape[1] == 1);
        if (!ok_shape) return error.WeightShapeMismatch;
    } else if (w.dtype.isFloat()) {
        if (scale != null) return error.UnexpectedWeightScale;
    } else {
        return error.WeightDTypeMismatch;
    }

    if (bias) |b| {
        if (!b.dtype.isFloat()) return error.WeightDTypeMismatch;
        if (b.shape.len != 1 or b.shape[0] != w.shape[0]) return error.WeightShapeMismatch;
    }

    return .{ .w = w, .scale = scale, .bias = bias };
}

/// Fuses diffusers split `to_q`, `to_k`, `to_v` weights along dim 0 into a single GPU buffer `[q; k; v]`.
/// Returns `null` if none of the three keys exist. Fails on partial presence or FP8 weights.
pub fn fuseDiffusersQkv(
    allocator: std.mem.Allocator,
    ctx: metal.Context,
    store: *const Store,
    to_q: []const u8,
    to_k: []const u8,
    to_v: []const u8,
) !?OwnedTensor {
    _ = allocator;
    const q_opt = store.get(to_q);
    const k_opt = store.get(to_k);
    const v_opt = store.get(to_v);
    if (q_opt == null and k_opt == null and v_opt == null) return null;
    const q = q_opt orelse return error.IncompleteSplitQkv;
    const k = k_opt orelse return error.IncompleteSplitQkv;
    const v = v_opt orelse return error.IncompleteSplitQkv;

    if (q.dtype == .f8_e4m3 or k.dtype == .f8_e4m3 or v.dtype == .f8_e4m3) {
        return error.SplitFp8QkvUnsupported;
    }
    if (!q.dtype.isFloat() or k.dtype != q.dtype or v.dtype != q.dtype) {
        return error.WeightDTypeMismatch;
    }
    if (q.shape.len != 2 or k.shape.len != 2 or v.shape.len != 2) {
        return error.WeightShapeMismatch;
    }
    if (k.shape[1] != q.shape[1] or v.shape[1] != q.shape[1]) {
        return error.WeightShapeMismatch;
    }

    const total_rows = std.math.add(usize, std.math.add(usize, q.shape[0], k.shape[0]) catch return error.ShapeOverflow, v.shape[0]) catch return error.ShapeOverflow;
    const total_bytes = std.math.add(usize, std.math.add(usize, q.len, k.len) catch return error.ShapeOverflow, v.len) catch return error.ShapeOverflow;

    const buffer = try ctx.allocBytes(total_bytes);
    errdefer buffer.deinit();
    const dst = buffer.structs(u8);
    @memcpy(dst[0..q.len], q.sliceBytes());
    @memcpy(dst[q.len..][0..k.len], k.sliceBytes());
    @memcpy(dst[q.len + k.len ..][0..v.len], v.sliceBytes());
    if (!isMetal4(ctx)) try ctx.resident(buffer);

    return .{
        .buffer = buffer,
        .shape_buf = .{ total_rows, q.shape[1], 0, 0 },
        .rank_val = 2,
        .dtype = q.dtype,
    };
}

/// True when a rewritten diffusers mid-attention weight is stored as 2D `[out, in]`
/// and should be interpreted as 4D `[out, in, 1, 1]`.
pub fn isMidAttn2dWeight(dst_key: []const u8, shape: []const usize) bool {
    return std.mem.indexOf(u8, dst_key, ".mid.attn_1.") != null and
        std.mem.endsWith(u8, dst_key, ".weight") and
        shape.len == 2;
}

const num_vae_resolutions: usize = 4;

/// Verbatim port of `_rewrite_diffusers_key` from `ideogram4/autoencoder.py`.
/// Writes the rewritten key into `buf` (or returns a slice of `key` when unchanged).
pub fn rewriteDiffusersVaeKey(buf: []u8, key: []const u8) ?[]const u8 {
    if (std.mem.startsWith(u8, key, "bn.")) return key;
    if (std.mem.startsWith(u8, key, "quant_conv.")) {
        return std.fmt.bufPrint(buf, "encoder.{s}", .{key}) catch null;
    }
    if (std.mem.startsWith(u8, key, "post_quant_conv.")) {
        return std.fmt.bufPrint(buf, "decoder.{s}", .{key}) catch null;
    }
    if (std.mem.eql(u8, key, "encoder.conv_norm_out.weight")) return "encoder.norm_out.weight";
    if (std.mem.eql(u8, key, "encoder.conv_norm_out.bias")) return "encoder.norm_out.bias";
    if (std.mem.eql(u8, key, "decoder.conv_norm_out.weight")) return "decoder.norm_out.weight";
    if (std.mem.eql(u8, key, "decoder.conv_norm_out.bias")) return "decoder.norm_out.bias";

    if (splitSide(key)) |side_rest| {
        const side = side_rest.side;
        const rest0 = side_rest.rest;

        if (std.mem.startsWith(u8, rest0, "mid_block.resnets.")) {
            const p = parseIndexAndDot(rest0["mid_block.resnets.".len..]) orelse return null;
            var tmp: [256]u8 = undefined;
            const replaced = replaceAll(&tmp, p.rest, "conv_shortcut", "nin_shortcut") orelse return null;
            return std.fmt.bufPrint(buf, "{s}.mid.block_{d}.{s}", .{ side, p.idx + 1, replaced }) catch null;
        }
        if (std.mem.startsWith(u8, rest0, "mid_block.attentions.0.")) {
            const tail = rest0["mid_block.attentions.0.".len..];
            if (tail.len == 0) return null;
            var tmp_a: [256]u8 = undefined;
            var tmp_b: [256]u8 = undefined;
            const r1 = replaceAll(&tmp_a, tail, "group_norm.", "norm.") orelse return null;
            const r2 = replaceAll(&tmp_b, r1, "to_q.", "q.") orelse return null;
            const r3 = replaceAll(&tmp_a, r2, "to_k.", "k.") orelse return null;
            const r4 = replaceAll(&tmp_b, r3, "to_v.", "v.") orelse return null;
            const r5 = replaceAll(&tmp_a, r4, "to_out.0.", "proj_out.") orelse return null;
            return std.fmt.bufPrint(buf, "{s}.mid.attn_1.{s}", .{ side, r5 }) catch null;
        }
        if (std.mem.eql(u8, side, "encoder")) {
            if (std.mem.startsWith(u8, rest0, "down_blocks.")) {
                const lvl = parseIndexAndDot(rest0["down_blocks.".len..]) orelse return null;
                if (std.mem.startsWith(u8, lvl.rest, "resnets.")) {
                    const res = parseIndexAndDot(lvl.rest["resnets.".len..]) orelse return null;
                    var tmp: [256]u8 = undefined;
                    const replaced = replaceAll(&tmp, res.rest, "conv_shortcut", "nin_shortcut") orelse return null;
                    return std.fmt.bufPrint(buf, "encoder.down.{d}.block.{d}.{s}", .{ lvl.idx, res.idx, replaced }) catch null;
                }
                if (std.mem.startsWith(u8, lvl.rest, "downsamplers.0.conv.")) {
                    const tail = lvl.rest["downsamplers.0.conv.".len..];
                    if (tail.len == 0) return null;
                    return std.fmt.bufPrint(buf, "encoder.down.{d}.downsample.conv.{s}", .{ lvl.idx, tail }) catch null;
                }
                return null;
            }
        } else {
            if (std.mem.startsWith(u8, rest0, "up_blocks.")) {
                const lvl = parseIndexAndDot(rest0["up_blocks.".len..]) orelse return null;
                if (lvl.idx >= num_vae_resolutions) return null;
                const mapped = num_vae_resolutions - 1 - lvl.idx;
                if (std.mem.startsWith(u8, lvl.rest, "resnets.")) {
                    const res = parseIndexAndDot(lvl.rest["resnets.".len..]) orelse return null;
                    var tmp: [256]u8 = undefined;
                    const replaced = replaceAll(&tmp, res.rest, "conv_shortcut", "nin_shortcut") orelse return null;
                    return std.fmt.bufPrint(buf, "decoder.up.{d}.block.{d}.{s}", .{ mapped, res.idx, replaced }) catch null;
                }
                if (std.mem.startsWith(u8, lvl.rest, "upsamplers.0.conv.")) {
                    const tail = lvl.rest["upsamplers.0.conv.".len..];
                    if (tail.len == 0) return null;
                    return std.fmt.bufPrint(buf, "decoder.up.{d}.upsample.conv.{s}", .{ mapped, tail }) catch null;
                }
                return null;
            }
        }
    }

    if (std.mem.startsWith(u8, key, "encoder.conv_in.") or
        std.mem.startsWith(u8, key, "encoder.conv_out.") or
        std.mem.startsWith(u8, key, "decoder.conv_in.") or
        std.mem.startsWith(u8, key, "decoder.conv_out."))
    {
        return key;
    }
    return null;
}

const SideRest = struct { side: []const u8, rest: []const u8 };
fn splitSide(key: []const u8) ?SideRest {
    if (std.mem.startsWith(u8, key, "encoder.")) return .{ .side = "encoder", .rest = key["encoder.".len..] };
    if (std.mem.startsWith(u8, key, "decoder.")) return .{ .side = "decoder", .rest = key["decoder.".len..] };
    return null;
}

const IndexAndRest = struct { idx: usize, rest: []const u8 };
fn parseIndexAndDot(s: []const u8) ?IndexAndRest {
    const dot = std.mem.indexOfScalar(u8, s, '.') orelse return null;
    if (dot == 0 or dot + 1 >= s.len) return null;
    for (s[0..dot]) |c| if (c < '0' or c > '9') return null;
    const idx = std.fmt.parseInt(usize, s[0..dot], 10) catch return null;
    return .{ .idx = idx, .rest = s[dot + 1 ..] };
}

fn replaceAll(dst: []u8, src: []const u8, needle: []const u8, repl: []const u8) ?[]const u8 {
    var i: usize = 0;
    var o: usize = 0;
    while (i < src.len) {
        if (i + needle.len <= src.len and std.mem.eql(u8, src[i..][0..needle.len], needle)) {
            if (o + repl.len > dst.len) return null;
            @memcpy(dst[o..][0..repl.len], repl);
            o += repl.len;
            i += needle.len;
        } else {
            if (o + 1 > dst.len) return null;
            dst[o] = src[i];
            o += 1;
            i += 1;
        }
    }
    return dst[0..o];
}
