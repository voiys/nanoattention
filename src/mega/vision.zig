//! Unified vision encoder interface dispatching Inkling 2, Qwen4, and LFM3-VL Vision.
const std = @import("std");
const gpu = @import("gpu.zig");
const exec = @import("exec.zig");
const weights = @import("weights");
const metal = weights.metal;
const inkling = @import("inkling_vision.zig");
const qwen4 = @import("qwen4_vision.zig");
const lfm3 = @import("lfm3_vision.zig");
const Allocator = std.mem.Allocator;

pub const ImageInput = inkling.ImageInput;
pub const default_max_image_tokens = inkling.default_max_image_tokens;
pub const hasVisionConfig = inkling.hasVisionConfig;
pub const decodeImageBytes = inkling.decodeImageBytes;
pub const decodeImageFile = inkling.decodeImageFile;

pub const EncodedBatch = struct {
    buffer: metal.Buffer,
    counts: []u32,
    grids: [][2]u32,
    total_tokens: u32,
    width: u32,
    image_token_id: u32,
    uses_mrope: bool,

    pub fn deinit(self: *EncodedBatch, gpa: Allocator) void {
        self.buffer.deinit();
        gpa.free(self.counts);
        gpa.free(self.grids);
    }

    pub fn openStream(self: *const EncodedBatch, gpa: Allocator, ctx: metal.Context, batch: u32) !exec.VisionStream {
        if (self.uses_mrope) {
            return exec.VisionStream.initWithGrids(gpa, ctx, batch, self.buffer, self.width, self.total_tokens, self.image_token_id, self.grids);
        }
        return exec.VisionStream.init(ctx, batch, self.buffer, self.width, self.total_tokens, self.image_token_id);
    }
};

pub const VisionEncoder = union(enum) {
    inkling: inkling.VisionEncoder,
    qwen4: qwen4.VisionEncoder,
    lfm3: lfm3.VisionEncoder,

    pub fn init(gpa: Allocator, ctx: metal.Context, store: *const weights.Store, config_bytes: []const u8) !VisionEncoder {
        if (qwen4.VisionEncoder.init(gpa, ctx, store, config_bytes)) |q| {
            return .{ .qwen4 = q };
        } else |err| switch (err) {
            error.UnsupportedVisionModelType => {},
            else => return err,
        }
        if (lfm3.VisionEncoder.init(gpa, ctx, store, config_bytes)) |l| {
            return .{ .lfm3 = l };
        } else |err| switch (err) {
            error.UnsupportedVisionModelType => {},
            else => return err,
        }
        return .{ .inkling = try inkling.VisionEncoder.init(gpa, ctx, store, config_bytes) };
    }

    pub fn deinit(self: *VisionEncoder) void {
        switch (self.*) {
            inline else => |*e| e.deinit(),
        }
    }

    pub fn imageTokenId(self: *const VisionEncoder) u32 {
        return switch (self.*) {
            .inkling => inkling.image_token_id,
            .qwen4 => |q| q.cfg.image_token_id,
            .lfm3 => |e| e.cfg.image_token_id,
        };
    }

    pub fn usesMrope(self: *const VisionEncoder) bool {
        return self.* == .qwen4;
    }

    pub fn modelTypeName(self: *const VisionEncoder) []const u8 {
        return switch (self.*) {
            .inkling => "inkling2_vision",
            .qwen4 => "qwen4_moe_vision",
            .lfm3 => "lfm3_vl_vision",
        };
    }

    pub fn numLayers(self: *const VisionEncoder) u32 {
        return switch (self.*) {
            .inkling => |e| e.cfg.num_hidden_layers,
            .qwen4 => |e| e.cfg.depth,
            .lfm3 => |e| e.cfg.num_hidden_layers,
        };
    }

    pub fn hiddenSize(self: *const VisionEncoder) u32 {
        return switch (self.*) {
            .inkling => |e| e.cfg.hidden_size,
            .qwen4 => |e| e.cfg.hidden_size,
            .lfm3 => |e| e.cfg.hidden_size,
        };
    }

    pub fn numHeads(self: *const VisionEncoder) u32 {
        return switch (self.*) {
            .inkling => |e| e.cfg.num_attention_heads,
            .qwen4 => |e| e.cfg.num_heads,
            .lfm3 => |e| e.cfg.num_attention_heads,
        };
    }

    pub fn patchSize(self: *const VisionEncoder) u32 {
        return switch (self.*) {
            .inkling => |e| e.cfg.native_patch_size,
            .qwen4 => |e| e.cfg.patch_size,
            .lfm3 => |e| e.cfg.patch_size,
        };
    }

    pub fn mergeSize(self: *const VisionEncoder) u32 {
        return switch (self.*) {
            .inkling => |e| e.cfg.adapter_merge_size,
            .qwen4 => |e| e.cfg.spatial_merge_size,
            .lfm3 => |e| e.cfg.spatial_merge_size,
        };
    }

    pub fn textHiddenSize(self: *const VisionEncoder) u32 {
        return switch (self.*) {
            .inkling => |e| e.cfg.text_hidden_size,
            .qwen4 => |e| e.cfg.out_hidden_size,
            .lfm3 => |e| e.cfg.text_hidden_size,
        };
    }

    pub fn encodeInputs(self: *const VisionEncoder, a: Allocator, inputs: []const ImageInput, max_image_tokens: u32) !EncodedBatch {
        if (inputs.len == 0) return error.NoImages;
        return switch (self.*) {
            .inkling => |*e| blk: {
                const ib = try e.encodeInputs(a, inputs, max_image_tokens);
                const empty_grids = try e.gpa.alloc([2]u32, 0);
                break :blk .{
                    .buffer = ib.buffer,
                    .counts = ib.counts,
                    .grids = empty_grids,
                    .total_tokens = ib.total_tokens,
                    .width = ib.width,
                    .image_token_id = inkling.image_token_id,
                    .uses_mrope = false,
                };
            },
            .qwen4 => |*e| blk: {
                const qb = try e.encodeInputs(a, inputs, max_image_tokens);
                break :blk .{
                    .buffer = qb.buffer,
                    .counts = qb.counts,
                    .grids = qb.grids,
                    .total_tokens = qb.total_tokens,
                    .width = qb.width,
                    .image_token_id = e.cfg.image_token_id,
                    .uses_mrope = true,
                };
            },
            .lfm3 => |*e| blk: {
                var lb = try e.encodeInputs(a, inputs, max_image_tokens);
                errdefer lb.deinit(e.gpa);
                const empty_grids = try e.gpa.alloc([2]u32, 0);
                e.gpa.free(lb.grids);
                break :blk .{
                    .buffer = lb.buffer,
                    .counts = lb.counts,
                    .grids = empty_grids,
                    .total_tokens = lb.total_tokens,
                    .width = lb.width,
                    .image_token_id = e.cfg.image_token_id,
                    .uses_mrope = false,
                };
            },
        };
    }

    pub fn encodeFiles(self: *const VisionEncoder, a: Allocator, paths: []const []const u8, max_image_tokens: u32) !EncodedBatch {
        const inputs = try a.alloc(ImageInput, paths.len);
        defer a.free(inputs);
        for (paths, 0..) |p, i| inputs[i] = .{ .source = p };
        return self.encodeInputs(a, inputs, max_image_tokens);
    }
};
