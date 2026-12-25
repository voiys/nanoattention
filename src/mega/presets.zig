//! Embedded engine knob presets and per-architecture defaults.
const std = @import("std");
const builtin = @import("builtin");
const Knobs = @import("knobs.zig").Knobs;
const metal = @import("weights").metal;

pub const exact = @embedFile("presets/exact.json");
pub const mlx_prefill = @embedFile("presets/mlx-prefill.json");
pub const inkling = @embedFile("presets/inkling.json");
pub const inkling_cuda = if (metal.is_cuda) @embedFile("presets/inkling-cuda.json") else inkling;
pub const qwen4 = @embedFile("presets/qwen4.json");
pub const qwen4_cuda = if (metal.is_cuda) @embedFile("presets/qwen4-cuda.json") else qwen4;
pub const qwen38 = @embedFile("presets/qwen38.json");
pub const nanbeige = @embedFile("presets/nanbeige.json");
pub const lfm3 = @embedFile("presets/lfm3.json");
pub const lfm_ios = @embedFile("presets/lfm-ios.json");
pub const reference = "{}";

pub fn byName(name: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, name, "reference")) return reference;
    if (std.mem.eql(u8, name, "exact")) return exact;
    if (std.mem.eql(u8, name, "mlx-prefill")) return mlx_prefill;
    if (std.mem.eql(u8, name, "inkling")) return if (metal.is_cuda) inkling_cuda else inkling;
    if (std.mem.eql(u8, name, "qwen4")) return if (metal.is_cuda) qwen4_cuda else qwen4;
    if (std.mem.eql(u8, name, "qwen38")) return qwen38;
    if (std.mem.eql(u8, name, "nanbeige")) return nanbeige;
    if (std.mem.eql(u8, name, "lfm3")) return lfm3;
    if (std.mem.eql(u8, name, "lfm-ios")) return lfm_ios;
    return null;
}

pub fn defaultNameForModel(model_type: []const u8) []const u8 {
    if (std.mem.eql(u8, model_type, "inkling2_loop")) return "inkling";
    if (std.mem.eql(u8, model_type, "qwen4_moe") or std.mem.eql(u8, model_type, "qwen4_moe_text")) return "qwen4";
    if (std.mem.eql(u8, model_type, "qwen3_5") or std.mem.eql(u8, model_type, "qwen3_5_text")) return "qwen38";
    if (std.mem.eql(u8, model_type, "nanbeige")) return "nanbeige";
    if (std.mem.eql(u8, model_type, "lfm3") or std.mem.eql(u8, model_type, "lfm3_vl")) {
        return if (builtin.os.tag == .ios) "lfm-ios" else "lfm3";
    }
    if (std.mem.eql(u8, model_type, "lfm2")) {
        return if (builtin.os.tag == .ios) "lfm-ios" else "exact";
    }
    return "reference";
}

pub fn defaultJsonForModel(model_type: []const u8) []const u8 {
    return byName(defaultNameForModel(model_type)).?;
}

test "all built-in presets parse and validate" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "reference", "exact", "mlx-prefill", "inkling", "qwen4", "qwen38", "nanbeige", "lfm3", "lfm-ios" }) |name| {
        const json = byName(name) orelse return error.MissingPreset;
        _ = try Knobs.parseJson(a, json);
    }
    try std.testing.expect(byName("unknown") == null);
    try std.testing.expectEqualStrings("inkling", defaultNameForModel("inkling2_loop"));
    try std.testing.expectEqualStrings("qwen4", defaultNameForModel("qwen4_moe"));
    try std.testing.expectEqualStrings("qwen4", defaultNameForModel("qwen4_moe_text"));
    try std.testing.expectEqualStrings("qwen38", defaultNameForModel("qwen3_5"));
    try std.testing.expectEqualStrings("qwen38", defaultNameForModel("qwen3_5_text"));
    try std.testing.expectEqualStrings("nanbeige", defaultNameForModel("nanbeige"));
    const expected_lfm3 = if (builtin.os.tag == .ios) "lfm-ios" else "lfm3";
    const expected_lfm2 = if (builtin.os.tag == .ios) "lfm-ios" else "exact";
    try std.testing.expectEqualStrings(expected_lfm3, defaultNameForModel("lfm3"));
    try std.testing.expectEqualStrings(expected_lfm3, defaultNameForModel("lfm3_vl"));
    try std.testing.expectEqualStrings(expected_lfm2, defaultNameForModel("lfm2"));
    try std.testing.expectEqualStrings("reference", defaultNameForModel("unknown"));
}
