//! Generic External Subprocess CLS Backend Adapter (`SubprocessAdapter`).
//!
//! Enables zero-edit CLS O(1) KV-cache integration for standalone model binaries
//! (`nano-glimmer`, `nano-nemochonk`, or any future model via `--backend-cmd <bin>`).
//!
//! Supports two transport modes:
//!
//! 1. Persistent `--cls-serve` pipe worker mode (`Options.use_serve = true`,
//!    auto-enabled for `.glimmer`, `.nemochonk`, and `nano-glimmer`/`nano-nemochonk`):
//!    Spawns one long-lived worker process lazily on first use:
//!      `<backend_bin> --model <model_dir> --cls-serve [--max-seq <M>] [extra_args...]`
//!    Wait for `CLS_SERVE_READY [metal_idle_bytes=...] [warm_live_bytes=...]`, then
//!    exchange line-oriented commands over stdin/stdout pipes with TRUE O(1)
//!    zero-clone KV rollback (`hippo_prefill_calls == 1`, single weight load):
//!      - `TELEMETRY <in_tokens.bin> <out_stats.bin> <chunk_size> <max_seq>`
//!          -> `CLS_TELEMETRY_OK prefill_ms=... [tok_s=...] [peak_metal_bytes=...]`
//!      - `MATERIALIZE <prefix_tokens.bin>`
//!          -> `CLS_MATERIALIZE_OK hippo_pos=... materialize_ms=... saved_bytes=... warm_live_bytes=... metal_current_bytes=...`
//!      - `ROLLBACK`
//!          -> `CLS_ROLLBACK_OK rollback_us=... hippo_pos=...`
//!      - `QUERY <query_tokens.bin> <max_tokens> <out_text.txt>`
//!          -> `CLS_GEN_OK prefill_ms=... decode_ms=... gen_tokens=... decode_tok_s=...`
//!      - `QUIT` (best-effort clean shutdown + bounded waitpid / SIGKILL fallback)
//!
//! 2. Stateless one-shot CLI mode (`Options.use_serve = false`, default for generic
//!    `--backend-cmd <custom_script>`):
//!    Telemetry:
//!      `<backend_bin> <model_dir> --cls-telemetry <in_tokens_u32_le.bin> <out_stats_24b.bin> --chunk <N> [--max-seq <M>]`
//!    Generation:
//!      `<backend_bin> <model_dir> --prompt-tokens-file <in_tokens_u32_le.bin> --max-tokens <N> --raw-output <out_text.txt> [extra_args...]`
const std = @import("std");
const builtin = @import("builtin");
const adapter_mod = @import("../adapter.zig");
const config = @import("../config.zig");
const router_mod = @import("../router.zig");
const io = @import("../../io.zig");
const tokenizer_mod = @import("../../tokenizer.zig");
const metal = @import("weights").metal;

const Allocator = std.mem.Allocator;

extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
extern "c" fn rmdir([*:0]const u8) c_int;
extern "c" fn unlink([*:0]const u8) c_int;
extern "c" fn chmod([*:0]const u8, c_uint) c_int;
extern "c" fn execvp([*:0]const u8, [*:null]const ?[*:0]const u8) c_int;
extern "c" fn usleep(c_uint) c_int;

pub const telemetry_row_wire_bytes: usize = 24;

// ---------------------------------------------------------------------------
// Wire Serialization / Parsing Helpers (LE u32 tokens & 24-byte TelemetryRow)
// ---------------------------------------------------------------------------

pub fn encodeTokensLe(gpa: Allocator, tokens: []const u32) ![]u8 {
    const out = try gpa.alloc(u8, try std.math.mul(usize, tokens.len, 4));
    for (tokens, 0..) |tok, i| {
        std.mem.writeInt(u32, out[i * 4 ..][0..4], tok, .little);
    }
    return out;
}

pub fn decodeTokensLe(gpa: Allocator, bytes: []const u8) ![]u32 {
    if (bytes.len % 4 != 0) return error.InvalidTokensLength;
    const count = bytes.len / 4;
    const out = try gpa.alloc(u32, count);
    for (0..count) |i| {
        out[i] = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
    }
    return out;
}

pub fn encodeTelemetryRowsLe(gpa: Allocator, rows: []const router_mod.TelemetryRow) ![]u8 {
    const out = try gpa.alloc(u8, try std.math.mul(usize, rows.len, telemetry_row_wire_bytes));
    for (rows, 0..) |row, i| {
        const base = i * telemetry_row_wire_bytes;
        const vals = [6]f32{ row.nll_bits, row.entropy_bits, row.p1, row.p2, row.p3, row.p4 };
        for (vals, 0..) |v, k| {
            std.mem.writeInt(u32, out[base + k * 4 ..][0..4], @bitCast(v), .little);
        }
    }
    return out;
}

/// Parse exact `24 * expected_rows` bytes of LE `router.TelemetryRow` structs and
/// verify that every field of every row is finite.
pub fn decodeTelemetryRowsLe(
    gpa: Allocator,
    bytes: []const u8,
    expected_rows: usize,
) ![]router_mod.TelemetryRow {
    const expected_bytes = try std.math.mul(usize, expected_rows, telemetry_row_wire_bytes);
    if (bytes.len != expected_bytes) return error.InvalidTelemetryLength;

    const out = try gpa.alloc(router_mod.TelemetryRow, expected_rows);
    errdefer gpa.free(out);

    for (0..expected_rows) |i| {
        const base = i * telemetry_row_wire_bytes;
        const nll_bits: f32 = @bitCast(std.mem.readInt(u32, bytes[base + 0 ..][0..4], .little));
        const entropy_bits: f32 = @bitCast(std.mem.readInt(u32, bytes[base + 4 ..][0..4], .little));
        const p1: f32 = @bitCast(std.mem.readInt(u32, bytes[base + 8 ..][0..4], .little));
        const p2: f32 = @bitCast(std.mem.readInt(u32, bytes[base + 12 ..][0..4], .little));
        const p3: f32 = @bitCast(std.mem.readInt(u32, bytes[base + 16 ..][0..4], .little));
        const p4: f32 = @bitCast(std.mem.readInt(u32, bytes[base + 20 ..][0..4], .little));
        if (!std.math.isFinite(nll_bits) or
            !std.math.isFinite(entropy_bits) or
            !std.math.isFinite(p1) or
            !std.math.isFinite(p2) or
            !std.math.isFinite(p3) or
            !std.math.isFinite(p4))
        {
            return error.NonFiniteTelemetry;
        }
        out[i] = .{
            .nll_bits = nll_bits,
            .entropy_bits = entropy_bits,
            .p1 = p1,
            .p2 = p2,
            .p3 = p3,
            .p4 = p4,
        };
    }
    return out;
}

pub const ParsedTelemetryStats = struct {
    prefill_ms: ?f64 = null,
    prefill_tok_s: ?f64 = null,
    peak_metal_bytes: ?u64 = null,
};

pub const ParsedGenStats = struct {
    prefill_ms: ?f64 = null,
    decode_ms: ?f64 = null,
    gen_tokens: ?u32 = null,
    decode_tok_s: ?f64 = null,
    tpot_ms: ?f64 = null,
    ttft_ms: ?f64 = null,
    warm_live_bytes: ?u64 = null,
    metal_current_bytes: ?u64 = null,
    phys_footprint_bytes: ?u64 = null,
};

pub const ParsedServeReady = struct {
    metal_idle_bytes: ?u64 = null,
    warm_live_bytes: ?u64 = null,
    metal_current_bytes: ?u64 = null,
    phys_footprint_bytes: ?u64 = null,
};

pub const ParsedMaterializeStats = struct {
    hippo_pos: ?u32 = null,
    materialize_ms: ?f64 = null,
    saved_bytes: ?u64 = null,
    warm_live_bytes: ?u64 = null,
    metal_current_bytes: ?u64 = null,
    peak_metal_bytes: ?u64 = null,
    phys_footprint_bytes: ?u64 = null,
};

pub const ParsedRollbackStats = struct {
    rollback_us: ?f64 = null,
    hippo_pos: ?u32 = null,
};

fn hasProtocolPrefix(line: []const u8, prefix: []const u8) bool {
    if (!std.mem.startsWith(u8, line, prefix)) return false;
    return line.len == prefix.len or line[prefix.len] == ' ' or line[prefix.len] == '\t';
}

fn jsonF64(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| if (std.math.isFinite(f)) f else null,
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}

fn jsonU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| std.math.cast(u64, n),
        .float => |f| if (std.math.isFinite(f) and f >= 0.0) @intFromFloat(f) else null,
        else => null,
    };
}

fn jsonU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| std.math.cast(u32, n),
        else => null,
    };
}

fn parseFiniteF64(s: []const u8) ?f64 {
    const v = std.fmt.parseFloat(f64, s) catch return null;
    return if (std.math.isFinite(v)) v else null;
}

pub fn parseTelemetryStdout(a: Allocator, stdout: []const u8) ParsedTelemetryStats {
    var out: ParsedTelemetryStats = .{};
    var lines = std.mem.splitScalar(u8, stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "CLS_TELEMETRY_OK")) {
            var it = std.mem.tokenizeAny(u8, line["CLS_TELEMETRY_OK".len..], " \t");
            while (it.next()) |kv| {
                const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
                const k = kv[0..eq];
                const v = kv[eq + 1 ..];
                if (std.mem.eql(u8, k, "prefill_ms") or std.mem.eql(u8, k, "ms")) {
                    if (parseFiniteF64(v)) |f| out.prefill_ms = f;
                } else if (std.mem.eql(u8, k, "prefill_tok_s") or std.mem.eql(u8, k, "tok_s")) {
                    if (parseFiniteF64(v)) |f| out.prefill_tok_s = f;
                } else if (std.mem.eql(u8, k, "peak_metal_bytes") or std.mem.eql(u8, k, "metal_prefill_peak_bytes")) {
                    out.peak_metal_bytes = std.fmt.parseInt(u64, v, 10) catch out.peak_metal_bytes;
                }
            }
        } else if (line[0] == '{') {
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}) catch continue;
            if (parsed != .object) continue;
            const o = parsed.object;
            if (jsonF64(o, "prefill_ms") orelse jsonF64(o, "ms")) |v| out.prefill_ms = v;
            if (jsonF64(o, "prefill_tok_s") orelse jsonF64(o, "tok_s")) |v| out.prefill_tok_s = v;
            if (jsonU64(o, "peak_metal_bytes") orelse jsonU64(o, "metal_prefill_peak_bytes")) |v| out.peak_metal_bytes = v;
        }
    }
    return out;
}

pub fn parseGenStdout(a: Allocator, stdout: []const u8) ParsedGenStats {
    var out: ParsedGenStats = .{};
    var lines = std.mem.splitScalar(u8, stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "CLS_GEN_OK")) {
            var it = std.mem.tokenizeAny(u8, line["CLS_GEN_OK".len..], " \t");
            while (it.next()) |kv| {
                const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
                const k = kv[0..eq];
                const v = kv[eq + 1 ..];
                if (std.mem.eql(u8, k, "prefill_ms") or std.mem.eql(u8, k, "query_prefill_ms")) {
                    if (parseFiniteF64(v)) |f| out.prefill_ms = f;
                } else if (std.mem.eql(u8, k, "decode_ms")) {
                    if (parseFiniteF64(v)) |f| out.decode_ms = f;
                } else if (std.mem.eql(u8, k, "gen_tokens")) {
                    out.gen_tokens = std.fmt.parseInt(u32, v, 10) catch out.gen_tokens;
                } else if (std.mem.eql(u8, k, "decode_tok_s")) {
                    if (parseFiniteF64(v)) |f| out.decode_tok_s = f;
                } else if (std.mem.eql(u8, k, "tpot_ms")) {
                    if (parseFiniteF64(v)) |f| out.tpot_ms = f;
                } else if (std.mem.eql(u8, k, "ttft_ms")) {
                    if (parseFiniteF64(v)) |f| out.ttft_ms = f;
                } else if (std.mem.eql(u8, k, "warm_live_bytes")) {
                    out.warm_live_bytes = std.fmt.parseInt(u64, v, 10) catch out.warm_live_bytes;
                } else if (std.mem.eql(u8, k, "metal_bytes") or std.mem.eql(u8, k, "metal_current_bytes")) {
                    out.metal_current_bytes = std.fmt.parseInt(u64, v, 10) catch out.metal_current_bytes;
                } else if (std.mem.eql(u8, k, "phys_footprint_bytes")) {
                    out.phys_footprint_bytes = std.fmt.parseInt(u64, v, 10) catch out.phys_footprint_bytes;
                }
            }
        } else if (line[0] == '{') {
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}) catch continue;
            if (parsed != .object) continue;
            const o = parsed.object;
            if (jsonF64(o, "prefill_ms") orelse jsonF64(o, "query_prefill_ms")) |v| out.prefill_ms = v;
            if (jsonF64(o, "decode_ms")) |v| out.decode_ms = v;
            if (jsonU32(o, "gen_tokens")) |v| out.gen_tokens = v;
            if (jsonF64(o, "decode_tok_s")) |v| out.decode_tok_s = v;
            if (jsonF64(o, "tpot_ms")) |v| out.tpot_ms = v;
            if (jsonF64(o, "ttft_ms")) |v| out.ttft_ms = v;
            if (jsonU64(o, "warm_live_bytes")) |v| out.warm_live_bytes = v;
            if (jsonU64(o, "metal_current_bytes") orelse jsonU64(o, "metal_bytes")) |v| out.metal_current_bytes = v;
            if (jsonU64(o, "phys_footprint_bytes")) |v| out.phys_footprint_bytes = v;
        }
    }
    return out;
}

pub fn parseServeReadyLine(line_raw: []const u8) ParsedServeReady {
    var out: ParsedServeReady = .{};
    const line = std.mem.trim(u8, line_raw, " \t\r\n");
    if (!hasProtocolPrefix(line, "CLS_SERVE_READY")) return out;
    var it = std.mem.tokenizeAny(u8, line["CLS_SERVE_READY".len..], " \t");
    while (it.next()) |kv| {
        const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
        const k = kv[0..eq];
        const v = kv[eq + 1 ..];
        if (std.mem.eql(u8, k, "metal_idle_bytes")) {
            out.metal_idle_bytes = std.fmt.parseInt(u64, v, 10) catch out.metal_idle_bytes;
        } else if (std.mem.eql(u8, k, "warm_live_bytes")) {
            out.warm_live_bytes = std.fmt.parseInt(u64, v, 10) catch out.warm_live_bytes;
        } else if (std.mem.eql(u8, k, "metal_current_bytes") or std.mem.eql(u8, k, "metal_bytes")) {
            out.metal_current_bytes = std.fmt.parseInt(u64, v, 10) catch out.metal_current_bytes;
        } else if (std.mem.eql(u8, k, "phys_footprint_bytes")) {
            out.phys_footprint_bytes = std.fmt.parseInt(u64, v, 10) catch out.phys_footprint_bytes;
        }
    }
    return out;
}

pub fn parseMaterializeStdout(stdout: []const u8) ParsedMaterializeStats {
    var out: ParsedMaterializeStats = .{};
    var lines = std.mem.splitScalar(u8, stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (!hasProtocolPrefix(line, "CLS_MATERIALIZE_OK")) continue;
        var it = std.mem.tokenizeAny(u8, line["CLS_MATERIALIZE_OK".len..], " \t");
        while (it.next()) |kv| {
            const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
            const k = kv[0..eq];
            const v = kv[eq + 1 ..];
            if (std.mem.eql(u8, k, "hippo_pos")) {
                out.hippo_pos = std.fmt.parseInt(u32, v, 10) catch out.hippo_pos;
            } else if (std.mem.eql(u8, k, "materialize_ms") or std.mem.eql(u8, k, "ms")) {
                if (parseFiniteF64(v)) |f| out.materialize_ms = f;
            } else if (std.mem.eql(u8, k, "saved_bytes")) {
                out.saved_bytes = std.fmt.parseInt(u64, v, 10) catch out.saved_bytes;
            } else if (std.mem.eql(u8, k, "warm_live_bytes")) {
                out.warm_live_bytes = std.fmt.parseInt(u64, v, 10) catch out.warm_live_bytes;
            } else if (std.mem.eql(u8, k, "metal_current_bytes") or
                std.mem.eql(u8, k, "post_mat_metal_bytes") or
                std.mem.eql(u8, k, "metal_bytes"))
            {
                out.metal_current_bytes = std.fmt.parseInt(u64, v, 10) catch out.metal_current_bytes;
            } else if (std.mem.eql(u8, k, "peak_metal_bytes") or std.mem.eql(u8, k, "metal_prefill_peak_bytes")) {
                out.peak_metal_bytes = std.fmt.parseInt(u64, v, 10) catch out.peak_metal_bytes;
            } else if (std.mem.eql(u8, k, "phys_footprint_bytes")) {
                out.phys_footprint_bytes = std.fmt.parseInt(u64, v, 10) catch out.phys_footprint_bytes;
            }
        }
    }
    return out;
}

pub fn parseRollbackStdout(stdout: []const u8) ParsedRollbackStats {
    var out: ParsedRollbackStats = .{};
    var lines = std.mem.splitScalar(u8, stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (!hasProtocolPrefix(line, "CLS_ROLLBACK_OK")) continue;
        var it = std.mem.tokenizeAny(u8, line["CLS_ROLLBACK_OK".len..], " \t");
        while (it.next()) |kv| {
            const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
            const k = kv[0..eq];
            const v = kv[eq + 1 ..];
            if (std.mem.eql(u8, k, "rollback_us")) {
                if (parseFiniteF64(v)) |f| out.rollback_us = f;
            } else if (std.mem.eql(u8, k, "hippo_pos")) {
                out.hippo_pos = std.fmt.parseInt(u32, v, 10) catch out.hippo_pos;
            }
        }
    }
    return out;
}

fn setCloexec(fd: std.c.fd_t) void {
    if (comptime builtin.os.tag == .ios) return;
    const flags = std.c.fcntl(fd, std.c.F.GETFD);
    if (flags >= 0) {
        _ = std.c.fcntl(fd, std.c.F.SETFD, flags | @as(c_int, std.c.FD_CLOEXEC));
    }
}

fn setNoSigpipe(fd: std.c.fd_t) void {
    if (comptime @hasDecl(std.c.F, "SETNOSIGPIPE")) {
        _ = std.c.fcntl(fd, std.c.F.SETNOSIGPIPE, @as(c_int, 1));
    }
}

/// Persistent POSIX pipe worker for `--cls-serve` (`pipe` + `fork` + `dup2` + `execvp`).
/// Keeps stderr inherited for live diagnostics, sets `FD_CLOEXEC` on parent pipe ends,
/// and guarantees bounded `waitpid` + `SIGKILL` cleanup with zero zombies.
const ServeWorker = struct {
    pid: std.c.pid_t = -1,
    stdin_fd: std.c.fd_t = -1,
    stdout_fd: std.c.fd_t = -1,
    read_buf: [4096]u8 = undefined,
    read_pos: usize = 0,
    read_len: usize = 0,

    const max_line_bytes: usize = 1024 * 1024;

    fn spawn(argv_z: [*:null]const ?[*:0]const u8) !ServeWorker {
        if (comptime builtin.os.tag == .ios) {
            return error.SubprocessUnsupported;
        } else {
            var in_pipe: [2]std.c.fd_t = .{ -1, -1 };
            var out_pipe: [2]std.c.fd_t = .{ -1, -1 };

            if (std.c.pipe(&in_pipe) != 0) return error.PipeFailed;
            errdefer {
                if (in_pipe[0] >= 0) _ = std.c.close(in_pipe[0]);
                if (in_pipe[1] >= 0) _ = std.c.close(in_pipe[1]);
            }
            if (std.c.pipe(&out_pipe) != 0) return error.PipeFailed;
            errdefer {
                if (out_pipe[0] >= 0) _ = std.c.close(out_pipe[0]);
                if (out_pipe[1] >= 0) _ = std.c.close(out_pipe[1]);
            }

            // Parent pipe ends must not leak into unrelated child processes.
            setCloexec(in_pipe[1]);
            setCloexec(out_pipe[0]);
            // Avoid fatal SIGPIPE if the worker exits before we write a command or QUIT.
            setNoSigpipe(in_pipe[1]);

            const pid: std.c.pid_t = std.c.fork();
            if (pid < 0) return error.ForkFailed;

            if (pid == 0) {
                // Child process: async-signal-safe syscalls only (zero allocator calls!).
                _ = std.c.close(in_pipe[1]);
                _ = std.c.close(out_pipe[0]);

                const child_in = in_pipe[0];
                var child_out = out_pipe[1];
                if (child_out == 0) {
                    const moved = std.c.dup(child_out);
                    if (moved < 0) std.c._exit(126);
                    _ = std.c.close(child_out);
                    child_out = moved;
                }
                if (child_in != 0) {
                    while (true) {
                        if (std.c.dup2(child_in, 0) >= 0) break;
                        if (std.c._errno().* != @intFromEnum(std.c.E.INTR)) std.c._exit(126);
                    }
                    _ = std.c.close(child_in);
                }
                if (child_out != 1) {
                    while (true) {
                        if (std.c.dup2(child_out, 1) >= 0) break;
                        if (std.c._errno().* != @intFromEnum(std.c.E.INTR)) std.c._exit(126);
                    }
                    _ = std.c.close(child_out);
                }

                // Stderr (fd 2) remains inherited so worker diagnostics stay visible.
                _ = execvp(argv_z[0].?, argv_z);
                std.c._exit(127);
            }

            // Parent process: close child pipe ends immediately.
            _ = std.c.close(in_pipe[0]);
            _ = std.c.close(out_pipe[1]);

            return .{
                .pid = pid,
                .stdin_fd = in_pipe[1],
                .stdout_fd = out_pipe[0],
            };
        }
    }

    fn writeAll(self: *ServeWorker, data: []const u8) !void {
        if (comptime builtin.os.tag == .ios) return error.SubprocessUnsupported;
        if (self.stdin_fd < 0) return error.SubprocessFailed;
        var off: usize = 0;
        while (off < data.len) {
            const n = std.c.write(self.stdin_fd, data[off..].ptr, data.len - off);
            if (n < 0) {
                if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
                return error.SubprocessFailed;
            }
            if (n == 0) return error.SubprocessFailed;
            off += @intCast(n);
        }
    }

    /// Read one `\n`-delimited line from worker stdout into `a`. Returns `null` on clean EOF.
    fn readLine(self: *ServeWorker, a: Allocator) !?[]u8 {
        if (comptime builtin.os.tag == .ios) return error.SubprocessUnsupported;
        if (self.stdout_fd < 0) return null;

        var line: std.ArrayList(u8) = .empty;
        errdefer line.deinit(a);

        while (true) {
            if (self.read_pos < self.read_len) {
                const avail = self.read_buf[self.read_pos..self.read_len];
                if (std.mem.indexOfScalar(u8, avail, '\n')) |nl| {
                    if (line.items.len + nl > max_line_bytes) return error.ProtocolLineTooLong;
                    try line.appendSlice(a, avail[0..nl]);
                    self.read_pos += nl + 1;
                    return try line.toOwnedSlice(a);
                }
                if (line.items.len + avail.len > max_line_bytes) return error.ProtocolLineTooLong;
                try line.appendSlice(a, avail);
                self.read_pos = self.read_len;
            }

            const n = std.c.read(self.stdout_fd, &self.read_buf, self.read_buf.len);
            if (n < 0) {
                if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
                return error.SubprocessFailed;
            }
            if (n == 0) {
                if (line.items.len == 0) return null;
                return try line.toOwnedSlice(a);
            }
            self.read_pos = 0;
            self.read_len = @intCast(n);
        }
    }

    /// Best-effort `QUIT\n`, close stdin, bounded waitpid + `SIGKILL` fallback, close stdout.
    fn shutdown(self: *ServeWorker) void {
        if (comptime builtin.os.tag == .ios) return;

        if (self.stdin_fd >= 0) {
            _ = self.writeAll("QUIT\n") catch {};
            _ = std.c.close(self.stdin_fd);
            self.stdin_fd = -1;
        }

        if (self.pid > 0) {
            var reaped = false;
            var status: c_int = 0;

            // Fast polling for polite exit (20 * 1ms + 100 * 10ms = ~1.02s max),
            // giving 30B/95B GPU workers time for clean Metal/ANE teardown before
            // SIGKILL + blocking waitpid so we never leave zombie processes.
            var attempt: usize = 0;
            while (attempt < 120) : (attempt += 1) {
                const r = std.c.waitpid(self.pid, &status, std.c.W.NOHANG);
                if (r == self.pid) {
                    reaped = true;
                    break;
                }
                if (r < 0) {
                    if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
                    reaped = true;
                    break;
                }
                _ = usleep(if (attempt < 20) 1_000 else 10_000);
            }

            if (!reaped) {
                _ = std.c.kill(self.pid, std.c.SIG.KILL);
                while (true) {
                    const r = std.c.waitpid(self.pid, &status, 0);
                    if (r == self.pid) break;
                    if (r < 0) {
                        if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
                        break;
                    }
                }
            }
            self.pid = -1;
        }

        if (self.stdout_fd >= 0) {
            _ = std.c.close(self.stdout_fd);
            self.stdout_fd = -1;
        }
        self.read_pos = 0;
        self.read_len = 0;
    }
};

fn runSubprocess(gpa: Allocator, argv: []const []const u8) !std.process.RunResult {
    if (comptime builtin.os.tag == .ios) {
        return error.SubprocessUnsupported;
    } else {
        const env: std.process.Environ = .{
            .block = .{ .slice = std.mem.span(std.c.environ) },
        };
        var threaded = std.Io.Threaded.init(gpa, .{ .environ = env });
        defer threaded.deinit();
        const res = try std.process.run(gpa, threaded.io(), .{
            .argv = argv,
            .stdout_limit = .limited(16 * 1024 * 1024),
            .stderr_limit = .limited(4 * 1024 * 1024),
        });
        errdefer {
            gpa.free(res.stdout);
            gpa.free(res.stderr);
        }
        if (!res.term.success()) {
            const tail_len = @min(res.stderr.len, 1024);
            const stderr_tail = res.stderr[res.stderr.len - tail_len ..];
            std.debug.print(
                "nano cls subprocess failed ({s}): {s}\n",
                .{ argv[0], stderr_tail },
            );
            return error.SubprocessFailed;
        }
        return res;
    }
}

fn readConfigMetadata(a: Allocator, model_dir: []const u8, fallback_vocab: u32) struct {
    model_type: []const u8,
    vocab_size: u32,
    max_context: u32,
    model_cfg_hash: u64,
} {
    const cfg_path = std.fs.path.join(a, &.{ model_dir, "config.json" }) catch return .{
        .model_type = "unknown",
        .vocab_size = fallback_vocab,
        .max_context = 131072,
        .model_cfg_hash = 0,
    };
    const cfg_bytes = adapter_mod.readFileAlloc(a, cfg_path, 16 * 1024 * 1024) catch return .{
        .model_type = "unknown",
        .vocab_size = fallback_vocab,
        .max_context = 131072,
        .model_cfg_hash = 0,
    };
    const hash = std.hash.Wyhash.hash(0, cfg_bytes);
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, cfg_bytes, .{}) catch return .{
        .model_type = "unknown",
        .vocab_size = fallback_vocab,
        .max_context = 131072,
        .model_cfg_hash = hash,
    };
    if (parsed != .object) {
        return .{ .model_type = "unknown", .vocab_size = fallback_vocab, .max_context = 131072, .model_cfg_hash = hash };
    }
    const root = parsed.object;
    const tcfg_opt: ?std.json.ObjectMap = if (root.get("text_config")) |tc| switch (tc) {
        .object => |o| o,
        else => null,
    } else null;

    const mt: []const u8 = blk: {
        if (root.get("model_type")) |v| if (v == .string) break :blk v.string;
        if (tcfg_opt) |tc| if (tc.get("model_type")) |v| if (v == .string) break :blk v.string;
        break :blk "unknown";
    };
    const vocab: u32 = blk: {
        if (tcfg_opt) |tc| if (jsonU32(tc, "vocab_size")) |v| break :blk v;
        if (jsonU32(root, "vocab_size")) |v| break :blk v;
        break :blk fallback_vocab;
    };
    const max_ctx: u32 = blk: {
        if (tcfg_opt) |tc| if (jsonU32(tc, "max_position_embeddings")) |v| break :blk v;
        if (jsonU32(root, "max_position_embeddings")) |v| break :blk v;
        break :blk 131072;
    };

    return .{
        .model_type = mt,
        .vocab_size = vocab,
        .max_context = max_ctx,
        .model_cfg_hash = hash,
    };
}

pub const Options = struct {
    backend_kind: adapter_mod.BackendKind = .subprocess,
    backend_bin: []const u8,
    model_dir: []const u8,
    extra_args: []const []const u8 = &.{},
    max_seq: ?u32 = null,
    /// When true, pass `--model <model_dir>` (required by `nano-glimmer` / `nano-nemochonk`);
    /// when false, pass positional `<model_dir>` for generic `--backend-cmd` runners.
    use_model_flag: bool = false,
    /// When true, spawn a persistent `--cls-serve` pipe worker supporting O(1) zero-clone
    /// rollback and single weight load across telemetry, materialize, rollback, and queries.
    /// Auto-enabled for `.glimmer`, `.nemochonk`, and `nano-glimmer` / `nano-nemochonk` binaries;
    /// remains `false` for generic `.subprocess` (`--backend-cmd`) unless explicitly opted in.
    use_serve: bool = false,
};

pub const SubprocessAdapter = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    backend_kind: adapter_mod.BackendKind,
    backend_bin: []const u8,
    model_dir: []const u8,
    extra_args: []const []const u8,
    max_seq: ?u32,
    use_model_flag: bool,
    use_serve: bool,
    model_type: []const u8,
    vocab_size: u32,
    max_context: u32,
    model_cfg_hash: u64,
    tok: tokenizer_mod.Tokenizer,
    prefix_tokens: []u32 = &.{},
    serve_worker: ?ServeWorker = null,
    serve_tmp_dir: ?[:0]u8 = null,
    materialized: bool = false,
    worker_dirty: bool = false,
    metal_idle_bytes: u64 = 0,
    last_warm_live_bytes: u64 = 0,
    last_metal_current_bytes: u64 = 0,
    last_phys_footprint_bytes: u64 = 0,

    pub fn create(
        gpa: Allocator,
        opts: Options,
        tok_opt: ?tokenizer_mod.Tokenizer,
    ) !*SubprocessAdapter {
        const self = try gpa.create(SubprocessAdapter);
        errdefer gpa.destroy(self);

        const bin_base = std.fs.path.basename(opts.backend_bin);
        const is_known_native_bin = std.mem.eql(u8, bin_base, "nano-glimmer") or
            std.mem.eql(u8, bin_base, "nano-nemochonk");
        const auto_model_flag = opts.use_model_flag or
            opts.backend_kind == .glimmer or
            opts.backend_kind == .nemochonk or
            is_known_native_bin;
        const auto_use_serve = opts.use_serve or
            opts.backend_kind == .glimmer or
            opts.backend_kind == .nemochonk or
            is_known_native_bin;

        self.* = .{
            .gpa = gpa,
            .arena = std.heap.ArenaAllocator.init(gpa),
            .backend_kind = opts.backend_kind,
            .backend_bin = "",
            .model_dir = "",
            .extra_args = &.{},
            .max_seq = opts.max_seq,
            .use_model_flag = auto_model_flag,
            .use_serve = auto_use_serve,
            .model_type = "unknown",
            .vocab_size = 0,
            .max_context = 131072,
            .model_cfg_hash = 0,
            .tok = undefined,
        };
        errdefer self.arena.deinit();

        const a = self.arena.allocator();
        self.backend_bin = try a.dupe(u8, opts.backend_bin);
        self.model_dir = try a.dupe(u8, opts.model_dir);

        if (opts.extra_args.len > 0) {
            const args_copy = try a.alloc([]const u8, opts.extra_args.len);
            for (opts.extra_args, 0..) |arg, i| {
                args_copy[i] = try a.dupe(u8, arg);
            }
            self.extra_args = args_copy;
        }

        self.tok = if (tok_opt) |t| t else try adapter_mod.loadTokenizerFromDir(gpa, a, opts.model_dir);
        errdefer if (tok_opt == null) self.tok.deinit();

        const meta = readConfigMetadata(a, opts.model_dir, self.tok.size());
        self.model_type = meta.model_type;
        self.vocab_size = if (meta.vocab_size > 0) meta.vocab_size else self.tok.size();
        self.max_context = meta.max_context;
        self.model_cfg_hash = meta.model_cfg_hash;
        return self;
    }

    pub fn destroy(self: *SubprocessAdapter) void {
        self.stopServeWorker();
        if (self.serve_tmp_dir) |d| {
            _ = rmdir(d);
            self.gpa.free(d);
            self.serve_tmp_dir = null;
        }
        if (self.prefix_tokens.len > 0) {
            self.gpa.free(self.prefix_tokens);
            self.prefix_tokens = &.{};
        }
        self.tok.deinit();
        self.arena.deinit();
        self.gpa.destroy(self);
    }

    fn stopServeWorker(self: *SubprocessAdapter) void {
        if (self.serve_worker) |*w| {
            w.shutdown();
            self.serve_worker = null;
        }
        self.materialized = false;
        self.worker_dirty = false;
    }

    fn ensureServeTmpDir(self: *SubprocessAdapter) ![]const u8 {
        if (self.serve_tmp_dir) |d| return d;
        var tmp_tmpl = "/tmp/nano-cls-srv-XXXXXX".*;
        const created = std.mem.span(mkdtemp(&tmp_tmpl) orelse return error.TempDirectoryFailed);
        errdefer _ = rmdir(created);
        const owned = try self.gpa.dupeSentinel(u8, created, 0);
        self.serve_tmp_dir = owned;
        return owned;
    }

    fn readProtocolLineFrom(
        worker: *ServeWorker,
        a: Allocator,
        expected_prefix: []const u8,
        backend_bin: []const u8,
    ) ![]u8 {
        const max_chatter_lines: usize = 4096;
        var ignored: usize = 0;
        while (true) {
            const raw = try worker.readLine(a) orelse {
                std.debug.print(
                    "nano cls serve worker EOF while waiting for {s} ({s})\n",
                    .{ expected_prefix, backend_bin },
                );
                return error.SubprocessFailed;
            };
            const trimmed = std.mem.trim(u8, raw, " \t\r");
            if (trimmed.len == 0) continue;

            if (hasProtocolPrefix(trimmed, "CLS_ERROR")) {
                std.debug.print(
                    "nano cls serve worker error ({s}): {s}\n",
                    .{ backend_bin, trimmed },
                );
                return error.SubprocessFailed;
            }
            if (hasProtocolPrefix(trimmed, expected_prefix)) {
                return try a.dupe(u8, trimmed);
            }
            if (std.mem.startsWith(u8, trimmed, "CLS_")) {
                std.debug.print(
                    "nano cls serve protocol mismatch ({s}): expected {s}, got {s}\n",
                    .{ backend_bin, expected_prefix, trimmed },
                );
                return error.SubprocessFailed;
            }
            ignored += 1;
            if (ignored > max_chatter_lines) {
                std.debug.print(
                    "nano cls serve exceeded chatter limit waiting for {s} ({s})\n",
                    .{ expected_prefix, backend_bin },
                );
                return error.SubprocessFailed;
            }
        }
    }

    fn readProtocolLine(self: *SubprocessAdapter, a: Allocator, expected_prefix: []const u8) ![]u8 {
        const worker = &(self.serve_worker orelse return error.SubprocessFailed);
        return readProtocolLineFrom(worker, a, expected_prefix, self.backend_bin) catch |err| {
            self.stopServeWorker();
            return err;
        };
    }

    fn ensureServeWorker(self: *SubprocessAdapter) !*ServeWorker {
        if (self.serve_worker != null) return &self.serve_worker.?;

        var call_arena = std.heap.ArenaAllocator.init(self.gpa);
        defer call_arena.deinit();
        const a = call_arena.allocator();

        var argv_ptrs: std.ArrayList(?[*:0]const u8) = .empty;
        try argv_ptrs.append(a, (try a.dupeSentinel(u8, self.backend_bin, 0)).ptr);
        if (self.use_model_flag) {
            try argv_ptrs.append(a, "--model");
            try argv_ptrs.append(a, (try a.dupeSentinel(u8, self.model_dir, 0)).ptr);
        } else {
            try argv_ptrs.append(a, (try a.dupeSentinel(u8, self.model_dir, 0)).ptr);
        }
        try argv_ptrs.append(a, "--cls-serve");
        if (self.max_seq) |ms| {
            try argv_ptrs.append(a, "--max-seq");
            const ms_z = try std.fmt.allocPrintSentinel(a, "{d}", .{ms}, 0);
            try argv_ptrs.append(a, ms_z.ptr);
        }
        for (self.extra_args) |extra| {
            try argv_ptrs.append(a, (try a.dupeSentinel(u8, extra, 0)).ptr);
        }
        const argv_z = try argv_ptrs.toOwnedSliceSentinel(a, null);

        var worker = try ServeWorker.spawn(argv_z.ptr);
        errdefer worker.shutdown();

        const ready_line = try readProtocolLineFrom(&worker, a, "CLS_SERVE_READY", self.backend_bin);
        const ready = parseServeReadyLine(ready_line);
        if (ready.metal_idle_bytes) |v| self.metal_idle_bytes = v;
        if (ready.warm_live_bytes) |v| self.last_warm_live_bytes = v;
        if (ready.metal_current_bytes) |v| {
            self.last_metal_current_bytes = v;
        } else if (ready.metal_idle_bytes) |v| {
            self.last_metal_current_bytes = v;
        }
        if (ready.phys_footprint_bytes) |v| self.last_phys_footprint_bytes = v;

        self.serve_worker = worker;
        return &self.serve_worker.?;
    }

    pub fn adapter(self: *SubprocessAdapter) adapter_mod.ClsAdapter {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    fn hasDflashArg(extra_args: []const []const u8) bool {
        var has_draft = false;
        var disabled = false;
        var i: usize = 0;
        while (i < extra_args.len) : (i += 1) {
            const arg = extra_args[i];
            if (std.mem.eql(u8, arg, "--dflash") or std.mem.eql(u8, arg, "--draft")) {
                if (i + 1 < extra_args.len and extra_args[i + 1].len > 0 and extra_args[i + 1][0] != '-') {
                    has_draft = true;
                    i += 1;
                }
            } else if (std.mem.eql(u8, arg, "--no-draft") or std.mem.eql(u8, arg, "--no-dflash")) {
                disabled = true;
            }
        }
        return has_draft and !disabled;
    }

    pub fn modelInfo(self: *const SubprocessAdapter) adapter_mod.ModelInfo {
        return .{
            .model_type = self.model_type,
            .backend = self.backend_kind,
            .vocab_size = self.vocab_size,
            .max_context = self.max_context,
            .model_cfg_hash = self.model_cfg_hash,
            .supports_zero_clone_rollback = self.use_serve,
            .supports_logits_dump = false,
            .dflash_enabled = hasDflashArg(self.extra_args),
        };
    }

    pub fn runTelemetryPass(
        self: *SubprocessAdapter,
        gpa: Allocator,
        cls_cfg: config.Config,
        tokens: []const u32,
        spans: []const tokenizer_mod.ByteSpan,
        source_bytes: []const u8,
    ) !adapter_mod.TelemetryPassResult {
        _ = spans;
        _ = source_bytes;
        const L = tokens.len;
        if (L == 0) {
            return .{
                .telemetry = &.{},
                .prefill_ms = 0.0,
                .prefill_tok_s = 0.0,
                .peak_metal_bytes = 0,
            };
        }

        var call_arena = std.heap.ArenaAllocator.init(gpa);
        defer call_arena.deinit();
        const a = call_arena.allocator();

        if (self.use_serve) {
            // Telemetry resets/uses worker KV state, so any prior materialized checkpoint & cached prefix are invalidated.
            self.materialized = false;
            self.worker_dirty = false;
            if (self.prefix_tokens.len > 0) {
                self.gpa.free(self.prefix_tokens);
                self.prefix_tokens = &.{};
            }
            const worker = try self.ensureServeWorker();
            const tmp_dir = try self.ensureServeTmpDir();

            const in_path = try std.fmt.allocPrintSentinel(a, "{s}/in_tokens.bin", .{tmp_dir}, 0);
            defer _ = unlink(in_path);
            const out_path = try std.fmt.allocPrintSentinel(a, "{s}/out_stats.bin", .{tmp_dir}, 0);
            _ = unlink(out_path);
            defer _ = unlink(out_path);

            const in_bytes = try encodeTokensLe(gpa, tokens);
            defer gpa.free(in_bytes);
            try io.writeFile(a, in_path, in_bytes);

            // Keep CLS Stage-1 telemetry windows bounded at <= 4096 even when `--max-seq` > 4096.
            const max_seq: u32 = @min(self.max_seq orelse 4096, 4096);
            const cmd = try std.fmt.allocPrint(
                a,
                "TELEMETRY {s} {s} {d} {d}\n",
                .{ in_path, out_path, cls_cfg.chunk_size, max_seq },
            );

            const t0 = try io.now();
            worker.writeAll(cmd) catch {
                self.stopServeWorker();
                return error.SubprocessFailed;
            };
            const resp = try self.readProtocolLine(a, "CLS_TELEMETRY_OK");
            const wall_ms = ((try io.now()) - t0) * 1000.0;

            const max_stats_bytes = try std.math.mul(usize, L, telemetry_row_wire_bytes);
            const raw_stats = try adapter_mod.readFileAlloc(gpa, out_path, max_stats_bytes + 4096);
            defer gpa.free(raw_stats);

            const telemetry = try decodeTelemetryRowsLe(gpa, raw_stats, L);
            errdefer gpa.free(telemetry);

            const parsed = parseTelemetryStdout(a, resp);
            const prefill_ms = parsed.prefill_ms orelse wall_ms;
            const prefill_tok_s = parsed.prefill_tok_s orelse (if (prefill_ms > 0.0)
                @as(f64, @floatFromInt(L)) / (prefill_ms / 1000.0)
            else
                0.0);

            return .{
                .telemetry = telemetry,
                .prefill_ms = prefill_ms,
                .prefill_tok_s = prefill_tok_s,
                .peak_metal_bytes = parsed.peak_metal_bytes orelse 0,
            };
        }

        var tmp_tmpl = "/tmp/nano-cls-sub-XXXXXX".*;
        const tmp_dir = std.mem.span(mkdtemp(&tmp_tmpl) orelse return error.TempDirectoryFailed);
        defer _ = rmdir(tmp_dir);

        const in_path = try std.fmt.allocPrintSentinel(a, "{s}/in_tokens.bin", .{tmp_dir}, 0);
        defer _ = unlink(in_path);
        const out_path = try std.fmt.allocPrintSentinel(a, "{s}/out_stats.bin", .{tmp_dir}, 0);
        defer _ = unlink(out_path);

        const in_bytes = try encodeTokensLe(gpa, tokens);
        defer gpa.free(in_bytes);
        try io.writeFile(a, in_path, in_bytes);

        const chunk_str = try std.fmt.allocPrint(a, "{d}", .{cls_cfg.chunk_size});
        var argv_list: std.ArrayList([]const u8) = .empty;
        try argv_list.append(a, self.backend_bin);
        if (self.use_model_flag) {
            try argv_list.appendSlice(a, &.{ "--model", self.model_dir });
        } else {
            try argv_list.append(a, self.model_dir);
        }
        try argv_list.appendSlice(a, &.{
            "--cls-telemetry",
            in_path,
            out_path,
            "--chunk",
            chunk_str,
        });
        if (self.max_seq) |ms| {
            const ms_str = try std.fmt.allocPrint(a, "{d}", .{ms});
            try argv_list.appendSlice(a, &.{ "--max-seq", ms_str });
        }
        for (self.extra_args) |extra| {
            try argv_list.append(a, extra);
        }

        const t0 = try io.now();
        const res = try runSubprocess(gpa, argv_list.items);
        defer {
            gpa.free(res.stdout);
            gpa.free(res.stderr);
        }
        const wall_ms = ((try io.now()) - t0) * 1000.0;

        const max_stats_bytes = try std.math.mul(usize, L, telemetry_row_wire_bytes);
        const raw_stats = try adapter_mod.readFileAlloc(gpa, out_path, max_stats_bytes + 4096);
        defer gpa.free(raw_stats);

        const telemetry = try decodeTelemetryRowsLe(gpa, raw_stats, L);
        errdefer gpa.free(telemetry);

        const parsed = parseTelemetryStdout(a, res.stdout);
        const prefill_ms = parsed.prefill_ms orelse wall_ms;
        const prefill_tok_s = parsed.prefill_tok_s orelse (if (prefill_ms > 0.0)
            @as(f64, @floatFromInt(L)) / (prefill_ms / 1000.0)
        else
            0.0);

        return .{
            .telemetry = telemetry,
            .prefill_ms = prefill_ms,
            .prefill_tok_s = prefill_tok_s,
            .peak_metal_bytes = parsed.peak_metal_bytes orelse 0,
        };
    }

    pub fn preparePrefix(
        self: *SubprocessAdapter,
        gpa: Allocator,
        prefix_tokens: []const u32,
    ) !adapter_mod.PreparePrefixResult {
        if (!self.use_serve) {
            if (prefix_tokens.ptr != self.prefix_tokens.ptr or prefix_tokens.len != self.prefix_tokens.len) {
                const new_pfx: []u32 = if (prefix_tokens.len > 0) try self.gpa.dupe(u32, prefix_tokens) else &.{};
                if (self.prefix_tokens.len > 0) self.gpa.free(self.prefix_tokens);
                self.prefix_tokens = new_pfx;
            }
            return .{
                .materialize_ms = 0.0,
                .peak_metal_bytes = 0,
                .warm_live_bytes = self.last_warm_live_bytes,
                .post_mat_metal_bytes = self.last_metal_current_bytes,
            };
        }

        self.materialized = false;
        self.worker_dirty = false;
        const worker = try self.ensureServeWorker();
        const tmp_dir = try self.ensureServeTmpDir();

        var call_arena = std.heap.ArenaAllocator.init(gpa);
        defer call_arena.deinit();
        const a = call_arena.allocator();

        const prefix_path = try std.fmt.allocPrintSentinel(a, "{s}/prefix_tokens.bin", .{tmp_dir}, 0);
        defer _ = unlink(prefix_path);

        const pfx_bytes = try encodeTokensLe(gpa, prefix_tokens);
        defer gpa.free(pfx_bytes);
        try io.writeFile(a, prefix_path, pfx_bytes);

        const cmd = try std.fmt.allocPrint(a, "MATERIALIZE {s}\n", .{prefix_path});
        const t0 = try io.now();
        worker.writeAll(cmd) catch {
            self.stopServeWorker();
            return error.SubprocessFailed;
        };
        const resp = try self.readProtocolLine(a, "CLS_MATERIALIZE_OK");
        const wall_ms = ((try io.now()) - t0) * 1000.0;

        const parsed = parseMaterializeStdout(resp);
        if (parsed.hippo_pos) |hp| {
            if (hp != prefix_tokens.len) {
                std.debug.print(
                    "nano cls serve MATERIALIZE hippo_pos mismatch ({s}): expected {d}, got {d}\n",
                    .{ self.backend_bin, prefix_tokens.len, hp },
                );
                self.stopServeWorker();
                return error.SubprocessFailed;
            }
        }
        if (parsed.warm_live_bytes) |v| {
            self.last_warm_live_bytes = v;
        } else if (parsed.saved_bytes) |v| {
            self.last_warm_live_bytes = v;
        }
        if (parsed.metal_current_bytes) |v| self.last_metal_current_bytes = v;
        if (parsed.phys_footprint_bytes) |v| self.last_phys_footprint_bytes = v;

        if (prefix_tokens.ptr != self.prefix_tokens.ptr or prefix_tokens.len != self.prefix_tokens.len) {
            const new_pfx: []u32 = if (prefix_tokens.len > 0) try self.gpa.dupe(u32, prefix_tokens) else &.{};
            if (self.prefix_tokens.len > 0) self.gpa.free(self.prefix_tokens);
            self.prefix_tokens = new_pfx;
        }
        self.materialized = true;
        self.worker_dirty = false;

        const mat_ms = parsed.materialize_ms orelse wall_ms;
        const post_mat = parsed.metal_current_bytes orelse self.last_metal_current_bytes;
        const peak_metal = parsed.peak_metal_bytes orelse post_mat;
        return .{
            .materialize_ms = mat_ms,
            .peak_metal_bytes = peak_metal,
            .warm_live_bytes = self.last_warm_live_bytes,
            .post_mat_metal_bytes = post_mat,
        };
    }

    pub fn rollbackPrefix(self: *SubprocessAdapter) !f64 {
        if (!self.use_serve) return 0.0;
        if (!self.materialized) return error.NoActiveCheckpoint;

        const worker = &(self.serve_worker orelse {
            self.materialized = false;
            self.worker_dirty = false;
            return error.NoActiveCheckpoint;
        });

        var call_arena = std.heap.ArenaAllocator.init(self.gpa);
        defer call_arena.deinit();
        const a = call_arena.allocator();

        const t0 = try io.now();
        worker.writeAll("ROLLBACK\n") catch {
            self.stopServeWorker();
            return error.SubprocessFailed;
        };
        const resp = try self.readProtocolLine(a, "CLS_ROLLBACK_OK");
        const wall_us = ((try io.now()) - t0) * 1_000_000.0;

        const parsed = parseRollbackStdout(resp);
        if (parsed.hippo_pos) |hp| {
            if (hp != self.prefix_tokens.len) {
                std.debug.print(
                    "nano cls serve ROLLBACK hippo_pos mismatch ({s}): expected {d}, got {d}\n",
                    .{ self.backend_bin, self.prefix_tokens.len, hp },
                );
                self.stopServeWorker();
                return error.SubprocessFailed;
            }
        }
        self.worker_dirty = false;
        return parsed.rollback_us orelse wall_us;
    }

    fn finishGenerateResult(
        self: *SubprocessAdapter,
        gpa: Allocator,
        a: Allocator,
        out_path: []const u8,
        stdout_text: []const u8,
        wall_ms: f64,
    ) !adapter_mod.GenerateResult {
        const gen_text = try adapter_mod.readFileAlloc(gpa, out_path, 16 * 1024 * 1024);
        errdefer gpa.free(gen_text);

        const parsed = parseGenStdout(a, stdout_text);
        if (parsed.warm_live_bytes) |v| self.last_warm_live_bytes = v;
        if (parsed.metal_current_bytes) |v| self.last_metal_current_bytes = v;
        if (parsed.phys_footprint_bytes) |v| self.last_phys_footprint_bytes = v;

        const gen_tokens: u32 = if (parsed.gen_tokens) |gt| gt else blk: {
            var ids: std.ArrayList(u32) = .empty;
            defer ids.deinit(gpa);
            self.tok.encode(gpa, gen_text, &ids) catch break :blk 0;
            break :blk @intCast(ids.items.len);
        };

        const prefill_ms = parsed.prefill_ms orelse 0.0;
        const decode_ms = parsed.decode_ms orelse @max(0.0, wall_ms - prefill_ms);
        const decode_steps: u32 = if (gen_tokens > 1) gen_tokens - 1 else 1;
        const decode_tok_s = parsed.decode_tok_s orelse (if (gen_tokens > 0 and decode_ms > 0.0)
            @as(f64, @floatFromInt(decode_steps)) / (decode_ms / 1000.0)
        else
            0.0);
        const tpot_ms = parsed.tpot_ms orelse (if (gen_tokens > 0 and decode_ms > 0.0)
            decode_ms / @as(f64, @floatFromInt(decode_steps))
        else
            0.0);
        const ttft_ms = parsed.ttft_ms orelse prefill_ms;

        return .{
            .query_prefill_ms = prefill_ms,
            .decode_ms = decode_ms,
            .decode_tok_s = decode_tok_s,
            .tpot_ms = tpot_ms,
            .ttft_ms = ttft_ms,
            .gen_tokens = gen_tokens,
            .gen_text = gen_text,
            .first_logits = null,
        };
    }

    pub fn generateTokens(
        self: *SubprocessAdapter,
        gpa: Allocator,
        req: adapter_mod.GenerateRequest,
    ) !adapter_mod.GenerateResult {
        if (!req.sample.greedy()) return error.SamplingUnsupportedBySubprocess;

        var call_arena = std.heap.ArenaAllocator.init(gpa);
        defer call_arena.deinit();
        const a = call_arena.allocator();

        if (self.use_serve) {
            const need_materialize = !self.materialized or
                (req.prefix_tokens.len > 0 and !std.mem.eql(u32, req.prefix_tokens, self.prefix_tokens));
            if (need_materialize) {
                const pfx = if (req.prefix_tokens.len > 0) req.prefix_tokens else self.prefix_tokens;
                _ = try self.preparePrefix(gpa, pfx);
            } else if (self.worker_dirty) {
                // Worker KV/state was mutated by a prior QUERY on this same prefix; roll back before reusing it.
                _ = try self.rollbackPrefix();
            }

            const worker = try self.ensureServeWorker();
            const tmp_dir = try self.ensureServeTmpDir();

            const query_path = try std.fmt.allocPrintSentinel(a, "{s}/query_tokens.bin", .{tmp_dir}, 0);
            defer _ = unlink(query_path);
            const out_path = try std.fmt.allocPrintSentinel(a, "{s}/out_text.txt", .{tmp_dir}, 0);
            _ = unlink(out_path);
            defer _ = unlink(out_path);

            // Persistent serve mode sends ONLY query_tokens (prefix is already materialized in GPU KV!).
            const q_bytes = try encodeTokensLe(gpa, req.query_tokens);
            defer gpa.free(q_bytes);
            try io.writeFile(a, query_path, q_bytes);

            const cmd = try std.fmt.allocPrint(
                a,
                "QUERY {s} {d} {s}\n",
                .{ query_path, req.max_tokens, out_path },
            );
            const t0 = try io.now();
            self.worker_dirty = true;
            worker.writeAll(cmd) catch {
                self.stopServeWorker();
                return error.SubprocessFailed;
            };
            const resp = try self.readProtocolLine(a, "CLS_GEN_OK");
            const wall_ms = ((try io.now()) - t0) * 1000.0;

            return try self.finishGenerateResult(gpa, a, out_path, resp, wall_ms);
        }

        var tmp_tmpl = "/tmp/nano-cls-gen-XXXXXX".*;
        const tmp_dir = std.mem.span(mkdtemp(&tmp_tmpl) orelse return error.TempDirectoryFailed);
        defer _ = rmdir(tmp_dir);

        const in_path = try std.fmt.allocPrintSentinel(a, "{s}/prompt_tokens.bin", .{tmp_dir}, 0);
        defer _ = unlink(in_path);
        const out_path = try std.fmt.allocPrintSentinel(a, "{s}/out_text.txt", .{tmp_dir}, 0);
        defer _ = unlink(out_path);

        const pfx = if (req.prefix_tokens.len > 0) req.prefix_tokens else self.prefix_tokens;
        const combined = try gpa.alloc(u32, pfx.len + req.query_tokens.len);
        defer gpa.free(combined);
        if (pfx.len > 0) @memcpy(combined[0..pfx.len], pfx);
        if (req.query_tokens.len > 0) @memcpy(combined[pfx.len..], req.query_tokens);

        const in_bytes = try encodeTokensLe(gpa, combined);
        defer gpa.free(in_bytes);
        try io.writeFile(a, in_path, in_bytes);

        const max_tok_str = try std.fmt.allocPrint(a, "{d}", .{req.max_tokens});
        var argv_list: std.ArrayList([]const u8) = .empty;
        try argv_list.append(a, self.backend_bin);
        if (self.use_model_flag) {
            try argv_list.appendSlice(a, &.{ "--model", self.model_dir });
        } else {
            try argv_list.append(a, self.model_dir);
        }
        try argv_list.appendSlice(a, &.{
            "--prompt-tokens-file",
            in_path,
            "--max-tokens",
            max_tok_str,
            "--raw-output",
            out_path,
        });
        for (self.extra_args) |extra| {
            try argv_list.append(a, extra);
        }

        const t0 = try io.now();
        const res = try runSubprocess(gpa, argv_list.items);
        defer {
            gpa.free(res.stdout);
            gpa.free(res.stderr);
        }
        const wall_ms = ((try io.now()) - t0) * 1000.0;

        return try self.finishGenerateResult(gpa, a, out_path, res.stdout, wall_ms);
    }

    pub fn memoryStats(self: *const SubprocessAdapter) adapter_mod.MemoryStats {
        const phys = if (self.last_phys_footprint_bytes > 0)
            self.last_phys_footprint_bytes
        else
            metal.physFootprintBytes();
        return .{
            .warm_live_bytes = self.last_warm_live_bytes,
            .metal_idle_bytes = self.metal_idle_bytes,
            .metal_current_bytes = self.last_metal_current_bytes,
            .metal_recommended_max_bytes = 0,
            .phys_footprint_bytes = phys,
        };
    }

    // ---- ClsAdapter VTable thunks ----

    fn vtInfo(ptr: *anyopaque) adapter_mod.ModelInfo {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return self.modelInfo();
    }

    fn vtTokenizer(ptr: *anyopaque) *const tokenizer_mod.Tokenizer {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return &self.tok;
    }

    fn vtWarmup(ptr: *anyopaque) anyerror!void {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        if (self.use_serve) {
            _ = try self.ensureServeWorker();
        }
    }

    fn vtRunTelemetry(
        ptr: *anyopaque,
        gpa: Allocator,
        cls_cfg: config.Config,
        tokens: []const u32,
        spans: []const tokenizer_mod.ByteSpan,
        source_bytes: []const u8,
    ) anyerror!adapter_mod.TelemetryPassResult {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return self.runTelemetryPass(gpa, cls_cfg, tokens, spans, source_bytes);
    }

    fn vtPreparePrefix(
        ptr: *anyopaque,
        gpa: Allocator,
        prefix_tokens: []const u32,
    ) anyerror!adapter_mod.PreparePrefixResult {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return self.preparePrefix(gpa, prefix_tokens);
    }

    fn vtRollback(ptr: *anyopaque) anyerror!f64 {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return self.rollbackPrefix();
    }

    fn vtGenerate(
        ptr: *anyopaque,
        gpa: Allocator,
        req: adapter_mod.GenerateRequest,
    ) anyerror!adapter_mod.GenerateResult {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return self.generateTokens(gpa, req);
    }

    fn vtMemoryStats(ptr: *anyopaque) adapter_mod.MemoryStats {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        return self.memoryStats();
    }

    fn vtDeinit(ptr: *anyopaque) void {
        const self: *SubprocessAdapter = @ptrCast(@alignCast(ptr));
        self.destroy();
    }

    const vtable: adapter_mod.ClsAdapter.VTable = .{
        .info = vtInfo,
        .tokenizer = vtTokenizer,
        .warmup = vtWarmup,
        .runTelemetry = vtRunTelemetry,
        .preparePrefix = vtPreparePrefix,
        .rollback = vtRollback,
        .generate = vtGenerate,
        .memoryStats = vtMemoryStats,
        .deinit = vtDeinit,
    };
};

// ---------------------------------------------------------------------------
// Unit Tests (Binary Wire Format, Stdout Parsing & Mock Subprocess Round-Trip)
// ---------------------------------------------------------------------------

test "LE u32 token and 24-byte TelemetryRow wire round-trip and validation" {
    const gpa = std.testing.allocator;

    const toks = [_]u32{ 0, 1, 42, 65535, 151935 };
    const tok_bytes = try encodeTokensLe(gpa, &toks);
    defer gpa.free(tok_bytes);
    try std.testing.expectEqual(@as(usize, toks.len * 4), tok_bytes.len);

    const decoded_toks = try decodeTokensLe(gpa, tok_bytes);
    defer gpa.free(decoded_toks);
    try std.testing.expectEqualSlices(u32, &toks, decoded_toks);
    try std.testing.expectError(error.InvalidTokensLength, decodeTokensLe(gpa, tok_bytes[0..3]));

    const rows = [_]router_mod.TelemetryRow{
        .{ .nll_bits = 0.0, .entropy_bits = 2.5, .p1 = 0.6, .p2 = 0.2, .p3 = 0.1, .p4 = 0.05 },
        .{ .nll_bits = 9.25, .entropy_bits = 6.75, .p1 = 0.25, .p2 = 0.20, .p3 = 0.15, .p4 = 0.10 },
    };
    const wire = try encodeTelemetryRowsLe(gpa, &rows);
    defer gpa.free(wire);
    try std.testing.expectEqual(@as(usize, 48), wire.len);

    const parsed_rows = try decodeTelemetryRowsLe(gpa, wire, rows.len);
    defer gpa.free(parsed_rows);
    for (rows, parsed_rows) |a, b| {
        try std.testing.expectEqual(a.nll_bits, b.nll_bits);
        try std.testing.expectEqual(a.entropy_bits, b.entropy_bits);
        try std.testing.expectEqual(a.p1, b.p1);
        try std.testing.expectEqual(a.p2, b.p2);
        try std.testing.expectEqual(a.p3, b.p3);
        try std.testing.expectEqual(a.p4, b.p4);
    }

    // Wrong length fails loud.
    try std.testing.expectError(error.InvalidTelemetryLength, decodeTelemetryRowsLe(gpa, wire, 3));
    try std.testing.expectError(error.InvalidTelemetryLength, decodeTelemetryRowsLe(gpa, wire[0..44], 2));

    // Non-finite telemetry fails loud.
    var bad_wire = try gpa.dupe(u8, wire);
    defer gpa.free(bad_wire);
    std.mem.writeInt(u32, bad_wire[0..4], @bitCast(std.math.nan(f32)), .little);
    try std.testing.expectError(error.NonFiniteTelemetry, decodeTelemetryRowsLe(gpa, bad_wire, 2));
}

test "Subprocess stdout parsers handle CLS_TELEMETRY_OK, CLS_GEN_OK, and JSON lines" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const t1 = parseTelemetryStdout(a, "loading weights...\nCLS_TELEMETRY_OK prefill_ms=42.5 tok_s=1200.0 peak_metal_bytes=12345678\n");
    try std.testing.expectApproxEqAbs(@as(f64, 42.5), t1.prefill_ms.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1200.0), t1.prefill_tok_s.?, 1e-6);
    try std.testing.expectEqual(@as(u64, 12345678), t1.peak_metal_bytes.?);

    const g1 = parseGenStdout(a, "CLS_GEN_OK prefill_ms=11.2 decode_ms=125.0 gen_tokens=20 decode_tok_s=160.0 warm_live_bytes=999999\n");
    try std.testing.expectApproxEqAbs(@as(f64, 11.2), g1.prefill_ms.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 125.0), g1.decode_ms.?, 1e-6);
    try std.testing.expectEqual(@as(u32, 20), g1.gen_tokens.?);
    try std.testing.expectApproxEqAbs(@as(f64, 160.0), g1.decode_tok_s.?, 1e-6);
    try std.testing.expectEqual(@as(u64, 999999), g1.warm_live_bytes.?);

    const g2 = parseGenStdout(a, "{\"prefill_ms\": 8.5, \"decode_ms\": 50.0, \"gen_tokens\": 10, \"decode_tok_s\": 200.0}\n");
    try std.testing.expectApproxEqAbs(@as(f64, 8.5), g2.prefill_ms.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 50.0), g2.decode_ms.?, 1e-6);
    try std.testing.expectEqual(@as(u32, 10), g2.gen_tokens.?);
    try std.testing.expectApproxEqAbs(@as(f64, 200.0), g2.decode_tok_s.?, 1e-6);

    // Non-finite stdout floats (nan / inf) are rejected cleanly.
    const t_nan = parseTelemetryStdout(a, "CLS_TELEMETRY_OK prefill_ms=nan tok_s=inf\n");
    try std.testing.expect(t_nan.prefill_ms == null);
    try std.testing.expect(t_nan.prefill_tok_s == null);
    const g_nan = parseGenStdout(a, "CLS_GEN_OK prefill_ms=inf decode_ms=-inf decode_tok_s=nan tpot_ms=nan ttft_ms=inf\n");
    try std.testing.expect(g_nan.prefill_ms == null);
    try std.testing.expect(g_nan.decode_ms == null);
    try std.testing.expect(g_nan.decode_tok_s == null);
    try std.testing.expect(g_nan.tpot_ms == null);
    try std.testing.expect(g_nan.ttft_ms == null);
}

test "SubprocessAdapter round-trips telemetry and generation against a mock binary" {
    if (comptime builtin.os.tag == .ios) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var tmp_tmpl = "/tmp/nano-cls-mock-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp_tmpl) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);

    const cfg_path = try std.fmt.allocPrintSentinel(a, "{s}/config.json", .{dir}, 0);
    defer _ = unlink(cfg_path);
    try io.writeFile(a, cfg_path, "{\"model_type\":\"mock_external\",\"vocab_size\":16,\"max_position_embeddings\":4096}");

    const tok_path = try std.fmt.allocPrintSentinel(a, "{s}/tokenizer.json", .{dir}, 0);
    defer _ = unlink(tok_path);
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
        \\    "vocab": {"<bos>": 0, "a": 1, "b": 2, "c": 3, "d": 4, "O": 5, "K": 6},
        \\    "merges": []
        \\  }
        \\}
    ;
    try io.writeFile(a, tok_path, mini_tok_json);

    const mock_bin = try std.fmt.allocPrintSentinel(a, "{s}/mock_backend.py", .{dir}, 0);
    defer _ = unlink(mock_bin);
    const mock_script =
        \\#!/usr/bin/env python3
        \\import struct, sys
        \\args = sys.argv[2:]
        \\if "--cls-telemetry" in args:
        \\    if "--custom-flag" not in args:
        \\        sys.exit(3)
        \\    idx = args.index("--cls-telemetry")
        \\    in_p, out_p = args[idx + 1], args[idx + 2]
        \\    raw = open(in_p, "rb").read()
        \\    n = len(raw) // 4
        \\    toks = struct.unpack(f"<{n}I", raw)
        \\    out = bytearray()
        \\    for i, t in enumerate(toks):
        \\        out += struct.pack("<6f", float(i) + 0.5, 2.0, 0.5, 0.25, 0.15, 0.10)
        \\    open(out_p, "wb").write(out)
        \\    print(f"CLS_TELEMETRY_OK prefill_ms=12.5 tok_s=800.0 peak_metal_bytes=4096")
        \\elif "--prompt-tokens-file" in args:
        \\    in_p = args[args.index("--prompt-tokens-file") + 1]
        \\    out_p = args[args.index("--raw-output") + 1]
        \\    raw = open(in_p, "rb").read()
        \\    n = len(raw) // 4
        \\    toks = list(struct.unpack(f"<{n}I", raw))
        \\    extra = "EXTRA" if "--custom-flag" in args else "NOEXTRA"
        \\    open(out_p, "w").write(f"OK:{len(toks)}:{extra}")
        \\    print("CLS_GEN_OK prefill_ms=3.5 decode_ms=10.0 gen_tokens=4 decode_tok_s=400.0")
        \\else:
        \\    sys.exit(2)
        \\
    ;
    try io.writeFile(a, mock_bin, mock_script);
    try std.testing.expectEqual(@as(c_int, 0), chmod(mock_bin, 0o755));

    const extra = [_][]const u8{"--custom-flag"};
    const sub = try SubprocessAdapter.create(gpa, .{
        .backend_kind = .subprocess,
        .backend_bin = mock_bin,
        .model_dir = dir,
        .extra_args = &extra,
    }, null);
    const adp = sub.adapter();
    defer adp.deinit();

    try std.testing.expectEqualStrings("mock_external", adp.info().model_type);
    try std.testing.expectEqual(@as(u32, 16), adp.info().vocab_size);

    const toks = [_]u32{ 1, 2, 3, 4 };
    const spans = [_]tokenizer_mod.ByteSpan{
        .{ .start = 0, .end = 1 },
        .{ .start = 1, .end = 2 },
        .{ .start = 2, .end = 3 },
        .{ .start = 3, .end = 4 },
    };
    var tel = try adp.runTelemetry(gpa, .{}, &toks, &spans, "abcd");
    defer tel.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 4), tel.telemetry.len);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), tel.telemetry[2].nll_bits, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 12.5), tel.prefill_ms, 1e-6);

    _ = try adp.preparePrefix(gpa, &.{ 1, 2 });
    var gen = try adp.generate(gpa, .{
        .query_tokens = &.{ 3, 4 },
        .max_tokens = 8,
    });
    defer gen.deinit(gpa);
    try std.testing.expectEqualStrings("OK:4:EXTRA", gen.gen_text);
    try std.testing.expectEqual(@as(u32, 4), gen.gen_tokens);
    try std.testing.expectApproxEqAbs(@as(f64, 400.0), gen.decode_tok_s, 1e-6);

    // Non-greedy sampling fails loud instead of silently running greedy.
    try std.testing.expectError(
        error.SamplingUnsupportedBySubprocess,
        adp.generate(gpa, .{
            .query_tokens = &.{ 3, 4 },
            .max_tokens = 8,
            .sample = .{ .temperature = 0.7 },
        }),
    );

    // Stateless generic `.subprocess` keeps `supports_zero_clone_rollback == false` and rollback returns 0.0.
    try std.testing.expect(!adp.info().supports_zero_clone_rollback);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), try adp.rollback(), 1e-9);
}

test "Subprocess serve protocol parsers handle ready, materialize, rollback, and non-finite rejection" {
    const r1 = parseServeReadyLine("CLS_SERVE_READY metal_idle_bytes=123456789 warm_live_bytes=4096\n");
    try std.testing.expectEqual(@as(u64, 123456789), r1.metal_idle_bytes.?);
    try std.testing.expectEqual(@as(u64, 4096), r1.warm_live_bytes.?);

    const m1 = parseMaterializeStdout(
        "CLS_MATERIALIZE_OK hippo_pos=1536 materialize_ms=42.25 saved_bytes=65536 warm_live_bytes=131072 metal_current_bytes=987654321\n",
    );
    try std.testing.expectEqual(@as(u32, 1536), m1.hippo_pos.?);
    try std.testing.expectApproxEqAbs(@as(f64, 42.25), m1.materialize_ms.?, 1e-6);
    try std.testing.expectEqual(@as(u64, 65536), m1.saved_bytes.?);
    try std.testing.expectEqual(@as(u64, 131072), m1.warm_live_bytes.?);
    try std.testing.expectEqual(@as(u64, 987654321), m1.metal_current_bytes.?);

    const m_nan = parseMaterializeStdout("CLS_MATERIALIZE_OK materialize_ms=nan\n");
    try std.testing.expect(m_nan.materialize_ms == null);

    const rb1 = parseRollbackStdout("CLS_ROLLBACK_OK rollback_us=19.5 hippo_pos=1536\n");
    try std.testing.expectApproxEqAbs(@as(f64, 19.5), rb1.rollback_us.?, 1e-6);
    try std.testing.expectEqual(@as(u32, 1536), rb1.hippo_pos.?);

    const rb_inf = parseRollbackStdout("CLS_ROLLBACK_OK rollback_us=inf hippo_pos=10\n");
    try std.testing.expect(rb_inf.rollback_us == null);
    try std.testing.expectEqual(@as(u32, 10), rb_inf.hippo_pos.?);
}

test "SubprocessAdapter persistent --cls-serve worker reuses single PID with O(1) rollback and clean QUIT" {
    if (comptime builtin.os.tag == .ios) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var tmp_tmpl = "/tmp/nano-cls-srvtest-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp_tmpl) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);

    const cfg_path = try std.fmt.allocPrintSentinel(a, "{s}/config.json", .{dir}, 0);
    defer _ = unlink(cfg_path);
    try io.writeFile(a, cfg_path, "{\"model_type\":\"muse_glimmer_text\",\"vocab_size\":16,\"max_position_embeddings\":8192}");

    const tok_path = try std.fmt.allocPrintSentinel(a, "{s}/tokenizer.json", .{dir}, 0);
    defer _ = unlink(tok_path);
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
        \\    "vocab": {"<bos>": 0, "a": 1, "b": 2, "c": 3, "d": 4, "O": 5, "K": 6},
        \\    "merges": []
        \\  }
        \\}
    ;
    try io.writeFile(a, tok_path, mini_tok_json);

    const pids_log = try std.fmt.allocPrintSentinel(a, "{s}/pids.log", .{dir}, 0);
    defer _ = unlink(pids_log);
    const events_log = try std.fmt.allocPrintSentinel(a, "{s}/events.log", .{dir}, 0);
    defer _ = unlink(events_log);

    const mock_bin = try std.fmt.allocPrintSentinel(a, "{s}/mock_serve.py", .{dir}, 0);
    defer _ = unlink(mock_bin);
    const mock_script =
        \\#!/usr/bin/env python3
        \\import os, struct, sys
        \\
        \\args = sys.argv[1:]
        \\if "--cls-serve" not in args:
        \\    sys.exit(2)
        \\if "--model" not in args or "--custom-serve" not in args:
        \\    sys.exit(3)
        \\if "--max-seq" not in args or args[args.index("--max-seq") + 1] != "2048":
        \\    sys.exit(4)
        \\
        \\log_dir = args[args.index("--model") + 1]
        \\if "--fail-ready" in args:
        \\    print("booting worker...", flush=True)
        \\    print("CLS_ERROR weight_load_failed", flush=True)
        \\    sys.exit(1)
        \\
        \\with open(os.path.join(log_dir, "pids.log"), "a") as pf:
        \\    pf.write(f"{os.getpid()}\n")
        \\
        \\def log_event(msg):
        \\    with open(os.path.join(log_dir, "events.log"), "a") as ef:
        \\        ef.write(msg + "\n")
        \\
        \\# Emit benign non-protocol chatter before CLS_SERVE_READY.
        \\print("loading model weights into Metal...", flush=True)
        \\print("CLS_SERVE_READY metal_idle_bytes=2097152 warm_live_bytes=4096", flush=True)
        \\
        \\hippo_tokens = []
        \\materialized = False
        \\dirty = False
        \\
        \\for raw_line in sys.stdin:
        \\    line = raw_line.strip()
        \\    if not line:
        \\        continue
        \\    parts = line.split()
        \\    cmd = parts[0]
        \\    if cmd == "TELEMETRY":
        \\        in_p, out_p, chunk_s, max_seq_s = parts[1], parts[2], parts[3], parts[4]
        \\        raw = open(in_p, "rb").read()
        \\        n = len(raw) // 4
        \\        toks = list(struct.unpack(f"<{n}I", raw))
        \\        log_event(f"TELEMETRY:{n}:{chunk_s}:{max_seq_s}")
        \\        out = bytearray()
        \\        for i, _ in enumerate(toks):
        \\            out += struct.pack("<6f", float(i) + 0.5, 2.0, 0.5, 0.25, 0.15, 0.10)
        \\        open(out_p, "wb").write(out)
        \\        materialized = False
        \\        dirty = False
        \\        print("CLS_TELEMETRY_OK prefill_ms=14.25 tok_s=900.5 peak_metal_bytes=8192", flush=True)
        \\    elif cmd == "MATERIALIZE":
        \\        pfx_p = parts[1]
        \\        raw = open(pfx_p, "rb").read()
        \\        n = len(raw) // 4
        \\        hippo_tokens = list(struct.unpack(f"<{n}I", raw))
        \\        if 999 in hippo_tokens:
        \\            log_event("MATERIALIZE_ERR")
        \\            print("CLS_ERROR invalid_prefix_token", flush=True)
        \\            continue
        \\        if 777 in hippo_tokens:
        \\            print(f"CLS_MATERIALIZE_OK hippo_pos={n + 1} materialize_ms=1.0", flush=True)
        \\            continue
        \\        materialized = True
        \\        dirty = False
        \\        log_event(f"MATERIALIZE:{','.join(str(t) for t in hippo_tokens)}")
        \\        print(f"CLS_MATERIALIZE_OK hippo_pos={n} materialize_ms=7.5 saved_bytes=16384 warm_live_bytes=32768 metal_current_bytes=4194304", flush=True)
        \\    elif cmd == "ROLLBACK":
        \\        if not materialized:
        \\            print("CLS_ERROR not_materialized", flush=True)
        \\            continue
        \\        dirty = False
        \\        log_event("ROLLBACK")
        \\        print(f"CLS_ROLLBACK_OK rollback_us=18.75 hippo_pos={len(hippo_tokens)}", flush=True)
        \\    elif cmd == "QUERY":
        \\        q_p, max_tok_s, out_p = parts[1], parts[2], parts[3]
        \\        raw = open(q_p, "rb").read()
        \\        n = len(raw) // 4
        \\        qtoks = list(struct.unpack(f"<{n}I", raw))
        \\        if materialized and dirty:
        \\            print("CLS_ERROR StateNotRolledBack", flush=True)
        \\            continue
        \\        log_event(f"QUERY:{','.join(str(t) for t in qtoks)}:{max_tok_s}")
        \\        if 888 in qtoks:
        \\            print("CLS_ERROR query_oom", flush=True)
        \\            continue
        \\        dirty = True
        \\        open(out_p, "w").write(f"Q:{','.join(str(t) for t in qtoks)}|PFX:{len(hippo_tokens)}|MAX:{max_tok_s}")
        \\        print("CLS_GEN_OK prefill_ms=2.5 decode_ms=12.0 gen_tokens=5 decode_tok_s=333.33 warm_live_bytes=32768 metal_current_bytes=4200000 phys_footprint_bytes=5000000", flush=True)
        \\    elif cmd == "QUIT":
        \\        log_event("QUIT")
        \\        sys.exit(0)
        \\    else:
        \\        print(f"CLS_ERROR unknown_cmd_{cmd}", flush=True)
        \\
    ;
    try io.writeFile(a, mock_bin, mock_script);
    try std.testing.expectEqual(@as(c_int, 0), chmod(mock_bin, 0o755));

    // Verify auto-detection rules for `use_serve` / `supports_zero_clone_rollback`.
    {
        const sub_generic = try SubprocessAdapter.create(gpa, .{
            .backend_kind = .subprocess,
            .backend_bin = mock_bin,
            .model_dir = dir,
        }, null);
        const adp_generic = sub_generic.adapter();
        defer adp_generic.deinit();
        try std.testing.expect(!adp_generic.info().supports_zero_clone_rollback);

        const sub_glimmer = try SubprocessAdapter.create(gpa, .{
            .backend_kind = .glimmer,
            .backend_bin = mock_bin,
            .model_dir = dir,
        }, null);
        const adp_glimmer = sub_glimmer.adapter();
        defer adp_glimmer.deinit();
        try std.testing.expect(adp_glimmer.info().supports_zero_clone_rollback);

        const sub_named = try SubprocessAdapter.create(gpa, .{
            .backend_kind = .subprocess,
            .backend_bin = "/nonexistent/nano-nemochonk",
            .model_dir = dir,
        }, null);
        const adp_named = sub_named.adapter();
        defer adp_named.deinit();
        try std.testing.expect(adp_named.info().supports_zero_clone_rollback);
    }

    // Main persistent worker round-trip: telemetry -> preparePrefix -> generate #1 -> rollback -> generate #2 -> deinit.
    {
        const extra = [_][]const u8{"--custom-serve"};
        const sub = try SubprocessAdapter.create(gpa, .{
            .backend_kind = .subprocess,
            .backend_bin = mock_bin,
            .model_dir = dir,
            .extra_args = &extra,
            .max_seq = 2048,
            .use_model_flag = true,
            .use_serve = true,
        }, null);
        const adp = sub.adapter();
        defer adp.deinit();

        try std.testing.expect(adp.info().supports_zero_clone_rollback);

        // Rollback before materialize must fail loud with error.NoActiveCheckpoint.
        try std.testing.expectError(error.NoActiveCheckpoint, adp.rollback());

        // 1. Telemetry pass (spawns persistent worker lazily).
        const ctx_toks = [_]u32{ 1, 2, 3, 4 };
        const spans = [_]tokenizer_mod.ByteSpan{
            .{ .start = 0, .end = 1 },
            .{ .start = 1, .end = 2 },
            .{ .start = 2, .end = 3 },
            .{ .start = 3, .end = 4 },
        };
        var tel = try adp.runTelemetry(gpa, .{ .chunk_size = 256 }, &ctx_toks, &spans, "abcd");
        defer tel.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 4), tel.telemetry.len);
        try std.testing.expectApproxEqAbs(@as(f32, 2.5), tel.telemetry[2].nll_bits, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, 14.25), tel.prefill_ms, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, 900.5), tel.prefill_tok_s, 1e-6);
        try std.testing.expectEqual(@as(u64, 8192), tel.peak_metal_bytes);
        try std.testing.expectEqual(@as(u64, 2097152), adp.memoryStats().metal_idle_bytes);

        // 2. Materialize Hippocampus prefix once (`hippo_prefill_calls == 1`).
        const pfx = [_]u32{ 10, 20, 30 };
        const prep = try adp.preparePrefix(gpa, &pfx);
        try std.testing.expectApproxEqAbs(@as(f64, 7.5), prep.materialize_ms, 1e-6);
        try std.testing.expectEqual(@as(u64, 32768), prep.warm_live_bytes);
        try std.testing.expectEqual(@as(u64, 4194304), prep.post_mat_metal_bytes);

        // 3. Query #1: even when `prefix_tokens` is passed alongside `query_tokens`,
        //    serve mode MUST send ONLY `query_tokens` (and NOT re-materialize!).
        var gen1 = try adp.generate(gpa, .{
            .prefix_tokens = &pfx,
            .query_tokens = &.{ 41, 42 },
            .max_tokens = 16,
        });
        defer gen1.deinit(gpa);
        try std.testing.expectEqualStrings("Q:41,42|PFX:3|MAX:16", gen1.gen_text);
        try std.testing.expectEqual(@as(u32, 5), gen1.gen_tokens);
        try std.testing.expectApproxEqAbs(@as(f64, 2.5), gen1.query_prefill_ms, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, 333.33), gen1.decode_tok_s, 1e-6);

        // 4. O(1) zero-clone rollback returns exact `rollback_us`.
        const rb_us = try adp.rollback();
        try std.testing.expectApproxEqAbs(@as(f64, 18.75), rb_us, 1e-6);

        // 5. Query #2 after rollback: again sends ONLY query tokens!
        var gen2 = try adp.generate(gpa, .{
            .query_tokens = &.{ 51, 52, 53 },
            .max_tokens = 8,
        });
        defer gen2.deinit(gpa);
        try std.testing.expectEqualStrings("Q:51,52,53|PFX:3|MAX:8", gen2.gen_text);

        // Verify memoryStats reports metal_idle_bytes + updated warm/metal/phys stats.
        const mem = adp.memoryStats();
        try std.testing.expectEqual(@as(u64, 2097152), mem.metal_idle_bytes);
        try std.testing.expectEqual(@as(u64, 32768), mem.warm_live_bytes);
        try std.testing.expectEqual(@as(u64, 4200000), mem.metal_current_bytes);
        try std.testing.expectEqual(@as(u64, 5000000), mem.phys_footprint_bytes);

        // Non-greedy sampling still fails loud in serve mode.
        try std.testing.expectError(
            error.SamplingUnsupportedBySubprocess,
            adp.generate(gpa, .{
                .query_tokens = &.{51},
                .max_tokens = 4,
                .sample = .{ .temperature = 0.5 },
            }),
        );
    }

    // After `adp.deinit()`: verify exactly 1 worker PID was spawned, it received QUIT,
    // MATERIALIZE happened exactly once, and the child was reaped with zero zombie!
    const pids_raw = try adapter_mod.readFileAlloc(gpa, pids_log, 4096);
    defer gpa.free(pids_raw);
    var pid_count: usize = 0;
    var worker_pid: std.c.pid_t = -1;
    var pid_lines = std.mem.tokenizeScalar(u8, pids_raw, '\n');
    while (pid_lines.next()) |line| {
        const t = std.mem.trim(u8, line, " \t\r");
        if (t.len == 0) continue;
        pid_count += 1;
        worker_pid = try std.fmt.parseInt(std.c.pid_t, t, 10);
    }
    try std.testing.expectEqual(@as(usize, 1), pid_count);
    try std.testing.expect(worker_pid > 0);

    var wstatus: c_int = 0;
    const reap_check = std.c.waitpid(worker_pid, &wstatus, std.c.W.NOHANG);
    try std.testing.expectEqual(@as(std.c.pid_t, -1), reap_check);
    try std.testing.expectEqual(@intFromEnum(std.c.E.CHILD), std.c._errno().*);

    const events_raw = try adapter_mod.readFileAlloc(gpa, events_log, 65536);
    defer gpa.free(events_raw);
    try std.testing.expectEqualStrings(
        "TELEMETRY:4:256:2048\n" ++
            "MATERIALIZE:10,20,30\n" ++
            "QUERY:41,42:16\n" ++
            "ROLLBACK\n" ++
            "QUERY:51,52,53:8\n" ++
            "QUIT\n",
        events_raw,
    );

    // Direct caller calling `generate` without `preparePrefix` auto-materializes seamlessly,
    // and `CLS_ERROR ...` on RPC fails loud with `error.SubprocessFailed` + clean teardown.
    {
        const extra = [_][]const u8{"--custom-serve"};
        const sub = try SubprocessAdapter.create(gpa, .{
            .backend_kind = .subprocess,
            .backend_bin = mock_bin,
            .model_dir = dir,
            .extra_args = &extra,
            .max_seq = 2048,
            .use_model_flag = true,
            .use_serve = true,
        }, null);
        const adp = sub.adapter();
        defer adp.deinit();

        var gen = try adp.generate(gpa, .{
            .prefix_tokens = &.{ 1, 2 },
            .query_tokens = &.{3},
            .max_tokens = 4,
        });
        defer gen.deinit(gpa);
        try std.testing.expectEqualStrings("Q:3|PFX:2|MAX:4", gen.gen_text);

        // Consecutive `generate` with identical prefix WITHOUT explicit `rollback()` MUST
        // auto-rollback via `worker_dirty` instead of hitting `StateNotRolledBack`!
        var gen_again = try adp.generate(gpa, .{
            .prefix_tokens = &.{ 1, 2 },
            .query_tokens = &.{4},
            .max_tokens = 4,
        });
        defer gen_again.deinit(gpa);
        try std.testing.expectEqualStrings("Q:4|PFX:2|MAX:4", gen_again.gen_text);

        // Empty-prefix `preparePrefix(&.{})` switches cleanly off previous tenant's KV (`PFX:0`).
        _ = try adp.preparePrefix(gpa, &.{});
        var gen_empty = try adp.generate(gpa, .{
            .prefix_tokens = &.{},
            .query_tokens = &.{5},
            .max_tokens = 4,
        });
        defer gen_empty.deinit(gpa);
        try std.testing.expectEqualStrings("Q:5|PFX:0|MAX:4", gen_empty.gen_text);

        // Telemetry clears cached `prefix_tokens`, so a subsequent cold query uses `PFX:0`.
        _ = try adp.preparePrefix(gpa, &.{ 1, 2 });
        var tel2 = try adp.runTelemetry(gpa, .{ .chunk_size = 256 }, &.{ 1, 2 }, &.{
            .{ .start = 0, .end = 1 },
            .{ .start = 1, .end = 2 },
        }, "ab");
        defer tel2.deinit(gpa);
        var gen_post_tel = try adp.generate(gpa, .{
            .prefix_tokens = &.{},
            .query_tokens = &.{6},
            .max_tokens = 4,
        });
        defer gen_post_tel.deinit(gpa);
        try std.testing.expectEqualStrings("Q:6|PFX:0|MAX:4", gen_post_tel.gen_text);

        // Desynced `hippo_pos` on MATERIALIZE fails loud and tears down worker.
        try std.testing.expectError(error.SubprocessFailed, adp.preparePrefix(gpa, &.{ 777, 1 }));

        // Trigger CLS_ERROR on QUERY -> must fail loud and tear down worker cleanly.
        try std.testing.expectError(
            error.SubprocessFailed,
            adp.generate(gpa, .{
                .query_tokens = &.{888},
                .max_tokens = 4,
            }),
        );
    }

    // `CLS_ERROR ...` during startup handshake fails loud with `error.SubprocessFailed`.
    {
        const extra = [_][]const u8{ "--custom-serve", "--fail-ready" };
        const sub = try SubprocessAdapter.create(gpa, .{
            .backend_kind = .subprocess,
            .backend_bin = mock_bin,
            .model_dir = dir,
            .extra_args = &extra,
            .max_seq = 2048,
            .use_model_flag = true,
            .use_serve = true,
        }, null);
        const adp = sub.adapter();
        defer adp.deinit();

        try std.testing.expectError(error.SubprocessFailed, adp.preparePrefix(gpa, &.{ 1, 2 }));
    }
}
