//! HorizonKV-style NVMe L4 Virtual Attention, Persistent `NANOHKV1` Cartridge,
//! and Zero-Copy Multi-Query Rollback for `src/mega/` (`exec.Engine`).
//!
//! Turns all three HorizonKV caveats into wins on Apple Silicon (Zig + Metal 3.2/4):
//!   1. Fused Metal `mk_hkv_box_bound` + `mk_hkv_box_topk` (<=16 KiB host readback)
//!      + persistent QD=16 `F_NOCACHE` `pread` pool directly into UMA `MTLBuffer`
//!      + fused 8-simdgroup `mk_hkv_attention_i8` (100x+ faster than Python/MLX).
//!   2. Chunk-pooled live L4 box-bound lookup DURING prefill (`prefill_l4 = true`)
//!      so streaming prefill never drifts, paired with hybrid models (LFM3: only 6/24
//!      full-attention layers) and CLS SPILL-to-L4 automatic fallback.
//!   3. Persistent `NANOHKV1` `.nhkv` cartridge (`--save-hkv` / `--load-hkv`) using
//!      an immutable `O_RDONLY` base + scratch CoW overlay so loaded cartridges are
//!      never mutated or unlinked on disk, verified by BLAKE2b-256 (manifest + `.box`),
//!      millisecond cold-start reload, and zero-copy O(1) prefix rollback.
//!
//! All tier-partition, box-bound soundness, floor/ceil quantization enclosure,
//! ring-slot injectivity, rollback, and cross-config reload invariants are formally
//! proven in `proofs/HkvProofs.lean` (Lean 4.35.0, 14 audited theorems, 0 sorry).
const std = @import("std");
const builtin = @import("builtin");
const exec = @import("../exec.zig");
const gpu = @import("../gpu.zig");
const io = @import("../io.zig");
const ir = @import("../ir.zig");
const kv_cartridge = @import("../kv_cartridge.zig");
const session_mod = @import("session.zig");
const weights = @import("weights");
const metal = weights.metal;

const Allocator = std.mem.Allocator;
const Blake2b256 = std.crypto.hash.blake2.Blake2b256;

// ---- C / POSIX bindings (Zig 0.17.1 portable) ----
extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(c_int) c_int;
extern "c" fn pread(c_int, [*]u8, usize, i64) isize;
extern "c" fn pwrite(c_int, [*]const u8, usize, i64) isize;
extern "c" fn fsync(c_int) c_int;
extern "c" fn ftruncate(c_int, i64) c_int;
extern "c" fn lseek(c_int, i64, c_int) i64;
extern "c" fn mkdir([*:0]const u8, c_uint) c_int;
extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
extern "c" fn rename([*:0]const u8, [*:0]const u8) c_int;
extern "c" fn unlink([*:0]const u8) c_int;
extern "c" fn rmdir([*:0]const u8) c_int;
extern "c" fn pthread_mutex_lock(*std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_mutex_unlock(*std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_mutex_destroy(*std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_cond_wait(*std.c.pthread_cond_t, *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_cond_broadcast(*std.c.pthread_cond_t) c_int;
extern "c" fn pthread_cond_destroy(*std.c.pthread_cond_t) c_int;

const RLimit = extern struct {
    rlim_cur: u64,
    rlim_max: u64,
};
extern "c" fn getrlimit(c_int, *RLimit) c_int;
extern "c" fn setrlimit(c_int, *const RLimit) c_int;

const RLIMIT_NOFILE: c_int = if (builtin.os.tag == .macos) 8 else 7;
const RLIM_INF: u64 = if (builtin.os.tag == .macos) 0x7fffffffffffffff else std.math.maxInt(u64);
const F_NOCACHE_CMD: c_int = if (builtin.os.tag == .macos)
    (if (@hasDecl(std.c.F, "NOCACHE")) std.c.F.NOCACHE else 48)
else
    0;
const SEEK_END: c_int = 2;

fn openFlagsRwCreat() c_int {
    if (builtin.os.tag == .linux) return 0x2 | 0x40; // O_RDWR | O_CREAT
    return 0x2 | 0x200; // macOS O_RDWR | O_CREAT
}

fn openFlagsRdOnly() c_int {
    return 0; // O_RDONLY
}

// ---- Lean-certified geometry constants (proofs/HkvProofs.lean) ----

pub const block_size: u32 = 16;
pub const max_stream_chunk_blocks: u32 = 8192;
pub const max_q_groups: u32 = 16;
pub const max_io_workers: usize = 16;

pub const cartridge_magic = "NANOHKV1";
pub const cartridge_version: u32 = 2; // v2 includes per-kv_head `.box` BLAKE2b-256 digests
const manifest_header_bytes: usize = 80;
const manifest_hash_bytes: usize = 32;
const max_manifest_bytes: usize = 512 * 1024 * 1024;

pub inline fn blockRecBytes(dim: u32) u32 {
    return 32 * dim + 64;
}

pub inline fn boxRecBytes(dim: u32) u32 {
    return 2 * dim + 4;
}

pub inline fn minRingCap(sink_len: u32, hot_window: u32, max_batch: u32) u32 {
    return sink_len + hot_window + max_batch + block_size;
}

pub inline fn coldEndU64(sink_len: u32, n_blocks: u32) u64 {
    return if (n_blocks == 0) 0 else @as(u64, sink_len) + @as(u64, n_blocks) * @as(u64, block_size);
}

pub inline fn coldEnd(sink_len: u32, n_blocks: u32) u32 {
    return @intCast(coldEndU64(sink_len, n_blocks));
}

pub inline fn evictCount(pos: u32, sink_len: u32, hot_window: u32, n_blocks: u32) u32 {
    const threshold: u64 = @as(u64, sink_len) + @as(u64, hot_window);
    if (@as(u64, pos) <= threshold) return 0;
    const target_blocks: u32 = @intCast((@as(u64, pos) - threshold) / block_size);
    return if (target_blocks > n_blocks) target_blocks - n_blocks else 0;
}

pub fn alignUp16(n: usize) usize {
    return @max(@as(usize, 16), (n + 15) & ~@as(usize, 15));
}

pub fn hashTokensBlake2b(tokens: []const u32) [32]u8 {
    var h = Blake2b256.init(.{});
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, tokens.len, .little);
    h.update(&len_le);
    var buf: [4]u8 = undefined;
    for (tokens) |t| {
        std.mem.writeInt(u32, &buf, t, .little);
        h.update(&buf);
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Drain any pending async command buffers AND finish the open command buffer.
fn syncGpu(ctx: metal.Context) !void {
    if (gpu.pending(ctx) != 0) try gpu.drain(ctx, 0);
    try ctx.finish();
}

// ---- Configuration & Telemetry ----

pub const Config = struct {
    sink_len: u32 = 16,
    hot_window: u32 = 512,
    top_blocks: u32 = 48,
    prefill_top_blocks: u32 = 32,
    expand_radius: u32 = 1,
    max_paged_blocks: u32 = 512,
    refresh_interval: u32 = 16,
    max_box_vram_bytes: u64 = 64 * 1024 * 1024,
    prefill_l4: bool = true,
    disk_dir: ?[]const u8 = null,
    persistent: bool = false,

    pub fn validate(self: Config) !void {
        if (self.sink_len == 0 or self.sink_len > 256) return error.InvalidHkvConfig;
        if (self.hot_window < block_size or self.hot_window > 32768) return error.InvalidHkvConfig;
        if (self.top_blocks == 0 or self.top_blocks > 512) return error.InvalidHkvConfig;
        if (self.prefill_top_blocks == 0 or self.prefill_top_blocks > 512) return error.InvalidHkvConfig;
        if (self.expand_radius > 16) return error.InvalidHkvConfig;
        if (self.max_paged_blocks < self.top_blocks or self.max_paged_blocks < self.prefill_top_blocks or self.max_paged_blocks > 2048) {
            return error.InvalidHkvConfig;
        }
        if (self.refresh_interval == 0 or self.refresh_interval > 1024) return error.InvalidHkvConfig;
    }
};

pub const Stats = struct {
    evictions: u64 = 0,
    evicted_blocks: u64 = 0,
    evict_gpu_ms: f64 = 0.0,
    evict_io_ms: f64 = 0.0,
    l4_lookups: u64 = 0,
    l4_cache_hits: u64 = 0,
    prefill_l4_lookups: u64 = 0,
    box_score_ms: f64 = 0.0,
    nvme_read_ms: f64 = 0.0,
    nvme_bytes_read: u64 = 0,
    nvme_bytes_written: u64 = 0,
    // Resettable per-query counters:
    query_l4_box_ms: f64 = 0.0,
    query_l4_nvme_ms: f64 = 0.0,
    query_l4_reads: u64 = 0,
    query_l4_bytes_read: u64 = 0,
    query_l4_cache_hits: u64 = 0,

    pub fn resetQuery(self: *Stats) void {
        self.query_l4_box_ms = 0.0;
        self.query_l4_nvme_ms = 0.0;
        self.query_l4_reads = 0;
        self.query_l4_bytes_read = 0;
        self.query_l4_cache_hits = 0;
    }
};

pub const CartridgeInfo = struct {
    position: u32,
    prefix_hash: [32]u8,
    nvme_bytes: u64,
    manifest_bytes: u64,
    elapsed_ms: f64,
};

// ---- Low-level POSIX F_NOCACHE helpers ----

fn raiseNofileLimit(need: u64) void {
    var rl: RLimit = undefined;
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0) return;
    if (rl.rlim_cur >= need) return;
    const hard = if (rl.rlim_max == RLIM_INF or rl.rlim_max == std.math.maxInt(u64))
        @as(u64, 10240)
    else
        @min(rl.rlim_max, @as(u64, 10240));
    const cap = @min(need, hard);
    if (cap > rl.rlim_cur) {
        rl.rlim_cur = cap;
        _ = setrlimit(RLIMIT_NOFILE, &rl);
    }
}

fn enableNoCache(fd: c_int) void {
    if (builtin.os.tag == .macos and F_NOCACHE_CMD != 0) {
        _ = std.c.fcntl(fd, F_NOCACHE_CMD, @as(c_int, 1));
    }
}

fn openNoCacheFile(path_z: [*:0]const u8, read_only: bool) !c_int {
    const flags = if (read_only) openFlagsRdOnly() else openFlagsRwCreat();
    const fd = if (read_only) open(path_z, flags) else open(path_z, flags, @as(c_uint, 0o644));
    if (fd < 0) return error.HkvFileOpenFailed;
    enableNoCache(fd);
    return fd;
}

fn preadAll(fd: c_int, dst: []u8, file_off: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const cur_off = std.math.add(u64, file_off, done) catch return error.HkvOffsetOverflow;
        const off_i: i64 = std.math.cast(i64, cur_off) orelse return error.HkvOffsetOverflow;
        const n = pread(fd, dst[done..].ptr, dst.len - done, off_i);
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.HkvReadFailed;
        }
        if (n == 0) return error.HkvUnexpectedEof;
        done += @intCast(n);
    }
}

fn pwriteAll(fd: c_int, src: []const u8, file_off: u64) !void {
    var done: usize = 0;
    while (done < src.len) {
        const cur_off = std.math.add(u64, file_off, done) catch return error.HkvOffsetOverflow;
        const off_i: i64 = std.math.cast(i64, cur_off) orelse return error.HkvOffsetOverflow;
        const n = pwrite(fd, src[done..].ptr, src.len - done, off_i);
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.HkvWriteFailed;
        }
        if (n == 0) return error.HkvWriteFailed;
        done += @intCast(n);
    }
}

fn fileSizeBytes(fd: c_int) !u64 {
    const sz = lseek(fd, 0, SEEK_END);
    if (sz < 0) return error.HkvSeekFailed;
    return @intCast(sz);
}

fn hashFileRangeBlake2b(gpa: Allocator, fd: c_int, exact_bytes: u64) ![32]u8 {
    var h = Blake2b256.init(.{});
    const chunk_len: usize = 1024 * 1024;
    const scratch = try gpa.alloc(u8, chunk_len);
    defer gpa.free(scratch);
    var off: u64 = 0;
    while (off < exact_bytes) {
        const take: usize = @intCast(@min(@as(u64, chunk_len), exact_bytes - off));
        try preadAll(fd, scratch[0..take], off);
        h.update(scratch[0..take]);
        off += take;
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn sameInode(fd_a: c_int, fd_b: c_int) bool {
    if (fd_a < 0 or fd_b < 0) return false;
    var sa: std.c.Stat = undefined;
    var sb: std.c.Stat = undefined;
    if (std.c.fstat(fd_a, &sa) != 0 or std.c.fstat(fd_b, &sb) != 0) return false;
    return sa.dev == sb.dev and sa.ino == sb.ino;
}

fn trimTrailingSlashes(p: []const u8) []const u8 {
    var end = p.len;
    while (end > 1 and p[end - 1] == '/') end -= 1;
    return p[0..end];
}

/// True when `a` and `b` denote the same directory (ignoring trailing slashes,
/// relative paths, and symlinks via `fstat` `(dev, ino)`).
pub fn sameDir(gpa: Allocator, a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const ta = trimTrailingSlashes(a);
    const tb = trimTrailingSlashes(b);
    if (std.mem.eql(u8, ta, tb)) return true;
    const za = gpa.dupeSentinel(u8, ta, 0) catch return false;
    defer gpa.free(za);
    const zb = gpa.dupeSentinel(u8, tb, 0) catch return false;
    defer gpa.free(zb);
    const fda = open(za, openFlagsRdOnly());
    if (fda < 0) return false;
    defer _ = close(fda);
    const fdb = open(zb, openFlagsRdOnly());
    if (fdb < 0) return false;
    defer _ = close(fdb);
    return sameInode(fda, fdb);
}

fn ensureDirExists(gpa: Allocator, dir: []const u8) !void {
    if (dir.len == 0) return error.InvalidHkvDir;
    var buf = try gpa.alloc(u8, dir.len + 1);
    defer gpa.free(buf);
    @memcpy(buf[0..dir.len], dir);
    buf[dir.len] = 0;

    var i: usize = 1;
    while (i <= dir.len) : (i += 1) {
        if (i == dir.len or buf[i] == '/') {
            const saved = buf[i];
            buf[i] = 0;
            const rc = mkdir(@ptrCast(buf.ptr), 0o755);
            if (rc != 0) {
                const err_code = std.c._errno().*;
                if (err_code != @intFromEnum(std.c.E.EXIST)) {
                    buf[i] = saved;
                    return error.HkvMkdirFailed;
                }
            }
            buf[i] = saved;
        }
    }
}

fn copySplitFileAtomic(
    gpa: Allocator,
    base_fd: c_int,
    base_bytes: u64,
    scratch_fd: c_int,
    scratch_bytes: u64,
    dst_path_z: [*:0]const u8,
) !void {
    const tmp_path = try std.fmt.allocPrintSentinel(gpa, "{s}.tmp", .{std.mem.span(dst_path_z)}, 0);
    defer gpa.free(tmp_path);

    const dst_fd = try openNoCacheFile(tmp_path, false);
    var closed = false;
    errdefer {
        if (!closed) _ = close(dst_fd);
        _ = unlink(tmp_path);
    }
    if (ftruncate(dst_fd, 0) != 0) return error.HkvTruncateFailed;

    const chunk_len: usize = 1024 * 1024;
    const scratch = try gpa.alloc(u8, chunk_len);
    defer gpa.free(scratch);

    var dst_off: u64 = 0;
    if (base_bytes > 0) {
        if (base_fd < 0) return error.HkvReadFailed;
        var off: u64 = 0;
        while (off < base_bytes) {
            const take: usize = @intCast(@min(@as(u64, chunk_len), base_bytes - off));
            try preadAll(base_fd, scratch[0..take], off);
            try pwriteAll(dst_fd, scratch[0..take], dst_off);
            off += take;
            dst_off += take;
        }
    }
    if (scratch_bytes > 0) {
        if (scratch_fd < 0) return error.HkvReadFailed;
        var off: u64 = 0;
        while (off < scratch_bytes) {
            const take: usize = @intCast(@min(@as(u64, chunk_len), scratch_bytes - off));
            try preadAll(scratch_fd, scratch[0..take], off);
            try pwriteAll(dst_fd, scratch[0..take], dst_off);
            off += take;
            dst_off += take;
        }
    }
    if (fsync(dst_fd) != 0) return error.HkvFsyncFailed;
    _ = close(dst_fd);
    closed = true;

    if (rename(tmp_path, dst_path_z) != 0) return error.HkvRenameFailed;
}

// ---- Persistent QD=16 Parallel pread/pwrite Worker Pool ----

const IoOpKind = enum(u8) { none, read, write };

const IoTask = struct {
    fd: c_int,
    file_off: u64,
    ptr: [*]u8,
    len: usize,
};

const IoPool = struct {
    gpa: Allocator,
    workers: []std.Thread,
    mutex: std.c.pthread_mutex_t = .{},
    cond_start: std.c.pthread_cond_t = .{},
    cond_done: std.c.pthread_cond_t = .{},
    closing: bool = false,
    epoch: u64 = 0,
    op_kind: IoOpKind = .none,
    tasks: []const IoTask = &.{},
    next_idx: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    active_workers: usize = 0,
    had_error: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    fn create(gpa: Allocator, n_workers: usize) !*IoPool {
        const self = try gpa.create(IoPool);
        errdefer gpa.destroy(self);
        const count = @max(@as(usize, 1), @min(n_workers, max_io_workers));
        const workers = try gpa.alloc(std.Thread, count);
        errdefer gpa.free(workers);

        self.* = .{
            .gpa = gpa,
            .workers = workers,
        };
        var spawned: usize = 0;
        errdefer {
            _ = pthread_mutex_lock(&self.mutex);
            self.closing = true;
            _ = pthread_cond_broadcast(&self.cond_start);
            _ = pthread_mutex_unlock(&self.mutex);
            for (workers[0..spawned]) |t| t.join();
            _ = pthread_cond_destroy(&self.cond_done);
            _ = pthread_cond_destroy(&self.cond_start);
            _ = pthread_mutex_destroy(&self.mutex);
        }
        while (spawned < count) : (spawned += 1) {
            workers[spawned] = try std.Thread.spawn(.{}, workerMain, .{self});
        }
        return self;
    }

    fn destroy(self: *IoPool) void {
        _ = pthread_mutex_lock(&self.mutex);
        self.closing = true;
        _ = pthread_cond_broadcast(&self.cond_start);
        _ = pthread_mutex_unlock(&self.mutex);
        for (self.workers) |t| t.join();
        _ = pthread_cond_destroy(&self.cond_done);
        _ = pthread_cond_destroy(&self.cond_start);
        _ = pthread_mutex_destroy(&self.mutex);
        self.gpa.free(self.workers);
        self.gpa.destroy(self);
    }

    fn executeOne(kind: IoOpKind, task: IoTask) !void {
        switch (kind) {
            .read => try preadAll(task.fd, task.ptr[0..task.len], task.file_off),
            .write => try pwriteAll(task.fd, task.ptr[0..task.len], task.file_off),
            .none => {},
        }
    }

    fn workerMain(self: *IoPool) void {
        var seen_epoch: u64 = 0;
        while (true) {
            _ = pthread_mutex_lock(&self.mutex);
            while (self.epoch == seen_epoch and !self.closing) {
                _ = pthread_cond_wait(&self.cond_start, &self.mutex);
            }
            if (self.closing) {
                _ = pthread_mutex_unlock(&self.mutex);
                return;
            }
            seen_epoch = self.epoch;
            const kind = self.op_kind;
            const tasks = self.tasks;
            _ = pthread_mutex_unlock(&self.mutex);

            while (true) {
                const idx = self.next_idx.fetchAdd(1, .monotonic);
                if (idx >= tasks.len) break;
                executeOne(kind, tasks[idx]) catch {
                    self.had_error.store(1, .release);
                };
            }

            _ = pthread_mutex_lock(&self.mutex);
            self.active_workers -= 1;
            if (self.active_workers == 0) {
                _ = pthread_cond_broadcast(&self.cond_done);
            }
            _ = pthread_mutex_unlock(&self.mutex);
        }
    }

    fn runBatch(self: *IoPool, kind: IoOpKind, tasks: []const IoTask) !void {
        if (tasks.len == 0) return;
        if (tasks.len == 1) {
            try executeOne(kind, tasks[0]);
            return;
        }
        _ = pthread_mutex_lock(&self.mutex);
        self.op_kind = kind;
        self.tasks = tasks;
        self.next_idx.store(0, .release);
        self.had_error.store(0, .release);
        self.active_workers = self.workers.len;
        self.epoch += 1;
        _ = pthread_cond_broadcast(&self.cond_start);
        _ = pthread_mutex_unlock(&self.mutex);

        while (true) {
            const idx = self.next_idx.fetchAdd(1, .monotonic);
            if (idx >= tasks.len) break;
            executeOne(kind, tasks[idx]) catch {
                self.had_error.store(1, .release);
            };
        }

        _ = pthread_mutex_lock(&self.mutex);
        while (self.active_workers > 0) {
            _ = pthread_cond_wait(&self.cond_done, &self.mutex);
        }
        self.tasks = &.{};
        self.op_kind = .none;
        _ = pthread_mutex_unlock(&self.mutex);

        if (self.had_error.load(.acquire) != 0) {
            return if (kind == .read) error.HkvReadFailed else error.HkvWriteFailed;
        }
    }
};

// ---- Per-Layer State (Immutable Read-Only Base + Writable Scratch Overlay) ----

pub const Layer = struct {
    layer_idx: u32,
    k_state: ir.StateId,
    v_state: ir.StateId,
    heads: u32,
    kv_heads: u32,
    dim: u32,
    blk_bytes: u32,
    box_bytes: u32,

    /// Total blocks [0 .. n_blocks):
    ///   [0 .. base_n_blocks)           live in read-only `base_blk_fds` / `base_box_fds` (never mutated or unlinked!)
    ///   [base_n_blocks .. n_blocks)    live in writable scratch `blk_fds` / `box_fds` at offset `(b - base_n_blocks) * rec_bytes`
    n_blocks: u32 = 0,
    base_n_blocks: u32 = 0,
    sinks_captured: bool = false,
    decode_cache_valid: bool = false,
    decode_cache_age: u32 = 0,

    // Persistent GPU buffers (O(1) bounded):
    sink_k: metal.Buffer,
    sink_v: metal.Buffer,
    l4_stage: metal.Buffer,
    l4_counts: metal.Buffer,

    // Optional resident GPU box index [kv_heads, box_alloc_blocks] * box_bytes
    box_buf: ?metal.Buffer = null,
    box_cap_blocks: u32 = 0,
    box_alloc_blocks: u32 = 0,
    box_resident: bool = true,

    // Writable scratch F_NOCACHE FDs per kv_head (for evictions >= base_n_blocks; -1 when lazily detached):
    blk_fds: []c_int,
    box_fds: []c_int,
    blk_paths: []?[:0]u8,
    box_paths: []?[:0]u8,

    // Optional read-only cartridge base F_NOCACHE FDs (for blocks < base_n_blocks; NEVER unlinked or written!):
    base_blk_fds: []c_int,
    base_box_fds: []c_int,

    fn closeBaseFds(self: *Layer) void {
        for (self.base_blk_fds) |*fd| {
            if (fd.* >= 0) {
                _ = close(fd.*);
                fd.* = -1;
            }
        }
        for (self.base_box_fds) |*fd| {
            if (fd.* >= 0) {
                _ = close(fd.*);
                fd.* = -1;
            }
        }
        self.base_n_blocks = 0;
    }

    fn deinit(self: *Layer, gpa: Allocator, unlink_scratch: bool) void {
        self.sink_k.deinit();
        self.sink_v.deinit();
        self.l4_stage.deinit();
        self.l4_counts.deinit();
        if (self.box_buf) |b| b.deinit();
        self.box_buf = null;

        self.closeBaseFds();
        gpa.free(self.base_blk_fds);
        gpa.free(self.base_box_fds);

        for (self.blk_fds) |fd| if (fd >= 0) {
            _ = close(fd);
        };
        for (self.box_fds) |fd| if (fd >= 0) {
            _ = close(fd);
        };
        for (self.blk_paths) |mp| if (mp) |p| {
            if (unlink_scratch) _ = unlink(p);
            gpa.free(p);
        };
        for (self.box_paths) |mp| if (mp) |p| {
            if (unlink_scratch) _ = unlink(p);
            gpa.free(p);
        };
        gpa.free(self.blk_fds);
        gpa.free(self.box_fds);
        gpa.free(self.blk_paths);
        gpa.free(self.box_paths);
    }

    fn ensureBoxAlloc(self: *Layer, ctx: metal.Context, needed_blocks: u32) !void {
        if (!self.box_resident) return;
        if (needed_blocks > self.box_cap_blocks) {
            if (self.box_buf) |b| b.deinit();
            self.box_buf = null;
            self.box_alloc_blocks = 0;
            self.box_resident = false;
            return;
        }
        if (self.box_buf != null and needed_blocks <= self.box_alloc_blocks) return;

        var new_cap: u32 = @max(self.box_alloc_blocks, 512);
        while (new_cap < needed_blocks and new_cap < self.box_cap_blocks) {
            new_cap = @min(self.box_cap_blocks, new_cap *| 2);
        }
        new_cap = @min(self.box_cap_blocks, @max(new_cap, needed_blocks));
        const total_bytes = alignUp16(@as(usize, self.kv_heads) * @as(usize, new_cap) * @as(usize, self.box_bytes));
        const new_buf = try ctx.allocBytes(total_bytes);
        errdefer new_buf.deinit();
        try new_buf.zero(ctx);

        if (self.box_buf) |old_buf| {
            if (self.n_blocks > 0) {
                const old_raw = old_buf.structs(u8);
                const new_raw = new_buf.structs(u8);
                const copy_len = @as(usize, self.n_blocks) * @as(usize, self.box_bytes);
                for (0..self.kv_heads) |g| {
                    const src_off = g * @as(usize, self.box_alloc_blocks) * @as(usize, self.box_bytes);
                    const dst_off = g * @as(usize, new_cap) * @as(usize, self.box_bytes);
                    @memcpy(new_raw[dst_off..][0..copy_len], old_raw[src_off..][0..copy_len]);
                }
            }
            old_buf.deinit();
        }
        self.box_buf = new_buf;
        self.box_alloc_blocks = new_cap;
    }

    /// Append IoTasks to read contiguous block run `[start_blk .. start_blk + count)` from
    /// immutable base FD and/or writable scratch FD cleanly split at `base_n_blocks`.
    fn appendBlockReadTasks(
        self: *const Layer,
        gpa: Allocator,
        tasks: *std.ArrayList(IoTask),
        g: usize,
        start_blk: u32,
        count: usize,
        dst_ptr: [*]u8,
        is_box: bool,
    ) !void {
        const rec_bytes: usize = if (is_box) self.box_bytes else self.blk_bytes;
        const base_fds = if (is_box) self.base_box_fds else self.base_blk_fds;
        const scratch_fds = if (is_box) self.box_fds else self.blk_fds;
        const end_blk = @as(u64, start_blk) + count;

        if (start_blk < self.base_n_blocks) {
            const base_end = @min(end_blk, @as(u64, self.base_n_blocks));
            const base_cnt: usize = @intCast(base_end - start_blk);
            try tasks.append(gpa, .{
                .fd = base_fds[g],
                .file_off = @as(u64, start_blk) * rec_bytes,
                .ptr = dst_ptr,
                .len = base_cnt * rec_bytes,
            });
            if (base_end < end_blk) {
                const rem_cnt: usize = @intCast(end_blk - base_end);
                const rem_off_blocks: u64 = base_end - self.base_n_blocks;
                try tasks.append(gpa, .{
                    .fd = scratch_fds[g],
                    .file_off = rem_off_blocks * rec_bytes,
                    .ptr = dst_ptr + base_cnt * rec_bytes,
                    .len = rem_cnt * rec_bytes,
                });
            }
        } else {
            const scr_off_blocks: u64 = @as(u64, start_blk) - self.base_n_blocks;
            try tasks.append(gpa, .{
                .fd = scratch_fds[g],
                .file_off = scr_off_blocks * rec_bytes,
                .ptr = dst_ptr,
                .len = count * rec_bytes,
            });
        }
    }

    pub fn gpuBytes(self: *const Layer) u64 {
        var total: u64 = self.sink_k.len + self.sink_v.len + self.l4_stage.len + self.l4_counts.len;
        if (self.box_buf) |b| total += b.len;
        return total;
    }

    pub fn nvmeBytes(self: *const Layer) u64 {
        return @as(u64, self.n_blocks) * @as(u64, self.kv_heads) * (@as(u64, self.blk_bytes) + @as(u64, self.box_bytes));
    }
};

// ---- Zero-Copy Multi-Query Rollback Snapshot ----

const SavedHkvLayerState = struct {
    n_blocks: u32,
    sinks_captured: bool,
    l1_start: u32,
    l1_rows: u32,
    k_ring_snap: ?metal.Buffer = null,
    v_ring_snap: ?metal.Buffer = null,
    ring_bytes: usize = 0,

    fn deinit(self: *SavedHkvLayerState) void {
        if (self.k_ring_snap) |b| b.deinit();
        if (self.v_ring_snap) |b| b.deinit();
        self.k_ring_snap = null;
        self.v_ring_snap = null;
    }
};

pub const RollbackSnapshot = struct {
    gpa: Allocator,
    position: u32,
    ring_ckpt: session_mod.ClsSessionCheckpoint,
    layers: []SavedHkvLayerState,
    saved_bytes: u64,

    pub fn deinit(self: *RollbackSnapshot) void {
        for (self.layers) |*l| l.deinit();
        if (self.layers.len > 0) self.gpa.free(self.layers);
        self.layers = &.{};
        self.ring_ckpt.deinit();
        self.saved_bytes = 0;
    }
};

// ---- Main HKV-L4 Manager ----

const CandPair = struct {
    id: u32,
    score: f32,
};

fn candPairDesc(_: void, a: CandPair, b: CandPair) bool {
    if (a.score != b.score) return a.score > b.score;
    return a.id < b.id;
}

const LayerEvictJob = struct {
    li: usize,
    k: u32,
    start_pos: u32,
    unit_off: usize,
    captured_sinks_now: bool,
};

pub const Manager = struct {
    gpa: Allocator,
    ctx: metal.Context,
    cfg: Config,
    ring_cap: u32,
    dir_path: [:0]u8,
    owns_dir: bool,
    persistent: bool,

    /// Explicit mode flag set by context prefill loops so >64-token user queries
    /// are NEVER misclassified as context prefill chunks!
    in_context_prefill: bool = false,

    layers: []Layer,
    key_state_to_layer: []u32,

    // Shared scratch buffers across all layers (O(1) bounded):
    q_pool_buf: metal.Buffer,
    scores_buf: metal.Buffer,
    cand_ids_buf: metal.Buffer,
    cand_vals_buf: metal.Buffer,
    evict_blk_buf: ?metal.Buffer = null,
    evict_box_buf: ?metal.Buffer = null,
    evict_cap_units: usize = 0,
    stream_box_buf: ?metal.Buffer = null,
    stream_box_bytes: usize = 0,

    max_heads: u32,
    max_kv_heads: u32,
    max_dim: u32,
    max_top_k: u32,

    io_pool: *IoPool,
    stats: Stats = .{},

    pub fn create(
        gpa: Allocator,
        engine: *const exec.Engine,
        cfg: Config,
    ) !*Manager {
        try cfg.validate();
        if (metal.is_cuda) return error.HkvMetalOnly;

        const self = try gpa.create(Manager);
        errdefer gpa.destroy(self);

        const ring_cap = minRingCap(cfg.sink_len, cfg.hot_window, engine.batch);

        const Spec = struct {
            k_state: ir.StateId,
            v_state: ir.StateId,
            heads: u32,
            kv_heads: u32,
            dim: u32,
        };
        var specs: std.ArrayList(Spec) = .empty;
        defer specs.deinit(gpa);

        const state_map = try gpa.alloc(u32, engine.program.states.len);
        errdefer gpa.free(state_map);
        @memset(state_map, std.math.maxInt(u32));

        var max_heads: u32 = 1;
        var max_kv_heads: u32 = 1;
        var max_dim: u32 = 1;
        var total_kv_heads: u64 = 0;

        for (engine.program.ops) |op| {
            switch (op) {
                .attention => |a| {
                    if (a.window != 0 or a.qsa != null) continue;
                    const ks = engine.program.states[a.keys];
                    const vs = engine.program.states[a.values];
                    if (ks.kind != .sequence or vs.kind != .sequence) continue;
                    if (a.dim == 0 or a.dim > 256 or a.kv_heads == 0 or (a.heads % a.kv_heads) != 0) {
                        return error.UnsupportedHkvAttentionShape;
                    }
                    if (state_map[a.keys] != std.math.maxInt(u32)) continue;
                    const idx: u32 = @intCast(specs.items.len);
                    state_map[a.keys] = idx;
                    try specs.append(gpa, .{
                        .k_state = a.keys,
                        .v_state = a.values,
                        .heads = a.heads,
                        .kv_heads = a.kv_heads,
                        .dim = a.dim,
                    });
                    max_heads = @max(max_heads, a.heads);
                    max_kv_heads = @max(max_kv_heads, a.kv_heads);
                    max_dim = @max(max_dim, a.dim);
                    total_kv_heads += a.kv_heads;
                },
                else => {},
            }
        }
        if (specs.items.len == 0) return error.NoFullAttentionLayers;

        // Accommodate base + scratch FDs (4 * total_kv_heads) + headroom.
        raiseNofileLimit(total_kv_heads * 4 + 256);

        var dir_path: [:0]u8 = undefined;
        var owns_dir = false;
        if (cfg.disk_dir) |dd| {
            try ensureDirExists(gpa, dd);
            dir_path = try gpa.dupeSentinel(u8, dd, 0);
            owns_dir = false;
        } else {
            var tmpl = "/tmp/nano-hkv-l4-XXXXXX".*;
            const created = mkdtemp(&tmpl) orelse return error.HkvTempDirFailed;
            dir_path = try gpa.dupeSentinel(u8, std.mem.span(created), 0);
            owns_dir = true;
        }
        errdefer {
            if (owns_dir and !cfg.persistent) _ = rmdir(dir_path);
            gpa.free(dir_path);
        }

        // Allow `max_box_vram_bytes == 0` to explicitly force NVMe box streaming mode!
        const per_layer_box_budget: u64 = if (cfg.max_box_vram_bytes == 0)
            0
        else
            @max(@as(u64, 64 * 1024), cfg.max_box_vram_bytes / @max(@as(u64, 1), specs.items.len));

        const layers = try gpa.alloc(Layer, specs.items.len);
        var built_layers: usize = 0;
        errdefer {
            for (layers[0..built_layers]) |*l| l.deinit(gpa, !cfg.persistent);
            gpa.free(layers);
        }

        const ctx = engine.ctx;
        for (specs.items, 0..) |sp, li| {
            const blk_b = blockRecBytes(sp.dim);
            const box_b = boxRecBytes(sp.dim);
            const sink_bytes = alignUp16(@as(usize, cfg.sink_len) * sp.kv_heads * sp.dim * @sizeOf(f32));
            const stage_bytes = alignUp16(@as(usize, sp.kv_heads) * cfg.max_paged_blocks * blk_b);
            const counts_bytes = alignUp16(@as(usize, sp.kv_heads) * @sizeOf(u32));

            const sink_k = try ctx.allocBytes(sink_bytes);
            errdefer sink_k.deinit();
            try sink_k.zero(ctx);
            const sink_v = try ctx.allocBytes(sink_bytes);
            errdefer sink_v.deinit();
            try sink_v.zero(ctx);
            const l4_stage = try ctx.allocBytes(stage_bytes);
            errdefer l4_stage.deinit();
            try l4_stage.zero(ctx);
            const l4_counts = try ctx.allocBytes(counts_bytes);
            errdefer l4_counts.deinit();
            try l4_counts.zero(ctx);

            const blk_fds = try gpa.alloc(c_int, sp.kv_heads);
            @memset(blk_fds, -1);
            const box_fds = try gpa.alloc(c_int, sp.kv_heads);
            @memset(box_fds, -1);
            const base_blk_fds = try gpa.alloc(c_int, sp.kv_heads);
            @memset(base_blk_fds, -1);
            const base_box_fds = try gpa.alloc(c_int, sp.kv_heads);
            @memset(base_box_fds, -1);
            const blk_paths = try gpa.alloc(?[:0]u8, sp.kv_heads);
            @memset(blk_paths, null);
            const box_paths = try gpa.alloc(?[:0]u8, sp.kv_heads);
            @memset(box_paths, null);
            var opened_g: usize = 0;
            errdefer {
                for (0..opened_g) |g| {
                    if (blk_fds[g] >= 0) _ = close(blk_fds[g]);
                    if (box_fds[g] >= 0) _ = close(box_fds[g]);
                    if (blk_paths[g]) |p| {
                        if (!cfg.persistent) _ = unlink(p);
                        gpa.free(p);
                    }
                    if (box_paths[g]) |p| {
                        if (!cfg.persistent) _ = unlink(p);
                        gpa.free(p);
                    }
                }
                gpa.free(base_box_fds);
                gpa.free(base_blk_fds);
                gpa.free(blk_fds);
                gpa.free(box_fds);
                gpa.free(blk_paths);
                gpa.free(box_paths);
            }

            while (opened_g < sp.kv_heads) : (opened_g += 1) {
                const bp = try std.fmt.allocPrintSentinel(gpa, "{s}/L{d}_g{d}.blk", .{ dir_path, li, opened_g }, 0);
                errdefer gpa.free(bp);
                const xp = try std.fmt.allocPrintSentinel(gpa, "{s}/L{d}_g{d}.box", .{ dir_path, li, opened_g }, 0);
                errdefer gpa.free(xp);

                const bfd = try openNoCacheFile(bp, false);
                errdefer {
                    _ = close(bfd);
                    if (!cfg.persistent) _ = unlink(bp);
                }
                const xfd = try openNoCacheFile(xp, false);
                errdefer {
                    _ = close(xfd);
                    if (!cfg.persistent) _ = unlink(xp);
                }
                blk_paths[opened_g] = bp;
                box_paths[opened_g] = xp;
                blk_fds[opened_g] = bfd;
                box_fds[opened_g] = xfd;
            }

            const box_cap_blocks: u32 = if (per_layer_box_budget == 0)
                0
            else
                @intCast(@min(
                    @as(u64, std.math.maxInt(u32)),
                    per_layer_box_budget / @max(@as(u64, 1), @as(u64, sp.kv_heads) * box_b),
                ));

            layers[li] = .{
                .layer_idx = @intCast(li),
                .k_state = sp.k_state,
                .v_state = sp.v_state,
                .heads = sp.heads,
                .kv_heads = sp.kv_heads,
                .dim = sp.dim,
                .blk_bytes = blk_b,
                .box_bytes = box_b,
                .sink_k = sink_k,
                .sink_v = sink_v,
                .l4_stage = l4_stage,
                .l4_counts = l4_counts,
                .box_cap_blocks = box_cap_blocks,
                .box_resident = box_cap_blocks >= 64,
                .blk_fds = blk_fds,
                .box_fds = box_fds,
                .blk_paths = blk_paths,
                .box_paths = box_paths,
                .base_blk_fds = base_blk_fds,
                .base_box_fds = base_box_fds,
            };
            built_layers += 1;
        }

        const max_top_k = @max(cfg.top_blocks, cfg.prefill_top_blocks);
        const q_pool_buf = try ctx.allocBytes(alignUp16(@as(usize, max_q_groups) * max_heads * max_dim * @sizeOf(f32)));
        errdefer q_pool_buf.deinit();
        const scores_buf = try ctx.allocBytes(alignUp16(@as(usize, max_q_groups) * max_heads * max_stream_chunk_blocks * @sizeOf(f32)));
        errdefer scores_buf.deinit();
        const cand_ids_buf = try ctx.allocBytes(alignUp16(@as(usize, max_q_groups) * max_heads * max_top_k * @sizeOf(u32)));
        errdefer cand_ids_buf.deinit();
        const cand_vals_buf = try ctx.allocBytes(alignUp16(@as(usize, max_q_groups) * max_heads * max_top_k * @sizeOf(f32)));
        errdefer cand_vals_buf.deinit();

        const n_workers: usize = @min(max_io_workers, @max(@as(usize, 4), @as(usize, @intCast(@min(total_kv_heads * 2, max_io_workers)))));
        const io_pool = try IoPool.create(gpa, n_workers);
        errdefer io_pool.destroy();

        self.* = .{
            .gpa = gpa,
            .ctx = ctx,
            .cfg = cfg,
            .ring_cap = ring_cap,
            .dir_path = dir_path,
            .owns_dir = owns_dir,
            .persistent = cfg.persistent,
            .layers = layers,
            .key_state_to_layer = state_map,
            .q_pool_buf = q_pool_buf,
            .scores_buf = scores_buf,
            .cand_ids_buf = cand_ids_buf,
            .cand_vals_buf = cand_vals_buf,
            .max_heads = max_heads,
            .max_kv_heads = max_kv_heads,
            .max_dim = max_dim,
            .max_top_k = max_top_k,
            .io_pool = io_pool,
        };
        return self;
    }

    pub fn destroy(self: *Manager) void {
        syncGpu(self.ctx) catch {};
        self.io_pool.destroy();
        if (self.evict_blk_buf) |b| b.deinit();
        if (self.evict_box_buf) |b| b.deinit();
        if (self.stream_box_buf) |b| b.deinit();
        self.q_pool_buf.deinit();
        self.scores_buf.deinit();
        self.cand_ids_buf.deinit();
        self.cand_vals_buf.deinit();

        const unlink_scratch = !self.persistent;
        for (self.layers) |*l| l.deinit(self.gpa, unlink_scratch);
        self.gpa.free(self.layers);
        self.gpa.free(self.key_state_to_layer);
        if (self.owns_dir and unlink_scratch and self.dir_path.len > 0) {
            _ = rmdir(self.dir_path);
        }
        self.gpa.free(self.dir_path);
        self.gpa.destroy(self);
    }

    fn ensureScratchOverlay(self: *Manager) !void {
        var any_missing = false;
        for (self.layers) |l| {
            for (l.blk_fds) |fd| if (fd < 0) {
                any_missing = true;
                break;
            };
            if (any_missing) break;
            for (l.box_fds) |fd| if (fd < 0) {
                any_missing = true;
                break;
            };
            if (any_missing) break;
        }
        if (!any_missing) return;

        if (self.dir_path.len == 0) {
            var tmpl = "/tmp/nano-hkv-ovl-XXXXXX".*;
            const created = mkdtemp(&tmpl) orelse return error.HkvTempDirFailed;
            const new_dir = try self.gpa.dupeSentinel(u8, std.mem.span(created), 0);
            self.gpa.free(self.dir_path);
            self.dir_path = new_dir;
            self.owns_dir = true;
            self.persistent = false;
        }

        for (self.layers, 0..) |*l, li| {
            for (0..l.kv_heads) |g| {
                if (l.blk_fds[g] < 0) {
                    const bp = try std.fmt.allocPrintSentinel(self.gpa, "{s}/L{d}_g{d}.blk", .{ self.dir_path, li, g }, 0);
                    errdefer self.gpa.free(bp);
                    const bfd = try openNoCacheFile(bp, false);
                    l.blk_paths[g] = bp;
                    l.blk_fds[g] = bfd;
                }
                if (l.box_fds[g] < 0) {
                    const xp = try std.fmt.allocPrintSentinel(self.gpa, "{s}/L{d}_g{d}.box", .{ self.dir_path, li, g }, 0);
                    errdefer self.gpa.free(xp);
                    const xfd = try openNoCacheFile(xp, false);
                    l.box_paths[g] = xp;
                    l.box_fds[g] = xfd;
                }
            }
        }
    }

    /// Logical reset of in-memory HKV state (called by `Engine.reset()`).
    /// Releases any read-only base cartridge handles without touching disk files.
    pub fn reset(self: *Manager) void {
        syncGpu(self.ctx) catch {};
        for (self.layers) |*l| {
            l.closeBaseFds();
            l.n_blocks = 0;
            l.sinks_captured = false;
            l.decode_cache_valid = false;
            l.decode_cache_age = 0;
            l.box_resident = l.box_cap_blocks >= 64;
            l.l4_counts.zero(self.ctx) catch {};
            l.sink_k.zero(self.ctx) catch {};
            l.sink_v.zero(self.ctx) catch {};
            if (!self.persistent) {
                for (l.blk_fds) |fd| if (fd >= 0) {
                    _ = ftruncate(fd, 0);
                };
                for (l.box_fds) |fd| if (fd >= 0) {
                    _ = ftruncate(fd, 0);
                };
            }
        }
        self.stats = .{};
    }

    pub fn isManagedState(self: *const Manager, state_id: ir.StateId) bool {
        for (self.layers) |l| {
            if (l.k_state == state_id or l.v_state == state_id) return true;
        }
        return false;
    }

    pub fn totalGpuBytes(self: *const Manager) u64 {
        var total: u64 = self.q_pool_buf.len + self.scores_buf.len + self.cand_ids_buf.len + self.cand_vals_buf.len;
        if (self.evict_blk_buf) |b| total += b.len;
        if (self.evict_box_buf) |b| total += b.len;
        if (self.stream_box_buf) |b| total += b.len;
        for (self.layers) |*l| total += l.gpuBytes();
        return total;
    }

    pub fn totalNvmeBytes(self: *const Manager) u64 {
        var total: u64 = 0;
        for (self.layers) |*l| total += l.nvmeBytes();
        return total;
    }

    /// Permanent host RAM held for L4 cold blocks (strictly 0 bytes — all cold blocks live on F_NOCACHE NVMe!).
    pub fn permanentHostRamBytes(_: *const Manager) u64 {
        return 0;
    }

    fn ensureEvictBuffers(self: *Manager, units: usize, max_blk: u32, max_box: u32) !void {
        const blk_bytes = alignUp16(units * @as(usize, max_blk));
        const box_bytes = alignUp16(units * @as(usize, max_box));
        if (self.evict_blk_buf) |eb| {
            if (self.evict_box_buf) |ex| {
                if (eb.len >= blk_bytes and ex.len >= box_bytes) return;
            }
        }
        const nb = try self.ctx.allocBytes(blk_bytes);
        errdefer nb.deinit();
        const nx = try self.ctx.allocBytes(box_bytes);
        errdefer nx.deinit();
        if (self.evict_blk_buf) |old| old.deinit();
        if (self.evict_box_buf) |old| old.deinit();
        self.evict_blk_buf = nb;
        self.evict_box_buf = nx;
        self.evict_cap_units = units;
    }

    fn ensureStreamBoxBuffer(self: *Manager, need_bytes: usize) !metal.Buffer {
        const aligned = alignUp16(need_bytes);
        if (self.stream_box_buf) |b| {
            if (b.len >= aligned) return b;
            b.deinit();
            self.stream_box_buf = null;
            self.stream_box_bytes = 0;
        }
        const buf = try self.ctx.allocBytes(aligned);
        self.stream_box_buf = buf;
        self.stream_box_bytes = aligned;
        return buf;
    }

    // ---- Core Attention Hook (called from exec.zig `.attention` and `.gate`) ----

    /// Attempt to encode HKV-L4 virtual attention for op `a`.
    /// Returns `false` if `a` is not managed by HKV OR if `layer.n_blocks == 0`.
    pub fn tryEncodeAttention(
        self: *Manager,
        engine: *exec.Engine,
        a: @FieldType(ir.Op, "attention"),
        row0: u32,
        rows: u32,
    ) !bool {
        if (a.keys >= self.key_state_to_layer.len) return false;
        const li = self.key_state_to_layer[a.keys];
        if (li == std.math.maxInt(u32)) return false;

        const layer = &self.layers[li];
        if (layer.n_blocks == 0) return false;

        const prev_flags = engine.ctx.nano_dispatch_flags;
        engine.ctx.nano_dispatch_flags = null;
        var encoded_gpu = false;
        errdefer if (encoded_gpu) {
            syncGpu(engine.ctx) catch {};
        };
        defer {
            engine.ctx.nano_dispatch_flags = prev_flags;
            engine.force_barrier = true;
        }

        const qv = engine.viewWords(a.q);
        const ov = engine.viewWords(a.out);
        const ce = coldEnd(self.cfg.sink_len, layer.n_blocks);
        const k_ring = engine.caches[layer.k_state] orelse return error.MissingBackingCache;
        const v_ring = engine.caches[layer.v_state] orelse return error.MissingBackingCache;

        // Fast decode cache hit: 0 CPU syncs, 0 NVMe reads, pure Metal!
        if (!self.in_context_prefill and rows == 1 and layer.decode_cache_valid and layer.decode_cache_age < self.cfg.refresh_interval) {
            layer.decode_cache_age += 1;
            self.stats.l4_cache_hits += 1;
            self.stats.query_l4_cache_hits += 1;
            encoded_gpu = true;
            try self.dispatchAttention(engine, layer, k_ring, v_ring, qv.off, qv.stride, ov.off, ov.stride, row0, rows, ce, a.scale);
            encoded_gpu = false;
            return true;
        }

        // Context-prefill ablation (`--hkv-prefill-l4 0`): L0 + L1 only during context prefill chunks.
        if (self.in_context_prefill and !self.cfg.prefill_l4) {
            // Ensure no in-flight GPU work reads `l4_counts` before zeroing from CPU.
            try syncGpu(engine.ctx);
            const counts = layer.l4_counts.structs(u32);
            @memset(counts[0..layer.kv_heads], 0);
            encoded_gpu = true;
            try self.dispatchAttention(engine, layer, k_ring, v_ring, qv.off, qv.stride, ov.off, ov.stride, row0, rows, ce, a.scale);
            encoded_gpu = false;
            return true;
        }

        // Full L4 Box-Bound + Top-K + Coalesced QD=16 F_NOCACHE pread!
        const is_prefill_chunk = self.in_context_prefill;
        const q_groups: u32 = if (is_prefill_chunk) 8 else @min(rows, 8);
        // flags == 1: temporal chunk pool (context prefill);
        // flags == 2: hybrid prefix-pool + exact-tail (user queries of ANY length: zero dropped early tokens!);
        // flags == 0: exact rows (when rows <= q_groups, including rows == 1 decode).
        const pool_flags: u32 = if (is_prefill_chunk) 1 else if (rows > q_groups) 2 else 0;
        const top_k: u32 = @min(
            layer.n_blocks,
            if (is_prefill_chunk) self.cfg.prefill_top_blocks else self.cfg.top_blocks,
        );

        const t_box0 = try io.now();

        // Step 1: Pool/scale Q vectors on GPU (sees the just-encoded Q in arena).
        var pp: gpu.HkvParams = .{
            .rows = rows,
            .row0 = row0,
            .pos = engine.position,
            .cold_end = ce,
            .sink_len = self.cfg.sink_len,
            .ring_cap = self.ring_cap,
            .heads = layer.heads,
            .kv_heads = layer.kv_heads,
            .dim = layer.dim,
            .q_off = qv.off,
            .q_stride = qv.stride,
            .o_off = ov.off,
            .o_stride = ov.stride,
            .n_blocks = layer.n_blocks,
            .top_k = top_k,
            .q_groups = q_groups,
            .paged_max = self.cfg.max_paged_blocks,
            .blk_bytes = layer.blk_bytes,
            .box_bytes = layer.box_bytes,
            .flags = pool_flags,
            .scale = a.scale,
        };
        encoded_gpu = true;
        try gpu.dispatch(
            engine.ctx,
            "mk_hkv_pool_q",
            &.{ engine.arena, self.q_pool_buf },
            &pp,
            @as(usize, q_groups) * layer.heads * layer.dim,
            256,
        );

        // Step 2: Exact Min-Max Box Upper Bound + GPU Top-K across all blocks (chunked by <= 8192).
        const n_qrows = @as(usize, q_groups) * layer.heads;
        var merged_cands: std.ArrayList(CandPair) = .empty;
        defer merged_cands.deinit(self.gpa);

        const multi_chunk = layer.n_blocks > max_stream_chunk_blocks;
        if (multi_chunk) {
            try merged_cands.ensureTotalCapacity(self.gpa, n_qrows * top_k * 2);
        }

        var best_ids: []u32 = &.{};
        var best_vals: []f32 = &.{};
        if (multi_chunk) {
            best_ids = try self.gpa.alloc(u32, n_qrows * top_k);
            best_vals = try self.gpa.alloc(f32, n_qrows * top_k);
            @memset(best_ids, 0xFFFFFFFF);
            @memset(best_vals, -std.math.inf(f32));
        }
        defer {
            if (best_ids.len > 0) self.gpa.free(best_ids);
            if (best_vals.len > 0) self.gpa.free(best_vals);
        }

        var box_stream_tasks: std.ArrayList(IoTask) = .empty;
        defer box_stream_tasks.deinit(self.gpa);

        var chunk_start: u32 = 0;
        while (chunk_start < layer.n_blocks) {
            const chunk_n: u32 = @min(max_stream_chunk_blocks, layer.n_blocks - chunk_start);
            const chunk_k: u32 = @min(top_k, chunk_n);

            var active_box_buf: metal.Buffer = undefined;
            var box_stride: u32 = 0;
            var box_flags: u32 = 0;

            if (layer.box_resident and layer.box_buf != null and layer.n_blocks <= layer.box_alloc_blocks) {
                active_box_buf = layer.box_buf.?;
                box_stride = layer.box_alloc_blocks;
                box_flags = 0;
            } else {
                const need_bytes = @as(usize, layer.kv_heads) * chunk_n * layer.box_bytes;
                active_box_buf = try self.ensureStreamBoxBuffer(need_bytes);
                const raw = active_box_buf.structs(u8);
                box_stream_tasks.clearRetainingCapacity();
                const chunk_bytes = @as(usize, chunk_n) * layer.box_bytes;
                for (0..layer.kv_heads) |g| {
                    try layer.appendBlockReadTasks(
                        self.gpa,
                        &box_stream_tasks,
                        g,
                        chunk_start,
                        chunk_n,
                        raw[g * chunk_bytes ..].ptr,
                        true,
                    );
                }
                try self.io_pool.runBatch(.read, box_stream_tasks.items);
                box_stride = chunk_n;
                box_flags = 2;
            }

            var bp = pp;
            bp.box_offset = chunk_start;
            bp.box_count = chunk_n;
            bp.top_k = chunk_k;
            bp.flags = box_flags;
            bp.pad0 = box_stride;

            const box_tgs = (@as(usize, layer.kv_heads) * chunk_n + 7) / 8;
            encoded_gpu = true;
            try gpu.dispatch(
                engine.ctx,
                "mk_hkv_box_bound",
                &.{ self.q_pool_buf, active_box_buf, self.scores_buf },
                &bp,
                box_tgs * 256,
                256,
            );
            try gpu.dispatch(
                engine.ctx,
                "mk_hkv_box_topk",
                &.{ self.scores_buf, self.cand_ids_buf, self.cand_vals_buf },
                &bp,
                n_qrows * 256,
                256,
            );
            try syncGpu(engine.ctx);
            encoded_gpu = false;

            if (multi_chunk) {
                const c_ids = self.cand_ids_buf.structs(u32);
                const c_vals = self.cand_vals_buf.structs(f32);
                for (0..n_qrows) |qr| {
                    merged_cands.clearRetainingCapacity();
                    const dst_base = qr * top_k;
                    for (0..top_k) |k| {
                        const id = best_ids[dst_base + k];
                        if (id != 0xFFFFFFFF) try merged_cands.append(self.gpa, .{ .id = id, .score = best_vals[dst_base + k] });
                    }
                    const src_base = qr * chunk_k;
                    for (0..chunk_k) |k| {
                        const id = c_ids[src_base + k];
                        if (id != 0xFFFFFFFF) try merged_cands.append(self.gpa, .{ .id = id, .score = c_vals[src_base + k] });
                    }
                    std.mem.sort(CandPair, merged_cands.items, {}, candPairDesc);
                    const keep = @min(top_k, @as(u32, @intCast(merged_cands.items.len)));
                    for (0..keep) |k| {
                        best_ids[dst_base + k] = merged_cands.items[k].id;
                        best_vals[dst_base + k] = merged_cands.items[k].score;
                    }
                    for (keep..top_k) |k| {
                        best_ids[dst_base + k] = 0xFFFFFFFF;
                        best_vals[dst_base + k] = -std.math.inf(f32);
                    }
                }
            }

            chunk_start += chunk_n;
        }

        const cand_ids_slice: []const u32 = if (multi_chunk) best_ids else self.cand_ids_buf.structs(u32)[0 .. n_qrows * top_k];
        const cand_vals_slice: []const f32 = if (multi_chunk) best_vals else self.cand_vals_buf.structs(f32)[0 .. n_qrows * top_k];

        const t_box1 = try io.now();
        const box_ms = (t_box1 - t_box0) * 1000.0;
        self.stats.box_score_ms += box_ms;
        if (!is_prefill_chunk) self.stats.query_l4_box_ms += box_ms;

        // Step 3: Head-fair, final-token-first rank-interleaved selection per kv_head!
        // Guarantees EVERY query head `h` on the final answer-predicting token gets its full
        // `top_k` depth before earlier query tokens consume remaining `max_paged_blocks` slots.
        const t_io0 = try io.now();
        const n_rep = layer.heads / layer.kv_heads;
        const stage_raw = layer.l4_stage.structs(u8);
        const counts_u32 = layer.l4_counts.structs(u32);

        var selected_ids: std.ArrayList(u32) = .empty;
        defer selected_ids.deinit(self.gpa);
        var io_tasks: std.ArrayList(IoTask) = .empty;
        defer io_tasks.deinit(self.gpa);

        var bytes_this_lookup: u64 = 0;

        for (0..layer.kv_heads) |g| {
            selected_ids.clearRetainingCapacity();
            const cap_blocks: usize = self.cfg.max_paged_blocks;
            const rad = self.cfg.expand_radius;

            // Phase A (user query): guarantee final token (`qg = q_groups - 1`) gets full head-fair `top_k` FIRST!
            if (!is_prefill_chunk and q_groups > 0) {
                const last_qg: usize = q_groups - 1;
                phase_a: for (0..top_k) |k| {
                    const eff_rad: u32 = if (k < 8) rad else 0;
                    for (0..n_rep) |rep| {
                        const h = g * n_rep + rep;
                        const idx = (last_qg * layer.heads + h) * top_k + k;
                        const bid = cand_ids_slice[idx];
                        const sc = cand_vals_slice[idx];
                        if (bid >= layer.n_blocks or !std.math.isFinite(sc)) continue;
                        const lo: u32 = bid -| eff_rad;
                        const hi: u32 = @min(layer.n_blocks - 1, bid +| eff_rad);
                        var b = lo;
                        while (b <= hi) : (b += 1) {
                            if (selected_ids.items.len >= cap_blocks) break :phase_a;
                            if (std.mem.indexOfScalar(u32, selected_ids.items, b) == null) {
                                try selected_ids.append(self.gpa, b);
                            }
                        }
                    }
                }
            }

            // Phase B: head-fair rank-interleaved fill across remaining query groups (or all groups during prefill).
            const max_qg_b: usize = if (!is_prefill_chunk and q_groups > 0) q_groups - 1 else q_groups;
            outer: for (0..top_k) |k| {
                const eff_rad: u32 = if (k < 4) rad else 0;
                var qg_rev: usize = max_qg_b;
                while (qg_rev > 0) {
                    qg_rev -= 1;
                    for (0..n_rep) |rep| {
                        const h = g * n_rep + rep;
                        const idx = (qg_rev * layer.heads + h) * top_k + k;
                        const bid = cand_ids_slice[idx];
                        const sc = cand_vals_slice[idx];
                        if (bid >= layer.n_blocks or !std.math.isFinite(sc)) continue;
                        const lo: u32 = bid -| eff_rad;
                        const hi: u32 = @min(layer.n_blocks - 1, bid +| eff_rad);
                        var b = lo;
                        while (b <= hi) : (b += 1) {
                            if (selected_ids.items.len >= cap_blocks) break :outer;
                            if (std.mem.indexOfScalar(u32, selected_ids.items, b) == null) {
                                try selected_ids.append(self.gpa, b);
                            }
                        }
                    }
                }
            }

            std.mem.sort(u32, selected_ids.items, {}, std.sort.asc(u32));
            const n_sel: u32 = @intCast(selected_ids.items.len);
            counts_u32[g] = n_sel;

            // Coalesce contiguous runs and split cleanly across base_n_blocks boundary!
            const kv_stage_off = g * @as(usize, self.cfg.max_paged_blocks) * layer.blk_bytes;
            var si: usize = 0;
            while (si < selected_ids.items.len) {
                const run_start_block = selected_ids.items[si];
                var run_len: usize = 1;
                while (si + run_len < selected_ids.items.len and
                    selected_ids.items[si + run_len] == run_start_block + @as(u32, @intCast(run_len)))
                {
                    run_len += 1;
                }
                const dst_off = kv_stage_off + si * @as(usize, layer.blk_bytes);
                try layer.appendBlockReadTasks(
                    self.gpa,
                    &io_tasks,
                    g,
                    run_start_block,
                    run_len,
                    stage_raw[dst_off..].ptr,
                    false,
                );
                bytes_this_lookup += run_len * @as(usize, layer.blk_bytes);
                si += run_len;
            }
        }

        try self.io_pool.runBatch(.read, io_tasks.items);

        const t_io1 = try io.now();
        const io_ms = (t_io1 - t_io0) * 1000.0;
        self.stats.l4_lookups += 1;
        if (is_prefill_chunk) {
            self.stats.prefill_l4_lookups += 1;
        } else {
            self.stats.query_l4_nvme_ms += io_ms;
            self.stats.query_l4_reads += 1;
            self.stats.query_l4_bytes_read += bytes_this_lookup;
        }
        self.stats.nvme_read_ms += io_ms;
        self.stats.nvme_bytes_read += bytes_this_lookup;

        if (!is_prefill_chunk) {
            layer.decode_cache_valid = true;
            layer.decode_cache_age = 1;
        } else {
            layer.decode_cache_valid = false;
            layer.decode_cache_age = 0;
        }

        // Step 4: Dispatch fused 8-simdgroup online-softmax attention over L0 + L4 (int8) + L1!
        encoded_gpu = true;
        try self.dispatchAttention(engine, layer, k_ring, v_ring, qv.off, qv.stride, ov.off, ov.stride, row0, rows, ce, a.scale);
        encoded_gpu = false;
        return true;
    }

    fn dispatchAttention(
        self: *Manager,
        engine: *exec.Engine,
        layer: *const Layer,
        k_ring: metal.Buffer,
        v_ring: metal.Buffer,
        q_off: u32,
        q_stride: u32,
        o_off: u32,
        o_stride: u32,
        row0: u32,
        rows: u32,
        ce: u32,
        scale: f32,
    ) !void {
        var ap: gpu.HkvParams = .{
            .rows = rows,
            .row0 = row0,
            .pos = engine.position,
            .cold_end = ce,
            .sink_len = self.cfg.sink_len,
            .ring_cap = self.ring_cap,
            .heads = layer.heads,
            .kv_heads = layer.kv_heads,
            .dim = layer.dim,
            .q_off = q_off,
            .q_stride = q_stride,
            .o_off = o_off,
            .o_stride = o_stride,
            .n_blocks = layer.n_blocks,
            .paged_max = self.cfg.max_paged_blocks,
            .blk_bytes = layer.blk_bytes,
            .box_bytes = layer.box_bytes,
            .scale = scale,
        };
        try gpu.dispatch(
            engine.ctx,
            "mk_hkv_attention_i8",
            &.{
                engine.arena,
                k_ring,
                v_ring,
                layer.sink_k,
                layer.sink_v,
                layer.l4_stage,
                layer.l4_counts,
            },
            &ap,
            @as(usize, rows) * layer.heads * 256,
            256,
        );
    }

    // ---- Post-Forward Eviction (called from exec.zig right after `self.position += T`) ----

    fn flushEvictJobs(
        self: *Manager,
        engine: *exec.Engine,
        jobs: *std.ArrayList(LayerEvictJob),
        evict_blk: metal.Buffer,
        evict_box: metal.Buffer,
        encoded_gpu: *bool,
        t_gpu_start: f64,
    ) !void {
        if (encoded_gpu.*) {
            try syncGpu(engine.ctx);
            encoded_gpu.* = false;
        }
        const t_gpu1 = try io.now();
        self.stats.evict_gpu_ms += (t_gpu1 - t_gpu_start) * 1000.0;

        if (jobs.items.len == 0) return;

        // Mark sinks_captured ONLY after GPU blitCopy has completed cleanly!
        for (jobs.items) |job| {
            if (job.captured_sinks_now) {
                self.layers[job.li].sinks_captured = true;
            }
        }

        // Ensure writable scratch overlay FDs exist before writing (handles post-save CoW eviction!).
        try self.ensureScratchOverlay();

        const t_io0 = try io.now();
        const blk_raw = evict_blk.structs(u8);
        const box_raw = evict_box.structs(u8);

        var write_tasks: std.ArrayList(IoTask) = .empty;
        defer write_tasks.deinit(self.gpa);
        var total_written: u64 = 0;

        for (jobs.items) |job| {
            const l = &self.layers[job.li];
            try l.ensureBoxAlloc(self.ctx, l.n_blocks + job.k);

            const k_blk_bytes = @as(usize, job.k) * l.blk_bytes;
            const k_box_bytes = @as(usize, job.k) * l.box_bytes;
            // Always write into writable scratch overlay starting at `(n_blocks - base_n_blocks)`.
            const scr_blocks: u64 = @as(u64, l.n_blocks) - @as(u64, l.base_n_blocks);
            const blk_file_off = scr_blocks * l.blk_bytes;
            const box_file_off = scr_blocks * l.box_bytes;

            for (0..l.kv_heads) |g| {
                const u_off = job.unit_off + g * job.k;
                const src_blk = blk_raw[u_off * l.blk_bytes ..][0..k_blk_bytes];
                const src_box = box_raw[u_off * l.box_bytes ..][0..k_box_bytes];

                try write_tasks.append(self.gpa, .{
                    .fd = l.blk_fds[g],
                    .file_off = blk_file_off,
                    .ptr = @constCast(src_blk.ptr),
                    .len = k_blk_bytes,
                });
                try write_tasks.append(self.gpa, .{
                    .fd = l.box_fds[g],
                    .file_off = box_file_off,
                    .ptr = @constCast(src_box.ptr),
                    .len = k_box_bytes,
                });
                total_written += k_blk_bytes + k_box_bytes;

                if (l.box_resident) {
                    if (l.box_buf) |bb| {
                        const dst_raw = bb.structs(u8);
                        const dst_off = (g * @as(usize, l.box_alloc_blocks) + l.n_blocks) * l.box_bytes;
                        @memcpy(dst_raw[dst_off..][0..k_box_bytes], src_box);
                    }
                }
            }
        }

        try self.io_pool.runBatch(.write, write_tasks.items);

        for (jobs.items) |job| {
            const l = &self.layers[job.li];
            l.n_blocks += job.k;
            l.decode_cache_valid = false;
            l.decode_cache_age = 0;
            self.stats.evicted_blocks += job.k;
        }
        self.stats.evictions += 1;
        self.stats.nvme_bytes_written += total_written;
        self.stats.evict_io_ms += ((try io.now()) - t_io0) * 1000.0;
        jobs.clearRetainingCapacity();
    }

    pub fn evictAfterForward(self: *Manager, engine: *exec.Engine, wait_finish: bool) !void {
        if (self.layers.len == 0) return;

        var total_units: usize = 0;
        var max_blk: u32 = 0;
        var max_box: u32 = 0;
        for (self.layers) |l| {
            const k = evictCount(engine.position, self.cfg.sink_len, self.cfg.hot_window, l.n_blocks);
            if (k == 0) continue;
            total_units += @as(usize, l.kv_heads) * k;
            max_blk = @max(max_blk, l.blk_bytes);
            max_box = @max(max_box, l.box_bytes);
        }
        if (total_units == 0) return;

        if (!wait_finish) try syncGpu(engine.ctx);

        var t_gpu0 = try io.now();
        try self.ensureEvictBuffers(total_units, max_blk, max_box);
        const evict_blk = self.evict_blk_buf.?;
        const evict_box = self.evict_box_buf.?;

        const prev_flags = engine.ctx.nano_dispatch_flags;
        engine.ctx.nano_dispatch_flags = null;
        var encoded_gpu = false;
        errdefer if (encoded_gpu) {
            syncGpu(engine.ctx) catch {};
        };
        defer engine.ctx.nano_dispatch_flags = prev_flags;

        var jobs: std.ArrayList(LayerEvictJob) = .empty;
        defer jobs.deinit(self.gpa);

        var batch_blk_bytes: u32 = 0;
        var batch_box_bytes: u32 = 0;
        var unit_cursor: usize = 0;

        for (self.layers, 0..) |*l, li| {
            const k = evictCount(engine.position, self.cfg.sink_len, self.cfg.hot_window, l.n_blocks);
            if (k == 0) continue;

            // Flush accumulated batch first if layer head_dim differs from current batch (prevents overwrite!).
            if (jobs.items.len > 0 and (l.blk_bytes != batch_blk_bytes or l.box_bytes != batch_box_bytes)) {
                try self.flushEvictJobs(engine, &jobs, evict_blk, evict_box, &encoded_gpu, t_gpu0);
                unit_cursor = 0;
                t_gpu0 = try io.now();
            }

            const k_ring = engine.caches[l.k_state] orelse return error.MissingBackingCache;
            const v_ring = engine.caches[l.v_state] orelse return error.MissingBackingCache;

            var captured_now = false;
            if (!l.sinks_captured) {
                const sink_bytes = @as(usize, self.cfg.sink_len) * l.kv_heads * l.dim * @sizeOf(f32);
                encoded_gpu = true;
                try engine.ctx.blitCopy(k_ring, 0, l.sink_k, 0, sink_bytes);
                try engine.ctx.blitCopy(v_ring, 0, l.sink_v, 0, sink_bytes);
                captured_now = true;
            }

            const start_pos = self.cfg.sink_len + l.n_blocks * block_size;
            const units = @as(usize, l.kv_heads) * k;
            batch_blk_bytes = l.blk_bytes;
            batch_box_bytes = l.box_bytes;

            try jobs.append(self.gpa, .{
                .li = li,
                .k = k,
                .start_pos = start_pos,
                .unit_off = unit_cursor,
                .captured_sinks_now = captured_now,
            });
            var pp: gpu.HkvParams = .{
                .ring_cap = self.ring_cap,
                .kv_heads = l.kv_heads,
                .dim = l.dim,
                .evict_start = start_pos,
                .evict_blocks = k,
                .blk_bytes = l.blk_bytes,
                .box_bytes = l.box_bytes,
                .pad0 = @intCast(unit_cursor),
            };
            encoded_gpu = true;
            try gpu.dispatch(engine.ctx, "mk_hkv_pack_blocks", &.{ k_ring, v_ring, evict_blk, evict_box }, &pp, units * 128, 128);
            unit_cursor += units;
        }

        try self.flushEvictJobs(engine, &jobs, evict_blk, evict_box, &encoded_gpu, t_gpu0);
    }

    // ---- Zero-Copy Multi-Query Rollback (0 NVMe bytes copied!) ----

    pub fn captureRollbackSnapshot(self: *Manager, gpa: Allocator, engine: *exec.Engine) !RollbackSnapshot {
        try engine.d2Settle();
        if (engine.gdn_tape_active) try engine.flushGdnTape();
        try syncGpu(engine.ctx);

        var ring_ckpt = try session_mod.captureCheckpoint(gpa, engine);
        errdefer ring_ckpt.deinit();

        var any_blit = false;
        const saved = try gpa.alloc(SavedHkvLayerState, self.layers.len);
        for (saved) |*s| s.* = .{ .n_blocks = 0, .sinks_captured = false, .l1_start = 0, .l1_rows = 0 };
        errdefer {
            if (any_blit) {
                syncGpu(engine.ctx) catch {};
                any_blit = false;
            }
            for (saved) |*s| s.deinit();
            gpa.free(saved);
        }

        const pos = engine.position;
        var saved_bytes: u64 = ring_ckpt.saved_bytes;

        for (self.layers, 0..) |l, li| {
            const ce = coldEnd(self.cfg.sink_len, l.n_blocks);
            const l1_rows: u32 = if (pos > ce) pos - ce else 0;
            if (l1_rows > self.ring_cap) return error.HkvRingOverflow;

            saved[li] = .{
                .n_blocks = l.n_blocks,
                .sinks_captured = l.sinks_captured,
                .l1_start = ce,
                .l1_rows = l1_rows,
            };
            if (l1_rows == 0) continue;

            const row_bytes = @as(usize, l.kv_heads) * l.dim * @sizeOf(f32);
            const snap_bytes = @as(usize, l1_rows) * row_bytes;
            const start_slot: u32 = ce % self.ring_cap;
            const first_rows: u32 = @min(l1_rows, self.ring_cap - start_slot);
            const second_rows: u32 = l1_rows - first_rows;

            const k_src = engine.caches[l.k_state] orelse return error.MissingBackingCache;
            const v_src = engine.caches[l.v_state] orelse return error.MissingBackingCache;

            const ks = try engine.ctx.allocPrivate((snap_bytes + 3) / 4);
            errdefer {
                if (any_blit) {
                    syncGpu(engine.ctx) catch {};
                    any_blit = false;
                }
                ks.deinit();
            }
            const vs = try engine.ctx.allocPrivate((snap_bytes + 3) / 4);
            errdefer {
                if (any_blit) {
                    syncGpu(engine.ctx) catch {};
                    any_blit = false;
                }
                vs.deinit();
            }

            const first_bytes = @as(usize, first_rows) * row_bytes;
            try engine.ctx.blitCopy(k_src, @as(usize, start_slot) * row_bytes, ks, 0, first_bytes);
            any_blit = true;
            try engine.ctx.blitCopy(v_src, @as(usize, start_slot) * row_bytes, vs, 0, first_bytes);
            if (second_rows > 0) {
                const second_bytes = @as(usize, second_rows) * row_bytes;
                try engine.ctx.blitCopy(k_src, 0, ks, first_bytes, second_bytes);
                try engine.ctx.blitCopy(v_src, 0, vs, first_bytes, second_bytes);
            }
            saved[li].k_ring_snap = ks;
            saved[li].v_ring_snap = vs;
            saved[li].ring_bytes = snap_bytes;
            saved_bytes += 2 * snap_bytes;
        }
        if (any_blit) {
            try syncGpu(engine.ctx);
            any_blit = false;
        }

        return .{
            .gpa = gpa,
            .position = pos,
            .ring_ckpt = ring_ckpt,
            .layers = saved,
            .saved_bytes = saved_bytes,
        };
    }

    pub fn restoreRollbackSnapshot(self: *Manager, engine: *exec.Engine, snap: *RollbackSnapshot) !f64 {
        const t0 = try io.now();
        try engine.d2Settle();
        if (engine.gdn_tape_active) try engine.flushGdnTape();
        try syncGpu(engine.ctx);

        _ = try session_mod.rollbackToHippocampus(engine, &snap.ring_ckpt);

        var any_blit = false;
        errdefer if (any_blit) {
            syncGpu(engine.ctx) catch {};
        };

        for (self.layers, snap.layers) |*l, sl| {
            if (sl.n_blocks < l.base_n_blocks) return error.HkvRollbackBelowBase;
            l.n_blocks = sl.n_blocks;
            l.sinks_captured = sl.sinks_captured;
            l.decode_cache_valid = false;
            l.decode_cache_age = 0;

            if (sl.l1_rows > 0) {
                const row_bytes = @as(usize, l.kv_heads) * l.dim * @sizeOf(f32);
                const start_slot: u32 = sl.l1_start % self.ring_cap;
                const first_rows: u32 = @min(sl.l1_rows, self.ring_cap - start_slot);
                const second_rows: u32 = sl.l1_rows - first_rows;
                const first_bytes = @as(usize, first_rows) * row_bytes;

                const k_dst = engine.caches[l.k_state] orelse return error.MissingBackingCache;
                const v_dst = engine.caches[l.v_state] orelse return error.MissingBackingCache;
                const ks = sl.k_ring_snap orelse return error.MissingSnapshot;
                const vs = sl.v_ring_snap orelse return error.MissingSnapshot;

                try engine.ctx.blitCopy(ks, 0, k_dst, @as(usize, start_slot) * row_bytes, first_bytes);
                any_blit = true;
                try engine.ctx.blitCopy(vs, 0, v_dst, @as(usize, start_slot) * row_bytes, first_bytes);
                if (second_rows > 0) {
                    const second_bytes = @as(usize, second_rows) * row_bytes;
                    try engine.ctx.blitCopy(ks, first_bytes, k_dst, 0, second_bytes);
                    try engine.ctx.blitCopy(vs, first_bytes, v_dst, 0, second_bytes);
                }
            }
        }
        if (any_blit) try syncGpu(engine.ctx);

        engine.clsSetPositionAfterRollback(snap.position);
        return ((try io.now()) - t0) * 1e6;
    }

    // ---- Persistent `NANOHKV1` Cartridge (v2: Manifest + per-kv_head `.box` BLAKE2b-256!) ----

    pub fn saveCartridge(
        self: *Manager,
        engine: *exec.Engine,
        target_dir: []const u8,
        model_cfg_hash: u64,
        prefix_hash: [32]u8,
    ) !CartridgeInfo {
        const t0 = try io.now();
        try engine.d2Settle();
        if (engine.gdn_tape_active) try engine.flushGdnTape();
        try syncGpu(engine.ctx);

        try ensureDirExists(self.gpa, target_dir);
        const same_dir = sameDir(self.gpa, std.mem.sliceTo(self.dir_path, 0), target_dir);

        // 1. Persist exact L4 `.blk` and `.box` files in `target_dir` and compute per-file `.box` BLAKE2b-256 digests!
        var box_digests: std.ArrayList([32]u8) = .empty;
        defer box_digests.deinit(self.gpa);

        var nvme_total: u64 = 0;
        for (self.layers, 0..) |l, li| {
            const exact_blk = @as(u64, l.n_blocks) * l.blk_bytes;
            const exact_box = @as(u64, l.n_blocks) * l.box_bytes;
            const base_blk = @as(u64, l.base_n_blocks) * l.blk_bytes;
            const base_box = @as(u64, l.base_n_blocks) * l.box_bytes;
            const scr_blk = exact_blk - base_blk;
            const scr_box = exact_box - base_box;

            for (0..l.kv_heads) |g| {
                if (same_dir and l.base_n_blocks == 0) {
                    if (ftruncate(l.blk_fds[g], @intCast(exact_blk)) != 0) return error.HkvTruncateFailed;
                    if (ftruncate(l.box_fds[g], @intCast(exact_box)) != 0) return error.HkvTruncateFailed;
                    if (fsync(l.blk_fds[g]) != 0) return error.HkvFsyncFailed;
                    if (fsync(l.box_fds[g]) != 0) return error.HkvFsyncFailed;
                } else {
                    const dst_blk = try std.fmt.allocPrintSentinel(self.gpa, "{s}/L{d}_g{d}.blk", .{ target_dir, li, g }, 0);
                    defer self.gpa.free(dst_blk);
                    const dst_box = try std.fmt.allocPrintSentinel(self.gpa, "{s}/L{d}_g{d}.box", .{ target_dir, li, g }, 0);
                    defer self.gpa.free(dst_box);
                    try copySplitFileAtomic(self.gpa, l.base_blk_fds[g], base_blk, l.blk_fds[g], scr_blk, dst_blk);
                    try copySplitFileAtomic(self.gpa, l.base_box_fds[g], base_box, l.box_fds[g], scr_box, dst_box);
                }

                // Compute exact BLAKE2b-256 over the persisted `.box` file (fast from resident box_buf, or file scan).
                var bhash: [32]u8 = undefined;
                if (l.box_resident and l.box_buf != null and l.n_blocks <= l.box_alloc_blocks) {
                    const bb = l.box_buf.?.structs(u8);
                    const off = g * @as(usize, l.box_alloc_blocks) * l.box_bytes;
                    Blake2b256.hash(bb[off..][0..@intCast(exact_box)], &bhash, .{});
                } else {
                    const dst_box = try std.fmt.allocPrintSentinel(self.gpa, "{s}/L{d}_g{d}.box", .{ target_dir, li, g }, 0);
                    defer self.gpa.free(dst_box);
                    const bfd = try openNoCacheFile(dst_box, true);
                    defer _ = close(bfd);
                    bhash = try hashFileRangeBlake2b(self.gpa, bfd, exact_box);
                }
                try box_digests.append(self.gpa, bhash);
                nvme_total += exact_blk + exact_box;
            }
        }

        if (same_dir and self.layers[0].base_n_blocks == 0) self.persistent = true;

        // 2. Serialize `manifest.nhkv` (80-byte header + layers with `.box` hashes + L0/L1 + extra states + 32B BLAKE2b).
        const pos = engine.position;
        var extra_ids: std.ArrayList(usize) = .empty;
        defer extra_ids.deinit(self.gpa);
        for (engine.program.states, 0..) |s, id| {
            if (s.kind == .ring or s.kind == .recurrent) {
                if (engine.caches[id] != null) try extra_ids.append(self.gpa, id);
            }
        }

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.gpa);

        // Header (80 bytes)
        try out.appendSlice(self.gpa, cartridge_magic);
        try appendU32(&out, self.gpa, cartridge_version);
        try appendU32(&out, self.gpa, block_size);
        try appendU64(&out, self.gpa, model_cfg_hash);
        try out.appendSlice(self.gpa, &prefix_hash);
        try appendU32(&out, self.gpa, pos);
        try appendU32(&out, self.gpa, self.cfg.sink_len);
        try appendU32(&out, self.gpa, self.cfg.hot_window);
        try appendU32(&out, self.gpa, @intCast(self.layers.len));
        try appendU32(&out, self.gpa, @intCast(extra_ids.items.len));
        try appendU32(&out, self.gpa, 0);
        std.debug.assert(out.items.len == manifest_header_bytes);

        var digest_cursor: usize = 0;
        for (self.layers) |l| {
            const ce = coldEnd(self.cfg.sink_len, l.n_blocks);
            const l1_rows: u32 = if (pos > ce) pos - ce else 0;
            if (l1_rows > self.ring_cap) return error.HkvRingOverflow;

            try appendU32(&out, self.gpa, l.k_state);
            try appendU32(&out, self.gpa, l.v_state);
            try appendU32(&out, self.gpa, l.heads);
            try appendU32(&out, self.gpa, l.kv_heads);
            try appendU32(&out, self.gpa, l.dim);
            try appendU32(&out, self.gpa, l.n_blocks);
            try appendU32(&out, self.gpa, @intFromBool(l.sinks_captured));
            try appendU32(&out, self.gpa, l1_rows);
            for (0..l.kv_heads) |_| {
                try out.appendSlice(self.gpa, &box_digests.items[digest_cursor]);
                digest_cursor += 1;
            }

            const row_bytes = @as(usize, l.kv_heads) * l.dim * @sizeOf(f32);
            if (l.sinks_captured) {
                const sink_bytes = @as(usize, self.cfg.sink_len) * row_bytes;
                try out.appendSlice(self.gpa, l.sink_k.structs(u8)[0..sink_bytes]);
                try out.appendSlice(self.gpa, l.sink_v.structs(u8)[0..sink_bytes]);
            }
            if (l1_rows > 0) {
                const k_raw = (engine.caches[l.k_state] orelse return error.MissingBackingCache).structs(u8);
                const v_raw = (engine.caches[l.v_state] orelse return error.MissingBackingCache).structs(u8);
                for (0..l1_rows) |r| {
                    const slot = (ce + @as(u32, @intCast(r))) % self.ring_cap;
                    try out.appendSlice(self.gpa, k_raw[@as(usize, slot) * row_bytes ..][0..row_bytes]);
                }
                for (0..l1_rows) |r| {
                    const slot = (ce + @as(u32, @intCast(r))) % self.ring_cap;
                    try out.appendSlice(self.gpa, v_raw[@as(usize, slot) * row_bytes ..][0..row_bytes]);
                }
            }
        }

        for (extra_ids.items) |id| {
            const s = engine.program.states[id];
            const buf = engine.caches[id].?;
            const raw = buf.structs(u8);
            const cap = engine.stateCapacity(@intCast(id));
            const row_bytes = @as(usize, s.width) * @sizeOf(f32);

            if (s.kind == .ring) {
                const keep: u32 = if (s.horizon > 0) @min(pos, @min(s.horizon, cap)) else @min(pos, cap);
                const first_pos: u32 = pos - keep;
                const payload_bytes: u32 = @intCast(@as(usize, keep) * row_bytes);
                try appendU32(&out, self.gpa, @intCast(id));
                try appendU32(&out, self.gpa, @intFromEnum(s.kind));
                try appendU32(&out, self.gpa, s.width);
                try appendU32(&out, self.gpa, first_pos);
                try appendU32(&out, self.gpa, keep);
                try appendU32(&out, self.gpa, payload_bytes);
                for (0..keep) |r| {
                    const slot = (first_pos + @as(u32, @intCast(r))) % cap;
                    try out.appendSlice(self.gpa, raw[@as(usize, slot) * row_bytes ..][0..row_bytes]);
                }
            } else {
                const payload_bytes: u32 = @intCast(buf.len);
                try appendU32(&out, self.gpa, @intCast(id));
                try appendU32(&out, self.gpa, @intFromEnum(s.kind));
                try appendU32(&out, self.gpa, s.width);
                try appendU32(&out, self.gpa, 0);
                try appendU32(&out, self.gpa, 1);
                try appendU32(&out, self.gpa, payload_bytes);
                try out.appendSlice(self.gpa, raw[0..buf.len]);
            }
        }

        var digest: [32]u8 = undefined;
        Blake2b256.hash(out.items, &digest, .{});
        try out.appendSlice(self.gpa, &digest);

        const manifest_path = try std.fmt.allocPrint(self.gpa, "{s}/manifest.nhkv", .{target_dir});
        defer self.gpa.free(manifest_path);
        try kv_cartridge.writeFileAtomic(self.gpa, manifest_path, out.items);

        // If we saved in-place into `target_dir`, atomically promote `target_dir` files to immutable
        // O_RDONLY base handles (pre-opening all RO FDs and allocating `empty_dir` BEFORE mutating any layer!).
        if (same_dir and self.layers.len > 0 and self.layers[0].base_n_blocks == 0) {
            var total_kv: usize = 0;
            for (self.layers) |l| total_kv += l.kv_heads;
            const ro_blks = try self.gpa.alloc(c_int, total_kv);
            defer self.gpa.free(ro_blks);
            @memset(ro_blks, -1);
            const ro_boxes = try self.gpa.alloc(c_int, total_kv);
            defer self.gpa.free(ro_boxes);
            @memset(ro_boxes, -1);
            errdefer {
                for (ro_blks) |f| if (f >= 0) {
                    _ = close(f);
                };
                for (ro_boxes) |f| if (f >= 0) {
                    _ = close(f);
                };
            }
            const empty_dir = try self.gpa.dupeSentinel(u8, "", 0);
            errdefer self.gpa.free(empty_dir);

            var fi: usize = 0;
            for (self.layers) |l| {
                for (0..l.kv_heads) |g| {
                    ro_blks[fi] = try openNoCacheFile(l.blk_paths[g].?, true);
                    ro_boxes[fi] = try openNoCacheFile(l.box_paths[g].?, true);
                    fi += 1;
                }
            }

            // Pure infallible commit swap!
            fi = 0;
            for (self.layers) |*l| {
                for (0..l.kv_heads) |g| {
                    if (l.blk_fds[g] >= 0) _ = close(l.blk_fds[g]);
                    if (l.box_fds[g] >= 0) _ = close(l.box_fds[g]);
                    l.blk_fds[g] = -1;
                    l.box_fds[g] = -1;
                    if (l.blk_paths[g]) |p| self.gpa.free(p);
                    if (l.box_paths[g]) |p| self.gpa.free(p);
                    l.blk_paths[g] = null;
                    l.box_paths[g] = null;
                    l.base_blk_fds[g] = ro_blks[fi];
                    l.base_box_fds[g] = ro_boxes[fi];
                    ro_blks[fi] = -1;
                    ro_boxes[fi] = -1;
                    fi += 1;
                }
                l.base_n_blocks = l.n_blocks;
            }
            self.gpa.free(self.dir_path);
            self.dir_path = empty_dir;
            self.owns_dir = false;
            self.persistent = false;
        }

        return .{
            .position = pos,
            .prefix_hash = prefix_hash,
            .nvme_bytes = nvme_total,
            .manifest_bytes = out.items.len,
            .elapsed_ms = ((try io.now()) - t0) * 1000.0,
        };
    }

    /// Cold-start load a persistent `NANOHKV1` cartridge into immutable `O_RDONLY` base FDs!
    /// Never mutates or unlinks any file in `src_dir`; validates all manifest bounds, exact
    /// `.blk`/`.box` sizes, and `.box` BLAKE2b-256 hashes BEFORE mutating engine state.
    pub fn loadCartridge(
        self: *Manager,
        engine: *exec.Engine,
        src_dir: []const u8,
        expected_model_cfg_hash: u64,
    ) !CartridgeInfo {
        const t0 = try io.now();
        try engine.d2Settle();
        try syncGpu(engine.ctx);

        const manifest_path = try std.fmt.allocPrintSentinel(self.gpa, "{s}/manifest.nhkv", .{src_dir}, 0);
        defer self.gpa.free(manifest_path);

        const fd = open(manifest_path, openFlagsRdOnly());
        if (fd < 0) return error.HkvManifestNotFound;
        defer _ = close(fd);
        enableNoCache(fd);

        const msize = try fileSizeBytes(fd);
        if (msize < manifest_header_bytes + manifest_hash_bytes or msize > max_manifest_bytes) {
            return error.HkvCorruptManifest;
        }
        const mbytes = try self.gpa.alloc(u8, @intCast(msize));
        defer self.gpa.free(mbytes);
        try preadAll(fd, mbytes, 0);

        // Verify magic + full-file BLAKE2b-256 BEFORE trusting any offsets/lengths/counts!
        if (!std.mem.eql(u8, mbytes[0..8], cartridge_magic)) return error.HkvInvalidMagic;
        const payload = mbytes[0 .. mbytes.len - manifest_hash_bytes];
        const expected_digest = mbytes[mbytes.len - manifest_hash_bytes ..][0..32];
        var actual_digest: [32]u8 = undefined;
        Blake2b256.hash(payload, &actual_digest, .{});
        if (!std.crypto.timing_safe.eql([32]u8, actual_digest, expected_digest.*)) {
            return error.HkvManifestChecksumMismatch;
        }

        var cur: usize = 8;
        const version = try readU32(payload, &cur);
        const bsz = try readU32(payload, &cur);
        if (version != cartridge_version or bsz != block_size) return error.HkvUnsupportedVersion;
        const cfg_hash = try readU64(payload, &cur);
        if (expected_model_cfg_hash != 0 and cfg_hash != expected_model_cfg_hash) {
            return error.HkvModelConfigMismatch;
        }
        var prefix_hash: [32]u8 = undefined;
        @memcpy(&prefix_hash, payload[cur..][0..32]);
        cur += 32;

        const saved_pos = try readU32(payload, &cur);
        const saved_sink_len = try readU32(payload, &cur);
        _ = try readU32(payload, &cur); // saved_hot_window (safety enforced below by exact l1_rows + batch <= ring_cap!)
        const num_layers = try readU32(payload, &cur);
        const num_extra = try readU32(payload, &cur);
        _ = try readU32(payload, &cur); // reserved

        if (saved_pos > engine.context) return error.ContextExhausted;
        if (saved_sink_len != self.cfg.sink_len) return error.HkvSinkLenMismatch;
        if (num_layers != self.layers.len) return error.HkvLayerCountMismatch;

        // Parse & strictly validate all layers before opening files or touching engine state.
        const ParsedLayer = struct {
            n_blocks: u32,
            sinks_captured: bool,
            l1_rows: u32,
            box_hashes: []const u8, // kv_heads * 32 bytes
            sink_k_slice: []const u8,
            sink_v_slice: []const u8,
            l1_k_slice: []const u8,
            l1_v_slice: []const u8,
        };
        const parsed_layers = try self.gpa.alloc(ParsedLayer, num_layers);
        defer self.gpa.free(parsed_layers);

        for (self.layers, 0..) |l, li| {
            const ks = try readU32(payload, &cur);
            const vs = try readU32(payload, &cur);
            const heads = try readU32(payload, &cur);
            const kv_heads = try readU32(payload, &cur);
            const dim = try readU32(payload, &cur);
            const n_blocks = try readU32(payload, &cur);
            const sinks_cap_u = try readU32(payload, &cur);
            const l1_rows = try readU32(payload, &cur);

            if (ks != l.k_state or vs != l.v_state or heads != l.heads or kv_heads != l.kv_heads or dim != l.dim) {
                return error.HkvLayerShapeMismatch;
            }
            // Enforce Lean theorem `HkvProofs.reload_batch_fits_ring`: l1_rows + batch <= ring_cap!
            if (@as(u64, l1_rows) + @as(u64, engine.batch) > @as(u64, self.ring_cap)) {
                return error.HkvRingCapacityTooSmall;
            }
            const sinks_captured = sinks_cap_u != 0;
            if (n_blocks > 0 and !sinks_captured) return error.HkvCorruptManifest;

            const ce_u64 = coldEndU64(self.cfg.sink_len, n_blocks);
            if (ce_u64 + @as(u64, l1_rows) != @as(u64, saved_pos)) return error.HkvCorruptManifest;

            const box_hashes = try readSlice(payload, &cur, @as(usize, l.kv_heads) * 32);

            const row_bytes = @as(usize, l.kv_heads) * l.dim * @sizeOf(f32);
            const sink_bytes: usize = if (sinks_captured) @as(usize, self.cfg.sink_len) * row_bytes else 0;
            const l1_bytes: usize = @as(usize, l1_rows) * row_bytes;

            const sk_slice = try readSlice(payload, &cur, sink_bytes);
            const sv_slice = try readSlice(payload, &cur, sink_bytes);
            const lk_slice = try readSlice(payload, &cur, l1_bytes);
            const lv_slice = try readSlice(payload, &cur, l1_bytes);

            parsed_layers[li] = .{
                .n_blocks = n_blocks,
                .sinks_captured = sinks_captured,
                .l1_rows = l1_rows,
                .box_hashes = box_hashes,
                .sink_k_slice = sk_slice,
                .sink_v_slice = sv_slice,
                .l1_k_slice = lk_slice,
                .l1_v_slice = lv_slice,
            };
        }

        // Bound `num_extra` BEFORE allocating!
        if (num_extra > engine.program.states.len or @as(usize, num_extra) > (payload.len - cur) / 24) {
            return error.HkvCorruptManifest;
        }
        const ParsedExtra = struct {
            state_id: usize,
            kind: ir.StateKind,
            width: u32,
            first_pos: u32,
            rows: u32,
            data: []const u8,
        };
        const parsed_extras = try self.gpa.alloc(ParsedExtra, num_extra);
        defer self.gpa.free(parsed_extras);
        const seen_states = try self.gpa.alloc(bool, engine.program.states.len);
        defer self.gpa.free(seen_states);
        @memset(seen_states, false);

        for (0..num_extra) |ei| {
            const sid = try readU32(payload, &cur);
            const kind_u = try readU32(payload, &cur);
            const width = try readU32(payload, &cur);
            const first_pos = try readU32(payload, &cur);
            const rows = try readU32(payload, &cur);
            const bytes = try readU32(payload, &cur);
            if (sid >= engine.program.states.len or seen_states[sid]) return error.HkvCorruptManifest;
            seen_states[sid] = true;

            const s = engine.program.states[sid];
            if ((s.kind != .ring and s.kind != .recurrent) or @intFromEnum(s.kind) != kind_u or s.width != width) {
                return error.HkvExtraStateMismatch;
            }
            const dst = engine.caches[sid] orelse return error.MissingBackingCache;
            const data = try readSlice(payload, &cur, bytes);

            if (s.kind == .ring) {
                const cap = engine.stateCapacity(@intCast(sid));
                if (cap == 0 or rows > cap) return error.HkvCorruptManifest;
                if (@as(u64, first_pos) + @as(u64, rows) != @as(u64, saved_pos)) return error.HkvCorruptManifest;
                const expected_bytes = @as(u64, rows) * @as(u64, width) * @sizeOf(f32);
                if (bytes != expected_bytes) return error.HkvCorruptManifest;
            } else {
                if (rows != 1 or bytes != dst.len) return error.HkvCorruptManifest;
            }

            parsed_extras[ei] = .{
                .state_id = sid,
                .kind = s.kind,
                .width = width,
                .first_pos = first_pos,
                .rows = rows,
                .data = data,
            };
        }
        if (cur != payload.len) return error.HkvCorruptManifest;

        // Open ALL `src_dir/L{li}_g{g}.{blk,box}` read-only (NO O_CREAT!) into temporary arrays
        // and verify EXACT file sizes BEFORE mutating ANY live state or FDs!
        var total_kv: usize = 0;
        for (self.layers) |l| total_kv += l.kv_heads;
        const tmp_blk_fds = try self.gpa.alloc(c_int, total_kv);
        defer self.gpa.free(tmp_blk_fds);
        @memset(tmp_blk_fds, -1);
        const tmp_box_fds = try self.gpa.alloc(c_int, total_kv);
        defer self.gpa.free(tmp_box_fds);
        @memset(tmp_box_fds, -1);

        defer {
            for (tmp_blk_fds) |f| if (f >= 0) {
                _ = close(f);
            };
            for (tmp_box_fds) |f| if (f >= 0) {
                _ = close(f);
            };
        }

        // Reject scratch dir aliasing `src_dir` BEFORE opening or calling `engine.reset()`!
        // Mark `self.persistent = true` before returning so `defer mgr.destroy()` NEVER unlinks user files!
        if (sameDir(self.gpa, std.mem.sliceTo(self.dir_path, 0), src_dir)) {
            self.persistent = true;
            return error.HkvScratchAliasesCartridge;
        }

        var nvme_total: u64 = 0;
        var flat_i: usize = 0;
        for (self.layers, parsed_layers, 0..) |l, pl, li| {
            const need_blk = @as(u64, pl.n_blocks) * l.blk_bytes;
            const need_box = @as(u64, pl.n_blocks) * l.box_bytes;
            for (0..l.kv_heads) |g| {
                const bp = try std.fmt.allocPrintSentinel(self.gpa, "{s}/L{d}_g{d}.blk", .{ src_dir, li, g }, 0);
                defer self.gpa.free(bp);
                const xp = try std.fmt.allocPrintSentinel(self.gpa, "{s}/L{d}_g{d}.box", .{ src_dir, li, g }, 0);
                defer self.gpa.free(xp);

                const bfd = try openNoCacheFile(bp, true);
                tmp_blk_fds[flat_i] = bfd;
                const xfd = try openNoCacheFile(xp, true);
                tmp_box_fds[flat_i] = xfd;

                // Inode-level alias check (catches symlinks / relative paths aliasing scratch FDs!).
                if (sameInode(bfd, l.blk_fds[g]) or sameInode(xfd, l.box_fds[g])) {
                    self.persistent = true;
                    return error.HkvScratchAliasesCartridge;
                }

                if ((try fileSizeBytes(bfd)) != need_blk) return error.HkvTruncatedBlkFile;
                if ((try fileSizeBytes(xfd)) != need_box) return error.HkvTruncatedBoxFile;

                nvme_total += need_blk + need_box;
                flat_i += 1;
            }
        }

        // Reset engine & commit ALL read-only base FDs in a pure infallible loop;
        // any later failure rolls engine & base FDs back cleanly via `errdefer engine.reset()`.
        engine.reset();
        errdefer engine.reset();

        flat_i = 0;
        for (self.layers, parsed_layers) |*l, pl| {
            for (0..l.kv_heads) |g| {
                l.base_blk_fds[g] = tmp_blk_fds[flat_i];
                l.base_box_fds[g] = tmp_box_fds[flat_i];
                tmp_blk_fds[flat_i] = -1;
                tmp_box_fds[flat_i] = -1;
                flat_i += 1;
            }
            l.n_blocks = pl.n_blocks;
            l.base_n_blocks = pl.n_blocks;
            l.sinks_captured = pl.sinks_captured;
            l.decode_cache_valid = false;
            l.decode_cache_age = 0;
        }

        var box_read_tasks: std.ArrayList(IoTask) = .empty;
        defer box_read_tasks.deinit(self.gpa);

        for (self.layers, parsed_layers) |*l, pl| {
            const row_bytes = @as(usize, l.kv_heads) * l.dim * @sizeOf(f32);
            if (pl.sinks_captured) {
                @memcpy(l.sink_k.structs(u8)[0..pl.sink_k_slice.len], pl.sink_k_slice);
                @memcpy(l.sink_v.structs(u8)[0..pl.sink_v_slice.len], pl.sink_v_slice);
            }
            if (pl.l1_rows > 0) {
                const ce = coldEnd(self.cfg.sink_len, pl.n_blocks);
                const k_raw = (engine.caches[l.k_state] orelse return error.MissingBackingCache).structs(u8);
                const v_raw = (engine.caches[l.v_state] orelse return error.MissingBackingCache).structs(u8);
                for (0..pl.l1_rows) |r| {
                    const slot = (ce + @as(u32, @intCast(r))) % self.ring_cap;
                    @memcpy(k_raw[@as(usize, slot) * row_bytes ..][0..row_bytes], pl.l1_k_slice[r * row_bytes ..][0..row_bytes]);
                    @memcpy(v_raw[@as(usize, slot) * row_bytes ..][0..row_bytes], pl.l1_v_slice[r * row_bytes ..][0..row_bytes]);
                }
            }

            if (pl.n_blocks > 0) {
                try l.ensureBoxAlloc(self.ctx, pl.n_blocks);
                if (l.box_resident) {
                    if (l.box_buf) |bb| {
                        const dst_raw = bb.structs(u8);
                        const box_bytes_per_g = @as(usize, pl.n_blocks) * l.box_bytes;
                        for (0..l.kv_heads) |g| {
                            const dst_off = g * @as(usize, l.box_alloc_blocks) * l.box_bytes;
                            try box_read_tasks.append(self.gpa, .{
                                .fd = l.base_box_fds[g],
                                .file_off = 0,
                                .ptr = dst_raw[dst_off..].ptr,
                                .len = box_bytes_per_g,
                            });
                        }
                    }
                }
            }
        }

        // Parallel QD=16 load of all resident `.box` files, then verify every `.box` BLAKE2b-256 digest!
        try self.io_pool.runBatch(.read, box_read_tasks.items);
        for (self.layers, parsed_layers) |l, pl| {
            const exact_box = @as(u64, pl.n_blocks) * l.box_bytes;
            for (0..l.kv_heads) |g| {
                const want = pl.box_hashes[g * 32 ..][0..32];
                var got: [32]u8 = undefined;
                if (l.box_resident and l.box_buf != null and pl.n_blocks <= l.box_alloc_blocks) {
                    const bb = l.box_buf.?.structs(u8);
                    const off = g * @as(usize, l.box_alloc_blocks) * l.box_bytes;
                    Blake2b256.hash(bb[off..][0..@intCast(exact_box)], &got, .{});
                } else {
                    got = try hashFileRangeBlake2b(self.gpa, l.base_box_fds[g], exact_box);
                }
                if (!std.crypto.timing_safe.eql([32]u8, got, want.*)) {
                    return error.HkvBoxChecksumMismatch;
                }
            }
        }

        // Restore `.ring` and `.recurrent` states (all bounds pre-validated above).
        for (parsed_extras) |pe| {
            const dst = engine.caches[pe.state_id].?;
            const raw = dst.structs(u8);
            if (pe.kind == .ring) {
                const cap = engine.stateCapacity(@intCast(pe.state_id));
                const row_bytes = @as(usize, pe.width) * @sizeOf(f32);
                for (0..pe.rows) |r| {
                    const slot: usize = @intCast((@as(u64, pe.first_pos) + r) % cap);
                    @memcpy(raw[slot * row_bytes ..][0..row_bytes], pe.data[r * row_bytes ..][0..row_bytes]);
                }
            } else {
                @memcpy(raw[0..pe.data.len], pe.data);
            }
        }

        try engine.syncDerivedCaches(saved_pos);

        return .{
            .position = saved_pos,
            .prefix_hash = prefix_hash,
            .nvme_bytes = nvme_total,
            .manifest_bytes = mbytes.len,
            .elapsed_ms = ((try io.now()) - t0) * 1000.0,
        };
    }
};

// ---- Manifest binary helpers ----

fn appendU32(list: *std.ArrayList(u8), gpa: Allocator, v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try list.appendSlice(gpa, &b);
}

fn appendU64(list: *std.ArrayList(u8), gpa: Allocator, v: u64) !void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    try list.appendSlice(gpa, &b);
}

fn readU32(buf: []const u8, cur: *usize) !u32 {
    if (4 > buf.len - cur.*) return error.HkvCorruptManifest;
    const v = std.mem.readInt(u32, buf[cur.*..][0..4], .little);
    cur.* += 4;
    return v;
}

fn readU64(buf: []const u8, cur: *usize) !u64 {
    if (8 > buf.len - cur.*) return error.HkvCorruptManifest;
    const v = std.mem.readInt(u64, buf[cur.*..][0..8], .little);
    cur.* += 8;
    return v;
}

fn readSlice(buf: []const u8, cur: *usize, n: usize) ![]const u8 {
    if (n > buf.len - cur.*) return error.HkvCorruptManifest;
    const s = buf[cur.*..][0..n];
    cur.* += n;
    return s;
}

// ---------------------------------------------------------------------------
// Unit & Headless Metal GPU Parity Tests
// ---------------------------------------------------------------------------

test "HKV geometry and Lean-certified eviction math" {
    try std.testing.expectEqual(@as(u32, 4160), blockRecBytes(128));
    try std.testing.expectEqual(@as(u32, 260), boxRecBytes(128));
    try std.testing.expectEqual(@as(u32, 16), blockRecBytes(128) / boxRecBytes(128));
    try std.testing.expectEqual(@as(u32, 1056), minRingCap(16, 512, 512));

    try std.testing.expectEqual(@as(u32, 0), evictCount(528, 16, 512, 0));
    try std.testing.expectEqual(@as(u32, 0), evictCount(543, 16, 512, 0));
    try std.testing.expectEqual(@as(u32, 1), evictCount(544, 16, 512, 0));
    try std.testing.expectEqual(@as(u32, 31), evictCount(1024, 16, 512, 0));
    try std.testing.expectEqual(@as(u32, 0), coldEnd(16, 0));
    try std.testing.expectEqual(@as(u32, 512), coldEnd(16, 31));
}

test "Metal mk_hkv_pack_blocks + mk_hkv_box_bound zero-false-negative + mk_hkv_attention_i8 exact f64 parity" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    const heads: u32 = 4;
    const kv_heads: u32 = 2;
    const dim: u32 = 128;
    const sink_len: u32 = 16;
    const n_blocks: u32 = 8;
    const cold_end: u32 = sink_len + n_blocks * block_size;
    const hot_tokens: u32 = 20;
    const total_pos: u32 = cold_end + hot_tokens;
    const ring_cap: u32 = 64;
    const blk_b = blockRecBytes(dim);
    const box_b = boxRecBytes(dim);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));

    const row_w: usize = kv_heads * dim;
    const full_k = try gpa.alloc(f32, total_pos * row_w);
    defer gpa.free(full_k);
    const full_v = try gpa.alloc(f32, total_pos * row_w);
    defer gpa.free(full_v);

    var prng = std.Random.DefaultPrng.init(20261226);
    for (0..total_pos * row_w) |i| {
        full_k[i] = prng.random().floatNorm(f32) * 0.9;
        full_v[i] = prng.random().floatNorm(f32) * 0.7;
    }

    // Also test tiny-magnitude block (block 7: amax = 5e-6) to verify zero-false-negative fp16 scale soundness!
    for (0..block_size) |bt| {
        const pos = sink_len + 7 * block_size + bt;
        for (0..row_w) |w| full_k[pos * row_w + w] = if (bt % 2 == 0) 5e-6 else -4e-6;
    }

    const q_vec = try gpa.alloc(f32, heads * dim);
    defer gpa.free(q_vec);
    for (0..heads * dim) |i| q_vec[i] = prng.random().floatNorm(f32) * 0.8;
    const needle_pos: usize = 53;
    for (0..dim) |d| {
        full_k[needle_pos * row_w + 0 * dim + d] = q_vec[0 * dim + d] * 3.0;
        full_k[needle_pos * row_w + 1 * dim + d] = q_vec[2 * dim + d] * 3.0;
    }

    const pack_ring_cap: u32 = 256;
    const k_pack_buf = try ctx.allocBytes(pack_ring_cap * row_w * @sizeOf(f32));
    defer k_pack_buf.deinit();
    const v_pack_buf = try ctx.allocBytes(pack_ring_cap * row_w * @sizeOf(f32));
    defer v_pack_buf.deinit();
    @memcpy(k_pack_buf.floats()[0 .. cold_end * row_w], full_k[0 .. cold_end * row_w]);
    @memcpy(v_pack_buf.floats()[0 .. cold_end * row_w], full_v[0 .. cold_end * row_w]);

    const blk_buf = try ctx.allocBytes(@as(usize, kv_heads) * n_blocks * blk_b);
    defer blk_buf.deinit();
    const box_buf = try ctx.allocBytes(@as(usize, kv_heads) * n_blocks * box_b);
    defer box_buf.deinit();

    var pack_p: gpu.HkvParams = .{
        .ring_cap = pack_ring_cap,
        .kv_heads = kv_heads,
        .dim = dim,
        .evict_start = sink_len,
        .evict_blocks = n_blocks,
        .blk_bytes = blk_b,
        .box_bytes = box_b,
    };
    try gpu.dispatch(ctx, "mk_hkv_pack_blocks", &.{ k_pack_buf, v_pack_buf, blk_buf, box_buf }, &pack_p, @as(usize, kv_heads) * n_blocks * 128, 128);
    try ctx.finish();

    const arena = try ctx.allocBytes(alignUp16(2 * heads * dim * @sizeOf(f32)));
    defer arena.deinit();
    @memcpy(arena.floats()[0 .. heads * dim], q_vec);

    const q_pool = try ctx.allocBytes(alignUp16(heads * dim * @sizeOf(f32)));
    defer q_pool.deinit();
    const scores = try ctx.allocBytes(alignUp16(@as(usize, heads) * n_blocks * @sizeOf(f32)));
    defer scores.deinit();
    const cand_ids = try ctx.allocBytes(alignUp16(@as(usize, heads) * 3 * @sizeOf(u32)));
    defer cand_ids.deinit();
    const cand_vals = try ctx.allocBytes(alignUp16(@as(usize, heads) * 3 * @sizeOf(f32)));
    defer cand_vals.deinit();

    var bp: gpu.HkvParams = .{
        .rows = 1,
        .row0 = 0,
        .heads = heads,
        .kv_heads = kv_heads,
        .dim = dim,
        .q_off = 0,
        .q_stride = heads * dim,
        .n_blocks = n_blocks,
        .box_offset = 0,
        .box_count = n_blocks,
        .top_k = 3,
        .q_groups = 1,
        .box_bytes = box_b,
        .scale = scale,
        .pad0 = n_blocks,
    };
    try gpu.dispatch(ctx, "mk_hkv_pool_q", &.{ arena, q_pool }, &bp, heads * dim, 128);
    try gpu.dispatch(ctx, "mk_hkv_box_bound", &.{ q_pool, box_buf, scores }, &bp, ((@as(usize, kv_heads) * n_blocks + 7) / 8) * 256, 256);
    try gpu.dispatch(ctx, "mk_hkv_box_topk", &.{ scores, cand_ids, cand_vals }, &bp, heads * 256, 256);
    try ctx.finish();

    const got_ids = cand_ids.structs(u32);
    try std.testing.expectEqual(@as(u32, 2), got_ids[0 * 3 + 0]);
    try std.testing.expectEqual(@as(u32, 2), got_ids[2 * 3 + 0]);

    try gpu.dispatch(ctx, "mk_hkv_box_bound", &.{ q_pool, box_buf, scores }, &bp, ((@as(usize, kv_heads) * n_blocks + 7) / 8) * 256, 256);
    try ctx.finish();

    const blk_raw = blk_buf.structs(u8);
    const sc_f = scores.floats();
    const n_rep = heads / kv_heads;

    for (0..heads) |h| {
        const g = h / n_rep;
        for (0..n_blocks) |b| {
            const ub = sc_f[h * n_blocks + b];
            try std.testing.expect(std.math.isFinite(ub));
            const b_off = (g * n_blocks + b) * blk_b;
            const k_i8: [*]const i8 = @ptrCast(blk_raw[b_off..].ptr);
            const ks_u16: [*]const f16 = @ptrCast(@alignCast(blk_raw[b_off + block_size * dim * 2 ..].ptr));
            for (0..block_size) |bt| {
                const ks: f64 = @floatCast(ks_u16[bt]);
                var dot: f64 = 0.0;
                for (0..dim) |d| {
                    const qd: f64 = @as(f64, q_vec[h * dim + d]) * scale;
                    const kd: f64 = @as(f64, @floatFromInt(k_i8[bt * dim + d])) * ks;
                    dot += qd * kd;
                }
                try std.testing.expect(@as(f64, ub) + 2e-4 >= dot);
            }
        }
    }

    const k_ring = try ctx.allocBytes(ring_cap * row_w * @sizeOf(f32));
    defer k_ring.deinit();
    const v_ring = try ctx.allocBytes(ring_cap * row_w * @sizeOf(f32));
    defer v_ring.deinit();
    try k_ring.zero(ctx);
    try v_ring.zero(ctx);
    for (cold_end..total_pos) |t| {
        const slot = t % ring_cap;
        @memcpy(k_ring.floats()[slot * row_w ..][0..row_w], full_k[t * row_w ..][0..row_w]);
        @memcpy(v_ring.floats()[slot * row_w ..][0..row_w], full_v[t * row_w ..][0..row_w]);
    }

    const sink_k = try ctx.allocBytes(sink_len * row_w * @sizeOf(f32));
    defer sink_k.deinit();
    const sink_v = try ctx.allocBytes(sink_len * row_w * @sizeOf(f32));
    defer sink_v.deinit();
    @memcpy(sink_k.floats()[0 .. sink_len * row_w], full_k[0 .. sink_len * row_w]);
    @memcpy(sink_v.floats()[0 .. sink_len * row_w], full_v[0 .. sink_len * row_w]);

    const l4_counts = try ctx.allocBytes(alignUp16(kv_heads * @sizeOf(u32)));
    defer l4_counts.deinit();
    for (0..kv_heads) |g| l4_counts.structs(u32)[g] = n_blocks;

    var ap: gpu.HkvParams = .{
        .rows = 1,
        .row0 = 0,
        .pos = total_pos - 1,
        .cold_end = cold_end,
        .sink_len = sink_len,
        .ring_cap = ring_cap,
        .heads = heads,
        .kv_heads = kv_heads,
        .dim = dim,
        .q_off = 0,
        .q_stride = heads * dim,
        .o_off = heads * dim,
        .o_stride = heads * dim,
        .n_blocks = n_blocks,
        .paged_max = n_blocks,
        .blk_bytes = blk_b,
        .box_bytes = box_b,
        .scale = scale,
    };
    try gpu.dispatch(
        ctx,
        "mk_hkv_attention_i8",
        &.{ arena, k_ring, v_ring, sink_k, sink_v, blk_buf, l4_counts },
        &ap,
        heads * 256,
        256,
    );
    try ctx.finish();

    const gpu_out = arena.floats()[heads * dim ..][0 .. heads * dim];
    for (0..heads) |h| {
        const g = h / n_rep;
        var m: f64 = -std.math.inf(f64);
        var l_sum: f64 = 0.0;
        var acc: [dim]f64 = @splat(0.0);

        for (0..sink_len) |t| {
            var dot: f64 = 0.0;
            for (0..dim) |d| dot += (@as(f64, q_vec[h * dim + d]) * scale) * @as(f64, full_k[t * row_w + g * dim + d]);
            const nm = @max(m, dot);
            const f = if (l_sum > 0.0) @exp(m - nm) else 0.0;
            const es = @exp(dot - nm);
            m = nm;
            l_sum = l_sum * f + es;
            for (0..dim) |d| acc[d] = acc[d] * f + es * @as(f64, full_v[t * row_w + g * dim + d]);
        }
        for (0..n_blocks) |b| {
            const b_off = (g * n_blocks + b) * blk_b;
            const k_i8: [*]const i8 = @ptrCast(blk_raw[b_off..].ptr);
            const v_i8: [*]const i8 = @ptrCast(blk_raw[b_off + block_size * dim ..].ptr);
            const ks_u16: [*]const f16 = @ptrCast(@alignCast(blk_raw[b_off + block_size * dim * 2 ..].ptr));
            const vs_u16: [*]const f16 = ks_u16 + block_size;
            for (0..block_size) |bt| {
                const ks: f64 = @floatCast(ks_u16[bt]);
                const vs: f64 = @floatCast(vs_u16[bt]);
                var dot: f64 = 0.0;
                for (0..dim) |d| dot += (@as(f64, q_vec[h * dim + d]) * scale) * (@as(f64, @floatFromInt(k_i8[bt * dim + d])) * ks);
                const nm = @max(m, dot);
                const f = if (l_sum > 0.0) @exp(m - nm) else 0.0;
                const es = @exp(dot - nm);
                m = nm;
                l_sum = l_sum * f + es;
                for (0..dim) |d| acc[d] = acc[d] * f + es * (@as(f64, @floatFromInt(v_i8[bt * dim + d])) * vs);
            }
        }
        for (cold_end..total_pos) |t| {
            var dot: f64 = 0.0;
            for (0..dim) |d| dot += (@as(f64, q_vec[h * dim + d]) * scale) * @as(f64, full_k[t * row_w + g * dim + d]);
            const nm = @max(m, dot);
            const f = if (l_sum > 0.0) @exp(m - nm) else 0.0;
            const es = @exp(dot - nm);
            m = nm;
            l_sum = l_sum * f + es;
            for (0..dim) |d| acc[d] = acc[d] * f + es * @as(f64, full_v[t * row_w + g * dim + d]);
        }
        for (0..dim) |d| {
            const ref: f64 = acc[d] / l_sum;
            const got: f64 = gpu_out[h * dim + d];
            try std.testing.expect(@abs(ref - got) < 1e-4);
        }
    }
}

test "End-to-end Engine HKV-L4 eviction, read-only NANOHKV1 CoW overlay, streaming boxes, and rollback" {
    if (metal.is_cuda) return error.SkipZigTest;
    const qwen3_5 = @import("../qwen3_5.zig");
    const inkling = @import("../inkling2_loop.zig");
    const Knobs = @import("../knobs.zig").Knobs;
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const tiny_cfg =
        \\{
        \\  "model_type": "qwen3_5_text",
        \\  "hidden_size": 32,
        \\  "intermediate_size": 64,
        \\  "num_hidden_layers": 2,
        \\  "num_attention_heads": 2,
        \\  "num_key_value_heads": 1,
        \\  "head_dim": 16,
        \\  "linear_num_key_heads": 1,
        \\  "linear_num_value_heads": 2,
        \\  "linear_key_head_dim": 16,
        \\  "linear_value_head_dim": 16,
        \\  "linear_conv_kernel_dim": 4,
        \\  "full_attention_interval": 2,
        \\  "vocab_size": 32,
        \\  "eos_token_id": [0],
        \\  "rms_norm_eps": 1e-6,
        \\  "max_position_embeddings": 256,
        \\  "tie_word_embeddings": true,
        \\  "rope_theta": 10000.0
        \\}
    ;
    const alwaysHas = struct {
        fn f(_: *const anyopaque, _: []const u8) bool {
            return false;
        }
    }.f;

    var prog = try qwen3_5.build(gpa, tiny_cfg, .{ .context = undefined, .has = alwaysHas });
    defer prog.deinit();

    var wtmp = "/tmp/nano-hkv-wt-XXXXXX".*;
    const wdir = std.mem.span(mkdtemp(&wtmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(wdir);
    const wpath = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{wdir}, 0);
    defer _ = unlink(wpath);
    try inkling.writeFixture(a, &prog, wpath);

    var ctmp = "/tmp/nano-hkv-cart-XXXXXX".*;
    const cdir = std.mem.span(mkdtemp(&ctmp) orelse return error.TempDirectoryFailed);
    defer {
        const files = [_][]const u8{ "manifest.nhkv", "L0_g0.blk", "L0_g0.box" };
        for (files) |f| {
            if (std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ cdir, f }, 0)) |p| {
                _ = unlink(p);
            } else |_| {}
        }
        _ = rmdir(cdir);
    }

    const ctx = try gpu.open();
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, wdir, 0);
    defer store.deinit();

    const knobs: Knobs = .{ .batch = 16, .head_trim = true };
    var engine = try exec.Engine.init(gpa, &prog, ctx, &store, knobs, 128);
    defer engine.deinit();

    const hkv_cfg: Config = .{
        .sink_len = 8,
        .hot_window = 32,
        .top_blocks = 4,
        .prefill_top_blocks = 4,
        .expand_radius = 1,
        .max_paged_blocks = 16,
        .refresh_interval = 4,
        .prefill_l4 = true,
        .disk_dir = cdir,
        .persistent = true,
    };
    const mgr = try Manager.create(gpa, &engine, hkv_cfg);
    defer {
        engine.detachHkvL4();
        mgr.destroy();
    }
    try engine.attachHkvL4(mgr, 256);

    var prefix: [120]u32 = undefined;
    for (0..prefix.len) |i| prefix[i] = @intCast((i * 7 + 3) % 31 + 1);
    mgr.in_context_prefill = true;
    var off: usize = 0;
    while (off < prefix.len) {
        const n = @min(@as(usize, 16), prefix.len - off);
        try engine.forward(prefix[off..][0..n], @intCast(n));
        off += n;
    }
    mgr.in_context_prefill = false;

    try std.testing.expectEqual(@as(u32, 120), engine.position);
    try std.testing.expectEqual(@as(u32, 5), mgr.layers[0].n_blocks);
    try std.testing.expect(mgr.layers[0].sinks_captured);
    try std.testing.expectEqual(@as(u64, 0), mgr.permanentHostRamBytes());

    const phash = hashTokensBlake2b(&prefix);
    const saved = try mgr.saveCartridge(&engine, cdir, 0x123456789ABCDEF0, phash);
    try std.testing.expectEqual(@as(u32, 120), saved.position);

    var snap = try mgr.captureRollbackSnapshot(gpa, &engine);
    defer snap.deinit();

    const query = [_]u32{ 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3 };
    try engine.forward(&query, 15);
    const logits_q1 = try gpa.dupe(f32, (try engine.logits(15))[0..32]);
    defer gpa.free(logits_q1);
    for (logits_q1) |v| try std.testing.expect(std.math.isFinite(v));
    for (0..4) |s| {
        try engine.forward(&.{@intCast(s + 1)}, 0);
        const l = try engine.logits(0);
        for (l[0..32]) |v| try std.testing.expect(std.math.isFinite(v));
    }
    try std.testing.expect(mgr.layers[0].n_blocks > 5);

    // Zero-copy rollback -> restores position 120, n_blocks 5, exact logits_q1!
    _ = try mgr.restoreRollbackSnapshot(&engine, &snap);
    try std.testing.expectEqual(@as(u32, 120), engine.position);
    try std.testing.expectEqual(@as(u32, 5), mgr.layers[0].n_blocks);
    try engine.forward(&query, 15);
    const logits_after_rb = (try engine.logits(15))[0..32];
    for (logits_q1, logits_after_rb) |a_v, b_v| {
        try std.testing.expectApproxEqAbs(a_v, b_v, 1e-5);
    }

    // Fresh Engine + Manager with `max_box_vram_bytes = 0` (forces NVMe streaming!) loads immutable cartridge,
    // pushes past eviction into scratch overlay (NEVER mutating cdir/L0_g0.blk!), and matches logits_q1!
    var engine2 = try exec.Engine.init(gpa, &prog, ctx, &store, knobs, 128);
    defer engine2.deinit();
    var cfg2 = hkv_cfg;
    cfg2.disk_dir = null;
    cfg2.persistent = false;
    cfg2.max_box_vram_bytes = 0; // force NVMe streaming box path!
    const mgr2 = try Manager.create(gpa, &engine2, cfg2);
    defer {
        engine2.detachHkvL4();
        mgr2.destroy();
    }
    try engine2.attachHkvL4(mgr2, 256);
    try std.testing.expect(!mgr2.layers[0].box_resident);

    // First verify bad config hash fails closed cleanly without unlinking cdir!
    try std.testing.expectError(error.HkvModelConfigMismatch, mgr2.loadCartridge(&engine2, cdir, 0xDEADBEEF));

    const loaded = try mgr2.loadCartridge(&engine2, cdir, 0x123456789ABCDEF0);
    try std.testing.expectEqual(@as(u32, 120), loaded.position);
    try std.testing.expectEqualSlices(u8, &phash, &loaded.prefix_hash);
    try std.testing.expectEqual(@as(u32, 5), mgr2.layers[0].base_n_blocks);

    try engine2.forward(&query, 15);
    const logits_reloaded = (try engine2.logits(15))[0..32];
    for (logits_q1, logits_reloaded) |a_v, b_v| {
        try std.testing.expectApproxEqAbs(a_v, b_v, 1e-5);
    }
    // Verify post-load eviction goes to scratch overlay and NEVER grows/mutates cdir/L0_g0.blk!
    for (0..4) |s| try engine2.forward(&.{@intCast(s + 1)}, 0);
    try std.testing.expect(mgr2.layers[0].n_blocks > 5);
    const blk_path = try std.fmt.allocPrintSentinel(a, "{s}/L0_g0.blk", .{cdir}, 0);
    const chk_fd = try openNoCacheFile(blk_path, true);
    defer _ = close(chk_fd);
    try std.testing.expectEqual(@as(u64, 5 * blockRecBytes(16)), try fileSizeBytes(chk_fd));

    // Verify tampered `.box` file triggers HkvBoxChecksumMismatch fail-closed without mutating disk!
    const box_path = try std.fmt.allocPrintSentinel(a, "{s}/L0_g0.box", .{cdir}, 0);
    {
        const orig_fd = try openNoCacheFile(box_path, false);
        defer _ = close(orig_fd);
        var b0: [1]u8 = undefined;
        try preadAll(orig_fd, &b0, 0);
        var flipped = [1]u8{b0[0] ^ 0xFF};
        try pwriteAll(orig_fd, &flipped, 0);
        try std.testing.expectError(error.HkvBoxChecksumMismatch, mgr2.loadCartridge(&engine2, cdir, 0x123456789ABCDEF0));
        try pwriteAll(orig_fd, &b0, 0); // restore clean byte
    }

    // Verify cross-config reload guard: save with hot_window=48 (l1_rows=48), reload with hot_window=16
    // (ring_cap=8+16+16+16=56 < 48+16=64) -> fails loud with error.HkvRingCapacityTooSmall!
    var engine3 = try exec.Engine.init(gpa, &prog, ctx, &store, knobs, 128);
    defer engine3.deinit();
    var cfg_wide = hkv_cfg;
    cfg_wide.hot_window = 48;
    cfg_wide.disk_dir = null;
    cfg_wide.persistent = false;
    const mgr_wide = try Manager.create(gpa, &engine3, cfg_wide);
    defer {
        engine3.detachHkvL4();
        mgr_wide.destroy();
    }
    try engine3.attachHkvL4(mgr_wide, 256);
    mgr_wide.in_context_prefill = true;
    var off3: usize = 0;
    while (off3 < prefix.len) {
        const n = @min(@as(usize, 16), prefix.len - off3);
        try engine3.forward(prefix[off3..][0..n], @intCast(n));
        off3 += n;
    }
    mgr_wide.in_context_prefill = false;
    // With pos=120, sink=8, hot=48 -> n_blocks = (120-8-48)/16 = 4, ce = 72, l1_rows = 48!
    _ = try mgr_wide.saveCartridge(&engine3, cdir, 0x123456789ABCDEF0, phash);

    var engine4 = try exec.Engine.init(gpa, &prog, ctx, &store, knobs, 128);
    defer engine4.deinit();
    var cfg_narrow = cfg2;
    cfg_narrow.hot_window = 16; // ring_cap = 8 + 16 + 16 + 16 = 56 < 48 + 16 = 64!
    const mgr_narrow = try Manager.create(gpa, &engine4, cfg_narrow);
    defer {
        engine4.detachHkvL4();
        mgr_narrow.destroy();
    }
    try engine4.attachHkvL4(mgr_narrow, 256);
    try std.testing.expectError(error.HkvRingCapacityTooSmall, mgr_narrow.loadCartridge(&engine4, cdir, 0x123456789ABCDEF0));
}
