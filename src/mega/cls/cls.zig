//! CLS O(1) Constant-Memory KV-Cache module root.
//! Re-exports all CLS subsystems (Stages 1/3/4, pluggable model adapters,
//! zero-clone session rollback, serving router, and CLI driver) and pulls
//! all unit & headless Metal tests into `zig build test-mega`.
pub const plan = @import("plan.zig");
pub const config = @import("config.zig");
pub const router = @import("router.zig");
pub const spill = @import("spill.zig");
pub const hippocampus = @import("hippocampus.zig");
pub const cartridge = @import("cartridge.zig");
pub const diff = @import("diff.zig");
pub const session = @import("session.zig");
pub const serving_router = @import("serving_router.zig");
pub const hkv_l4 = @import("hkv_l4.zig");
pub const adapter = @import("adapter.zig");
pub const adapters = struct {
    pub const mega = @import("adapters/mega.zig");
    pub const subprocess = @import("adapters/subprocess.zig");
    pub const registry = @import("adapters/registry.zig");
};
pub const engine = @import("engine.zig");

pub const runCli = engine.runCli;

test {
    _ = plan;
    _ = config;
    _ = router;
    _ = spill;
    _ = hippocampus;
    _ = cartridge;
    _ = diff;
    _ = session;
    _ = serving_router;
    _ = hkv_l4;
    _ = adapter;
    _ = adapters.mega;
    _ = adapters.subprocess;
    _ = adapters.registry;
    _ = engine;
}
