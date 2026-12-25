//! CLS O(1) Constant-Memory KV-Cache module root.
//! Re-exports all CLS subsystems and pulls all unit & headless Metal tests
//! into `zig build test-mega`.
pub const plan = @import("plan.zig");
pub const config = @import("config.zig");
pub const router = @import("router.zig");
pub const spill = @import("spill.zig");
pub const hippocampus = @import("hippocampus.zig");
pub const cartridge = @import("cartridge.zig");
pub const diff = @import("diff.zig");
pub const neocortex = @import("neocortex.zig");
pub const session = @import("session.zig");
pub const serving_router = @import("serving_router.zig");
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
    _ = neocortex;
    _ = session;
    _ = serving_router;
    _ = engine;
}
