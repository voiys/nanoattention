const std = @import("std");

fn addMetalSdk(b: *std.Build, module: *std.Build.Module, sdk: ?[]const u8) void {
    const flags: []const []const u8 = if (sdk) |dir|
        b.allocator.dupe([]const u8, &.{ "-std=c11", "-fno-objc-arc", "-isysroot", dir }) catch @panic("OOM")
    else
        &.{ "-std=c11", "-fno-objc-arc" };
    module.addCSourceFile(.{ .file = b.path("src/metal.m"), .flags = flags });
    module.addCSourceFile(.{ .file = b.path("src/image.m"), .flags = flags });
    if (sdk) |dir| {
        module.addSystemFrameworkPath(.{ .cwd_relative = b.pathJoin(&.{ dir, "System/Library/Frameworks" }) });
        module.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ dir, "usr/lib" }) });
        module.addSystemIncludePath(.{ .cwd_relative = b.pathJoin(&.{ dir, "usr/include" }) });
    }
    module.linkFramework("Foundation", .{});
    module.linkFramework("Metal", .{});
    module.linkFramework("CoreGraphics", .{});
    module.linkFramework("ImageIO", .{});
}

fn compileFireSystem(
    b: *std.Build,
    firec: []const u8,
    symbol: []const u8,
    src_rel: []const u8,
    out_name: []const u8,
) std.Build.LazyPath {
    const cmd = b.addSystemCommand(&.{"python3"});
    cmd.addFileArg(b.path("tools/compile_fire.py"));
    cmd.addArgs(&.{ "system", "--firec" });
    cmd.addFileArg(b.graph.cwdRelativePath(firec));
    cmd.addArgs(&.{ "--symbol", symbol, "--src" });
    cmd.addFileArg(b.path(src_rel));
    cmd.addArg("--out");
    return cmd.addOutputFileArg(out_name);
}

fn compileFireCheckedLib(
    b: *std.Build,
    fire_cli: []const u8,
    firec: []const u8,
    symbol: []const u8,
    src_rel: []const u8,
    base_name: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    const cmd = b.addSystemCommand(&.{"python3"});
    cmd.addFileArg(b.path("tools/compile_fire.py"));
    cmd.addArgs(&.{ "checked-lib", "--fire" });
    cmd.addFileArg(b.graph.cwdRelativePath(fire_cli));
    cmd.addArg("--firec");
    cmd.addFileArg(b.graph.cwdRelativePath(firec));
    cmd.addArgs(&.{ "--symbol", symbol, "--src" });
    cmd.addFileArg(b.path(src_rel));
    cmd.addArg("--out-obj");
    const out_obj = cmd.addOutputFileArg(b.fmt("{s}.o", .{base_name}));
    cmd.addArg("--out-zig");
    const out_zig = cmd.addOutputFileArg(b.fmt("{s}.zig", .{base_name}));
    const mod = b.createModule(.{
        .root_source_file = out_zig,
        .target = target,
        .optimize = optimize,
    });
    mod.addObjectFile(out_obj);
    return mod;
}

const FireFlintDeps = struct {
    resident_plan_mod: ?*std.Build.Module = null,
    propose_mod: ?*std.Build.Module = null,
    accept_mod: ?*std.Build.Module = null,
    forward_obj: ?std.Build.LazyPath = null,
    baseline_objs: [3]std.Build.LazyPath = undefined,
    has_fire: bool = false,
    fire_baseline: bool = false,

    fn attach(self: @This(), mod: *std.Build.Module) void {
        if (self.has_fire) {
            mod.addImport("fire_resident_plan", self.resident_plan_mod.?);
            if (self.fire_baseline) {
                for (self.baseline_objs) |obj| mod.addObjectFile(obj);
            } else {
                mod.addImport("fire_propose", self.propose_mod.?);
                mod.addImport("fire_accept", self.accept_mod.?);
                mod.addObjectFile(self.forward_obj.?);
            }
        }
    }
};

fn addSmokeExe(
    b: *std.Build,
    name: []const u8,
    src_path: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sdk: ?[]const u8,
    lib: *std.Build.Step.Compile,
) *std.Build.Step.Compile {
    const smoke_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const flags: []const []const u8 = if (sdk) |dir|
        b.allocator.dupe([]const u8, &.{ "-std=c99", "-Wall", "-Wextra", "-isysroot", dir }) catch @panic("OOM")
    else
        &.{ "-std=c99", "-Wall", "-Wextra" };
    smoke_mod.addCSourceFile(.{ .file = b.path(src_path), .flags = flags });
    smoke_mod.addIncludePath(b.path("include"));
    smoke_mod.linkLibrary(lib);
    if (sdk) |dir| {
        smoke_mod.addSystemFrameworkPath(.{ .cwd_relative = b.pathJoin(&.{ dir, "System/Library/Frameworks" }) });
        smoke_mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ dir, "usr/lib" }) });
        smoke_mod.addSystemIncludePath(.{ .cwd_relative = b.pathJoin(&.{ dir, "usr/include" }) });
    }
    smoke_mod.linkFramework("Foundation", .{});
    smoke_mod.linkFramework("Metal", .{});
    smoke_mod.linkFramework("CoreGraphics", .{});
    smoke_mod.linkFramework("ImageIO", .{});
    smoke_mod.linkFramework("Accelerate", .{});
    return b.addExecutable(.{ .name = name, .root_module = smoke_mod });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const cuda_opt = b.option(bool, "cuda", "Enable NVIDIA CUDA backend (Linux only; automatically disabled on non-CUDA targets)");
    const cuda_arch = b.option([]const u8, "cuda-arch", "NVIDIA CUDA architecture (default sm_120a)") orelse "sm_120a";
    const cuda_path = b.option([]const u8, "cuda-path", "CUDA toolkit root path") orelse "/usr/local/cuda";
    const firec_opt = b.option([]const u8, "firec", "Path to firec compiler binary");
    const fire_cli_opt = b.option([]const u8, "fire", "Path to fire CLI script (for zig-lib)");
    const fire_baseline = b.option(bool, "fire-baseline", "Compile baseline .fire kernels (pre-PRs)") orelse false;
    const has_fire = firec_opt != null;
    if (has_fire and (target.result.os.tag != .macos or target.result.cpu.arch != .aarch64))
        @panic("Firelang backend (-Dfirec) currently requires Apple Silicon macOS");
    const fire_cli_val = if (has_fire) (fire_cli_opt orelse @panic("Pass -Dfire=/path/to/fire alongside -Dfirec=...")) else "";

    const nvcc_detected: ?[]const u8 = if (target.result.os.tag == .linux)
        b.findProgram(.{ .names = &.{ b.pathJoin(&.{ cuda_path, "bin", "nvcc" }), "nvcc" } })
    else
        null;

    const enable_cuda: bool = if (target.result.os.tag != .linux) blk: {
        if (cuda_opt == true) @panic("nanoattention CUDA backend is only supported on Linux (disabled on macOS/iOS)");
        break :blk false;
    } else blk: {
        const want = cuda_opt orelse (nvcc_detected != null);
        if (!want) @panic("nanoattention Linux build has CUDA disabled (no nvcc found or -Dcuda=false); non-CUDA Linux targets are not supported");
        break :blk true;
    };

    const build_opts = b.addOptions();
    build_opts.addOption(bool, "cuda", enable_cuda);
    build_opts.addOption(bool, "has_fire", has_fire);
    build_opts.addOption(bool, "fire_baseline", fire_baseline);
    const build_opts_mod = build_opts.createModule();

    const fire_sampling_mod = b.createModule(.{
        .root_source_file = b.path("src/fire_sampling.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "build_options", .module = build_opts_mod }},
    });
    if (has_fire) {
        const firec = firec_opt.?;
        if (fire_baseline) {
            fire_sampling_mod.addObjectFile(compileFireSystem(b, firec, "fire_greedy_f32", "fire/baseline/greedy_baseline.fire", "fire_greedy.o"));
        } else {
            fire_sampling_mod.addImport("fire_greedy", compileFireCheckedLib(b, fire_cli_val, firec, "fire_greedy_f32", "fire/greedy.fire", "fire_greedy", target, optimize));
            fire_sampling_mod.addImport("fire_next_ge", compileFireCheckedLib(b, fire_cli_val, firec, "fire_next_ge_f32", "fire/next_ge.fire", "fire_next_ge", target, optimize));
            fire_sampling_mod.addImport("fire_filter_ge", compileFireCheckedLib(b, fire_cli_val, firec, "fire_filter_ge_f32", "fire/filter_ge.fire", "fire_filter_ge", target, optimize));
        }
    }

    if (enable_cuda) {
        const nvcc_bin = nvcc_detected orelse @panic("CUDA enabled (-Dcuda=true) but nvcc not found; install CUDA toolkit or pass -Dcuda-path=...");
        const cu_srcs = [_]struct { src: []const u8, obj: []const u8 }{
            .{ .src = "src/cuda.cu", .obj = "cuda.o" },
            .{ .src = "src/mega/cuda_kernels.cu", .obj = "cuda_kernels.o" },
            .{ .src = "src/mega/cuda_dflash2.cu", .obj = "cuda_dflash2.o" },
        };
        var cu_objs: [cu_srcs.len]std.Build.LazyPath = undefined;
        for (cu_srcs, 0..) |item, i| {
            const nvcc = b.addSystemCommand(&.{
                nvcc_bin,
                "-O3",
                "-std=c++17",
                b.fmt("-arch={s}", .{cuda_arch}),
                "-Xcompiler",
                "-fPIC",
                "-Isrc",
                "-Isrc/mega",
                "-c",
            });
            nvcc.addFileArg(b.path(item.src));
            nvcc.addFileInput(b.path("src/cuda_abi.cuh"));
            nvcc.addArg("-o");
            cu_objs[i] = nvcc.addOutputFileArg(item.obj);
        }
        const addCuda = struct {
            fn apply(builder: *std.Build, mod: *std.Build.Module, objs: []const std.Build.LazyPath, cpath: []const u8, arch_tag: std.Target.Cpu.Arch) void {
                mod.addCSourceFile(.{ .file = builder.path("src/image_stub.c"), .flags = &.{"-std=c11"} });
                for (objs) |o| mod.addObjectFile(o);
                mod.addLibraryPath(.{ .cwd_relative = builder.pathJoin(&.{ cpath, "lib64" }) });
                const target_sub = if (arch_tag == .aarch64) "targets/sbsa-linux/lib" else "targets/x86_64-linux/lib";
                mod.addLibraryPath(.{ .cwd_relative = builder.pathJoin(&.{ cpath, target_sub }) });
                mod.linkSystemLibrary("cudart", .{});
                mod.linkSystemLibrary("cublas", .{});
                mod.linkSystemLibrary("cublasLt", .{});
                mod.linkSystemLibrary("stdc++", .{});
                mod.linkSystemLibrary("m", .{});
                mod.linkSystemLibrary("pthread", .{});
                mod.linkSystemLibrary("dl", .{});
            }
        }.apply;
        const shared = b.createModule(.{
            .root_source_file = b.path("src/weights.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "build_options", .module = build_opts_mod },
                .{ .name = "fire_sampling", .module = fire_sampling_mod },
            },
        });
        const nano_lib_module = b.createModule(.{
            .root_source_file = b.path("src/mega/c_api.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "weights", .module = shared },
                .{ .name = "fire_sampling", .module = fire_sampling_mod },
            },
        });
        addCuda(b, nano_lib_module, &cu_objs, cuda_path, target.result.cpu.arch);
        const nano_lib = b.addLibrary(.{ .linkage = .static, .name = "nano", .root_module = nano_lib_module });
        b.installArtifact(nano_lib);
        b.getInstallStep().dependOn(&b.addInstallFile(b.path("include/nano.h"), "include/nano.h").step);

        const nano_module = b.createModule(.{
            .root_source_file = b.path("src/mega/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "weights", .module = shared },
                .{ .name = "fire_sampling", .module = fire_sampling_mod },
            },
        });
        addCuda(b, nano_module, &cu_objs, cuda_path, target.result.cpu.arch);
        const nano = b.addExecutable(.{ .name = "nano", .root_module = nano_module });
        const install_nano = b.addInstallArtifact(nano, .{});
        b.getInstallStep().dependOn(&install_nano.step);
        b.step("nano", "Build only zig-out/bin/nano").dependOn(&install_nano.step);
        return;
    }

    if ((target.result.os.tag != .macos and target.result.os.tag != .ios) or target.result.cpu.arch != .aarch64)
        @panic("nanoattention Metal currently requires Apple Silicon macOS or iOS");
    const sdk: ?[]const u8 = if (b.option([]const u8, "sdk", "Apple SDK path for non-native target builds")) |s|
        s
    else if (!target.query.isNative())
        std.zig.system.darwin.getSdk(b.allocator, b.graph.io, &target.result)
    else
        null;
    const proofs = b.addSystemCommand(&.{"python3"});
    proofs.addFileArg(b.path("tools/check_resident_proofs.py"));
    b.step("proofs", "Build Lean proofs and check exact Zig/Metal plan bindings").dependOn(&proofs.step);

    var fire_flint_deps: FireFlintDeps = .{ .has_fire = has_fire, .fire_baseline = fire_baseline };
    if (firec_opt) |firec| {
        const rp = b.addSystemCommand(&.{"python3"});
        rp.addFileArg(b.path("tools/compile_fire.py"));
        rp.addArgs(&.{ "zig-lib", "--fire" });
        rp.addFileArg(b.graph.cwdRelativePath(fire_cli_val));
        rp.addArg("--src");
        rp.addFileArg(b.path("fire/resident_plan.fire"));
        rp.addArg("--out-obj");
        const rp_obj = rp.addOutputFileArg("fire_resident_plan.o");
        rp.addArg("--out-zig");
        const rp_zig = rp.addOutputFileArg("fire_resident_plan.zig");

        const rp_mod = b.createModule(.{
            .root_source_file = rp_zig,
            .target = target,
            .optimize = optimize,
        });
        rp_mod.addObjectFile(rp_obj);
        fire_flint_deps.resident_plan_mod = rp_mod;

        if (fire_baseline) {
            fire_flint_deps.baseline_objs = .{
                compileFireSystem(b, firec, "fire_propose", "fire/baseline/speculative_propose_baseline.fire", "fire_propose.o"),
                compileFireSystem(b, firec, "fire_accept", "fire/baseline/speculative_accept_baseline.fire", "fire_accept.o"),
                compileFireSystem(b, firec, "fire_forward_token", "fire/baseline/forward_baseline.fire", "fire_forward.o"),
            };
        } else {
            fire_flint_deps.propose_mod = compileFireCheckedLib(b, fire_cli_val, firec, "fire_propose", "fire/speculative_propose.fire", "fire_propose", target, optimize);
            fire_flint_deps.accept_mod = compileFireCheckedLib(b, fire_cli_val, firec, "fire_accept", "fire/speculative_accept.fire", "fire_accept", target, optimize);
            fire_flint_deps.forward_obj = compileFireSystem(b, firec, "fire_forward_token", "fire/forward.fire", "fire_forward.o");
        }
    }

    // nano: the model-agnostic megakernel. Shares the weights/metal/safetensors
    // files through one module so their types are identical to Flint's.
    const shared = b.createModule(.{
        .root_source_file = b.path("src/weights.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = build_opts_mod },
            .{ .name = "fire_sampling", .module = fire_sampling_mod },
        },
    });
    fire_flint_deps.attach(shared);
    // The Metal bridge (src/metal.m) is compiled into this one module, which
    // every engine below imports: a program that links two of them (an app
    // with both the `parakeet` and the `nano` module) gets it once.
    addMetalSdk(b, shared, sdk);
    const nano_lib_module = b.createModule(.{
        .root_source_file = b.path("src/mega/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "fire_sampling", .module = fire_sampling_mod },
        },
    });
    const nano_lib = b.addLibrary(.{ .linkage = .static, .name = "nano", .root_module = nano_lib_module });
    nano_lib.step.dependOn(&proofs.step);
    b.installArtifact(nano_lib);
    b.getInstallStep().dependOn(&b.addInstallFile(b.path("include/nano.h"), "include/nano.h").step);

    const wav_mod = b.createModule(.{
        .root_source_file = b.path("src/parakeet/wav.zig"),
        .target = target,
        .optimize = optimize,
    });

    const cohere_lib_module = b.createModule(.{
        .root_source_file = b.path("src/cohere/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "wav", .module = wav_mod },
            .{ .name = "fire_sampling", .module = fire_sampling_mod },
        },
    });
    cohere_lib_module.linkFramework("Accelerate", .{}); // word-timestamp heads (src/cohere/heads.zig)
    const cohere_lib = b.addLibrary(.{ .linkage = .static, .name = "cohere", .root_module = cohere_lib_module });
    b.installArtifact(cohere_lib);
    b.getInstallStep().dependOn(&b.addInstallFile(b.path("include/cohere_asr.h"), "include/cohere_asr.h").step);
    const cohere_pkg = b.addModule("cohere", .{
        .root_source_file = b.path("src/cohere/asr.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "wav", .module = wav_mod },
            .{ .name = "fire_sampling", .module = fire_sampling_mod },
        },
    });
    cohere_pkg.linkFramework("Accelerate", .{});

    const nano_module = b.createModule(.{
        .root_source_file = b.path("src/mega/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "fire_sampling", .module = fire_sampling_mod },
        },
    });

    if (target.result.os.tag == .ios) {
        if (target.result.abi == .simulator) {
            const nano_sim = b.addExecutable(.{ .name = "nano", .root_module = nano_module });
            nano_sim.step.dependOn(&proofs.step);
            b.installArtifact(nano_sim);
            const smoke_sim = addSmokeExe(b, "nano-ios-smoke", "tools/ios_c_api_smoke.c", target, optimize, sdk, nano_lib);
            smoke_sim.step.dependOn(&proofs.step);
            b.installArtifact(smoke_sim);
            const cohere_smoke_sim = addSmokeExe(b, "cohere-ios-smoke", "tools/cohere_ios_smoke.c", target, optimize, sdk, cohere_lib);
            b.installArtifact(cohere_smoke_sim);
        }
        return;
    }

    // The imported speech commands use the same bridge, through `weights`.
    const parakeet_cli = b.createModule(.{
        .root_source_file = b.path("src/parakeet/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "wav", .module = wav_mod },
            .{ .name = "fire_sampling", .module = fire_sampling_mod },
        },
    });
    nano_module.addImport("parakeet_cli", parakeet_cli);
    nano_module.linkFramework("Accelerate", .{});
    const cohere_cli = b.createModule(.{
        .root_source_file = b.path("src/cohere/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "wav", .module = wav_mod },
            .{ .name = "fire_sampling", .module = fire_sampling_mod },
        },
    });
    cohere_cli.linkFramework("Accelerate", .{});
    nano_module.addImport("cohere_cli", cohere_cli);

    const flint_imports = [_]std.Build.Module.Import{
        .{ .name = "build_options", .module = build_opts_mod },
        .{ .name = "fire_sampling", .module = fire_sampling_mod },
    };

    const module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &flint_imports,
    });
    addMetalSdk(b, module, sdk);
    fire_flint_deps.attach(module);
    const exe = b.addExecutable(.{ .name = "flint", .root_module = module });
    exe.step.dependOn(&proofs.step);
    b.installArtifact(exe);
    const bench_module = b.createModule(.{
        .root_source_file = b.path("src/benchmark.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &flint_imports,
    });
    addMetalSdk(b, bench_module, sdk);
    fire_flint_deps.attach(bench_module);
    const bench = b.addExecutable(.{ .name = "flint-bench", .root_module = bench_module });
    bench.step.dependOn(&proofs.step);
    b.installArtifact(bench);
    const speculative_module = b.createModule(.{
        .root_source_file = b.path("src/speculative_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &flint_imports,
    });
    addMetalSdk(b, speculative_module, sdk);
    fire_flint_deps.attach(speculative_module);
    const speculative_bench = b.addExecutable(.{ .name = "flint-speculative-bench", .root_module = speculative_module });
    speculative_bench.step.dependOn(&proofs.step);
    b.installArtifact(speculative_bench);
    const fire_bench_module = b.createModule(.{
        .root_source_file = b.path("src/fire_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &flint_imports,
    });
    addMetalSdk(b, fire_bench_module, sdk);
    fire_flint_deps.attach(fire_bench_module);
    const fire_bench = b.addExecutable(.{ .name = "flint-fire-bench", .root_module = fire_bench_module });
    fire_bench.step.dependOn(&proofs.step);
    b.installArtifact(fire_bench);

    const cpu_bench_module = b.createModule(.{
        .root_source_file = b.path("src/cpu_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "wav", .module = wav_mod },
            .{ .name = "fire_sampling", .module = fire_sampling_mod },
        },
    });
    cpu_bench_module.linkFramework("Accelerate", .{});
    const cpu_bench_exe = b.addExecutable(.{ .name = "cpu-bench", .root_module = cpu_bench_module });
    b.step("cpu-bench", "Build standalone CPU microbenchmark binary").dependOn(&b.addInstallArtifact(cpu_bench_exe, .{}).step);
    const nano = b.addExecutable(.{ .name = "nano", .root_module = nano_module });
    const skip_proofs = b.option(bool, "skip-proofs", "Skip Lean proof check") orelse false;
    if (!skip_proofs) nano.step.dependOn(&proofs.step);
    const install_nano = b.addInstallArtifact(nano, .{});
    b.getInstallStep().dependOn(&install_nano.step);
    b.step("nano", "Build only zig-out/bin/nano").dependOn(&install_nano.step);
    const smoke_mac = addSmokeExe(b, "nano-c-smoke", "tools/ios_c_api_smoke.c", target, optimize, sdk, nano_lib);
    smoke_mac.step.dependOn(&proofs.step);
    b.step("c-smoke", "Build native macOS C API smoke test").dependOn(&b.addInstallArtifact(smoke_mac, .{}).step);
    const cohere_smoke_mac = addSmokeExe(b, "cohere-c-smoke", "tools/cohere_ios_smoke.c", target, optimize, sdk, cohere_lib);
    b.step("cohere-c-smoke", "Build native macOS Cohere ASR C API smoke test").dependOn(&b.addInstallArtifact(cohere_smoke_mac, .{}).step);
    const test_filters = b.option([]const []const u8, "test-filter", "Run only the megakernel tests whose names contain this") orelse &.{};
    const nano_tests = b.addTest(.{ .root_module = nano_module, .filters = test_filters });
    nano_tests.step.dependOn(&proofs.step);
    const run_nano_tests = b.addRunArtifact(nano_tests);
    b.step("test-mega", "Run megakernel IR, front-end, state and headless Metal kernel tests").dependOn(&run_nano_tests.step);
    // parakeet: speech to text (src/parakeet). Its own kernel library over the
    // shared bridge and weight store; it uses none of the Lean-generated
    // bindings, so it builds and tests without them (`zig build parakeet`).
    const parakeet_module = b.createModule(.{
        .root_source_file = b.path("src/parakeet/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "wav", .module = wav_mod },
            .{ .name = "fire_sampling", .module = fire_sampling_mod },
        },
    });
    parakeet_module.linkFramework("Accelerate", .{});
    // The same engine as a module for other packages: `b.dependency("nanoattention", ...)
    // .module("parakeet")` is src/parakeet/asr.zig with the bridge compiled in.
    const parakeet_lib = b.addModule("parakeet", .{
        .root_source_file = b.path("src/parakeet/asr.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "wav", .module = wav_mod },
            .{ .name = "fire_sampling", .module = fire_sampling_mod },
        },
    });
    parakeet_lib.linkFramework("Accelerate", .{});
    // And the language engine: `.module("nano")` is src/mega/api.zig, a
    // checkpoint folder in and a reply out. It needs none of the proofs'
    // tools to build: what they check is already in the tree.
    const nano_api = b.addModule("nano", .{
        .root_source_file = b.path("src/mega/api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "fire_sampling", .module = fire_sampling_mod },
        },
    });
    // Its own tests only: the engine's, in the files it imports, are test-mega's.
    const api_tests = b.addTest(.{ .root_module = nano_api, .filters = &.{"api.test."} });
    b.step("test-api", "Run the app-facing language API's tests (NANO_TEST_MODEL=CHECKPOINT for a real one)").dependOn(&b.addRunArtifact(api_tests).step);
    // And whose voice a clip is: `.module("voice")` is src/voice/voice.zig, a
    // speaker-embedding network on the host (its convolutions through Accelerate).
    const voice = b.addModule("voice", .{
        .root_source_file = b.path("src/voice/voice.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "weights", .module = shared }},
    });
    voice.linkFramework("Accelerate", .{});
    const voice_cli = b.addExecutable(.{ .name = "voice", .root_module = b.createModule(.{
        .root_source_file = b.path("src/voice/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "voice", .module = voice }, .{ .name = "parakeet", .module = parakeet_lib } },
    }) });
    b.step("voice", "Build only zig-out/bin/voice").dependOn(&b.addInstallArtifact(voice_cli, .{}).step);
    const voice_tests = b.addTest(.{ .root_module = voice });
    b.step("test-voice", "Run the speaker-embedding engine's tests (VOICE_TEST_ONNX and VOICE_TEST_REF for the real network)").dependOn(&b.addRunArtifact(voice_tests).step);
    const parakeet = b.addExecutable(.{ .name = "parakeet", .root_module = parakeet_module });
    b.installArtifact(parakeet);
    b.step("parakeet", "Build only zig-out/bin/parakeet").dependOn(&b.addInstallArtifact(parakeet, .{}).step);
    const parakeet_tests = b.addTest(.{ .root_module = parakeet_module });
    const run_parakeet_tests = b.addRunArtifact(parakeet_tests);
    b.step("test-parakeet", "Run the Parakeet front end, decoder and headless Metal kernel tests").dependOn(&run_parakeet_tests.step);

    // cohere: Cohere Transcribe 2.0 Nano (src/cohere), 14-language FastConformer+Transformer ASR.
    const cohere_module = b.createModule(.{
        .root_source_file = b.path("src/cohere/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "wav", .module = wav_mod },
            .{ .name = "fire_sampling", .module = fire_sampling_mod },
        },
    });
    cohere_module.linkFramework("Accelerate", .{}); // word-timestamp heads (src/cohere/heads.zig)
    const cohere = b.addExecutable(.{ .name = "cohere", .root_module = cohere_module });
    b.installArtifact(cohere);
    b.step("cohere", "Build only zig-out/bin/cohere").dependOn(&b.addInstallArtifact(cohere, .{}).step);
    // cohere-align-text: word-timestamp text side (src/cohere/align_text.zig) over stdin lines.
    const align_text_exe = b.addExecutable(.{ .name = "cohere-align-text", .root_module = b.createModule(.{
        .root_source_file = b.path("src/cohere/align_text_cli.zig"),
        .target = target,
        .optimize = optimize,
    }) });
    b.step("cohere-align-text", "Build zig-out/bin/cohere-align-text (word timestamp text side over stdin lines)").dependOn(&b.addInstallArtifact(align_text_exe, .{}).step);
    const cohere_tests = b.addTest(.{ .root_module = cohere_module });
    const run_cohere_tests = b.addRunArtifact(cohere_tests);
    b.step("test-cohere", "Run the Cohere Transcribe 2.0 Nano frontend, converter, reference and Metal kernel tests").dependOn(&run_cohere_tests.step);

    // ideogram: Ideogram 4.6 dev (src/ideogram) — DiT + Qwen3-VL text encoder + Flux2 VAE.
    const unicode_tables_mod = b.createModule(.{
        .root_source_file = b.path("src/mega/unicode_tables.zig"),
        .target = target,
        .optimize = optimize,
    });
    const ideogram_module = b.createModule(.{
        .root_source_file = b.path("src/ideogram/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "unicode_tables", .module = unicode_tables_mod },
        },
    });
    const ideogram_exe = b.addExecutable(.{ .name = "nano-ideogram", .root_module = ideogram_module });
    b.installArtifact(ideogram_exe);
    b.step("ideogram", "Build only zig-out/bin/nano-ideogram").dependOn(&b.addInstallArtifact(ideogram_exe, .{}).step);
    const ideogram_test_module = b.createModule(.{
        .root_source_file = b.path("src/ideogram/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "weights", .module = shared },
            .{ .name = "unicode_tables", .module = unicode_tables_mod },
        },
    });
    const ideogram_tests = b.addTest(.{ .root_module = ideogram_test_module });
    const run_ideogram_tests = b.addRunArtifact(ideogram_tests);
    b.step("test-ideogram", "Run Ideogram 4.6 unit and Metal kernel tests").dependOn(&run_ideogram_tests.step);

    const tests = b.addTest(.{ .root_module = module });
    tests.step.dependOn(&proofs.step);
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run checkpoint and headless Metal kernel tests");
    test_step.dependOn(&run_tests.step);
    test_step.dependOn(&run_nano_tests.step);
    test_step.dependOn(&run_parakeet_tests.step);
    test_step.dependOn(&run_cohere_tests.step);
    const parity = b.addSystemCommand(&.{"python3"});
    parity.addFileArg(b.path("tools/verify.py"));
    parity.addArtifactArg(exe);
    const verify = b.step("verify", "Run unit tests and synthetic Flint Metal/NumPy parity (requires numpy)");
    verify.dependOn(&run_tests.step);
    verify.dependOn(&parity.step);
    const resident_one = b.addSystemCommand(&.{"python3"});
    resident_one.addFileArg(b.path("tools/verify.py"));
    resident_one.addArtifactArg(exe);
    resident_one.addArgs(&.{ "--resident-workers", "1" });
    resident_one.step.dependOn(&run_tests.step);
    const resident_four = b.addSystemCommand(&.{"python3"});
    resident_four.addFileArg(b.path("tools/verify.py"));
    resident_four.addArtifactArg(exe);
    resident_four.addArgs(&.{ "--resident-workers", "4" });
    resident_four.step.dependOn(&resident_one.step);
    b.step("verify-resident", "Check one-dispatch certified resident execution with one and four workers").dependOn(&resident_four.step);
}
