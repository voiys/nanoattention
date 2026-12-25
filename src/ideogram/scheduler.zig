//! Logit-normal resolution-aware flow-matching schedule matching `ideogram4/scheduler.py`.
const std = @import("std");

extern "c" fn erfc(f64) f64;

const inv_sqrt2: f64 = 0.70710678118654752440;
const sqrt_2pi: f64 = 2.50662827463100050242;

/// Inverse standard normal CDF (full f64 precision: Acklam rational guess + 2 Halley steps).
pub fn ndtri(p: f64) f64 {
    if (std.math.isNan(p) or p < 0.0 or p > 1.0) return std.math.nan(f64);
    if (p == 0.0) return -std.math.inf(f64);
    if (p == 1.0) return std.math.inf(f64);

    // Acklam rational approximation coefficients.
    const a1 = -3.969683028665376e+01;
    const a2 = 2.209460984245205e+02;
    const a3 = -2.759285104469687e+02;
    const a4 = 1.383577518672690e+02;
    const a5 = -3.066479806614716e+01;
    const a6 = 2.506628277459239e+00;

    const b1 = -5.447609879822406e+01;
    const b2 = 1.615858368580409e+02;
    const b3 = -1.556989798598866e+02;
    const b4 = 6.680131188771972e+01;
    const b5 = -1.328068155288572e+01;

    const c1 = -7.784894002430293e-03;
    const c2 = -3.223964580411365e-01;
    const c3 = -2.400758277161838e+00;
    const c4 = -2.549732539343734e+00;
    const c5 = 4.374664141464968e+00;
    const c6 = 2.938163982698783e+00;

    const d1 = 7.784695709041462e-03;
    const d2 = 3.224671290700398e-01;
    const d3 = 2.445134137142996e+00;
    const d4 = 3.754408661907416e+00;

    const p_low = 0.02425;
    const p_high = 1.0 - p_low;

    var x: f64 = undefined;
    if (p < p_low) {
        const q = @sqrt(-2.0 * @log(p));
        const num = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6);
        const den = ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
        x = num / den;
    } else if (p <= p_high) {
        const q = p - 0.5;
        const r = q * q;
        const num = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q;
        const den = (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
        x = num / den;
    } else {
        const q = @sqrt(-2.0 * @log(1.0 - p));
        const num = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6);
        const den = ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
        x = -(num / den);
    }

    // Two Halley refinement steps using exact complementary error function (avoids cancellation near 1).
    for (0..2) |_| {
        const e = if (p <= 0.5)
            0.5 * erfc(-x * inv_sqrt2) - p
        else
            (1.0 - p) - 0.5 * erfc(x * inv_sqrt2);
        const ex = @exp(0.5 * x * x);
        const u = e * sqrt_2pi * ex;
        if (!std.math.isFinite(u)) break;
        const denom = 1.0 + 0.5 * x * u;
        if (denom == 0.0 or !std.math.isFinite(denom)) break;
        x -= u / denom;
    }
    return x;
}

/// Numerically stable logistic sigmoid.
pub fn expit(x: f64) f64 {
    if (x >= 0.0) {
        const z = @exp(-x);
        return 1.0 / (1.0 + z);
    }
    const z = @exp(x);
    return z / (1.0 + z);
}

pub const LogitNormalSchedule = struct {
    mean: f64,
    std: f64 = 1.0,
    logsnr_min: f64 = -15.0,
    logsnr_max: f64 = 18.0,

    pub fn eval(self: LogitNormalSchedule, u: f64) f32 {
        const z = ndtri(u);
        const y = self.mean + self.std * z;
        const t_ = 1.0 - expit(y);
        const t_min = 1.0 / (1.0 + @exp(0.5 * self.logsnr_max));
        const t_max = 1.0 / (1.0 + @exp(0.5 * self.logsnr_min));
        return @floatCast(std.math.clamp(t_, t_min, t_max));
    }
};

pub fn getScheduleForResolution(
    height: u32,
    width: u32,
    known_h: u32,
    known_w: u32,
    known_mean: f64,
    std_dev: f64,
    alpha: f64,
) LogitNormalSchedule {
    const num_pixels = @as(f64, @floatFromInt(@as(u64, height) * @as(u64, width)));
    const known_pixels = @as(f64, @floatFromInt(@as(u64, known_h) * @as(u64, known_w)));
    const mean = known_mean + alpha * @log(num_pixels / known_pixels);
    return .{ .mean = mean, .std = std_dev };
}

pub const SamplerPreset = struct {
    num_steps: u32,
    mu: f64,
    std: f64,
    alpha: f64,

    pub fn scheduleFor(self: SamplerPreset, height: u32, width: u32) LogitNormalSchedule {
        return getScheduleForResolution(height, width, 512, 512, self.mu, self.std, self.alpha);
    }
};

pub const V4_6_TURBO_12: SamplerPreset = .{
    .num_steps = 12,
    .mu = 1.25,
    .std = 2.25,
    .alpha = 0.25,
};

pub fn makeStepIntervals(allocator: std.mem.Allocator, num_steps: u32) ![]f32 {
    if (num_steps == 0) return error.InvalidNumSteps;
    const n: usize = @as(usize, num_steps) + 1;
    const out = try allocator.alloc(f32, n);
    const denom: f64 = @floatFromInt(num_steps);
    for (0..num_steps) |i| {
        out[i] = @floatCast(@as(f64, @floatFromInt(i)) / denom);
    }
    out[num_steps] = 1.0;
    return out;
}
