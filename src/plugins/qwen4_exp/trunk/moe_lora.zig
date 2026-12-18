//! 3D Shared-`A` (and per-expert-`A`) routed-expert LoRA helpers for `qwen4_exp`.
//!
//! Dispatches affine Q8 (`gs=32/64/128`, `bits=8`) and BF16 3D routed-expert deltas on both
//! the sorted prefill/batched MoE path and the unsorted single-token decode MoE path without
//! bloating `trunk/moe.zig`.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const array = @import("../../../mlx/array.zig");
const lora = @import("../../../sdk/weights/lora.zig");

const no_idx = mlx.mlx_array{ .ctx = null };

/// Whether `entry`'s down-projection `A` is shared across experts (2D `[r, in]` or 3D `[1, r, in]`).
fn isSharedA(entry: *const lora.Entry) bool {
    const sh = if (entry.qa.isSet()) mlx.getShape(entry.qa.w) else mlx.getShape(entry.at);
    return sh.len == 2 or sh[0] == 1;
}

/// Project `x` `[..., in]` through a shared `A` (`[r, in]` or `[1, r, in]`), returning `[..., r]`.
fn projectSharedA(x: mlx.mlx_array, entry: *const lora.Entry, s: mlx.mlx_stream) !mlx.mlx_array {
    var xa = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(xa);
    if (entry.qa.isSet()) {
        const wsh = mlx.getShape(entry.qa.w);
        if (wsh.len == 2) {
            try mlx.check(mlx.mlx_quantized_matmul(
                &xa,
                x,
                entry.qa.w,
                entry.qa.s,
                entry.qa.b,
                true,
                mlx.mlx_optional_int.some(@intCast(entry.qa.group_size)),
                mlx.mlx_optional_int.some(@intCast(entry.qa.bits)),
                "affine",
                s,
            ));
            return xa;
        }
        const ssh = mlx.getShape(entry.qa.s);
        var w2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w2);
        var s2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s2);
        var b2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b2);
        try mlx.check(mlx.mlx_reshape(&w2, entry.qa.w, &[_]c_int{ wsh[1], wsh[2] }, 2, s));
        try mlx.check(mlx.mlx_reshape(&s2, entry.qa.s, &[_]c_int{ ssh[1], ssh[2] }, 2, s));
        try mlx.check(mlx.mlx_reshape(&b2, entry.qa.b, &[_]c_int{ ssh[1], ssh[2] }, 2, s));
        try mlx.check(mlx.mlx_quantized_matmul(
            &xa,
            x,
            w2,
            s2,
            b2,
            true,
            mlx.mlx_optional_int.some(@intCast(entry.qa.group_size)),
            mlx.mlx_optional_int.some(@intCast(entry.qa.bits)),
            "affine",
            s,
        ));
        return xa;
    }
    const ash = mlx.getShape(entry.at);
    if (ash.len == 2) {
        try mlx.check(mlx.mlx_matmul(&xa, x, entry.at, s));
        return xa;
    }
    var a2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a2);
    try mlx.check(mlx.mlx_reshape(&a2, entry.at, &[_]c_int{ ash[1], ash[2] }, 2, s));
    try mlx.check(mlx.mlx_matmul(&xa, x, a2, s));
    return xa;
}

fn gatherMatrix(
    x: mlx.mlx_array,
    q: lora.QuantMatrix,
    bf16_t: mlx.mlx_array,
    lhs_idx: mlx.mlx_array,
    rhs_idx: mlx.mlx_array,
    sorted: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (q.isSet()) {
        try mlx.check(mlx.mlx_gather_qmm(
            &out,
            x,
            q.w,
            q.s,
            q.b,
            lhs_idx,
            rhs_idx,
            true,
            mlx.mlx_optional_int.some(@intCast(q.group_size)),
            mlx.mlx_optional_int.some(@intCast(q.bits)),
            "affine",
            no_idx,
            sorted,
            s,
        ));
    } else {
        try mlx.check(mlx.mlx_gather_mm(&out, x, bf16_t, lhs_idx, rhs_idx, false, s));
    }
    return out;
}

fn finalizeDelta(delta: *mlx.mlx_array, target_dt: mlx.mlx_dtype, scale: f32, s: mlx.mlx_stream) !void {
    if (mlx.mlx_array_dtype(delta.*) != target_dt) {
        var cast = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&cast, delta.*, target_dt, s));
        _ = mlx.mlx_array_free(delta.*);
        delta.* = cast;
    }
    if (scale != 1.0) {
        const sc = try array.scalarOf(scale, target_dt, s);
        defer _ = mlx.mlx_array_free(sc);
        var scaled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&scaled, delta.*, sc, s));
        _ = mlx.mlx_array_free(delta.*);
        delta.* = scaled;
    }
}

fn addInPlace(dst: *mlx.mlx_array, addend: mlx.mlx_array, s: mlx.mlx_stream) !void {
    var sum = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&sum, dst.*, addend, s));
    _ = mlx.mlx_array_free(dst.*);
    dst.* = sum;
}

/// Split `[..., 2*inter]` into `[..., 0..inter]` (gate) and `[..., inter..2*inter]` (up) and add into `gate_out` / `up_out`.
fn addSplitGateUp(gate_out: *mlx.mlx_array, up_out: *mlx.mlx_array, delta: mlx.mlx_array, s: mlx.mlx_stream) !void {
    const gsh = mlx.getShape(gate_out.*);
    const nd = gsh.len;
    const inter = gsh[nd - 1];
    var starts_g: [8]c_int = @splat(0);
    var stops_g: [8]c_int = @splat(0);
    var starts_u: [8]c_int = @splat(0);
    var stops_u: [8]c_int = @splat(0);
    const strides: [8]c_int = @splat(1);
    @memcpy(stops_g[0..nd], gsh);
    @memcpy(stops_u[0..nd], gsh);
    starts_u[nd - 1] = inter;
    stops_u[nd - 1] = 2 * inter;

    var dg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dg);
    try mlx.check(mlx.mlx_slice(&dg, delta, &starts_g, @intCast(nd), &stops_g, @intCast(nd), &strides, @intCast(nd), s));
    var du = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(du);
    try mlx.check(mlx.mlx_slice(&du, delta, &starts_u, @intCast(nd), &stops_u, @intCast(nd), &strides, @intCast(nd), s));
    try addInPlace(gate_out, dg, s);
    try addInPlace(up_out, du, s);
}

/// Sorted MoE path (`do_sort`): add 3D `gate_up_proj` LoRA delta onto `gate_out`/`up_out` (`[N, inter]`).
/// `x_flat` is `[B*S, D]`, `lhs_idx` is `[N]` (token index per sorted slot), `sorted_inds` is `[N]` (expert id).
pub fn addGateUpSorted(
    gate_out: *mlx.mlx_array,
    up_out: *mlx.mlx_array,
    x_flat: mlx.mlx_array,
    lhs_idx: mlx.mlx_array,
    sorted_inds: mlx.mlx_array,
    entry: *const lora.Entry,
    s: mlx.mlx_stream,
) !void {
    if (entry.scale == 0.0) return;
    const xsh = mlx.getShape(x_flat);
    const gsh = mlx.getShape(gate_out.*);
    const n_rows = gsh[0];
    const inter = gsh[1];
    var delta_3d: mlx.mlx_array = undefined;
    if (isSharedA(entry)) {
        const xa = try projectSharedA(x_flat, entry, s);
        defer _ = mlx.mlx_array_free(xa);
        const r = mlx.getShape(xa)[1];
        var xa_3d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xa_3d);
        try mlx.check(mlx.mlx_reshape(&xa_3d, xa, &[_]c_int{ xsh[0], 1, r }, 3, s));
        delta_3d = try gatherMatrix(xa_3d, entry.qb, entry.bt, lhs_idx, sorted_inds, true, s);
    } else {
        var x_3d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_3d);
        try mlx.check(mlx.mlx_reshape(&x_3d, x_flat, &[_]c_int{ xsh[0], 1, xsh[1] }, 3, s));
        const xa_3d = try gatherMatrix(x_3d, entry.qa, entry.at, lhs_idx, sorted_inds, true, s);
        defer _ = mlx.mlx_array_free(xa_3d);
        delta_3d = try gatherMatrix(xa_3d, entry.qb, entry.bt, no_idx, sorted_inds, true, s);
    }
    defer _ = mlx.mlx_array_free(delta_3d);
    var delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(delta);
    try mlx.check(mlx.mlx_reshape(&delta, delta_3d, &[_]c_int{ n_rows, 2 * inter }, 2, s));
    try finalizeDelta(&delta, mlx.mlx_array_dtype(gate_out.*), entry.scale, s);
    try addSplitGateUp(gate_out, up_out, delta, s);
}

/// Sorted MoE path (`do_sort`): add 3D `down_proj` LoRA delta onto `down_squeezed` (`[N, hidden]`).
/// `expert_act` is `[N, inter]`, `sorted_inds` is `[N]`.
pub fn addDownSorted(
    down_squeezed: *mlx.mlx_array,
    expert_act: mlx.mlx_array,
    sorted_inds: mlx.mlx_array,
    entry: *const lora.Entry,
    s: mlx.mlx_stream,
) !void {
    if (entry.scale == 0.0) return;
    const ash = mlx.getShape(expert_act);
    const dsh = mlx.getShape(down_squeezed.*);
    var delta_3d: mlx.mlx_array = undefined;
    if (isSharedA(entry)) {
        const xa = try projectSharedA(expert_act, entry, s);
        defer _ = mlx.mlx_array_free(xa);
        const r = mlx.getShape(xa)[1];
        var xa_3d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xa_3d);
        try mlx.check(mlx.mlx_reshape(&xa_3d, xa, &[_]c_int{ ash[0], 1, r }, 3, s));
        delta_3d = try gatherMatrix(xa_3d, entry.qb, entry.bt, no_idx, sorted_inds, true, s);
    } else {
        var act_3d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(act_3d);
        try mlx.check(mlx.mlx_reshape(&act_3d, expert_act, &[_]c_int{ ash[0], 1, ash[1] }, 3, s));
        const xa_3d = try gatherMatrix(act_3d, entry.qa, entry.at, no_idx, sorted_inds, true, s);
        defer _ = mlx.mlx_array_free(xa_3d);
        delta_3d = try gatherMatrix(xa_3d, entry.qb, entry.bt, no_idx, sorted_inds, true, s);
    }
    defer _ = mlx.mlx_array_free(delta_3d);
    var delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(delta);
    try mlx.check(mlx.mlx_reshape(&delta, delta_3d, &[_]c_int{ dsh[0], dsh[1] }, 2, s));
    try finalizeDelta(&delta, mlx.mlx_array_dtype(down_squeezed.*), entry.scale, s);
    try addInPlace(down_squeezed, delta, s);
}

/// Unsorted decode MoE path: add 3D `gate_up_proj` LoRA delta onto `gate_out`/`up_out`.
/// `expert_x` is `[B, S, D]`, `inds` is `[B, S, K]`.
pub fn addGateUpDecode(
    gate_out: *mlx.mlx_array,
    up_out: *mlx.mlx_array,
    expert_x: mlx.mlx_array,
    inds: mlx.mlx_array,
    entry: *const lora.Entry,
    s: mlx.mlx_stream,
) !void {
    if (entry.scale == 0.0) return;
    const xsh = mlx.getShape(expert_x);
    const gsh = mlx.getShape(gate_out.*);
    var delta_5d: mlx.mlx_array = undefined;
    if (isSharedA(entry)) {
        const xa = try projectSharedA(expert_x, entry, s);
        defer _ = mlx.mlx_array_free(xa);
        const r = mlx.getShape(xa)[2];
        var xa_5d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xa_5d);
        try mlx.check(mlx.mlx_reshape(&xa_5d, xa, &[_]c_int{ xsh[0], xsh[1], 1, 1, r }, 5, s));
        delta_5d = try gatherMatrix(xa_5d, entry.qb, entry.bt, no_idx, inds, false, s);
    } else {
        var x_5d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_5d);
        try mlx.check(mlx.mlx_reshape(&x_5d, expert_x, &[_]c_int{ xsh[0], xsh[1], 1, 1, xsh[2] }, 5, s));
        const xa_5d = try gatherMatrix(x_5d, entry.qa, entry.at, no_idx, inds, false, s);
        defer _ = mlx.mlx_array_free(xa_5d);
        delta_5d = try gatherMatrix(xa_5d, entry.qb, entry.bt, no_idx, inds, false, s);
    }
    defer _ = mlx.mlx_array_free(delta_5d);
    var dshape: [8]c_int = undefined;
    @memcpy(dshape[0..gsh.len], gsh);
    dshape[gsh.len - 1] = gsh[gsh.len - 1] * 2;
    var delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(delta);
    try mlx.check(mlx.mlx_reshape(&delta, delta_5d, dshape[0..gsh.len].ptr, @intCast(gsh.len), s));
    try finalizeDelta(&delta, mlx.mlx_array_dtype(gate_out.*), entry.scale, s);
    try addSplitGateUp(gate_out, up_out, delta, s);
}

/// Unsorted decode MoE path: add 3D `down_proj` LoRA delta onto `down_out`.
/// `expert_act` is `[..., inter]`, `inds` is `[B, S, K]`.
pub fn addDownDecode(
    down_out: *mlx.mlx_array,
    expert_act: mlx.mlx_array,
    inds: mlx.mlx_array,
    entry: *const lora.Entry,
    s: mlx.mlx_stream,
) !void {
    if (entry.scale == 0.0) return;
    const ish = mlx.getShape(inds);
    const ash = mlx.getShape(expert_act);
    const dsh = mlx.getShape(down_out.*);
    const inter = ash[ash.len - 1];
    var delta_5d: mlx.mlx_array = undefined;
    if (isSharedA(entry)) {
        const xa = try projectSharedA(expert_act, entry, s);
        defer _ = mlx.mlx_array_free(xa);
        const xash = mlx.getShape(xa);
        const r = xash[xash.len - 1];
        var xa_5d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xa_5d);
        try mlx.check(mlx.mlx_reshape(&xa_5d, xa, &[_]c_int{ ish[0], ish[1], ish[2], 1, r }, 5, s));
        delta_5d = try gatherMatrix(xa_5d, entry.qb, entry.bt, no_idx, inds, false, s);
    } else {
        var act_5d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(act_5d);
        try mlx.check(mlx.mlx_reshape(&act_5d, expert_act, &[_]c_int{ ish[0], ish[1], ish[2], 1, inter }, 5, s));
        const xa_5d = try gatherMatrix(act_5d, entry.qa, entry.at, no_idx, inds, false, s);
        defer _ = mlx.mlx_array_free(xa_5d);
        delta_5d = try gatherMatrix(xa_5d, entry.qb, entry.bt, no_idx, inds, false, s);
    }
    defer _ = mlx.mlx_array_free(delta_5d);
    var delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(delta);
    try mlx.check(mlx.mlx_reshape(&delta, delta_5d, dsh.ptr, @intCast(dsh.len), s));
    try finalizeDelta(&delta, mlx.mlx_array_dtype(down_out.*), entry.scale, s);
    try addInPlace(down_out, delta, s);
}
