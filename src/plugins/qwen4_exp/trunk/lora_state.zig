//! Per-request unfused LoRA adapter state and 2D linear delta application for `qwen4_exp`.
//!
//! Mirrors `inkling2/plugin.zig` for `--lora` (single default adapter) and `--lora-module`
//! (per-request runtime adapters selected via `abi.Forward.adapter_id`). Supports BF16 low-rank
//! pairs, affine Q8 low-rank pairs (`gs=32/64/128`), and single-QMM dense deltas (`in_proj_a/b`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const array = @import("../../../mlx/array.zig");
const model = @import("../../../sdk/config/model.zig");
const lora = @import("../../../sdk/weights/lora.zig");
const log = @import("../../../sdk/util/log.zig");

/// Non-owning pointers into one adapter's `lora.File.entries` for a single decoder layer.
pub const Qwen4LayerLora = struct {
    // GatedDeltaNet
    gdn_qkv: ?*const lora.Entry = null,
    gdn_z: ?*const lora.Entry = null,
    gdn_out: ?*const lora.Entry = null,
    gdn_a: ?*const lora.Entry = null,
    gdn_b: ?*const lora.Entry = null,
    // QSA / Full Attention
    attn_q: ?*const lora.Entry = null,
    attn_k: ?*const lora.Entry = null,
    attn_v: ?*const lora.Entry = null,
    attn_o: ?*const lora.Entry = null,
    // Shared expert
    shared_gate: ?*const lora.Entry = null,
    shared_up: ?*const lora.Entry = null,
    shared_down: ?*const lora.Entry = null,
    // Routed experts (3D)
    experts_gate_up: ?*const lora.Entry = null,
    experts_down: ?*const lora.Entry = null,

    pub fn hasGdnIn(self: *const Qwen4LayerLora) bool {
        return self.gdn_qkv != null or self.gdn_z != null or self.gdn_a != null or self.gdn_b != null;
    }

    pub fn hasAttnQkv(self: *const Qwen4LayerLora) bool {
        return self.attn_q != null or self.attn_k != null or self.attn_v != null;
    }

    pub fn hasSharedGateUp(self: *const Qwen4LayerLora) bool {
        return self.shared_gate != null or self.shared_up != null;
    }

    pub fn hasExperts(self: *const Qwen4LayerLora) bool {
        return self.experts_gate_up != null or self.experts_down != null;
    }
};

/// One resident adapter owning its `LoadedAdapter` tensors and per-layer dispatch table.
pub const Qwen4Adapter = struct {
    id: u64 = 0,
    alias: []const u8 = "",
    loaded: lora.LoadedAdapter,
    layers: []Qwen4LayerLora,

    pub fn layer(self: *const Qwen4Adapter, idx: usize) ?*const Qwen4LayerLora {
        return if (idx < self.layers.len) &self.layers[idx] else null;
    }

    pub fn deinit(self: *Qwen4Adapter, allocator: std.mem.Allocator) void {
        allocator.free(self.layers);
        allocator.free(self.loaded.name);
        self.loaded.file.deinit();
    }
};

/// All adapters attached to a `Trunk` (`--lora` single default and `--lora-module` runtime slots).
pub const Qwen4LoraSet = struct {
    allocator: std.mem.Allocator = std.heap.c_allocator,
    single: ?Qwen4Adapter = null,
    runtime: []Qwen4Adapter = &.{},

    pub fn any(self: *const Qwen4LoraSet) bool {
        return self.single != null or self.runtime.len > 0;
    }

    /// Resolve `Forward.adapter_id`: 0 selects `--lora` (or null when bare); non-zero selects its
    /// `--lora-module` adapter or fails on an unknown id.
    pub fn resolve(self: *const Qwen4LoraSet, adapter_id: u64) error{Qwen4LoraUnknownAdapter}!?*const Qwen4Adapter {
        if (adapter_id == 0) return if (self.single) |*s| s else null;
        for (self.runtime) |*rt| if (rt.id == adapter_id) return rt;
        return error.Qwen4LoraUnknownAdapter;
    }

    pub fn deinit(self: *Qwen4LoraSet) void {
        if (self.single) |*s| s.deinit(self.allocator);
        for (self.runtime) |*rt| rt.deinit(self.allocator);
        if (self.runtime.len > 0) self.allocator.free(self.runtime);
        self.* = .{ .allocator = self.allocator };
    }
};

/// Load every launch adapter (`--lora` and `--lora-module`) targeting `model_dir` and bind its
/// modules onto `config`'s decoder layers. Strict: any unmapped target, wrong layer kind, or
/// mismatched projection shape refuses the load.
pub fn loadLaunchAdapters(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    config: *const model.ModelConfig,
) !Qwen4LoraSet {
    const lv = lora.launchFor(model_dir);
    if (!lv.any()) return .{ .allocator = allocator };
    var set: Qwen4LoraSet = .{ .allocator = allocator };
    errdefer set.deinit();

    if (lv.single) |single| {
        set.single = try loadOneAdapter(io, allocator, 0, "", single.path, single.scale, config);
    }
    if (lv.modules.len > 0) {
        const mods = try allocator.alloc(Qwen4Adapter, lv.modules.len);
        var built: usize = 0;
        errdefer {
            for (mods[0..built]) |*rt| rt.deinit(allocator);
            allocator.free(mods);
        }
        for (lv.modules, 0..) |mod, i| {
            const id = if (mod.id != 0) mod.id else lora.serverAdapterId(mod.alias);
            mods[i] = try loadOneAdapter(io, allocator, id, mod.alias, mod.path, mod.scale, config);
            built += 1;
        }
        set.runtime = mods;
    }

    // Publish adapter metadata for `/props` and `/v1/models` (process-lifetime, bounded by MAX_LORAS + 1).
    const metas = try std.heap.c_allocator.alloc(lora.AdapterMeta, 1 + set.runtime.len);
    var n: usize = 0;
    if (set.single) |*s| {
        metas[n] = .{
            .alias = "",
            .name = std.heap.c_allocator.dupe(u8, s.loaded.name) catch s.loaded.name,
            .scale = s.loaded.scale,
            .folded = false,
            .digest = s.loaded.digest,
        };
        n += 1;
    }
    for (set.runtime) |*rt| {
        metas[n] = .{
            .alias = rt.alias,
            .name = std.heap.c_allocator.dupe(u8, rt.loaded.name) catch rt.loaded.name,
            .scale = rt.loaded.scale,
            .folded = false,
            .digest = rt.loaded.digest,
        };
        n += 1;
    }
    lora.publishProps(model_dir, metas[0..n]);
    log.info("[qwen4] lora: loaded {d} adapter(s) (single={s}, modules={d})\n", .{
        n,
        if (set.single != null) "yes" else "no",
        set.runtime.len,
    });
    return set;
}

/// Load and bind one PEFT adapter file against `config`. Exposed for tests that mount an adapter
/// directly without touching process-global launch state.
pub fn loadOneAdapter(
    io: std.Io,
    allocator: std.mem.Allocator,
    id: u64,
    alias: []const u8,
    path: []const u8,
    scale_override: ?f32,
    config: *const model.ModelConfig,
) !Qwen4Adapter {
    var loaded = try lora.loadPeft(io, allocator, path, .qwen4, scale_override, true);
    errdefer {
        allocator.free(loaded.name);
        loaded.file.deinit();
    }
    const layers = try allocator.alloc(Qwen4LayerLora, config.num_hidden_layers);
    errdefer allocator.free(layers);
    @memset(layers, .{});
    try bindEntries(layers, loaded.file.entries, config);
    return .{ .id = id, .alias = alias, .loaded = loaded, .layers = layers };
}

fn bindEntries(layers: []Qwen4LayerLora, entries: []const lora.Entry, config: *const model.ModelConfig) !void {
    const hidden: c_int = @intCast(config.hidden_size);
    const key_dim: c_int = @intCast(config.linear_num_key_heads * config.linear_key_head_dim);
    const val_dim: c_int = @intCast(config.linear_num_value_heads * config.linear_value_head_dim);
    const conv_dim: c_int = key_dim * 2 + val_dim;
    const hv: c_int = @intCast(config.linear_num_value_heads);
    const q_out: c_int = @intCast(config.num_attention_heads * config.head_dim * @as(u32, if (config.attn_output_gate) 2 else 1));
    const kv_out: c_int = @intCast(config.num_key_value_heads * config.head_dim);
    const o_in: c_int = @intCast(config.num_attention_heads * config.head_dim);
    const shared_inter: c_int = @intCast(config.shared_expert_intermediate_size);
    const moe_inter: c_int = @intCast(config.moe_intermediate_size);
    const num_experts: c_int = @intCast(config.num_experts);

    for (entries) |*e| {
        if (!std.mem.startsWith(u8, e.module, "layers.")) return error.LoraUnmatched;
        const rest0 = e.module["layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest0, '.') orelse return error.LoraUnmatched;
        const li = std.fmt.parseInt(usize, rest0[0..dot], 10) catch return error.LoraUnmatched;
        if (li >= layers.len) return error.LoraUnmatched;
        const leaf = rest0[dot + 1 ..];
        const is_linear = config.full_attention_interval > 0 and (li + 1) % config.full_attention_interval != 0;
        const L = &layers[li];

        if (std.mem.eql(u8, leaf, "linear_attn.in_proj_qkv")) {
            if (!is_linear) return error.LoraUnmatched;
            try bind2d(&L.gdn_qkv, e, hidden, conv_dim);
        } else if (std.mem.eql(u8, leaf, "linear_attn.in_proj_z")) {
            if (!is_linear) return error.LoraUnmatched;
            try bind2d(&L.gdn_z, e, hidden, val_dim);
        } else if (std.mem.eql(u8, leaf, "linear_attn.out_proj")) {
            if (!is_linear) return error.LoraUnmatched;
            try bind2d(&L.gdn_out, e, val_dim, hidden);
        } else if (std.mem.eql(u8, leaf, "linear_attn.in_proj_a")) {
            if (!is_linear) return error.LoraUnmatched;
            try bind2d(&L.gdn_a, e, hidden, hv);
        } else if (std.mem.eql(u8, leaf, "linear_attn.in_proj_b")) {
            if (!is_linear) return error.LoraUnmatched;
            try bind2d(&L.gdn_b, e, hidden, hv);
        } else if (std.mem.eql(u8, leaf, "self_attn.q_proj")) {
            if (is_linear) return error.LoraUnmatched;
            try bind2d(&L.attn_q, e, hidden, q_out);
        } else if (std.mem.eql(u8, leaf, "self_attn.k_proj")) {
            if (is_linear) return error.LoraUnmatched;
            try bind2d(&L.attn_k, e, hidden, kv_out);
        } else if (std.mem.eql(u8, leaf, "self_attn.v_proj")) {
            if (is_linear) return error.LoraUnmatched;
            try bind2d(&L.attn_v, e, hidden, kv_out);
        } else if (std.mem.eql(u8, leaf, "self_attn.o_proj")) {
            if (is_linear) return error.LoraUnmatched;
            try bind2d(&L.attn_o, e, o_in, hidden);
        } else if (std.mem.eql(u8, leaf, "mlp.shared_expert.gate_proj")) {
            if (shared_inter == 0) return error.LoraUnmatched;
            try bind2d(&L.shared_gate, e, hidden, shared_inter);
        } else if (std.mem.eql(u8, leaf, "mlp.shared_expert.up_proj")) {
            if (shared_inter == 0) return error.LoraUnmatched;
            try bind2d(&L.shared_up, e, hidden, shared_inter);
        } else if (std.mem.eql(u8, leaf, "mlp.shared_expert.down_proj")) {
            if (shared_inter == 0) return error.LoraUnmatched;
            try bind2d(&L.shared_down, e, shared_inter, hidden);
        } else if (std.mem.eql(u8, leaf, "mlp.experts.gate_up_proj")) {
            if (num_experts == 0 or moe_inter == 0) return error.LoraUnmatched;
            try bind3d(&L.experts_gate_up, e, num_experts, hidden, 2 * moe_inter);
        } else if (std.mem.eql(u8, leaf, "mlp.experts.down_proj")) {
            if (num_experts == 0 or moe_inter == 0) return error.LoraUnmatched;
            try bind3d(&L.experts_down, e, num_experts, moe_inter, hidden);
        } else return error.LoraUnmatched;
    }
}

fn bind2d(slot: *?*const lora.Entry, e: *const lora.Entry, want_in: c_int, want_out: c_int) !void {
    if (slot.* != null) return error.LoraShape;
    if (e.delta_q.isSet()) {
        const sh = mlx.getShape(e.delta_q.w);
        if (sh.len != 2 or sh[0] != want_out or sh[1] * 4 != want_in) return error.LoraShape;
    } else if (e.delta_w.ctx != null) {
        const sh = mlx.getShape(e.delta_w);
        if (sh.len != 2 or sh[0] != want_out or sh[1] != want_in) return error.LoraShape;
    } else {
        const in_dim: c_int = if (e.qa.isSet()) blk: {
            const sh = mlx.getShape(e.qa.w);
            if (sh.len != 2) return error.LoraShape;
            break :blk sh[1] * 4;
        } else blk: {
            const sh = mlx.getShape(e.at);
            if (sh.len != 2) return error.LoraShape;
            break :blk sh[0];
        };
        const out_dim: c_int = if (e.qb.isSet()) blk: {
            const sh = mlx.getShape(e.qb.w);
            if (sh.len != 2) return error.LoraShape;
            break :blk sh[0];
        } else blk: {
            const sh = mlx.getShape(e.bt);
            if (sh.len != 2) return error.LoraShape;
            break :blk sh[1];
        };
        if (in_dim != want_in or out_dim != want_out) return error.LoraShape;
    }
    slot.* = e;
}

fn bind3d(slot: *?*const lora.Entry, e: *const lora.Entry, want_e: c_int, want_in: c_int, want_out: c_int) !void {
    if (slot.* != null or e.isDenseDelta()) return error.LoraShape;
    if (e.qb.isSet()) {
        const bsh = mlx.getShape(e.qb.w);
        if (bsh.len != 3 or bsh[0] != want_e or bsh[1] != want_out) return error.LoraShape;
    } else {
        const bsh = mlx.getShape(e.bt);
        if (bsh.len != 3 or bsh[0] != want_e or bsh[2] != want_out) return error.LoraShape;
    }
    if (e.qa.isSet()) {
        const ash = mlx.getShape(e.qa.w);
        const ok = (ash.len == 2 and ash[1] * 4 == want_in) or
            (ash.len == 3 and (ash[0] == 1 or ash[0] == want_e) and ash[2] * 4 == want_in);
        if (!ok) return error.LoraShape;
    } else {
        const ash = mlx.getShape(e.at);
        const ok = (ash.len == 2 and ash[0] == want_in) or
            (ash.len == 3 and (ash[0] == 1 or ash[0] == want_e) and ash[1] == want_in);
        if (!ok) return error.LoraShape;
    }
    slot.* = e;
}

/// Compute `y + delta(x)` in `y`'s dtype for one 2D projection (BF16 LoRA, Q8 LoRA, or dense delta).
/// Borrows `y` and `x`; returns a new handle. Skips the scale multiply when `entry.scale == 1.0`.
pub fn applyLinearDelta(y: mlx.mlx_array, x: mlx.mlx_array, entry: *const lora.Entry, s: mlx.mlx_stream) !mlx.mlx_array {
    if (entry.scale == 0.0) {
        var copy = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&copy, y));
        return copy;
    }
    var delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(delta);
    if (entry.delta_q.isSet()) {
        try mlx.check(mlx.mlx_quantized_matmul(
            &delta,
            x,
            entry.delta_q.w,
            entry.delta_q.s,
            entry.delta_q.b,
            true,
            mlx.mlx_optional_int.some(@intCast(entry.delta_q.group_size)),
            mlx.mlx_optional_int.some(@intCast(entry.delta_q.bits)),
            "affine",
            s,
        ));
    } else if (entry.delta_w.ctx != null) {
        const axes = [_]c_int{ 1, 0 };
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose_axes(&wt, entry.delta_w, &axes, 2, s));
        try mlx.check(mlx.mlx_matmul(&delta, x, wt, s));
    } else {
        var xa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xa);
        if (entry.qa.isSet()) {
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
        } else {
            try mlx.check(mlx.mlx_matmul(&xa, x, entry.at, s));
        }
        if (entry.qb.isSet()) {
            try mlx.check(mlx.mlx_quantized_matmul(
                &delta,
                xa,
                entry.qb.w,
                entry.qb.s,
                entry.qb.b,
                true,
                mlx.mlx_optional_int.some(@intCast(entry.qb.group_size)),
                mlx.mlx_optional_int.some(@intCast(entry.qb.bits)),
                "affine",
                s,
            ));
        } else {
            try mlx.check(mlx.mlx_matmul(&delta, xa, entry.bt, s));
        }
    }
    const y_dt = mlx.mlx_array_dtype(y);
    if (mlx.mlx_array_dtype(delta) != y_dt) {
        var cast = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&cast, delta, y_dt, s));
        _ = mlx.mlx_array_free(delta);
        delta = cast;
    }
    if (entry.scale != 1.0) {
        const sc = try array.scalarOf(entry.scale, y_dt, s);
        defer _ = mlx.mlx_array_free(sc);
        var scaled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&scaled, delta, sc, s));
        _ = mlx.mlx_array_free(delta);
        delta = scaled;
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, y, delta, s));
    return out;
}

/// Replace `y.*` in place with `y.* + delta(x)` when `maybe_entry` is non-null.
pub inline fn addLinearDelta(y: *mlx.mlx_array, x: mlx.mlx_array, maybe_entry: ?*const lora.Entry, s: mlx.mlx_stream) !void {
    const e = maybe_entry orelse return;
    const next = try applyLinearDelta(y.*, x, e, s);
    _ = mlx.mlx_array_free(y.*);
    y.* = next;
}
