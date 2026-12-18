//! Decision scoring on the resident trunk (`/v1/decisions` and `/v1/systemone` on a chat model): a prefix every prompt
//! of a pass shares is looked up in and committed to the model's `HotPrefixCache`, held locally as a refcount-shared
//! `BaseState` across waves, and each prompt's suffix runs from it, many in one batched forward whose head reads only
//! the candidate label rows. The branches' caches live for one wave and never reach the prefix cache. A prefix with
//! images splices their rows during prefill, keeps its M-RoPE table for the pass, and is keyed per image set by
//! `MediaSpan`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const media_progress = @import("../../sdk/media/progress.zig");
const KVQuantConfig = @import("../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig;
const MediaSpan = @import("../../sdk/kv/media_span.zig").MediaSpan;
const kv_mod = @import("../../engines/mlx/kv/cache.zig");
const prefix_cache_mod = @import("../../engines/mlx/cache/prefix_cache.zig");
const HotPrefixCache = prefix_cache_mod.HotPrefixCache;
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const SSMCacheEntry = @import("../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const SSMCacheEntrySnapshot = @import("../../engines/mlx/ssm/entry.zig").SSMCacheEntrySnapshot;
const ssmSnapshot = @import("../../engines/mlx/ssm/entry.zig").ssmSnapshot;
const ssmSnapshotDeinit = @import("../../engines/mlx/ssm/entry.zig").ssmSnapshotDeinit;
const ssmFreeSpecCapture = @import("../../engines/mlx/ssm/entry.zig").ssmFreeSpecCapture;
const nextSsmMemberGen = @import("../../engines/mlx/ssm/group.zig").nextSsmMemberGen;
const checkpoint = @import("../../engines/mlx/ssm/checkpoint.zig");
const qsa_checkpoint = @import("qsa/checkpoint.zig");
const ssmFreeQsaState = @import("qsa/history.zig").ssmFreeQsaState;
const MAX_BATCH_ROWS = @import("../../engines/mlx/batched/layered.zig").MAX_BATCH_ROWS;
const Trunk = @import("trunk.zig").Trunk;

const KVCache = kv_mod.KVCache;
const KVCacheSnapshot = kv_mod.KVCacheSnapshot;
const SSMCheckpoint = checkpoint.SSMCheckpoint;

/// The shortest prefix worth caching.
pub const MIN_CACHED_PREFIX: usize = 16;
/// Fair-eviction workload bucket for decision prefixes inside the shared `HotPrefixCache`.
pub const DECISION_CACHE_KEY: u64 = std.hash.Wyhash.hash(0, "mlx-serve:decision");
/// Maximum stride checkpoints retained on a single committed decision prefix.
const MAX_PREFIX_CHECKPOINTS: usize = 16;
/// One prompt forward's width when a prefix, or a suffix's lead, is prefilled alone.
pub const PREFILL_CHUNK: usize = 2048;
/// A batched forward's bounds, the engine's batched prefill's (`batched/prefill_rows.zig`): each row brings at most
/// `ROW_MAX_TAIL` tokens (a longer suffix prefills its lead alone first) and a wave at most `WAVE_MAX_TOKENS`.
pub const ROW_MAX_TAIL: usize = 2048;
pub const WAVE_MAX_TOKENS: usize = 8192;
pub const WAVE_MAX_ROWS: usize = MAX_BATCH_ROWS;

/// Self-contained prefix state for one pass's waves: refcount-shared MLX handles (`KVCacheSnapshot` + `SSMCheckpoint`,
/// zero GPU copies) so chat evictions during `genYield()` between waves can never dangle pointers or free backing
/// buffers still needed by later waves. `mrope_pos` borrows the caller's table for the duration of `score`.
const BaseState = struct {
    len: usize,
    kv: KVCacheSnapshot,
    ssm: SSMCheckpoint,
    mrope_pos: ?[]const i32 = null,
    mrope_delta: i32 = 0,

    fn deinit(self: *BaseState, a: std.mem.Allocator) void {
        self.kv.deinit();
        self.ssm.deinit(a);
    }
};

/// Scores the next token of every prompt `prefix ++ suffixes[i]` at `cand_ids`: `out[i * K + j]` is prompt i's logit
/// for `cand_ids[j]`. A prefix (at least `MIN_CACHED_PREFIX` tokens) is looked up in and committed to `prefix_cache`;
/// with none, the longest cached prefix every suffix begins with (leaving at least one token in each) serves them, and
/// nothing new is committed. A prefix with images (`media.len > 0`) brings their rows `vision_emb`, one per image token
/// in it, and its M-RoPE table `[3 × prefix.len]`. Returns the prefix tokens read from cache instead of prefilled.
pub fn score(
    t: *Trunk,
    prefix_cache: ?*HotPrefixCache,
    ssm_checkpoint_stride: u32,
    prefix: []const u32,
    suffixes: []const []const u32,
    cand_ids: []const u32,
    out: []f32,
    vision_emb: mlx.mlx_array,
    mrope_pos: ?[]const i32,
    mrope_delta: i32,
    media: []const MediaSpan,
) !u64 {
    // The QSA pooled-key rope cache keys M-RoPE tables by address; clear it on exit so a later request's table
    // allocated at the same address cannot alias this pass's table.
    defer if (mrope_pos != null) t.resetQsaPooledRope();

    const k = cand_ids.len;
    if (suffixes.len == 0 or k == 0 or out.len != suffixes.len * k) return error.DecisionShape;
    if (prefix.len > 0 and prefix.len < MIN_CACHED_PREFIX) return error.DecisionShape;
    for (suffixes) |s| if (s.len == 0) return error.DecisionShape;
    const cfg = &t.config;
    if (media.len > 0) {
        const pos = mrope_pos orelse return error.DecisionShape;
        if (prefix.len == 0 or vision_emb.ctx == null or pos.len != 3 * prefix.len) return error.DecisionShape;
        const sh = mlx.getShape(vision_emb);
        if (sh.len != 3 or @as(usize, @intCast(sh[1])) != std.mem.countScalar(u32, prefix, cfg.image_token_id)) return error.DecisionShape;
    }

    const a = t.allocator;
    var base: ?BaseState = null;
    defer if (base) |*b| b.deinit(a);
    var cached: usize = 0;
    // Tokens of each suffix a cached prefix found for the suffixes themselves already covers.
    var skip: usize = 0;

    if (prefix.len > 0) {
        const res = try preparePrefix(t, prefix_cache, ssm_checkpoint_stride, prefix, vision_emb, mrope_pos, mrope_delta, media);
        base = res.base;
        cached = res.cached;
    } else if (prefix_cache) |hc| {
        const common = commonPrefixCapped(suffixes);
        if (common.len > 0) {
            const layers: u32 = @intCast(cfg.num_hidden_layers);
            var kv = try KVCache.initWithConfig(a, layers, KVQuantConfig.dense);
            defer kv.deinit();
            const ssm = try freshEntries(a, layers);
            defer freeEntries(t, ssm);
            var offset: usize = 0;
            const lookup = hc.lookupAndRestorePrefix(&kv, &offset, ssm, t.s, common, false, &.{}) catch |err| blk: {
                log.warn("[decision] hot-cache lookup failed: {s} — cold scoring\n", .{@errorName(err)});
                break :blk prefix_cache_mod.LookupResult{ .matched = 0, .full_match = false };
            };
            if (lookup.matched > 0) {
                base = try shareBaseState(a, &kv, ssm, lookup.matched, null, 0);
                skip = lookup.matched;
                cached = lookup.matched;
            }
        }
    }

    const base_ptr: ?*const BaseState = if (base) |*b| b else null;
    const tails = try a.alloc(usize, suffixes.len);
    defer a.free(tails);
    for (suffixes, tails) |s, *tl| tl.* = @min(s.len - skip, ROW_MAX_TAIL);
    var waves = WaveIter{ .tails = tails };
    while (waves.next()) |w| {
        try runWave(t, base_ptr, skip, suffixes[w.start..w.end], cand_ids, out[w.start * k .. w.end * k]);
        // Chat gets its turn between waves, as between a media job's steps.
        if (media_progress.genYield().*) |y| y.step(y.ctx);
    }
    return cached;
}

/// Restores `prefix` from `prefix_cache` when possible, prefills any missing tail (capturing stride checkpoints and
/// committing to `prefix_cache`), and returns a self-contained refcount-shared `BaseState` plus cached token count.
fn preparePrefix(
    t: *Trunk,
    prefix_cache: ?*HotPrefixCache,
    ssm_checkpoint_stride: u32,
    prefix: []const u32,
    vision_emb: mlx.mlx_array,
    mrope_pos: ?[]const i32,
    mrope_delta: i32,
    media: []const MediaSpan,
) !struct { base: BaseState, cached: usize } {
    const a = t.allocator;
    const layers: u32 = @intCast(t.config.num_hidden_layers);
    var kv = try KVCache.initWithConfig(a, layers, KVQuantConfig.dense);
    defer kv.deinit();
    const ssm = try freshEntries(a, layers);
    defer freeEntries(t, ssm);

    var offset: usize = 0;
    if (prefix_cache) |hc| {
        const lookup = hc.lookupAndRestorePrefix(&kv, &offset, ssm, t.s, prefix, false, media) catch |err| blk: {
            log.warn("[decision] hot-cache lookup failed: {s} — cold prefill\n", .{@errorName(err)});
            break :blk prefix_cache_mod.LookupResult{ .matched = 0, .full_match = false };
        };
        if (lookup.matched == prefix.len) {
            return .{
                .base = try shareBaseState(a, &kv, ssm, prefix.len, mrope_pos, mrope_delta),
                .cached = prefix.len,
            };
        }
    }
    const cached = offset;
    kv.reserve_tokens = prefix.len;
    var ctx: ForwardCtx = .{
        .cache = &kv,
        .moe_seq_offset = &offset,
        .ssm_entries = ssm,
        .capture_hidden = null,
        .vision_embeddings = null,
    };
    if (media.len > 0) {
        ctx.vision_embeddings = vision_emb;
        ctx.vision_splice_offset = std.mem.countScalar(u32, prefix[0..offset], t.config.image_token_id);
        ctx.mrope_pos = mrope_pos;
        ctx.mrope_total = prefix.len;
        ctx.mrope_delta = mrope_delta;
    }

    if (prefix_cache) |hc| {
        const cp_alloc = hc.allocator;
        const stride: usize = if (ssm_checkpoint_stride > 0) @intCast(ssm_checkpoint_stride) else 0;
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        errdefer {
            for (cps.items) |*cp| cp.deinit(cp_alloc);
            cps.deinit(cp_alloc);
        }
        try forwardPrefixWithCheckpoints(t, &ctx, prefix, stride, cp_alloc, &cps);
        const final_cp = try checkpoint.captureSsmCheckpoint(cp_alloc, ssm, prefix.len, t.s);
        checkpoint.fileCheckpoint(cp_alloc, &cps, final_cp, MAX_PREFIX_CHECKPOINTS, .min_span, 2) catch |err| {
            var tmp = final_cp;
            tmp.deinit(cp_alloc);
            return err;
        };
        try qsa_checkpoint.attachQsaHistoryOnHandoff(cps.items, ssm, t.s);

        var base = try shareCheckpointAsBaseState(a, &kv, &cps.items[cps.items.len - 1], prefix.len, mrope_pos, mrope_delta);
        errdefer base.deinit(a);

        const owned_cps = try cps.toOwnedSlice(cp_alloc);
        _ = hc.commitWithMediaState(&kv, prefix, false, media, DECISION_CACHE_KEY, owned_cps, null, null, prefix.len, null) catch |err| {
            log.warn("[decision] hot-cache commit failed: {s}\n", .{@errorName(err)});
        };
        return .{ .base = base, .cached = cached };
    }

    try forwardAlone(t, &ctx, prefix[offset..], true);
    var cps = [1]SSMCheckpoint{try checkpoint.captureSsmCheckpoint(a, ssm, prefix.len, t.s)};
    errdefer cps[0].deinit(a);
    try qsa_checkpoint.attachQsaHistoryOnHandoff(&cps, ssm, t.s);
    const kv_snap = try kv.snapshot();
    return .{
        .base = .{
            .len = prefix.len,
            .kv = kv_snap,
            .ssm = cps[0],
            .mrope_pos = mrope_pos,
            .mrope_delta = mrope_delta,
        },
        .cached = cached,
    };
}

/// Prefills `prefix[ctx.moe_seq_offset.* .. prefix.len]` in `PREFILL_CHUNK` pieces, splitting at `stride` boundaries
/// and filing stride SSM checkpoints below `prefix.len` so later partial prefixes can restore mid-sequence.
fn forwardPrefixWithCheckpoints(
    t: *Trunk,
    ctx: *ForwardCtx,
    prefix: []const u32,
    stride: usize,
    cp_alloc: std.mem.Allocator,
    cps: *std.ArrayList(SSMCheckpoint),
) !void {
    ctx.skip_lm_head = true;
    defer ctx.skip_lm_head = false;
    var at = ctx.moe_seq_offset.*;
    while (at < prefix.len) {
        var len = @min(PREFILL_CHUNK, prefix.len - at);
        if (stride > 0) {
            const next_stride = ((at / stride) + 1) * stride;
            len = @min(len, next_stride - at);
        }
        const piece = prefix[at..][0..len];
        const arr = tokenRow(piece);
        defer _ = mlx.mlx_array_free(arr);
        const mixed = try t.forwardQwen4With(ctx, arr);
        _ = mlx.mlx_array_free(mixed);
        try evalState(ctx.cache, ctx.ssm_entries.?);
        if (ctx.vision_embeddings != null) ctx.vision_splice_offset += std.mem.countScalar(u32, piece, t.config.image_token_id);
        at += len;
        if (stride > 0 and at < prefix.len and at % stride == 0) {
            const cp = try checkpoint.captureSsmCheckpoint(cp_alloc, ctx.ssm_entries.?, at, t.s);
            checkpoint.fileCheckpoint(cp_alloc, cps, cp, MAX_PREFIX_CHECKPOINTS, .min_span, 2) catch |err| {
                var tmp = cp;
                tmp.deinit(cp_alloc);
                return err;
            };
        }
        if (at < prefix.len) if (media_progress.genYield().*) |y| y.step(y.ctx);
    }
}

/// Builds a `BaseState` by refcount-sharing the live `kv` and `ssm` handles (zero GPU copies).
fn shareBaseState(a: std.mem.Allocator, kv: *const KVCache, ssm: []const SSMCacheEntry, len: usize, mrope_pos: ?[]const i32, mrope_delta: i32) !BaseState {
    var kv_snap = try kv.snapshot();
    errdefer kv_snap.deinit();
    const layers = try a.alloc(SSMCacheEntrySnapshot, ssm.len);
    errdefer a.free(layers);
    for (ssm, layers) |*src, *dst| dst.* = ssmSnapshot(src);
    return .{
        .len = len,
        .kv = kv_snap,
        .ssm = .{ .pos = len, .layers = layers },
        .mrope_pos = mrope_pos,
        .mrope_delta = mrope_delta,
    };
}

/// Builds a `BaseState` by refcount-sharing `kv` and an already-normalized `SSMCheckpoint` (zero GPU copies).
fn shareCheckpointAsBaseState(a: std.mem.Allocator, kv: *const KVCache, src: *const SSMCheckpoint, len: usize, mrope_pos: ?[]const i32, mrope_delta: i32) !BaseState {
    var kv_snap = try kv.snapshot();
    errdefer kv_snap.deinit();
    const ssm = try shareCheckpoint(a, src);
    return .{
        .len = len,
        .kv = kv_snap,
        .ssm = ssm,
        .mrope_pos = mrope_pos,
        .mrope_delta = mrope_delta,
    };
}

/// Refcount-shares every array handle of `src` into a fresh `SSMCheckpoint` owned by `a` (zero GPU copies).
fn shareCheckpoint(a: std.mem.Allocator, src: *const SSMCheckpoint) !SSMCheckpoint {
    const layers = try a.alloc(SSMCacheEntrySnapshot, src.layers.len);
    var built: usize = 0;
    errdefer {
        for (layers[0..built]) |*l| ssmSnapshotDeinit(l);
        a.free(layers);
    }
    for (src.layers, layers, 0..) |*s_l, *d_l, i| {
        d_l.* = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = s_l.initialized,
            .qsa_ratio = s_l.qsa_ratio,
            .qsa_rows = s_l.qsa_rows,
            .ple_prev = s_l.ple_prev,
            .ple_prev_valid = s_l.ple_prev_valid,
        };
        built = i + 1;
        if (s_l.conv_state.ctx != null) try mlx.check(mlx.mlx_array_set(&d_l.conv_state, s_l.conv_state));
        if (s_l.ssm_state.ctx != null) try mlx.check(mlx.mlx_array_set(&d_l.ssm_state, s_l.ssm_state));
        if (s_l.aux_state.ctx != null) {
            d_l.aux_state = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&d_l.aux_state, s_l.aux_state));
        }
        if (s_l.qsa_pooled.ctx != null) {
            d_l.qsa_pooled = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&d_l.qsa_pooled, s_l.qsa_pooled));
        }
    }
    return .{ .pos = src.pos, .layers = layers };
}

/// Longest common leading slice of `rows`, capped at `min(r.len) -| 1` so every row keeps at least one token past it.
fn commonPrefixCapped(rows: []const []const u32) []const u32 {
    if (rows.len == 0) return &.{};
    var cap = rows[0].len -| 1;
    for (rows[1..]) |r| cap = @min(cap, r.len -| 1);
    if (cap == 0) return &.{};
    var n = cap;
    for (rows[1..]) |r| {
        const diff = std.mem.indexOfDiff(u32, rows[0][0..n], r[0..n]) orelse continue;
        n = diff;
        if (n == 0) return &.{};
    }
    return rows[0][0..n];
}

/// `kv` and `ssm` stand where `base` does: its KV shared by refcount, its key history a view of its bank.
fn restoreInto(t: *Trunk, kv: *KVCache, ssm: []SSMCacheEntry, base: *const BaseState) !void {
    try kv.restore(&base.kv);
    try checkpoint.restoreSsmCheckpoint(ssm, &base.ssm);
    try qsa_checkpoint.applyQsaHistoryAt(ssm, &base.ssm, base.len, t.s, false);
}

/// `ids` forwarded through `ctx` in `PREFILL_CHUNK` pieces with no head, each piece's state evaluated before the next.
/// `yields` gives chat its turn between pieces (a long prefix runs for seconds).
fn forwardAlone(t: *Trunk, ctx: *ForwardCtx, ids: []const u32, yields: bool) !void {
    ctx.skip_lm_head = true;
    defer ctx.skip_lm_head = false;
    var at: usize = 0;
    while (at < ids.len) {
        const len = @min(PREFILL_CHUNK, ids.len - at);
        const piece = ids[at..][0..len];
        const arr = tokenRow(piece);
        defer _ = mlx.mlx_array_free(arr);
        const mixed = try t.forwardQwen4With(ctx, arr);
        _ = mlx.mlx_array_free(mixed);
        try evalState(ctx.cache, ctx.ssm_entries.?);
        // The next piece's image tokens take the rows after this piece's.
        if (ctx.vision_embeddings != null) ctx.vision_splice_offset += std.mem.countScalar(u32, piece, t.config.image_token_id);
        at += len;
        if (yields and at < ids.len) if (media_progress.genYield().*) |y| y.step(y.ctx);
    }
}

/// `ids` as the `[1, len]` int32 row the trunk embeds (a copy).
fn tokenRow(ids: []const u32) mlx.mlx_array {
    return mlx.mlx_array_new_data(@ptrCast(ids.ptr), &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32);
}

/// One sync for the KV and recurrent state a prefill left: the next piece starts from evaluated buffers.
fn evalState(kv: *const KVCache, ssm: []const SSMCacheEntry) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (kv.entries) |e| if (e.initialized) {
        inline for (.{ e.keys, e.values }) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_vector_array_append_value(vec, arr);
        };
    };
    for (ssm) |e| inline for (.{ e.conv_state, e.ssm_state, e.aux_state, e.qsa_pooled }) |arr| if (arr.ctx != null) {
        _ = mlx.mlx_vector_array_append_value(vec, arr);
    };
    try mlx.check(mlx.mlx_eval(vec));
}

fn freshEntries(a: std.mem.Allocator, layers: u32) ![]SSMCacheEntry {
    const ssm = try a.alloc(SSMCacheEntry, layers);
    const gen = nextSsmMemberGen();
    for (ssm) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false, .member_gen = gen };
    return ssm;
}

fn freeEntries(t: *Trunk, ssm: []SSMCacheEntry) void {
    t.ssmGroupDrop(ssm);
    for (ssm) |*e| {
        ssmFreeSpecCapture(e);
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeQsaState(e);
    }
    t.allocator.free(ssm);
}

/// One prompt of a wave: its own caches, from the prefix's `BaseState` when there is one. Its KV reads the prefix in
/// place (a read-only split segment from the first row on) and keeps only its own rows.
const Branch = struct {
    kv: KVCache,
    ssm: []SSMCacheEntry,
    offset: usize,
    ctx: ForwardCtx = undefined,

    fn init(t: *Trunk, base: ?*const BaseState) !Branch {
        const a = t.allocator;
        const layers: u32 = @intCast(t.config.num_hidden_layers);
        var kv = try KVCache.initWithConfig(a, layers, KVQuantConfig.dense);
        errdefer kv.deinit();
        kv.split_prefix_enabled = true;
        kv.min_split_prefix = 1;
        const ssm = try freshEntries(a, layers);
        errdefer freeEntries(t, ssm);
        if (base) |b| try restoreInto(t, &kv, ssm, b);
        return .{ .kv = kv, .ssm = ssm, .offset = if (base) |b| b.len else 0 };
    }

    fn deinit(b: *Branch, t: *Trunk) void {
        freeEntries(t, b.ssm);
        b.kv.deinit();
    }
};

/// `rows` past their first `skip` tokens, from `base`, in one batched forward (each lead past `ROW_MAX_TAIL`
/// prefilled alone first), their candidate logits read in one sync. Past a prefix with images, a row's positions
/// follow its table's delta, and its pooled QSA keys over the prefix the table itself.
fn runWave(t: *Trunk, base: ?*const BaseState, skip: usize, rows: []const []const u32, cand_ids: []const u32, out: []f32) !void {
    const n = rows.len;
    const branches = try t.allocator.alloc(Branch, n);
    defer t.allocator.free(branches);
    var made: usize = 0;
    defer for (branches[0..made]) |*b| b.deinit(t);
    for (branches) |*b| {
        b.* = try Branch.init(t, base);
        made += 1;
        b.ctx = .{ .cache = &b.kv, .moe_seq_offset = &b.offset, .ssm_entries = b.ssm, .capture_hidden = null, .vision_embeddings = null };
        if (base) |bs| if (bs.mrope_pos) |p| {
            b.ctx.mrope_pos = p;
            b.ctx.mrope_total = bs.len;
            b.ctx.mrope_delta = bs.mrope_delta;
        };
    }
    var toks: [WAVE_MAX_ROWS]mlx.mlx_array = undefined;
    var ptrs: [WAVE_MAX_ROWS]*ForwardCtx = undefined;
    var built: usize = 0;
    defer for (toks[0..built]) |x| {
        _ = mlx.mlx_array_free(x);
    };
    for (rows, branches, 0..) |row, *b, i| {
        const tail_at = row.len - @min(row.len - skip, ROW_MAX_TAIL);
        try forwardAlone(t, &b.ctx, row[skip..tail_at], false);
        toks[i] = tokenRow(row[tail_at..]);
        built += 1;
        ptrs[i] = &b.ctx;
    }
    const logits = try t.forwardQwen4PrefillRowsLogits(toks[0..n], ptrs[0..n], cand_ids);
    defer _ = mlx.mlx_array_free(logits);
    var f32s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32s);
    try mlx.check(mlx.mlx_astype(&f32s, logits, .float32, t.s));
    try mlx.check(mlx.mlx_array_eval(f32s));
    const data = mlx.mlx_array_data_float32(f32s) orelse return error.DecisionLogitsUnreadable;
    @memcpy(out, data[0..out.len]);
}

/// The waves of rows whose tails are `tails`, in order: each at most `WAVE_MAX_ROWS` rows and `WAVE_MAX_TOKENS` tokens
/// (a row alone may carry up to `ROW_MAX_TAIL`, which the tails already respect).
const WaveIter = struct {
    tails: []const usize,
    at: usize = 0,

    const Wave = struct { start: usize, end: usize };

    fn next(self: *WaveIter) ?Wave {
        if (self.at >= self.tails.len) return null;
        const start = self.at;
        var tokens: usize = 0;
        while (self.at < self.tails.len and self.at - start < WAVE_MAX_ROWS) : (self.at += 1) {
            if (self.at > start and tokens + self.tails[self.at] > WAVE_MAX_TOKENS) break;
            tokens += self.tails[self.at];
        }
        return .{ .start = start, .end = self.at };
    }
};

// ── tests ──

const testing = std.testing;

fn testFillDenseKV(kv: *KVCache, s: mlx.mlx_stream, layers: usize, seq_len: usize) !void {
    const sh = [_]c_int{ 1, 1, @intCast(seq_len), 4 };
    for (0..layers) |l| {
        var k = mlx.mlx_array_new();
        var v = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&k, &sh, 4, .float32, s));
        try mlx.check(mlx.mlx_ones(&v, &sh, 4, .float32, s));
        _ = mlx.mlx_array_eval(k);
        _ = mlx.mlx_array_eval(v);
        kv.entries[l].keys = k;
        kv.entries[l].values = v;
        kv.entries[l].initialized = true;
    }
    kv.step = seq_len;
}

fn testBuildSsm(a: std.mem.Allocator, s: mlx.mlx_stream, val: f32) ![]SSMCacheEntry {
    const ssm = try freshEntries(a, 2);
    errdefer {
        for (ssm) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        }
        a.free(ssm);
    }
    var conv = mlx.mlx_array_new();
    var state = mlx.mlx_array_new();
    const fill_v = mlx.mlx_array_new_float(val);
    defer _ = mlx.mlx_array_free(fill_v);
    try mlx.check(mlx.mlx_full(&conv, &[_]c_int{ 1, 2, 4 }, 3, fill_v, .float32, s));
    try mlx.check(mlx.mlx_full(&state, &[_]c_int{ 1, 1, 2, 2 }, 4, fill_v, .float32, s));
    _ = mlx.mlx_array_eval(conv);
    _ = mlx.mlx_array_eval(state);
    _ = mlx.mlx_array_free(ssm[0].conv_state);
    _ = mlx.mlx_array_free(ssm[0].ssm_state);
    ssm[0].conv_state = conv;
    ssm[0].ssm_state = state;
    ssm[0].initialized = true;
    ssm[1].initialized = true;
    return ssm;
}

fn testFreeSsm(a: std.mem.Allocator, ssm: []SSMCacheEntry) void {
    for (ssm) |*e| {
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeQsaState(e);
    }
    a.free(ssm);
}

test "qwen4 decision waves: rows split at 64 rows or 8192 tokens, in order, every row in exactly one wave" {
    var short: [130]usize = @splat(40);
    var it = WaveIter{ .tails = &short };
    try testing.expectEqual(WaveIter.Wave{ .start = 0, .end = 64 }, it.next().?);
    try testing.expectEqual(WaveIter.Wave{ .start = 64, .end = 128 }, it.next().?);
    try testing.expectEqual(WaveIter.Wave{ .start = 128, .end = 130 }, it.next().?);
    try testing.expect(it.next() == null);

    // Long tails close a wave on tokens: 4 x 2048 fill one, the fifth starts the next.
    const long = [_]usize{ 2048, 2048, 2048, 2048, 2048, 100 };
    it = .{ .tails = &long };
    try testing.expectEqual(WaveIter.Wave{ .start = 0, .end = 4 }, it.next().?);
    try testing.expectEqual(WaveIter.Wave{ .start = 4, .end = 6 }, it.next().?);
    try testing.expect(it.next() == null);
}

test "qwen4 decision commonPrefixCapped: every row keeps at least one token past the match" {
    const a = [_]u32{ 1, 2, 3, 4, 5 };
    const b = [_]u32{ 1, 2, 3, 4, 6, 7 };
    const c = [_]u32{ 1, 2, 3, 4 };
    const d = [_]u32{ 9, 2, 3, 4 };
    const one = [_]u32{1};

    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, commonPrefixCapped(&.{ &a, &b }));
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, commonPrefixCapped(&.{ &a, &c }));
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, commonPrefixCapped(&.{&a}));
    try testing.expectEqual(@as(usize, 0), commonPrefixCapped(&.{ &a, &d }).len);
    try testing.expectEqual(@as(usize, 0), commonPrefixCapped(&.{&one}).len);
    try testing.expectEqual(@as(usize, 0), commonPrefixCapped(&.{}).len);
}

test "qwen4 decision HotPrefixCache: exact hit, partial extension, billing and BaseState survival across eviction" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();

    var hc = HotPrefixCache.initWithMem(a, 4, 0);
    defer hc.deinit();
    try testing.expectEqual(@as(u64, 0), hc.residentBytes());

    const pfx = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    const ext = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 };

    // Cold commit of `pfx` under DECISION_CACHE_KEY bills into `hc.residentBytes()`.
    {
        var kv = try KVCache.initWithConfig(a, 2, KVQuantConfig.dense);
        defer kv.deinit();
        try testFillDenseKV(&kv, s, 2, pfx.len);
        const ssm = try testBuildSsm(a, s, 7.5);
        defer testFreeSsm(a, ssm);
        const cps = try a.alloc(SSMCheckpoint, 1);
        cps[0] = try checkpoint.captureSsmCheckpoint(a, ssm, pfx.len, s);
        const st = try hc.commitWithMediaState(&kv, &pfx, false, &.{}, DECISION_CACHE_KEY, cps, null, null, pfx.len, null);
        try testing.expectEqual(prefix_cache_mod.CommitStatus{ .ok = pfx.len }, st);
    }
    try testing.expect(hc.residentBytes() > 0);

    // Exact lookup restores all 8 tokens, and a BaseState built from it survives full cache eviction.
    var base: BaseState = undefined;
    {
        var kv = try KVCache.initWithConfig(a, 2, KVQuantConfig.dense);
        defer kv.deinit();
        const ssm = try freshEntries(a, 2);
        defer testFreeSsm(a, ssm);
        var off: usize = 0;
        const hit = try hc.lookupAndRestorePrefix(&kv, &off, ssm, s, &pfx, false, &.{});
        try testing.expectEqual(pfx.len, hit.matched);
        try testing.expect(hit.full_match);
        base = try shareBaseState(a, &kv, ssm, hit.matched, null, 0);
    }
    defer base.deinit(a);

    // Partial extension matches the committed 8-token prefix.
    {
        var kv = try KVCache.initWithConfig(a, 2, KVQuantConfig.dense);
        defer kv.deinit();
        const ssm = try freshEntries(a, 2);
        defer testFreeSsm(a, ssm);
        var off: usize = 0;
        const part = try hc.lookupAndRestorePrefix(&kv, &off, ssm, s, &ext, false, &.{});
        try testing.expectEqual(pfx.len, part.matched);
        try testing.expect(!part.full_match);
    }

    // Evict everything from HotPrefixCache (simulating chat traffic during genYield); BaseState remains readable.
    hc.invalidateAll("test");
    try testing.expectEqual(@as(u64, 0), hc.residentBytes());
    try mlx.check(mlx.mlx_array_eval(base.ssm.layers[0].conv_state));
    const ptr = mlx.mlx_array_data_float32(base.ssm.layers[0].conv_state) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(f32, 7.5), ptr[0]);
}

test "qwen4 decision HotPrefixCache: MediaSpan isolates distinct equal-size images and allows text before image" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();

    const VS = 900;
    const IMG = 901;
    const VE = 902;
    const header = [_]u32{ 1, 2, 3 };
    const with_img = [_]u32{ 1, 2, 3, VS, IMG, IMG, VE, 7 };
    const media_a = [_]MediaSpan{.{ .start = 4, .key = 0xa1 }};
    const media_b = [_]MediaSpan{.{ .start = 4, .key = 0xb1 }};

    var hc = HotPrefixCache.initWithMem(a, 8, 0);
    defer hc.deinit();

    // Commit a text header before the image, plus two distinct image entries on the same token ids.
    for ([_]struct { toks: []const u32, m: []const MediaSpan, val: f32 }{
        .{ .toks = &header, .m = &.{}, .val = 1.0 },
        .{ .toks = &with_img, .m = &media_a, .val = 2.0 },
        .{ .toks = &with_img, .m = &media_b, .val = 3.0 },
    }) |entry| {
        var kv = try KVCache.initWithConfig(a, 2, KVQuantConfig.dense);
        defer kv.deinit();
        try testFillDenseKV(&kv, s, 2, entry.toks.len);
        const ssm = try testBuildSsm(a, s, entry.val);
        defer testFreeSsm(a, ssm);
        const cps = try a.alloc(SSMCheckpoint, 1);
        cps[0] = try checkpoint.captureSsmCheckpoint(a, ssm, entry.toks.len, s);
        _ = try hc.commitWithMediaState(&kv, entry.toks, false, entry.m, DECISION_CACHE_KEY, cps, null, null, entry.toks.len, null);
    }

    // Matching MediaSpan hits its own image entry.
    for ([_]struct { m: []const MediaSpan, want_len: usize, want_val: f32 }{
        .{ .m = &media_a, .want_len = with_img.len, .want_val = 2.0 },
        .{ .m = &media_b, .want_len = with_img.len, .want_val = 3.0 },
        // Unseen image falls back to the text header before the image, never reading image A or B.
        .{ .m = &.{.{ .start = 4, .key = 0xc1 }}, .want_len = header.len, .want_val = 1.0 },
        // Plain text lookup on the same ids also stops at the text header.
        .{ .m = &.{}, .want_len = header.len, .want_val = 1.0 },
    }) |c| {
        var kv = try KVCache.initWithConfig(a, 2, KVQuantConfig.dense);
        defer kv.deinit();
        const ssm = try freshEntries(a, 2);
        defer testFreeSsm(a, ssm);
        var off: usize = 0;
        const hit = try hc.lookupAndRestorePrefix(&kv, &off, ssm, s, &with_img, false, c.m);
        try testing.expectEqual(c.want_len, hit.matched);
        try mlx.check(mlx.mlx_array_eval(ssm[0].conv_state));
        const ptr = mlx.mlx_array_data_float32(ssm[0].conv_state) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(c.want_val, ptr[0]);
    }
}
