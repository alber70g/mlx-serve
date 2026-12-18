//! Decision loops (experimental): one or two bands of the trunk's middle layers run twice in a decision pass, the
//! second pass blended into the first with a damped step (`forward.zig` `forwardQwen4PrefillRowsLogitsWithLoop`). A
//! request's `loop_mode` or the process default names the arm as `mode[:key=value]...`; `adaptive=1` re-runs only the
//! rows whose top-2 option margin falls under `margin`.

const std = @import("std");

pub const DecisionLoopMode = enum {
    /// The band twice from the band-entry state; each pass's output blended `eta` of the way from its input.
    block_ode,
    /// Pass 1 kept whole, pass 2 blended `eta` of the way from it.
    block_cont,
    /// Each layer twice in place, pass 2 on pass 1's experts and weights.
    layer_frozen,
    /// Each layer twice in place, pass 2's MoE routed around pass 1's experts (16 distinct per token at top-8).
    layer_diverse,
    /// Attention once, the MoE twice: pass 2 routes around pass 1's experts (16 distinct per token at top-8).
    moe_diverse,
    /// `moe_diverse` with pass 2 routed as trained on the moved stream: it may pick pass 1's experts again.
    moe_free,
    /// QSA (full-attention) layers run `layer_frozen` twice in place; GDN (linear-attention) layers run `moe_diverse`
    /// with attention once and MoE twice.
    hybrid_qsa_moe,
};

/// The most bands one loop runs.
pub const MAX_BANDS: usize = 2;

pub const DecisionLoopConfig = struct {
    mode: DecisionLoopMode,
    band_start: usize = 16,
    band_end: usize = 24,
    /// A second band, at or past the first's end, run the same way after it.
    band2: ?Band = null,
    eta: f32 = 0.5,
    /// Where a band's exit lands between pass 1's output and the loop's: `(1 - beta) * h_p1 + beta * h_p2`.
    beta: f32 = 1.0,
    /// `block_ode` and `block_cont`: pass 2's MoE layers route around the experts pass 1 picked.
    diverse: bool = false,
    adaptive: bool = false,
    margin_threshold: f32 = 0.60,
    skip_shared_pass2: bool = false,

    /// The first band on a trunk of `n_layers` (`clampBand`).
    pub fn band(self: DecisionLoopConfig, n_layers: usize, ple_layer: ?usize) ?Band {
        return clampBand(.{ .start = self.band_start, .end = self.band_end }, n_layers, ple_layer);
    }

    /// Every band on a trunk of `n_layers` in order (`clampBand`), a band with no layer left dropped.
    pub fn bands(self: DecisionLoopConfig, n_layers: usize, ple_layer: ?usize) BandList {
        var list: BandList = .{};
        const wanted = [MAX_BANDS]?Band{ .{ .start = self.band_start, .end = self.band_end }, self.band2 };
        for (wanted) |w| {
            const b = clampBand(w orelse continue, n_layers, ple_layer) orelse continue;
            list.items[list.len] = b;
            list.len += 1;
        }
        return list;
    }
};

pub const Band = struct { start: usize, end: usize };

pub const BandList = struct {
    items: [MAX_BANDS]Band = undefined,
    len: usize = 0,

    pub fn slice(self: *const BandList) []const Band {
        return self.items[0..self.len];
    }
};

/// The layers `[start, end)` of `b` a trunk of `n_layers` runs: clamped to the trunk and started past the n-gram PLE
/// layer, whose token history a second pass would advance twice. Null when no layer is left.
fn clampBand(b: Band, n_layers: usize, ple_layer: ?usize) ?Band {
    var start = @min(b.start, n_layers);
    const end = @min(b.end, n_layers);
    if (ple_layer) |p| if (p >= start and p < end) {
        start = p + 1;
    };
    return if (start < end) .{ .start = start, .end = end } else null;
}

fn defaultEta(mode: DecisionLoopMode) f32 {
    return switch (mode) {
        .block_ode, .layer_frozen, .layer_diverse => 0.5,
        .block_cont => 0.35,
        .moe_diverse, .moe_free, .hybrid_qsa_moe => 0.30,
    };
}

/// `mode[:start=U][:end=U][:start2=U:end2=U][:bands=S..E[,S..E]][:eta=F][:beta=F][:diverse=0|1][:adaptive=0|1]
/// [:margin=F][:skip_shared=0|1]`; null for an empty spec, `off`, `none`, `0`, an unknown mode or key, `bands` beside
/// `start`, `end`, `start2` or `end2`, `start2` without `end2` or the reverse, a second band before the first's end,
/// `diverse` on a mode other than `block_ode` and `block_cont`, or a value out of range.
pub fn parse(spec: []const u8) ?DecisionLoopConfig {
    var parts = std.mem.splitScalar(u8, std.mem.trim(u8, spec, " \t\r\n"), ':');
    const mode = std.meta.stringToEnum(DecisionLoopMode, parts.first()) orelse return null;
    var cfg: DecisionLoopConfig = .{ .mode = mode, .eta = defaultEta(mode) };
    var start2: ?usize = null;
    var end2: ?usize = null;
    var saw_bands = false;
    var saw_start_end = false;
    while (parts.next()) |kv| {
        const eq = std.mem.indexOfScalar(u8, kv, '=') orelse return null;
        const key = kv[0..eq];
        const val = kv[eq + 1 ..];
        if (std.mem.eql(u8, key, "start")) {
            cfg.band_start = std.fmt.parseInt(usize, val, 10) catch return null;
            saw_start_end = true;
        } else if (std.mem.eql(u8, key, "end")) {
            cfg.band_end = std.fmt.parseInt(usize, val, 10) catch return null;
            saw_start_end = true;
        } else if (std.mem.eql(u8, key, "start2")) {
            start2 = std.fmt.parseInt(usize, val, 10) catch return null;
            saw_start_end = true;
        } else if (std.mem.eql(u8, key, "end2")) {
            end2 = std.fmt.parseInt(usize, val, 10) catch return null;
            saw_start_end = true;
        } else if (std.mem.eql(u8, key, "bands")) {
            var it = std.mem.splitScalar(u8, val, ',');
            const first = parseBand(it.first()) orelse return null;
            cfg.band_start = first.start;
            cfg.band_end = first.end;
            cfg.band2 = if (it.next()) |s| (parseBand(s) orelse return null) else null;
            if (it.next() != null) return null;
            saw_bands = true;
        } else if (std.mem.eql(u8, key, "eta")) {
            cfg.eta = std.fmt.parseFloat(f32, val) catch return null;
        } else if (std.mem.eql(u8, key, "beta")) {
            cfg.beta = std.fmt.parseFloat(f32, val) catch return null;
        } else if (std.mem.eql(u8, key, "diverse")) {
            if (mode != .block_ode and mode != .block_cont) return null;
            cfg.diverse = flag(val) orelse return null;
        } else if (std.mem.eql(u8, key, "margin")) {
            cfg.margin_threshold = std.fmt.parseFloat(f32, val) catch return null;
        } else if (std.mem.eql(u8, key, "adaptive")) {
            cfg.adaptive = flag(val) orelse return null;
        } else if (std.mem.eql(u8, key, "skip_shared")) {
            cfg.skip_shared_pass2 = flag(val) orelse return null;
        } else return null;
    }
    if (saw_bands and saw_start_end) return null;
    if ((start2 == null) != (end2 == null)) return null;
    if (start2) |s| cfg.band2 = .{ .start = s, .end = end2.? };
    // The negated compares refuse NaN too.
    if (cfg.band_start >= cfg.band_end) return null;
    if (cfg.band2) |b2| if (!(b2.start < b2.end and b2.start >= cfg.band_end)) return null;
    if (!(cfg.eta > 0.0 and cfg.eta <= 1.0)) return null;
    if (!(cfg.beta > 0.0 and cfg.beta <= 1.0)) return null;
    if (!(cfg.margin_threshold > 0.0 and cfg.margin_threshold <= 1.0)) return null;
    return cfg;
}

/// `S..E` as a band, unchecked; null when either side is not an unsigned integer.
fn parseBand(s: []const u8) ?Band {
    const dots = std.mem.indexOf(u8, s, "..") orelse return null;
    return .{
        .start = std.fmt.parseInt(usize, s[0..dots], 10) catch return null,
        .end = std.fmt.parseInt(usize, s[dots + 2 ..], 10) catch return null,
    };
}

fn flag(v: []const u8) ?bool {
    if (std.mem.eql(u8, v, "1")) return true;
    if (std.mem.eql(u8, v, "0")) return false;
    return null;
}

/// `ln(e^x + e^y)` without overflow; -inf when both are.
fn logaddexp(x: f64, y: f64) f64 {
    const hi = @max(x, y);
    if (hi == -std.math.inf(f64)) return hi;
    return hi + std.math.log1p(@exp(-@abs(x - y)));
}

/// Whether a row's top-2 option probabilities lie less than `threshold` apart. A row read at `cand_ids` laid out as
/// a decision's codes are (`n` bare ids, then the same `n` codes after a space) scores each option over both its
/// tokens, or over the bare one alone where the code has no spaced token and repeats its bare id; any other row,
/// or one with no ids, scores each entry as an option.
pub fn needsAdaptiveLoop(logits_row: []const f32, cand_ids: ?[]const u32, threshold: f32) bool {
    const ids = cand_ids orelse &.{};
    const pairs: ?[]const u32 = if (ids.len == logits_row.len and ids.len >= 4 and ids.len % 2 == 0) ids else null;
    const n = if (pairs != null) logits_row.len / 2 else logits_row.len;
    if (n < 2) return false;
    var top1 = -std.math.inf(f64);
    var top2 = -std.math.inf(f64);
    for (0..n) |j| {
        const x = optionLogit(logits_row, pairs, j);
        if (x > top1) {
            top2 = top1;
            top1 = x;
        } else if (x > top2) top2 = x;
    }
    if (!std.math.isFinite(top1)) return false;
    var sum: f64 = 0;
    for (0..n) |j| sum += @exp(optionLogit(logits_row, pairs, j) - top1);
    const p1 = 1.0 / sum;
    const p2 = @exp(top2 - top1) / sum;
    return p1 - p2 < threshold;
}

/// Option `j`'s logit in `row`: entry `j` without `pairs`, else its bare and spaced entries together (`needsAdaptiveLoop`).
fn optionLogit(row: []const f32, pairs: ?[]const u32, j: usize) f64 {
    const ids = pairs orelse return row[j];
    const n = row.len / 2;
    return if (ids[n + j] == ids[j]) row[j] else logaddexp(row[j], row[n + j]);
}

// ── tests ──

const testing = std.testing;

test "decision loop parse: off, empty, unknown modes and keys are null; each mode takes its own default eta" {
    for ([_][]const u8{ "", "  ", "off", "none", "0", "damped", "block_ode:", "block_ode:depth=2", "block_ode:eta" }) |s|
        try testing.expect(parse(s) == null);
    const cases = [_]struct { s: []const u8, mode: DecisionLoopMode, eta: f32 }{
        .{ .s = "block_ode", .mode = .block_ode, .eta = 0.5 },
        .{ .s = " block_cont\n", .mode = .block_cont, .eta = 0.35 },
        .{ .s = "layer_frozen", .mode = .layer_frozen, .eta = 0.5 },
        .{ .s = "layer_diverse", .mode = .layer_diverse, .eta = 0.5 },
        .{ .s = "moe_diverse", .mode = .moe_diverse, .eta = 0.30 },
        .{ .s = "moe_free", .mode = .moe_free, .eta = 0.30 },
        .{ .s = "hybrid_qsa_moe", .mode = .hybrid_qsa_moe, .eta = 0.30 },
    };
    for (cases) |c| {
        const cfg = parse(c.s).?;
        try testing.expectEqual(c.mode, cfg.mode);
        try testing.expectEqual(c.eta, cfg.eta);
        try testing.expectEqual(@as(usize, 16), cfg.band_start);
        try testing.expectEqual(@as(usize, 24), cfg.band_end);
        try testing.expect(cfg.band2 == null);
        // Beta 1 is the loop's own exit: no pass-1 anchor.
        try testing.expectEqual(@as(f32, 1.0), cfg.beta);
        try testing.expect(!cfg.adaptive and !cfg.skip_shared_pass2 and !cfg.diverse);
        try testing.expectEqual(@as(f32, 0.60), cfg.margin_threshold);
    }
}

test "decision loop parse: overrides apply in any order, out-of-range values are refused" {
    const cfg = parse("moe_diverse:adaptive=1:end=20:start=12:eta=0.25:margin=0.4:skip_shared=1").?;
    try testing.expectEqual(DecisionLoopMode.moe_diverse, cfg.mode);
    try testing.expectEqual(@as(usize, 12), cfg.band_start);
    try testing.expectEqual(@as(usize, 20), cfg.band_end);
    try testing.expectEqual(@as(f32, 0.25), cfg.eta);
    try testing.expectEqual(@as(f32, 0.4), cfg.margin_threshold);
    try testing.expect(cfg.adaptive and cfg.skip_shared_pass2);
    try testing.expectEqual(@as(f32, 1.0), parse("block_cont:eta=1").?.eta);
    const free = parse("moe_free:eta=0.50").?;
    try testing.expectEqual(DecisionLoopMode.moe_free, free.mode);
    try testing.expectEqual(@as(f32, 0.5), free.eta);
    const hybrid = parse("hybrid_qsa_moe:start=12:end=20:eta=0.25:beta=0.5:adaptive=1:skip_shared=1").?;
    try testing.expectEqual(DecisionLoopMode.hybrid_qsa_moe, hybrid.mode);
    try testing.expectEqual(@as(usize, 12), hybrid.band_start);
    try testing.expectEqual(@as(usize, 20), hybrid.band_end);
    try testing.expectEqual(@as(f32, 0.25), hybrid.eta);
    try testing.expectEqual(@as(f32, 0.5), hybrid.beta);
    try testing.expect(hybrid.adaptive and hybrid.skip_shared_pass2);
    for ([_][]const u8{
        "block_ode:start=24:end=24", "block_ode:start=30", "block_ode:eta=0",    "block_ode:eta=1.5",
        "block_ode:eta=nan",         "block_ode:margin=0", "block_ode:margin=2", "block_ode:adaptive=yes",
        "block_ode:skip_shared=2",   "block_ode:start=-1",
    }) |s| try testing.expect(parse(s) == null);
}

test "decision loop band: clamped to the trunk and started past the PLE layer, null when empty" {
    const cfg = parse("block_ode").?;
    try testing.expectEqual(Band{ .start = 16, .end = 24 }, cfg.band(40, 1).?);
    try testing.expectEqual(Band{ .start = 16, .end = 20 }, cfg.band(20, null).?);
    try testing.expect(cfg.band(16, null) == null);
    // A band over the PLE layer starts after it (Swift Qwen4: PLE at layer 1).
    try testing.expectEqual(Band{ .start = 2, .end = 8 }, parse("block_ode:start=0:end=8").?.band(40, 1).?);
    try testing.expectEqual(Band{ .start = 2, .end = 8 }, parse("block_ode:start=1:end=8").?.band(40, 1).?);
    try testing.expect(parse("block_ode:start=1:end=2").?.band(40, 1) == null);
}

test "decision loop parse: a second band by bands= or start2/end2, at or past the first's end; the two forms never mix" {
    const one = parse("block_ode:bands=12..20").?;
    try testing.expectEqual(@as(usize, 12), one.band_start);
    try testing.expectEqual(@as(usize, 20), one.band_end);
    try testing.expect(one.band2 == null);
    const two = parse("block_cont:bands=0..2,3..4").?;
    try testing.expectEqual(@as(usize, 0), two.band_start);
    try testing.expectEqual(@as(usize, 2), two.band_end);
    try testing.expectEqual(Band{ .start = 3, .end = 4 }, two.band2.?);
    // Adjacent bands are apart: the second starts where the first ends.
    const adjacent = parse("layer_frozen:start2=24:end2=32").?;
    try testing.expectEqual(@as(usize, 16), adjacent.band_start);
    try testing.expectEqual(@as(usize, 24), adjacent.band_end);
    try testing.expectEqual(Band{ .start = 24, .end = 32 }, adjacent.band2.?);
    try testing.expectEqual(Band{ .start = 24, .end = 32 }, parse("layer_frozen:bands=16..24,24..32").?.band2.?);
    try testing.expectEqual(Band{ .start = 30, .end = 40 }, parse("moe_free:start=8:end=12:start2=30:end2=40").?.band2.?);
    // Malformed (no `..`, a side missing, a trailing comma, three bands); a band empty, overlapping the first or
    // before it; half a second band; the two forms mixed.
    const refused = [_][]const u8{
        "block_ode:bands=",               "block_ode:bands=8",          "block_ode:bands=0-2",
        "block_ode:bands=..8",            "block_ode:bands=8..",        "block_ode:bands=0..2,",
        "block_ode:bands=0..2,3..4,5..6", "block_ode:bands=2..2",       "block_ode:bands=0..2,3..3",
        "block_ode:bands=0..4,3..6",      "block_ode:bands=4..6,0..2",  "block_ode:start2=20:end2=28",
        "block_ode:start2=30:end2=30",    "block_ode:start2=24",        "block_ode:end2=32",
        "block_ode:bands=0..2:start=0",   "block_ode:end=8:bands=0..2", "block_ode:bands=0..2:start2=3:end2=4",
    };
    for (refused) |s| try testing.expect(parse(s) == null);
}

test "decision loop parse: beta in (0, 1] on every mode; diverse only on block_ode and block_cont" {
    try testing.expectEqual(@as(f32, 0.5), parse("moe_diverse:beta=0.5").?.beta);
    try testing.expectEqual(@as(f32, 0.25), parse("layer_diverse:beta=0.25").?.beta);
    try testing.expectEqual(@as(f32, 1.0), parse("block_ode:beta=1").?.beta);
    try testing.expect(parse("block_cont:diverse=1").?.diverse);
    try testing.expect(parse("block_ode:diverse=1:bands=0..2,3..4").?.diverse);
    try testing.expect(!parse("block_ode:diverse=0").?.diverse);
    for ([_][]const u8{
        "block_ode:beta=0",         "block_ode:beta=-0.5",      "block_ode:beta=1.5",    "block_ode:beta=nan",
        "block_ode:beta=",          "block_cont:diverse=2",     "block_cont:diverse=",   "layer_frozen:diverse=1",
        "layer_frozen:diverse=0",   "layer_diverse:diverse=1",  "moe_diverse:diverse=1", "moe_free:diverse=0",
        "hybrid_qsa_moe:diverse=1", "hybrid_qsa_moe:diverse=0",
    }) |s| try testing.expect(parse(s) == null);
}

fn expectBands(want: []const Band, got: BandList) !void {
    try testing.expectEqualSlices(Band, want, got.slice());
}

test "decision loop bands: each band clamped and started past the PLE layer, in order, a band left empty dropped" {
    try expectBands(&.{.{ .start = 16, .end = 24 }}, parse("block_ode").?.bands(40, 1));
    const two = parse("block_ode:bands=16..24,24..32").?;
    try expectBands(&.{ .{ .start = 16, .end = 24 }, .{ .start = 24, .end = 32 } }, two.bands(40, 1));
    // The trunk ends inside the first band: the second has no layer left, then neither has.
    try expectBands(&.{.{ .start = 16, .end = 20 }}, two.bands(20, null));
    try expectBands(&.{}, two.bands(16, null));
    // The PLE layer inside the second band starts it past the PLE layer.
    try expectBands(&.{ .{ .start = 16, .end = 24 }, .{ .start = 25, .end = 32 } }, two.bands(40, 24));
    // The 4-layer fixture (PLE at layer 2): both bands whole; the PLE on the second band's only layer drops it.
    const small = parse("block_ode:bands=0..2,3..4").?;
    try expectBands(&.{ .{ .start = 0, .end = 2 }, .{ .start = 3, .end = 4 } }, small.bands(4, 2));
    try expectBands(&.{.{ .start = 0, .end = 2 }}, small.bands(4, 3));
    // The PLE layer in the first band; a first band it empties leaves the second alone.
    try expectBands(&.{ .{ .start = 2, .end = 8 }, .{ .start = 8, .end = 12 } }, parse("block_ode:bands=0..8,8..12").?.bands(40, 1));
    try expectBands(&.{.{ .start = 3, .end = 6 }}, parse("block_ode:bands=1..2,3..6").?.bands(40, 1));
}

test "decision loop margin: a sharp row needs no loop, an ambiguous one does, for two options and for many" {
    // softmax([4, 0]) = [0.982, 0.018]: margin 0.96.
    try testing.expect(!needsAdaptiveLoop(&.{ 4.0, 0.0 }, null, 0.6));
    // softmax([0.5, 0]) = [0.62, 0.38]: margin 0.24.
    try testing.expect(needsAdaptiveLoop(&.{ 0.0, 0.5 }, null, 0.6));
    try testing.expect(!needsAdaptiveLoop(&.{ 0.0, 0.5 }, null, 0.2));
    // Many options: the top-2 gap is what counts, wherever the two sit; masked options weigh nothing.
    const sharp = [_]f32{ -1, 6, 0, -std.math.inf(f32), 1, 0.5 };
    try testing.expect(!needsAdaptiveLoop(&sharp, null, 0.6));
    const tied = [_]f32{ 2.0, -3, 2.1, -std.math.inf(f32), -2 };
    try testing.expect(needsAdaptiveLoop(&tied, null, 0.6));
    // Shifting every logit changes nothing (stable softmax), even far from zero.
    try testing.expect(!needsAdaptiveLoop(&.{ 1004.0, 1000.0 }, null, 0.6));
    try testing.expect(needsAdaptiveLoop(&.{ -1000.5, -1000.0 }, null, 0.6));
    // One option, or nothing finite: no margin to read.
    try testing.expect(!needsAdaptiveLoop(&.{3.0}, null, 0.6));
    try testing.expect(!needsAdaptiveLoop(&.{ -std.math.inf(f32), -std.math.inf(f32) }, null, 0.6));
}

test "decision loop margin: an option scores over its bare and spaced tokens; a code with no spaced token counts once" {
    try testing.expectApproxEqAbs(@as(f64, std.math.ln2), logaddexp(0, 0), 1e-12);
    try testing.expectEqual(@as(f64, 5), logaddexp(5, -std.math.inf(f64)));
    try testing.expectEqual(-std.math.inf(f64), logaddexp(-std.math.inf(f64), -std.math.inf(f64)));

    // Option A sure, its mass split over its bare and spaced tokens: entry by entry a tie, by option a 0.90 margin.
    const split = [_]f32{ 3.0, 0.0, 3.0, 0.0 };
    const ids = [_]u32{ 10, 11, 20, 21 };
    try testing.expect(needsAdaptiveLoop(&split, null, 0.6));
    try testing.expect(!needsAdaptiveLoop(&split, &ids, 0.6));
    // B's spaced id repeats its bare one (a two-letter code with no spaced token): read once, A = ln 2 against B = 1.5
    // is a 0.38 margin; read twice, B = 1.5 + ln 2 would make it 0.64.
    const dup = [_]f32{ 0.0, 1.5, 0.0, 1.5 };
    const dup_ids = [_]u32{ 10, 11, 20, 11 };
    try testing.expect(needsAdaptiveLoop(&dup, &dup_ids, 0.5));
    try testing.expect(!needsAdaptiveLoop(&dup, &ids, 0.5));
    // Three options, B's spaced token masked: A = ln 2, B = 0, C = 2 + ln 2, a 0.72 margin; entry by entry a tie.
    const three = [_]f32{ 0, 0, 2, 0, -std.math.inf(f32), 2 };
    const three_ids = [_]u32{ 1, 2, 3, 4, 5, 6 };
    try testing.expect(!needsAdaptiveLoop(&three, &three_ids, 0.6));
    try testing.expect(needsAdaptiveLoop(&three, null, 0.6));
    // Ids that are not one per entry, or a row too short for two options, score entry by entry.
    const short_ids = [_]u32{ 10, 11, 20 };
    try testing.expect(needsAdaptiveLoop(&split, &short_ids, 0.6));
    const one_code = [_]u32{ 10, 20 };
    try testing.expect(needsAdaptiveLoop(&.{ 3.0, 3.0 }, &one_code, 0.6));
}
