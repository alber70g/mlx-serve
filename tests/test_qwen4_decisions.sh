#!/usr/bin/env bash
# Qwen4 trunk decisions end-to-end over HTTP (`POST /v1/decisions`, `POST /v1/systemone`).
#
#   QWEN4_MODEL=<qwen4 pack dir> ./tests/test_qwen4_decisions.sh [port]
#
# Exercises a Qwen4 chat model scoring OpenAI and SystemOne decisions on its own trunk:
#   - removed routes 404 (`/predict`, `/v1/systemone/image`)
#   - `/v1/decisions` cold vs warm `cached_tokens` through the shared `HotPrefixCache`
#   - `GET /props` `memory.kv_cache_bytes` billing increase after the cold decision commit
#   - `/v1/systemone` structured JSON criteria and `score` / `noul` / `choice` answers
#   - JSON `images` and OpenAI `input_image` (warm hit, distinct equal-size image isolation, remote URL 400)
#   - concurrent chat (`/v1/chat/completions`) and decisions coexistence
#
# Hermetic counterparts: `src/host/api/decisions.zig`, `src/host/media_jobs/trunk_decisions.zig`,
# `src/plugins/qwen4_exp/decision.zig`, and `lookupAndRestorePrefix` tests in `src/engines/mlx/cache/prefix_cache.zig`.
source "$(dirname "$0")/_lib_models.sh"
set -uo pipefail
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11446}"
MODEL="${QWEN4_MODEL:-$(find_model mlx-community/Swift-Qwen4-35B-A3B-oQ4e-mtp ddalcu/Qwen3.8-Flash-Next-MLX-Serve-4bit || true)}"
BIN="${MLX_SERVE_BIN:-${MLX_SERVE_BINARY:-./zig-out/bin/mlx-serve}}"
ORIG_HOME="$HOME"
TMP="$(mktemp -d)"
LOG_DIR="$ORIG_HOME/claude-tmp/qwen4-decisions"
mkdir -p "$LOG_DIR" "$TMP/home"
LOG="$LOG_DIR/server-$PORT.log"
SRV=""
trap 'srv_stop "$SRV"; rm -rf "$TMP"' EXIT

if [ -z "$MODEL" ] || [ ! -f "$MODEL/config.json" ]; then
    echo "SKIP: no Qwen4 pack found (set QWEN4_MODEL)"
    exit 0
fi
model_fits "$MODEL" || { echo "SKIP: $(model_gb "$MODEL") GB > $(max_model_gb) GB"; exit 0; }
if [ ! -x "$BIN" ]; then
    echo "FAIL: build first (zig build -Doptimize=ReleaseFast)"
    exit 1
fi

PASS=0; FAIL=0
ok()   { echo "  PASS  $1"; PASS=$((PASS+1)); }
bad()  { echo "  FAIL  $1"; FAIL=$((FAIL+1)); }
check(){ if [ "$2" = "$3" ]; then ok "$1"; else bad "$1 (got '$2', want '$3')"; fi; }

srv_preclean "$PORT"
HOME="$TMP/home" "$BIN" --serve --port "$PORT" --model "$MODEL" --prefix-cache-entries 8 --log-level info > "$LOG" 2>&1 &
SRV=$!
srv_wait_health "http://127.0.0.1:$PORT" 240 0.5 "$SRV" || { echo "FAIL: server not healthy"; tail -30 "$LOG"; exit 1; }

BASE="http://127.0.0.1:$PORT"

echo "=== removed routes return 404 ==="
for dead in /predict /v1/systemone/image; do
    code="$(curl -s -o /dev/null -w '%{http_code}' -m 30 -X POST "$BASE$dead" -H 'content-type: application/json' -d '{}')"
    check "POST $dead -> 404" "$code" "404"
done

echo "=== /v1/decisions cold vs warm + /props HotPrefixCache billing ==="
KV_BEFORE="$(curl -s -m 30 "$BASE/props" | python3 -c "import sys,json; print(json.load(sys.stdin)['memory']['kv_cache_bytes'])")"
check "initial kv_cache_bytes is 0" "$KV_BEFORE" "0"

STATE_TEXT="Order #4812: customer was billed twice (49.00 EUR at 10:01 and 49.00 EUR at 10:02) for one jacket. The customer emailed support asking for an immediate refund of the duplicate charge and threatened to cancel their subscription."
COLD_BODY="$(python3 -c '
import json, sys
print(json.dumps({
    "input": sys.argv[1],
    "questions": [
        {"type": "predicate", "name": "dup", "instructions": "Was the customer billed twice?"},
        {"type": "choice", "name": "route", "instructions": "Which team handles this?",
         "choices": [{"value": "billing", "description": "payment and refunds"},
                     {"value": "shipping", "description": "delivery and tracking"}]},
        {"type": "score", "name": "urgency", "instructions": "How urgent is this ticket?",
         "levels": [{"label": "low"}, {"label": "medium"}, {"label": "high"}]}
    ]
}))
' "$STATE_TEXT")"

COLD_CODE="$(curl -s -o "$TMP/cold.json" -w '%{http_code}' -m 300 -X POST "$BASE/v1/decisions" -H 'content-type: application/json' -d "$COLD_BODY")"
check "cold /v1/decisions -> 200" "$COLD_CODE" "200"

python3 - "$TMP/cold.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["object"] == "decision", d
assert len(d["answers"]) == 3, d
assert 0.0 <= d["answers"][0]["probability"] <= 1.0
assert abs(sum(x["probability"] for x in d["answers"][1]["probabilities"]) - 1.0) < 1e-4
assert 0.0 <= d["answers"][2]["score"] <= 2.0
assert d["usage"]["input_tokens"] > 0
assert d["usage"]["input_tokens_details"]["cached_tokens"] == 0, d["usage"]
PYEOF
if [ $? -eq 0 ]; then ok "cold response schema and cached_tokens==0"; else bad "cold response schema and cached_tokens==0"; fi

KV_AFTER="$(curl -s -m 30 "$BASE/props" | python3 -c "import sys,json; print(json.load(sys.stdin)['memory']['kv_cache_bytes'])")"
if [ "$KV_AFTER" -gt "$KV_BEFORE" ]; then
    ok "GET /props memory.kv_cache_bytes increased after cold commit ($KV_BEFORE -> $KV_AFTER)"
else
    bad "GET /props memory.kv_cache_bytes did not increase ($KV_BEFORE -> $KV_AFTER)"
fi

WARM_CODE="$(curl -s -o "$TMP/warm.json" -w '%{http_code}' -m 300 -X POST "$BASE/v1/decisions" -H 'content-type: application/json' -d "$COLD_BODY")"
check "warm /v1/decisions -> 200" "$WARM_CODE" "200"
WARM_CACHED="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['usage']['input_tokens_details']['cached_tokens'])" "$TMP/warm.json")"
if [ "$WARM_CACHED" -gt 0 ]; then
    ok "warm /v1/decisions reports cached_tokens=$WARM_CACHED (> 0)"
else
    bad "warm /v1/decisions cached_tokens=$WARM_CACHED (expected > 0)"
fi

echo "=== /v1/systemone structured criteria + score ==="
S1_BODY='{"state":{"order":"arrived broken","duplicate_charge":true},"questions":{"move":{"type":"choice","instructions":"Pick the right action","criteria":{"refund":{"action":"refund","priority":1},"ignore":["delay","close"]}},"severity":{"type":"score","instructions":"Rate severity","criteria":[{"tier":1},{"tier":2},{"tier":3}]},"stuck":{"type":"noul","instructions":"Needs immediate escalation?"}}}'
S1_CODE="$(curl -s -o "$TMP/s1.json" -w '%{http_code}' -m 300 -X POST "$BASE/v1/systemone" -H 'content-type: application/json' -d "$S1_BODY")"
check "POST /v1/systemone -> 200" "$S1_CODE" "200"
python3 - "$TMP/s1.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
ans = d["answers"]
assert ans["move"]["type"] == "choice" and ans["move"]["choice"] in ("refund", "ignore")
assert abs(sum(ans["move"]["probabilities"].values()) - 1.0) < 1e-4
assert ans["severity"]["type"] == "score" and 0.0 <= ans["severity"]["score"] <= 2.0
assert ans["severity"]["legend"]["0"] == '{"tier": 1}'
assert ans["stuck"]["type"] == "noul" and 0.0 <= ans["stuck"]["noul"] <= 1.0
PYEOF
if [ $? -eq 0 ]; then ok "/v1/systemone structured criteria, score and noul"; else bad "/v1/systemone structured criteria, score and noul"; fi

echo "=== vision images + input_image + MediaSpan isolation ==="
HAS_VISION="$(curl -s -m 30 "$BASE/v1/models" | python3 -c "import sys,json; ms=json.load(sys.stdin)['data']; print('1' if any('vision' in (m.get('capabilities') or []) for m in ms) else '0')")"
if [ "$HAS_VISION" = "1" ]; then
    python3 - "$BASE" <<'PYEOF'
import base64, json, struct, sys, urllib.error, urllib.request, zlib

base = sys.argv[1]

def make_png(w, h, rgb):
    r, g, b = rgb
    raw = b"".join(b"\x00" + bytes([r, g, b]) * w for _ in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

red_url = "data:image/png;base64," + base64.b64encode(make_png(64, 64, (220, 20, 20))).decode()
blue_url = "data:image/png;base64," + base64.b64encode(make_png(64, 64, (20, 40, 230))).decode()

def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())

# Remote URLs are refused with 400 (never fetched).
code, _ = post("/v1/decisions", {
    "input": "check",
    "images": ["https://example.com/nope.png"],
    "questions": [{"type": "predicate", "instructions": "ok?"}],
})
assert code == 400, f"expected 400 for remote images URL, got {code}"

code, _ = post("/v1/decisions", {
    "input": [{"role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/nope.png"}]}],
    "questions": [{"type": "predicate", "instructions": "ok?"}],
})
assert code == 400, f"expected 400 for remote input_image URL, got {code}"

q = [{"type": "choice", "name": "color", "instructions": "What color is the solid square in the image?",
      "choices": [{"value": "red"}, {"value": "blue"}]}]

# Cold red image -> cached_tokens == 0.
code, red1 = post("/v1/decisions", {"input": "Look at the image.", "images": [red_url], "questions": q})
assert code == 200, red1
assert red1["usage"]["input_tokens_details"]["cached_tokens"] == 0, red1["usage"]

# Warm red image -> cached_tokens > 0 (MediaSpan match in HotPrefixCache).
code, red2 = post("/v1/decisions", {"input": "Look at the image.", "images": [red_url], "questions": q})
assert code == 200, red2
red_cached = red2["usage"]["input_tokens_details"]["cached_tokens"]
assert red_cached > 0, f"expected warm vision cache hit, got {red2['usage']}"

# Distinct equal-size blue image on identical token ids: must NOT reuse red's vision state.
code, blue1 = post("/v1/decisions", {"input": "Look at the image.", "images": [blue_url], "questions": q})
assert code == 200, blue1
blue_cached = blue1["usage"]["input_tokens_details"]["cached_tokens"]
assert blue_cached < red_cached, f"blue equal-size image wrongly hit red cache: blue={blue_cached}, red={red_cached}"

p_red_blue = next(x["probability"] for x in red1["answers"][0]["probabilities"] if x["value"] == "blue")
p_blue_blue = next(x["probability"] for x in blue1["answers"][0]["probabilities"] if x["value"] == "blue")
assert p_blue_blue > p_red_blue, f"blue image did not increase P(blue): red={p_red_blue:.4f}, blue={p_blue_blue:.4f}"

# OpenAI input_image inside input transcript.
code, inline = post("/v1/decisions", {
    "input": [{"role": "user", "content": [
        {"type": "input_text", "text": "Square:"},
        {"type": "input_image", "image_url": red_url},
    ]}],
    "questions": q,
})
assert code == 200, inline
assert inline["answers"][0]["choice"] in ("red", "blue")
print(f"vision ok: red_warm_cached={red_cached}, blue_cold_cached={blue_cached}, P(blue|red)={p_red_blue:.3f}, P(blue|blue)={p_blue_blue:.3f}")
PYEOF
    if [ $? -eq 0 ]; then ok "vision images, input_image, warm cache hit, MediaSpan isolation and remote URL 400"; else bad "vision checks failed"; fi
else
    echo "  SKIP  vision checks (model has no vision tower loaded)"
fi

echo "=== concurrent chat + decisions coexistence ==="
python3 - "$BASE" <<'PYEOF'
import concurrent.futures, json, sys, urllib.request

base = sys.argv[1]

def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.status, json.loads(resp.read())

chat_body = {
    "messages": [{"role": "user", "content": "Count from 1 to 15 separated by commas."}],
    "max_tokens": 64,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": False},
}
dec_body_a = {
    "input": "Server disk usage is at 99% and writes are failing with ENOSPC.",
    "questions": [{"type": "predicate", "name": "critical", "instructions": "Is this a critical outage?"}],
}
dec_body_b = {
    "input": "User changed their avatar picture successfully.",
    "questions": [{"type": "predicate", "name": "critical", "instructions": "Is this a critical outage?"}],
}

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
    f_chat = ex.submit(post, "/v1/chat/completions", chat_body)
    f_da = ex.submit(post, "/v1/decisions", dec_body_a)
    f_db = ex.submit(post, "/v1/decisions", dec_body_b)
    c_code, c_res = f_chat.result()
    a_code, a_res = f_da.result()
    b_code, b_res = f_db.result()

assert c_code == 200 and c_res["choices"][0]["message"]["content"].strip(), c_res
assert a_code == 200 and 0.0 <= a_res["answers"][0]["probability"] <= 1.0, a_res
assert b_code == 200 and 0.0 <= b_res["answers"][0]["probability"] <= 1.0, b_res
print(f"concurrent ok: chat_len={len(c_res['choices'][0]['message']['content'])}, P(crit|disk)={a_res['answers'][0]['probability']:.3f}, P(crit|avatar)={b_res['answers'][0]['probability']:.3f}")
PYEOF
if [ $? -eq 0 ]; then ok "concurrent chat + decisions coexistence"; else bad "concurrent chat + decisions coexistence"; fi

HEALTH_CODE="$(curl -s -o /dev/null -w '%{http_code}' -m 10 "$BASE/health")"
check "server remains healthy after suite" "$HEALTH_CODE" "200"

echo
echo "RESULT: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
