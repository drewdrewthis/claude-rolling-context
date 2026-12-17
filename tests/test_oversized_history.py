#!/usr/bin/env python3
"""Compressor regressions for histories too big to summarize in one call.

  1. A history over ROLLING_CONTEXT_SUMMARIZE_MAX_TOKENS used to be cloned
     whole into one native request: "prompt is too long: 1297452 tokens >
     1000000 maximum", cooldown, and the session went upstream uncompressed at
     ~1M tokens. Now it folds in windows, each a valid request on its own.
  2. A 429 on the summarize call used to mean a 300s cooldown. Now it retries,
     honoring retry-after, and reports a long retry-after to the caller.
  3. Cold-wake compression skips the cache breakpoint and compresses harder.

Runnable directly, no framework:

    python tests/test_oversized_history.py
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "proxy"))
import compressor  # noqa: E402

_fails = 0


def check(label, cond, extra=""):
    global _fails
    if cond:
        print(f"  ok  {label}")
    else:
        _fails += 1
        print(f"  FAIL {label} {extra}")


def sse_text(text):
    events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 10}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


class FakeResponse:
    def __init__(self, status, body, headers=None):
        self.status = status
        self._body = body
        self._headers = headers or {}

    def read(self):
        return self._body

    def getheader(self, name):
        return self._headers.get(name)


class FakeConn:
    """Answers from a queue (or a callable) and records each request body."""
    sent = []
    queue = []

    def __init__(self, *a, **k):
        pass

    def request(self, method, path, body=None, headers=None):
        FakeConn.sent.append(json.loads(body))

    def getresponse(self):
        nxt = FakeConn.queue.pop(0) if FakeConn.queue else None
        if callable(nxt):
            return nxt(FakeConn.sent[-1])
        if nxt is None:
            return FakeResponse(200, sse_text(f"SUMMARY-{len(FakeConn.sent)}"))
        return nxt

    def close(self):
        pass


def reset(*queue):
    FakeConn.sent = []
    FakeConn.queue = list(queue)
    compressor._summarizer_conn = lambda timeout=600: FakeConn()


SLEEPS = []
time.sleep = lambda s: SLEEPS.append(s)  # the retry loop must not really wait


def payload_for(messages):
    return {
        "model": "claude-opus-5-5", "max_tokens": 32000, "stream": True,
        "system": [{"type": "text", "text": "You are Claude Code."}],
        "tools": [{"name": "Bash", "description": "run", "input_schema": {"type": "object"}}],
        "messages": messages,
    }


def chat_history(turns, size):
    msgs = []
    for i in range(turns):
        msgs.append({"role": "user", "content": f"q{i} " + "u" * size})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"a{i} " + "a" * size}]})
    msgs.append({"role": "user", "content": "latest request"})
    return msgs


def tool_loop(steps, size):
    """One user prompt, then a long agent tool loop with no clean cut inside it,
    then a few ordinary turns (where the verbatim tail starts)."""
    msgs = [{"role": "user", "content": "start the long job"}]
    for i in range(steps):
        msgs.append({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hm", "signature": "sig"},
            {"type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {"cmd": "x" * size}}]})
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": "r" * size}]})
    msgs.append({"role": "assistant", "content": [{"type": "text", "text": "done"}]})
    for i in range(6):
        msgs.append({"role": "user", "content": f"follow-up {i}"})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"ok {i}"}]})
    msgs.append({"role": "user", "content": "thanks, now next"})
    return msgs


def request_valid(body):
    """The API's tool pairing rules, checked on one summarize request."""
    msgs = body["messages"]
    seen_uses, problems = set(), []
    for i, m in enumerate(msgs):
        blocks = m["content"] if isinstance(m["content"], list) else []
        for b in blocks:
            if b.get("type") == "tool_use":
                seen_uses.add(b["id"])
                nxt = msgs[i + 1] if i + 1 < len(msgs) else None
                ids = [x.get("tool_use_id") for x in (nxt or {}).get("content", [])
                       if isinstance(nxt["content"], list) and x.get("type") == "tool_result"]
                if b["id"] not in ids:
                    problems.append(f"tool_use {b['id']} at {i} has no result next")
            if b.get("type") == "tool_result" and b.get("tool_use_id") not in seen_uses:
                problems.append(f"orphan tool_result {b.get('tool_use_id')} at {i}")
    if msgs[0]["role"] != "user":
        problems.append("first message is not user")
    return problems


def has_cache_control(body):
    return "cache_control" in json.dumps(body["messages"])


def main():
    compressor.NATIVE_MODE = True
    compressor.NATIVE_FALLBACK = False
    compressor.SUMMARIZER_BASE_URL = "https://api.anthropic.com"

    print("estimate_tokens")
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A" * 1_200_000}}
    est = compressor.estimate_tokens([{"role": "user", "content": [img]}])
    check("a 1.2MB screenshot counts as an image, not 300K tokens", est < 2_000, est)
    pdf = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                          "data": "A" * 6_700_000}}
    est = compressor.estimate_tokens([{"role": "user", "content": [pdf]}])
    check("a 5MB PDF does not read as 1.6M tokens", est < 300_000, est)
    est = compressor.estimate_tokens([{"role": "user", "content": "x" * 40_000}])
    check("text is ~bytes/4", 9_900 < est < 10_100, est)

    print("history that fits: one native request, as before")
    rc = compressor.RollingCompressor(target_tokens=2_000)
    compressor.SUMMARIZE_MAX_TOKENS = 500_000
    msgs = chat_history(20, 2_000)
    reset()
    out = rc.compress(msgs, {}, real_token_count=compressor.estimate_tokens(msgs), payload=payload_for(msgs))
    check("one request", len(FakeConn.sent) == 1, len(FakeConn.sent))
    check("it is the plain clone (first message unchanged)",
          FakeConn.sent[0]["messages"][0] == msgs[0])
    check("breakpoint placed for the cache read", has_cache_control(FakeConn.sent[0]))
    check("result is [summary, ack] + tail", out and compressor.SUMMARY_MARKER in out[0]["content"])

    print("history over the budget: folded in valid windows")
    compressor.SUMMARIZE_MAX_TOKENS = 40_000
    msgs = chat_history(60, 2_000)  # ~60K tokens of history
    reset()
    out = rc.compress(msgs, {}, real_token_count=compressor.estimate_tokens(msgs), payload=payload_for(msgs))
    n = len(FakeConn.sent)
    check("several requests", n >= 3, n)
    worst = max(compressor.estimate_tokens(b) for b in FakeConn.sent)
    check("every request within the budget", worst <= compressor.SUMMARIZE_MAX_TOKENS, worst)
    check("window 2+ opens with the running summary",
          all(compressor.SUMMARY_MARKER in b["messages"][0]["content"]
              and f"SUMMARY-{i}" in b["messages"][0]["content"]
              for i, b in enumerate(FakeConn.sent[1:], 1)))
    check("only window 1 sets a cache breakpoint",
          has_cache_control(FakeConn.sent[0])
          and not any(has_cache_control(b) for b in FakeConn.sent[1:]))
    check("every request ends with the compaction prompt",
          all(compressor.COMPACTION_MARKER in b["messages"][-1]["content"] for b in FakeConn.sent))
    check("final summary is the last window's",
          out and f"SUMMARY-{n}" in out[0]["content"], out and out[0]["content"][:80])
    check("tail kept verbatim", out and out[-1] == msgs[-1])

    print("a long tool loop with no clean cut still folds, and every window is valid")
    msgs = tool_loop(80, 1_500)
    reset()
    out = rc.compress(msgs, {}, real_token_count=compressor.estimate_tokens(msgs), payload=payload_for(msgs))
    check("folded", len(FakeConn.sent) >= 3, len(FakeConn.sent))
    check("windows were cut inside the loop",
          any(m["role"] == "user" and "[Result:" in json.dumps(m) for b in FakeConn.sent[1:]
              for m in b["messages"][2:3]))
    problems = [p for b in FakeConn.sent for p in request_valid(b)]
    check("no orphaned tool_use / tool_result in any request", not problems, problems[:3])
    check("compressed", out is not None)

    print("flattened mode folds too, integrating the previous window's summary")
    compressor.NATIVE_MODE = False
    flat = lambda body: FakeResponse(200, json.dumps(
        {"content": [{"type": "text", "text": f"FLAT-{len(FakeConn.sent)}"}]}).encode())
    msgs = chat_history(60, 2_000)
    reset(*([flat] * 50))
    compressor.SUMMARIZE_MAX_TOKENS = 30_000
    out = rc.compress(msgs, {}, real_token_count=compressor.estimate_tokens(msgs), payload=payload_for(msgs))
    n = len(FakeConn.sent)
    check("several flattened requests", n >= 2, n)
    check("window 2 integrates window 1's summary",
          n >= 2 and "FLAT-1" in FakeConn.sent[1]["messages"][0]["content"])
    check("every prompt within the budget",
          all(len(b["messages"][0]["content"]) // 4 <= compressor.SUMMARIZE_MAX_TOKENS
              for b in FakeConn.sent))
    check("final summary is the last window's", out and f"FLAT-{n}" in out[0]["content"])
    compressor.NATIVE_MODE = True
    compressor.SUMMARIZE_MAX_TOKENS = 500_000

    print("429 on the summarize call: retried, honoring retry-after")
    rate = lambda after=None: FakeResponse(
        429, b'{"type":"error","error":{"type":"rate_limit_error"}}',
        {"retry-after": after} if after is not None else {})
    msgs = chat_history(10, 500)
    p = payload_for(msgs)
    SLEEPS.clear()
    reset(rate("7"), None)
    text = rc._summarize_native(p, msgs, len(msgs) - 1, {})
    check("summary after one retry", text == "SUMMARY-2", text)
    check("waited what retry-after said", SLEEPS == [7.0], SLEEPS)

    SLEEPS.clear()
    reset(rate(), rate(), None)
    text = rc._summarize_native(p, msgs, len(msgs) - 1, {})
    check("no retry-after: exponential backoff 5s, 10s", SLEEPS == [5.0, 10.0], SLEEPS)

    SLEEPS.clear()
    reset(rate("3600"))
    try:
        rc._summarize_native(p, msgs, len(msgs) - 1, {})
        err = None
    except compressor.SummarizerRateLimited as e:
        err = e
    check("retry-after past the cap is not waited out", SLEEPS == [] and len(FakeConn.sent) == 1, SLEEPS)
    check("caller learns how long to cool down", err is not None and err.retry_after == 3600.0)

    SLEEPS.clear()
    reset(*([rate()] * 10))
    try:
        rc._summarize_native(p, msgs, len(msgs) - 1, {})
        err = None
    except compressor.SummarizerRateLimited as e:
        err = e
    check("gives up after SUMMARIZE_RETRIES",
          err is not None and len(FakeConn.sent) == compressor.SUMMARIZE_RETRIES + 1,
          len(FakeConn.sent))
    check("still says it was a 429", err is not None and "429" in str(err))

    reset(FakeResponse(400, b'{"error":"prompt is too long"}'))
    try:
        rc._summarize_native(p, msgs, len(msgs) - 1, {})
        err = None
    except RuntimeError as e:
        err = e
    check("a 400 is not retried", len(FakeConn.sent) == 1 and err is not None
          and not isinstance(err, compressor.SummarizerRateLimited))

    print("third-party endpoint: a rate limit does not fall back to flattened")
    compressor.NATIVE_FALLBACK = True
    msgs = chat_history(10, 500)
    reset(rate("3600"))
    try:
        rc.compress(msgs, {}, real_token_count=compressor.estimate_tokens(msgs), payload=payload_for(msgs))
        err = None
    except compressor.SummarizerRateLimited as e:
        err = e
    check("rate limit surfaces after one request", err is not None and len(FakeConn.sent) == 1,
          len(FakeConn.sent))
    compressor.NATIVE_FALLBACK = False

    print("cold-wake compression: no breakpoint, smaller tail")
    rc = compressor.RollingCompressor(target_tokens=8_000)
    msgs = chat_history(30, 2_000)
    tokens = compressor.estimate_tokens(msgs)
    reset()
    normal = rc.compress(msgs, {}, real_token_count=tokens, payload=payload_for(msgs))
    reset()
    cold = rc.compress(msgs, {}, real_token_count=tokens, payload=payload_for(msgs),
                       target_tokens=2_000, cache_prefix=False)
    check("no cache breakpoint on a cold prefix", not has_cache_control(FakeConn.sent[0]))
    check("compresses harder", len(cold) < len(normal), (len(cold), len(normal)))

    if _fails:
        print(f"\n{_fails} FAILED")
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
