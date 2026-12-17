#!/usr/bin/env python3
"""Live-proxy regressions for what the proxy forwards and reports.

  A. Forward ceiling: a request estimated over ROLLING_CONTEXT_FORWARD_CEILING
     is never sent upstream (it used to go at ~1M tokens whenever compression
     failed). The client gets Anthropic's "prompt is too long: N tokens > M"
     so Claude Code compacts, a compression starts, and the next turn — now
     injected and under the ceiling — goes through. count_tokens is exempt.
     E-G. A refusal never wedges a session: with no compression coming (it
     failed / is cooling down) or past the per-conversation refusal cap
     (count or time), over-ceiling requests are forwarded as before.
     H. The ceiling follows ROLLING_CONTEXT_FORWARD_CEILING.
  B. Cold wake (ROLLING_CONTEXT_COLD_GAP): the first request after an idle gap
     is compressed BEFORE it is forwarded, without a cache breakpoint on the
     summarize call, so the cold cache write is small.
  C. ROLLING_CONTEXT_REPORT_REAL_USAGE: the tokens compression removed are
     added to the usage Claude Code sees, so its own auto-compact can fire.

Runs the real server.py against tests/mock_endpoint.py; no framework:

    python tests/test_forward_bounds.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_custom_endpoint import (PROXY, MOCK, free_port, wait_port,  # noqa: E402
                                  fake_home, clean_env, conversation)

_fails = 0


def check(label, cond, extra=""):
    global _fails
    print(("    PASS  " if cond else "    FAIL  ") + label + (f"  ({extra})" if extra and not cond else ""))
    if not cond:
        _fails += 1


def post(port, msgs, path="/v1/messages", stream=True):
    """POST like Claude Code; return (status, body text)."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps({"model": "glm-4.6", "max_tokens": 64, "stream": stream,
                         "messages": msgs}).encode(),
        headers={"content-type": "application/json", "x-api-key": "k",
                 "anthropic-version": "2023-06-01", "X-Claude-Code-Session-Id": "s1"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


class Proxy:
    """mock endpoint + proxy, torn down on exit; .requests() reads the mock log."""

    def __init__(self, root, name, mock_env=None, **knobs):
        work = os.path.join(root, name)
        os.makedirs(work, exist_ok=True)
        self.log = os.path.join(work, "mock.jsonl")
        mock_port, self.port = free_port(), free_port()
        home = fake_home(work, {"ROLLING_CONTEXT_UPSTREAM": f"http://127.0.0.1:{mock_port}"})
        env = clean_env(home, ROLLING_CONTEXT_PORT=str(self.port),
                        ROLLING_CONTEXT_MITM_PORT=str(free_port()), **knobs)
        self.children = []
        try:
            self.children.append(subprocess.Popen(
                [sys.executable, MOCK, str(mock_port), self.log],
                env=dict(os.environ, **(mock_env or {}))))
            self.children.append(subprocess.Popen(
                [sys.executable, "server.py"], cwd=PROXY, env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            assert wait_port(mock_port) and wait_port(self.port), "processes did not start"
        except BaseException:
            self.close()
            raise

    def close(self):
        for child in self.children:
            child.terminate()
        for child in self.children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

    def health(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
            return json.loads(r.read())

    def summary_ready(self, timeout=30):
        """Wait until a compression has a result; a failed worker's leftover
        entry does not count."""
        return wait_for(lambda: self.health()["ready_compressions"] >= 1, timeout)

    def requests(self):
        return [json.loads(l)["detail"] for l in open(self.log, encoding="utf-8")
                if json.loads(l)["kind"] == "request"]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def wait_for(pred, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.2)
    return False


def ceiling_case(root):
    print("  A. forward ceiling")
    with Proxy(root, "ceiling", mock_env={"MOCK_TOKENS_FROM_SIZE": "1"}, **_OVER) as px:
        base = conversation(30, "turn one")
        status, body = post(px.port, base)
        check("over-ceiling request refused with 400", status == 400, status)
        check("error is Anthropic's prompt-too-long shape, with N > M",
              "prompt is too long:" in body and "tokens > 4000" in body, body[:160])
        check("nothing but a compaction reached upstream",
              wait_for(lambda: any(r["compaction"] for r in px.requests()))
              and not any(not r["compaction"] for r in px.requests()))

        status, _ = post(px.port, base, path="/v1/messages/count_tokens", stream=False)
        check("count_tokens is never refused", status == 200, status)

        check("compression stored before the next turn", px.summary_ready())
        turn2 = base + [{"role": "assistant", "content": "did it"},
                        {"role": "user", "content": "turn two"}]
        status, _ = post(px.port, turn2)
        chat = chat_requests(px)
        check("next turn forwarded, compressed", status == 200 and chat and chat[-1]["carries_summary"],
              status)


# ~25K chars of history ≈ 6K estimated tokens, over a 4K ceiling.
_OVER = {"ROLLING_CONTEXT_FORWARD_CEILING": "4000", "ROLLING_CONTEXT_TRIGGER": "1000",
         "ROLLING_CONTEXT_TARGET": "300"}


def chat_requests(px):
    return [r for r in px.requests() if not r["compaction"] and "count_tokens" not in r["path"]]


def ceiling_failure_case(root):
    print("  E. ceiling: compression failed -> forwarded, not refused forever")
    with Proxy(root, "ceiling-fail",
               mock_env={"MOCK_TOKENS_FROM_SIZE": "1", "MOCK_COMPACTION_STATUS": "500"},
               **_OVER) as px:
        base = conversation(30, "turn one")
        status, _ = post(px.port, base)
        check("refused while its compression runs", status == 400, status)
        check("the compression failed",
              wait_for(lambda: any(r["compaction"] for r in px.requests())
                       and px.health()["active_compressions"] == 0))
        # Claude Code's own compaction request carries the same history.
        status, _ = post(px.port, base)
        check("next over-ceiling request forwarded during the cooldown",
              status == 200 and len(chat_requests(px)) == 1, status)
        status, _ = post(px.port, base)
        check("and the one after", status == 200 and len(chat_requests(px)) == 2, status)


def ceiling_cap_case(root, knob, value, refusals):
    print(f"  {'F' if knob == 'MAX_REFUSALS' else 'G'}. ceiling: refusal cap "
          f"ROLLING_CONTEXT_CEILING_{knob}={value}")
    # The compression stays in flight for the whole case, so only the cap ends refusals.
    with Proxy(root, f"ceiling-cap-{knob}",
               mock_env={"MOCK_TOKENS_FROM_SIZE": "1", "MOCK_COMPACTION_DELAY": "30"},
               **_OVER, **{f"ROLLING_CONTEXT_CEILING_{knob}": value}) as px:
        base = conversation(30, "turn one")
        statuses = [post(px.port, base)[0] for _ in range(refusals)]
        check(f"refused {refusals}x while the compression is in flight",
              statuses == [400] * refusals and not chat_requests(px), statuses)
        if knob == "MAX_WAIT":
            time.sleep(float(value) + 0.3)
        status, _ = post(px.port, base)
        check("past the cap: forwarded although still compressing",
              status == 200 and len(chat_requests(px)) == 1
              and px.health()["active_compressions"] == 1, status)


def ceiling_env_case(root):
    print("  H. ceiling follows ROLLING_CONTEXT_FORWARD_CEILING")
    with Proxy(root, "ceiling-env", mock_env={"MOCK_TOKENS_FROM_SIZE": "1"},
               **dict(_OVER, ROLLING_CONTEXT_FORWARD_CEILING="50000")) as px:
        status, _ = post(px.port, conversation(30, "turn one"))
        check("a raised ceiling forwards what 4000 refused",
              status == 200 and len(chat_requests(px)) == 1, status)


def cold_case(root):
    print("  B. cold-wake compression")
    with Proxy(root, "cold", mock_env={"MOCK_TOKENS_FROM_SIZE": "1"},
               ROLLING_CONTEXT_TRIGGER="1000000", ROLLING_CONTEXT_COLD_GAP="1",
               ROLLING_CONTEXT_COLD_MIN_TOKENS="2000", ROLLING_CONTEXT_COLD_TARGET="300") as px:
        base = conversation(30, "turn one")
        post(px.port, base)
        check("warm first turn goes as-is", px.requests()[-1]["carries_summary"] is False)
        time.sleep(1.6)
        turn2 = base + [{"role": "assistant", "content": "did it"},
                        {"role": "user", "content": "back after a long idle"}]
        status, _ = post(px.port, turn2)
        reqs = px.requests()
        kinds = [r["compaction"] for r in reqs[1:]]
        check("compaction ran before the chat request was forwarded", kinds == [True, False], kinds)
        check("summarize call set no cache breakpoint",
              len(reqs) > 1 and reqs[1]["compaction"] and not reqs[1]["cache_control"])
        check("the cold request carried the summary and was small",
              status == 200 and reqs[-1]["carries_summary"]
              and reqs[-1]["convo_chars"] < len(json.dumps(turn2)) * 0.25,
              f"{reqs[-1]['convo_chars']} vs {len(json.dumps(turn2))}")

        post(px.port, turn2 + [{"role": "assistant", "content": "ok"},
                               {"role": "user", "content": "right away"}])
        check("a warm follow-up does not compress again",
              sum(r["compaction"] for r in px.requests()) == 1)


def usage_case(root, report):
    label = "on" if report else "off (default)"
    print(f"  C. real-usage reporting {label}")
    knobs = {"ROLLING_CONTEXT_TRIGGER": "1000", "ROLLING_CONTEXT_TARGET": "300"}
    if report:
        knobs["ROLLING_CONTEXT_REPORT_REAL_USAGE"] = "1"
    with Proxy(root, f"usage-{label[:3]}", mock_env={"MOCK_TOKENS_FROM_SIZE": "1"}, **knobs) as px:
        base = conversation(30, "turn one")
        post(px.port, base)
        check("compression stored before the next turn", px.summary_ready())
        turn2 = base + [{"role": "assistant", "content": "did it"},
                        {"role": "user", "content": "turn two"}]
        status, body = post(px.port, turn2)
        events = [json.loads(l[6:]) for l in body.split("\n") if l.startswith("data: ")]
        start = next((e for e in events if e["type"] == "message_start"), {})
        usage = start.get("message", {}).get("usage", {})
        sent = px.requests()[-1]
        check("turn two was injected", sent["carries_summary"])
        check("stream otherwise intact",
              [e["type"] for e in events][-1] == "message_stop"
              and any(e.get("delta", {}).get("text") == "ok" for e in events))
        hidden = usage.get("cache_read_input_tokens", 0)
        if report:
            removed = (len(json.dumps(turn2)) - sent["convo_chars"]) // 4
            check("removed tokens reported as cache reads",
                  removed * 0.5 < hidden < removed * 2, f"hidden={hidden} removed~{removed}")
            check("input_tokens untouched", usage.get("input_tokens") == sent["convo_chars"] // 4)
        else:
            check("usage passed through unchanged", hidden == 0, hidden)


# Runs inside proxy/ with `import server`; prints {label: passed} as JSON.
_UNIT_PROBE = r'''
import json, threading, server
from server import _UsageRewriter

def run(stream, step):
    r, out = _UsageRewriter(100), b""
    for i in range(0, len(stream), step):
        out += r.feed(stream[i:i + step])
    return out + r.flush()

def data(out):
    parsed = []
    for line in out.decode().split("\n"):
        if line.startswith("data:"):
            try:
                parsed.append(json.loads(line[5:]))
            except ValueError:
                parsed.append(None)
    return parsed

start = {"type": "message_start", "message": {"usage": {"input_tokens": 5, "cache_read_input_tokens": 1}}}
delta = {"type": "message_delta", "usage": {"output_tokens": 2, "cache_read_input_tokens": 1}}
res = {}
res["default forward ceiling is 800K estimated"] = server.FORWARD_CEILING == 800000

crlf = "".join(f"event: {e['type']}\r\ndata:{json.dumps(e)}\r\n\r\n"
               for e in (start, {"type": "ping"})).encode()
outs = [run(crlf, n) for n in (1, 7, len(crlf))]
res["CRLF stream: start event rewritten, any chunking"] = all(
    data(o)[0]["message"]["usage"]["cache_read_input_tokens"] == 101 for o in outs)
res["CRLF stream: nothing lost, LF out"] = all(
    b"\r" not in o and [d["type"] for d in data(o)] == ["message_start", "ping"] for o in outs)

cr_eof = f"event: message_delta\rdata: {json.dumps(delta)}\r\r".encode()
out = run(cr_eof, len(cr_eof))
res["CR-terminated last event rewritten at EOF"] = (
    data(out) and data(out)[0]["usage"]["cache_read_input_tokens"] == 101)

body = json.dumps(start)
cut = body.index(",") + 1
split = f"event: message_start\nid: 7\ndata: {body[:cut]}\ndata:{body[cut:]}\n\n".encode()
out = run(split, 5)
res["multi-line data: payload joined and rewritten"] = (
    len(data(out)) == 1 and data(out)[0]["message"]["usage"]["cache_read_input_tokens"] == 101)
res["multi-line data: other fields kept"] = (
    out.startswith(b"event: message_start\nid: 7\n") and out.endswith(b"\n\n"))

partial = b"event: message_start\ndata: {\"type\": \"message_start\""
res["an incomplete last event passes through untouched"] = run(partial, 9) == partial

# Admission: a stored summary that no longer matches (a rewind) must not
# count as "already compressed" and defer this conversation behind the cap.
server.MAX_CONCURRENT_COMPACTIONS = 1
gate = threading.Event()
server._do_background_compression = lambda *a, **k: gate.wait(10)
busy = server.store.add(); busy["owner"] = "other"
busy["thread"] = threading.Thread(target=gate.wait, args=(10,), daemon=True); busy["thread"].start()
stale = server.store.add(); stale["owner"] = "me"
stale["prefix"] = server.compressor._summary_pair("old summary")
plain = [{"role": "user", "content": "rewound branch"}]
injected = server.compressor._summary_pair("s") + plain
res["injected summary: refresh deferred at the soft cap"] = (
    server._start_compression("me", injected, {}, 10, {}, "probe") is None)
res["no injected summary (stale entry only): admitted under the hard cap"] = (
    server._start_compression("me", plain, {}, 10, {}, "probe") is not None)
gate.set()
print(json.dumps(res))
'''


def unit_case(root):
    print("  D. SSE usage rewriter and admission (in-process)")
    home = fake_home(os.path.join(root, "unit"), {})
    out = subprocess.run([sys.executable, "-c", _UNIT_PROBE], cwd=PROXY,
                         capture_output=True, text=True, env=clean_env(home), timeout=60)
    if out.returncode != 0:
        check("probe ran", False, (out.stderr.strip().splitlines() or ["?"])[-1])
        return
    for label, ok in json.loads(out.stdout.strip().splitlines()[-1]).items():
        check(label, ok)


def main():
    print("forward bounds, cold wakes, real usage")
    with tempfile.TemporaryDirectory() as root:
        ceiling_case(root)
        ceiling_failure_case(root)
        ceiling_cap_case(root, "MAX_REFUSALS", "2", 2)
        ceiling_cap_case(root, "MAX_WAIT", "1", 1)
        ceiling_env_case(root)
        cold_case(root)
        usage_case(root, report=True)
        usage_case(root, report=False)
        unit_case(root)
    if _fails:
        print(f"\n{_fails} FAILED")
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
