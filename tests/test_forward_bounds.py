#!/usr/bin/env python3
"""Live-proxy regressions for what the proxy forwards and reports.

  A. Forward ceiling: a request estimated over ROLLING_CONTEXT_FORWARD_CEILING
     is never sent upstream (it used to go at ~1M tokens whenever compression
     failed). The client gets Anthropic's "prompt is too long: N tokens > M"
     so Claude Code compacts, a compression starts, and the next turn — now
     injected and under the ceiling — goes through. count_tokens is exempt.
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

    def summary_ready(self, timeout=30):
        """Wait until a compression is stored and no worker is still running."""
        def ready():
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                h = json.loads(r.read())
            return h["stored_compressions"] >= 1 and h["active_compressions"] == 0
        return wait_for(ready, timeout)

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
    # ~25K chars of history ≈ 6K estimated tokens, over a 4K ceiling.
    with Proxy(root, "ceiling", mock_env={"MOCK_TOKENS_FROM_SIZE": "1"},
               ROLLING_CONTEXT_FORWARD_CEILING="4000", ROLLING_CONTEXT_TRIGGER="1000",
               ROLLING_CONTEXT_TARGET="300") as px:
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
        chat = [r for r in px.requests() if not r["compaction"] and "count_tokens" not in r["path"]]
        check("next turn forwarded, compressed", status == 200 and chat and chat[-1]["carries_summary"],
              status)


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


def main():
    print("forward bounds, cold wakes, real usage")
    with tempfile.TemporaryDirectory() as root:
        ceiling_case(root)
        cold_case(root)
        usage_case(root, report=True)
        usage_case(root, report=False)
    if _fails:
        print(f"\n{_fails} FAILED")
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
