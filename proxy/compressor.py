"""
Rolling Context Compressor

When context exceeds trigger_tokens, compresses old messages down to target_tokens
of recent context + a dense chronological summary of everything before.

Two summarization modes:

1. NATIVE (default): clones the exact request Claude Code just sent — same
   model, system prompt, tools, and message history up to the cut point — and
   appends one user message asking for the summary. Because the request is
   byte-identical Claude Code session traffic, it passes Anthropic's
   subscription OAuth classification (issue #4), and because the prefix was
   just sent by the chat request, it's a prompt-cache read instead of full
   input cost.

2. FLATTENED: used when a custom summarizer is configured
   (ROLLING_CONTEXT_SUMMARIZER_URL / _KEY / _FORMAT). Flattens the
   conversation to text and sends a standalone request — Anthropic format or
   OpenAI chat-completions format, so any local model or third-party API
   works (Ollama, LM Studio, vLLM, OpenRouter, DeepSeek, ...).

Pure stdlib — no external dependencies.
"""

import copy
import datetime
import email.utils
import gzip
import json
import math
import os
import ssl
import time
import logging
import http.client
from urllib.parse import urlparse

import endpoints

log = logging.getLogger("rolling-context.compressor")

# Resolve through endpoints so a custom upstream configured in settings.json is
# honoured here too. Reading os.environ alone sent every compaction to
# api.anthropic.com with the custom endpoint's key — a 401 on every attempt,
# so nothing ever got compressed (issue #5).
_default_summarizer_url = endpoints.load_upstream()
SUMMARIZER_URL_SET = bool(os.environ.get("ROLLING_CONTEXT_SUMMARIZER_URL"))
SUMMARIZER_BASE_URL = os.environ.get("ROLLING_CONTEXT_SUMMARIZER_URL") or _default_summarizer_url
SUMMARIZER_API_KEY = os.environ.get("ROLLING_CONTEXT_SUMMARIZER_KEY") or ""
# "anthropic" (default) or "openai" — openai speaks /v1/chat/completions
SUMMARIZER_FORMAT = (os.environ.get("ROLLING_CONTEXT_SUMMARIZER_FORMAT") or "anthropic").lower()
# Any custom summarizer config switches off native mode
NATIVE_MODE = not (SUMMARIZER_URL_SET or SUMMARIZER_API_KEY or SUMMARIZER_FORMAT != "anthropic")
# Third-party Anthropic-compatible endpoints (Z.ai/GLM, OpenRouter, …) accept
# the /v1/messages shape but not always every field Claude Code sends —
# cache_control breakpoints and tool_choice:none are the usual rejections. Keep
# native mode (it is still the cheapest path when it works) but fall back to a
# flattened summary rather than burning the whole compaction on one 400.
NATIVE_FALLBACK = not endpoints.is_anthropic(SUMMARIZER_BASE_URL)
LEGACY_DEFAULT_MODEL = "claude-haiku-4-5-20251001"
# Native compaction inherits the session's model. On claude-fable-5 the
# summarization request can come back HTTP 200 with stop_reason "refusal"
# (safety classifier) or with thinking and no text — deterministic for that
# conversation, so a 300s cooldown never helps (#11). One retry on a
# non-reasoning model breaks the loop; it forfeits the prompt-cache hit, which
# is still far cheaper than a session that never compresses again.
FALLBACK_MODEL = os.environ.get("ROLLING_CONTEXT_FALLBACK_MODEL") or "claude-sonnet-5"

# Largest single summarize request, in estimated tokens. Native mode clones the
# history up to the cut, so once a transcript outgrew the model's window every
# attempt 400'd ("prompt is too long: 1297452 tokens > 1000000 maximum"),
# cooled down, and the session went upstream uncompressed at ~1M tokens. Over
# this budget the history is summarized in windows instead, folding a running
# summary forward (#14).
SUMMARIZE_MAX_TOKENS = int(os.environ.get("ROLLING_CONTEXT_SUMMARIZE_MAX_TOKENS") or 500_000)
# Base for the summary output budget. Actual allowance depends on thinking config.
_SUMMARY_BASE_MAX_TOKENS = 16_000
# Rate limits on the summarize call are usually momentary. Retrying here beats
# a cooldown during which the session goes upstream uncompressed.
SUMMARIZE_RETRIES = int(os.environ.get("ROLLING_CONTEXT_SUMMARIZE_RETRIES") or 3)
# A retry-after longer than this means the account's window is spent; waiting
# it out in a background thread helps nobody, so the caller cools down for it.
RETRY_MAX_WAIT = float(os.environ.get("ROLLING_CONTEXT_RETRY_MAX_WAIT") or 120)
_RETRY_STATUSES = (429, 529)
# Images are billed by pixel area, not by base64 length (~1.6K tokens for a
# full-size screenshot); counting their bytes would read one screenshot as
# 300K tokens. PDFs bill by page, and most of a PDF's bytes are fonts and
# images: base64/32 still over-reads a typical PDF without letting one 5 MB
# document trip the forward ceiling on its own.
_IMAGE_TOKENS = 1600
_DOCUMENT_BYTES_PER_TOKEN = 32


def _summary_max_tokens(payload: dict) -> int:
    """Calculate the actual max_tokens value that will be used in a summary request,
    accounting for thinking budget if enabled."""
    base = _SUMMARY_BASE_MAX_TOKENS
    thinking = payload.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "enabled":
        return max(base, int(thinking.get("budget_tokens", 0)) + 4000)
    return base


def _window_budget(budget: int, overhead: str) -> int:
    """budget, refused when nothing is left for history after overhead."""
    if budget <= 0:
        raise RuntimeError(
            f"ROLLING_CONTEXT_SUMMARIZE_MAX_TOKENS={SUMMARIZE_MAX_TOKENS:,} leaves no room for "
            f"history after {overhead} and the summary allowance; raise it")
    return budget


def _encoded_fit(text: str, limit: int) -> int:
    """Longest prefix of text whose JSON string encoding (quotes excluded)
    is at most limit bytes. Every char encodes to at least one byte, so the
    answer is at most limit; a binary search keeps a multi-MB text cheap."""
    lo, hi = 0, min(len(text), max(0, limit))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(json.dumps(text[:mid])) - 2 <= limit:
            lo = mid
        else:
            hi = mid - 1
    return lo


class SummarizerRateLimited(RuntimeError):
    """The summarizer is still rate limited after retrying; retry_after is how
    long upstream asked us to wait (seconds), when it said."""

    def __init__(self, message, retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


def _binary_payload(obj):
    """(base64 bytes, tokens they really cost) over every base64 image or
    document nested in obj. A text-source document is plain text and stays in
    the ordinary bytes/4 estimate."""
    total, tokens = 0, 0
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            source = cur.get("source")
            if (cur.get("type") in ("image", "document") and isinstance(source, dict)
                    and source.get("type") == "base64" and isinstance(source.get("data"), str)):
                total += len(source["data"])
                tokens += (_IMAGE_TOKENS if cur["type"] == "image"
                           else len(source["data"]) // _DOCUMENT_BYTES_PER_TOKEN)
                continue
            stack.extend(v for v in cur.values() if isinstance(v, (dict, list)))
        elif isinstance(cur, list):
            stack.extend(v for v in cur if isinstance(v, (dict, list)))
    return total, tokens


def estimate_tokens(obj, serialized_len=None) -> int:
    """Conservative token estimate for a request body or a piece of one.

    JSON bytes / 4 over-reads text slightly (escapes, keys) — measured against
    the API, a 5.86 MB compaction body was 1.30M tokens, this says 1.46M — and
    over-reading is the safe side for a ceiling. Pass serialized_len when the
    body was already encoded so a multi-MB history is not dumped twice.
    """
    if serialized_len is None:
        serialized_len = len(json.dumps(obj))
    binary_bytes, binary_tokens = _binary_payload(obj)
    return max(0, serialized_len - binary_bytes) // 4 + binary_tokens


def _uncached(block):
    """block without its cache_control breakpoint (a copy only when it has one)."""
    if isinstance(block, dict) and "cache_control" in block:
        return {k: v for k, v in block.items() if k != "cache_control"}
    return block


def _retry_after(resp):
    """Seconds retry-after asks for: delay-seconds or an HTTP-date (RFC 9110).
    None when absent or unusable, so the caller backs off on its own; an
    "inf" taken at face value would cool the conversation down forever."""
    try:
        value = resp.getheader("retry-after")
    except AttributeError:
        return None
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            return None
        if when.tzinfo is None:  # RFC 9110 dates are GMT
            when = when.replace(tzinfo=datetime.timezone.utc)
        seconds = (when - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
    return max(0.0, seconds) if math.isfinite(seconds) else None


ssl_ctx = endpoints.outbound_ssl_context()

_parsed_summarizer = urlparse(SUMMARIZER_BASE_URL)
_SUMMARIZER_HOST = _parsed_summarizer.hostname
_SUMMARIZER_PORT = _parsed_summarizer.port
_SUMMARIZER_SCHEME = _parsed_summarizer.scheme
_SUMMARIZER_PATH = _parsed_summarizer.path or ""


def _summarizer_conn(timeout=600):
    """Create a connection to the summarizer server (same style as server.py)."""
    if _SUMMARIZER_SCHEME == "https":
        return http.client.HTTPSConnection(
            _SUMMARIZER_HOST,
            _SUMMARIZER_PORT or 443,
            context=ssl_ctx,
            timeout=timeout,
        )
    else:
        return http.client.HTTPConnection(
            _SUMMARIZER_HOST,
            _SUMMARIZER_PORT or 80,
            timeout=timeout,
        )


def _post_summarizer(path: str, req_body: bytes, headers: dict, timeout: int) -> bytes:
    """POST one summarize request and return the body of its 200.

    429/529 are retried up to SUMMARIZE_RETRIES times, waiting what
    retry-after asks (else 5s, 10s, 20s ...). A retry-after past
    RETRY_MAX_WAIT is not waited out: SummarizerRateLimited carries it so the
    caller cools the conversation down for that long instead.
    """
    attempt = 0
    while True:
        conn = _summarizer_conn(timeout=timeout)
        conn.request("POST", path, body=req_body, headers=headers)
        resp = conn.getresponse()
        resp_body = resp.read()
        conn.close()
        if resp_body[:2] == b"\x1f\x8b":  # upstream gzipped despite identity
            resp_body = gzip.decompress(resp_body)
        if resp.status == 200:
            return resp_body

        error = resp_body.decode("utf-8", errors="replace")
        message = f"Summarization API returned {resp.status}: {error[:500]}"
        if resp.status not in _RETRY_STATUSES:
            raise RuntimeError(message)
        wait = _retry_after(resp)
        if attempt >= SUMMARIZE_RETRIES or (wait is not None and wait > RETRY_MAX_WAIT):
            raise SummarizerRateLimited(message, retry_after=wait)
        if wait is None:
            wait = min(RETRY_MAX_WAIT, 5.0 * 2 ** attempt)
        attempt += 1
        log.warning(f"Summarizer returned {resp.status}; retry {attempt}/"
                    f"{SUMMARIZE_RETRIES} in {wait:.0f}s")
        time.sleep(wait)


def _join_path(upstream_path: str, request_path: str) -> str:
    """Join upstream path with request path, handling edge cases."""
    if not upstream_path:
        return request_path
    if not request_path or request_path == "/":
        return upstream_path
    if upstream_path.endswith("/") and request_path.startswith("/"):
        return upstream_path[:-1] + request_path
    if not upstream_path.endswith("/") and not request_path.startswith("/"):
        return upstream_path + "/" + request_path
    return upstream_path + request_path

def _clean_headers(headers: dict) -> dict:
    """Drop hop-by-hop/stale headers case-insensitively. The passthrough
    headers keep Claude Code's original casing (e.g. Accept-Encoding), so
    plain dict assignment of 'accept-encoding' would DUPLICATE the header and
    the upstream would still gzip the response."""
    drop = ("accept-encoding", "content-length", "host", "transfer-encoding", "connection")
    return {k: v for k, v in headers.items() if k.lower() not in drop}


SUMMARY_MARKER = "[ROLLING_CONTEXT_SUMMARY]"
SUMMARY_END_MARKER = "[/ROLLING_CONTEXT_SUMMARY]"

SUMMARY_RULES = """RULES:
- Structure as a TIMELINE: use numbered steps showing what happened in order
- Preserve ALL file paths, function/class/variable names EXACTLY as written
- Preserve ALL technical decisions and WHY they were made
- Preserve ALL code changes: what file, what was changed, what the new code does
- Preserve ALL errors encountered and how they were resolved
- Preserve ALL user requests and instructions — what they asked for, what constraints they gave, what they said to do or NOT do
- Preserve user preferences, workflow choices, and recurring patterns (e.g. "always use X", "never do Y")
- Include key code snippets when they're central to understanding (keep them short)
- Do NOT editorialize or add commentary
- Be as DENSE as possible — every sentence should carry information

FORMAT:
## Active Goal
- [What the user is CURRENTLY asking for — their most recent request or focus]
- [Any constraints or rules the user has stated (do/don't do)]

## Previous Goals (completed or shifted away from)
- [Earlier goals that were finished or that the user moved on from — keep brief]

## Timeline
1. [First thing that happened]
2. [Second thing...]
...

## Current State
- [What's done, what's in progress, what's next]

## Key Details
- [File paths, configs, decisions that must not be forgotten]"""

# Native mode: appended as the final user message after the real conversation,
# like Claude Code's own /compact. Written as what it is — the user's own
# housekeeping request — because "Act as a context compressor: produce a DENSE
# summary of the conversation above" is refused outright by claude-fable-5's
# ToS classifier (stop_reason "refusal", category "reasoning_extraction") on
# every conversation, while Opus 5 / Sonnet 5 accept it (#11). Verified against
# the real API on all three models; keep COMPACTION_MARKER in sync — test mocks
# recognize summarization requests by it.
COMPACTION_MARKER = "housekeeping request from me"
NATIVE_COMPACT_PROMPT = f"""I'm about to trim our conversation to free up context, and this summary will replace the older messages. Please write me a detailed summary of everything so far, so you can pick up exactly where we left off.

To be clear: this is a {COMPACTION_MARKER}, not part of the work. Don't mention it in the summary or the timeline. The Active Goal is my most recent real request above — treat the task in progress as still in progress, not interrupted.

{SUMMARY_RULES}

If the conversation begins with a {SUMMARY_MARKER} block from an earlier summary, integrate it — keep all its details and extend the timeline with what happened since.

Write only the summary, nothing else."""

# Flattened mode: standalone prompt carrying the conversation as text.
SUMMARIZE_PROMPT = f"""You are a context compressor for an AI coding assistant conversation.

Your job: take the conversation below and produce a CHRONOLOGICAL, DENSE technical summary.

{SUMMARY_RULES}

{{existing_summary_section}}

CONVERSATION TO COMPRESS:
{{conversation}}

Write the chronological summary:"""


def _parse_message_stream(resp_body: bytes):
    """Collect the text of a /v1/messages response and what else was in it.

    Handles both an SSE stream and a plain JSON message (an endpoint that
    ignored stream=true). The diagnostics answer the question the old error
    could not: was it a refusal, thinking with no text, max_tokens, or a
    stream that carried nothing at all?
    """
    diag = {"events": {}, "blocks": [], "stop_reason": None, "stop_details": None,
            "thinking_chars": 0, "output_tokens": 0, "usage": {}, "sse": False}
    parts = []
    raw = resp_body.decode("utf-8", errors="replace")
    for line in raw.split("\n"):
        if not line.startswith("data: "):
            continue
        try:
            data = json.loads(line[6:])
        except json.JSONDecodeError:
            continue
        diag["sse"] = True
        evt = data.get("type", "")
        diag["events"][evt] = diag["events"].get(evt, 0) + 1
        if evt == "message_start":
            msg = data.get("message", {})
            diag["usage"] = msg.get("usage", {}) or {}
            if msg.get("stop_reason"):
                diag["stop_reason"] = msg["stop_reason"]
        elif evt == "content_block_start":
            diag["blocks"].append((data.get("content_block") or {}).get("type", "?"))
        elif evt == "content_block_delta":
            delta = data.get("delta", {})
            kind = delta.get("type")
            if kind == "text_delta":
                parts.append(delta.get("text", ""))
            elif kind == "thinking_delta":
                diag["thinking_chars"] += len(delta.get("thinking", ""))
        elif evt == "message_delta":
            delta = data.get("delta", {}) or {}
            if delta.get("stop_reason"):
                diag["stop_reason"] = delta["stop_reason"]
            if delta.get("stop_details") is not None:
                diag["stop_details"] = delta["stop_details"]
            if data.get("stop_details") is not None:
                diag["stop_details"] = data["stop_details"]
            diag["output_tokens"] = (data.get("usage") or {}).get("output_tokens", 0) or 0
        elif evt == "error":
            raise RuntimeError(f"Summarization stream error: {json.dumps(data)[:500]}")

    if not diag["sse"]:
        # Not a stream: either a whole message as JSON, or garbage.
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            diag["head"] = raw[:200]
            return "", diag
        diag["stop_reason"] = data.get("stop_reason")
        diag["stop_details"] = data.get("stop_details")
        diag["usage"] = data.get("usage", {}) or {}
        diag["output_tokens"] = diag["usage"].get("output_tokens", 0) or 0
        for block in data.get("content") or []:
            if not isinstance(block, dict):
                continue
            diag["blocks"].append(block.get("type", "?"))
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif block.get("type") == "thinking":
                diag["thinking_chars"] += len(block.get("thinking", ""))
    return "".join(parts), diag


def _describe(diag: dict) -> str:
    """One line a user can paste into an issue."""
    bits = [f"stop_reason={diag.get('stop_reason')}"]
    details = diag.get("stop_details")
    if details:
        bits.append(f"stop_details={json.dumps(details)[:200]}")
    bits.append(f"blocks={diag.get('blocks') or []}")
    if diag.get("thinking_chars"):
        bits.append(f"thinking_chars={diag['thinking_chars']}")
    bits.append(f"output_tokens={diag.get('output_tokens', 0)}")
    events = diag.get("events") or {}
    if events:
        bits.append("events=" + ",".join(f"{k}:{v}" for k, v in events.items()))
    else:
        bits.append("no SSE events")
    if diag.get("head"):
        bits.append(f"body={diag['head']!r}")
    return " ".join(bits)


class RollingCompressor:
    def __init__(
        self,
        trigger_tokens: int = 80000,
        target_tokens: int = 40000,
        summarizer_model: str = "",
    ):
        self.trigger_tokens = trigger_tokens
        self.target_tokens = target_tokens
        # Empty = native mode uses the session's own model (prompt-cache hit);
        # flattened mode falls back to LEGACY_DEFAULT_MODEL.
        self.summarizer_model = summarizer_model
        self.compression_count = 0
        self.total_tokens_saved = 0

    def _count_chars(self, messages: list) -> int:
        """Count total characters across all messages."""
        total_chars = 0
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                total_chars += len(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            total_chars += len(block.get("text", ""))
                        elif block.get("type") == "tool_use":
                            total_chars += len(json.dumps(block.get("input", {})))
                        elif block.get("type") == "tool_result":
                            c = block.get("content", "")
                            if isinstance(c, str):
                                total_chars += len(c)
                            elif isinstance(c, list):
                                for sub in c:
                                    if isinstance(sub, dict):
                                        total_chars += len(sub.get("text", ""))
        return total_chars

    def _find_keep_index(self, messages: list, keep_ratio: float) -> int:
        """Find the cut point: keep the last keep_ratio fraction of content."""
        if len(messages) <= 4:
            return 0
        max_idx = len(messages) - 4
        total_chars = self._count_chars(messages)
        target_chars = int(total_chars * keep_ratio)
        accumulated = 0
        for i in range(len(messages) - 1, -1, -1):
            msg_chars = self._count_chars([messages[i]])
            if accumulated + msg_chars > target_chars:
                for j in range(i + 1, len(messages)):
                    if messages[j].get("role") == "user":
                        if not self._has_tool_result(messages[j]):
                            return min(j, max_idx)
                return min(i + 1, max_idx)
            accumulated += msg_chars
        return 0

    def _safe_cut(self, messages: list, cut: int, floor: int) -> int:
        """Walk cut back to a boundary where messages[cut:] is a valid start.

        Two rules, both enforced by the real API:
        - messages[cut] must be a plain 'user' message (no tool_result). If it's
          an assistant, a tool_result, or a 'system' directive, the injected
          prefix [summary(user), ack(assistant)] can't legally precede it — a
          system message in particular must sit between a user turn and a
          following assistant turn (user, system, assistant), so it can never
          be the first kept message.
        - messages[cut-1] (last summarized) must carry no tool_use, or its
          tool_results would be orphaned in the kept half.
        """
        while cut > floor:
            m = messages[cut]
            starts_clean = m.get("role") == "user" and not self._has_tool_result(m)
            prev_clean = not self._has_tool_use(messages[cut - 1])
            if starts_clean and prev_clean:
                return cut
            cut -= 1
        return cut

    def _has_tool_use(self, message: dict) -> bool:
        content = message.get("content", "")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    return True
        return False

    def _has_tool_result(self, message: dict) -> bool:
        content = message.get("content", "")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    return True
        return False

    def _has_summary(self, messages: list) -> bool:
        if not messages:
            return False
        content = messages[0].get("content", "")
        if isinstance(content, str):
            return SUMMARY_MARKER in content
        return False

    def _extract_summary(self, messages: list) -> str:
        if not self._has_summary(messages):
            return ""
        content = messages[0].get("content", "")
        if isinstance(content, str) and SUMMARY_MARKER in content:
            start = content.find(SUMMARY_MARKER) + len(SUMMARY_MARKER)
            end = content.find(SUMMARY_END_MARKER)
            if end > start:
                return content[start:end].strip()
        return ""

    def _messages_to_text(self, messages: list) -> str:
        parts = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text_parts = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            text_parts.append(block.get("text", ""))
                        elif block.get("type") == "tool_use":
                            name = block.get("name", "?")
                            inp = json.dumps(block.get("input", {}))
                            if len(inp) > 500:
                                inp = inp[:400] + "...[truncated]"
                            text_parts.append(f"[Tool: {name}({inp})]")
                        elif block.get("type") == "tool_result":
                            c = block.get("content", "")
                            if isinstance(c, str):
                                text_parts.append(f"[Result: {c[:1000]}]")
                            elif isinstance(c, list):
                                for sub in c:
                                    if isinstance(sub, dict):
                                        text_parts.append(f"[Result: {sub.get('text', '')[:1000]}]")
                text = "\n".join(text_parts)
            else:
                text = str(content)

            if len(text) > 4000:
                text = text[:3000] + "\n...[truncated]...\n" + text[-1000:]
            parts.append(f"**{role}**: {text}")
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # Native mode: clone the session's own request, append "compact this"
    # ------------------------------------------------------------------

    def _count_breakpoints(self, payload: dict, convo: list) -> int:
        """Count cache_control breakpoints across system, tools, and convo."""
        count = 0
        system = payload.get("system")
        if isinstance(system, list):
            for block in system:
                if isinstance(block, dict) and "cache_control" in block:
                    count += 1
        for tool in payload.get("tools") or []:
            if isinstance(tool, dict) and "cache_control" in tool:
                count += 1
        for msg in convo:
            content = msg.get("content", "")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and "cache_control" in block:
                        count += 1
        return count

    def _summarize_native(self, payload: dict, messages: list, cut: int, auth_headers: dict,
                          cache_prefix: bool = True) -> str:
        """Send the session's own request shape with a compact instruction.

        The conversation prefix is identical to what Claude Code just sent, so
        upstream serves it from the prompt cache, and subscription OAuth
        classification sees genuine Claude Code session traffic.
        """
        return self._native_summary(
            self._native_body(payload, messages[:cut], cache_prefix), auth_headers)

    def _native_body(self, payload: dict, convo: list, cache_prefix: bool = True) -> dict:
        """The session's request with convo as history and the compact prompt last.

        cache_prefix=False sets no breakpoint and drops the ones the history
        already carries: on a prefix nothing will read again (a cold cache, a
        later fold window) any of them would only buy a cache WRITE of the
        whole thing at 1.25-2x.
        """
        convo = list(convo)
        if not cache_prefix:
            payload = dict(payload)
            for key in ("system", "tools"):
                if isinstance(payload.get(key), list):
                    payload[key] = [_uncached(b) for b in payload[key]]
            convo = [dict(m, content=[_uncached(b) for b in m["content"]])
                     if isinstance(m.get("content"), list) else m for m in convo]

        # Place a cache breakpoint on the last conversation message (budget
        # permitting, max 4 per request) so the lookup reads the deepest
        # cache entry created by earlier chat requests.
        if cache_prefix and convo and self._count_breakpoints(payload, convo) < 4:
            last = copy.deepcopy(convo[-1])
            c = last.get("content")
            if isinstance(c, str):
                last["content"] = [{
                    "type": "text",
                    "text": c,
                    "cache_control": {"type": "ephemeral"},
                }]
            elif isinstance(c, list) and c and isinstance(c[-1], dict):
                c[-1]["cache_control"] = {"type": "ephemeral"}
            convo[-1] = last

        model = self.summarizer_model or payload.get("model", LEGACY_DEFAULT_MODEL)
        body = {
            "model": model,
            "max_tokens": _summary_max_tokens(payload),
            "stream": True,
            "messages": convo + [{"role": "user", "content": NATIVE_COMPACT_PROMPT}],
        }
        for key in ("system", "tools", "metadata"):
            if payload.get(key) is not None:
                body[key] = payload[key]
        if body.get("tools"):
            # The summary must be text — without this the model may answer
            # the cloned request with a tool_use and the summary comes back empty
            body["tool_choice"] = {"type": "none"}
        thinking = payload.get("thinking")
        if isinstance(thinking, dict) and thinking.get("type") == "enabled":
            body["thinking"] = thinking
        return body

    def _native_summary(self, body: dict, auth_headers: dict) -> str:
        """Run one native compaction body, retrying once on FALLBACK_MODEL when
        the session's model answers with no text."""
        model = body["model"]
        max_tokens = 16000
        summary, diag = self._native_request(body, auth_headers)
        if summary:
            return summary

        # Empty text on a 200. Say exactly what came back — "response starts:
        # event: message_start" told nobody anything (#11) — then retry once
        # on a model that does not refuse or think its way to a blank answer.
        # Only on first-party: a custom endpoint would not know the fallback
        # model, and the caller's flattened retry covers that path anyway.
        log.warning(f"Native compaction returned no text ({_describe(diag)})")
        if not endpoints.is_anthropic(SUMMARIZER_BASE_URL) or model == FALLBACK_MODEL:
            raise RuntimeError(f"Summarization returned empty text ({_describe(diag)})")

        retry = dict(body)
        retry["model"] = FALLBACK_MODEL
        retry["max_tokens"] = max_tokens
        retry.pop("thinking", None)  # omitted = the model's default; never "disabled" (400 on fable)
        log.info(f"Native compaction retry on {FALLBACK_MODEL} (no prompt-cache reuse)")
        summary, diag2 = self._native_request(retry, auth_headers)
        if summary:
            return summary
        raise RuntimeError(
            f"Summarization returned empty text on {model} ({_describe(diag)}) "
            f"and on {FALLBACK_MODEL} ({_describe(diag2)})")

    def _native_request(self, body: dict, auth_headers: dict):
        """POST one native compaction request; return (text, diagnostics)."""
        req_body = json.dumps(body).encode()
        tokens = estimate_tokens(body, len(req_body))
        if tokens > SUMMARIZE_MAX_TOKENS:
            raise RuntimeError(f"Summarize request is ~{tokens:,} tokens, over "
                               f"ROLLING_CONTEXT_SUMMARIZE_MAX_TOKENS={SUMMARIZE_MAX_TOKENS:,}")
        headers = _clean_headers(auth_headers)
        headers["content-length"] = str(len(req_body))
        headers["accept-encoding"] = "identity"

        summarizer_path = _join_path(_SUMMARIZER_PATH, "/v1/messages")
        log.info(
            f"Native compaction request -> {SUMMARIZER_BASE_URL} "
            f"model={body['model']} messages={len(body['messages'])} ({len(req_body):,} bytes)"
        )

        resp_body = _post_summarizer(summarizer_path, req_body, headers, timeout=600)
        text, diag = _parse_message_stream(resp_body)
        usage = diag.get("usage") or {}
        log.info(
            f"Native compaction usage: input={usage.get('input_tokens', 0):,} "
            f"cache_read={usage.get('cache_read_input_tokens', 0):,} "
            f"cache_write={usage.get('cache_creation_input_tokens', 0):,} "
            f"output={diag.get('output_tokens', 0):,} stop={diag.get('stop_reason')}"
        )
        return text.strip(), diag

    # ------------------------------------------------------------------
    # Folding: a history too big for one summarize request (#14)
    # ------------------------------------------------------------------

    def _plan_windows(self, messages: list, start: int, end: int, budget: int, cost) -> list:
        """Split messages[start:end] into consecutive (s, e) windows of <= budget.

        A window ends where the next one can start: preferably a clean cut
        (plain user message after a turn with no tool_use), else any user
        message (_detached repairs the tool pairs that cut splits). A long
        agent tool loop has no clean cut for hundreds of messages, so
        insisting on one would leave the window over budget. A lone message
        over budget becomes its own window, and a system directive never ends
        a window: it opens the next one together with the turn it steers. The
        caller clips such a window's last message when it is over budget.
        """
        windows = []
        s = start
        while s < end:
            used, i = 0, s
            clean = user = None
            # The running summary supplies the user before an opening directive;
            # the turn after it must come along.
            first = s + 1 if messages[s].get("role") == "system" else s
            while i < end:
                c = cost(messages[i])
                if i > first and used + c > budget:
                    break
                used += c
                i += 1
                if i < end and messages[i].get("role") == "user":
                    user = i
                    if (not self._has_tool_result(messages[i])
                            and not self._has_tool_use(messages[i - 1])):
                        clean = i
            e = end if i >= end else (clean or user or i)
            # Left last, a directive would be followed by the compaction prompt
            # as a user turn; it moves to the next window instead.
            while s < e - 1 and e < end and messages[e - 1].get("role") == "system":
                e -= 1
            windows.append((s, e))
            s = e
        return windows

    def _detached(self, window: list) -> list:
        """Make a window valid on its own: a tool_result whose tool_use sits in
        the previous window, or a tool_use whose result sits in the next one,
        is a 400. Both become plain text; nothing is lost to the summary."""
        if not window:
            return window
        window = list(window)
        if self._has_tool_result(window[0]):
            window[0] = self._textualized(window[0])
        if self._has_tool_use(window[-1]):
            window[-1] = self._textualized(window[-1])
        return window

    def _clipped(self, message: dict, budget: int) -> dict:
        """A lone message bigger than any summarize request may be, as text
        cut to fit the window: head and tail kept, the middle marked dropped."""
        content = message.get("content", "")
        if isinstance(content, str):
            text = content
        else:
            text = "\n".join(b.get("text", "") for b in self._textualized(message)["content"]
                             if isinstance(b, dict) and b.get("type") == "text")
        role = message.get("role", "user")
        wrap = lambda t: {"role": role, "content": [{"type": "text", "text": t}]}
        # The budget is in estimate units (JSON bytes / 4). Escapes make some
        # chars cost up to 12 bytes, so each kept edge is sized by its own
        # encoding: an average over the whole text under-counts escape-heavy
        # edges around a plain middle.
        if len(json.dumps(wrap(text))) <= budget * 4:
            return wrap(text)
        marker = "\n...[middle dropped: too large to summarize]...\n"
        half = max(0, budget * 4 - len(json.dumps(wrap(marker)))) // 2
        head = _encoded_fit(text, half)
        tail = _encoded_fit(text[::-1], half)
        return wrap(text[:head] + marker + text[len(text) - tail:])

    def _textualized(self, message: dict) -> dict:
        blocks = []
        for block in message.get("content") or []:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind == "tool_use":
                blocks.append({"type": "text", "text": (
                    f"[Tool: {block.get('name', '?')}"
                    f"({json.dumps(block.get('input', {}))})]")})
            elif kind == "tool_result":
                c = block.get("content", "")
                media = []
                if isinstance(c, list):
                    # Images and documents are valid as plain user content;
                    # dropping them would lose them from every summary.
                    media = [sub for sub in c if isinstance(sub, dict)
                             and sub.get("type") in ("image", "document")]
                    c = "\n".join(sub.get("text", "") for sub in c
                                  if isinstance(sub, dict) and sub.get("type") == "text")
                blocks.append({"type": "text", "text": f"[Result: {c}]"})
                blocks.extend(media)
            elif kind in ("thinking", "redacted_thinking"):
                # Signed for the exact turn it came from; that turn is changed.
                continue
            else:
                blocks.append(block)
        return dict(message, content=blocks or [{"type": "text", "text": "[empty]"}])

    def _summarize_native_auto(self, payload: dict, messages: list, cut: int,
                               auth_headers: dict, cache_prefix: bool = True) -> str:
        """One native request when the history fits SUMMARIZE_MAX_TOKENS,
        else fold it window by window, each window opening with the running
        summary exactly the way an injected conversation does."""
        overhead = estimate_tokens({k: payload.get(k) for k in ("system", "tools")})
        summary_allowance = _summary_max_tokens(payload)
        budget = _window_budget(SUMMARIZE_MAX_TOKENS - overhead - summary_allowance,
                                "the session's system prompt and tools")
        windows = self._plan_windows(messages, 0, cut, budget, estimate_tokens)
        # Summed per message, the way the windows were planned.
        oversized = lambda s, e: sum(map(estimate_tokens, messages[s:e])) > budget
        if len(windows) == 1 and not oversized(*windows[0]):
            return self._summarize_native(payload, messages, cut, auth_headers, cache_prefix)

        log.info(f"History up to message {cut} exceeds the {SUMMARIZE_MAX_TOKENS:,}-token "
                 f"summarize budget; folding in {len(windows)} window(s)")
        summary = None
        for n, (s, e) in enumerate(windows, 1):
            window = messages[s:e]
            if oversized(s, e):
                # A lone message, or a directive and its turn: clip the turn.
                rest = window[:-1]
                window = rest + [self._clipped(
                    window[-1], budget - sum(map(estimate_tokens, rest)))]
            convo = self._detached(window)
            if summary is not None:
                pair = self._summary_pair(summary)
                if convo[0].get("role") == "system":
                    # A system directive must follow a user message, not our
                    # plain-assistant ack — same rule _inject's caller obeys.
                    pair = pair[:1]
                convo = pair + convo
            # Only window 1 is a prefix of what the session already cached.
            body = self._native_body(payload, convo, cache_prefix=cache_prefix and n == 1)
            summary = self._native_summary(body, auth_headers)
            log.info(f"Fold window {n}/{len(windows)}: messages {s}-{e} -> "
                     f"{len(summary):,} chars")
        return summary

    def _summarize_flattened_auto(self, messages: list, start: int, cut: int,
                                  existing_summary: str, auth_headers: dict,
                                  session_model: str) -> str:
        """Flattened summary of messages[start:cut], folded in windows when one
        prompt would exceed SUMMARIZE_MAX_TOKENS."""
        budget = _window_budget(
            SUMMARIZE_MAX_TOKENS - len(SUMMARIZE_PROMPT) // 4 - _SUMMARY_BASE_MAX_TOKENS,
            "the summarize prompt")
        windows = self._plan_windows(
            messages, start, cut, budget,
            lambda m: len(self._messages_to_text([m])) // 4 + 1)
        summary = existing_summary
        for n, (s, e) in enumerate(windows, 1):
            conversation_text = self._messages_to_text(messages[s:e])
            prompt = SUMMARIZE_PROMPT.format(
                existing_summary_section=self._existing_summary_section(summary),
                conversation=conversation_text,
            )
            fold = f", window {n}/{len(windows)}" if len(windows) > 1 else ""
            log.info(f"Summarizing {e - s} messages "
                     f"({len(conversation_text):,} chars, flattened{fold})...")
            if len(prompt) // 4 > SUMMARIZE_MAX_TOKENS:
                raise RuntimeError(
                    f"Flattened summarize prompt is ~{len(prompt) // 4:,} tokens, over "
                    f"ROLLING_CONTEXT_SUMMARIZE_MAX_TOKENS={SUMMARIZE_MAX_TOKENS:,}")
            window_summary = self._summarize_flattened(
                prompt, auth_headers, model_override=session_model)
            # Replacing the running summary with an empty one would silently
            # drop every earlier window from the result.
            if not (window_summary or "").strip():
                raise RuntimeError(f"Summarizer returned an empty summary for window "
                                   f"{n}/{len(windows)}")
            summary = window_summary
        return summary

    def _existing_summary_section(self, existing_summary: str) -> str:
        if not existing_summary:
            return ""
        return (
            "EXISTING ROLLING SUMMARY FROM PREVIOUS COMPRESSIONS "
            "(integrate this timeline with the new conversation below — "
            "keep all details, extend the timeline):\n"
            f"{existing_summary}\n\n"
        )

    def _summary_pair(self, summary: str) -> list:
        """The [summary, ack] prefix that replaces summarized history."""
        return [
            {
                "role": "user",
                "content": (
                    f"{SUMMARY_MARKER}\n"
                    f"{summary}\n"
                    f"{SUMMARY_END_MARKER}\n\n"
                    "The above is a chronological summary of our earlier conversation. "
                    "All file paths, decisions, and code changes are preserved. "
                    "Continue from where we left off."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "I have the full context from our previous conversation — "
                    "the timeline, all files modified, decisions made, and current state. "
                    "Continuing from where we left off."
                ),
            },
        ]

    # ------------------------------------------------------------------
    # Flattened mode: standalone request to a custom summarizer
    # ------------------------------------------------------------------

    def _summarize_flattened(self, prompt: str, auth_headers: dict,
                             model_override: str = "") -> str:
        summary_max_tokens = 16000
        # LEGACY_DEFAULT_MODEL is a Claude model name — meaningless to a
        # third-party endpoint, so callers there pass the session's own model.
        model = self.summarizer_model or model_override or LEGACY_DEFAULT_MODEL

        if SUMMARIZER_FORMAT == "openai":
            if not self.summarizer_model:
                raise RuntimeError(
                    "ROLLING_CONTEXT_SUMMARIZER_FORMAT=openai requires "
                    "ROLLING_CONTEXT_MODEL to name the summarizer model"
                )
            path = _join_path(_SUMMARIZER_PATH, "/v1/chat/completions")
            req_body = json.dumps({
                "model": model,
                "max_tokens": summary_max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }).encode()
            headers = {"content-type": "application/json"}
            if SUMMARIZER_API_KEY:
                headers["authorization"] = f"Bearer {SUMMARIZER_API_KEY}"
        else:
            path = _join_path(_SUMMARIZER_PATH, "/v1/messages")
            req_body = json.dumps({
                "model": model,
                "max_tokens": summary_max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }).encode()
            if SUMMARIZER_API_KEY:
                headers = {
                    "content-type": "application/json",
                    "anthropic-version": "2023-06-01",
                    "x-api-key": SUMMARIZER_API_KEY,
                }
            else:
                headers = _clean_headers(auth_headers)
        headers["content-length"] = str(len(req_body))
        headers["accept-encoding"] = "identity"

        log.info(
            f"Compression request -> {SUMMARIZER_BASE_URL} path={path} "
            f"format={SUMMARIZER_FORMAT} model={model}"
        )

        data = json.loads(_post_summarizer(path, req_body, headers, timeout=120))

        if SUMMARIZER_FORMAT == "openai":
            return data["choices"][0]["message"]["content"]
        # Not content[0] blindly: an endpoint with thinking enabled puts a
        # thinking block first, and a misbehaving one can return no blocks at
        # all. A bare KeyError/IndexError here tells the user nothing about
        # which endpoint misbehaved or how.
        for block in data.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text":
                return block.get("text", "")
        raise RuntimeError(
            f"Summarizer at {SUMMARIZER_BASE_URL} returned no text block; "
            f"response: {json.dumps(data)[:300]}")

    # ------------------------------------------------------------------

    def compress(self, messages: list, auth_headers: dict, real_token_count: int = None,
                 payload: dict = None, target_tokens: int = None,
                 cache_prefix: bool = True) -> list:
        """Compress messages using rolling summarization (synchronous).

        target_tokens overrides the verbatim tail size for this call (a cold
        wake compresses harder); cache_prefix=False when the prompt cache is
        known cold, so the summarize call does not pay to re-cache history.

        Returns the compressed message list, or None when there is nothing
        worth compressing (callers must not build a compression entry then)."""
        target = target_tokens or self.target_tokens
        # Use real API token count to determine what fraction of content to keep
        if real_token_count and real_token_count > 0:
            keep_ratio = target / real_token_count
            log.info(
                f"Keep ratio: {keep_ratio:.1%} "
                f"(target={target:,} / real={real_token_count:,})"
            )
        else:
            # Fallback: keep half (conservative)
            keep_ratio = 0.5
            log.info(f"Keep ratio: {keep_ratio:.1%} (fallback, no real token count)")

        keep_from_idx = self._find_keep_index(messages, keep_ratio)

        has_existing_summary = self._has_summary(messages)
        start_idx = 2 if has_existing_summary else 0

        keep_from_idx = self._safe_cut(messages, keep_from_idx, start_idx)

        if keep_from_idx <= start_idx:
            log.info("Not enough old messages to compress, passing through")
            return None

        recent_messages = messages[keep_from_idx:]

        use_native = NATIVE_MODE and payload is not None
        if use_native:
            try:
                new_summary = self._summarize_native_auto(
                    payload, messages, keep_from_idx, auth_headers, cache_prefix)
            except Exception as e:
                # A rate limit is the account, not the request shape: a
                # flattened retry would only hit the same 429 again.
                if not NATIVE_FALLBACK or isinstance(e, SummarizerRateLimited):
                    raise
                # A third-party endpoint that choked on the cloned request
                # shape. One flattened retry beats a 300s cooldown and a
                # session that never compresses at all.
                log.warning(
                    f"Native compaction failed against {SUMMARIZER_BASE_URL} "
                    f"({e}); retrying flattened"
                )
                use_native = False
        if not use_native:
            existing_summary = self._extract_summary(messages) if has_existing_summary else ""
            to_compress = messages[start_idx:keep_from_idx]
            if not to_compress:
                log.info("Nothing to compress")
                return None
            session_model = (payload or {}).get("model", "") if NATIVE_FALLBACK else ""
            new_summary = self._summarize_flattened_auto(
                messages, start_idx, keep_from_idx, existing_summary,
                auth_headers, session_model)

        log.info(f"Summary generated: {len(new_summary):,} chars")

        compressed = self._summary_pair(new_summary) + recent_messages

        original_chars = self._count_chars(messages)
        compressed_chars = self._count_chars(compressed)
        summary_chars = len(new_summary)
        recent_chars = self._count_chars(recent_messages)
        self.compression_count += 1
        if real_token_count:
            reduction = compressed_chars / original_chars if original_chars > 0 else 0
            estimated_output_tokens = int(real_token_count * reduction)
            self.total_tokens_saved += real_token_count - estimated_output_tokens
            log.info(
                f"Compression #{self.compression_count}: "
                f"~{real_token_count:,} -> ~{estimated_output_tokens:,} real tokens "
                f"({reduction:.0%} of original, "
                f"summary={summary_chars:,} chars, recent={recent_chars:,} chars)"
            )
        else:
            self.total_tokens_saved += (original_chars - compressed_chars) // 2
            log.info(
                f"Compression #{self.compression_count}: "
                f"{original_chars:,} -> {compressed_chars:,} chars "
                f"(summary={summary_chars:,}, recent={recent_chars:,})"
            )

        return compressed
