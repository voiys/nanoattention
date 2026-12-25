#!/usr/bin/env python3
"""OpenAI-compatible chat adapter for Qwen4-35B-A3B (+ DFlash2) on `nano session`.

Supports Qwen4's chat template (`reasoning_effort` default `"low"`, `"off"`,
`"high"`, `"xhigh"`), live token-by-token SSE streaming when `"stream": true`,
full OpenAI sampling (`temperature`, `top_p`, `top_k`, `min_p`,
`presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`, `stop`)
plus optional `max_thinking_tokens` / `thinking_token_budget` enforcement,
vLLM-style remaining-context budget clamping, FIFO request queuing, native
`<tool_call><function=...>` and JSON fallback parsing via
`tools/qwen4_tool_protocol.py`, text-only tool-result reordering mirroring
`chat_template.jinja`, persistent exact token-ID splicing for multi-turn
KV/GDN/DFlash2 prefix cache reuse (safe under `temperature > 0` non-canonical
BPE splits), and optional LRU disk/RAM KV+GDN+DFlash2 cartridge caching
(`--cache-dir`).
"""
import argparse
import collections
import copy
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import queue
import select
import signal
import socket
import struct
import sys
import threading
import time
import uuid

_here = Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))
for _cand in (
    Path(__file__).resolve().parents[2] / "source-m1/tools",
    Path(__file__).resolve().parents[2] / "source/tools",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.append(str(_cand))

import codegraff_adapter as base
from codegraff_adapter import AdapterError, AdapterServer, Handler
from coding_multiturn import NativeSession, ProtocolError
import qwen4_tool_protocol

MODEL_ALIASES = frozenset({"flint", "qwen4", "qwen4-35b-a3b"})
EFFORTS = ("xhigh", "high", "low", "off")
DEFAULT_EFFORT = "low"
MAX_BODY = 32 * 1024 * 1024
MAX_QUEUE = 64
WARM_TOKENS = 64
KEEPALIVE_SECONDS = 2
SOFT_CANCEL_GRACE_SECONDS = 5.0
SENTINEL = "\x00recorded-{}\x00"
WRAPPER = "<|im_start|>assistant\n<think></think>{}<|im_end|>\n"

THINK_OPEN = qwen4_tool_protocol.THINK_OPEN
THINK_CLOSE = qwen4_tool_protocol.THINK_CLOSE
TOOL_OPEN = qwen4_tool_protocol.TOOL_OPEN
TOOL_CLOSE = qwen4_tool_protocol.TOOL_CLOSE
FN_PREFIX = qwen4_tool_protocol.FN_PREFIX
FN_CLOSE = qwen4_tool_protocol.FN_CLOSE
PARAM_PREFIX = qwen4_tool_protocol.PARAM_PREFIX
PARAM_CLOSE = qwen4_tool_protocol.PARAM_CLOSE
IM_END = qwen4_tool_protocol.IM_END
ENDOFTEXT = qwen4_tool_protocol.ENDOFTEXT


def _is_text_only_tool_content(content):
    if content is None or isinstance(content, str):
        return True
    if isinstance(content, list):
        return all(isinstance(part, str) or (isinstance(part, dict) and part.get("type") == "text") for part in content)
    return False


def reorder_tool_messages(messages):
    """Reorder contiguous text-only tool runs to match assistant tool_calls order."""
    out = []
    call_ids = []
    pending = []
    unresolved = False

    def flush_pending():
        nonlocal pending, unresolved
        if not pending:
            return
        if not unresolved:
            pending.sort(key=lambda item: item[0])
        for _, item in pending:
            out.append(item)
        pending = []
        unresolved = False

    for msg in messages:
        copied = copy.deepcopy(msg)
        if copied.get("role") != "tool":
            flush_pending()
            if copied.get("role") == "assistant":
                call_ids = []
                for call in copied.get("tool_calls") or []:
                    if isinstance(call, dict) and call.get("id") is not None:
                        call_ids.append(str(call["id"]))
            out.append(copied)
            continue

        if not _is_text_only_tool_content(copied.get("content")):
            unresolved = True
        cid = copied.get("tool_call_id")
        match_pos = None
        if cid is not None:
            cid_str = str(cid)
            for idx, call_id in enumerate(call_ids):
                if call_id == cid_str:
                    match_pos = idx
                    break
        if match_pos is None:
            unresolved = True
        pending.append((match_pos, copied))

    flush_pending()
    return out


def detect_draft_dir(checkpoint):
    """Auto-detect an adjacent DFlash2 draft directory if present."""
    ckpt = Path(checkpoint)
    candidates = [ckpt.parent / "qwen4-35b-a3b-dflash2", ckpt / "dflash2"]
    for cand in candidates:
        cfg_path = cand / "config.json"
        if not cand.is_dir() or not cfg_path.is_file():
            continue
        try:
            cfg = json.loads(cfg_path.read_text())
        except (OSError, ValueError):
            continue
        model_type = str(cfg.get("model_type", "")).lower()
        arch = " ".join(str(a) for a in (cfg.get("architectures") or [])).lower()
        if "target_layer_ids" in cfg or "dflash" in model_type or "dflash" in arch:
            return cand.resolve()
    return None


def default_preset_path():
    return Path(__file__).resolve().parent.parent / "src" / "mega" / "presets" / "qwen4.json"


def native_command(binary, checkpoint, context, *, knobs=None, draft=None):
    preset = Path(knobs) if knobs is not None else default_preset_path()
    command = [str(binary), "session", str(checkpoint), "--context", str(context), "--knobs", str(preset)]
    if draft is not None:
        command += ["--draft", str(draft)]
    return command


THINKING_BUDGET_FIELDS = (
    "max_thinking_tokens",
    "thinking_token_budget",
    "thinking_budget",
    "thinking_budget_tokens",
)
DRY_FIELDS = (
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
    "dry_sequence_breakers",
    "loop_breaker_repeats",
)


def extract_stop_sequences(payload):
    """Extract and validate OpenAI `stop` sequences (string or list of up to 16 strings)."""
    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}
    raw = payload["stop"] if "stop" in payload else extra.get("stop")
    if raw is None or raw == "" or raw == []:
        return ()
    if isinstance(raw, str):
        return (raw,)
    if not isinstance(raw, list) or not all(isinstance(s, str) for s in raw):
        raise AdapterError("stop must be a string or array of strings")
    stops = []
    for s in raw:
        if s and s not in stops:
            stops.append(s)
    if len(stops) > 16:
        raise AdapterError("at most 16 stop sequences are supported")
    return tuple(stops)


def extract_sampling_options(payload, effort=None):
    """Extract caller-supplied OpenAI/Qwen4 sampling & thinking-budget options.

    Omitted parameters default to pure deterministic greedy (`temperature=0`,
    `top_p=1`, `top_k=0`, `min_p=0`, `presence_penalty=0`, `frequency_penalty=0`,
    `repetition_penalty=1`) so callers control sampling explicitly from the outside.
    """
    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}

    def get_opt(name):
        if name in payload and payload[name] is not None:
            return payload[name]
        if name in extra and extra[name] is not None:
            return extra[name]
        return None

    defaults = dict(
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        repetition_penalty=1.0,
        dry_multiplier=0.0,
        dry_base=1.75,
        dry_allowed_length=2,
        dry_penalty_last_n=512,
        loop_breaker_repeats=0,
    )
    out = {}
    for name in (
        "temperature",
        "top_p",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "dry_multiplier",
        "dry_base",
    ):
        val = get_opt(name)
        if val is None:
            out[name] = defaults[name]
        else:
            if type(val) not in (int, float) or not math.isfinite(val):
                raise AdapterError(f"invalid {name}")
            out[name] = float(val)
    tk = get_opt("top_k")
    if tk is None:
        out["top_k"] = defaults["top_k"]
    else:
        if type(tk) is not int or tk < 0:
            raise AdapterError("invalid top_k")
        out["top_k"] = tk
    sd = get_opt("seed")
    if sd is not None:
        if type(sd) is not int or sd < 0:
            raise AdapterError("invalid seed")
        out["seed"] = sd

    dal = get_opt("dry_allowed_length")
    if dal is None:
        out["dry_allowed_length"] = defaults["dry_allowed_length"]
    else:
        if type(dal) is not int or dal < 1 or dal > 0xFFFFFFFF:
            raise AdapterError("invalid dry_allowed_length")
        out["dry_allowed_length"] = dal

    dpln = get_opt("dry_penalty_last_n")
    if dpln is None:
        out["dry_penalty_last_n"] = defaults["dry_penalty_last_n"]
    else:
        if type(dpln) is not int or dpln < 0 or dpln > 0xFFFFFFFF:
            raise AdapterError("invalid dry_penalty_last_n")
        out["dry_penalty_last_n"] = dpln

    dsb = get_opt("dry_sequence_breakers")
    if dsb is None:
        out["dry_sequence_breakers"] = None
    else:
        if not isinstance(dsb, list):
            raise AdapterError("dry_sequence_breakers must be a list of non-empty strings")
        if len(dsb) > 64:
            raise AdapterError("dry_sequence_breakers must contain at most 64 entries")
        if any(not isinstance(item, str) or not item for item in dsb):
            raise AdapterError("dry_sequence_breakers entries must be non-empty strings")
        out["dry_sequence_breakers"] = list(dsb)

    lbr = get_opt("loop_breaker_repeats")
    if lbr is None:
        out["loop_breaker_repeats"] = defaults["loop_breaker_repeats"]
    else:
        if type(lbr) is not int or (lbr != 0 and not (3 <= lbr <= 0xFFFFFFFF)):
            raise AdapterError("loop_breaker_repeats must be 0 or in 3..4294967295")
        out["loop_breaker_repeats"] = lbr

    # Optional thinking-token budget (vLLM / Qwen / Pi aliases)
    think_budget = None
    for field in THINKING_BUDGET_FIELDS:
        v = get_opt(field)
        if v is not None:
            if type(v) is not int or v < 0:
                raise AdapterError(f"invalid {field}")
            if think_budget is not None and think_budget != v:
                raise AdapterError("conflicting thinking token budget fields")
            think_budget = v
    if think_budget is not None and think_budget > 0:
        out["max_thinking_tokens"] = think_budget

    if out["temperature"] < 0:
        raise AdapterError("temperature must be >= 0")
    if not (0 < out["top_p"] <= 1.0):
        raise AdapterError("top_p must be in (0, 1]")
    if not (0 <= out["min_p"] <= 1.0):
        raise AdapterError("min_p must be in [0, 1]")
    if out["repetition_penalty"] <= 0:
        raise AdapterError("repetition_penalty must be > 0")
    if out["dry_multiplier"] < 0:
        raise AdapterError("dry_multiplier must be >= 0")
    if out["dry_base"] < 1.0:
        raise AdapterError("dry_base must be >= 1.0")
    return out


def validate_qwen4_options(payload, maximum, default_effort=DEFAULT_EFFORT):
    if not isinstance(payload, dict):
        raise AdapterError("request payload must be a JSON object")
    model = payload.get("model", base.MODEL_ID)
    if not isinstance(model, str) or model not in MODEL_ALIASES:
        raise AdapterError("unknown model; use flint, qwen4, or qwen4-35b-a3b")
    effort = payload.get("reasoning_effort")
    if effort is None:
        effort = default_effort
    elif not isinstance(effort, str) or effort not in EFFORTS:
        raise AdapterError("unsupported reasoning_effort; expected xhigh, high, low, or off")

    forwarded = dict(payload)
    forwarded["model"] = base.MODEL_ID
    forwarded.pop("reasoning_effort", None)
    # Validate stop sequences here and strip before forwarding to upstream strict validator.
    extract_stop_sequences(payload)
    forwarded.pop("stop", None)
    # OpenAI SDKs often send optional fields explicitly as null; normalize them before forwarding.
    for nullable in (
        "stream_options",
        "max_tokens",
        "max_completion_tokens",
        "response_format",
        "tool_choice",
        "parallel_tool_calls",
        "n",
    ):
        if nullable in forwarded and forwarded[nullable] is None:
            forwarded.pop(nullable)
    if isinstance(forwarded.get("messages"), list):
        cleaned_msgs = []
        for msg in forwarded["messages"]:
            if isinstance(msg, dict) and "reasoning_content" in msg and msg["reasoning_content"] is None:
                mcopy = dict(msg)
                mcopy.pop("reasoning_content", None)
                cleaned_msgs.append(mcopy)
            else:
                cleaned_msgs.append(msg)
        forwarded["messages"] = cleaned_msgs
    # Fail loud on DRY / loop-breaker options since Qwen4Backend does not forward them.
    smp = extract_sampling_options(payload, effort)
    if (
        smp["dry_multiplier"] > 0
        or smp["dry_base"] != 1.75
        or smp["dry_allowed_length"] != 2
        or smp["dry_penalty_last_n"] != 512
        or smp["dry_sequence_breakers"] is not None
        or smp["loop_breaker_repeats"] != 0
    ):
        raise AdapterError("DRY and loop_breaker_repeats options are not supported by qwen4_adapter")
    # Sampling parameters are validated by extract_sampling_options and executed natively by nano session.
    forwarded["temperature"] = 0
    forwarded["top_p"] = 1
    forwarded["presence_penalty"] = 0
    forwarded["frequency_penalty"] = 0
    for k in ("top_k", "min_p", "repetition_penalty", "seed", "extra_body") + THINKING_BUDGET_FIELDS + DRY_FIELDS:
        forwarded.pop(k, None)
    requested_budget = forwarded.get("max_completion_tokens", forwarded.get("max_tokens"))
    effective_cap = maximum if type(requested_budget) is not int or requested_budget <= 0 else max(maximum, requested_budget)
    messages, tools, budget = base.validate_options(forwarded, effective_cap)
    return messages, tools, budget, effort


def _holdback_len(buf, tags):
    """Return length of longest suffix of `buf` that is a strict prefix of any tag in `tags`."""
    best = 0
    for tag in tags:
        max_k = min(len(buf), len(tag) - 1)
        for k in range(max_k, best, -1):
            if buf.endswith(tag[:k]):
                best = k
                break
    return best


class IncrementalQwen4Splitter:
    """Splits streamed decoded text into live `reasoning_content`, `content`, and `tool_calls` deltas."""

    def __init__(
        self,
        tokenizer,
        thinking_prefilled,
        stop_sequences=(),
        tools=None,
        call_id_prefix=None,
        allow_parallel_tool_calls=True,
    ):
        self.tokenizer = tokenizer
        self.thinking_prefilled = thinking_prefilled
        self.stop_sequences = tuple(stop_sequences or ())
        self.call_id_prefix = call_id_prefix
        self.allow_parallel_tool_calls = bool(allow_parallel_tool_calls)
        try:
            self.schemas = qwen4_tool_protocol._schemas(tools) if (tools and call_id_prefix) else {}
        except (ValueError, qwen4_tool_protocol.ProtocolError):
            self.schemas = {}
        self.mode = "think" if thinking_prefilled else "content"
        self.stopped_by_sequence = False
        self.leading_checked = False
        self.pending_tokens = []
        self.buf = ""
        self.emitted_reasoning = []
        self.emitted_content = []
        self.streamed_tool_calls = []
        self.cur_call = None
        self.cur_param = None

    def _abort_tool_stream(self):
        if self.cur_call is not None:
            self.cur_call["failed"] = True
            self.cur_call = None
        self.cur_param = None
        self.mode = "tool_buffer"
        self.buf = ""

    def feed_token(self, tok, is_eos):
        """Return list of `(field, payload)` deltas ready to emit immediately."""
        if is_eos or self.mode == "done":
            return []
        self.pending_tokens.append(tok)
        piece = self.tokenizer.decode(
            self.pending_tokens,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        # Hold split multi-byte UTF-8 sequences until complete.
        if "\ufffd" in piece and len(self.pending_tokens) < 8:
            return []
        self.pending_tokens.clear()
        if not piece:
            return []
        if self.mode == "tool_buffer":
            return []
        self.buf += piece
        return self._drain()

    def _drain(self):
        out = []
        while self.buf and self.mode not in ("done", "tool_buffer"):
            if self.mode == "think":
                if not self.leading_checked and self.thinking_prefilled:
                    if len(self.buf) < len(THINK_OPEN) and THINK_OPEN.startswith(self.buf):
                        break
                    self.leading_checked = True
                    if self.buf.startswith(THINK_OPEN):
                        self.buf = self.buf[len(THINK_OPEN):]
                        continue
                # Check stop/transition tags in think mode
                tags = (THINK_CLOSE, IM_END, ENDOFTEXT)
                idx = -1
                hit = None
                for tag in tags:
                    pos = self.buf.find(tag)
                    if pos >= 0 and (idx < 0 or pos < idx):
                        idx = pos
                        hit = tag
                if idx >= 0:
                    if idx > 0:
                        chunk = self.buf[:idx]
                        self.emitted_reasoning.append(chunk)
                        out.append(("reasoning_content", chunk))
                    self.buf = self.buf[idx + len(hit):]
                    if hit == THINK_CLOSE:
                        self.mode = "content"
                        continue
                    self.mode = "done"
                    self.buf = ""
                    break
                hb = _holdback_len(self.buf, tags)
                emit_n = len(self.buf) - hb
                if emit_n > 0:
                    chunk = self.buf[:emit_n]
                    self.emitted_reasoning.append(chunk)
                    out.append(("reasoning_content", chunk))
                    self.buf = self.buf[emit_n:]
                break

            elif self.mode == "content":
                tags = (TOOL_OPEN, THINK_OPEN, IM_END, ENDOFTEXT) + self.stop_sequences
                idx = -1
                hit = None
                for tag in tags:
                    pos = self.buf.find(tag)
                    if pos >= 0 and (idx < 0 or pos < idx):
                        idx = pos
                        hit = tag
                if idx >= 0:
                    if idx > 0:
                        chunk = self.buf[:idx]
                        self.emitted_content.append(chunk)
                        out.append(("content", chunk))
                    if hit == TOOL_OPEN:
                        self.buf = self.buf[idx + len(TOOL_OPEN):]
                        if (
                            self.schemas
                            and (self.allow_parallel_tool_calls or not self.streamed_tool_calls)
                        ):
                            self.mode = "tool_head"
                            continue
                        self.mode = "tool_buffer"
                        self.buf = ""
                        break
                    self.buf = self.buf[idx + len(hit):]
                    if hit == THINK_OPEN:
                        self.mode = "think"
                        self.leading_checked = True
                        continue
                    if hit in self.stop_sequences:
                        self.stopped_by_sequence = True
                    self.mode = "done"
                    self.buf = ""
                    break
                hb = _holdback_len(self.buf, tags)
                emit_n = len(self.buf) - hb
                if emit_n > 0:
                    chunk = self.buf[:emit_n]
                    self.emitted_content.append(chunk)
                    out.append(("content", chunk))
                    self.buf = self.buf[emit_n:]
                break

            elif self.mode == "tool_head":
                self.buf = self.buf.lstrip()
                if not self.buf:
                    break
                if self.buf.startswith(FN_PREFIX):
                    gt = self.buf.find(">", len(FN_PREFIX))
                    if gt < 0:
                        if len(self.buf) > 256 or "\n" in self.buf or IM_END in self.buf or ENDOFTEXT in self.buf:
                            self._abort_tool_stream()
                        break
                    name = self.buf[len(FN_PREFIX):gt].strip()
                    if not name or "<" in name or name not in self.schemas:
                        self._abort_tool_stream()
                        break
                    self.buf = self.buf[gt + 1:]
                    call_idx = len(self.streamed_tool_calls)
                    call_id = "{}{}".format(self.call_id_prefix, call_idx)
                    self.cur_call = {
                        "index": call_idx,
                        "id": call_id,
                        "name": name,
                        "schema": self.schemas[name],
                        "seen_keys": set(),
                        "param_count": 0,
                        "closed": False,
                        "failed": False,
                    }
                    self.streamed_tool_calls.append(self.cur_call)
                    out.append((
                        "tool_calls",
                        [{
                            "index": call_idx,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": "{"},
                        }],
                    ))
                    self.mode = "tool_body"
                    continue
                if FN_PREFIX.startswith(self.buf):
                    break
                if self.buf.startswith("{"):
                    self.mode = "tool_json_body"
                    continue
                self._abort_tool_stream()
                break

            elif self.mode == "tool_body":
                self.buf = self.buf.lstrip()
                if not self.buf:
                    break
                if self.buf.startswith(PARAM_PREFIX):
                    gt = self.buf.find(">", len(PARAM_PREFIX))
                    if gt < 0:
                        if len(self.buf) > 256 or "\n" in self.buf or IM_END in self.buf or ENDOFTEXT in self.buf:
                            self._abort_tool_stream()
                        break
                    key = self.buf[len(PARAM_PREFIX):gt].strip()
                    if not key or "<" in key or key in self.cur_call["seen_keys"]:
                        self._abort_tool_stream()
                        break
                    schema = self.cur_call["schema"]
                    properties = schema.get("properties", {})
                    if not isinstance(properties, dict):
                        self._abort_tool_stream()
                        break
                    arg_schema = properties.get(key, schema.get("additionalProperties", True))
                    self.buf = self.buf[gt + 1:]
                    self.cur_call["seen_keys"].add(key)
                    self.cur_param = {
                        "key": key,
                        "schema": arg_schema,
                        "leading_done": False,
                    }
                    if qwen4_tool_protocol.is_pure_string_schema(arg_schema):
                        sep = ", " if self.cur_call["param_count"] > 0 else ""
                        frag = sep + json.dumps(key, ensure_ascii=False) + ': "'
                        self.cur_call["param_count"] += 1
                        out.append((
                            "tool_calls",
                            [{"index": self.cur_call["index"], "function": {"arguments": frag}}],
                        ))
                        self.mode = "tool_param_str"
                    else:
                        self.mode = "tool_param_buf"
                    continue
                if self.buf.startswith(FN_CLOSE):
                    self.buf = self.buf[len(FN_CLOSE):]
                    self.cur_call["closed"] = True
                    out.append((
                        "tool_calls",
                        [{"index": self.cur_call["index"], "function": {"arguments": "}"}}],
                    ))
                    self.mode = "tool_after_fn"
                    continue
                if PARAM_PREFIX.startswith(self.buf) or FN_CLOSE.startswith(self.buf):
                    break
                self._abort_tool_stream()
                break

            elif self.mode == "tool_param_str":
                idx = self.buf.find(PARAM_CLOSE)
                if idx >= 0:
                    tail = self.buf[:idx]
                    self.buf = self.buf[idx + len(PARAM_CLOSE):]
                    if not self.cur_param["leading_done"]:
                        tail = qwen4_tool_protocol._strip_single_edge_newline(tail)
                    else:
                        if tail.endswith("\r\n"):
                            tail = tail[:-2]
                        elif tail.endswith("\n"):
                            tail = tail[:-1]
                    frag = json.dumps(tail, ensure_ascii=False)[1:-1] + '"'
                    out.append((
                        "tool_calls",
                        [{"index": self.cur_call["index"], "function": {"arguments": frag}}],
                    ))
                    self.cur_param = None
                    self.mode = "tool_body"
                    continue
                if IM_END in self.buf or ENDOFTEXT in self.buf:
                    self._abort_tool_stream()
                    self.mode = "done"
                    break
                if not self.cur_param["leading_done"]:
                    if self.buf == "\r":
                        break
                    if self.buf.startswith("\r\n"):
                        self.buf = self.buf[2:]
                        self.cur_param["leading_done"] = True
                    elif self.buf.startswith("\n"):
                        self.buf = self.buf[1:]
                        self.cur_param["leading_done"] = True
                    elif self.buf:
                        self.cur_param["leading_done"] = True
                    if not self.buf:
                        break
                hb = _holdback_len(self.buf, (PARAM_CLOSE, IM_END, ENDOFTEXT))
                # Hold back tag prefix plus up to 2 chars for a possible trailing \r\n before </parameter>.
                emit_n = len(self.buf) - hb - 2
                if emit_n > 0:
                    chunk = self.buf[:emit_n]
                    self.buf = self.buf[emit_n:]
                    frag = json.dumps(chunk, ensure_ascii=False)[1:-1]
                    out.append((
                        "tool_calls",
                        [{"index": self.cur_call["index"], "function": {"arguments": frag}}],
                    ))
                break

            elif self.mode == "tool_param_buf":
                idx = self.buf.find(PARAM_CLOSE)
                if idx < 0:
                    if IM_END in self.buf or ENDOFTEXT in self.buf:
                        self._abort_tool_stream()
                        self.mode = "done"
                    break
                raw_val = qwen4_tool_protocol._strip_single_edge_newline(self.buf[:idx])
                self.buf = self.buf[idx + len(PARAM_CLOSE):]
                try:
                    coerced = qwen4_tool_protocol._coerce(raw_val, self.cur_param["schema"])
                    val_json = json.dumps(coerced, ensure_ascii=False, allow_nan=False)
                except (ValueError, qwen4_tool_protocol.ProtocolError):
                    self._abort_tool_stream()
                    break
                sep = ", " if self.cur_call["param_count"] > 0 else ""
                frag = sep + json.dumps(self.cur_param["key"], ensure_ascii=False) + ": " + val_json
                self.cur_call["param_count"] += 1
                out.append((
                    "tool_calls",
                    [{"index": self.cur_call["index"], "function": {"arguments": frag}}],
                ))
                self.cur_param = None
                self.mode = "tool_body"
                continue

            elif self.mode == "tool_after_fn":
                self.buf = self.buf.lstrip()
                if not self.buf:
                    break
                if self.buf.startswith(TOOL_CLOSE):
                    self.buf = self.buf[len(TOOL_CLOSE):]
                    self.cur_call = None
                    self.mode = "content"
                    continue
                if TOOL_CLOSE.startswith(self.buf):
                    break
                self._abort_tool_stream()
                break

            elif self.mode == "tool_json_body":
                idx = self.buf.find(TOOL_CLOSE)
                if idx < 0:
                    if IM_END in self.buf or ENDOFTEXT in self.buf:
                        self._abort_tool_stream()
                        self.mode = "done"
                    break
                body = self.buf[:idx]
                self.buf = self.buf[idx + len(TOOL_CLOSE):]
                if TOOL_OPEN in body:
                    self._abort_tool_stream()
                    break
                call_idx = len(self.streamed_tool_calls)
                try:
                    parsed_call = qwen4_tool_protocol._parse_json_call(body.strip(), self.schemas, call_idx)
                except (ValueError, qwen4_tool_protocol.ProtocolError):
                    self._abort_tool_stream()
                    break
                call_id = "{}{}".format(self.call_id_prefix, call_idx)
                parsed_call["id"] = call_id
                self.streamed_tool_calls.append({
                    "index": call_idx,
                    "id": call_id,
                    "name": parsed_call["function"]["name"],
                    "closed": True,
                    "failed": False,
                })
                out.append(("tool_calls", [dict(parsed_call, index=call_idx)]))
                self.mode = "content"
                continue
        return out

    def already_reasoning(self):
        return "".join(self.emitted_reasoning)

    def already_content(self):
        return "".join(self.emitted_content)


class StreamingNativeSession(NativeSession):
    """NativeSession supporting incremental `{"id", "delta", "eos"}` lines and SIGUSR1 soft-cancel."""

    def cancel(self):
        proc = self.process
        if proc is not None and proc.poll() is None and hasattr(signal, "SIGUSR1"):
            try:
                os.kill(proc.pid, signal.SIGUSR1)
                return True
            except OSError:
                return False
        return False

    def request_stream(self, payload, on_delta=None):
        if self.process is None or self.process.poll() is not None:
            raise ProtocolError("native session is not running")
        result = queue.Queue(maxsize=1)

        def exchange():
            try:
                self.process.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
                self.process.stdin.flush()
                while True:
                    line = self.process.stdout.readline()
                    if not line:
                        raise ProtocolError("native session ended before response")
                    obj = json.loads(line)
                    if "delta" in obj and "tokens" not in obj:
                        if on_delta is not None:
                            on_delta(obj["delta"], bool(obj.get("eos", False)))
                        continue
                    result.put((True, obj))
                    return
            except BaseException as error:
                result.put((False, error))

        worker = threading.Thread(target=exchange, daemon=True)
        worker.start()
        try:
            ok, value = result.get(timeout=self.timeout)
            if not ok:
                raise ProtocolError("native JSONL exchange failed") from value
            return value
        except queue.Empty:
            raise ProtocolError("native JSONL exchange timed out")


class CartridgeCache:
    """LRU disk/RAM KV+GDN+DFlash2 cartridge cache for multi-session prefix reuse."""

    def __init__(self, cache_dir, max_bytes, checkpoint_id, context, has_draft, min_tokens=256, dtype="f32"):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.max_bytes = max(0, int(max_bytes))
        self.checkpoint_id = str(checkpoint_id)
        self.context = int(context)
        self.has_draft = bool(has_draft)
        self.min_tokens = int(min_tokens)
        self.dtype = dtype
        self.entries = {}  # key (sha256 hex) -> dict(tokens, path, size, last_used)
        self.enabled = self.cache_dir is not None and self.max_bytes > 0
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_index()

    @staticmethod
    def key_for(tokens):
        h = hashlib.sha256()
        h.update(struct.pack("<I", len(tokens)))
        if tokens:
            h.update(struct.pack(f"<{len(tokens)}I", *tokens))
        return h.hexdigest()[:24]

    def _index_path(self):
        return self.cache_dir / "index.json"

    def _files_valid(self, path, entry=None):
        p = Path(path)
        on_disk = p.is_file() and (not self.has_draft or Path(str(p) + ".df2").is_file())
        if on_disk:
            if entry is not None and entry.get("pending"):
                entry["pending"] = False
                entry["size"] = self._entry_bytes(p)
            return True
        if entry is not None and entry.get("pending"):
            # Async background writer in `nano session` holds this cartridge in RAM for instant
            # read-back until `rename(tmp, final)` completes on disk.
            return True
        return False

    def _entry_bytes(self, path):
        total = 0
        p = Path(path)
        for cand in (p, Path(str(p) + ".df2")):
            try:
                total += cand.stat().st_size
            except OSError:
                pass
        return total

    def _remove_files(self, path):
        p = Path(path)
        for cand in (p, Path(str(p) + ".df2"), Path(str(p) + ".tmp"), Path(str(p) + ".df2.tmp")):
            try:
                cand.unlink()
            except OSError:
                pass

    def _load_index(self):
        # Clean up any leftover .tmp files from prior interrupted writes.
        for tmp in self.cache_dir.glob("*.tmp"):
            try:
                tmp.unlink()
            except OSError:
                pass
        idx_path = self._index_path()
        valid_paths = set()
        if idx_path.is_file():
            try:
                raw = json.loads(idx_path.read_text())
                if (
                    raw.get("checkpoint") == self.checkpoint_id
                    and raw.get("has_draft") == self.has_draft
                    and raw.get("dtype") == self.dtype
                ):
                    for key, item in raw.get("entries", {}).items():
                        toks = item.get("tokens")
                        path = self.cache_dir / f"{key}.nkv"
                        if (
                            isinstance(toks, list)
                            and len(toks) >= self.min_tokens
                            and len(toks) < self.context
                            and self._files_valid(path)
                        ):
                            sz = self._entry_bytes(path)
                            self.entries[key] = dict(
                                key=key,
                                tokens=toks,
                                path=path,
                                size=sz,
                                last_used=float(item.get("last_used", 0.0)),
                                pinned=bool(item.get("pinned", False)),
                            )
                            valid_paths.add(path.name)
                            valid_paths.add(path.name + ".df2")
            except Exception:
                self.entries.clear()
        # Remove orphaned .nkv / .df2 files not in valid index.
        for f in self.cache_dir.iterdir():
            if f.name == "index.json":
                continue
            if f.name not in valid_paths and (f.name.endswith(".nkv") or f.name.endswith(".nkv.df2")):
                try:
                    f.unlink()
                except OSError:
                    pass
        self._evict(keep=set())
        self._save_index()

    def _save_index(self):
        if not self.enabled:
            return
        payload = dict(
            checkpoint=self.checkpoint_id,
            has_draft=self.has_draft,
            dtype=self.dtype,
            entries={
                k: dict(tokens=v["tokens"], last_used=v["last_used"], size=v["size"], pinned=bool(v.get("pinned", False)))
                for k, v in self.entries.items()
            },
        )
        tmp = self.cache_dir / "index.json.tmp"
        tmp.write_text(json.dumps(payload, separators=(",", ":")))
        os.replace(tmp, self._index_path())

    def has_exact(self, tokens):
        if not self.enabled or len(tokens) < self.min_tokens:
            return False
        k = self.key_for(tokens)
        e = self.entries.get(k)
        return e is not None and e["tokens"] == tokens and self._files_valid(e["path"], e)

    def path_for(self, tokens):
        k = self.key_for(tokens)
        return k, self.cache_dir / f"{k}.nkv"

    def register(self, tokens, path, keep=None, pinned=False, size_hint=0, pending=False):
        if not self.enabled:
            return
        p = Path(path)
        on_disk = p.is_file() and (not self.has_draft or Path(str(p) + ".df2").is_file())
        if not on_disk and not pending:
            return
        k = self.key_for(tokens)
        prev_pinned = bool(self.entries.get(k, {}).get("pinned", False))
        sz = self._entry_bytes(p) if on_disk else max(0, int(size_hint))
        self.entries[k] = dict(
            key=k,
            tokens=list(tokens),
            path=p,
            size=sz,
            last_used=time.time(),
            pinned=bool(pinned or prev_pinned),
            pending=(not on_disk and bool(pending)),
        )
        keep_keys = {k}
        if keep:
            keep_keys.update(keep)
        self._evict(keep=keep_keys)
        self._save_index()

    def invalidate(self, key):
        e = self.entries.pop(key, None)
        if e is not None:
            self._remove_files(e["path"])
            self._save_index()

    def find_best_prefix(self, ids):
        """Return longest cached cartridge entry strictly shorter than `ids` that is an exact prefix."""
        if not self.enabled or len(ids) <= self.min_tokens:
            return None
        best = None
        best_len = 0
        for e in list(self.entries.values()):
            n = len(e["tokens"])
            if n <= best_len or n >= len(ids):
                continue
            if ids[:n] == e["tokens"]:
                if self._files_valid(e["path"], e):
                    best = e
                    best_len = n
                else:
                    self.invalidate(e["key"])
        if best is not None:
            best["last_used"] = time.time()
        return best

    def _evict(self, keep):
        total = sum(e["size"] for e in self.entries.values())
        if total <= self.max_bytes:
            return
        victims = sorted(
            (e for k, e in self.entries.items() if k not in keep and not e.get("pending")),
            key=lambda e: (1 if e.get("pinned") else 0, e["last_used"]),
        )
        for v in victims:
            if total <= self.max_bytes:
                break
            self.entries.pop(v["key"], None)
            self._remove_files(v["path"])
            total -= v["size"]


class Qwen4Backend(base.Backend):
    def __init__(self, tokenizer, command, context, eos, vocab_size, maximum=4096,
                 timeout=900, worker_factory=StreamingNativeSession, reasoning_effort=DEFAULT_EFFORT,
                 record=None, warm_tokens=WARM_TOKENS, cartridge_cache=None, max_queue=MAX_QUEUE,
                 checkpoint_interval=8192, strict_cache=False):
        super().__init__(tokenizer, command, context, eos, vocab_size, maximum, timeout, worker_factory)
        if reasoning_effort not in EFFORTS:
            raise AdapterError("unsupported default reasoning_effort")
        self.reasoning_effort = reasoning_effort
        self.record = record
        self.warm_tokens = warm_tokens
        self.cartridge_cache = cartridge_cache
        self.checkpoint_interval = max(0, int(checkpoint_interval))
        self.strict_cache = bool(strict_cache)
        self.last_checkpoint_tokens = 0
        self.max_queue = max(1, int(max_queue))
        self._queue_cond = threading.Condition()
        self._waiters = collections.deque()
        self._holder = None
        self._load_records()

    def _records_path(self):
        cc = self.cartridge_cache
        if cc is None or not cc.enabled:
            return None
        return cc.cache_dir / "records.json"

    def _load_records(self):
        path = self._records_path()
        if path is None or not path.is_file():
            return
        cc = self.cartridge_cache
        try:
            raw = json.loads(path.read_text())
            if raw.get("checkpoint") != cc.checkpoint_id:
                return
            items = raw.get("records")
            if not isinstance(items, list):
                return
            loaded = []
            for rec in items[-1024:]:
                if (
                    isinstance(rec, dict)
                    and type(rec.get("index")) is int
                    and isinstance(rec.get("prefix"), str)
                    and isinstance(rec.get("signature"), dict)
                    and isinstance(rec.get("raw"), str)
                    and isinstance(rec.get("thinking_prefilled"), bool)
                    and (rec.get("close_suffix") is None or isinstance(rec.get("close_suffix"), str))
                ):
                    loaded.append(rec)
            self.records = loaded
        except Exception:
            self.records = []

    def _save_records(self):
        path = self._records_path()
        if path is None:
            return
        cc = self.cartridge_cache
        try:
            payload = dict(checkpoint=cc.checkpoint_id, records=self.records[-1024:])
            tmp = cc.cache_dir / "records.json.tmp"
            tmp.write_text(json.dumps(payload, separators=(",", ":")))
            os.replace(tmp, path)
        except OSError:
            pass

    def acquire_turn(self, timeout=None, is_disconnected=None):
        """Acquire exclusive backend execution slot in strict FIFO order."""
        ticket = object()
        wait_timeout = self.timeout if timeout is None else timeout
        deadline = time.monotonic() + wait_timeout
        with self._queue_cond:
            if self.closed:
                raise AdapterError("adapter is closed", 503)
            if self._holder is not None and len(self._waiters) >= self.max_queue:
                raise AdapterError("request queue is full", 429)
            self._waiters.append(ticket)
            try:
                while self._holder is not None or self._waiters[0] is not ticket:
                    if self.closed:
                        raise AdapterError("adapter is closed", 503)
                    if is_disconnected is not None and is_disconnected():
                        raise ConnectionResetError("client disconnected while queued")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise AdapterError("timed out waiting in request queue", 503)
                    self._queue_cond.wait(timeout=min(0.5, remaining))
                self._waiters.popleft()
                self._holder = ticket
                return ticket
            except BaseException:
                try:
                    self._waiters.remove(ticket)
                except ValueError:
                    pass
                self._queue_cond.notify_all()
                raise

    def release_turn(self, ticket):
        with self._queue_cond:
            if self._holder is ticket:
                self._holder = None
                self._queue_cond.notify_all()

    def soft_cancel(self, plan):
        """Request clean in-flight decode stop via SIGUSR1 without killing the worker."""
        if plan is not None:
            plan["cancelled"] = True
        worker = self.worker
        if worker is not None and hasattr(worker, "cancel"):
            return worker.cancel()
        return False

    def close(self):
        with self._queue_cond:
            self.closed = True
            self._queue_cond.notify_all()
        try:
            self._flush_live_cartridge(async_save=False)
        except Exception:
            pass
        self._save_records()
        super().close()

    def _warm(self):
        if self.warm_tokens <= 0:
            return
        ids = [(7 * i + 3) % 20000 + 1000 for i in range(self.warm_tokens)]
        response = self.worker.request(dict(id=0, tokens=ids, max_tokens=4, reset=True, return_logits=False))
        if not isinstance(response, dict) or "tokens" not in response:
            raise AdapterError("warm-up failed", 502)

    def _find_system_prefix_len(self, plan):
        if self.cartridge_cache is None or not self.cartridge_cache.enabled:
            return 0
        msgs = plan["reordered_messages"]
        if len(msgs) < 2 or msgs[0].get("role") != "system":
            return 0
        im_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        im_end_id = self.tokenizer.convert_tokens_to_ids(IM_END)
        if not isinstance(im_start_id, int) or im_start_id < 0 or not isinstance(im_end_id, int) or im_end_id < 0:
            return 0
        ids = plan["ids"]
        sys_end = 0
        pos = 0
        while pos < len(ids):
            try:
                start = ids.index(im_start_id, pos)
            except ValueError:
                break
            role_head = self.tokenizer.decode(ids[start + 1:start + 4], skip_special_tokens=False)
            if not role_head.startswith("system"):
                break
            try:
                end = ids.index(im_end_id, start + 1)
            except ValueError:
                break
            sys_end = end + 1
            pos = sys_end
        if sys_end < max(512, self.cartridge_cache.min_tokens) or sys_end >= len(ids):
            return 0
        if self.cartridge_cache.has_exact(ids[:sys_end]):
            return 0
        return sys_end

    def prepare(self, payload):
        if self.closed:
            raise AdapterError("adapter is closed", 503)
        messages, tools, budget, effort = validate_qwen4_options(payload, self.maximum, self.reasoning_effort)
        sampling = extract_sampling_options(payload, effort)
        stop_seqs = extract_stop_sequences(payload)
        reordered = reorder_tool_messages(messages)
        rendered = copy.deepcopy(reordered)
        splices = {}
        for record in self.records:
            index = record["index"]
            if index >= len(reordered) or base.fingerprint(reordered[:index]) != record["prefix"]:
                continue
            current = reordered[index]
            if base.assistant_signature(current) != record["signature"]:
                continue
            if "reasoning_content" in current and current["reasoning_content"] != record["reasoning"]:
                continue
            rendered[index] = dict(role="assistant", content=SENTINEL.format(index))
            tok_ids = record.get("token_ids")
            if tok_ids is None:
                tok_ids = list(self.tokenizer.encode(record["raw"], add_special_tokens=False))
            splices[index] = (tok_ids, record["thinking_prefilled"], record.get("close_suffix", ""))

        text = self.tokenizer.apply_chat_template(
            rendered, tokenize=False, tools=tools, add_generation_prompt=True, reasoning_effort=effort
        )
        located = []
        for index, (tok_ids, thinking_prefilled, close_suffix) in splices.items():
            wrapper = WRAPPER.format(SENTINEL.format(index))
            if text.count(wrapper) != 1:
                raise AdapterError("recorded model turn did not render as expected", 500)
            located.append((text.index(wrapper), wrapper, tok_ids, thinking_prefilled, close_suffix))
        located.sort(key=lambda item: item[0])

        ids = []
        cursor = 0
        for pos, wrapper, tok_ids, thinking_prefilled, close_suffix in located:
            open_prefix = "<|im_start|>assistant\n<think>" if thinking_prefilled else "<|im_start|>assistant\n<think></think>"
            ids.extend(self.tokenizer.encode(text[cursor:pos] + open_prefix, add_special_tokens=False))
            ids.extend(tok_ids)
            if close_suffix:
                ids.extend(self.tokenizer.encode(close_suffix, add_special_tokens=False))
            cursor = pos + len(wrapper) - 1
        if cursor < len(text):
            ids.extend(self.tokenizer.encode(text[cursor:], add_special_tokens=False))

        if not ids or any(type(token) is not int or not 0 <= token < self.vocab_size for token in ids):
            raise AdapterError("invalid template token IDs", 500)
        remaining = self.context - len(ids)
        if remaining <= 0:
            raise AdapterError(
                f"This model's maximum context length is {self.context} tokens. "
                f"However, your messages resulted in {len(ids)} tokens (context_length_exceeded).",
                400,
            )
        if budget > remaining:
            budget = remaining
        hit = (
            not self.needs_reset
            and len(ids) >= len(self.cached_ids)
            and ids[:len(self.cached_ids)] == self.cached_ids
        )
        reused = len(self.cached_ids) if hit else 0
        suffix = ids[reused:]
        if not suffix:
            raise AdapterError("request has no new template suffix")
        plan = dict(
            payload=payload,
            messages=messages,
            reordered_messages=reordered,
            tools=tools,
            budget=budget,
            ids=ids,
            suffix=suffix,
            reused=reused,
            reset=not hit,
            epoch=self.epoch,
            effort=effort,
            thinking_prefilled=(effort != "off"),
            sampling=sampling,
            stop=stop_seqs,
            cache_source="gpu" if hit else "cold",
            kv_in=None,
            kv_in_key=None,
            flush_live=False,
            save_prefix_len=0,
        )
        cc = self.cartridge_cache
        if cc is not None and cc.enabled and plan["reset"]:
            if (
                not self.needs_reset
                and len(self.cached_ids) >= cc.min_tokens
                and not cc.has_exact(self.cached_ids)
            ):
                plan["flush_live"] = True
            c_hit = cc.find_best_prefix(plan["ids"])
            if c_hit is not None:
                plan["kv_in"] = str(c_hit["path"])
                plan["kv_in_key"] = c_hit["key"]
                plan["reused"] = len(c_hit["tokens"])
                plan["suffix"] = plan["ids"][len(c_hit["tokens"]):]
                plan["reset"] = False
                plan["cache_source"] = "cartridge"
            else:
                plan["save_prefix_len"] = self._find_system_prefix_len(plan)
        return plan

    def _flush_live_cartridge(self, keep_key=None, async_save=True, event_name="kv_cache_flush"):
        cc = self.cartridge_cache
        if cc is None or not cc.enabled or self.worker is None or self.needs_reset:
            return 0.0
        if len(self.cached_ids) < cc.min_tokens or cc.has_exact(self.cached_ids):
            return 0.0
        t0 = time.perf_counter()
        key, path = cc.path_for(self.cached_ids)
        self.sequence += 1
        req = dict(
            id=self.sequence,
            tokens=[],
            max_tokens=0,
            reset=False,
            return_logits=False,
            kv_out=str(path),
            kv_dtype=cc.dtype,
            kv_async=bool(async_save),
        )
        resp = self.worker.request(req)
        if not isinstance(resp, dict) or resp.get("cache_after") != len(self.cached_ids):
            raise AdapterError("native cartridge flush failed", 502)
        cc.register(
            self.cached_ids,
            path,
            keep={keep_key} if keep_key else None,
            size_hint=int(resp.get("kv_out_bytes") or 0),
            pending=bool(async_save),
        )
        self.last_checkpoint_tokens = len(self.cached_ids)
        dt = time.perf_counter() - t0
        print(json.dumps(dict(
            event=event_name,
            key=key,
            tokens=len(self.cached_ids),
            seconds=round(dt, 4),
            async_write=bool(async_save),
            entries=len(cc.entries),
        )), flush=True)
        return dt

    def _maybe_periodic_checkpoint(self):
        cc = self.cartridge_cache
        if (
            cc is None
            or not cc.enabled
            or self.checkpoint_interval <= 0
            or self.worker is None
            or self.needs_reset
            or self.closed
        ):
            return
        if len(self.cached_ids) < max(cc.min_tokens, self.checkpoint_interval):
            return
        if len(self.cached_ids) - self.last_checkpoint_tokens < self.checkpoint_interval:
            return
        if cc.has_exact(self.cached_ids):
            self.last_checkpoint_tokens = len(self.cached_ids)
            return
        try:
            self._flush_live_cartridge(async_save=True, event_name="kv_cache_periodic_checkpoint")
        except Exception:
            pass

    def _restart_worker(self):
        worker = self.worker
        self.worker = None
        if worker is not None:
            try:
                worker.__exit__(None, None, None)
            except Exception:
                pass
        self.cached_ids = []
        self.needs_reset = True
        self.last_checkpoint_tokens = 0
        self.worker = self.worker_factory(self.command, timeout=self.timeout).__enter__()
        self.worker_starts += 1
        self._warm()

    def _run_native_chunks(self, plan, on_delta=None):
        cc = self.cartridge_cache
        flush_seconds = 0.0
        if plan.get("flush_live"):
            try:
                flush_seconds = self._flush_live_cartridge(keep_key=plan.get("kv_in_key"))
            except Exception as exc:
                print(json.dumps(dict(
                    event="kv_cache_flush_failed",
                    tokens=len(self.cached_ids),
                    strict=self.strict_cache,
                    error=str(exc),
                )), flush=True)
                if self.strict_cache:
                    raise
                self._restart_worker()

        return self._run_native_chunks_once(plan, on_delta=on_delta, flush_seconds=flush_seconds, allow_kv_retry=True)

    def _run_native_chunks_once(self, plan, on_delta=None, flush_seconds=0.0, allow_kv_retry=True):
        cc = self.cartridge_cache
        prefill_seconds, decode_seconds = 0.0, 0.0
        before = plan["reused"]
        committed = list(plan["ids"][:before])
        suffix = plan["suffix"]
        response = None
        generated = []

        save_plen = int(plan.get("save_prefix_len") or 0)
        segments = []
        if save_plen > 0 and save_plen < len(suffix) and cc is not None and cc.enabled:
            sys_key, sys_path = cc.path_for(plan["ids"][:save_plen])
            segments.append((suffix[:save_plen], True, False, str(sys_path), sys_key))
            segments.append((suffix[save_plen:], False, True, None, None))
        else:
            segments.append((suffix, plan["reset"], True, None, None))

        if plan.get("reset") or plan.get("kv_in_key") is not None:
            self.last_checkpoint_tokens = before
        kv_in_path = plan.get("kv_in")
        can_stream = on_delta is not None and hasattr(self.worker, "request_stream")
        stopped_early = False
        delta_emitted = [False]

        def tracked_on_delta(tok, is_eos):
            delta_emitted[0] = True
            on_delta(tok, is_eos)

        stream_cb = tracked_on_delta if on_delta is not None else None
        for seg_tokens, seg_reset, seg_decode, seg_kv_out, seg_key in segments:
            if stopped_early:
                break
            for start in range(0, len(seg_tokens), base.NATIVE_CHUNK):
                if plan["epoch"] != self.epoch or self.closed:
                    raise AdapterError("request cancelled", 499)
                if plan.get("cancelled"):
                    stopped_early = True
                    break
                chunk = seg_tokens[start:start + base.NATIVE_CHUNK]
                seg_final = start + len(chunk) == len(seg_tokens)
                do_decode = seg_decode and seg_final
                self.sequence += 1
                req = dict(
                    id=self.sequence,
                    tokens=chunk,
                    max_tokens=plan["budget"] if do_decode else 0,
                    reset=seg_reset and start == 0,
                    return_logits=False,
                )
                if do_decode and plan["budget"] > 0 and can_stream:
                    req["stream"] = True
                if do_decode and plan["budget"] > 0 and plan.get("sampling"):
                    smp = plan["sampling"]
                    if smp.get("temperature", 0) != 0:
                        req["temperature"] = smp["temperature"]
                    if smp.get("top_p", 1) != 1:
                        req["top_p"] = smp["top_p"]
                    if smp.get("top_k", 0) != 0:
                        req["top_k"] = smp["top_k"]
                    if smp.get("min_p", 0) != 0:
                        req["min_p"] = smp["min_p"]
                    if smp.get("presence_penalty", 0) != 0:
                        req["presence_penalty"] = smp["presence_penalty"]
                    if smp.get("frequency_penalty", 0) != 0:
                        req["frequency_penalty"] = smp["frequency_penalty"]
                    if smp.get("repetition_penalty", 1) != 1:
                        req["repetition_penalty"] = smp["repetition_penalty"]
                    if "seed" in smp:
                        req["seed"] = smp["seed"]
                    mt = smp.get("max_thinking_tokens", 0)
                    if mt and plan.get("thinking_prefilled"):
                        end_id = self.tokenizer.convert_tokens_to_ids(THINK_CLOSE) if hasattr(self.tokenizer, "convert_tokens_to_ids") else None
                        if isinstance(end_id, int) and 0 < end_id < self.vocab_size:
                            req["max_thinking_tokens"] = mt
                            req["think_end_token"] = end_id
                sent_kv_in = None
                if kv_in_path is not None:
                    req["kv_in"] = kv_in_path
                    req["reset"] = False
                    sent_kv_in = kv_in_path
                    kv_in_path = None
                chunk_periodic_kv = None
                if seg_final and seg_kv_out is not None:
                    req["kv_out"] = seg_kv_out
                    req["kv_dtype"] = cc.dtype
                    req["kv_async"] = True
                elif (
                    not do_decode
                    and cc is not None
                    and cc.enabled
                    and self.checkpoint_interval > 0
                    and (len(committed) + len(chunk)) - self.last_checkpoint_tokens >= self.checkpoint_interval
                ):
                    ckpt_tokens = committed + chunk
                    if len(ckpt_tokens) >= cc.min_tokens and not cc.has_exact(ckpt_tokens):
                        ck_key, ck_path = cc.path_for(ckpt_tokens)
                        req["kv_out"] = str(ck_path)
                        req["kv_dtype"] = cc.dtype
                        req["kv_async"] = True
                        chunk_periodic_kv = (ck_key, ck_path, ckpt_tokens)
                try:
                    if req.get("stream"):
                        response = self.worker.request_stream(req, on_delta=stream_cb)
                    else:
                        response = self.worker.request(req)
                    generated = self._check_native(response, req, before)
                except Exception as exc:
                    if (
                        allow_kv_retry
                        and sent_kv_in is not None
                        and not delta_emitted[0]
                        and not plan.get("cancelled")
                        and plan["epoch"] == self.epoch
                        and not self.closed
                    ):
                        bad_key = plan.get("kv_in_key")
                        print(json.dumps(dict(
                            event="kv_cache_load_failed",
                            key=bad_key,
                            path=sent_kv_in,
                            reused_tokens=plan["reused"],
                            strict=self.strict_cache,
                            error=str(exc),
                        )), flush=True)
                        if self.strict_cache:
                            raise
                        if cc is not None:
                            if bad_key is not None:
                                cc.invalidate(bad_key)
                            cc._remove_files(sent_kv_in)
                        self._restart_worker()
                        plan["kv_in"] = None
                        plan["kv_in_key"] = None
                        plan["reused"] = 0
                        plan["suffix"] = list(plan["ids"])
                        plan["reset"] = True
                        plan["cache_source"] = "none"
                        plan["flush_live"] = False
                        plan["save_prefix_len"] = self._find_system_prefix_len(plan)
                        return self._run_native_chunks_once(
                            plan, on_delta=on_delta, flush_seconds=flush_seconds, allow_kv_retry=False
                        )
                    raise
                committed.extend(chunk)
                committed.extend(generated)
                plan["committed_ids"] = committed
                before = response["cache_after"]
                prefill_seconds += response["prefill_seconds"]
                decode_seconds += response["decode_seconds"]
                if chunk_periodic_kv is not None and not plan.get("cancelled"):
                    ck_key, ck_path, ck_toks = chunk_periodic_kv
                    cc.register(
                        ck_toks,
                        ck_path,
                        size_hint=int(response.get("kv_out_bytes") or 0),
                        pending=True,
                    )
                    self.last_checkpoint_tokens = len(ck_toks)
                    print(json.dumps(dict(
                        event="kv_cache_prefill_checkpoint",
                        key=ck_key,
                        tokens=len(ck_toks),
                        entries=len(cc.entries),
                    )), flush=True)
                if plan.get("cancelled"):
                    stopped_early = True
                    break
            if not stopped_early and seg_kv_out is not None and cc is not None:
                cc.register(
                    plan["ids"][:save_plen],
                    seg_kv_out,
                    pinned=True,
                    size_hint=int(response.get("kv_out_bytes") or 0),
                    pending=True,
                )
                self.last_checkpoint_tokens = save_plen
                print(json.dumps(dict(
                    event="kv_cache_sys_checkpoint",
                    key=seg_key,
                    tokens=save_plen,
                    entries=len(cc.entries),
                )), flush=True)

        if not stopped_early and plan.get("kv_in_key") is not None:
            print(json.dumps(dict(
                event="kv_cache_hit",
                key=plan["kv_in_key"],
                reused_tokens=plan["reused"],
                suffix_tokens=len(suffix),
                prefill_seconds=round(prefill_seconds, 4),
            )), flush=True)
        return response, generated, prefill_seconds, decode_seconds, flush_seconds

    def _finalize_turn(self, plan, response, generated, prefill_seconds, decode_seconds, flush_seconds, request_id):
        self.cached_ids = plan["ids"] + generated
        self.needs_reset = False
        raw = self.tokenizer.decode(
            generated, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        visible_ids = generated[:-1] if generated and generated[-1] in self.eos else generated
        text = self.tokenizer.decode(
            visible_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        parsed = qwen4_tool_protocol.parse_completion(
            text, plan["tools"], stopped=response["eos"], thinking_prefilled=plan["thinking_prefilled"]
        )
        stopped_by_seq = False
        stop_seqs = plan.get("stop") or ()
        if stop_seqs and parsed["content"]:
            earliest = -1
            for seq in stop_seqs:
                pos = parsed["content"].find(seq)
                if pos >= 0 and (earliest < 0 or pos < earliest):
                    earliest = pos
            if earliest >= 0:
                parsed["content"] = parsed["content"][:earliest]
                parsed["tool_calls"] = []
                parsed["finish_reason"] = "stop"
                stopped_by_seq = True
        if response["eos"] and not stopped_by_seq and plan["payload"].get("tool_choice") == "required" and not parsed["tool_calls"]:
            raise AdapterError("model did not produce the required function call", 502)
        if plan["payload"].get("parallel_tool_calls") is False and len(parsed["tool_calls"]) > 1:
            raise AdapterError("model produced multiple calls when disabled", 502)
        for index, call in enumerate(parsed["tool_calls"]):
            call["id"] = "call_{}_{}".format(request_id[9:], index)
        message = dict(role="assistant", content=parsed["content"])
        if parsed["reasoning_content"]:
            message["reasoning_content"] = parsed["reasoning_content"]
        if parsed["tool_calls"]:
            message["tool_calls"] = parsed["tool_calls"]
        normalized = base.normalize_messages(
            plan["reordered_messages"] + [message, dict(role="user", content="")]
        )[-2]
        close_suffix = None
        if response["eos"] and not stopped_by_seq and raw.endswith(IM_END):
            close_suffix = ""
        elif not response["eos"] and not stopped_by_seq and generated and not parsed["tool_calls"]:
            close_suffix = (THINK_CLOSE + IM_END) if (plan["thinking_prefilled"] and THINK_CLOSE not in raw) else IM_END
        if close_suffix is not None:
            self.records.append(dict(
                index=len(plan["reordered_messages"]),
                prefix=base.fingerprint(plan["reordered_messages"]),
                signature=base.assistant_signature(normalized),
                raw=raw,
                token_ids=list(generated),
                close_suffix=close_suffix,
                reasoning=parsed["reasoning_content"],
                effort=plan["effort"],
                thinking_prefilled=plan["thinking_prefilled"],
            ))
            self.records = self.records[-1024:]
            self._save_records()
        smp = plan.get("sampling") or {}
        sampling_label = "greedy" if (
            smp.get("temperature", 0) == 0
            and smp.get("presence_penalty", 0) == 0
            and smp.get("frequency_penalty", 0) == 0
            and smp.get("repetition_penalty", 1) == 1
        ) else "sampled"
        result = dict(
            id=request_id,
            object="chat.completion",
            created=int(time.time()),
            model=base.MODEL_ID,
            choices=[dict(index=0, message=message, finish_reason=parsed["finish_reason"])],
            usage=dict(
                prompt_tokens=len(plan["ids"]),
                completion_tokens=len(visible_ids),
                total_tokens=len(plan["ids"]) + len(visible_ids),
                prompt_tokens_details=dict(cached_tokens=plan["reused"]),
            ),
            nanoattention=dict(
                cache_reset=plan["reset"],
                reused_prefix_tokens=plan["reused"],
                new_prefill_tokens=len(plan["suffix"]),
                cache_after=response["cache_after"],
                prefill_seconds=prefill_seconds,
                decode_seconds=decode_seconds,
                cache_source=plan.get("cache_source", "cold"),
                cache_flush_seconds=flush_seconds,
                kv_allocated_bytes=response["kv_allocated_bytes"],
                kv_valid_bytes=response["kv_valid_bytes"],
                kv_storage=response.get("kv_storage", "fp32"),
                dispatches=response.get("dispatches", 0),
                speculative_batches=response.get("speculative_batches", 0),
                speculative_proposed=response.get("speculative_proposed", 0),
                speculative_accepted=response.get("speculative_accepted", 0),
                effective_max_tokens=plan["budget"],
                sampling=sampling_label,
                sampling_params=smp,
            ),
        )
        self.metrics.append(dict(
            result["nanoattention"],
            prompt_tokens=len(plan["ids"]),
            completion_tokens=len(visible_ids),
            finish_reason=parsed["finish_reason"],
            tool_call_count=len(parsed["tool_calls"]),
            worker_starts=self.worker_starts,
        ))
        self.metrics = self.metrics[-256:]
        if self.record:
            na = result["nanoattention"]
            line = dict(
                index=len(self.metrics),
                prompt_ids=plan["ids"],
                suffix_ids=plan["suffix"],
                generated_ids=generated,
                reused_prefix_tokens=plan["reused"],
                reset=plan["reset"],
                prefill_seconds=na["prefill_seconds"],
                decode_seconds=na["decode_seconds"],
                speculative_batches=na.get("speculative_batches", 0),
                speculative_proposed=na.get("speculative_proposed", 0),
                speculative_accepted=na.get("speculative_accepted", 0),
                finish_reason=parsed["finish_reason"],
                tool_calls=[c["function"]["name"] for c in parsed["tool_calls"]],
            )
            with open(self.record, "a") as stream:
                stream.write(json.dumps(line) + "\n")
        return result, parsed

    def execute(self, plan):
        self.active = True
        try:
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            if self.worker is None:
                self.worker = self.worker_factory(self.command, timeout=self.timeout).__enter__()
                self.worker_starts += 1
                self._warm()
            on_delta = None
            if plan.get("stop") and hasattr(self.worker, "request_stream"):
                splitter = IncrementalQwen4Splitter(
                    self.tokenizer, plan["thinking_prefilled"], stop_sequences=plan["stop"]
                )
                stop_cancelled = [False]

                def _watch_stop(tok, is_eos):
                    if plan.get("cancelled") or plan["epoch"] != self.epoch or self.closed:
                        return
                    splitter.feed_token(tok, is_eos)
                    if splitter.stopped_by_sequence and not stop_cancelled[0]:
                        stop_cancelled[0] = True
                        if hasattr(self.worker, "cancel"):
                            self.worker.cancel()

                on_delta = _watch_stop
            response, generated, prefill_seconds, decode_seconds, flush_seconds = self._run_native_chunks(
                plan, on_delta=on_delta
            )
            if plan.get("cancelled"):
                if "committed_ids" in plan:
                    self.cached_ids = plan["committed_ids"]
                    self.needs_reset = False
                print(json.dumps(dict(
                    event="request_cancelled",
                    generated_tokens=len(generated),
                    cache_after=len(self.cached_ids),
                    worker_alive=True,
                )), flush=True)
                return None
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            request_id = "chatcmpl-" + uuid.uuid4().hex
            result, _ = self._finalize_turn(
                plan, response, generated, prefill_seconds, decode_seconds, flush_seconds, request_id
            )
            self._maybe_periodic_checkpoint()
            return result
        except BaseException:
            self.failures += 1
            self.abort()
            raise
        finally:
            self.active = False

    def execute_stream(self, plan, on_event):
        """Stream live token deltas (`reasoning_content` / `content`), then validated `tool_calls` + `usage`."""
        self.active = True
        try:
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            if self.worker is None:
                self.worker = self.worker_factory(self.command, timeout=self.timeout).__enter__()
                self.worker_starts += 1
                self._warm()

            request_id = "chatcmpl-" + uuid.uuid4().hex
            created = int(time.time())
            model_name = plan["payload"].get("model", base.MODEL_ID)
            chunk_base = dict(id=request_id, object="chat.completion.chunk", created=created, model=model_name)

            def emit_chunk(delta, finish=None):
                on_event(("chunk", dict(chunk_base, choices=[dict(index=0, delta=delta, finish_reason=finish)])))

            emit_chunk(dict(role="assistant"))
            splitter = IncrementalQwen4Splitter(
                self.tokenizer,
                plan["thinking_prefilled"],
                stop_sequences=plan.get("stop", ()),
                tools=plan["tools"],
                call_id_prefix="call_{}_".format(request_id[9:]),
                allow_parallel_tool_calls=(plan["payload"].get("parallel_tool_calls") is not False),
            )
            stop_cancelled = [False]

            def on_delta(tok, is_eos):
                if plan.get("cancelled") or plan["epoch"] != self.epoch or self.closed:
                    return
                for field, value in splitter.feed_token(tok, is_eos):
                    emit_chunk({field: value})
                if splitter.stopped_by_sequence and not stop_cancelled[0]:
                    stop_cancelled[0] = True
                    if hasattr(self.worker, "cancel"):
                        self.worker.cancel()

            response, generated, prefill_seconds, decode_seconds, flush_seconds = self._run_native_chunks(
                plan, on_delta=on_delta
            )
            if plan.get("cancelled"):
                if "committed_ids" in plan:
                    self.cached_ids = plan["committed_ids"]
                    self.needs_reset = False
                print(json.dumps(dict(
                    event="request_cancelled",
                    generated_tokens=len(generated),
                    cache_after=len(self.cached_ids),
                    worker_alive=True,
                )), flush=True)
                return None
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)

            result, parsed = self._finalize_turn(
                plan, response, generated, prefill_seconds, decode_seconds, flush_seconds, request_id
            )

            full_r = parsed["reasoning_content"]
            sent_r = splitter.already_reasoning()
            if full_r.startswith(sent_r) and len(full_r) > len(sent_r):
                emit_chunk({"reasoning_content": full_r[len(sent_r):]})
            streamed_calls = splitter.streamed_tool_calls
            full_c = parsed["content"]
            sent_c = splitter.already_content()
            if (not streamed_calls or parsed["tool_calls"]) and full_c.startswith(sent_c) and len(full_c) > len(sent_c):
                emit_chunk({"content": full_c[len(sent_c):]})

            streamed_n = len(streamed_calls)
            for index, call in enumerate(parsed["tool_calls"]):
                if index < streamed_n:
                    continue
                emit_chunk(dict(tool_calls=[dict(call, index=index)]))

            emit_chunk({}, finish=parsed["finish_reason"])
            if (plan["payload"].get("stream_options") or {}).get("include_usage", False):
                on_event(("chunk", dict(chunk_base, choices=[], usage=result["usage"])))
            on_event(("done", result))
            self._maybe_periodic_checkpoint()
            return result
        except BaseException as error:
            self.failures += 1
            self.abort()
            on_event(("error", error))
            raise
        finally:
            self.active = False


class Qwen4Handler(Handler):
    def setup(self):
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def do_GET(self):
        if self.path == "/v1/models" and self.authenticated():
            self.json_response(200, dict(
                object="list",
                data=[
                    dict(id=alias, object="model", owned_by="nanoattention", context_length=self.server.backend.context)
                    for alias in ("flint", "qwen4", "qwen4-35b-a3b")
                ],
            ))
            return
        super().do_GET()

    def _client_disconnected(self):
        try:
            readable, _, errored = select.select([self.connection], [], [self.connection], 0)
            if errored:
                return True
            if readable:
                data = self.connection.recv(1, socket.MSG_PEEK)
                return data == b""
            return False
        except OSError:
            return True

    def do_POST(self):
        backend = self.server.backend
        ticket, plan, started, worker = None, None, False, None
        try:
            if self.path != "/v1/chat/completions":
                raise AdapterError("unknown endpoint", 404)
            if not self.authenticated():
                raise AdapterError("unauthorized", 401)
            if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                raise AdapterError("one Content-Length is required")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise AdapterError("invalid Content-Length")
            if not 0 < length <= self.server.max_body:
                raise AdapterError("request body exceeds limit", 413)
            data = self.rfile.read(length)
            if len(data) != length:
                raise AdapterError("incomplete request body")
            try:
                def invalid_constant(unused):
                    raise ValueError("invalid JSON constant")
                payload = json.loads(data, parse_constant=invalid_constant)
            except (ValueError, UnicodeError):
                raise AdapterError("invalid JSON request")
            ticket = backend.acquire_turn(is_disconnected=self._client_disconnected)
            plan = backend.prepare(payload)
            if not payload.get("stream", False):
                result_box = queue.Queue(maxsize=1)

                def run_sync():
                    try:
                        result_box.put((True, backend.execute(plan)))
                    except BaseException as err:
                        result_box.put((False, err))

                worker = threading.Thread(target=run_sync, daemon=True)
                worker.start()
                while True:
                    try:
                        ok, item = result_box.get(timeout=0.5)
                        break
                    except queue.Empty:
                        if self._client_disconnected():
                            raise ConnectionResetError("client disconnected")
                if not ok:
                    raise item
                if item is not None:
                    self.json_response(200, item)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            started = True

            event_queue = queue.Queue()
            worker = threading.Thread(
                target=backend.execute_stream, args=(plan, event_queue.put), daemon=True
            )
            worker.start()

            last_keepalive = time.monotonic()
            while True:
                try:
                    kind, item = event_queue.get(timeout=0.5)
                except queue.Empty:
                    if self._client_disconnected():
                        raise ConnectionResetError("client disconnected")
                    now = time.monotonic()
                    if now - last_keepalive >= KEEPALIVE_SECONDS:
                        self.wfile.write(b": native inference in progress\n\n")
                        self.wfile.flush()
                        last_keepalive = now
                    continue
                last_keepalive = time.monotonic()
                if kind == "chunk":
                    self.wfile.write(("data: " + json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n\n").encode())
                    self.wfile.flush()
                elif kind == "done":
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    break
                elif kind == "error":
                    message = str(item) if isinstance(item, AdapterError) else "native inference or tool protocol failed"
                    self.wfile.write(("data: " + json.dumps(dict(error=dict(message=message))) + "\n\n").encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    break
        except (BrokenPipeError, ConnectionError, TimeoutError, OSError):
            if worker is not None and worker.is_alive() and plan is not None:
                backend.soft_cancel(plan)
        except Exception as error:
            if started:
                if worker is not None and worker.is_alive() and plan is not None:
                    backend.soft_cancel(plan)
                else:
                    backend.abort()
            else:
                status = error.status if isinstance(error, AdapterError) else 502
                message = str(error) if isinstance(error, AdapterError) else "native inference or tool protocol failed"
                err_body = dict(message=message, type="invalid_request_error" if status < 500 else "server_error")
                if status == 400 and "context_length_exceeded" in message:
                    err_body["code"] = "context_length_exceeded"
                self.json_response(status, dict(error=err_body))
        finally:
            if worker is not None and worker.is_alive():
                if plan is not None and not plan.get("cancelled"):
                    backend.soft_cancel(plan)
                worker.join(timeout=SOFT_CANCEL_GRACE_SECONDS)
                if worker.is_alive():
                    backend.abort()
                    worker.join(timeout=10)
            if ticket is not None:
                backend.release_turn(ticket)
            self.close_connection = True


class Qwen4AdapterServer(AdapterServer):
    allow_reuse_address = True

    def __init__(self, address, backend, api_key, max_body=MAX_BODY):
        self.backend, self.api_key, self.max_body = backend, api_key, max_body
        super(AdapterServer, self).__init__(address, Qwen4Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "zig-out/bin/nano")
    parser.add_argument("--knobs", type=Path, help="knobs JSON preset (default: src/mega/presets/qwen4.json)")
    parser.add_argument("--draft", type=Path, help="DFlash 2 draft checkpoint directory")
    parser.add_argument("--no-draft", action="store_true", help="disable auto-detection of DFlash 2 draft")
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default=DEFAULT_EFFORT)
    parser.add_argument("--host", type=str, default="127.0.0.1", help="bind address (default: 127.0.0.1; use 0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=8080, help="bind port (0 chooses a disposable port)")
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=4096, help="default output token budget if request omits max_tokens")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=None, help="directory for LRU multi-session KV/GDN/DFlash2 cartridges")
    parser.add_argument("--cache-max-gb", type=float, default=12.0, help="max disk budget (GiB) for cached cartridges")
    parser.add_argument("--cache-min-tokens", type=int, default=256, help="minimum prompt tokens to save a cartridge")
    parser.add_argument("--cache-checkpoint-tokens", type=int, default=8192, help="periodic /fork checkpoint interval in tokens (0 to disable)")
    parser.add_argument("--strict-cache", action="store_true", help="hard-fail on KV cartridge load/flush errors instead of deleting and redoing cold prefill (also via NANO_STRICT_CACHE=1)")
    args = parser.parse_args()
    if args.draft is not None and args.no_draft:
        parser.error("--draft and --no-draft are mutually exclusive")

    config = json.loads((args.checkpoint / "config.json").read_text())
    text = config.get("text_config", config)
    max_ctx = text.get("max_position_embeddings", text.get("model_max_length", 1048576))
    vocab_size = text.get("vocab_size", config.get("vocab_size", 248320))
    eos = config.get("eos_token_id", text.get("eos_token_id", [248046, 248044]))
    eos = eos if isinstance(eos, list) else [eos]
    if not 0 < args.context <= max_ctx or not 0 < args.max_tokens < args.context:
        parser.error("invalid context or output cap")
    if not 0 <= args.port <= 65535 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("invalid port or timeout")

    draft_dir = None if args.no_draft else (args.draft.resolve() if args.draft else detect_draft_dir(args.checkpoint))
    command = native_command(
        args.binary.resolve(),
        args.checkpoint.resolve(),
        args.context,
        knobs=args.knobs.resolve() if args.knobs else None,
        draft=draft_dir,
    )
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.checkpoint), local_files_only=True, trust_remote_code=False, fix_mistral_regex=False
    )
    tokenizer.chat_template = (args.checkpoint / "chat_template.jinja").read_text()
    cartridge_cache = None
    if args.cache_dir is not None and args.cache_max_gb > 0:
        cartridge_cache = CartridgeCache(
            cache_dir=args.cache_dir,
            max_bytes=int(args.cache_max_gb * (1024 ** 3)),
            checkpoint_id=str(args.checkpoint.resolve()),
            context=args.context,
            has_draft=(draft_dir is not None),
            min_tokens=args.cache_min_tokens,
            dtype="f32",
        )
    backend = Qwen4Backend(
        tokenizer, command, args.context, eos, vocab_size, args.max_tokens, args.timeout,
        reasoning_effort=args.reasoning_effort, record=args.record,
        cartridge_cache=cartridge_cache,
        checkpoint_interval=args.cache_checkpoint_tokens,
        strict_cache=bool(args.strict_cache or os.environ.get("NANO_STRICT_CACHE", "").strip().lower() in ("1", "true", "yes")),
    )
    server = Qwen4AdapterServer((args.host, args.port), backend, os.environ.get("NANOATTENTION_API_KEY", "local"))
    stopped = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *unused: stopped.set())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(json.dumps(dict(
        event="ready",
        streaming=True,
        host=args.host,
        port=server.server_port,
        model=base.MODEL_ID,
        context_length=args.context,
        draft=str(draft_dir) if draft_dir else None,
        reasoning_effort=args.reasoning_effort,
        cache_dir=str(args.cache_dir) if cartridge_cache and cartridge_cache.enabled else None,
        cache_max_gb=args.cache_max_gb if cartridge_cache and cartridge_cache.enabled else 0,
        cache_entries=len(cartridge_cache.entries) if cartridge_cache and cartridge_cache.enabled else 0,
        cached_records=len(backend.records),
    )), flush=True)
    try:
        stopped.wait()
    finally:
        backend.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    main()
