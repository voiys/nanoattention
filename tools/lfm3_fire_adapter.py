#!/usr/bin/env python3
"""Standalone pure-stdlib continuous-batching OpenAI HTTP adapter for LFM3 on FireLang.

Bridges OpenAI `/v1/chat/completions` (sync and SSE streaming) onto a single
persistent `build/lfm3/nano-lfm3 --serve-batch` NDJSON worker, admitting new
requests into free GPU slots between every decode `step` and freeing cancelled
slots immediately on client disconnect.

Zero third-party dependencies and zero imports from unmerged sibling adapters.
Image inputs use `build/lfm3/nano-lfm3-vision` to produce `LFVF0001` feature
files and expand `<|image|>` (125030) to the exact returned `nTok` count.
"""
import argparse
import base64
import binascii
from collections import OrderedDict, deque
import copy
import hashlib
import heapq
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import queue
import re
import select
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from urllib.error import URLError
from urllib.parse import unquote, urlparse
from urllib.request import HTTPRedirectHandler, Request as UrlRequest, build_opener
import uuid

MAX_BODY = 32 * 1024 * 1024
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_WORKER_LINE_BYTES = 1048576  # Matches readLine(1048576) in fire/lfm3/batch.fire
MAX_MESSAGES = 4096
MAX_STOP_SEQUENCES = 16
DEFAULT_MAX_BATCH = 32
DEFAULT_MAX_CTX = 4096
DEFAULT_MAX_COMPLETION = 4096
DEFAULT_IMAGE_TOKEN_ID = 125030
DEFAULT_EOS_TOKEN_ID = 124900
DEFAULT_VISION_TIMEOUT = 120.0
KEEPALIVE_SECONDS = 2.0
IMAGE_IO_CHUNK = 65536
U64_MAX_SENTINEL = (1 << 64) - 1
LFVF_MAGIC = b"LFVF0001"
_ASCII_WS_TABLE = str.maketrans("", "", " \t\r\n\f\v")

BOS_TOKEN = "<|startoftext|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ENDOFTEXT = "<|endoftext|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
FN_PREFIX = "<function="
FN_CLOSE = "</function>"
PARAM_PREFIX = "<parameter="
PARAM_CLOSE = "</parameter>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PLACEHOLDER = "<|image|>"
VIDEO_PLACEHOLDER = "<|video|>"
CFM_TAG = "CONTINUE_FINAL_MESSAGE_TAG "

TEXT_MODEL_ALIASES = ("LFM3-1.7B", "lfm3-1.7b", "lfm3")
VISION_MODEL_ALIASES = ("LFM3-VL-2B", "lfm3-vl-2b", "lfm3-vl", "lfm3")

_ALLOWED_IMAGE_MIMES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/jpg",
        "image/webp",
        "image/gif",
        "image/bmp",
        "image/tiff",
    }
)
_MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
}


class AdapterError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = int(status)


class ProtocolError(ValueError):
    """Raised when model tool-call output or schema cannot be safely parsed."""


# ---- Pure-stdlib LFM3 ByteLevel BPE tokenizer ----

# Exact PropList.txt White_Space set used by Oniguruma `\s` and LFM3 tokenizer.
_WHITE_SPACE_RANGES = (
    (0x09, 0x0D),
    (0x20, 0x20),
    (0x85, 0x85),
    (0xA0, 0xA0),
    (0x1680, 0x1680),
    (0x2000, 0x200A),
    (0x2028, 0x2029),
    (0x202F, 0x202F),
    (0x205F, 0x205F),
    (0x3000, 0x3000),
)
_WHITE_SPACE_SET = frozenset(
    cp for lo, hi in _WHITE_SPACE_RANGES for cp in range(lo, hi + 1)
)
_CLS_OTHER = 0
_CLS_LETTER = 1
_CLS_NUMBER = 2
_CLS_SPACE = 3


def _build_ascii_class():
    table = [_CLS_OTHER] * 128
    for cp in range(128):
        if cp in _WHITE_SPACE_SET:
            table[cp] = _CLS_SPACE
        else:
            cat = unicodedata.category(chr(cp))[0]
            if cat == "L":
                table[cp] = _CLS_LETTER
            elif cat == "N":
                table[cp] = _CLS_NUMBER
    return tuple(table)


_ASCII_CLASS = _build_ascii_class()


def _char_class(ch):
    cp = ord(ch)
    if cp < 128:
        return _ASCII_CLASS[cp]
    if cp in _WHITE_SPACE_SET:
        return _CLS_SPACE
    cat = unicodedata.category(ch)[0]
    if cat == "L":
        return _CLS_LETTER
    if cat == "N":
        return _CLS_NUMBER
    return _CLS_OTHER


def _build_byte_level_tables():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}, {chr(c): b for b, c in zip(bs, cs)}


_BYTE_TO_UNICODE, _UNICODE_TO_BYTE = _build_byte_level_tables()


def _byte_level_decode(token_str):
    out = bytearray()
    for ch in token_str:
        b = _UNICODE_TO_BYTE.get(ch)
        if b is None:
            return token_str.encode("utf-8"), False
        out.append(b)
    return bytes(out), True


def _llama3_piece_end(text, i):
    """Match Llama 3 / LFM3 Split regex at index `i`."""
    n = len(text)
    c0 = text[i]
    k0 = _char_class(c0)
    j1 = i + 1

    # (?i:'s|'t|'re|'ve|'m|'ll|'d) — including U+017F (long s) folding to 's.
    if c0 == "'" and j1 < n:
        c1 = text[j1]
        j2 = j1 + 1
        if c1 in ("s", "S", "\u017f", "t", "T", "m", "M", "d", "D"):
            return j2
        if c1 in ("r", "R", "v", "V") and j2 < n and text[j2] in ("e", "E"):
            return j2 + 1
        if c1 in ("l", "L") and j2 < n and text[j2] in ("l", "L"):
            return j2 + 1

    # [^\r\n\p{L}\p{N}]?\p{L}+
    if k0 == _CLS_LETTER:
        j = j1
        while j < n and _char_class(text[j]) == _CLS_LETTER:
            j += 1
        return j
    if k0 != _CLS_NUMBER and c0 not in ("\r", "\n") and j1 < n:
        if _char_class(text[j1]) == _CLS_LETTER:
            j = j1 + 1
            while j < n and _char_class(text[j]) == _CLS_LETTER:
                j += 1
            return j

    # \p{N}{1,3}
    if k0 == _CLS_NUMBER:
        j = j1
        count = 1
        while count < 3 and j < n and _char_class(text[j]) == _CLS_NUMBER:
            j += 1
            count += 1
        return j

    # ' '?[^\s\p{L}\p{N}]+[\r\n]*
    other_start = -1
    if k0 == _CLS_OTHER:
        other_start = j1
    elif c0 == " " and j1 < n and _char_class(text[j1]) == _CLS_OTHER:
        other_start = j1 + 1
    if other_start >= 0:
        j = other_start
        while j < n and _char_class(text[j]) == _CLS_OTHER:
            j += 1
        while j < n and text[j] in ("\r", "\n"):
            j += 1
        return j

    # \s*[\r\n]+ | \s+(?!\S) | \s+
    j = j1
    last = i
    newline = i if c0 in ("\r", "\n") else -1
    while j < n and _char_class(text[j]) == _CLS_SPACE:
        if text[j] in ("\r", "\n"):
            newline = j
        last = j
        j += 1
    if newline >= 0:
        return newline + 1
    if j == n:
        return j
    if last > i:
        return last
    return j


def _compile_added_regex(tokens):
    if not tokens:
        return None
    ordered = sorted((t["content"] for t in tokens), key=len, reverse=True)
    return re.compile("|".join(re.escape(tok) for tok in ordered))


class LFM3Tokenizer:
    """Pure-stdlib ByteLevel BPE tokenizer matching LFM3's `tokenizer.json`."""

    kind = "stdlib-bpe"

    def __init__(
        self,
        raw_vocab,
        merges_by_pair,
        byte_ids,
        added_tokens,
        id_to_bytes,
        special_ids,
        ignore_merges=True,
        cache_limit=65536,
    ):
        self.raw_vocab = raw_vocab
        self.merges = merges_by_pair
        self.byte_ids = byte_ids
        self.id_to_bytes = id_to_bytes
        self.special_ids = special_ids
        self.ignore_merges = bool(ignore_merges)
        self.added_map = {t["content"]: t["id"] for t in added_tokens}
        self._non_norm_re = _compile_added_regex(
            [t for t in added_tokens if not t["normalized"]]
        )
        self._norm_re = _compile_added_regex(
            [t for t in added_tokens if t["normalized"]]
        )
        self._bpe_cache = OrderedDict()
        self._cache_limit = max(0, int(cache_limit))
        self.vocab_size = (max(id_to_bytes) + 1) if id_to_bytes else 0

    @classmethod
    def from_file(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("normalizer") is not None:
            raise AdapterError(f"unsupported tokenizer normalizer: {data['normalizer']}", 500)
        model = data.get("model")
        if not isinstance(model, dict) or model.get("type") != "BPE":
            raise AdapterError("LFM3 tokenizer requires a BPE model", 500)
        if model.get("dropout") is not None:
            raise AdapterError("BPE dropout is not supported", 500)
        if model.get("byte_fallback"):
            raise AdapterError("BPE byte_fallback is not supported", 500)
        if model.get("unk_token") is not None:
            raise AdapterError("BPE unk_token is not supported", 500)
        pre = data.get("pre_tokenizer")
        if isinstance(pre, dict) and pre.get("type") == "Sequence":
            steps = pre.get("pretokenizers") or []
            if (
                len(steps) != 2
                or steps[0].get("type") != "Split"
                or steps[1].get("type") != "ByteLevel"
            ):
                raise AdapterError("unsupported LFM3 pre_tokenizer sequence", 500)
            if steps[1].get("add_prefix_space"):
                raise AdapterError("ByteLevel add_prefix_space=true is not supported", 500)
            expected_pat = (
                "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|"
                "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
            )
            pat = (steps[0].get("pattern") or {}).get("Regex")
            if pat != expected_pat:
                raise AdapterError(f"unexpected LFM3 pre_tokenizer regex: {pat!r}", 500)
        elif pre is not None:
            raise AdapterError(f"unsupported LFM3 pre_tokenizer: {pre}", 500)
        vocab = model.get("vocab")
        merges = model.get("merges")
        if not isinstance(vocab, dict) or not isinstance(merges, list):
            raise AdapterError("invalid BPE vocab or merges in tokenizer.json", 500)
        return cls.from_vocab(
            vocab=vocab,
            merges=merges,
            added_tokens=data.get("added_tokens") or [],
            ignore_merges=bool(model.get("ignore_merges", False)),
        )

    @classmethod
    def from_vocab(cls, vocab, merges, added_tokens=(), ignore_merges=True):
        raw_vocab = {}
        byte_ids = [None] * 256
        id_to_bytes = {}
        for tok_str, tid in vocab.items():
            if type(tid) is not int or tid < 0:
                raise AdapterError(f"invalid vocab id for {tok_str!r}", 500)
            if tid in id_to_bytes:
                raise AdapterError(f"duplicate vocab id {tid}", 500)
            raw, in_alphabet = _byte_level_decode(tok_str)
            id_to_bytes[tid] = raw
            if in_alphabet or len(tok_str) == 0:
                raw_vocab[raw] = tid
                if len(raw) == 1 and len(tok_str) == 1:
                    byte_ids[raw[0]] = tid

        merges_by_pair = {}
        for rank, item in enumerate(merges):
            if isinstance(item, list) and len(item) == 2:
                left_s, right_s = item[0], item[1]
            elif isinstance(item, str):
                parts = item.split(" ")
                if len(parts) != 2:
                    raise AdapterError(f"invalid merge entry at rank {rank}", 500)
                left_s, right_s = parts
            else:
                raise AdapterError(f"invalid merge entry at rank {rank}", 500)
            l_id = vocab.get(left_s)
            r_id = vocab.get(right_s)
            m_id = vocab.get(left_s + right_s)
            if l_id is None or r_id is None or m_id is None:
                raise AdapterError(f"merge {rank} references token missing from vocab", 500)
            merges_by_pair[(l_id << 32) | r_id] = (rank, m_id)

        parsed_added = []
        special_contents = set()
        seen_contents = set()
        for entry in added_tokens:
            if not isinstance(entry, dict):
                raise AdapterError("added_tokens entry must be an object", 500)
            content = entry.get("content")
            if not isinstance(content, str) or not content:
                continue
            for flag in ("single_word", "lstrip", "rstrip"):
                if entry.get(flag):
                    raise AdapterError(
                        f"added token {content!r}: {flag}=true is not supported", 500
                    )
            tid = entry.get("id")
            if type(tid) is not int or tid < 0:
                raise AdapterError(f"added token {content!r} has invalid id", 500)
            if content in seen_contents:
                raise AdapterError(f"duplicate added token {content!r}", 500)
            seen_contents.add(content)
            special = bool(entry.get("special", False))
            normalized = bool(entry["normalized"]) if "normalized" in entry else (not special)
            if special:
                special_contents.add(content)
            parsed_added.append(
                dict(content=content, id=tid, special=special, normalized=normalized)
            )
            raw, _ = _byte_level_decode(content)
            id_to_bytes[tid] = raw

        special_ids = {t["id"] for t in parsed_added if t["content"] in special_contents}
        return cls(
            raw_vocab=raw_vocab,
            merges_by_pair=merges_by_pair,
            byte_ids=byte_ids,
            added_tokens=parsed_added,
            id_to_bytes=id_to_bytes,
            special_ids=special_ids,
            ignore_merges=ignore_merges,
        )

    def _bpe_word(self, word_bytes):
        if self.ignore_merges:
            whole = self.raw_vocab.get(word_bytes)
            if whole is not None:
                return (whole,)
        cached = self._bpe_cache.get(word_bytes)
        if cached is not None:
            self._bpe_cache.move_to_end(word_bytes)
            return cached

        syms = [self.byte_ids[b] for b in word_bytes if self.byte_ids[b] is not None]
        m = len(syms)
        if m <= 1:
            res = tuple(syms)
        else:
            prev_idx = list(range(-1, m - 1))
            next_idx = list(range(1, m)) + [-1]
            alive = [True] * m
            merges = self.merges
            heap = []
            for i in range(m - 1):
                hit = merges.get((syms[i] << 32) | syms[i + 1])
                if hit is not None:
                    heap.append((hit[0], i, hit[1]))
            heapq.heapify(heap)
            while heap:
                rank, pos, merged_id = heapq.heappop(heap)
                if not alive[pos]:
                    continue
                nxt = next_idx[pos]
                if nxt < 0 or not alive[nxt]:
                    continue
                cur_hit = merges.get((syms[pos] << 32) | syms[nxt])
                if cur_hit is None or cur_hit[0] != rank or cur_hit[1] != merged_id:
                    continue
                syms[pos] = merged_id
                alive[nxt] = False
                nn = next_idx[nxt]
                next_idx[pos] = nn
                if nn >= 0:
                    prev_idx[nn] = pos
                p = prev_idx[pos]
                if p >= 0:
                    phit = merges.get((syms[p] << 32) | syms[pos])
                    if phit is not None:
                        heapq.heappush(heap, (phit[0], p, phit[1]))
                if nn >= 0:
                    nhit = merges.get((syms[pos] << 32) | syms[nn])
                    if nhit is not None:
                        heapq.heappush(heap, (nhit[0], pos, nhit[1]))
            res = tuple(syms[i] for i in range(m) if alive[i])

        if self._cache_limit > 0:
            if len(self._bpe_cache) >= self._cache_limit:
                self._bpe_cache.popitem(last=False)
            self._bpe_cache[word_bytes] = res
        return res

    def _encode_pretokenized(self, text, out):
        n = len(text)
        i = 0
        while i < n:
            end = _llama3_piece_end(text, i)
            out.extend(self._bpe_word(text[i:end].encode("utf-8")))
            i = end

    def _encode_normalized(self, text, out):
        if not text:
            return
        regex = self._norm_re
        if regex is None:
            self._encode_pretokenized(text, out)
            return
        pos = 0
        for match in regex.finditer(text):
            if match.start() > pos:
                self._encode_pretokenized(text[pos : match.start()], out)
            out.append(self.added_map[match.group(0)])
            pos = match.end()
        if pos < len(text):
            self._encode_pretokenized(text[pos:], out)

    def encode(self, text, add_special_tokens=False):
        if not text:
            return []
        out = []
        regex = self._non_norm_re
        if regex is None:
            self._encode_normalized(text, out)
            return out
        pos = 0
        for match in regex.finditer(text):
            if match.start() > pos:
                self._encode_normalized(text[pos : match.start()], out)
            out.append(self.added_map[match.group(0)])
            pos = match.end()
        if pos < len(text):
            self._encode_normalized(text[pos:], out)
        return out

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        if not ids:
            return ""
        buf = bytearray()
        special = self.special_ids
        lookup = self.id_to_bytes
        for tid in ids:
            if skip_special_tokens and tid in special:
                continue
            raw = lookup.get(tid)
            if raw is not None:
                buf.extend(raw)
        return buf.decode("utf-8", errors="replace")

    def convert_tokens_to_ids(self, token):
        if token in self.added_map:
            return self.added_map[token]
        raw, in_alphabet = _byte_level_decode(token)
        if in_alphabet and raw in self.raw_vocab:
            return self.raw_vocab[raw]
        return self.raw_vocab.get(token.encode("utf-8"))


# ---- LFM3 ChatML template rendering ----

def _render_value(v):
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def _is_image_part(item):
    return isinstance(item, dict) and item.get("type") in ("image", "image_url", "input_image")


def _parse_content(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        ptype = content.get("type")
        if ptype in ("image", "image_url", "input_image"):
            return f"{VISION_START}{IMAGE_PLACEHOLDER}{VISION_END}"
        if ptype == "video":
            return f"{VISION_START}{VIDEO_PLACEHOLDER}{VISION_END}"
        if ptype in ("text", "input_text"):
            return str(content.get("text") or "")
        return json.dumps(content, ensure_ascii=False)
    if isinstance(content, (list, tuple)):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                ptype = item.get("type")
                if ptype in ("image", "image_url", "input_image"):
                    parts.append(f"{VISION_START}{IMAGE_PLACEHOLDER}{VISION_END}")
                elif ptype == "video":
                    parts.append(f"{VISION_START}{VIDEO_PLACEHOLDER}{VISION_END}")
                elif ptype in ("text", "input_text"):
                    parts.append(str(item.get("text") or ""))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        return "".join(parts)
    return json.dumps(content, ensure_ascii=False)


def _tool_to_json(tool):
    fn = tool["function"] if isinstance(tool.get("function"), dict) else tool
    items = []
    for k, v in fn.items():
        if k != "defer_loading":
            items.append(
                json.dumps(k, ensure_ascii=False) + ": " + json.dumps(v, ensure_ascii=False)
            )
    return "{" + ", ".join(items) + "}"


def _render_tool_calls(tool_calls):
    blocks = []
    for tc in tool_calls:
        func = tc["function"] if isinstance(tc.get("function"), dict) else tc
        func_args = func.get("arguments")
        if isinstance(func_args, str):
            if func_args.strip() in ("", "{}", "null"):
                func_args = {}
            else:
                raise AdapterError(
                    "tool_call arguments must be a mapping or valid JSON object string"
                )
        lines = [f"<tool_call>\n<function={func['name']}>\n"]
        if isinstance(func_args, dict):
            for arg_name, arg_value in func_args.items():
                lines.append(
                    f"<parameter={arg_name}>\n{_render_value(arg_value)}\n</parameter>\n"
                )
        lines.append("</function>\n</tool_call>")
        blocks.append("".join(lines))
    return "\n\n".join(blocks)


def _is_tool_reference(item):
    return isinstance(item, dict) and item.get("type") == "tool_reference"


def _referenced_tool_to_json(name, tools):
    found = None
    for tool in tools or ():
        fn = tool["function"] if isinstance(tool.get("function"), dict) else tool
        if fn.get("name") == name:
            found = fn
    if found is None:
        raise AdapterError(f"Tool reference '{name}' not found in available tools")
    return _tool_to_json(found)


def _render_tool_list_block(raw_tools):
    if isinstance(raw_tools, str):
        return raw_tools
    if isinstance(raw_tools, dict):
        return _tool_to_json(raw_tools)
    return "\n".join(_tool_to_json(t) for t in raw_tools)


def _render_tool_response(content, tools=None):
    if isinstance(content, str) and "<tool_response>" in content:
        return content
    out = ["<tool_response>\n"]
    if isinstance(content, str):
        out.append(content)
    elif isinstance(content, dict):
        out.append(_parse_content(content))
    elif isinstance(content, (list, tuple)):
        n = len(content)
        for i, item in enumerate(content):
            if i > 0:
                out.append("\n")
            if _is_tool_reference(item):
                if i == 0 or not _is_tool_reference(content[i - 1]):
                    out.append("<additional_tools>\n")
                out.append(_referenced_tool_to_json(item.get("name"), tools))
                if i == n - 1 or not _is_tool_reference(content[i + 1]):
                    out.append("\n</additional_tools>")
            elif (
                isinstance(item, dict)
                and isinstance(item.get("result"), dict)
                and "tools" in item["result"]
            ):
                out.append("<additional_tools>\n")
                out.append(_render_tool_list_block(item["result"]["tools"]))
                out.append("\n</additional_tools>")
            else:
                out.append(_parse_content(item))
    elif content is not None:
        out.append(json.dumps(content, ensure_ascii=False))
    out.append("\n</tool_response>")
    return "".join(out)


def reorder_tool_messages(messages):
    """Reorder contiguous text-only tool runs to match assistant tool_calls order."""
    out = []
    call_ids = []
    pending = []
    unresolved = False

    def is_text_only(content):
        if content is None or isinstance(content, str):
            return True
        if isinstance(content, list):
            return all(
                isinstance(p, str) or (isinstance(p, dict) and p.get("type") == "text")
                for p in content
            )
        return False

    def flush():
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
            flush()
            if copied.get("role") == "assistant":
                call_ids = [
                    str(c["id"])
                    for c in (copied.get("tool_calls") or [])
                    if isinstance(c, dict) and c.get("id") is not None
                ]
            out.append(copied)
            continue
        if not is_text_only(copied.get("content")):
            unresolved = True
        cid = copied.get("tool_call_id")
        pos = None
        if cid is not None:
            cid_s = str(cid)
            for idx, known in enumerate(call_ids):
                if known == cid_s:
                    pos = idx
                    break
        if pos is None:
            unresolved = True
        pending.append((pos, copied))
    flush()
    return out


def render_lfm3_prompt(
    messages,
    *,
    tools=None,
    add_generation_prompt=True,
    enable_thinking=False,
    preserve_thinking=False,
):
    """Render OpenAI messages/tools in LFM3's ChatML template format."""
    out = [BOS_TOKEN]
    system_prompt = ""
    rest = list(messages or ())
    if rest and rest[0].get("role") == "system":
        if rest[0].get("content"):
            system_prompt = _parse_content(rest[0]["content"]).strip()
        rest = rest[1:]

    if tools:
        tool_lines = []
        for tool in tools:
            fn = tool["function"] if isinstance(tool.get("function"), dict) else tool
            if not (fn.get("defer_loading") or tool.get("defer_loading")):
                tool_lines.append(_tool_to_json(fn))
        if tool_lines:
            tools_block = "<tools>\n" + "\n".join(tool_lines) + "\n</tools>"
            system_prompt = f"{system_prompt}\n\n{tools_block}" if system_prompt else tools_block

    if system_prompt:
        out.append(f"{IM_START}system\n{system_prompt}{IM_END}\n")

    last_user_index = -1
    for i, msg in enumerate(rest):
        if msg.get("role") == "user":
            last_user_index = i

    carry = []
    n = len(rest)
    for i, msg in enumerate(rest):
        nxt = rest[i + 1] if i + 1 < n else None
        role = msg.get("role")
        merge = (
            role == "tool"
            and not msg.get("additional_tools")
            and nxt is not None
            and nxt.get("role") == "tool"
            and not nxt.get("additional_tools")
            and bool(msg.get("tool_call_id"))
            and nxt.get("tool_call_id") == msg.get("tool_call_id")
        )
        items = []
        if role == "tool" and not msg.get("additional_tools"):
            c = msg.get("content")
            if isinstance(c, str):
                items = [{"type": "text", "text": c}] if c else []
            elif isinstance(c, dict):
                items = [c]
            elif isinstance(c, (list, tuple)):
                items = list(c)
            elif c is not None:
                items = [c]
        if merge:
            carry.extend(items)
            continue

        out.append(f"{IM_START}{role}\n")
        if role == "assistant":
            has_thinking = any(k in msg for k in ("thinking", "reasoning", "reasoning_content"))
            if "thinking" in msg:
                thinking = msg["thinking"]
            elif "reasoning" in msg:
                thinking = msg["reasoning"]
            else:
                thinking = msg.get("reasoning_content")
            keep_thinking = bool(preserve_thinking) or i > last_user_index
            content = _parse_content(msg.get("content")) if msg.get("content") else ""
            if has_thinking and keep_thinking:
                out.append(f"{THINK_OPEN}{thinking or ''}{THINK_CLOSE}")
            elif keep_thinking and THINK_CLOSE not in (
                msg.get("content") if isinstance(msg.get("content"), str) else ""
            ):
                out.append(f"{THINK_OPEN}{THINK_CLOSE}")
            if not keep_thinking:
                if THINK_CLOSE in content:
                    content = content.split(THINK_CLOSE)[-1].strip()
                content = f"{THINK_OPEN}{THINK_CLOSE}{content}"
            has_cfm = content.endswith(CFM_TAG)
            if has_cfm:
                content = content[: -len(CFM_TAG)]
            out.append(content)
            if msg.get("tool_calls"):
                out.append(_render_tool_calls(msg["tool_calls"]))
            if has_cfm:
                out.append(CFM_TAG)
            out.append(f"{IM_END}\n")
        elif role == "tool":
            if msg.get("additional_tools"):
                at = msg["additional_tools"]
                src = at if isinstance(at, (dict, list)) else msg.get("content")
                if isinstance(src, str) and "<tool_response>" in src:
                    out.append(src)
                elif isinstance(src, str) and "<additional_tools>" in src:
                    out.append(f"<tool_response>\n{src}\n</tool_response>")
                elif src:
                    out.append(
                        f"<tool_response>\n<additional_tools>\n"
                        f"{_render_tool_list_block(src)}\n</additional_tools>\n</tool_response>"
                    )
            elif carry:
                out.append(_render_tool_response(carry + items, tools=tools))
                carry = []
            else:
                raw_c = "" if msg.get("content") is None else msg.get("content")
                out.append(_render_tool_response(raw_c, tools=tools))
            out.append(f"{IM_END}\n")
        else:
            if msg.get("content"):
                out.append(_parse_content(msg["content"]).strip())
            out.append(f"{IM_END}\n")

    if add_generation_prompt:
        out.append(f"{IM_START}assistant\n")
        out.append(THINK_OPEN if enable_thinking else f"{THINK_OPEN}{THINK_CLOSE}")
    return "".join(out)


# ---- <think> / <tool_call> parsing & streaming splitter ----

def _strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ProtocolError("Duplicate JSON object key: " + key)
            result[key] = value
        return result

    def number(raw_number):
        value = float(raw_number)
        if not math.isfinite(value):
            raise ProtocolError("Non-finite JSON number")
        return value

    def constant(value):
        raise ProtocolError("Invalid JSON constant: " + value)

    return json.loads(
        raw, object_pairs_hook=pairs, parse_float=number, parse_constant=constant
    )


def _is_type(value, kind):
    checks = {
        "string": lambda: isinstance(value, str),
        "integer": lambda: isinstance(value, int) and not isinstance(value, bool),
        "number": lambda: isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": lambda: isinstance(value, bool),
        "object": lambda: isinstance(value, dict),
        "array": lambda: isinstance(value, list),
        "null": lambda: value is None,
    }
    if kind not in checks:
        raise ProtocolError("Unsupported schema type: " + str(kind))
    return checks[kind]()


def _json_same(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_same(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_same(a, b) for a, b in zip(left, right))
    return left == right


def _validate_schema(value, schema):
    if schema is True:
        return
    if schema is False:
        raise ProtocolError("Value forbidden by schema")
    if not isinstance(schema, dict):
        raise ProtocolError("Schema must be an object or boolean")
    supported = {
        "type", "properties", "required", "additionalProperties", "items",
        "minItems", "maxItems", "uniqueItems", "minProperties", "maxProperties",
        "minLength", "maxLength", "pattern", "minimum", "maximum",
        "exclusiveMinimum", "exclusiveMaximum", "enum", "const", "anyOf",
        "oneOf", "allOf", "not", "title", "description", "default", "examples",
        "deprecated", "readOnly", "writeOnly", "format", "$schema", "$id",
        "$defs", "definitions",
    }
    if any(key not in supported for key in schema):
        raise ProtocolError("Unsupported schema keyword")
    kinds = schema.get("type")
    if kinds is not None:
        kinds = kinds if isinstance(kinds, list) else [kinds]
        if not kinds or not any(_is_type(value, kind) for kind in kinds):
            raise ProtocolError("Argument has the wrong JSON type")
    if "enum" in schema and not any(_json_same(value, x) for x in schema["enum"]):
        raise ProtocolError("Argument is not an allowed enum value")
    if "const" in schema and not _json_same(value, schema["const"]):
        raise ProtocolError("Argument differs from schema const")
    for keyword in ("anyOf", "oneOf", "allOf"):
        if keyword in schema:
            branches = schema[keyword]
            if not isinstance(branches, list) or not branches:
                raise ProtocolError("Schema alternatives must be nonempty lists")
            matches = sum(_schema_matches(value, branch) for branch in branches)
            if (
                (keyword == "anyOf" and not matches)
                or (keyword == "oneOf" and matches != 1)
                or (keyword == "allOf" and matches != len(branches))
            ):
                raise ProtocolError("Argument does not satisfy " + keyword)
    if "not" in schema and _schema_matches(value, schema["not"]):
        raise ProtocolError("Argument satisfies forbidden schema")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise ProtocolError("Schema properties must be an object")
        required = schema.get("required", [])
        if not isinstance(required, list) or any(not isinstance(k, str) for k in required):
            raise ProtocolError("Schema required must be a list of keys")
        if any(key not in value for key in required):
            raise ProtocolError("Missing required argument")
        for key, item in value.items():
            _validate_schema(item, properties.get(key, schema.get("additionalProperties", True)))
        if len(value) < schema.get("minProperties", 0):
            raise ProtocolError("Too few object properties")
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            raise ProtocolError("Too many object properties")
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            raise ProtocolError("Too few array items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ProtocolError("Too many array items")
        if schema.get("uniqueItems") and any(
            _json_same(item, other) for i, item in enumerate(value) for other in value[:i]
        ):
            raise ProtocolError("Duplicate array item")
        for item in value:
            _validate_schema(item, schema.get("items", True))
    elif isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            raise ProtocolError("String too short")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ProtocolError("String too long")
        if "pattern" in schema:
            try:
                matched = re.search(schema["pattern"], value)
            except (re.error, TypeError) as exc:
                raise ProtocolError("Invalid schema pattern") from exc
            if matched is None:
                raise ProtocolError("String does not match pattern")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        for key, fails in (
            ("minimum", lambda n: value < n),
            ("maximum", lambda n: value > n),
            ("exclusiveMinimum", lambda n: value <= n),
            ("exclusiveMaximum", lambda n: value >= n),
        ):
            if key in schema and fails(schema[key]):
                raise ProtocolError("Number violates " + key)


def _schema_matches(value, schema):
    try:
        _validate_schema(value, schema)
        return True
    except ProtocolError:
        return False


def _type_hints(schema):
    if not isinstance(schema, dict):
        return []
    if "type" in schema:
        kinds = schema["type"]
        return kinds if isinstance(kinds, list) else [kinds]
    result = []
    for keyword in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(keyword, [])
        if not isinstance(branches, list):
            raise ProtocolError("Schema alternatives must be lists")
        for branch in branches:
            hints = _type_hints(branch)
            result.extend(hints or ([None] if keyword != "allOf" else []))
    return result


def _is_pure_string_schema(schema):
    if not isinstance(schema, dict):
        return False
    try:
        kinds = _type_hints(schema)
    except ProtocolError:
        return False
    return bool(kinds) and all(kind == "string" for kind in kinds)


def _coerce_arg(raw, schema):
    kinds = _type_hints(schema)
    candidates = []
    if not kinds or any(kind != "string" for kind in kinds):
        try:
            candidates.append(_strict_json(raw))
        except ValueError:
            if not kinds or None in kinds:
                candidates.append(raw)
    if "string" in kinds:
        candidates.append(raw)
    valid = []
    for candidate in candidates:
        if _schema_matches(candidate, schema) and not any(
            _json_same(candidate, old) for old in valid
        ):
            valid.append(candidate)
    if len(valid) != 1:
        raise ProtocolError("Argument is invalid or ambiguous for its schema")
    return valid[0]


def _tool_schemas(tools):
    result = {}
    for tool in tools or []:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ProtocolError("Only OpenAI function tools are supported")
        function = tool.get("function", {})
        if not isinstance(function, dict):
            raise ProtocolError("Invalid function definition")
        name = function.get("name")
        if not isinstance(name, str) or not name or name in result:
            raise ProtocolError("Invalid or duplicate function name")
        schema = function.get("parameters", {"type": "object"})
        if not isinstance(schema, dict):
            raise ProtocolError("Function parameters must be an object schema")
        result[name] = schema
    return result


def _strip_single_edge_newline(value):
    if value.startswith("\r\n"):
        value = value[2:]
    elif value.startswith("\n"):
        value = value[1:]
    if value.endswith("\r\n"):
        value = value[:-2]
    elif value.endswith("\n"):
        value = value[:-1]
    return value


def _split_thinking(text, thinking_prefilled, stopped):
    cleaned = text.replace(IM_END, "").replace(ENDOFTEXT, "")
    if thinking_prefilled:
        if cleaned.startswith(THINK_OPEN):
            cleaned = cleaned[len(THINK_OPEN) :]
        close_idx = cleaned.find(THINK_CLOSE)
        if close_idx < 0:
            invalid = [] if not stopped else ["unclosed <think>"]
            return cleaned, "", True, invalid
        reasoning = cleaned[:close_idx]
        rest = cleaned[close_idx + len(THINK_CLOSE) :]
        invalid = ["nested <think> inside reasoning"] if THINK_OPEN in reasoning else []
        return reasoning, rest, False, invalid

    reasoning_parts = []
    rest_parts = []
    invalid = []
    pos = 0
    while pos < len(cleaned):
        open_idx = cleaned.find(THINK_OPEN, pos)
        close_idx = cleaned.find(THINK_CLOSE, pos)
        if open_idx < 0 and close_idx < 0:
            rest_parts.append(cleaned[pos:])
            break
        if close_idx >= 0 and (open_idx < 0 or close_idx < open_idx):
            rest_parts.append(cleaned[pos:close_idx])
            invalid.append("unmatched </think>")
            pos = close_idx + len(THINK_CLOSE)
            continue
        rest_parts.append(cleaned[pos:open_idx])
        end_idx = cleaned.find(THINK_CLOSE, open_idx + len(THINK_OPEN))
        if end_idx < 0:
            reasoning_parts.append(cleaned[open_idx + len(THINK_OPEN) :])
            if stopped:
                invalid.append("unclosed <think>")
            return "".join(reasoning_parts), "".join(rest_parts), True, invalid
        thought = cleaned[open_idx + len(THINK_OPEN) : end_idx]
        if THINK_OPEN in thought:
            invalid.append("nested <think> inside reasoning")
        reasoning_parts.append(thought)
        pos = end_idx + len(THINK_CLOSE)
    return "".join(reasoning_parts), "".join(rest_parts), False, invalid


def _parse_xml_call(body, schemas, index):
    gt = body.find(">")
    if gt < 0:
        raise ProtocolError("Malformed <function=> delimiter")
    name = body[len(FN_PREFIX) : gt].strip()
    if not name or "<" in name or name not in schemas:
        raise ProtocolError("Unknown or invalid function: " + name)
    schema = schemas[name]
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ProtocolError("Schema properties must be an object")

    arguments = {}
    pos = gt + 1
    while pos < len(body):
        while pos < len(body) and body[pos].isspace():
            pos += 1
        if body.startswith(PARAM_PREFIX, pos):
            k_start = pos + len(PARAM_PREFIX)
            k_gt = body.find(">", k_start)
            if k_gt < 0:
                raise ProtocolError("Malformed <parameter=> delimiter")
            key = body[k_start:k_gt].strip()
            if not key or "<" in key or key in arguments:
                raise ProtocolError("Empty, malformed, or duplicate parameter key: " + key)
            p_end = body.find(PARAM_CLOSE, k_gt + 1)
            if p_end < 0:
                raise ProtocolError("Unclosed </parameter> for key: " + key)
            raw_val = _strip_single_edge_newline(body[k_gt + 1 : p_end])
            arg_schema = properties.get(key, schema.get("additionalProperties", True))
            arguments[key] = _coerce_arg(raw_val, arg_schema)
            pos = p_end + len(PARAM_CLOSE)
            continue
        if body.startswith(FN_CLOSE, pos):
            if body[pos + len(FN_CLOSE) :].strip():
                raise ProtocolError("Unexpected trailing content after </function>")
            _validate_schema(arguments, schema)
            return {
                "id": f"call_{index}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False, allow_nan=False),
                },
            }
        raise ProtocolError("Expected <parameter=...> or </function>")
    raise ProtocolError("Unclosed <function=" + name + ">")


def _parse_json_call(body, schemas, index):
    obj = _strict_json(body)
    if not isinstance(obj, dict):
        raise ProtocolError("Tool call JSON must be an object")
    if "arguments" in obj and "args" in obj:
        raise ProtocolError("Tool call JSON cannot specify both arguments and args")
    if not set(obj).issubset({"name", "arguments", "args"}):
        raise ProtocolError("Unexpected keys in JSON tool call")
    name = obj.get("name")
    if not isinstance(name, str) or name not in schemas:
        raise ProtocolError("Unknown or invalid function: " + str(name))
    raw_args = obj.get("arguments", obj.get("args", {}))
    if isinstance(raw_args, str):
        raw_args = _strict_json(raw_args)
    if not isinstance(raw_args, dict):
        raise ProtocolError("Tool arguments must be an object for " + name)
    _validate_schema(raw_args, schemas[name])
    return {
        "id": f"call_{index}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(raw_args, ensure_ascii=False, allow_nan=False),
        },
    }


def parse_completion(text, tools, stopped=True, thinking_prefilled=True):
    if not isinstance(text, str):
        raise ProtocolError("Completion text must be a string")
    reasoning, rest, incomplete_thinking, invalid = _split_thinking(
        text, thinking_prefilled=thinking_prefilled, stopped=stopped
    )
    if not stopped or incomplete_thinking:
        if not stopped or not invalid:
            return dict(
                content=rest,
                reasoning_content=reasoning,
                tool_calls=[],
                finish_reason="length",
                invalid_calls=[],
            )
        return dict(
            content=rest,
            reasoning_content=reasoning,
            tool_calls=[],
            finish_reason="stop",
            invalid_calls=invalid,
        )

    schemas = _tool_schemas(tools)
    visible = []
    calls = []
    pos = 0
    while pos < len(rest):
        open_idx = rest.find(TOOL_OPEN, pos)
        close_idx = rest.find(TOOL_CLOSE, pos)
        if open_idx < 0 and close_idx < 0:
            visible.append(rest[pos:])
            break
        if close_idx >= 0 and (open_idx < 0 or close_idx < open_idx):
            visible.append(rest[pos:close_idx])
            invalid.append("unmatched </tool_call>")
            pos = close_idx + len(TOOL_CLOSE)
            continue
        visible.append(rest[pos:open_idx])
        end_idx = rest.find(TOOL_CLOSE, open_idx + len(TOOL_OPEN))
        if end_idx < 0:
            invalid.append("unclosed <tool_call>")
            visible.append(rest[open_idx:])
            break
        body = rest[open_idx + len(TOOL_OPEN) : end_idx]
        if TOOL_OPEN in body:
            invalid.append("nested <tool_call>")
        else:
            stripped = body.strip()
            try:
                if stripped.startswith(FN_PREFIX):
                    calls.append(_parse_xml_call(stripped, schemas, len(calls)))
                elif stripped.startswith("{"):
                    calls.append(_parse_json_call(stripped, schemas, len(calls)))
                else:
                    raise ProtocolError("Unrecognized tool call payload inside <tool_call>")
            except (ValueError, ProtocolError) as exc:
                invalid.append(str(exc))
        pos = end_idx + len(TOOL_CLOSE)

    for chunk in visible:
        if THINK_OPEN in chunk or THINK_CLOSE in chunk:
            invalid.append("unexpected thinking delimiter in visible content")
            break

    if invalid:
        return dict(
            content=rest,
            reasoning_content=reasoning,
            tool_calls=[],
            finish_reason="stop",
            invalid_calls=invalid,
        )
    return dict(
        content="".join(visible),
        reasoning_content=reasoning,
        tool_calls=calls,
        finish_reason="tool_calls" if calls else "stop",
        invalid_calls=[],
    )


def _holdback_len(buf, tags):
    best = 0
    for tag in tags:
        max_k = min(len(buf), len(tag) - 1)
        for k in range(max_k, best, -1):
            if buf.endswith(tag[:k]):
                best = k
                break
    return best


class IncrementalSplitter:
    """Live token-by-token splitter for `reasoning_content`, `content`, and `tool_calls`."""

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
        self.thinking_prefilled = bool(thinking_prefilled)
        self.stop_sequences = tuple(stop_sequences or ())
        self.call_id_prefix = call_id_prefix
        self.allow_parallel_tool_calls = bool(allow_parallel_tool_calls)
        try:
            self.schemas = _tool_schemas(tools) if (tools and call_id_prefix) else {}
        except (ValueError, ProtocolError):
            self.schemas = {}
        self.mode = "think" if self.thinking_prefilled else "content"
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
        if is_eos or self.mode == "done":
            return []
        self.pending_tokens.append(tok)
        piece = self.tokenizer.decode(
            self.pending_tokens,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if "\ufffd" in piece and len(self.pending_tokens) < 8:
            return []
        self.pending_tokens.clear()
        if not piece or self.mode == "tool_buffer":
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
                        self.buf = self.buf[len(THINK_OPEN) :]
                        continue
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
                    self.buf = self.buf[idx + len(hit) :]
                    if hit == THINK_CLOSE:
                        self.mode = "content"
                        continue
                    self.mode = "done"
                    self.buf = ""
                    break
                emit_n = len(self.buf) - _holdback_len(self.buf, tags)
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
                        self.buf = self.buf[idx + len(TOOL_OPEN) :]
                        if self.schemas and (
                            self.allow_parallel_tool_calls or not self.streamed_tool_calls
                        ):
                            self.mode = "tool_head"
                            continue
                        self.mode = "tool_buffer"
                        self.buf = ""
                        break
                    self.buf = self.buf[idx + len(hit) :]
                    if hit == THINK_OPEN:
                        self.mode = "think"
                        self.leading_checked = True
                        continue
                    if hit in self.stop_sequences:
                        self.stopped_by_sequence = True
                    self.mode = "done"
                    self.buf = ""
                    break
                emit_n = len(self.buf) - _holdback_len(self.buf, tags)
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
                        if (
                            len(self.buf) > 256
                            or "\n" in self.buf
                            or IM_END in self.buf
                            or ENDOFTEXT in self.buf
                        ):
                            self._abort_tool_stream()
                        break
                    name = self.buf[len(FN_PREFIX) : gt].strip()
                    if not name or "<" in name or name not in self.schemas:
                        self._abort_tool_stream()
                        break
                    self.buf = self.buf[gt + 1 :]
                    call_idx = len(self.streamed_tool_calls)
                    call_id = f"{self.call_id_prefix}{call_idx}"
                    self.cur_call = dict(
                        index=call_idx,
                        id=call_id,
                        name=name,
                        schema=self.schemas[name],
                        seen_keys=set(),
                        param_count=0,
                        closed=False,
                        failed=False,
                    )
                    self.streamed_tool_calls.append(self.cur_call)
                    out.append(
                        (
                            "tool_calls",
                            [
                                dict(
                                    index=call_idx,
                                    id=call_id,
                                    type="function",
                                    function=dict(name=name, arguments="{"),
                                )
                            ],
                        )
                    )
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
                        if (
                            len(self.buf) > 256
                            or "\n" in self.buf
                            or IM_END in self.buf
                            or ENDOFTEXT in self.buf
                        ):
                            self._abort_tool_stream()
                        break
                    key = self.buf[len(PARAM_PREFIX) : gt].strip()
                    if not key or "<" in key or key in self.cur_call["seen_keys"]:
                        self._abort_tool_stream()
                        break
                    schema = self.cur_call["schema"]
                    properties = schema.get("properties", {})
                    if not isinstance(properties, dict):
                        self._abort_tool_stream()
                        break
                    arg_schema = properties.get(key, schema.get("additionalProperties", True))
                    self.buf = self.buf[gt + 1 :]
                    self.cur_call["seen_keys"].add(key)
                    self.cur_param = dict(key=key, schema=arg_schema, leading_done=False)
                    if _is_pure_string_schema(arg_schema):
                        sep = ", " if self.cur_call["param_count"] > 0 else ""
                        frag = sep + json.dumps(key, ensure_ascii=False) + ': "'
                        self.cur_call["param_count"] += 1
                        out.append(
                            (
                                "tool_calls",
                                [
                                    dict(
                                        index=self.cur_call["index"],
                                        function=dict(arguments=frag),
                                    )
                                ],
                            )
                        )
                        self.mode = "tool_param_str"
                    else:
                        self.mode = "tool_param_buf"
                    continue
                if self.buf.startswith(FN_CLOSE):
                    self.buf = self.buf[len(FN_CLOSE) :]
                    self.cur_call["closed"] = True
                    out.append(
                        (
                            "tool_calls",
                            [dict(index=self.cur_call["index"], function=dict(arguments="}"))],
                        )
                    )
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
                    self.buf = self.buf[idx + len(PARAM_CLOSE) :]
                    if not self.cur_param["leading_done"]:
                        tail = _strip_single_edge_newline(tail)
                    elif tail.endswith("\r\n"):
                        tail = tail[:-2]
                    elif tail.endswith("\n"):
                        tail = tail[:-1]
                    frag = json.dumps(tail, ensure_ascii=False)[1:-1] + '"'
                    out.append(
                        (
                            "tool_calls",
                            [dict(index=self.cur_call["index"], function=dict(arguments=frag))],
                        )
                    )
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
                    elif self.buf.startswith("\n"):
                        self.buf = self.buf[1:]
                    self.cur_param["leading_done"] = True
                    if not self.buf:
                        break
                hb = _holdback_len(self.buf, (PARAM_CLOSE, IM_END, ENDOFTEXT))
                emit_n = len(self.buf) - hb - 2
                if emit_n > 0:
                    chunk = self.buf[:emit_n]
                    self.buf = self.buf[emit_n:]
                    frag = json.dumps(chunk, ensure_ascii=False)[1:-1]
                    out.append(
                        (
                            "tool_calls",
                            [dict(index=self.cur_call["index"], function=dict(arguments=frag))],
                        )
                    )
                break

            elif self.mode == "tool_param_buf":
                idx = self.buf.find(PARAM_CLOSE)
                if idx < 0:
                    if IM_END in self.buf or ENDOFTEXT in self.buf:
                        self._abort_tool_stream()
                        self.mode = "done"
                    break
                raw_val = _strip_single_edge_newline(self.buf[:idx])
                self.buf = self.buf[idx + len(PARAM_CLOSE) :]
                try:
                    coerced = _coerce_arg(raw_val, self.cur_param["schema"])
                    val_json = json.dumps(coerced, ensure_ascii=False, allow_nan=False)
                except (ValueError, ProtocolError):
                    self._abort_tool_stream()
                    break
                sep = ", " if self.cur_call["param_count"] > 0 else ""
                frag = sep + json.dumps(self.cur_param["key"], ensure_ascii=False) + ": " + val_json
                self.cur_call["param_count"] += 1
                out.append(
                    (
                        "tool_calls",
                        [dict(index=self.cur_call["index"], function=dict(arguments=frag))],
                    )
                )
                self.cur_param = None
                self.mode = "tool_body"
                continue

            elif self.mode == "tool_after_fn":
                self.buf = self.buf.lstrip()
                if not self.buf:
                    break
                if self.buf.startswith(TOOL_CLOSE):
                    self.buf = self.buf[len(TOOL_CLOSE) :]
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
                self.buf = self.buf[idx + len(TOOL_CLOSE) :]
                if TOOL_OPEN in body:
                    self._abort_tool_stream()
                    break
                call_idx = len(self.streamed_tool_calls)
                try:
                    parsed_call = _parse_json_call(body.strip(), self.schemas, call_idx)
                except (ValueError, ProtocolError):
                    self._abort_tool_stream()
                    break
                call_id = f"{self.call_id_prefix}{call_idx}"
                parsed_call["id"] = call_id
                self.streamed_tool_calls.append(
                    dict(
                        index=call_idx,
                        id=call_id,
                        name=parsed_call["function"]["name"],
                        closed=True,
                        failed=False,
                    )
                )
                out.append(("tool_calls", [dict(parsed_call, index=call_idx)]))
                self.mode = "content"
                continue
        return out

    def already_reasoning(self):
        return "".join(self.emitted_reasoning)

    def already_content(self):
        return "".join(self.emitted_content)


# ---- Security policy, image loading & LFVF0001 vision encoding ----

def is_loopback_host(host):
    if not isinstance(host, str):
        return False
    norm = host.strip().lower()
    if norm.startswith("[") and norm.endswith("]"):
        norm = norm[1:-1]
    return norm in ("127.0.0.1", "::1", "localhost")


def resolve_api_key(host, cli_key=None, env=None):
    source = os.environ if env is None else env
    raw = cli_key if cli_key is not None else source.get("NANOATTENTION_API_KEY", "")
    key = raw.strip() if isinstance(raw, str) else ""
    if is_loopback_host(host):
        return key if key else None
    if not key or key == "local":
        raise ValueError(
            "non-loopback bind requires NANOATTENTION_API_KEY (or --api-key) "
            "to be set to a non-empty value != 'local'"
        )
    return key


def _file_uri_to_path(uri):
    if not uri.startswith("file://"):
        raise AdapterError("expected lowercase file:// URI")
    if "?" in uri or "#" in uri:
        raise AdapterError("file:// URI must not contain query or fragment")
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        raise AdapterError("expected lowercase file:// URI")
    if parsed.netloc not in ("", "localhost"):
        raise AdapterError("remote file:// host is not supported")
    if parsed.query or parsed.fragment:
        raise AdapterError("file:// URI must not contain query or fragment")
    path = unquote(parsed.path)
    if not path.startswith("/"):
        raise AdapterError("file:// URI path must start with '/'")
    return path


def _decode_image_data_uri(trimmed, max_bytes=MAX_IMAGE_BYTES):
    comma = trimmed.find(",")
    if comma < 0:
        raise AdapterError("malformed image data URI")
    header = trimmed[5:comma]
    parts = [p.strip().lower() for p in header.split(";")]
    mime = parts[0] if parts else ""
    if mime not in _ALLOWED_IMAGE_MIMES:
        raise AdapterError("unsupported image data URI MIME type")
    if "base64" not in parts[1:]:
        raise AdapterError("image data URI must be base64-encoded")
    raw_b64 = trimmed[comma + 1 :]
    if not raw_b64.isascii():
        raise AdapterError("invalid base64 image payload")
    cleaned = raw_b64.translate(_ASCII_WS_TABLE)
    if not cleaned:
        raise AdapterError("invalid base64 image payload")
    max_b64_len = ((max_bytes + 2) // 3) * 4 + 4
    if len(cleaned) > max_b64_len:
        raise AdapterError("image payload exceeds size limit")
    try:
        data = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise AdapterError("invalid base64 image payload")
    if not data:
        raise AdapterError("image payload is empty")
    if len(data) > max_bytes:
        raise AdapterError("image payload exceeds size limit")
    return data, _MIME_TO_EXT.get(mime, ".img")


def _classify_image_url(url):
    if not isinstance(url, str):
        raise AdapterError("image url must be a string")
    trimmed = url.strip()
    if not trimmed:
        raise AdapterError("image url must be non-empty")
    if trimmed.startswith("data:"):
        return "data", trimmed
    if trimmed.startswith("http://") or trimmed.startswith("https://"):
        return "remote", trimmed
    if trimmed.startswith("file://"):
        _file_uri_to_path(trimmed)
        return "file", trimmed
    if "://" in trimmed or ":" in trimmed.split("/", 1)[0]:
        raise AdapterError("unsupported or non-lowercase image URL scheme")
    return "path", trimmed


def _check_image_policy(url, *, allow_local=False, allow_remote=False):
    kind, trimmed = _classify_image_url(url)
    if kind == "remote" and not allow_remote:
        raise AdapterError(
            "remote http(s) image URLs are disabled (pass --allow-remote-images)", 400
        )
    if kind in ("file", "path") and not allow_local:
        raise AdapterError(
            "local/file:// image inputs are disabled (pass --allow-local-images)", 400
        )
    return kind, trimmed


def _sniff_image_ext(data, fallback=".img"):
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return ".gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith(b"BM"):
        return ".bmp"
    return fallback


def _read_local_image_bytes(fs_path, max_bytes=MAX_IMAGE_BYTES):
    try:
        fh = open(fs_path, "rb")
    except OSError:
        raise AdapterError("image file is not accessible", 400)
    with fh:
        try:
            st = os.fstat(fh.fileno())
        except OSError:
            raise AdapterError("image file is not accessible", 400)
        if not stat.S_ISREG(st.st_mode):
            raise AdapterError("image path must be a regular file", 400)
        if st.st_size > max_bytes:
            raise AdapterError("image file exceeds size limit", 400)
        buf = bytearray()
        try:
            while True:
                chunk = fh.read(IMAGE_IO_CHUNK)
                if not chunk:
                    break
                if len(buf) + len(chunk) > max_bytes:
                    raise AdapterError("image file exceeds size limit", 400)
                buf.extend(chunk)
        except OSError:
            raise AdapterError("failed to read image file", 400)
    if not buf:
        raise AdapterError("image file is empty", 400)
    return bytes(buf)


class _SafeImageRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        scheme = urlparse(newurl).scheme.lower()
        if scheme not in ("http", "https"):
            raise AdapterError("remote image redirect to unsupported scheme", 400)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_remote_image_bytes(url, max_bytes=MAX_IMAGE_BYTES, timeout=30.0):
    req = UrlRequest(url, headers={"User-Agent": "nanoattention-lfm3-fire/1.0"})
    opener = build_opener(_SafeImageRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            if cl is not None:
                try:
                    if int(cl) > max_bytes:
                        raise AdapterError("remote image exceeds size limit", 400)
                except ValueError:
                    pass
            buf = bytearray()
            while True:
                chunk = resp.read(IMAGE_IO_CHUNK)
                if not chunk:
                    break
                if len(buf) + len(chunk) > max_bytes:
                    raise AdapterError("remote image exceeds size limit", 400)
                buf.extend(chunk)
    except AdapterError:
        raise
    except (URLError, OSError, ValueError):
        raise AdapterError("failed to fetch remote image", 400)
    if not buf:
        raise AdapterError("remote image is empty", 400)
    return bytes(buf)


def load_image_bytes(url, *, allow_local=False, allow_remote=False, max_bytes=MAX_IMAGE_BYTES):
    kind, trimmed = _check_image_policy(url, allow_local=allow_local, allow_remote=allow_remote)
    if kind == "data":
        return _decode_image_data_uri(trimmed, max_bytes=max_bytes)
    if kind == "remote":
        data = _fetch_remote_image_bytes(trimmed, max_bytes=max_bytes)
        return data, _sniff_image_ext(data)
    fs_path = _file_uri_to_path(trimmed) if kind == "file" else trimmed
    data = _read_local_image_bytes(fs_path, max_bytes=max_bytes)
    ext = Path(fs_path).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"):
        ext = _sniff_image_ext(data)
    return data, ext


def parse_lfvf_header(raw, expected_hidden=None):
    if len(raw) < 16 or raw[:8] != LFVF_MAGIC:
        raise AdapterError("invalid LFVF0001 vision feature header", 502)
    n_tok = struct.unpack("<I", raw[8:12])[0]
    hidden = struct.unpack("<I", raw[12:16])[0]
    if n_tok == 0 or hidden == 0:
        raise AdapterError("LFVF0001 header has zero nTok or hidden", 502)
    if expected_hidden is not None and hidden != expected_hidden:
        raise AdapterError("LFVF0001 hidden dimension mismatch", 502)
    expected_len = 16 + n_tok * hidden * 4
    if len(raw) != expected_len:
        raise AdapterError("LFVF0001 byte length mismatch", 502)
    return n_tok, hidden


def read_lfvf_file(path, expected_hidden=None):
    raw = Path(path).read_bytes()
    n_tok, hidden = parse_lfvf_header(raw, expected_hidden=expected_hidden)
    return n_tok, hidden, raw


def _is_safe_ascii_path(path):
    return bool(path) and all(32 <= ord(c) < 127 and c not in '"\\' for c in path)


def _unlink_quiet(path):
    if not path:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def expand_image_tokens(tokens, counts, token_id=DEFAULT_IMAGE_TOKEN_ID):
    placeholders = sum(1 for t in tokens if t == token_id)
    if placeholders != len(counts):
        raise AdapterError("image placeholder count does not match encoded images", 400)
    out = []
    idx = 0
    for t in tokens:
        if t == token_id:
            out.extend([token_id] * counts[idx])
            idx += 1
        else:
            out.append(t)
    return out


def encode_images_to_lfvf(
    image_urls,
    *,
    vision_bin,
    model_dir,
    shaders_dir,
    vision_lock,
    expected_hidden=None,
    allow_local=False,
    allow_remote=False,
    max_bytes=MAX_IMAGE_BYTES,
    timeout=DEFAULT_VISION_TIMEOUT,
):
    """Run `nano-lfm3-vision` for each image and return `(lfvf_path, token_counts)`."""
    if not image_urls:
        return None, []
    tmp_dir = tempfile.gettempdir()
    if not _is_safe_ascii_path(tmp_dir):
        raise AdapterError("temp directory path contains unsupported characters", 500)

    loaded = [
        load_image_bytes(
            url, allow_local=allow_local, allow_remote=allow_remote, max_bytes=max_bytes
        )
        for url in image_urls
    ]
    lfvf_paths = []
    counts = []
    combined_path = None
    hidden_dim = expected_hidden
    try:
        for data, ext in loaded:
            img_fd, img_path = tempfile.mkstemp(prefix="lfm3_img_", suffix=ext, dir=tmp_dir)
            out_fd, out_path = tempfile.mkstemp(prefix="lfm3_lfvf_", suffix=".lfvf", dir=tmp_dir)
            os.close(out_fd)
            lfvf_paths.append(out_path)
            try:
                with os.fdopen(img_fd, "wb") as fh:
                    fh.write(data)
                cmd = [
                    str(vision_bin),
                    "--model",
                    str(model_dir),
                    "--image",
                    img_path,
                    "--out",
                    out_path,
                    "--shaders",
                    str(shaders_dir),
                ]
                with vision_lock:
                    proc = subprocess.run(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=timeout,
                        check=False,
                    )
            except subprocess.TimeoutExpired:
                raise AdapterError("vision encoder timed out", 504)
            except OSError:
                raise AdapterError("failed to invoke vision encoder", 502)
            finally:
                _unlink_quiet(img_path)
            if proc.returncode != 0:
                detail = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
                tail = detail[-1] if detail else f"rc={proc.returncode}"
                print(
                    json.dumps(dict(event="vision_error", rc=proc.returncode, tail=tail)),
                    file=sys.stderr,
                    flush=True,
                )
                raise AdapterError("vision encoding failed", 502)
            n_tok, hid, _ = read_lfvf_file(out_path, expected_hidden=hidden_dim)
            hidden_dim = hid
            counts.append(n_tok)

        if len(lfvf_paths) == 1:
            final_path = lfvf_paths.pop()
            if not _is_safe_ascii_path(final_path):
                raise AdapterError("temp lfvf path contains unsupported characters", 500)
            return final_path, counts

        total_tok = sum(counts)
        c_fd, combined_path = tempfile.mkstemp(prefix="lfm3_lfvf_", suffix=".lfvf", dir=tmp_dir)
        with os.fdopen(c_fd, "wb") as out_fh:
            out_fh.write(struct.pack("<8sII", LFVF_MAGIC, total_tok, hidden_dim))
            for part_path in lfvf_paths:
                with open(part_path, "rb") as in_fh:
                    in_fh.seek(16)
                    while True:
                        chunk = in_fh.read(IMAGE_IO_CHUNK)
                        if not chunk:
                            break
                        out_fh.write(chunk)
        if not _is_safe_ascii_path(combined_path):
            raise AdapterError("temp lfvf path contains unsupported characters", 500)
        result_path = combined_path
        combined_path = None
        return result_path, counts
    finally:
        for p in lfvf_paths:
            _unlink_quiet(p)
        _unlink_quiet(combined_path)


# ---- Request normalization & validation ----

_EFFORT_TO_THINKING = {
    "none": False,
    "off": False,
    "disabled": False,
    "0": False,
    "minimal": True,
    "low": True,
    "medium": True,
    "high": True,
    "xhigh": True,
    "auto": True,
    "on": True,
    "enabled": True,
}


def _normalize_image_part(item):
    ptype = item.get("type")
    if ptype == "image_url":
        raw_spec = item.get("image_url")
        if isinstance(raw_spec, str):
            url, detail = raw_spec, "auto"
        elif isinstance(raw_spec, dict) and isinstance(raw_spec.get("url"), str):
            url = raw_spec["url"]
            detail = raw_spec.get("detail", "auto")
        else:
            raise AdapterError("image_url part requires a url string")
    elif ptype == "input_image":
        raw_spec = item.get("image_url")
        if isinstance(raw_spec, str):
            url = raw_spec
        elif isinstance(raw_spec, dict) and isinstance(raw_spec.get("url"), str):
            url = raw_spec["url"]
        elif isinstance(item.get("url"), str):
            url = item["url"]
        else:
            raise AdapterError("input_image part requires an image_url string")
        detail = item.get("detail", "auto")
    else:
        url = item.get("url") or item.get("image")
        if not isinstance(url, str):
            raise AdapterError("image part requires a url string")
        detail = item.get("detail", "auto")
    if detail not in ("auto", "low", "high"):
        raise AdapterError("image detail must be auto, low, or high")
    return dict(type="image_url", image_url=dict(url=url, detail=detail))


def _normalize_content(value, role):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise AdapterError("message content must be text or an array of content parts")
    parts = []
    has_non_text = False
    for item in value:
        if isinstance(item, str):
            parts.append(dict(type="text", text=item))
            continue
        if not isinstance(item, dict):
            raise AdapterError("invalid message content part")
        ptype = item.get("type")
        if ptype in ("text", "input_text"):
            text = item.get("text")
            if not isinstance(text, str):
                raise AdapterError("text content part requires a string text field")
            parts.append(dict(type="text", text=text))
        elif ptype in ("image_url", "input_image", "image"):
            if role not in ("user", "tool"):
                raise AdapterError("image content is only supported for user and tool messages")
            norm_part = _normalize_image_part(item)
            kind, trimmed_url = _classify_image_url(norm_part["image_url"]["url"])
            if kind == "data":
                _decode_image_data_uri(trimmed_url)
            norm_part["image_url"]["url"] = trimmed_url
            parts.append(norm_part)
            has_non_text = True
        else:
            raise AdapterError(f"unsupported message content part type: {ptype!r}")
    if not has_non_text:
        return "".join(p["text"] for p in parts)
    return parts


def normalize_lfm3_messages(messages):
    if not isinstance(messages, list) or not 0 < len(messages) <= MAX_MESSAGES:
        raise AdapterError("messages must be a nonempty bounded array")
    result = []
    for raw in messages:
        if not isinstance(raw, dict) or raw.get("role") not in (
            "system",
            "developer",
            "user",
            "assistant",
            "tool",
        ):
            raise AdapterError("unsupported message role")
        role = raw["role"]
        msg = dict(role=role, content=_normalize_content(raw.get("content"), role))
        for rkey in ("reasoning_content", "reasoning", "thinking"):
            if rkey in raw and raw[rkey] is not None:
                if not isinstance(raw[rkey], str):
                    raise AdapterError(f"{rkey} must be text")
                msg[rkey] = raw[rkey]
        if raw.get("tool_calls"):
            if role != "assistant" or not isinstance(raw["tool_calls"], list):
                raise AdapterError("tool_calls require an assistant message")
            calls = []
            for call in raw["tool_calls"]:
                if (
                    not isinstance(call, dict)
                    or call.get("type") != "function"
                    or not isinstance(call.get("function"), dict)
                ):
                    raise AdapterError("unsupported tool call")
                function = call["function"]
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    if arguments.strip() in ("", "null"):
                        arguments = {}
                    else:
                        try:
                            arguments = json.loads(arguments)
                        except (ValueError, TypeError):
                            raise AdapterError("tool arguments must be a JSON object")
                if (
                    not isinstance(arguments, dict)
                    or not isinstance(function.get("name"), str)
                    or not isinstance(call.get("id"), str)
                ):
                    raise AdapterError("invalid function call history")
                calls.append(
                    dict(
                        id=call["id"],
                        type="function",
                        function=dict(name=function["name"], arguments=arguments),
                    )
                )
            msg["tool_calls"] = calls
        if role == "tool":
            if not isinstance(raw.get("tool_call_id"), str):
                raise AdapterError("tool observations require tool_call_id")
            msg["tool_call_id"] = raw["tool_call_id"]
            if "additional_tools" in raw and raw["additional_tools"] is not None:
                msg["additional_tools"] = copy.deepcopy(raw["additional_tools"])
        result.append(msg)
    if result[-1]["role"] not in ("user", "tool"):
        raise AdapterError("last message must be a user message or tool observation")
    return result


def extract_image_urls(messages, *, allow_local=False, allow_remote=False):
    urls = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if _is_image_part(part):
                url = part["image_url"]["url"]
                _check_image_policy(url, allow_local=allow_local, allow_remote=allow_remote)
                urls.append(url)
    return urls


def extract_thinking_options(payload, default_enable_thinking=False):
    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}
    ctk = payload.get("chat_template_kwargs")
    if ctk is None:
        ctk = extra.get("chat_template_kwargs")
    if ctk is not None and not isinstance(ctk, dict):
        raise AdapterError("chat_template_kwargs must be an object")
    ctk = ctk or {}

    enable_thinking = None
    for src in (ctk, payload, extra):
        if "enable_thinking" in src and src["enable_thinking"] is not None:
            if type(src["enable_thinking"]) is not bool:
                raise AdapterError("enable_thinking must be a boolean")
            enable_thinking = src["enable_thinking"]
            break

    effort = payload.get("reasoning_effort", extra.get("reasoning_effort"))
    if effort is not None:
        if not isinstance(effort, str):
            raise AdapterError("reasoning_effort must be a string")
        key = effort.strip().lower()
        if key not in _EFFORT_TO_THINKING:
            raise AdapterError(f"unsupported reasoning_effort: {effort!r}")
        if enable_thinking is None:
            enable_thinking = _EFFORT_TO_THINKING[key]
    elif enable_thinking is None:
        enable_thinking = bool(default_enable_thinking)

    preserve_thinking = False
    for src in (ctk, payload, extra):
        if "preserve_thinking" in src and src["preserve_thinking"] is not None:
            if type(src["preserve_thinking"]) is not bool:
                raise AdapterError("preserve_thinking must be a boolean")
            preserve_thinking = src["preserve_thinking"]
            break
    return enable_thinking, preserve_thinking


def extract_stop_sequences(payload):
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
    if len(stops) > MAX_STOP_SEQUENCES:
        raise AdapterError(f"at most {MAX_STOP_SEQUENCES} stop sequences are supported")
    return tuple(stops)


def extract_sampling(payload):
    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}

    def get_opt(name):
        if name in payload and payload[name] is not None:
            return payload[name]
        if name in extra and extra[name] is not None:
            return extra[name]
        return None

    raw_temp = get_opt("temperature")
    if raw_temp is None:
        temperature = 0.0
    else:
        if type(raw_temp) not in (int, float) or not math.isfinite(raw_temp) or raw_temp < 0:
            raise AdapterError("temperature must be a finite number >= 0")
        temperature = float(raw_temp)
        if 0.0 < temperature < 1e-6:
            temperature = 0.0

    raw_top_p = get_opt("top_p")
    if raw_top_p is None:
        top_p = 1.0
    else:
        if type(raw_top_p) not in (int, float) or not math.isfinite(raw_top_p) or not (0.0 < raw_top_p <= 1.0):
            raise AdapterError("top_p must be a finite number in (0, 1]")
        top_p = float(raw_top_p)

    raw_seed = get_opt("seed")
    if raw_seed is None:
        seed = None
    else:
        if type(raw_seed) is not int or raw_seed < 0:
            raise AdapterError("seed must be a non-negative integer")
        seed = raw_seed % U64_MAX_SENTINEL

    return dict(temperature=temperature, top_p=top_p, seed=seed)


def validate_chat_request(payload, accepted_models, default_enable_thinking=False):
    if not isinstance(payload, dict):
        raise AdapterError("request payload must be a JSON object")
    accepted_lower = {m.lower() for m in accepted_models}
    default_model = accepted_models[0]
    model = payload.get("model", default_model)
    if not isinstance(model, str) or model.strip().lower() not in accepted_lower:
        raise AdapterError(f"unknown model; use one of: {', '.join(accepted_models)}")
    model = model.strip()

    stream = payload.get("stream", False)
    if type(stream) is not bool:
        raise AdapterError("stream must be a boolean")

    stream_opts = payload.get("stream_options")
    include_usage = False
    if stream_opts is not None:
        if not isinstance(stream_opts, dict):
            raise AdapterError("stream_options must be an object")
        iu = stream_opts.get("include_usage", False)
        if type(iu) is not bool:
            raise AdapterError("stream_options.include_usage must be a boolean")
        include_usage = iu

    n = payload.get("n")
    if n is not None and (type(n) is not int or n != 1):
        raise AdapterError("only n=1 is supported")

    raw_max = payload.get("max_completion_tokens")
    if raw_max is None:
        raw_max = payload.get("max_tokens")
    if raw_max is not None:
        if type(raw_max) is not int or raw_max <= 0:
            raise AdapterError("max_tokens must be a positive integer")

    parallel_tool_calls = payload.get("parallel_tool_calls")
    if parallel_tool_calls is not None and type(parallel_tool_calls) is not bool:
        raise AdapterError("parallel_tool_calls must be a boolean")

    raw_tools = payload.get("tools")
    tools = None
    if raw_tools is not None:
        if not isinstance(raw_tools, list):
            raise AdapterError("tools must be an array")
        if raw_tools:
            try:
                _tool_schemas(raw_tools)
            except ProtocolError as exc:
                raise AdapterError(str(exc))
            tools = raw_tools

    tool_choice = payload.get("tool_choice")
    required_tool_name = None
    if tool_choice is not None:
        if isinstance(tool_choice, str):
            if tool_choice not in ("auto", "none", "required"):
                raise AdapterError("unsupported tool_choice value")
            if tool_choice == "none":
                tools = None
            elif tool_choice == "required" and not tools:
                raise AdapterError("tool_choice='required' requires tools")
        elif isinstance(tool_choice, dict):
            fn = tool_choice.get("function")
            if tool_choice.get("type") != "function" or not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                raise AdapterError("invalid tool_choice object")
            required_tool_name = fn["name"]
            if not tools or required_tool_name not in _tool_schemas(tools):
                raise AdapterError("tool_choice function is not in tools")
        else:
            raise AdapterError("invalid tool_choice")

    enable_thinking, preserve_thinking = extract_thinking_options(
        payload, default_enable_thinking=default_enable_thinking
    )
    sampling = extract_sampling(payload)
    stop_seqs = extract_stop_sequences(payload)
    messages = normalize_lfm3_messages(payload.get("messages"))
    return dict(
        model=model,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        required_tool_name=required_tool_name,
        parallel_tool_calls=(parallel_tool_calls is not False),
        max_tokens=raw_max,
        stream=stream,
        include_usage=include_usage,
        enable_thinking=enable_thinking,
        preserve_thinking=preserve_thinking,
        sampling=sampling,
        stop=stop_seqs,
    )


def derive_model_aliases(checkpoint, model_id=None, has_vision=False):
    ckpt_name = Path(checkpoint).name or ("LFM3-VL-2B" if has_vision else "LFM3-1.7B")
    family = VISION_MODEL_ALIASES if has_vision else TEXT_MODEL_ALIASES
    candidates = ((model_id.strip(),) if model_id else ()) + family + (ckpt_name,)
    out = []
    seen = set()
    for name in candidates:
        low = name.lower()
        if name and low not in seen:
            seen.add(low)
            out.append(name)
    return tuple(out)


def checkpoint_meta(checkpoint):
    cfg = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    txt = cfg.get("text_config", cfg)
    max_ctx = txt.get("max_position_embeddings", 128000)
    vocab_size = txt.get("vocab_size", cfg.get("vocab_size", 128000))
    hidden_size = txt.get("hidden_size", cfg.get("hidden_size"))
    raw_eos = cfg.get("eos_token_id", txt.get("eos_token_id", DEFAULT_EOS_TOKEN_ID))
    eos = raw_eos if isinstance(raw_eos, list) else [raw_eos]
    eos = [x for x in eos if type(x) is int and 0 <= x < vocab_size]
    if not eos:
        eos = [DEFAULT_EOS_TOKEN_ID]
    vc = cfg.get("vision_config")
    has_vision = isinstance(vc, dict) and vc.get("model_type") == "lfm3_vl_vision"
    image_token_id = cfg.get("image_token_id", DEFAULT_IMAGE_TOKEN_ID)
    return dict(
        max_ctx=int(max_ctx),
        vocab_size=int(vocab_size),
        hidden_size=int(hidden_size) if type(hidden_size) is int else None,
        eos=eos,
        has_vision=has_vision,
        image_token_id=int(image_token_id),
    )


def format_sse_event(obj):
    return ("data: " + json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n\n").encode("utf-8")


def format_sse_done():
    return b"data: [DONE]\n\n"


# ---- NDJSON batch worker & continuous-batching scheduler ----

class SubprocessBatchWorker:
    """Persistent `nano-lfm3 --serve-batch` subprocess speaking NDJSON over pipes."""

    def __init__(self, command, ready_timeout=300.0):
        self.command = list(command)
        self.stderr_tail = deque(maxlen=32)
        self._stdout_buf = bytearray()
        self.proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
            bufsize=0,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        try:
            ready = self.recv_event(timeout=ready_timeout)
        except TimeoutError as exc:
            tail = " | ".join(self.stderr_tail)
            self.close(graceful=False, force_kill=True)
            raise RuntimeError(
                f"batch worker ready handshake timed out after {ready_timeout}s ({tail})"
            ) from exc
        except Exception as exc:
            tail = " | ".join(self.stderr_tail)
            self.close(graceful=False)
            raise AdapterError(f"batch worker failed to start: {exc} ({tail})", 502) from exc
        if not isinstance(ready, dict) or ready.get("type") != "ready":
            tail = " | ".join(self.stderr_tail)
            self.close(graceful=False)
            raise AdapterError(f"unexpected batch worker handshake: {ready!r} ({tail})", 502)
        self.ready_info = ready

    def _drain_stderr(self):
        stream = self.proc.stderr
        if stream is None:
            return
        buf = bytearray()
        try:
            fd = stream.fileno()
            while True:
                try:
                    chunk = os.read(fd, 4096)
                except InterruptedError:
                    continue
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    text = buf[:nl].decode("utf-8", errors="replace").rstrip("\r")
                    del buf[: nl + 1]
                    if text:
                        self.stderr_tail.append(text)
            if buf:
                text = buf.decode("utf-8", errors="replace").rstrip("\r")
                if text:
                    self.stderr_tail.append(text)
        except (OSError, ValueError):
            pass

    def send_cmd(self, obj):
        raw = (json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        if len(raw) > MAX_WORKER_LINE_BYTES:
            raise AdapterError("worker command line exceeds 1 MiB limit", 400)
        stdin = self.proc.stdin
        if stdin is None or stdin.closed:
            raise BrokenPipeError("worker stdin closed")
        view = memoryview(raw)
        written = 0
        while written < len(raw):
            n = stdin.write(view[written:])
            if n is None or n <= 0:
                raise BrokenPipeError("worker stdin short write")
            written += n

    def _readline(self, timeout=None):
        stdout = self.proc.stdout
        if stdout is None or stdout.closed:
            raise EOFError("worker stdout closed")
        try:
            fd = stdout.fileno()
        except (OSError, ValueError) as exc:
            raise EOFError("worker stdout closed") from exc
        deadline = None if timeout is None else (time.monotonic() + float(timeout))
        while True:
            nl = self._stdout_buf.find(b"\n")
            if nl >= 0:
                raw_line = bytes(self._stdout_buf[: nl + 1])
                del self._stdout_buf[: nl + 1]
                return raw_line
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"timed out waiting for batch worker after {timeout}s")
                readable, _, _ = select.select([fd], [], [], remaining)
                if not readable:
                    raise TimeoutError(f"timed out waiting for batch worker after {timeout}s")
            try:
                chunk = os.read(fd, 65536)
            except InterruptedError:
                continue
            except (OSError, ValueError) as exc:
                tail = " | ".join(self.stderr_tail)
                raise EOFError(f"batch worker stdout read error: {exc} ({tail})") from exc
            if not chunk:
                tail = " | ".join(self.stderr_tail)
                raise EOFError(f"batch worker exited unexpectedly ({tail})")
            self._stdout_buf.extend(chunk)

    def recv_event(self, timeout=None):
        raw_line = self._readline(timeout=timeout)
        obj = json.loads(raw_line.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ProtocolError(f"expected JSON object from worker, got {type(obj).__name__}")
        return obj

    def close(self, graceful=True, force_kill=False):
        if self.proc.poll() is None:
            if force_kill:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
                except Exception:
                    pass
            else:
                if graceful:
                    try:
                        self.send_cmd({"cmd": "quit"})
                        self.proc.wait(timeout=3.0)
                    except Exception:
                        pass
                if self.proc.poll() is None:
                    try:
                        self.proc.terminate()
                        self.proc.wait(timeout=3.0)
                    except Exception:
                        try:
                            self.proc.kill()
                            self.proc.wait(timeout=2.0)
                        except Exception:
                            pass
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        self._stderr_thread.join(timeout=1.0)


class BatchRequest:
    """Per-request state shared between HTTP handler thread and scheduler thread."""

    def __init__(
        self,
        req_id,
        tokens,
        max_tokens,
        temperature,
        top_p,
        seed,
        stop_ids,
        image_feats=None,
        cleanup_paths=(),
    ):
        self.id = int(req_id)
        self.tokens = list(tokens)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.seed = seed
        self.stop_ids = list(stop_ids)
        self.image_feats = image_feats
        self.cleanup_paths = list(cleanup_paths)
        self.events = queue.Queue()
        self.state = "queued"  # queued | admitting | active | done | failed | cancelled
        self.cancelled = False
        self._cleaned = False

    def to_add_cmd(self):
        cmd = dict(
            cmd="add",
            id=self.id,
            tokens=self.tokens,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            stop_ids=self.stop_ids,
        )
        if self.seed is not None:
            cmd["seed"] = int(self.seed)
        if self.image_feats is not None:
            cmd["image_feats"] = self.image_feats
        return cmd

    def cleanup(self):
        if self._cleaned:
            return
        self._cleaned = True
        for path in self.cleanup_paths:
            _unlink_quiet(path)


class FireBatchScheduler:
    """Continuous-batching scheduler owning one persistent `nano-lfm3 --serve-batch` worker.

    Between every GPU `step`:
      1. Drain pending cancellations (`cmd: cancel` for active slots).
      2. Admit queued FIFO requests up to `max_batch` (`cmd: add`).
      3. If `active > 0`, execute one `step` and push each `tok` immediately to its queue.
      4. If `active == 0` and queue empty, block on `Condition` (0% idle CPU).
    """

    def __init__(self, worker_factory, max_batch=DEFAULT_MAX_BATCH, max_queue=None):
        self.worker_factory = worker_factory
        self.configured_max_batch = max(1, int(max_batch))
        self.max_batch = self.configured_max_batch
        self.max_queue = int(max_queue) if max_queue is not None else max(64, self.configured_max_batch * 4)
        self.m4 = 0
        self.vocab = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending = deque()
        self._admitting = None
        self._active = {}  # req_id -> BatchRequest
        self._cancel_ids = deque()
        self._cancel_set = set()
        self._next_id = 1
        self._worker = None
        self._stopping = False
        self._worker_restarts = 0
        self._thread = None

    def _install_worker_locked(self, worker):
        info = getattr(worker, "ready_info", None) or {}
        if type(info.get("max_batch")) is int and info["max_batch"] > 0:
            self.max_batch = min(self.configured_max_batch, info["max_batch"])
        else:
            self.max_batch = self.configured_max_batch
        self.m4 = int(info.get("m4", 0))
        self.vocab = int(info.get("vocab", 0))
        self._worker = worker

    def start(self):
        with self._lock:
            if self._thread is not None or self._stopping:
                return
            need_spawn = self._worker is None
        if need_spawn:
            worker = self.worker_factory()
            discard = False
            with self._lock:
                if self._stopping or self._worker is not None:
                    discard = True
                else:
                    self._install_worker_locked(worker)
            if discard:
                worker.close(graceful=False)
        with self._lock:
            if self._thread is not None or self._stopping:
                return
            self._thread = threading.Thread(
                target=self._run_loop, name="lfm3-fire-scheduler", daemon=True
            )
            self._thread.start()

    def status(self):
        with self._lock:
            return dict(
                max_batch=self.max_batch,
                active=len(self._active),
                queued=len(self._pending),
                m4=self.m4,
                worker_ready=self._worker is not None,
                worker_restarts=self._worker_restarts,
            )

    def submit(
        self,
        tokens,
        max_tokens,
        temperature=0.0,
        top_p=1.0,
        seed=None,
        stop_ids=(),
        image_feats=None,
        cleanup_paths=(),
    ):
        with self._lock:
            if self._stopping:
                for p in cleanup_paths:
                    _unlink_quiet(p)
                raise AdapterError("scheduler is shutting down", 503)
            if len(self._pending) >= self.max_queue:
                for p in cleanup_paths:
                    _unlink_quiet(p)
                raise AdapterError("request queue is full", 503)
            req_id = self._next_id
            self._next_id += 1
            if self._next_id >= U64_MAX_SENTINEL:
                self._next_id = 1
            req = BatchRequest(
                req_id=req_id,
                tokens=tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                stop_ids=stop_ids,
                image_feats=image_feats,
                cleanup_paths=cleanup_paths,
            )
            add_bytes = len((json.dumps(req.to_add_cmd(), separators=(",", ":")) + "\n").encode("utf-8"))
            if add_bytes > MAX_WORKER_LINE_BYTES:
                req.cleanup()
                raise AdapterError("encoded prompt exceeds worker 1 MiB command limit", 400)
            self._pending.append(req)
            self._cond.notify()
            return req

    def cancel(self, req):
        if req is None:
            return
        notify = False
        cleanup_now = False
        with self._lock:
            if req.state in ("done", "failed", "cancelled"):
                return
            req.cancelled = True
            if req.state == "queued":
                try:
                    self._pending.remove(req)
                except ValueError:
                    pass
                req.state = "cancelled"
                cleanup_now = True
            elif req.state in ("admitting", "active"):
                if req.id not in self._cancel_set:
                    self._cancel_set.add(req.id)
                    self._cancel_ids.append(req.id)
                    notify = True
            if notify:
                self._cond.notify()
        if cleanup_now:
            req.cleanup()
            req.events.put(("cancelled", None))

    def stop(self, timeout=5.0):
        with self._lock:
            self._stopping = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        with self._lock:
            worker = self._worker
            self._worker = None
            admitting_req = self._admitting
            self._admitting = None
            in_flight = (
                list(self._active.values())
                + ([admitting_req] if admitting_req is not None else [])
                + list(self._pending)
            )
            self._active.clear()
            self._pending.clear()
            self._cancel_ids.clear()
            self._cancel_set.clear()
        if worker is not None:
            worker.close(graceful=True)
        for req in in_flight:
            emit_err = False
            with self._lock:
                if req.state not in ("done", "failed", "cancelled"):
                    req.state = "failed"
                    emit_err = True
            req.cleanup()
            if emit_err:
                req.events.put(("error", AdapterError("server shutting down", 503)))

    def _fail_worker(self, err, fail_pending=False):
        with self._lock:
            worker = self._worker
            self._worker = None
            active_reqs = list(self._active.values())
            self._active.clear()
            admitting_req = self._admitting
            self._admitting = None
            self._cancel_ids.clear()
            self._cancel_set.clear()
            pending_reqs = list(self._pending) if fail_pending else []
            if fail_pending:
                self._pending.clear()
            self._worker_restarts += 1
        if worker is not None:
            worker.close(graceful=False)
        msg = err if isinstance(err, AdapterError) else AdapterError("native batch worker crashed", 502)
        in_flight = (
            active_reqs
            + ([admitting_req] if admitting_req is not None else [])
            + pending_reqs
        )
        for req in in_flight:
            emit_err = False
            with self._lock:
                if req.state not in ("done", "failed", "cancelled"):
                    req.state = "failed"
                    emit_err = True
            req.cleanup()
            if emit_err:
                req.events.put(("error", msg))

    def _drain_cancels(self, worker):
        while True:
            with self._lock:
                if not self._cancel_ids:
                    return
                rid = self._cancel_ids.popleft()
                self._cancel_set.discard(rid)
                req = self._active.get(rid)
                if req is None:
                    continue
            worker.send_cmd({"cmd": "cancel", "id": rid})
            reply = worker.recv_event()
            emit_cancelled = False
            with self._lock:
                self._active.pop(rid, None)
                if req.state not in ("done", "failed", "cancelled"):
                    req.state = "cancelled"
                    emit_cancelled = True
            req.cleanup()
            if emit_cancelled:
                req.events.put(("cancelled", None))
            if reply.get("type") not in ("cancelled", "error"):
                raise ProtocolError(f"unexpected cancel reply: {reply!r}")

    def _admit_pending(self, worker):
        while True:
            cancelled_now = False
            with self._lock:
                if self._stopping or len(self._active) >= self.max_batch or not self._pending:
                    return
                req = self._pending.popleft()
                if req.cancelled or req.state == "cancelled":
                    req.state = "cancelled"
                    self._admitting = None
                    cancelled_now = True
                else:
                    req.state = "admitting"
                    self._admitting = req
            if cancelled_now:
                req.cleanup()
                continue
            try:
                worker.send_cmd(req.to_add_cmd())
                reply = worker.recv_event()
            except AdapterError as exc:
                emit_err = False
                with self._lock:
                    if self._admitting is req:
                        self._admitting = None
                    if req.state not in ("done", "failed", "cancelled"):
                        req.state = "failed"
                        emit_err = True
                req.cleanup()
                if emit_err:
                    req.events.put(("error", exc))
                continue
            except Exception:
                err = AdapterError("native batch worker crashed", 502)
                emit_err = False
                with self._lock:
                    if self._admitting is req:
                        self._admitting = None
                    if req.state not in ("done", "failed", "cancelled"):
                        req.state = "failed"
                        emit_err = True
                req.cleanup()
                if emit_err:
                    req.events.put(("error", err))
                raise
            rtype = reply.get("type")
            if rtype == "added":
                cancel_now = False
                with self._lock:
                    if self._admitting is req:
                        self._admitting = None
                    req.state = "active"
                    self._active[req.id] = req
                    if req.cancelled:
                        cancel_now = True
                        if req.id in self._cancel_set:
                            self._cancel_set.discard(req.id)
                            try:
                                self._cancel_ids.remove(req.id)
                            except ValueError:
                                pass
                if cancel_now:
                    try:
                        worker.send_cmd({"cmd": "cancel", "id": req.id})
                        _ = worker.recv_event()
                    except Exception:
                        err = AdapterError("native batch worker crashed", 502)
                        emit_err = False
                        with self._lock:
                            self._active.pop(req.id, None)
                            if req.state not in ("done", "failed", "cancelled"):
                                req.state = "failed"
                                emit_err = True
                        req.cleanup()
                        if emit_err:
                            req.events.put(("error", err))
                        raise
                    emit_cancel = False
                    with self._lock:
                        self._active.pop(req.id, None)
                        if req.state not in ("done", "failed", "cancelled"):
                            req.state = "cancelled"
                            emit_cancel = True
                    req.cleanup()
                    if emit_cancel:
                        req.events.put(("cancelled", None))
            elif rtype == "error":
                msg = str(reply.get("msg") or "worker rejected request")
                status = 400 if ("max_tokens" in msg or "context" in msg or "empty" in msg) else 502
                emit_err = False
                with self._lock:
                    if self._admitting is req:
                        self._admitting = None
                    if req.state not in ("done", "failed", "cancelled"):
                        req.state = "failed"
                        emit_err = True
                req.cleanup()
                if emit_err:
                    req.events.put(("error", AdapterError(msg, status)))
            else:
                emit_err = False
                with self._lock:
                    if self._admitting is req:
                        self._admitting = None
                    if req.state not in ("done", "failed", "cancelled"):
                        req.state = "failed"
                        emit_err = True
                req.cleanup()
                if emit_err:
                    req.events.put(("error", AdapterError("native batch worker crashed", 502)))
                raise ProtocolError(f"unexpected add reply: {reply!r}")

    def _run_step(self, worker):
        with self._lock:
            expected = len(self._active)
        if expected == 0:
            return
        worker.send_cmd({"cmd": "step"})
        received = 0
        while received < expected:
            ev = worker.recv_event()
            etype = ev.get("type")
            if etype == "idle":
                break
            if etype == "tok":
                received += 1
                rid = ev.get("id")
                tok = int(ev.get("token", 0))
                done = int(ev.get("done", 0))
                reason = str(ev.get("reason") or "")
                finished_req = None
                finished_cancelled = False
                with self._lock:
                    req = self._active.get(rid)
                    if req is not None:
                        if done != 0:
                            self._active.pop(rid, None)
                            req.state = "done"
                            finished_req = req
                            finished_cancelled = req.cancelled
                        elif not req.cancelled:
                            req.events.put(("tok", tok, done, reason))
                if finished_req is not None:
                    finished_req.cleanup()
                    if not finished_cancelled:
                        finished_req.events.put(("tok", tok, done, reason))
            elif etype == "error":
                raise ProtocolError(f"worker step error: {ev.get('msg')}")
            else:
                raise ProtocolError(f"unexpected step event: {ev!r}")

    def _run_loop(self):
        while True:
            with self._lock:
                while (
                    not self._stopping
                    and not self._active
                    and not self._pending
                    and not self._cancel_ids
                ):
                    self._cond.wait()
                if self._stopping:
                    return
                need_start = self._worker is None

            if need_start:
                try:
                    spawned = self.worker_factory()
                except Exception as exc:
                    print(
                        json.dumps(dict(event="worker_restart_failed", error=str(exc))),
                        file=sys.stderr,
                        flush=True,
                    )
                    self._fail_worker(
                        AdapterError("native batch worker unavailable", 502),
                        fail_pending=True,
                    )
                    time.sleep(0.1)
                    continue
                discard = False
                with self._lock:
                    if self._stopping or self._worker is not None:
                        discard = True
                    else:
                        self._install_worker_locked(spawned)
                        worker = spawned
                if discard:
                    spawned.close(graceful=False)
                    with self._lock:
                        if self._stopping:
                            return
                    continue
            else:
                with self._lock:
                    worker = self._worker
                if worker is None:
                    continue

            try:
                self._drain_cancels(worker)
                self._admit_pending(worker)
                self._drain_cancels(worker)
                self._run_step(worker)
            except Exception as exc:
                print(
                    json.dumps(dict(event="worker_crash", error=str(exc))),
                    file=sys.stderr,
                    flush=True,
                )
                self._fail_worker(exc, fail_pending=False)
                time.sleep(0.05)


# ---- OpenAI HTTP / SSE Server ----

def _trim_stop_sequences(text, stop_seqs):
    if not stop_seqs or not text:
        return text, False
    earliest = -1
    for seq in stop_seqs:
        pos = text.find(seq)
        if pos >= 0 and (earliest < 0 or pos < earliest):
            earliest = pos
    if earliest >= 0:
        return text[:earliest], True
    return text, False


def _truncate_at_content_stop(text, stop_seqs, thinking_prefilled):
    """Truncate `text` at the earliest stop sequence in content outside `<think>` and `<tool_call>`."""
    if not stop_seqs or not text:
        return text, False
    pos = 0
    if thinking_prefilled:
        close_idx = text.find(THINK_CLOSE)
        if close_idx < 0:
            return text, False
        pos = close_idx + len(THINK_CLOSE)
    n = len(text)
    while pos < n:
        candidates = []
        for tag in (TOOL_OPEN, THINK_OPEN):
            idx = text.find(tag, pos)
            if idx >= 0:
                candidates.append((idx, tag))
        next_tag_idx, next_tag = min(candidates) if candidates else (n, None)
        seg = text[pos:next_tag_idx]
        hit_pos = -1
        for seq in stop_seqs:
            sp = seg.find(seq)
            if sp >= 0 and (hit_pos < 0 or sp < hit_pos):
                hit_pos = sp
        if hit_pos >= 0:
            return text[: pos + hit_pos], True
        if next_tag is None:
            break
        if next_tag == THINK_OPEN:
            end_idx = text.find(THINK_CLOSE, next_tag_idx + len(THINK_OPEN))
            if end_idx < 0:
                break
            pos = end_idx + len(THINK_CLOSE)
        else:
            end_idx = text.find(TOOL_CLOSE, next_tag_idx + len(TOOL_OPEN))
            if end_idx < 0:
                break
            pos = end_idx + len(TOOL_CLOSE)
    return text, False


class LFM3FireHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def setup(self):
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def _authenticated(self):
        expected = self.server.api_key
        if not expected:
            return True
        headers = self.headers.get_all("Authorization", [])
        if len(headers) != 1:
            return False
        parts = headers[0].split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        try:
            return hmac.compare_digest(
                parts[1].encode("utf-8"), expected.encode("utf-8")
            )
        except UnicodeError:
            return False

    def _json_response(self, status, body):
        raw = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()
        self.close_connection = True

    def _client_disconnected(self):
        try:
            readable, _, errored = select.select([self.connection], [], [self.connection], 0)
            if errored:
                return True
            if readable:
                return self.connection.recv(1, socket.MSG_PEEK) == b""
            return False
        except OSError:
            return True

    def _read_json_body(self):
        if self.headers.get("Transfer-Encoding"):
            raise AdapterError("Transfer-Encoding is not supported", 400)
        cl_headers = self.headers.get_all("Content-Length", [])
        if len(cl_headers) != 1:
            raise AdapterError("one Content-Length header is required", 400)
        try:
            length = int(cl_headers[0])
        except ValueError:
            raise AdapterError("invalid Content-Length", 400)
        if length <= 0:
            raise AdapterError("request body must be non-empty", 400)
        if length > self.server.max_body:
            raise AdapterError("request body exceeds limit", 413)
        data = self.rfile.read(length)
        if len(data) != length:
            raise AdapterError("incomplete request body", 400)
        try:
            def bad_const(unused):
                raise ValueError("invalid JSON constant")
            return json.loads(data, parse_constant=bad_const)
        except (ValueError, UnicodeError):
            raise AdapterError("invalid JSON request", 400)

    def do_GET(self):
        path = urlparse(self.path).path
        srv = self.server
        if path == "/health":
            st = srv.scheduler.status()
            self._json_response(
                200,
                dict(
                    status="ok",
                    backend="firelang-batch",
                    max_batch=st["max_batch"],
                    active=st["active"],
                    m4=st["m4"],
                    queued=st["queued"],
                    model=srv.model_aliases[0],
                    context_length=srv.max_ctx,
                    vision=srv.has_vision,
                    worker_ready=st["worker_ready"],
                ),
            )
            return
        if path == "/v1/models":
            if not self._authenticated():
                self._json_response(401, dict(error=dict(message="unauthorized")))
                return
            self._json_response(
                200,
                dict(
                    object="list",
                    data=[
                        dict(
                            id=alias,
                            object="model",
                            owned_by="nanoattention",
                            context_length=srv.max_ctx,
                        )
                        for alias in srv.model_aliases
                    ],
                ),
            )
            return
        self._json_response(404, dict(error=dict(message="unknown endpoint")))

    def _prepare_request(self, payload):
        srv = self.server
        req = validate_chat_request(
            payload,
            srv.model_aliases,
            default_enable_thinking=srv.default_enable_thinking,
        )
        reordered = reorder_tool_messages(req["messages"])
        image_urls = extract_image_urls(
            reordered,
            allow_local=srv.allow_local_images,
            allow_remote=srv.allow_remote_images,
        )
        if image_urls and not srv.has_vision:
            raise AdapterError("loaded checkpoint does not support vision inputs", 400)

        prompt_text = render_lfm3_prompt(
            reordered,
            tools=req["tools"],
            add_generation_prompt=True,
            enable_thinking=req["enable_thinking"],
            preserve_thinking=req["preserve_thinking"],
        )
        raw_ids = srv.tokenizer.encode(prompt_text, add_special_tokens=False)
        if not raw_ids or any(type(t) is not int or not 0 <= t < srv.vocab_size for t in raw_ids):
            raise AdapterError("invalid encoded prompt token IDs", 500)

        if len(raw_ids) >= srv.max_ctx:
            raise AdapterError(
                f"This model's maximum context length is {srv.max_ctx} tokens. "
                f"However, your messages resulted in {len(raw_ids)} tokens (context_length_exceeded).",
                400,
            )

        lfvf_path = None
        cleanup_paths = []
        if srv.has_vision:
            placeholder_count = sum(1 for t in raw_ids if t == srv.image_token_id)
            if placeholder_count != len(image_urls):
                raise AdapterError("image placeholder count does not match image inputs", 400)
            if image_urls:
                lfvf_path, counts = srv.encode_images_fn(image_urls)
                cleanup_paths.append(lfvf_path)
                try:
                    raw_ids = expand_image_tokens(raw_ids, counts, token_id=srv.image_token_id)
                except Exception:
                    for p in cleanup_paths:
                        _unlink_quiet(p)
                    raise

        remaining = srv.max_ctx - len(raw_ids)
        if remaining <= 0:
            for p in cleanup_paths:
                _unlink_quiet(p)
            raise AdapterError(
                f"This model's maximum context length is {srv.max_ctx} tokens. "
                f"However, your messages resulted in {len(raw_ids)} tokens (context_length_exceeded).",
                400,
            )
        max_new = (
            min(req["max_tokens"], remaining)
            if req["max_tokens"] is not None
            else min(DEFAULT_MAX_COMPLETION, remaining)
        )
        req["prompt_ids"] = raw_ids
        req["max_new_tokens"] = max_new
        req["lfvf_path"] = lfvf_path
        req["cleanup_paths"] = cleanup_paths
        return req

    def _finalize(self, req, generated_ids, stop_reason, request_id, stopped_by_seq=False):
        srv = self.server
        eos_set = srv.eos_set
        visible_ids = (
            generated_ids[:-1]
            if generated_ids and generated_ids[-1] in eos_set
            else generated_ids
        )
        text = srv.tokenizer.decode(
            visible_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        is_stopped = (stop_reason == "stop") or stopped_by_seq
        trunc_text, trunc_hit = _truncate_at_content_stop(
            text, req["stop"], req["enable_thinking"]
        )
        if trunc_hit:
            stopped_by_seq = True
            is_stopped = True
            text = trunc_text
        parsed = parse_completion(
            text,
            req["tools"],
            stopped=is_stopped,
            thinking_prefilled=req["enable_thinking"],
        )
        trimmed_content, did_trim = _trim_stop_sequences(parsed["content"], req["stop"])
        if did_trim or stopped_by_seq:
            parsed["content"] = trimmed_content
            if parsed["tool_calls"]:
                parsed["finish_reason"] = "tool_calls"
            else:
                parsed["tool_calls"] = []
                parsed["finish_reason"] = "stop"
            stopped_by_seq = True

        if is_stopped and not stopped_by_seq:
            if req["tool_choice"] == "required" and not parsed["tool_calls"]:
                raise AdapterError("model did not produce the required function call", 502)
            if req["required_tool_name"] is not None and not any(
                c["function"]["name"] == req["required_tool_name"] for c in parsed["tool_calls"]
            ):
                raise AdapterError("model did not call the required function", 502)
        if not req["parallel_tool_calls"] and len(parsed["tool_calls"]) > 1:
            raise AdapterError("model produced multiple tool calls when disabled", 502)

        for idx, call in enumerate(parsed["tool_calls"]):
            call["id"] = f"call_{request_id[9:]}_{idx}"

        message = dict(role="assistant", content=parsed["content"])
        if parsed["reasoning_content"]:
            message["reasoning_content"] = parsed["reasoning_content"]
        if parsed["tool_calls"]:
            message["tool_calls"] = parsed["tool_calls"]

        prompt_n = len(req["prompt_ids"])
        comp_n = len(visible_ids)
        result = dict(
            id=request_id,
            object="chat.completion",
            created=int(time.time()),
            model=req["model"],
            choices=[dict(index=0, message=message, finish_reason=parsed["finish_reason"])],
            usage=dict(
                prompt_tokens=prompt_n,
                completion_tokens=comp_n,
                total_tokens=prompt_n + comp_n,
            ),
        )
        return result, parsed

    def do_POST(self):
        srv = self.server
        batch_req = None
        started_sse = False
        cleanup_paths = []
        try:
            if urlparse(self.path).path != "/v1/chat/completions":
                raise AdapterError("unknown endpoint", 404)
            if not self._authenticated():
                raise AdapterError("unauthorized", 401)
            payload = self._read_json_body()
            req = self._prepare_request(payload)
            cleanup_paths = req["cleanup_paths"]
            smp = req["sampling"]
            batch_req = srv.scheduler.submit(
                tokens=req["prompt_ids"],
                max_tokens=req["max_new_tokens"],
                temperature=smp["temperature"],
                top_p=smp["top_p"],
                seed=smp["seed"],
                stop_ids=srv.eos,
                image_feats=req["lfvf_path"],
                cleanup_paths=cleanup_paths,
            )
            cleanup_paths = []  # Owned by batch_req now.

            request_id = "chatcmpl-" + uuid.uuid4().hex
            if not req["stream"]:
                generated = []
                stop_reason = "length"
                stopped_by_seq = False
                stop_watcher = (
                    IncrementalSplitter(
                        srv.tokenizer,
                        thinking_prefilled=req["enable_thinking"],
                        stop_sequences=req["stop"],
                    )
                    if req["stop"]
                    else None
                )
                last_disc_check = time.monotonic()
                while True:
                    try:
                        ev = batch_req.events.get(timeout=0.5)
                    except queue.Empty:
                        last_disc_check = time.monotonic()
                        if self._client_disconnected():
                            srv.scheduler.cancel(batch_req)
                            return
                        continue
                    now = time.monotonic()
                    if now - last_disc_check >= 0.5:
                        last_disc_check = now
                        if self._client_disconnected():
                            srv.scheduler.cancel(batch_req)
                            return
                    kind = ev[0]
                    if kind == "tok":
                        _, tok_id, done, reason = ev
                        generated.append(tok_id)
                        is_eos_tok = done != 0 and tok_id in srv.eos_set
                        if stop_watcher is not None and not is_eos_tok:
                            stop_watcher.feed_token(tok_id, False)
                            if stop_watcher.stopped_by_sequence:
                                stopped_by_seq = True
                                stop_reason = "stop"
                                srv.scheduler.cancel(batch_req)
                                break
                        if done != 0:
                            stop_reason = reason or ("stop" if tok_id in srv.eos_set else "length")
                            break
                    elif kind == "cancelled":
                        return
                    elif kind == "error":
                        raise ev[1]

                result, _ = self._finalize(req, generated, stop_reason, request_id, stopped_by_seq)
                self._json_response(200, result)
                return

            # SSE streaming mode
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            started_sse = True

            created = int(time.time())
            chunk_base = dict(
                id=request_id,
                object="chat.completion.chunk",
                created=created,
                model=req["model"],
            )

            def write_sse(raw):
                self.wfile.write(raw)
                self.wfile.flush()

            def emit_chunk(delta, finish=None):
                write_sse(
                    format_sse_event(
                        dict(chunk_base, choices=[dict(index=0, delta=delta, finish_reason=finish)])
                    )
                )

            emit_chunk(dict(role="assistant"))
            splitter = IncrementalSplitter(
                srv.tokenizer,
                thinking_prefilled=req["enable_thinking"],
                stop_sequences=req["stop"],
                tools=req["tools"],
                call_id_prefix=f"call_{request_id[9:]}_",
                allow_parallel_tool_calls=req["parallel_tool_calls"],
            )
            generated = []
            stop_reason = "length"
            stopped_by_seq = False
            last_keepalive = time.monotonic()

            while True:
                try:
                    ev = batch_req.events.get(timeout=0.5)
                except queue.Empty:
                    if self._client_disconnected():
                        srv.scheduler.cancel(batch_req)
                        return
                    now = time.monotonic()
                    if now - last_keepalive >= KEEPALIVE_SECONDS:
                        write_sse(b": keepalive\n\n")
                        last_keepalive = now
                    continue
                last_keepalive = time.monotonic()
                kind = ev[0]
                if kind == "tok":
                    _, tok_id, done, reason = ev
                    generated.append(tok_id)
                    is_eos_tok = done != 0 and tok_id in srv.eos_set
                    if not is_eos_tok:
                        for field, value in splitter.feed_token(tok_id, False):
                            emit_chunk({field: value})
                        if splitter.stopped_by_sequence:
                            stopped_by_seq = True
                            stop_reason = "stop"
                            srv.scheduler.cancel(batch_req)
                            break
                    if done != 0:
                        stop_reason = reason or ("stop" if tok_id in srv.eos_set else "length")
                        break
                elif kind == "cancelled":
                    return
                elif kind == "error":
                    raise ev[1]

            result, parsed = self._finalize(req, generated, stop_reason, request_id, stopped_by_seq)
            full_r = parsed["reasoning_content"]
            sent_r = splitter.already_reasoning()
            if full_r.startswith(sent_r) and len(full_r) > len(sent_r):
                emit_chunk(dict(reasoning_content=full_r[len(sent_r) :]))
            streamed_calls = splitter.streamed_tool_calls
            full_c = parsed["content"]
            sent_c = splitter.already_content()
            if (not streamed_calls or parsed["tool_calls"]) and full_c.startswith(sent_c) and len(full_c) > len(sent_c):
                emit_chunk(dict(content=full_c[len(sent_c) :]))
            for index, call in enumerate(parsed["tool_calls"]):
                if index < len(streamed_calls):
                    continue
                emit_chunk(dict(tool_calls=[dict(call, index=index)]))
            emit_chunk({}, finish=parsed["finish_reason"])
            if req["include_usage"]:
                write_sse(format_sse_event(dict(chunk_base, choices=[], usage=result["usage"])))
            write_sse(format_sse_done())
        except (BrokenPipeError, ConnectionError, TimeoutError, OSError):
            if batch_req is not None:
                srv.scheduler.cancel(batch_req)
        except Exception as exc:
            if batch_req is not None:
                srv.scheduler.cancel(batch_req)
            if started_sse:
                msg = str(exc) if isinstance(exc, AdapterError) else "native inference failed"
                try:
                    self.wfile.write(format_sse_event(dict(error=dict(message=msg))))
                    self.wfile.write(format_sse_done())
                    self.wfile.flush()
                except OSError:
                    pass
            else:
                status = exc.status if isinstance(exc, AdapterError) else 502
                msg = str(exc) if isinstance(exc, AdapterError) else "native inference failed"
                err = dict(message=msg, type="invalid_request_error" if status < 500 else "server_error")
                if status == 400 and "context_length_exceeded" in msg:
                    err["code"] = "context_length_exceeded"
                self._json_response(status, dict(error=err))
        finally:
            for p in cleanup_paths:
                _unlink_quiet(p)
            self.close_connection = True


class LFM3FireServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        address,
        scheduler,
        tokenizer,
        *,
        model_aliases,
        eos,
        vocab_size,
        max_ctx=DEFAULT_MAX_CTX,
        has_vision=False,
        image_token_id=DEFAULT_IMAGE_TOKEN_ID,
        default_enable_thinking=False,
        api_key=None,
        allow_local_images=False,
        allow_remote_images=False,
        encode_images_fn=None,
        max_body=MAX_BODY,
    ):
        self.scheduler = scheduler
        self.tokenizer = tokenizer
        self.model_aliases = tuple(model_aliases)
        self.eos = list(eos)
        self.eos_set = frozenset(self.eos)
        self.vocab_size = int(vocab_size)
        self.max_ctx = int(max_ctx)
        self.has_vision = bool(has_vision)
        self.image_token_id = int(image_token_id)
        self.default_enable_thinking = bool(default_enable_thinking)
        self.api_key = api_key
        self.allow_local_images = bool(allow_local_images)
        self.allow_remote_images = bool(allow_remote_images)
        self.encode_images_fn = encode_images_fn
        self.max_body = int(max_body)
        super().__init__(address, LFM3FireHandler)


# ---- Pure CPU offline self-test ----

def _build_test_tokenizer():
    vocab = {_BYTE_TO_UNICODE[b]: b for b in range(256)}
    next_id = 256
    merges = []

    def add_merge(a, b):
        nonlocal next_id
        merged = a + b
        if merged not in vocab:
            vocab[merged] = next_id
            next_id += 1
        merges.append([a, b])

    add_merge("h", "e")
    add_merge("he", "l")
    add_merge("hel", "l")
    add_merge("hell", "o")
    add_merge("w", "o")
    add_merge("wo", "r")
    add_merge("wor", "l")
    add_merge("worl", "d")
    add_merge("\u0120", "w")
    add_merge("d", "o")
    add_merge("do", "n")
    add_merge("'", "t")

    special_specs = [
        (124893, "<|pad|>", True),
        (124894, "<|startoftext|>", True),
        (124895, "<|endoftext|>", True),
        (124899, "<|im_start|>", True),
        (124900, "<|im_end|>", True),
        (124901, "<think>", False),
        (124902, "</think>", False),
        (125009, "<|vision_start|>", True),
        (125010, "<|vision_end|>", True),
        (125019, "<tool_call>", False),
        (125020, "</tool_call>", False),
        (125021, "<function=", False),
        (125022, "</function>", False),
        (125023, "<parameter=", False),
        (125024, "</parameter>", False),
        (125025, "<tool_response>", False),
        (125026, "</tool_response>", False),
        (125029, "<|video|>", True),
        (125030, "<|image|>", True),
    ]
    added = [
        dict(
            id=tid,
            content=content,
            single_word=False,
            lstrip=False,
            rstrip=False,
            normalized=False,
            special=special,
        )
        for tid, content, special in special_specs
    ]
    return LFM3Tokenizer.from_vocab(vocab, merges, added, ignore_merges=True)


class _PipeMockWorker:
    """Mock worker speaking exact NDJSON `--serve-batch` protocol over real `os.pipe()` pairs."""

    def __init__(self, max_batch=4, on_step=None, token_script=None, crash_on_step=None, crash_on_add=None):
        self.max_batch = max_batch
        self.on_step = on_step
        self.token_script = token_script  # callable(req_id, gen_idx, slot_dict) -> int
        self.crash_on_step = crash_on_step
        self.crash_on_add = crash_on_add
        self.add_count = 0
        self.step_count = 0
        self.step_batches = []
        self.cancelled_ids = []
        self.added_ids = []
        self.saw_image_feats = {}

        c2s_r, c2s_w = os.pipe()
        s2c_r, s2c_w = os.pipe()
        self._cli_w = os.fdopen(c2s_w, "w", encoding="utf-8", buffering=1)
        self._cli_r = os.fdopen(s2c_r, "r", encoding="utf-8", buffering=1)
        self._srv_r = os.fdopen(c2s_r, "r", encoding="utf-8", buffering=1)
        self._srv_w = os.fdopen(s2c_w, "w", encoding="utf-8", buffering=1)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        self.ready_info = self.recv_event()
        assert self.ready_info["type"] == "ready"

    def _emit(self, obj):
        self._srv_w.write(json.dumps(obj, separators=(",", ":")) + "\n")
        self._srv_w.flush()

    def _serve(self):
        slots = {}  # id -> dict(slot, max_tokens, gen, stop_ids)
        try:
            self._emit(dict(type="ready", max_batch=self.max_batch, vocab=128000, m4=1))
            for line in self._srv_r:
                cmd = json.loads(line)
                op = cmd.get("cmd")
                if op == "add":
                    self.add_count += 1
                    if self.crash_on_add is not None and self.add_count == self.crash_on_add:
                        self._srv_w.close()
                        return
                    rid = cmd["id"]
                    if len(slots) >= self.max_batch:
                        self._emit(dict(type="error", id=rid, msg="batch full"))
                        continue
                    used = {v["slot"] for v in slots.values()}
                    slot_idx = next(i for i in range(self.max_batch) if i not in used)
                    slots[rid] = dict(
                        slot=slot_idx,
                        max_tokens=cmd["max_tokens"],
                        gen=0,
                        stop_ids=set(cmd.get("stop_ids") or ()),
                    )
                    self.added_ids.append(rid)
                    if "image_feats" in cmd:
                        self.saw_image_feats[rid] = cmd["image_feats"]
                    self._emit(dict(type="added", id=rid, slot=slot_idx))
                elif op == "cancel":
                    rid = cmd["id"]
                    if rid in slots:
                        del slots[rid]
                        self.cancelled_ids.append(rid)
                        self._emit(dict(type="cancelled", id=rid))
                    else:
                        self._emit(dict(type="error", id=rid, msg="unknown id"))
                elif op == "step":
                    self.step_count += 1
                    active_ids = sorted(slots.keys())
                    if self.crash_on_step is not None and self.step_count == self.crash_on_step:
                        self._srv_w.close()
                        return
                    if not active_ids:
                        self._emit(dict(type="idle"))
                        continue
                    self.step_batches.append(active_ids)
                    if self.on_step is not None:
                        self.on_step(self.step_count, active_ids)
                    for rid in active_ids:
                        st = slots.get(rid)
                        if st is None:
                            continue
                        if self.token_script is not None:
                            tok_id = self.token_script(rid, st["gen"], st)
                        else:
                            tok_id = 1000 + st["gen"]
                        st["gen"] += 1
                        is_stop = tok_id in st["stop_ids"]
                        is_len = st["gen"] >= st["max_tokens"]
                        done = 1 if (is_stop or is_len) else 0
                        reason = "stop" if is_stop else ("length" if is_len else "")
                        self._emit(dict(type="tok", id=rid, token=tok_id, done=done, reason=reason))
                        if done:
                            del slots[rid]
                elif op == "status":
                    self._emit(dict(type="status", active=len(slots), max_batch=self.max_batch))
                elif op == "quit":
                    self._emit(dict(type="bye"))
                    return
                else:
                    self._emit(dict(type="error", msg="unknown cmd"))
        except (BrokenPipeError, OSError, ValueError):
            return
        finally:
            for s in (self._srv_r, self._srv_w):
                try:
                    s.close()
                except OSError:
                    pass

    def send_cmd(self, obj):
        self._cli_w.write(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
        self._cli_w.flush()

    def recv_event(self):
        line = self._cli_r.readline()
        if not line:
            raise EOFError("mock worker closed")
        return json.loads(line)

    def close(self, graceful=True):
        if graceful:
            try:
                self.send_cmd({"cmd": "quit"})
            except Exception:
                pass
        for s in (self._cli_w, self._cli_r):
            try:
                s.close()
            except OSError:
                pass
        self._thread.join(timeout=2.0)


def _drain_req(req, timeout=5.0):
    toks = []
    reason = ""
    cancelled = False
    deadline = time.monotonic() + timeout
    while True:
        rem = deadline - time.monotonic()
        assert rem > 0, f"timed out waiting for req {req.id}"
        ev = req.events.get(timeout=rem)
        if ev[0] == "tok":
            _, tok, done, rsn = ev
            toks.append(tok)
            if done:
                reason = rsn
                return toks, reason, cancelled
        elif ev[0] == "cancelled":
            cancelled = True
            return toks, reason, cancelled
        elif ev[0] == "error":
            raise ev[1]


def self_test():
    import http.client

    tok = _build_test_tokenizer()

    # 1. Exact tokenizer split vectors & round-trip.
    def split_all(s):
        out, i = [], 0
        while i < len(s):
            j = _llama3_piece_end(s, i)
            out.append(s[i:j])
            i = j
        return out

    assert split_all("don't") == ["don", "'t"]
    assert split_all("\n\n") == ["\n\n"]
    assert split_all("\r\n") == ["\r\n"]
    assert split_all("don't stop's 'LL") == ["don", "'t", " stop", "'s", " '", "LL"]
    assert split_all("abc12345!\r\n  x") == ["abc", "123", "45", "!\r\n", " ", " x"]
    assert split_all("a\n\nb") == ["a", "\n\n", "b"]
    assert split_all("a\x1cb") == ["a", "\x1cb"]
    assert split_all("a\u017fb") == ["a\u017fb"]
    assert split_all("'\u017fx") == ["'\u017f", "x"]
    assert tok.encode("<think>") == [124901]
    assert tok.encode("</think>") == [124902]
    assert tok.convert_tokens_to_ids(IMAGE_PLACEHOLDER) == 125030
    vec_str = "don't\n\n\r\n<think>hello world \U0001f680</think>"
    vec_ids = tok.encode(vec_str)
    assert 124901 in vec_ids and 124902 in vec_ids
    assert tok.encode("don't") == tok.encode("don") + tok.encode("'t")
    assert tok.encode("\n\n") == [10, 10]
    assert tok.encode("\r\n") == [13, 10]
    assert tok.decode(vec_ids) == vec_str

    # 2. ChatML template + <think>/<tool_call> sync + streaming splitting + stop sequences.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "metric": {"type": "boolean"},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    rendered = render_lfm3_prompt(
        [{"role": "system", "content": "Brief."}, {"role": "user", "content": "Weather?"}],
        tools=tools,
        enable_thinking=True,
    )
    assert rendered.startswith("<|startoftext|><|im_start|>system\nBrief.\n\n<tools>\n")
    assert rendered.endswith("<|im_start|>assistant\n<think>")

    raw_call = (
        "checking</think>Sure!\n"
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "<parameter=metric>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    parsed = parse_completion(raw_call, tools, stopped=True, thinking_prefilled=True)
    assert parsed["finish_reason"] == "tool_calls"
    assert parsed["reasoning_content"] == "checking"
    assert parsed["content"] == "Sure!\n"
    assert json.loads(parsed["tool_calls"][0]["function"]["arguments"]) == {
        "city": "Paris", "days": 3, "metric": True,
    }
    bad = parse_completion("<tool_call><function=nope></function></tool_call>", tools, stopped=True, thinking_prefilled=False)
    assert bad["finish_reason"] == "stop" and bad["tool_calls"] == [] and bad["invalid_calls"]

    splitter = IncrementalSplitter(tok, thinking_prefilled=True, stop_sequences=("STOP!",), tools=tools, call_id_prefix="call_t_")
    got_r, got_c, got_tc = [], [], []
    for tid in tok.encode(raw_call):
        for field, val in splitter.feed_token(tid, False):
            if field == "reasoning_content":
                got_r.append(val)
            elif field == "content":
                got_c.append(val)
            elif field == "tool_calls":
                got_tc.extend(val)
    assert "".join(got_r) == "checking"
    assert "".join(got_c) == "Sure!\n"
    assert got_tc and json.loads("".join(item["function"]["arguments"] for item in got_tc)) == {
        "city": "Paris", "days": 3, "metric": True,
    }

    stop_sp = IncrementalSplitter(tok, thinking_prefilled=False, stop_sequences=("STOP!",))
    stop_out = []
    for tid in tok.encode("alpha STOP! ignored"):
        for field, val in stop_sp.feed_token(tid, False):
            if field == "content":
                stop_out.append(val)
    assert stop_sp.stopped_by_sequence and "".join(stop_out) == "alpha "
    assert _trim_stop_sequences("alpha STOP! beta", ("STOP!",)) == ("alpha ", True)

    # 3. Non-loopback fail-fast rc=2 & API key policy.
    assert is_loopback_host("127.0.0.1") and is_loopback_host("::1") and is_loopback_host("localhost")
    assert not is_loopback_host("0.0.0.0")
    assert resolve_api_key("127.0.0.1", env={}) is None
    assert resolve_api_key("0.0.0.0", env={"NANOATTENTION_API_KEY": "secret"}) == "secret"
    for bad_env in ({}, {"NANOATTENTION_API_KEY": ""}, {"NANOATTENTION_API_KEY": "local"}):
        try:
            resolve_api_key("0.0.0.0", env=bad_env)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad_env!r}")
    clean_env = dict(os.environ)
    clean_env.pop("NANOATTENTION_API_KEY", None)
    rc_proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--model", "/nonexistent", "--host", "0.0.0.0"],
        env=clean_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert rc_proc.returncode == 2, f"expected rc=2 for 0.0.0.0 without API key, got {rc_proc.returncode}"

    # 4. Image-scheme policy & LFVF0001 header parsing + token expansion.
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nAAAA").decode("ascii")
    valid_data = f"data:image/png;base64,{png_b64}"
    img_bytes, ext = load_image_bytes(valid_data, allow_local=False, allow_remote=False)
    assert img_bytes.startswith(b"\x89PNG") and ext == ".png"
    for denied in ("/etc/passwd", "file:///etc/passwd", "https://example.com/a.png", "http://example.com/a.png", "data:text/plain;base64,aGk=", "DATA:image/png;base64," + png_b64, "javascript:alert(1)", "file:///tmp/a.png?x=1"):
        try:
            load_image_bytes(denied, allow_local=False, allow_remote=False)
        except AdapterError as exc:
            assert exc.status == 400 and "/etc/passwd" not in str(exc)
        else:
            raise AssertionError(f"expected AdapterError for {denied!r}")
    raw_lfvf = struct.pack("<8sII", LFVF_MAGIC, 3, 4) + (b"\x00" * (3 * 4 * 4))
    assert parse_lfvf_header(raw_lfvf, expected_hidden=4) == (3, 4)
    assert expand_image_tokens([1, 125030, 2], [3]) == [1, 125030, 125030, 125030, 2]

    # 5. Continuous-batch scheduler: staggered 4-slot overlap + mid-flight cancel admitting #5 + LFVF cleanup.
    in_step1 = threading.Event()
    release_step1 = threading.Event()
    in_step2 = threading.Event()
    release_step2 = threading.Event()

    def on_step(step_num, active_ids):
        if step_num == 1:
            in_step1.set()
            assert release_step1.wait(timeout=5.0)
        elif step_num == 2:
            in_step2.set()
            assert release_step2.wait(timeout=5.0)

    workers = []

    def make_worker():
        w = _PipeMockWorker(max_batch=4, on_step=on_step)
        workers.append(w)
        return w

    sched = FireBatchScheduler(make_worker, max_batch=4)
    sched.start()
    lfvf_fd, lfvf_tmp = tempfile.mkstemp(prefix="lfm3_test_", suffix=".lfvf")
    os.close(lfvf_fd)
    try:
        r1 = sched.submit([1, 2], max_tokens=6, stop_ids=[124900], image_feats=lfvf_tmp, cleanup_paths=[lfvf_tmp])
        assert in_step1.wait(timeout=5.0)
        r2 = sched.submit([3, 4], max_tokens=4, stop_ids=[124900])
        r3 = sched.submit([5, 6], max_tokens=4, stop_ids=[124900])
        r4 = sched.submit([7, 8], max_tokens=4, stop_ids=[124900])
        r5 = sched.submit([9, 10], max_tokens=4, stop_ids=[124900])
        release_step1.set()

        assert in_step2.wait(timeout=5.0)
        w0 = workers[0]
        assert set(w0.step_batches[1]) == {r1.id, r2.id, r3.id, r4.id}
        assert r5.id not in w0.step_batches[1]
        sched.cancel(r2)
        release_step2.set()

        t1, rsn1, c1 = _drain_req(r1)
        t2, _, c2 = _drain_req(r2)
        t3, rsn3, c3 = _drain_req(r3)
        t4, rsn4, c4 = _drain_req(r4)
        t5, rsn5, c5 = _drain_req(r5)
        assert not c1 and len(t1) == 6 and rsn1 == "length"
        assert c2
        assert not c3 and len(t3) == 4 and rsn3 == "length"
        assert not c4 and len(t4) == 4 and rsn4 == "length"
        assert not c5 and len(t5) == 4 and rsn5 == "length"
        assert r2.id in w0.cancelled_ids
        assert r5.id in w0.step_batches[2] and r2.id not in w0.step_batches[2]
        assert w0.saw_image_feats[r1.id] == lfvf_tmp
        assert not os.path.exists(lfvf_tmp)
    finally:
        _unlink_quiet(lfvf_tmp)
        sched.stop()

    # 6. Worker crash recovery: in-flight fails cleanly, next request restarts worker & succeeds.
    crash_workers = []

    def make_crash_worker():
        idx = len(crash_workers)
        w = _PipeMockWorker(max_batch=2, crash_on_step=1 if idx == 0 else None)
        crash_workers.append(w)
        return w

    csched = FireBatchScheduler(make_crash_worker, max_batch=2)
    csched.start()
    try:
        rc1 = csched.submit([1], max_tokens=2, stop_ids=[124900])
        try:
            _drain_req(rc1)
        except AdapterError as exc:
            assert exc.status == 502
        else:
            raise AssertionError("expected 502 on worker crash")
        rc2 = csched.submit([2], max_tokens=2, stop_ids=[124900])
        tc2, rsn2, _ = _drain_req(rc2)
        assert len(tc2) == 2 and rsn2 == "length" and len(crash_workers) >= 2
    finally:
        csched.stop()

    # 7. HTTP server: /health, Bearer 401 vs 200, /v1/models, sync + SSE chat completions, image rejection.
    reply_ids = tok.encode("plan</think>hi there") + [124900]
    http_sched = FireBatchScheduler(
        lambda: _PipeMockWorker(
            max_batch=4,
            token_script=lambda rid, g, st: reply_ids[min(g, len(reply_ids) - 1)],
        ),
        max_batch=4,
    )
    http_sched.start()
    aliases = derive_model_aliases("/models/LFM3-1.7B-MLX-4bit", has_vision=False)
    server = LFM3FireServer(
        ("127.0.0.1", 0),
        http_sched,
        tok,
        model_aliases=aliases,
        eos=[124900],
        vocab_size=128000,
        max_ctx=2048,
        has_vision=False,
        api_key="test-secret-key",
        allow_local_images=False,
        allow_remote_images=False,
    )
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        port = server.server_port

        def req_http(method, path, body=None, headers=None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            hdrs = dict(headers or {})
            raw = None
            if body is not None:
                raw = json.dumps(body).encode("utf-8")
                hdrs["Content-Type"] = "application/json"
                hdrs["Content-Length"] = str(len(raw))
            conn.request(method, path, body=raw, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
            status = resp.status
            ctype = resp.getheader("Content-Type", "")
            conn.close()
            return status, ctype, data

        st, _, data = req_http("GET", "/health")
        assert st == 200
        h = json.loads(data)
        assert h["status"] == "ok" and h["backend"] == "firelang-batch" and h["m4"] == 1

        st, _, _ = req_http("GET", "/v1/models")
        assert st == 401
        st, _, _ = req_http("GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
        assert st == 401
        auth = {"Authorization": "Bearer test-secret-key"}
        st, _, data = req_http("GET", "/v1/models", headers=auth)
        assert st == 200
        ids = [m["id"] for m in json.loads(data)["data"]]
        assert "LFM3-1.7B" in ids and "LFM3-1.7B-MLX-4bit" in ids

        st, _, _ = req_http("POST", "/v1/chat/completions", body={"model": "LFM3-1.7B", "messages": [{"role": "user", "content": "hi"}]})
        assert st == 401

        st, _, data = req_http(
            "POST",
            "/v1/chat/completions",
            body={
                "model": "LFM3-1.7B",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": True},
                "max_tokens": 64,
            },
            headers=auth,
        )
        assert st == 200
        res = json.loads(data)
        assert res["choices"][0]["message"]["reasoning_content"] == "plan"
        assert res["choices"][0]["message"]["content"] == "hi there"
        assert res["choices"][0]["finish_reason"] == "stop"
        assert res["usage"]["completion_tokens"] == len(reply_ids) - 1

        st, ctype, data = req_http(
            "POST",
            "/v1/chat/completions",
            body={
                "model": "LFM3-1.7B",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": True},
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 64,
            },
            headers=auth,
        )
        assert st == 200 and ctype.startswith("text/event-stream")
        raw_sse = data.decode("utf-8")
        assert raw_sse.endswith("data: [DONE]\n\n")
        chunks = []
        for block in raw_sse.split("\n\n"):
            if block.startswith("data: ") and block != "data: [DONE]":
                chunks.append(json.loads(block[6:]))
        s_r = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c["choices"])
        s_c = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        assert s_r == "plan" and s_c == "hi there"
        assert chunks[-1]["usage"]["completion_tokens"] == len(reply_ids) - 1

        # Image URL policy rejected with 400 on HTTP endpoint too.
        st, _, _ = req_http(
            "POST",
            "/v1/chat/completions",
            body={
                "model": "LFM3-1.7B",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]}],
            },
            headers=auth,
        )
        assert st == 400
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=3.0)
        http_sched.stop()

    # 8. Worker crash mid-`add` (while request is "admitting"): caller gets 502 (no hang), .lfvf cleaned up.
    admit_workers = []

    def make_admit_crash_worker():
        idx = len(admit_workers)
        w = _PipeMockWorker(max_batch=2, crash_on_add=1 if idx == 0 else None)
        admit_workers.append(w)
        return w

    asched = FireBatchScheduler(make_admit_crash_worker, max_batch=2)
    asched.start()
    admit_fd, admit_lfvf = tempfile.mkstemp(prefix="lfm3_admit_", suffix=".lfvf")
    os.close(admit_fd)
    try:
        ra1 = asched.submit(
            [1, 2], max_tokens=2, stop_ids=[124900], image_feats=admit_lfvf, cleanup_paths=[admit_lfvf]
        )
        try:
            _drain_req(ra1, timeout=5.0)
        except AdapterError as exc:
            assert exc.status == 502
        else:
            raise AssertionError("expected 502 on worker crash during add")
        assert ra1.state == "failed"
        assert asched._admitting is None
        assert not os.path.exists(admit_lfvf)
        ra2 = asched.submit([3, 4], max_tokens=2, stop_ids=[124900])
        ta2, rsna2, _ = _drain_req(ra2, timeout=5.0)
        assert len(ta2) == 2 and rsna2 == "length" and len(admit_workers) >= 2
    finally:
        _unlink_quiet(admit_lfvf)
        asched.stop()

    # 9. Slow/blocking worker_factory does not block status(), submit(), or cancel().
    spawn_entered = threading.Event()
    release_spawn = threading.Event()

    def slow_factory():
        spawn_entered.set()
        assert release_spawn.wait(timeout=5.0)
        return _PipeMockWorker(max_batch=2)

    slow_sched = FireBatchScheduler(slow_factory, max_batch=2)
    starter = threading.Thread(target=slow_sched.start, daemon=True)
    starter.start()
    try:
        assert spawn_entered.wait(timeout=5.0)
        assert slow_sched.status()["worker_ready"] is False
        rs = slow_sched.submit([1, 2], max_tokens=2, stop_ids=[124900])
        slow_sched.cancel(rs)
        assert rs.state == "cancelled"
        _, _, rsc = _drain_req(rs, timeout=2.0)
        assert rsc
        release_spawn.set()
        starter.join(timeout=5.0)
        assert not starter.is_alive()
        assert slow_sched.status()["worker_ready"] is True
    finally:
        release_spawn.set()
        starter.join(timeout=5.0)
        slow_sched.stop()

    # 10. stream=True & sync completed <tool_call> followed by stop sequence preserves tool_calls.
    tc_stop_reply = (
        tok.encode(
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=city>\nParis\n</parameter>\n"
            "</function>\n</tool_call>done STOP! ignored"
        )
        + [124900]
    )
    tc_sched = FireBatchScheduler(
        lambda: _PipeMockWorker(
            max_batch=2,
            token_script=lambda rid, g, st: tc_stop_reply[min(g, len(tc_stop_reply) - 1)],
        ),
        max_batch=2,
    )
    tc_sched.start()
    tc_server = LFM3FireServer(
        ("127.0.0.1", 0),
        tc_sched,
        tok,
        model_aliases=aliases,
        eos=[124900],
        vocab_size=128000,
        max_ctx=2048,
        has_vision=False,
        api_key="test-secret-key",
        allow_local_images=False,
        allow_remote_images=False,
    )
    tc_thread = threading.Thread(target=tc_server.serve_forever, daemon=True)
    tc_thread.start()
    try:
        tc_port = tc_server.server_port
        auth = {"Authorization": "Bearer test-secret-key"}

        def tc_http(body):
            conn = http.client.HTTPConnection("127.0.0.1", tc_port, timeout=5)
            raw = json.dumps(body).encode("utf-8")
            hdrs = dict(auth, **{"Content-Type": "application/json", "Content-Length": str(len(raw))})
            conn.request("POST", "/v1/chat/completions", body=raw, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
            status = resp.status
            conn.close()
            return status, data

        st, data = tc_http(
            {
                "model": "LFM3-1.7B",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": tools,
                "stop": ["STOP!"],
                "stream": True,
                "max_tokens": 128,
            }
        )
        assert st == 200
        raw_sse = data.decode("utf-8")
        assert raw_sse.endswith("data: [DONE]\n\n")
        tc_chunks = [
            json.loads(b[6:])
            for b in raw_sse.split("\n\n")
            if b.startswith("data: ") and b != "data: [DONE]"
        ]
        got_c = "".join(c["choices"][0]["delta"].get("content", "") for c in tc_chunks if c["choices"])
        arg_parts = []
        tc_name = None
        for c in tc_chunks:
            if not c["choices"]:
                continue
            for item in c["choices"][0]["delta"].get("tool_calls", ()):
                if item.get("function", {}).get("name"):
                    tc_name = item["function"]["name"]
                if item.get("function", {}).get("arguments"):
                    arg_parts.append(item["function"]["arguments"])
        assert got_c == "done "
        assert tc_name == "get_weather"
        assert json.loads("".join(arg_parts)) == {"city": "Paris"}
        assert tc_chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"

        st, data = tc_http(
            {
                "model": "LFM3-1.7B",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": tools,
                "stop": ["STOP!"],
                "stream": False,
                "max_tokens": 128,
            }
        )
        assert st == 200
        sync_res = json.loads(data)
        assert sync_res["choices"][0]["finish_reason"] == "tool_calls"
        assert sync_res["choices"][0]["message"]["content"] == "done "
        assert json.loads(sync_res["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
    finally:
        tc_server.shutdown()
        tc_server.server_close()
        tc_thread.join(timeout=3.0)
        tc_sched.stop()

    # 11. Remote image redirect handler rejects non-http(s) schemes.
    rh = _SafeImageRedirectHandler()
    orig_req = UrlRequest("https://example.com/start.png")
    for bad_redir in (
        "ftp://example.com/a.png",
        "file:///etc/passwd",
        "FILE:///etc/passwd",
        "data:image/png;base64,AA==",
        "javascript:alert(1)",
    ):
        try:
            rh.redirect_request(orig_req, None, 302, "Found", {}, bad_redir)
        except AdapterError as exc:
            assert exc.status == 400 and "unsupported scheme" in str(exc)
        else:
            raise AssertionError(f"expected redirect rejection for {bad_redir!r}")
    assert rh.redirect_request(orig_req, None, 302, "Found", {}, "https://example.com/next.png").full_url == "https://example.com/next.png"
    assert rh.redirect_request(orig_req, None, 302, "Found", {}, "http://example.com/next.png").full_url == "http://example.com/next.png"

    print(
        "SELF-TEST PASS: tokenizer vectors, ChatML, <think>/<tool_call> sync+stream, "
        "stop trimming + preserved tool_calls, non-loopback rc=2, Bearer 401/200, "
        "image policy/redirect/LFVF0001, 4-slot continuous-batch overlap + cancel + "
        "step/add crash recovery + non-blocking spawn, HTTP/SSE"
    )
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", type=Path, help="LFM3 or LFM3-VL checkpoint directory")
    ap.add_argument(
        "--bin",
        type=Path,
        default=Path("build/lfm3/nano-lfm3"),
        help="path to nano-lfm3 binary (default: build/lfm3/nano-lfm3)",
    )
    ap.add_argument(
        "--vision-bin",
        type=Path,
        default=Path("build/lfm3/nano-lfm3-vision"),
        help="path to nano-lfm3-vision binary (default: build/lfm3/nano-lfm3-vision)",
    )
    ap.add_argument(
        "--shaders",
        type=Path,
        default=Path("src/lfm3"),
        help="path to LFM3 Metal shaders directory (default: src/lfm3)",
    )
    ap.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="bind port (default: 8080)")
    ap.add_argument(
        "--max-batch",
        type=int,
        default=DEFAULT_MAX_BATCH,
        help=f"maximum concurrent batch slots 1..256 (default: {DEFAULT_MAX_BATCH})",
    )
    ap.add_argument(
        "--max-ctx",
        type=int,
        default=DEFAULT_MAX_CTX,
        help=f"maximum context tokens per slot (default: {DEFAULT_MAX_CTX})",
    )
    ap.add_argument(
        "--force-m3",
        action="store_true",
        help="pass --force-m3 to nano-lfm3",
    )
    ap.add_argument(
        "--api-key",
        default=None,
        help="Bearer API key for /v1/* (overrides NANOATTENTION_API_KEY)",
    )
    ap.add_argument(
        "--allow-local-images",
        action="store_true",
        help="allow local path / file:// image_url inputs (disabled by default)",
    )
    ap.add_argument(
        "--allow-remote-images",
        action="store_true",
        help="allow http(s):// image_url inputs (disabled by default)",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="run offline pure-CPU self-test and exit",
    )
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(self_test())

    try:
        api_key = resolve_api_key(args.host, cli_key=args.api_key)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)

    if args.model is None:
        ap.error("--model <dir> is required unless --self-test is passed")
    if not (0 <= args.port <= 65535):
        ap.error("--port must be in 0..65535")
    if not (1 <= args.max_batch <= 256):
        ap.error("--max-batch must be in 1..256")
    if args.max_ctx < 2:
        ap.error("--max-ctx must be >= 2")

    model_dir = args.model.expanduser().resolve()
    bin_path = args.bin.expanduser().resolve()
    vision_bin = args.vision_bin.expanduser().resolve()
    shaders_dir = args.shaders.expanduser().resolve()

    meta = checkpoint_meta(model_dir)
    if args.max_ctx > meta["max_ctx"]:
        ap.error(f"--max-ctx must be <= {meta['max_ctx']}")
    aliases = derive_model_aliases(model_dir, has_vision=meta["has_vision"])
    tokenizer = LFM3Tokenizer.from_file(model_dir / "tokenizer.json")

    cmd = [
        str(bin_path),
        "--model",
        str(model_dir),
        "--shaders",
        str(shaders_dir),
        "--serve-batch",
        "--max-batch",
        str(args.max_batch),
        "--max-ctx",
        str(args.max_ctx),
    ]
    if args.force_m3:
        cmd.append("--force-m3")

    vision_lock = threading.Lock()

    def encode_images(urls):
        return encode_images_to_lfvf(
            urls,
            vision_bin=vision_bin,
            model_dir=model_dir,
            shaders_dir=shaders_dir,
            vision_lock=vision_lock,
            expected_hidden=meta["hidden_size"],
            allow_local=bool(args.allow_local_images),
            allow_remote=bool(args.allow_remote_images),
        )

    scheduler = FireBatchScheduler(
        lambda: SubprocessBatchWorker(cmd),
        max_batch=args.max_batch,
    )
    scheduler.start()

    server = LFM3FireServer(
        (args.host, args.port),
        scheduler,
        tokenizer,
        model_aliases=aliases,
        eos=meta["eos"],
        vocab_size=meta["vocab_size"],
        max_ctx=args.max_ctx,
        has_vision=meta["has_vision"],
        image_token_id=meta["image_token_id"],
        default_enable_thinking=False,
        api_key=api_key,
        allow_local_images=bool(args.allow_local_images),
        allow_remote_images=bool(args.allow_remote_images),
        encode_images_fn=encode_images,
    )
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *unused: stopped.set())
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    st = scheduler.status()
    print(
        json.dumps(
            dict(
                event="ready",
                backend="firelang-batch",
                host=args.host,
                port=server.server_port,
                model=aliases[0],
                aliases=list(aliases),
                max_batch=st["max_batch"],
                max_ctx=args.max_ctx,
                m4=st["m4"],
                vision=meta["has_vision"],
                auth=api_key is not None,
                allow_local_images=bool(args.allow_local_images),
                allow_remote_images=bool(args.allow_remote_images),
            )
        ),
        flush=True,
    )
    try:
        stopped.wait()
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)
        scheduler.stop()


if __name__ == "__main__":
    main()
